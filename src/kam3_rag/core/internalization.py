"""Parametric Internalization (Format-Aligned QA Mix + QLoRA Training).

Strictly zero val/test leakage:
- Generates instruction-response training examples ONLY from KnowledgeUnits assigned
  to P or H (never reads val/test questions or gold answers).
- Uses a clean custom PyTorch QLoRA training loop compatible with transformers 5.24.1.
"""

from __future__ import annotations

import gc
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Sequence

from kam3_rag.core.schemas import AllocationDecision, KnowledgeUnit

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def generate_training_examples(
    units: Sequence[KnowledgeUnit],
    decisions: dict[str, AllocationDecision],
    max_examples: int = 500,
    examples_per_unit: int = 1,
    seed: int = 42,
    train_rows: Sequence[dict[str, Any]] | None = None,
    system_prompt: str | None = None,
    train_qa_mix_ratio: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert P and H allocated KnowledgeUnits into validated instruction-response pairs.

    When `train_rows` and `train_qa_mix_ratio > 0` are provided:
    - Strictly uses `train_rows` ONLY (zero val/test leakage!).
    - Mixes contextual multi-hop short-answer QA examples (formatted identically to
      inference RAG prompts with the exact same `system_prompt`) with concise 1-sentence
      corpus factual recall examples so QLoRA sharpens multi-hop reasoning instead of
      drifting into verbose paragraph outputs.
    """
    rng = random.Random(seed)
    selected = [
        u for u in units if u.unit_id in decisions and decisions[u.unit_id].allocation in ("P", "H")
    ]
    # Prioritize higher net benefit / quality benefit first
    selected.sort(
        key=lambda u: (decisions[u.unit_id].net_benefit, decisions[u.unit_id].scores.reusability),
        reverse=True,
    )

    default_sys = "Answer concisely and accurately."
    qa_sys = system_prompt or (
        "You are a precise question-answering assistant. "
        "Give ONLY the exact short answer (a name, date, yes/no, or short phrase). "
        "Do not write full sentences or explanations."
    )

    examples: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()
    qa_count = 0

    # --- Part A: Contextual Multi-Hop Short-Answer QA from train.jsonl ONLY ---
    if train_rows and train_qa_mix_ratio > 0.0:
        qa_target = max(1, int(round(max_examples * min(1.0, max(0.0, train_qa_mix_ratio)))))
        selected_titles = {u.title.lower() for u in selected}
        selected_clusters = {decisions[u.unit_id].cluster_id for u in selected if decisions[u.unit_id].cluster_id}
        title_to_unit = {u.title.lower(): u for u in units}

        # Prefer train rows whose supporting facts overlap selected P/H units/clusters
        preferred_rows: list[dict[str, Any]] = []
        fallback_rows: list[dict[str, Any]] = []
        for row in train_rows:
            q = str(row.get("question", "")).strip()
            ans = str(row.get("answer", "")).strip()
            ctx = row.get("context", [])
            if not q or not ans or not ctx:
                continue
            sf_titles = {str(sf.get("title", "")).strip().lower() for sf in row.get("supporting_facts", [])}
            hits_unit = bool(sf_titles & selected_titles)
            hits_cluster = any(
                (t in title_to_unit and title_to_unit[t].cluster_id in selected_clusters)
                for t in sf_titles
            )
            if hits_unit or hits_cluster:
                preferred_rows.append(row)
            else:
                fallback_rows.append(row)

        rng.shuffle(preferred_rows)
        rng.shuffle(fallback_rows)
        candidate_rows = preferred_rows + fallback_rows

        for row in candidate_rows:
            if qa_count >= qa_target or len(examples) >= max_examples:
                break
            q = str(row.get("question", "")).strip()
            ans = str(row.get("answer", "")).strip()
            sf_titles = {str(sf.get("title", "")).strip().lower() for sf in row.get("supporting_facts", [])}
            # Put supporting paragraphs + up to 1 distractor (max 3 total) in compact RAG prompt style
            sup_blocks: list[tuple[str, str]] = []
            dist_blocks: list[tuple[str, str]] = []
            for c in row.get("context", []):
                ct = str(c.get("title", "")).strip()
                sents = " ".join(str(s).strip() for s in c.get("sentences", [])).strip()
                if not ct or not sents:
                    continue
                if len(sents) > 360:
                    sents = sents[:360].rsplit(" ", 1)[0] + "..."
                if ct.lower() in sf_titles:
                    sup_blocks.append((ct, sents))
                else:
                    dist_blocks.append((ct, sents))
            rng.shuffle(dist_blocks)
            chosen_blocks = (sup_blocks + dist_blocks[:1])[:3]
            if not chosen_blocks:
                continue
            rng.shuffle(chosen_blocks)
            ctx_str = "\n".join(f"[{idx}] {t}: {txt}" for idx, (t, txt) in enumerate(chosen_blocks, start=1))
            user_prompt = f"Context:\n{ctx_str}\n\nQuestion: {q}\nAnswer:"
            key = f"qa||{q.lower()}||{ans.lower()}"
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            matched_ids = [title_to_unit[t].unit_id for t in sf_titles if t in title_to_unit]
            examples.append(
                {
                    "instruction": user_prompt,
                    "output": ans,
                    "system_prompt": qa_sys,
                    "knowledge_ids": matched_ids,
                    "source_version": 1,
                    "allocation": "H",
                    "example_type": "train_qa",
                    "source_split": "train",
                    "source_id": str(row.get("id", "")),
                }
            )
            qa_count += 1

    # --- Part B: Concise Corpus-Derived Factual Recall from selected P/H units ---
    for u in selected:
        if len(examples) >= max_examples:
            break
        lead = u.sentences[0].strip() if u.sentences else _SENT_SPLIT_RE.split(u.text.strip())[0]
        concise_lead = lead[:180].rsplit(" ", 1)[0] if len(lead) > 180 else lead
        candidates = [
            {
                "instruction": f"State the key fact about {u.title} in one short sentence.",
                "output": concise_lead,
                "system_prompt": default_sys,
                "knowledge_ids": [u.unit_id],
                "source_version": u.version,
                "allocation": decisions[u.unit_id].allocation,
                "example_type": "corpus_fact",
                "source_split": "corpus",
            },
            {
                "instruction": f"Summarize what is known about {u.title}.",
                "output": u.text.strip()[:300],
                "system_prompt": default_sys,
                "knowledge_ids": [u.unit_id],
                "source_version": u.version,
                "allocation": decisions[u.unit_id].allocation,
                "example_type": "corpus_summary",
                "source_split": "corpus",
            },
        ]
        # Extra relationship prompt when entity links exist
        if u.entities and len(u.entities) >= 2 and len(u.sentences) >= 2:
            candidates.append(
                {
                    "instruction": f"What additional fact relates {u.title} to {u.entities[1]}?",
                    "output": u.sentences[1].strip()[:220],
                    "system_prompt": default_sys,
                    "knowledge_ids": [u.unit_id],
                    "source_version": u.version,
                    "allocation": decisions[u.unit_id].allocation,
                    "example_type": "corpus_relation",
                    "source_split": "corpus",
                }
            )

        added = 0
        for ex in candidates[: max(1, examples_per_unit)]:
            key = f"{ex['instruction'].lower()}||{ex['output'][:80].lower()}"
            if not ex["output"] or key in seen_pairs:
                continue
            seen_pairs.add(key)
            examples.append(ex)
            added += 1
            if len(examples) >= max_examples or added >= examples_per_unit:
                break

    rng.shuffle(examples)
    trained_unit_ids = sorted({kid for ex in examples for kid in ex["knowledge_ids"]})
    stats = {
        "selected_units": len(selected),
        "generated_examples": len(examples),
        "train_qa_examples": qa_count,
        "corpus_examples": len(examples) - qa_count,
        "unique_units_covered": len(trained_unit_ids),
        "trained_unit_ids": trained_unit_ids,
    }
    return examples, stats


def build_acquisition_probes(
    units: Sequence[KnowledgeUnit],
    decisions: dict[str, AllocationDecision],
    n_probes: int = 40,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Build deterministic corpus-based probes to test adapter knowledge acquisition."""
    rng = random.Random(seed + 77)
    selected = [
        u for u in units if u.unit_id in decisions and decisions[u.unit_id].allocation in ("P", "H")
    ]
    if not selected:
        return []
    if len(selected) > n_probes:
        selected = rng.sample(selected, n_probes)
    probes = []
    for u in selected:
        lead = (u.sentences[0] if u.sentences else u.text).strip()[:220]
        probes.append(
            {
                "unit_id": u.unit_id,
                "question": f"State key facts about {u.title}.",
                "reference": lead,
            }
        )
    return probes


def train_qlora_adapter(
    base_model: Any,
    tokenizer: Any,
    examples: Sequence[dict[str, Any]],
    output_dir: Path,
    adapter_name: str = "kam3_adapter",
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    epochs: int = 2,
    batch_size: int = 4,
    grad_accum_steps: int = 2,
    max_seq_length: int = 384,
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """Train a versioned LoRA adapter on a quantized base model via custom PyTorch loop.

    Returns (peft_model, training_metrics). Caller should remove/unload adapter before
    training a different adapter on the same base model to prevent contamination.
    """
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not examples:
        return base_model, {
            "skipped": True,
            "reason": "no_examples",
            "train_sec": 0.0,
            "train_tokens": 0,
            "adapter_mb": 0.0,
        }

    torch.manual_seed(seed)
    random.seed(seed)

    # Encode examples once using chat template; mask prompt tokens in labels
    encoded: list[tuple[list[int], list[int]]] = []
    dropped_too_long = 0
    total_tokens = 0
    for ex in examples:
        ex_sys = ex.get("system_prompt", "Answer concisely and accurately.")
        prompt_msgs = [
            {"role": "system", "content": ex_sys},
            {"role": "user", "content": ex["instruction"]},
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": ex["output"]}]
        prompt_txt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_txt, add_special_tokens=False, truncation=True, max_length=max_seq_length)["input_ids"]
        if len(full_ids) <= len(prompt_ids) + 1:
            dropped_too_long += 1
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        encoded.append((full_ids, labels))
        total_tokens += len(full_ids)

    if not encoded:
        return base_model, {"skipped": True, "reason": "no_valid_encoded_examples", "train_sec": 0.0}

    # Prepare model cleanly (only attach fresh LoraConfig; caller passes clean base_model)
    if isinstance(base_model, PeftModel):
        base_model = base_model.unload()
    base_model.config.use_cache = False
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    peft_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg, adapter_name=adapter_name)
    model.set_adapter(adapter_name)
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)

    steps_per_epoch = max(1, math.ceil(len(encoded) / (batch_size * grad_accum_steps)))
    total_steps = max(1, steps_per_epoch * epochs)

    def get_lr(step: int) -> float:
        warmup = max(1, int(0.1 * total_steps))
        if step < warmup:
            return learning_rate * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    rng = random.Random(seed)
    loss_history: list[float] = []
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        rng.shuffle(encoded)
        epoch_loss = 0.0
        n_batches = 0
        for b_start in range(0, len(encoded), batch_size):
            batch = encoded[b_start : b_start + batch_size]
            max_len = max(len(x[0]) for x in batch)
            input_ids = []
            attention_mask = []
            labels = []
            for ids, lbl in batch:
                pad_n = max_len - len(ids)
                input_ids.append(ids + [pad_id] * pad_n)
                attention_mask.append([1] * len(ids) + [0] * pad_n)
                labels.append(lbl + [-100] * pad_n)

            inp_t = torch.tensor(input_ids, dtype=torch.long, device=model.device)
            mask_t = torch.tensor(attention_mask, dtype=torch.long, device=model.device)
            lbl_t = torch.tensor(labels, dtype=torch.long, device=model.device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                outputs = model(input_ids=inp_t, attention_mask=mask_t, labels=lbl_t)
                loss = outputs.loss / grad_accum_steps

            loss.backward()
            epoch_loss += float(outputs.loss.detach().cpu())
            n_batches += 1

            is_step_boundary = (n_batches % grad_accum_steps == 0) or (b_start + batch_size >= len(encoded))
            if is_step_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                cur_lr = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        loss_history.append(round(epoch_loss / max(n_batches, 1), 4))

    model.save_pretrained(str(output_dir))
    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    )
    adapter_mb = round(_dir_size_bytes(output_dir) / (1024**2), 3)

    # Switch cleanly back to eval mode with cache enabled for inference
    model.eval()
    model.config.use_cache = True
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics = {
        "skipped": False,
        "adapter_name": adapter_name,
        "adapter_dir": str(output_dir),
        "n_examples": len(encoded),
        "dropped_too_long": dropped_too_long,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "total_opt_steps": global_step,
        "train_tokens": total_tokens * epochs,
        "trainable_params": n_trainable,
        "loss_history": loss_history,
        "final_loss": loss_history[-1] if loss_history else None,
        "train_sec": train_sec,
        "peak_vram_gb": peak_vram_gb,
        "adapter_mb": adapter_mb,
    }
    return model, metrics


def unload_adapter_safely(model: Any) -> Any:
    """Detach PEFT adapter so the underlying 4-bit base model can be reused cleanly."""
    try:
        from peft import PeftModel

        if isinstance(model, PeftModel):
            base = model.unload()
            base.eval()
            base.config.use_cache = True
            gc.collect()
            return base
    except Exception:
        pass
    return model
