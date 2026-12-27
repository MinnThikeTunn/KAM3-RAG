"""KAM³-RAG Remote Colab Compute Probe & Smoke Test.

Runs on the Colab VM via:
    colab exec -s kam3_rag --timeout 0 -f scripts/colab/probe_compute.py

Verifies hardware, package versions, BGE embeddings + FAISS + Leiden clustering,
Qwen3-4B-Instruct-2507 4-bit inference + LoRA backward pass within T4 VRAM,
and HotpotQA dataset accessibility. Writes environment.txt and probe_report.json.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEFAULT_CONFIG: dict[str, Any] = {
    "colab": {
        "session_name": "kam3_rag",
        "accelerator": "T4",
        "remote_workdir": "/content/kam3-rag",
    },
    "models": {
        "base_llm": "Qwen/Qwen3-4B-Instruct-2507",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "float16",
        },
    },
    "lora": {
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    },
    "pilot_defaults": {
        "dataset": "hotpotqa/hotpot_qa",
        "dataset_config": "distractor",
        "smoke_test_seq_length": 512,
    },
}


def log(msg: str) -> None:
    print(f"[probe] {msg}", flush=True)


def load_config() -> dict[str, Any]:
    cfg_path = Path("/content/kam3-rag/configs/compute.yaml")
    if cfg_path.exists():
        import yaml

        with cfg_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        log(f"Loaded config from {cfg_path}")
        return loaded
    log("Using embedded default config (compute.yaml not uploaded yet)")
    return DEFAULT_CONFIG


def get_pkg_version(module_name: str, dist_name: str | None = None) -> str:
    try:
        mod = importlib.import_module(module_name)
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    try:
        from importlib.metadata import version

        return version(dist_name or module_name)
    except Exception:
        return "NOT_INSTALLED"


def collect_hardware_and_env() -> dict[str, Any]:
    import psutil
    import torch

    cuda_avail = torch.cuda.is_available()
    gpu_info: dict[str, Any] = {"available": cuda_avail}
    if cuda_avail:
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        gpu_info.update(
            {
                "name": props.name,
                "device_count": torch.cuda.device_count(),
                "total_vram_gb": round(total_b / (1024**3), 2),
                "free_vram_gb": round(free_b / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "cuda_version": torch.version.cuda,
            }
        )

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage("/content")

    packages = {
        "torch": get_pkg_version("torch"),
        "transformers": get_pkg_version("transformers"),
        "accelerate": get_pkg_version("accelerate"),
        "peft": get_pkg_version("peft"),
        "bitsandbytes": get_pkg_version("bitsandbytes"),
        "datasets": get_pkg_version("datasets"),
        "huggingface_hub": get_pkg_version("huggingface_hub"),
        "sentence_transformers": get_pkg_version("sentence_transformers", "sentence-transformers"),
        "faiss": get_pkg_version("faiss", "faiss-cpu"),
        "igraph": get_pkg_version("igraph"),
        "leidenalg": get_pkg_version("leidenalg"),
        "yaml": get_pkg_version("yaml", "pyyaml"),
        "numpy": get_pkg_version("numpy"),
        "scipy": get_pkg_version("scipy"),
        "sklearn": get_pkg_version("sklearn", "scikit-learn"),
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "system_ram_gb": round(vm.total / (1024**3), 2),
        "system_ram_available_gb": round(vm.available / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "drive_mounted": Path("/content/drive/MyDrive").exists(),
        "gpu": gpu_info,
        "packages": packages,
    }


def check_embedding_faiss_leiden(embedding_model_id: str) -> dict[str, Any]:
    import faiss
    import igraph as ig
    import leidenalg
    import numpy as np
    import torch
    from huggingface_hub import model_info
    from sentence_transformers import SentenceTransformer

    log(f"Testing embeddings ({embedding_model_id}) + FAISS + Leiden...")
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(embedding_model_id, device=device)

    try:
        revision = model_info(embedding_model_id).sha
    except Exception:
        revision = "unknown"

    texts = [
        "LoRA adapts large language models using low-rank update matrices.",
        "Parameter-efficient fine-tuning reduces adapter training memory.",
        "FAISS performs fast inner-product similarity search over dense vectors.",
        "Dense vector indexes retrieve top-k passages for RAG systems.",
        "HotpotQA evaluates multi-hop reasoning across Wikipedia paragraphs.",
        "2WikiMultiHopQA tests cross-document multi-hop question answering.",
    ]
    embs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    dim = int(embs.shape[1])

    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    q = model.encode(["How does LoRA reduce fine-tuning memory?"], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    scores, indices = index.search(q, 3)

    sim = embs @ embs.T
    edges, weights = [], []
    n = len(texts)
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] > 0.45:
                edges.append((i, j))
                weights.append(float(sim[i, j]))
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights
    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight" if weights else None,
        seed=42,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "passed": True,
        "model_id": embedding_model_id,
        "revision": revision,
        "device": device,
        "embedding_dim": dim,
        "top_match_idx": int(indices[0][0]),
        "top_match_score": round(float(scores[0][0]), 4),
        "leiden_num_clusters": len(partition),
        "leiden_membership": list(partition.membership),
        "elapsed_sec": elapsed,
    }


def check_llm_and_qlora(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from huggingface_hub import model_info
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    llm_id = cfg["models"]["base_llm"]
    quant_cfg = cfg["models"]["quantization"]
    lora_cfg = cfg["lora"]
    seq_len = int(cfg["pilot_defaults"].get("smoke_test_seq_length", 512))

    if not torch.cuda.is_available():
        return {
            "passed": False,
            "model_id": llm_id,
            "error": "No CUDA GPU available; skipping 4-bit QLoRA smoke test.",
        }

    log(f"Testing base LLM ({llm_id}) in 4-bit NF4 + LoRA training step...")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    try:
        revision = model_info(llm_id).sha
    except Exception:
        revision = "unknown"

    compute_dtype = getattr(torch, quant_cfg.get("bnb_4bit_compute_dtype", "float16"))
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(quant_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(llm_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        llm_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    load_sec = round(time.perf_counter() - t0, 2)
    load_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    log(f"Loaded {llm_id} in {load_sec}s (peak VRAM: {load_vram_gb} GB)")

    # 1. Deterministic inference check
    messages = [
        {"role": "system", "content": "Answer concisely in one short sentence."},
        {"role": "user", "content": "What does RAG stand for in natural language processing?"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    t_gen = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_sec = max(time.perf_counter() - t_gen, 1e-6)
    new_tokens = int(out.shape[1] - inputs["input_ids"].shape[1])
    sample_output = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    infer_peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    log(f"Inference check OK ({new_tokens} tokens in {gen_sec:.2f}s, {new_tokens/gen_sec:.1f} tok/s): {sample_output!r}")

    # 2. QLoRA 1-step forward + backward check (verifies T4 training headroom)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    torch.cuda.reset_peak_memory_stats()
    dummy_ids = torch.randint(
        low=10,
        high=min(1000, tokenizer.vocab_size),
        size=(1, seq_len),
        device=model.device,
    )
    t_train = time.perf_counter()
    model.train()
    outputs = model(input_ids=dummy_ids, labels=dummy_ids)
    loss_val = float(outputs.loss.detach().cpu())
    outputs.loss.backward()
    train_step_sec = round(time.perf_counter() - t_train, 2)
    train_peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    headroom_gb = round(total_vram_gb - train_peak_vram_gb, 2)
    log(
        f"QLoRA backward step OK (seq_len={seq_len}, loss={loss_val:.4f}, "
        f"peak VRAM={train_peak_vram_gb}/{total_vram_gb} GB, headroom={headroom_gb} GB)"
    )

    del outputs, dummy_ids, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "passed": True,
        "model_id": llm_id,
        "revision": revision,
        "quantization": quant_cfg,
        "load_sec": load_sec,
        "load_vram_gb": load_vram_gb,
        "sample_output": sample_output,
        "inference_tokens": new_tokens,
        "inference_sec": round(gen_sec, 2),
        "inference_tok_per_sec": round(new_tokens / gen_sec, 2),
        "inference_peak_vram_gb": infer_peak_vram_gb,
        "lora_r": int(lora_cfg["r"]),
        "lora_alpha": int(lora_cfg["lora_alpha"]),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "qlora_smoke_seq_len": seq_len,
        "qlora_step_loss": round(loss_val, 4),
        "qlora_step_sec": train_step_sec,
        "qlora_peak_vram_gb": train_peak_vram_gb,
        "vram_headroom_gb": headroom_gb,
    }


def check_dataset_access(dataset_id: str, dataset_config: str) -> dict[str, Any]:
    from datasets import load_dataset

    log(f"Testing dataset streaming access ({dataset_id} / {dataset_config})...")
    t0 = time.perf_counter()
    ds = load_dataset(dataset_id, dataset_config, split="validation", streaming=True)
    samples = []
    for idx, row in enumerate(ds):
        samples.append(
            {
                "id": row.get("id"),
                "question": row.get("question"),
                "answer": row.get("answer"),
                "type": row.get("type"),
                "level": row.get("level"),
            }
        )
        if idx >= 2:
            break
    elapsed = round(time.perf_counter() - t0, 2)
    log(f"Dataset access OK ({len(samples)} validation samples streamed in {elapsed}s)")
    return {
        "passed": len(samples) == 3,
        "dataset_id": dataset_id,
        "dataset_config": dataset_config,
        "sample_count": len(samples),
        "sample_ids": [s["id"] for s in samples],
        "elapsed_sec": elapsed,
    }


def write_environment_txt(out_path: Path, report: dict[str, Any]) -> None:
    env = report["environment"]
    gpu = env["gpu"]
    lines = [
        "=== KAM³-RAG Colab Compute Environment Record ===",
        f"Timestamp (UTC): {env['timestamp_utc']}",
        f"Python:          {env['python_version']}",
        f"Platform:        {env['platform']}",
        f"CPUs:            {env['cpu_count']}",
        f"System RAM:      {env['system_ram_gb']} GB (avail: {env['system_ram_available_gb']} GB)",
        f"Disk (/content): {env['disk_total_gb']} GB (free: {env['disk_free_gb']} GB)",
        f"Drive Mounted:   {env['drive_mounted']}",
        "",
        "--- GPU ---",
    ]
    if gpu.get("available"):
        lines.extend(
            [
                f"GPU Name:        {gpu['name']} (count={gpu['device_count']})",
                f"VRAM:            {gpu['total_vram_gb']} GB (free: {gpu['free_vram_gb']} GB)",
                f"Compute Cap:     SM {gpu['compute_capability']} (bf16={gpu['bf16_supported']})",
                f"CUDA Version:    {gpu['cuda_version']}",
            ]
        )
    else:
        lines.append("GPU Name:        NONE (CPU only)")

    lines.extend(["", "--- Package Versions ---"])
    for pkg, ver in sorted(env["packages"].items()):
        lines.append(f"{pkg:24s} {ver}")

    lines.extend(["", "--- Smoke Test Summary ---"])
    for key in ("embedding_faiss_leiden", "llm_qlora", "dataset_access"):
        res = report["checks"].get(key, {})
        lines.append(f"{key:24s} passed={res.get('passed', False)}")

    llm = report["checks"].get("llm_qlora", {})
    if llm.get("passed"):
        lines.extend(
            [
                f"Base LLM Revision:       {llm['revision']}",
                f"Inference Peak VRAM:     {llm['inference_peak_vram_gb']} GB ({llm['inference_tok_per_sec']} tok/s)",
                f"QLoRA Train Peak VRAM:   {llm['qlora_peak_vram_gb']} GB (headroom: {llm['vram_headroom_gb']} GB)",
            ]
        )
    emb = report["checks"].get("embedding_faiss_leiden", {})
    if emb.get("passed"):
        lines.append(f"Embedding Revision:      {emb['revision']}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cfg = load_config()
    workdir = Path(cfg["colab"]["remote_workdir"])
    out_dir = workdir / "results" / "compute_smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "environment": collect_hardware_and_env(),
        "checks": {},
        "all_checks_passed": False,
    }

    checks_plan = [
        (
            "embedding_faiss_leiden",
            lambda: check_embedding_faiss_leiden(cfg["models"]["embedding_model"]),
        ),
        (
            "llm_qlora",
            lambda: check_llm_and_qlora(cfg),
        ),
        (
            "dataset_access",
            lambda: check_dataset_access(
                cfg["pilot_defaults"]["dataset"],
                cfg["pilot_defaults"]["dataset_config"],
            ),
        ),
    ]

    for name, fn in checks_plan:
        try:
            report["checks"][name] = fn()
        except Exception as exc:
            log(f"ERROR in {name}: {type(exc).__name__}: {exc}")
            report["checks"][name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

    report["all_checks_passed"] = all(
        bool(report["checks"].get(k, {}).get("passed")) for k, _ in checks_plan
    )

    json_path = out_dir / "probe_report.json"
    env_path = out_dir / "environment.txt"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_environment_txt(env_path, report)

    log(f"Saved {json_path}")
    log(f"Saved {env_path}")
    log(f"ALL CHECKS PASSED: {report['all_checks_passed']}")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
