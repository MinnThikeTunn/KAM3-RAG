"""Hugging Face model loaders for KAM³-RAG.

Supports:
- Base LLM: Qwen/Qwen3-4B-Instruct-2507 (4-bit NF4 QLoRA / FP16 for T4 GPUs)
- Embedding model: BAAI/bge-small-en-v1.5 (asymmetric query prefix for retrieval)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

# Avoid 30s Colab UI vault secret timeout when running headless via colab-cli
if not os.environ.get("HF_TOKEN"):
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass
class ModelMetadata:
    model_id: str
    revision: str
    dtype: str
    quantized_4bit: bool = False


def resolve_hf_revision(model_id: str) -> str:
    try:
        from huggingface_hub import model_info

        return str(model_info(model_id).sha)
    except Exception:
        return "unknown"


class BGEEmbedder:
    """Wrapper around BAAI/bge-small-en-v1.5 with asymmetric query instruction."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = BGE_QUERY_INSTRUCTION,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.revision = resolve_hf_revision(model_id)
        self.model = SentenceTransformer(model_id, device=self.device)
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = int(self.model.get_embedding_dimension())
        else:
            self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode_passages(self, passages: list[str]):
        return self.model.encode(
            passages,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

    def encode_queries(self, queries: list[str]):
        prefixed = [f"{self.query_instruction}{q}" for q in queries]
        return self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_id=self.model_id,
            revision=self.revision,
            dtype="float32",
            quantized_4bit=False,
        )


def load_qwen_llm(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    load_in_4bit: bool = True,
    bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_use_double_quant: bool = True,
    compute_dtype_name: str = "float16",
) -> tuple[Any, Any, ModelMetadata]:
    """Load Qwen3-4B-Instruct-2507 tokenizer and model with 4-bit NF4 quantization."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = getattr(torch, compute_dtype_name)
    revision = resolve_hf_revision(model_id)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "dtype": compute_dtype,
    }
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    meta = ModelMetadata(
        model_id=model_id,
        revision=revision,
        dtype=compute_dtype_name,
        quantized_4bit=load_in_4bit,
    )
    return model, tokenizer, meta


def generate_answer(
    model: Any,
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str = "Answer the question concisely and accurately using only the provided information when given.",
    max_new_tokens: int = 64,
    deterministic: bool = True,
) -> tuple[str, int, int]:
    """Run Qwen3-4B-Instruct-2507 chat generation.

    Returns (answer_text, input_tokens, output_tokens).
    Uses deterministic greedy decoding by default for reproducible evaluation;
    when deterministic=False, applies Qwen3-Instruct recommended sampling params.
    """
    import torch

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    in_tokens = int(inputs["input_ids"].shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if deterministic:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs.update(
            {
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
            }
        )

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    new_ids = output_ids[0][in_tokens:]
    out_tokens = int(new_ids.shape[0])
    answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return answer, in_tokens, out_tokens


def generate_answers_batch(
    model: Any,
    tokenizer: Any,
    user_prompts: list[str],
    system_prompt: str = "You are a precise question-answering assistant. Give ONLY the exact short answer (a name, date, yes/no, or short phrase). Do not write full sentences or explanations.",
    max_new_tokens: int = 32,
    batch_size: int = 8,
    deterministic: bool = True,
) -> list[tuple[str, int, int]]:
    """Left-padded batched greedy generation for fast, reproducible evaluation on Colab T4.

    Returns list of (answer_text, input_tokens, output_tokens) aligned with `user_prompts`.
    """
    import torch

    if not user_prompts:
        return []

    prev_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results: list[tuple[str, int, int]] = []
    try:
        for start in range(0, len(user_prompts), batch_size):
            chunk = user_prompts[start : start + batch_size]
            formatted = []
            for up in chunk:
                msgs = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": up},
                ]
                formatted.append(
                    tokenizer.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            inputs = tokenizer(
                formatted,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1536,
            ).to(model.device)
            padded_in_len = int(inputs["input_ids"].shape[1])
            attn_lens = inputs["attention_mask"].sum(dim=1).tolist()

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if deterministic:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs.update(
                    {
                        "do_sample": True,
                        "temperature": 0.7,
                        "top_p": 0.8,
                        "top_k": 20,
                    }
                )

            with torch.no_grad():
                output_ids = model.generate(**inputs, **gen_kwargs)

            for i in range(len(chunk)):
                new_ids = output_ids[i][padded_in_len:]
                ans = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                # Strip any trailing extra lines for strict short-answer consistency
                ans = ans.splitlines()[0].strip() if ans else ""
                results.append((ans, int(attn_lens[i]), int(new_ids.shape[0])))
    finally:
        tokenizer.padding_side = prev_padding_side

    return results
