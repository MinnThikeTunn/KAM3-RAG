"""Dataset download, normalization, deterministic pilot splitting, and leakage verification.

Supports:
1. HotpotQA (distractor): https://hotpotqa.github.io/ -> HF `hotpotqa/hotpot_qa`
2. 2WikiMultiHopQA: https://github.com/Alab-NII/2wikimultihop -> HF `xanhho/2WikiMultihopQA`
   (with automatic fallback to `framolfese/2WikiMultihopQA` if needed)

Split and integrity guarantees:
- Deterministic pilot splits (default: 3,000 train / 500 val / 500 test, seed=42)
- Recorded sample IDs + SHA-256 checksums
- Strict leakage checks across train / val / test splits
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            try:
                return ast.literal_eval(val)
            except Exception:
                return val
    return val


def normalize_hotpot_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a `hotpotqa/hotpot_qa` row into unified KAM³-RAG format."""
    sf_raw = row.get("supporting_facts", {})
    if isinstance(sf_raw, dict):
        titles = sf_raw.get("title", [])
        sent_ids = sf_raw.get("sent_id", [])
        supporting_facts = [
            {"title": str(t), "sent_id": int(s)} for t, s in zip(titles, sent_ids)
        ]
    else:
        supporting_facts = [
            {"title": str(x[0]), "sent_id": int(x[1])} for x in (sf_raw or [])
        ]

    ctx_raw = row.get("context", {})
    if isinstance(ctx_raw, dict):
        c_titles = ctx_raw.get("title", [])
        c_sents = ctx_raw.get("sentences", [])
        context = [
            {"title": str(t), "sentences": [str(s) for s in sents]}
            for t, sents in zip(c_titles, c_sents)
        ]
    else:
        context = [
            {"title": str(x[0]), "sentences": [str(s) for s in x[1]]}
            for x in (ctx_raw or [])
        ]

    return {
        "id": str(row.get("id", "")),
        "dataset": "hotpotqa",
        "question": str(row.get("question", "")).strip(),
        "answer": str(row.get("answer", "")).strip(),
        "type": str(row.get("type", "")),
        "level": str(row.get("level", "")),
        "supporting_facts": supporting_facts,
        "context": context,
    }


def normalize_2wiki_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a 2WikiMultiHopQA row into unified KAM³-RAG format."""
    row_id = str(row.get("_id", row.get("id", "")))
    sf_raw = _parse_maybe_json(row.get("supporting_facts", []))
    if isinstance(sf_raw, dict):
        supporting_facts = [
            {"title": str(t), "sent_id": int(s)}
            for t, s in zip(sf_raw.get("title", []), sf_raw.get("sent_id", []))
        ]
    else:
        supporting_facts = [
            {"title": str(item[0]), "sent_id": int(item[1])}
            for item in (sf_raw or [])
            if isinstance(item, (list, tuple)) and len(item) >= 2
        ]

    ctx_raw = _parse_maybe_json(row.get("context", []))
    if isinstance(ctx_raw, dict):
        context = [
            {"title": str(t), "sentences": [str(s) for s in sents]}
            for t, sents in zip(ctx_raw.get("title", []), ctx_raw.get("sentences", []))
        ]
    else:
        context = [
            {"title": str(item[0]), "sentences": [str(s) for s in item[1]]}
            for item in (ctx_raw or [])
            if isinstance(item, (list, tuple)) and len(item) >= 2
        ]

    return {
        "id": row_id,
        "dataset": "2wikimultihopqa",
        "question": str(row.get("question", "")).strip(),
        "answer": str(row.get("answer", "")).strip(),
        "type": str(row.get("type", "")),
        "level": "",
        "supporting_facts": supporting_facts,
        "context": context,
    }


def verify_split_integrity(
    splits: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Verify zero ID and normalized-question overlap across splits, and non-empty labels."""
    id_sets = {k: {r["id"] for r in rows} for k, rows in splits.items()}
    q_sets = {k: {normalize_text(r["question"]) for r in rows} for k, rows in splits.items()}
    sf_title_sets = {
        k: {sf["title"] for r in rows for sf in r["supporting_facts"]}
        for k, rows in splits.items()
    }

    id_overlaps: dict[str, int] = {}
    q_overlaps: dict[str, int] = {}
    sf_title_overlaps: dict[str, int] = {}

    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pair = f"{a}_vs_{b}"
            id_overlaps[pair] = len(id_sets[a] & id_sets[b])
            q_overlaps[pair] = len(q_sets[a] & q_sets[b])
            sf_title_overlaps[pair] = len(sf_title_sets[a] & sf_title_sets[b])

    empty_answers = {
        k: sum(1 for r in rows if not r["answer"]) for k, rows in splits.items()
    }
    empty_sf = {
        k: sum(1 for r in rows if not r["supporting_facts"]) for k, rows in splits.items()
    }

    zero_id_leakage = all(v == 0 for v in id_overlaps.values())
    zero_q_leakage = all(v == 0 for v in q_overlaps.values())
    all_labeled = all(v == 0 for v in empty_answers.values())

    return {
        "passed": zero_id_leakage and zero_q_leakage and all_labeled,
        "counts": {k: len(rows) for k, rows in splits.items()},
        "id_overlaps": id_overlaps,
        "question_overlaps": q_overlaps,
        "supporting_title_overlaps": sf_title_overlaps,
        "empty_answers": empty_answers,
        "empty_supporting_facts": empty_sf,
    }


def _sample_disjoint_splits(
    train_pool: list[dict[str, Any]],
    eval_pool: list[dict[str, Any]],
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Sample deterministic train / val / test splits with zero question or ID overlap."""
    rng = random.Random(seed)

    # Shuffle eval_pool first so val and test come strictly from official dev/validation
    eval_indices = list(range(len(eval_pool)))
    rng.shuffle(eval_indices)

    seen_ids: set[str] = set()
    seen_qs: set[str] = set()
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for idx in eval_indices:
        row = eval_pool[idx]
        nq = normalize_text(row["question"])
        if not row["answer"] or row["id"] in seen_ids or nq in seen_qs:
            continue
        seen_ids.add(row["id"])
        seen_qs.add(nq)
        if len(val_rows) < n_val:
            val_rows.append(row)
        elif len(test_rows) < n_test:
            test_rows.append(row)
        if len(val_rows) == n_val and len(test_rows) == n_test:
            break

    train_indices = list(range(len(train_pool)))
    rng.shuffle(train_indices)
    train_rows: list[dict[str, Any]] = []
    for idx in train_indices:
        row = train_pool[idx]
        nq = normalize_text(row["question"])
        if not row["answer"] or row["id"] in seen_ids or nq in seen_qs:
            continue
        seen_ids.add(row["id"])
        seen_qs.add(nq)
        train_rows.append(row)
        if len(train_rows) == n_train:
            break

    return {"train": train_rows, "val": val_rows, "test": test_rows}


def _write_splits(
    out_dir: Path,
    splits: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}
    sample_ids: dict[str, list[str]] = {}

    for split_name, rows in splits.items():
        path = out_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        files_meta[split_name] = {
            "path": str(path),
            "count": len(rows),
            "sha256": sha256_file(path),
        }
        sample_ids[split_name] = [r["id"] for r in rows]

    ids_path = out_dir / "sample_ids.json"
    ids_path.write_text(json.dumps(sample_ids, indent=2), encoding="utf-8")
    return files_meta


def prepare_hotpotqa(
    out_dir: Path,
    n_train: int = 3000,
    n_val: int = 500,
    n_test: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    from datasets import load_dataset
    from huggingface_hub import dataset_info

    hf_id = "hotpotqa/hotpot_qa"
    hf_cfg = "distractor"
    try:
        revision = str(dataset_info(hf_id).sha)
    except Exception:
        revision = "unknown"

    ds_train = load_dataset(hf_id, hf_cfg, split="train")
    ds_val = load_dataset(hf_id, hf_cfg, split="validation")

    train_pool = [normalize_hotpot_row(r) for r in ds_train]
    eval_pool = [normalize_hotpot_row(r) for r in ds_val]

    splits = _sample_disjoint_splits(
        train_pool=train_pool,
        eval_pool=eval_pool,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        seed=seed,
    )
    integrity = verify_split_integrity(splits)
    files_meta = _write_splits(out_dir, splits)

    return {
        "name": "hotpotqa",
        "hf_id": hf_id,
        "hf_config": hf_cfg,
        "revision": revision,
        "seed": seed,
        "official_sizes": {"train": len(train_pool), "validation": len(eval_pool)},
        "split_note": "Pilot train sampled from official train; val and test are disjoint subsets of official validation (official test labels are hidden).",
        "integrity": integrity,
        "files": files_meta,
    }


def prepare_2wikimultihopqa(
    out_dir: Path,
    n_train: int = 3000,
    n_val: int = 500,
    n_test: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    from datasets import load_dataset
    from huggingface_hub import dataset_info

    candidates = [
        ("framolfese/2WikiMultihopQA", None),
        ("xanhho/2WikiMultihopQA", None),
    ]
    ds = None
    used_id = ""
    last_err: Exception | None = None

    for hf_id, hf_cfg in candidates:
        try:
            ds = load_dataset(hf_id, hf_cfg) if hf_cfg else load_dataset(hf_id)
            used_id = hf_id
            break
        except Exception as exc:
            last_err = exc

    if ds is None:
        raise RuntimeError(f"Could not load 2WikiMultiHopQA from HF mirrors: {last_err}")

    try:
        revision = str(dataset_info(used_id).sha)
    except Exception:
        revision = "unknown"

    val_key = "validation" if "validation" in ds else ("dev" if "dev" in ds else None)
    if "train" not in ds or val_key is None:
        raise RuntimeError(f"Unexpected 2WikiMultiHopQA splits in {used_id}: {list(ds.keys())}")

    train_pool = [normalize_2wiki_row(r) for r in ds["train"]]
    eval_pool = [normalize_2wiki_row(r) for r in ds[val_key]]

    splits = _sample_disjoint_splits(
        train_pool=train_pool,
        eval_pool=eval_pool,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        seed=seed,
    )
    integrity = verify_split_integrity(splits)
    files_meta = _write_splits(out_dir, splits)

    return {
        "name": "2wikimultihopqa",
        "hf_id": used_id,
        "hf_config": None,
        "revision": revision,
        "seed": seed,
        "official_sizes": {"train": len(train_pool), val_key: len(eval_pool)},
        "split_note": f"Pilot train sampled from official train; val and test are disjoint subsets of official {val_key} (official test labels are hidden).",
        "integrity": integrity,
        "files": files_meta,
    }
