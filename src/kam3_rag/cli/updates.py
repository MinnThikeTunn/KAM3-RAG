"""`kam3-rag updates`: controlled simulated longitudinal knowledge-update benchmark (t=0 -> 3)."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from kam3_rag.config import (
    collect_env_text,
    get_adapters_dir,
    get_cache_dir,
    get_data_dir,
    get_runs_dir,
    load_experiment_config,
)
from kam3_rag.core.allocator import allocate_units
from kam3_rag.core.clustering import leiden_clustering
from kam3_rag.core.corpus import build_corpus_from_splits
from kam3_rag.core.factors import evaluate_six_factors
from kam3_rag.core.internalization import generate_training_examples, train_qlora_adapter, unload_adapter_safely
from kam3_rag.core.metrics import aggregate_telemetry
from kam3_rag.core.models import BGEEmbedder, load_qwen_llm
from kam3_rag.core.registry import AllocationRegistry
from kam3_rag.core.retrieval import ExternalMemoryStore
from kam3_rag.core.router import evaluate_queries
from kam3_rag.core.runmark import config_fingerprint, is_complete, mark_complete, verify_or_write_identity
from kam3_rag.core.updates import build_simulated_update_schedule
from kam3_rag.datasets import get_adapter

DEFAULT_UPDATE_SYSTEMS: list[tuple[str, str, bool]] = [
    ("B1_conventional_rag", "B1_conventional_rag", False),
    ("B4_frequency_based", "B4_frequency_based", False),
    ("B_allot", "B_allot", False),
    ("A8_cluster_only", "A8_cluster_only", True),
    ("B5_kam3_no_invalidation", "B5_kam3_rag", False),
    ("B5_kam3_rag", "B5_kam3_rag", True),
]


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("updates", help="Run simulated longitudinal update benchmark (t=0 -> 3).")
    p.add_argument("--dataset", choices=("hotpotqa", "2wikimultihopqa"), default="hotpotqa")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--frozen-policy", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="Print update schedule plan without loading models.")
    p.set_defaults(func=execute)


def execute(args: argparse.Namespace) -> int:
    cfg = load_experiment_config()
    upd_cfg = cfg["updates"]
    out_root = args.output_dir or (get_runs_dir() / f"{args.dataset}_updates")
    identity = {
        "dataset": args.dataset,
        "seed": args.seed,
        "num_steps": int(upd_cfg["num_steps"]),
        "changes_per_step": int(upd_cfg["changes_per_step"]),
        "retention_eval_size": int(upd_cfg["retention_eval_size"]),
        "systems": [s[0] for s in DEFAULT_UPDATE_SYSTEMS],
    }
    fp = config_fingerprint(identity)

    if args.dry_run:
        print(f"[dry-run] dataset={args.dataset} seed={args.seed} steps={upd_cfg['num_steps']}")
        print(f"[dry-run] changes_per_step={upd_cfg['changes_per_step']} systems={[s[0] for s in DEFAULT_UPDATE_SYSTEMS]}")
        print(f"[dry-run] output_dir={out_root}")
        print(f"[dry-run] fingerprint={fp}")
        return 0

    verify_or_write_identity(out_root, identity)
    ev_cfg = cfg["evaluation"]
    val_size = int(ev_cfg["hotpotqa_val_size" if args.dataset == "hotpotqa" else "wiki2_val_size"])
    test_size = int(ev_cfg["hotpotqa_test_size" if args.dataset == "hotpotqa" else "wiki2_test_size"])

    adapter = get_adapter(args.dataset)
    train_rows, val_rows, test_rows = adapter.load_splits(get_data_dir(), val_size=val_size, test_size=test_size)
    cc = cfg["corpus"]
    units, _ = build_corpus_from_splits(
        args.dataset,
        train_rows,
        val_rows,
        test_rows,
        max_train_context_questions=int(cc["max_train_context_questions"]),
        max_corpus_units=int(cc["max_corpus_units"]),
        min_sentence_len=int(cc["min_sentence_len"]),
        seed=args.seed,
    )
    embedder = BGEEmbedder(
        model_id=cfg["models"]["embedding_model"],
        query_instruction=cfg["models"]["embedding_query_instruction"],
        batch_size=int(cc["embedding_batch_size"]),
    )
    emb_cache = get_cache_dir() / f"{args.dataset}_embs_n{len(units)}_s{args.seed}.npy"
    embeddings = np.load(emb_cache) if emb_cache.exists() else embedder.encode_passages([f"{u.title}: {u.text}" for u in units])

    cl_cfg = cfg["clustering"]
    clusters, edges, weights, _ = leiden_clustering(
        units,
        embeddings,
        alpha_semantic=float(cl_cfg["alpha_semantic"]),
        beta_entity=float(cl_cfg["beta_entity"]),
        gamma_dependency=float(cl_cfg["gamma_dependency"]),
        knn_k=int(cl_cfg["knn_k"]),
        min_edge_weight=float(cl_cfg["min_edge_weight"]),
        semantic_threshold=float(cl_cfg["semantic_threshold"]),
        resolution=float(cl_cfg["leiden_resolution"]),
        seed=args.seed,
    )
    fc_cfg = cfg["factors"]
    fact_scores, cluster_scores, _ = evaluate_six_factors(
        units,
        clusters,
        edges,
        weights,
        reuse_mu=float(fc_cfg["reuse_mu"]),
        observation_window_T=float(fc_cfg["observation_window_T"]),
        volatility_delta_t=float(fc_cfg["volatility_delta_t"]),
    )

    if args.frozen_policy and args.frozen_policy.is_file():
        frozen_alloc = json.loads(args.frozen_policy.read_text(encoding="utf-8"))
    else:
        frozen_alloc = {**cfg["allocation"], "weights": cfg["factors"]["weights"]}

    schedule = build_simulated_update_schedule(
        eval_rows=test_rows,
        units=units,
        num_steps=int(upd_cfg["num_steps"]),
        changes_per_step=int(upd_cfg["changes_per_step"]),
        retention_eval_size=int(upd_cfg["retention_eval_size"]),
        seed=args.seed,
    )
    new_texts = [ev["new_text"] for st in schedule["steps"] for ev in st["events"]]
    new_titles = [ev["title"] for st in schedule["steps"] for ev in st["events"]]
    new_embs = (
        embedder.encode_passages([f"{t}: {tx}" for t, tx in zip(new_titles, new_texts)])
        if new_texts
        else np.zeros((0, embedder.dim), dtype=np.float32)
    )
    emb_lookup: dict[str, np.ndarray] = {}
    ptr = 0
    for st in schedule["steps"]:
        for ev in st["events"]:
            emb_lookup[ev["unit_id"]] = new_embs[ptr]
            ptr += 1

    qcfg = cfg["models"]["quantization"]
    base_model, tokenizer, _ = load_qwen_llm(
        model_id=cfg["models"]["base_llm"],
        load_in_4bit=bool(qcfg["load_in_4bit"]),
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(qcfg["bnb_4bit_use_double_quant"]),
        compute_dtype_name=qcfg["bnb_4bit_compute_dtype"],
    )

    int_cfg = cfg["internalization"]
    gen_cfg = cfg["models"]["generation"]
    top_k = int(cc["retrieval_top_k"])
    budget_limit = max(1, int(len(units) * float(frozen_alloc["parametric_budget_ratio"])))
    summary_rows: list[dict[str, Any]] = []

    for sys_label, policy_key, enable_inv in DEFAULT_UPDATE_SYSTEMS:
        run_dir = out_root / sys_label
        if is_complete(run_dir, expected_fingerprint=fp) and (run_dir / "metrics.json").is_file():
            m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            summary_rows.append(m["overall_summary"])
            continue

        decs, alloc_tel = allocate_units(policy_key, units, clusters, fact_scores, cluster_scores, frozen_alloc, budget_limit)
        cloned_units = copy.deepcopy(units)
        store = ExternalMemoryStore(cloned_units, embeddings.copy(), embedder=embedder)
        model = base_model
        has_adapter = False
        trained_unit_ids: set[str] | None = None

        if alloc_tel["internalized_count"] > 0:
            examples, ex_stats = generate_training_examples(
                cloned_units,
                decs,
                max_examples=int(int_cfg["max_train_examples"]),
                examples_per_unit=int(int_cfg["examples_per_unit"]),
                seed=args.seed,
                train_rows=train_rows,
                system_prompt=gen_cfg["system_prompt"],
                train_qa_mix_ratio=float(int_cfg.get("train_qa_mix_ratio", 0.70)),
            )
            trained_unit_ids = set(ex_stats.get("trained_unit_ids", []))
            adp_dir = get_adapters_dir() / f"{args.dataset}_updates" / sys_label
            model, train_metrics = train_qlora_adapter(
                base_model=base_model,
                tokenizer=tokenizer,
                examples=examples,
                output_dir=adp_dir,
                adapter_name=sys_label,
                lora_r=int(int_cfg["lora_r"]),
                lora_alpha=int(int_cfg["lora_alpha"]),
                lora_dropout=float(int_cfg["lora_dropout"]),
                target_modules=tuple(int_cfg["target_modules"]),
                learning_rate=float(int_cfg["learning_rate"]),
                weight_decay=float(int_cfg["weight_decay"]),
                epochs=int(int_cfg["epochs"]),
                batch_size=int(int_cfg["batch_size"]),
                grad_accum_steps=int(int_cfg["grad_accum_steps"]),
                max_seq_length=int(int_cfg["max_seq_length"]),
                seed=args.seed,
            )
            has_adapter = not train_metrics.get("skipped", True)

        reg = AllocationRegistry(":memory:")
        try:
            reg.register_decisions(
                decs,
                source_versions={u.unit_id: u.version for u in cloned_units},
                adapter_version=sys_label if has_adapter else "none",
                policy_version=sys_label,
            )
            ret_t0 = aggregate_telemetry(
                [
                    t.to_dict()
                    for t in evaluate_queries(
                        schedule["retention_rows"],
                        store,
                        reg,
                        embedder,
                        model,
                        tokenizer,
                        gen_cfg["system_prompt"],
                        top_k=top_k,
                        batch_size=int(gen_cfg["batch_size"]),
                        max_new_tokens=int(gen_cfg["max_new_tokens"]),
                        force_mode="always_N" if policy_key == "B1_conventional_rag" else None,
                        has_adapter=has_adapter,
                        trained_unit_ids=trained_unit_ids,
                    )
                ]
            )
            prop_times: list[float] = []
            invalidated_total = 0
            all_updated_rows: list[dict[str, Any]] = []
            updated_meta: dict[str, dict[str, str]] = {}
            for st in schedule["steps"]:
                t_step = st["step"]
                for ev in st["events"]:
                    t0 = time.perf_counter()
                    store.update_unit(
                        ev["unit_id"],
                        ev["new_text"],
                        new_version=store.units[store.id_to_idx[ev["unit_id"]]].version + 1,
                        timestamp=t_step,
                        new_embedding=emb_lookup[ev["unit_id"]],
                    )
                    upd_res = reg.apply_source_update(
                        ev["unit_id"],
                        new_version=store.units[store.id_to_idx[ev["unit_id"]]].version,
                        dependent_ids=store.units[store.id_to_idx[ev["unit_id"]]].dependencies,
                        enable_invalidation=enable_inv,
                    )
                    prop_times.append(time.perf_counter() - t0)
                    invalidated_total += len(upd_res.get("invalidated_ids", []))
                    all_updated_rows.append(ev["updated_row"])
                    updated_meta[ev["qid"]] = {"old_answer": ev["old_answer"], "new_answer": ev["new_answer"]}

            upd_agg = aggregate_telemetry(
                [
                    t.to_dict()
                    for t in evaluate_queries(
                        all_updated_rows,
                        store,
                        reg,
                        embedder,
                        model,
                        tokenizer,
                        gen_cfg["system_prompt"],
                        top_k=top_k,
                        batch_size=int(gen_cfg["batch_size"]),
                        max_new_tokens=int(gen_cfg["max_new_tokens"]),
                        force_mode="always_N" if policy_key == "B1_conventional_rag" else None,
                        has_adapter=has_adapter,
                        updated_meta_map=updated_meta,
                        trained_unit_ids=trained_unit_ids,
                    )
                ]
            )
            ret_final = aggregate_telemetry(
                [
                    t.to_dict()
                    for t in evaluate_queries(
                        schedule["retention_rows"],
                        store,
                        reg,
                        embedder,
                        model,
                        tokenizer,
                        gen_cfg["system_prompt"],
                        top_k=top_k,
                        batch_size=int(gen_cfg["batch_size"]),
                        max_new_tokens=int(gen_cfg["max_new_tokens"]),
                        force_mode="always_N" if policy_key == "B1_conventional_rag" else None,
                        has_adapter=has_adapter,
                        trained_unit_ids=trained_unit_ids,
                    )
                ]
            )
        finally:
            reg.close()

        overall = {
            "system": sys_label,
            "invalidation_enabled": enable_inv,
            "is_simulated": True,
            "freshness": upd_agg["freshness"],
            "stale_answer_rate": upd_agg["stale_answer_rate"],
            "updated_em": upd_agg["em"],
            "updated_f1": upd_agg["f1"],
            "retention_delta_f1": round(ret_final["f1"] - ret_t0["f1"], 5),
            "fallback_rate": upd_agg["fallback_rate"],
            "avg_propagation_sec": round(sum(prop_times) / max(len(prop_times), 1), 6),
            "invalidated_entries": invalidated_total,
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(identity, sort_keys=False), encoding="utf-8")
        (run_dir / "environment.txt").write_text(collect_env_text(), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps({"overall_summary": overall}, indent=2), encoding="utf-8")
        mark_complete(run_dir, run_id=sys_label, fingerprint=fp)
        summary_rows.append(overall)

        if has_adapter:
            base_model = unload_adapter_safely(model)

    (out_root / "updates_summary.json").write_text(
        json.dumps({"is_simulated": True, "systems": summary_rows}, indent=2), encoding="utf-8"
    )
    print(f"[updates] Saved updates summary: {out_root / 'updates_summary.json'}")
    return 0
