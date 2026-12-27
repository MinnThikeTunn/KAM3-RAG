"""`kam3-rag run`: unified benchmark, ablation, and cross-dataset runner.

Supports `--dry-run`, atomic resume via `runmark`, config-identity verification,
zero-leakage assertions, and encoding survival checks (`kept >= 85%`).
"""

from __future__ import annotations

import argparse
import json
import sys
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
from kam3_rag.core.allocator import allocate_units, tune_thresholds_on_val
from kam3_rag.core.clustering import kmeans_clustering, leiden_clustering
from kam3_rag.core.corpus import build_corpus_from_splits
from kam3_rag.core.factors import evaluate_six_factors
from kam3_rag.core.internalization import (
    build_acquisition_probes,
    generate_training_examples,
    train_qlora_adapter,
    unload_adapter_safely,
)
from kam3_rag.core.metrics import aggregate_telemetry
from kam3_rag.core.models import BGEEmbedder, load_qwen_llm
from kam3_rag.core.registry import AllocationRegistry
from kam3_rag.core.retrieval import ExternalMemoryStore, populate_train_retrieval_stats
from kam3_rag.core.router import evaluate_queries
from kam3_rag.core.runmark import config_fingerprint, is_complete, mark_complete, verify_or_write_identity
from kam3_rag.core.validation import evaluate_probes_f1, validate_candidate_adapter
from kam3_rag.datasets import get_adapter

SUITE_POLICIES: dict[str, tuple[str, ...]] = {
    "main": (
        "B1_conventional_rag",
        "B2_parametric_only",
        "B3_naive_hybrid",
        "B4_frequency_based",
        "B_retconf",
        "B_allot",
        "A8_cluster_only",
        "B_fact_only",
        "B5_kam3_rag",
    ),
    "ablation": (
        "A0_full_kam3",
        "A1_no_reusability",
        "A2_no_cohesion",
        "A3_no_stability",
        "A4_no_volatility",
        "A5_no_traceability",
        "A6_no_change_impact",
        "A7_no_stability_volatility",
        "A8_cluster_only",
        "A_kmeans_clustering",
    ),
    "cross": (
        "B1_conventional_rag",
        "B4_frequency_based",
        "B_allot",
        "A8_cluster_only",
        "B5_kam3_rag",
    ),
}


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("run", help="Run KAM³-RAG main benchmark, ablations, or cross-dataset suite.")
    p.add_argument("--dataset", choices=("hotpotqa", "2wikimultihopqa"), default="hotpotqa")
    p.add_argument("--suite", choices=("main", "ablation", "cross"), default="main")
    p.add_argument("--policies", default="", help="Optional comma-separated policy list overriding --suite.")
    p.add_argument("--seeds", default="42", help="Comma-separated random seeds (e.g., 42,43,44).")
    p.add_argument("--val-size", type=int, default=None)
    p.add_argument("--test-size", type=int, default=None)
    p.add_argument("--max-train-examples", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--frozen-policy", type=Path, default=None, help="JSON file with frozen allocation thresholds.")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--dry-run", action="store_true", help="Print plan and exit without loading models.")
    p.set_defaults(func=execute)


def _parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _save_run_dir(
    out_dir: Path,
    config: dict[str, Any],
    metrics: dict[str, Any],
    predictions: list[dict[str, Any]],
    training_log: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "environment.txt").write_text(collect_env_text(), encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if training_log is not None:
        (out_dir / "training_log.txt").write_text(json.dumps(training_log, indent=2), encoding="utf-8")


def _build_retention_probes(train_rows: list[dict[str, Any]], n_probes: int, seed: int) -> list[dict[str, str]]:
    import random

    rng = random.Random(seed + 999)
    pool = [r for r in train_rows if r.get("question") and r.get("answer")]
    if len(pool) > n_probes:
        pool = rng.sample(pool, n_probes)
    return [{"question": str(r["question"]), "reference": str(r["answer"])} for r in pool]


def _prepare_state(dataset_name: str, cfg: dict[str, Any], embedder: BGEEmbedder, val_size: int, test_size: int, seed: int):
    adapter = get_adapter(dataset_name)
    train_rows, val_rows, test_rows = adapter.load_splits(get_data_dir(), val_size=val_size, test_size=test_size)
    cc = cfg["corpus"]
    units, corpus_stats = build_corpus_from_splits(
        dataset_name=dataset_name,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        max_train_context_questions=int(cc["max_train_context_questions"]),
        max_corpus_units=int(cc["max_corpus_units"]),
        min_sentence_len=int(cc["min_sentence_len"]),
        seed=seed,
    )

    cache_dir = get_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_cache = cache_dir / f"{dataset_name}_embs_n{len(units)}_s{seed}.npy"
    if emb_cache.exists():
        embeddings = np.load(emb_cache)
    else:
        passages = [f"{u.title}: {u.text}" for u in units]
        embeddings = embedder.encode_passages(passages)
        np.save(emb_cache, embeddings)

    store = ExternalMemoryStore(units, embeddings, embedder=embedder)
    populate_train_retrieval_stats(
        units=units,
        store=store,
        train_rows=train_rows,
        embedder=embedder,
        max_queries=min(600, len(train_rows)),
        top_k=int(cc["retrieval_top_k"]),
    )

    cl_cfg = cfg["clustering"]
    clusters, edges, weights, cluster_meta = leiden_clustering(
        units=units,
        embeddings=embeddings,
        alpha_semantic=float(cl_cfg["alpha_semantic"]),
        beta_entity=float(cl_cfg["beta_entity"]),
        gamma_dependency=float(cl_cfg["gamma_dependency"]),
        knn_k=int(cl_cfg["knn_k"]),
        min_edge_weight=float(cl_cfg["min_edge_weight"]),
        semantic_threshold=float(cl_cfg["semantic_threshold"]),
        resolution=float(cl_cfg["leiden_resolution"]),
        seed=seed,
    )
    fc_cfg = cfg["factors"]
    fact_scores, cluster_scores, factor_diag = evaluate_six_factors(
        units=units,
        clusters=clusters,
        edges=edges,
        weights=weights,
        reuse_mu=float(fc_cfg["reuse_mu"]),
        observation_window_T=float(fc_cfg["observation_window_T"]),
        volatility_delta_t=float(fc_cfg["volatility_delta_t"]),
    )
    return {
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "units": units,
        "embeddings": embeddings,
        "store": store,
        "corpus_stats": corpus_stats,
        "clusters": clusters,
        "edges": edges,
        "weights": weights,
        "cluster_meta": cluster_meta,
        "fact_scores": fact_scores,
        "cluster_scores": cluster_scores,
        "factor_diag": factor_diag,
    }


def execute(args: argparse.Namespace) -> int:
    cfg = load_experiment_config()
    policies = _parse_csv(args.policies) if args.policies else list(SUITE_POLICIES[args.suite])
    seeds = [int(s) for s in _parse_csv(args.seeds)]
    if not policies or not seeds:
        print("error: empty policies or seeds", file=sys.stderr)
        return 1

    ev_cfg = cfg["evaluation"]
    val_key = "hotpotqa_val_size" if args.dataset == "hotpotqa" else "wiki2_val_size"
    test_key = "hotpotqa_test_size" if args.dataset == "hotpotqa" else "wiki2_test_size"
    val_size = int(args.val_size if args.val_size is not None else ev_cfg[val_key])
    test_size = int(args.test_size if args.test_size is not None else ev_cfg[test_key])
    int_cfg = cfg["internalization"]
    max_ex = int(args.max_train_examples if args.max_train_examples is not None else int_cfg["max_train_examples"])
    epochs = int(args.epochs if args.epochs is not None else int_cfg["epochs"])
    out_root = args.output_dir or (get_runs_dir() / f"{args.dataset}_{args.suite}")

    identity = {
        "dataset": args.dataset,
        "suite": args.suite,
        "policies": policies,
        "seeds": seeds,
        "val_size": val_size,
        "test_size": test_size,
        "max_train_examples": max_ex,
        "epochs": epochs,
        "base_llm": cfg["models"]["base_llm"],
        "embedding_model": cfg["models"]["embedding_model"],
    }
    fp = config_fingerprint(identity)

    if args.dry_run:
        print(f"[dry-run] dataset={args.dataset} suite={args.suite} seeds={seeds}")
        print(f"[dry-run] val_size={val_size} test_size={test_size} max_train_examples={max_ex} epochs={epochs}")
        print(f"[dry-run] policies={policies}")
        print(f"[dry-run] output_dir={out_root}")
        print(f"[dry-run] fingerprint={fp}")
        return 0

    verify_or_write_identity(out_root, identity)

    embedder = BGEEmbedder(
        model_id=cfg["models"]["embedding_model"],
        query_instruction=cfg["models"]["embedding_query_instruction"],
        batch_size=int(cfg["corpus"]["embedding_batch_size"]),
    )
    qcfg = cfg["models"]["quantization"]
    base_model, tokenizer, llm_meta = load_qwen_llm(
        model_id=cfg["models"]["base_llm"],
        load_in_4bit=bool(qcfg["load_in_4bit"]),
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(qcfg["bnb_4bit_use_double_quant"]),
        compute_dtype_name=qcfg["bnb_4bit_compute_dtype"],
    )

    gen_cfg = cfg["models"]["generation"]
    val_cfg = cfg["validation"]
    top_k = int(cfg["corpus"]["retrieval_top_k"])
    all_runs: list[dict[str, Any]] = []

    for seed in seeds:
        state = _prepare_state(args.dataset, cfg, embedder, val_size, test_size, seed)
        if args.frozen_policy and args.frozen_policy.is_file():
            frozen_alloc = json.loads(args.frozen_policy.read_text(encoding="utf-8"))
        elif args.suite == "cross":
            frozen_alloc = {**cfg["allocation"], "weights": cfg["factors"]["weights"]}
        else:
            base_alloc = {**cfg["allocation"], "weights": cfg["factors"]["weights"]}
            frozen_alloc = tune_thresholds_on_val(
                state["units"], state["clusters"], state["fact_scores"], state["cluster_scores"], base_alloc
            )
        (out_root / "frozen_policy.json").write_text(json.dumps(frozen_alloc, indent=2), encoding="utf-8")
        (out_root / "cluster_meta.json").write_text(json.dumps(state["cluster_meta"], indent=2), encoding="utf-8")
        (out_root / "factor_diagnostics.json").write_text(json.dumps(state["factor_diag"], indent=2), encoding="utf-8")

        budget_limit = max(1, int(len(state["units"]) * float(frozen_alloc["parametric_budget_ratio"])))
        ret_probes = _build_retention_probes(state["train_rows"], int(val_cfg["n_retention_probes"]), seed)
        _, base_ret_f1, _ = evaluate_probes_f1(
            base_model, tokenizer, ret_probes, use_adapter=False, batch_size=int(gen_cfg["batch_size"])
        )

        for pol in policies:
            run_id = f"{pol}_s{seed}"
            run_dir = out_root / run_id
            if args.resume and is_complete(run_dir, expected_fingerprint=fp) and (run_dir / "metrics.json").is_file():
                print(f"[run] Skipping completed {run_id}")
                m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
                all_runs.append({"run_id": run_id, "policy": pol, "seed": seed, **m["summary"]})
                continue

            if pol == "A_kmeans_clustering":
                km_clusters, _ = kmeans_clustering(
                    state["units"],
                    state["embeddings"],
                    target_cluster_size=int(cfg["clustering"]["kmeans_target_cluster_size"]),
                    edges=state["edges"],
                    seed=seed,
                )
                fc_cfg = cfg["factors"]
                km_fs, km_cs, _ = evaluate_six_factors(
                    state["units"],
                    km_clusters,
                    state["edges"],
                    state["weights"],
                    reuse_mu=float(fc_cfg["reuse_mu"]),
                    observation_window_T=float(fc_cfg["observation_window_T"]),
                    volatility_delta_t=float(fc_cfg["volatility_delta_t"]),
                )
                decs, alloc_tel = allocate_units(
                    "B5_kam3_rag", state["units"], km_clusters, km_fs, km_cs, config=frozen_alloc, budget_limit=budget_limit
                )
            else:
                decs, alloc_tel = allocate_units(
                    pol,
                    state["units"],
                    state["clusters"],
                    state["fact_scores"],
                    state["cluster_scores"],
                    config=frozen_alloc,
                    budget_limit=budget_limit,
                )

            model = base_model
            has_adapter = False
            trained_unit_ids: set[str] | None = None
            train_metrics: dict[str, Any] = {"skipped": True, "train_sec": 0.0, "adapter_mb": 0.0}
            validation_res: dict[str, Any] = {"status": "N/A", "accepted": True}

            if alloc_tel["internalized_count"] > 0:
                examples, ex_stats = generate_training_examples(
                    state["units"],
                    decs,
                    max_examples=max_ex,
                    examples_per_unit=int(int_cfg["examples_per_unit"]),
                    seed=seed,
                    train_rows=state["train_rows"],
                    system_prompt=gen_cfg["system_prompt"],
                    train_qa_mix_ratio=float(int_cfg.get("train_qa_mix_ratio", 0.70)),
                )
                forbidden = {str(r["id"]) for r in state["val_rows"]} | {str(r["id"]) for r in state["test_rows"]}
                leaked = [ex.get("source_id") for ex in examples if ex.get("source_id") in forbidden]
                if leaked:
                    raise RuntimeError(f"LEAKAGE DETECTED in training examples for {run_id}: {leaked[:5]}")

                trained_unit_ids = set(ex_stats.get("trained_unit_ids", []))
                adp_dir = get_adapters_dir() / f"{args.dataset}_{args.suite}" / run_id
                model, train_metrics = train_qlora_adapter(
                    base_model=base_model,
                    tokenizer=tokenizer,
                    examples=examples,
                    output_dir=adp_dir,
                    adapter_name=run_id,
                    lora_r=int(int_cfg["lora_r"]),
                    lora_alpha=int(int_cfg["lora_alpha"]),
                    lora_dropout=float(int_cfg["lora_dropout"]),
                    target_modules=tuple(int_cfg["target_modules"]),
                    learning_rate=float(int_cfg["learning_rate"]),
                    weight_decay=float(int_cfg["weight_decay"]),
                    epochs=epochs,
                    batch_size=int(int_cfg["batch_size"]),
                    grad_accum_steps=int(int_cfg["grad_accum_steps"]),
                    max_seq_length=int(int_cfg["max_seq_length"]),
                    seed=seed,
                )
                kept = int(train_metrics.get("n_examples", 0))
                if kept < int(0.85 * len(examples)):
                    raise RuntimeError(f"Encoding survival check failed for {run_id}: kept={kept}/{len(examples)}")
                has_adapter = not train_metrics.get("skipped", True)
                acq_probes = build_acquisition_probes(state["units"], decs, int(val_cfg["n_acquisition_probes"]), seed)
                validation_res = validate_candidate_adapter(
                    model=model,
                    tokenizer=tokenizer,
                    acquisition_probes=acq_probes,
                    retention_probes=ret_probes,
                    train_time_sec=float(train_metrics.get("train_sec", 0.0)),
                    tau_new_min_f1=float(val_cfg["tau_new_min_f1"]),
                    epsilon_max_regression=float(val_cfg["epsilon_max_regression"]),
                    max_train_time_sec=float(val_cfg["max_train_time_sec"]),
                    batch_size=int(gen_cfg["batch_size"]),
                    baseline_retention_f1=base_ret_f1,
                )

            reg = AllocationRegistry(":memory:")
            try:
                reg.register_decisions(
                    decs,
                    source_versions={u.unit_id: u.version for u in state["units"]},
                    adapter_version=run_id if has_adapter else "none",
                    policy_version=pol,
                    validation_status=validation_res.get("status", "ACCEPTED"),
                )
                t_eval = time.perf_counter()
                telemetry = evaluate_queries(
                    rows=state["test_rows"],
                    store=state["store"],
                    registry=reg,
                    embedder=embedder,
                    model=model,
                    tokenizer=tokenizer,
                    system_prompt=gen_cfg["system_prompt"],
                    top_k=top_k,
                    batch_size=int(gen_cfg["batch_size"]),
                    max_new_tokens=int(gen_cfg["max_new_tokens"]),
                    force_mode="always_N" if pol == "B1_conventional_rag" else None,
                    has_adapter=has_adapter,
                    trained_unit_ids=trained_unit_ids,
                )
                eval_sec = round(time.perf_counter() - t_eval, 2)
            finally:
                reg.close()

            pred_dicts = [t.to_dict() for t in telemetry]
            summary = aggregate_telemetry(pred_dicts)
            metrics_payload = {
                "run_id": run_id,
                "policy": pol,
                "seed": seed,
                "dataset": args.dataset,
                "llm": llm_meta.model_id,
                "summary": summary,
                "allocation_telemetry": alloc_tel,
                "training_metrics": train_metrics,
                "validation_result": validation_res,
                "eval_sec": eval_sec,
            }
            _save_run_dir(run_dir, {**identity, "policy": pol, "seed": seed}, metrics_payload, pred_dicts, train_metrics)
            mark_complete(run_dir, run_id=run_id, fingerprint=fp)
            all_runs.append({"run_id": run_id, "policy": pol, "seed": seed, **summary})

            if has_adapter:
                base_model = unload_adapter_safely(model)

    summary_path = out_root / "benchmark_summary.json"
    summary_path.write_text(json.dumps({"identity": identity, "runs": all_runs}, indent=2), encoding="utf-8")
    print(f"[run] Saved benchmark summary: {summary_path}")
    return 0
