"""Deterministic zero-GPU local demo exercising the full KAM³-RAG pipeline.

Runs knowledge clustering, six-factor evaluation, hierarchical allocation,
training example generation, and registry routing on a compact synthetic
multi-hop corpus using numpy only (no GPU, no Hugging Face downloads,
no API credentials required).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from kam3_rag.core.allocator import allocate_units, tune_thresholds_on_val
from kam3_rag.core.clustering import leiden_clustering
from kam3_rag.core.corpus import build_corpus_from_splits
from kam3_rag.core.factors import evaluate_six_factors
from kam3_rag.core.internalization import generate_training_examples
from kam3_rag.core.registry import AllocationRegistry
from kam3_rag.core.retrieval import ExternalMemoryStore
from kam3_rag.core.router import decide_query_route
from kam3_rag.core.updates import build_simulated_update_schedule


def _make_synthetic_splits() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train = [
        {
            "id": f"tr_{i}",
            "dataset": "hotpotqa",
            "question": f"Where was Entity {i} born?",
            "answer": "Paris",
            "supporting_facts": [{"title": f"Entity {i}", "sent_id": 0}],
            "context": [
                {
                    "title": f"Entity {i}",
                    "sentences": [
                        f"Entity {i} was born in Paris in 198{i % 10} and works on physics.",
                        f"The current population of District {i} is 2 million as of 2024.",
                    ],
                },
                {
                    "title": f"District {i}",
                    "sentences": [
                        f"District {i} is a historic area near Entity {i} founded in 1890.",
                    ],
                },
            ],
        }
        for i in range(30)
    ]
    val = [
        {
            "id": f"va_{i}",
            "dataset": "hotpotqa",
            "question": f"In what city was Subject {i} located?",
            "answer": "Berlin" if i % 2 == 0 else "1995",
            "supporting_facts": [{"title": f"Subject {i}", "sent_id": 0}],
            "context": [
                {
                    "title": f"Subject {i}",
                    "sentences": [
                        f"Subject {i} is located in {'Berlin' if i % 2 == 0 else '1995'} and served as a cultural center.",
                    ],
                }
            ],
        }
        for i in range(12)
    ]
    test = [
        {
            "id": f"te_{i}",
            "dataset": "hotpotqa",
            "question": f"When was Monument {i} built?",
            "answer": str(1900 + i),
            "supporting_facts": [{"title": f"Monument {i}", "sent_id": 0}],
            "context": [
                {
                    "title": f"Monument {i}",
                    "sentences": [
                        f"Monument {i} was built in {1900 + i} and currently attracts 1 million visitors.",
                    ],
                }
            ],
        }
        for i in range(12)
    ]
    return train, val, test


def run_demo(output_dir: Path | str = "runs/demo", seed: int = 42) -> dict[str, Any]:
    """Execute a complete zero-GPU KAM³-RAG synthetic demonstration."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train, val, test = _make_synthetic_splits()
    units, corpus_stats = build_corpus_from_splits("hotpotqa", train, val, test, seed=seed)

    rng = np.random.default_rng(seed)
    embs = rng.normal(size=(len(units), 32)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    # Induce a few tight semantic pairs so clustering forms non-trivial communities
    for idx in range(0, min(10, len(units) - 1), 2):
        embs[idx + 1] = embs[idx] + 0.08 * rng.normal(size=32).astype(np.float32)
        embs[idx + 1] /= np.linalg.norm(embs[idx + 1])

    clusters, edges, weights, cluster_meta = leiden_clustering(
        units, embs, semantic_threshold=0.2, min_edge_weight=0.1, seed=seed
    )
    fact_scores, cluster_scores, factor_diag = evaluate_six_factors(units, clusters, edges, weights)
    tuned = tune_thresholds_on_val(
        units, clusters, fact_scores, cluster_scores, {"parametric_budget_ratio": 0.35}
    )
    budget = max(1, int(len(units) * 0.35))

    policies = (
        "B1_conventional_rag",
        "B4_frequency_based",
        "B_allot",
        "A8_cluster_only",
        "B_fact_only",
        "B5_kam3_rag",
    )
    policy_rows: list[dict[str, Any]] = []
    kam3_decs = {}
    for pol in policies:
        decs, tel = allocate_units(
            pol, units, clusters, fact_scores, cluster_scores, config=tuned, budget_limit=budget
        )
        if pol == "B5_kam3_rag":
            kam3_decs = decs
        policy_rows.append(
            {
                "policy": pol,
                "P": tel["allocation_counts"]["P"],
                "H": tel["allocation_counts"]["H"],
                "N": tel["allocation_counts"]["N"],
                "eval_count": tel["eval_count"],
                "eval_reduction": tel["eval_reduction_vs_fact_only"],
            }
        )

    exs, ex_stats = generate_training_examples(
        units,
        kam3_decs,
        max_examples=24,
        examples_per_unit=1,
        seed=seed,
        train_rows=train,
        train_qa_mix_ratio=0.70,
    )
    forbidden = {r["id"] for r in val} | {r["id"] for r in test}
    zero_leakage = all(ex.get("source_id", "") not in forbidden for ex in exs)

    # Registry + update invalidation + full top_k stale fallback check
    with tempfile.TemporaryDirectory() as td:
        reg = AllocationRegistry(Path(td) / "registry.sqlite")
        try:
            reg.register_decisions(
                kam3_decs,
                source_versions={u.unit_id: u.version for u in units},
                adapter_version="demo_adapter",
                policy_version="kam3_rag",
            )
            target = next((u for u in units if kam3_decs[u.unit_id].allocation in ("P", "H")), units[0])
            upd = reg.apply_source_update(target.unit_id, new_version=target.version + 1, enable_invalidation=True)
            # Verify stale fallback even when stale unit appears at rank 4
            others = [u for u in units if u.unit_id != target.unit_id][:3]
            rt, _, fb, st = decide_query_route([*others, target], reg)
            reg.export_snapshot(out_dir / "registry_snapshot.json")
        finally:
            reg.close()

    store = ExternalMemoryStore(units, embs)
    sched = build_simulated_update_schedule(
        test, units, num_steps=2, changes_per_step=3, retention_eval_size=4, seed=seed
    )

    summary = {
        "demo": "KAM3-RAG synthetic zero-GPU demo",
        "seed": seed,
        "corpus_units": corpus_stats["total_units"],
        "clusters": cluster_meta["num_clusters"],
        "clustering_method": cluster_meta["method"],
        "stability_volatility_pearson": factor_diag["stability_volatility_pearson"],
        "stability_volatility_distinct": factor_diag["stability_volatility_distinct"],
        "budget_limit": budget,
        "policies": policy_rows,
        "training_examples": {
            "generated": ex_stats["generated_examples"],
            "train_qa": ex_stats["train_qa_examples"],
            "corpus": ex_stats["corpus_examples"],
            "zero_leakage_passed": zero_leakage,
        },
        "registry_update_check": {
            "invalidated": upd["invalidated"],
            "rank4_fallback_route": rt,
            "fallback_triggered": fb,
            "stale_hit": st,
        },
        "simulated_update_events": sched["total_events"],
        "store_vectors": len(store.units),
    }
    (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
