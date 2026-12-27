"""Contract tests for leakage prevention, simulated updates, and statistical metrics."""

from __future__ import annotations

import unittest

import numpy as np

from kam3_rag.core.allocator import allocate_units, tune_thresholds_on_val
from kam3_rag.core.clustering import leiden_clustering
from kam3_rag.core.corpus import build_corpus_from_splits
from kam3_rag.core.factors import evaluate_six_factors
from kam3_rag.core.internalization import generate_training_examples
from kam3_rag.core.metrics import (
    detect_stale_answer,
    evidence_metrics,
    exact_match_score,
    mcnemar_exact_pvalue,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
    token_f1_score,
)
from kam3_rag.core.updates import build_simulated_update_schedule
from kam3_rag.demo import _make_synthetic_splits


class TestLeakageAndUpdates(unittest.TestCase):
    def test_metrics_and_statistical_tests(self):
        self.assertEqual(exact_match_score("The Paris!", "paris"), 1.0)
        self.assertAlmostEqual(token_f1_score("New York City", "New York"), 0.8, places=4)
        ev = evidence_metrics(["Alpha", "Beta"], ["alpha", "Gamma"])
        self.assertAlmostEqual(ev["recall"], 0.5)
        self.assertAlmostEqual(ev["precision"], 0.5)
        self.assertEqual(ev["sf_coverage"], 0.0)
        self.assertTrue(detect_stale_answer("Paris", "Berlin", "Paris"))
        self.assertFalse(detect_stale_answer("Berlin", "Berlin", "Paris"))
        ci = paired_bootstrap_ci([1, 1, 1, 0, 1], [0, 0, 1, 0, 0])
        self.assertGreater(ci["diff_mean"], 0.0)
        self.assertLess(paired_permutation_pvalue([1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], n_perms=500), 0.05)
        self.assertLess(mcnemar_exact_pvalue([1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]), 0.05)

    def test_zero_leakage_training_examples_and_update_schedule(self):
        train, val, test = _make_synthetic_splits()
        units, _ = build_corpus_from_splits("hotpotqa", train, val, test, seed=42)
        rng = np.random.default_rng(42)
        embs = rng.normal(size=(len(units), 32)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        clusters, edges, weights, _ = leiden_clustering(
            units, embs, semantic_threshold=0.2, min_edge_weight=0.1, seed=42
        )
        fs, cs, _ = evaluate_six_factors(units, clusters, edges, weights)
        cfg = tune_thresholds_on_val(units, clusters, fs, cs, {"parametric_budget_ratio": 0.4})
        decs, _ = allocate_units(
            "B5_kam3_rag", units, clusters, fs, cs, config=cfg, budget_limit=max(1, int(len(units) * 0.4))
        )

        exs, stats = generate_training_examples(
            units, decs, max_examples=20, examples_per_unit=1, seed=42, train_rows=train, train_qa_mix_ratio=0.70
        )
        self.assertGreater(stats["generated_examples"], 0)
        self.assertGreater(stats["train_qa_examples"], 0)
        forbidden = {r["id"] for r in val} | {r["id"] for r in test}
        for ex in exs:
            self.assertNotIn(ex.get("source_id", ""), forbidden)

        sched = build_simulated_update_schedule(test, units, num_steps=2, changes_per_step=3, retention_eval_size=4, seed=42)
        self.assertTrue(sched["is_simulated"])
        self.assertGreater(sched["total_events"], 0)
        self.assertGreater(sched["retention_count"], 0)


if __name__ == "__main__":
    unittest.main()
