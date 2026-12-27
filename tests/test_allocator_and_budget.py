"""Contract tests for hierarchical knowledge allocation, eligibility, and budget caps."""

from __future__ import annotations

import unittest

import numpy as np

from kam3_rag.core.allocator import allocate_units, tune_thresholds_on_val
from kam3_rag.core.clustering import leiden_clustering
from kam3_rag.core.corpus import build_corpus_from_splits
from kam3_rag.core.factors import evaluate_six_factors
from kam3_rag.demo import _make_synthetic_splits


class TestAllocatorAndBudget(unittest.TestCase):
    def setUp(self):
        train, val, test = _make_synthetic_splits()
        self.units, _ = build_corpus_from_splits("hotpotqa", train, val, test, seed=42)
        rng = np.random.default_rng(42)
        embs = rng.normal(size=(len(self.units), 32)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        self.clusters, edges, weights, _ = leiden_clustering(
            self.units, embs, semantic_threshold=0.2, min_edge_weight=0.1, seed=42
        )
        self.fact_scores, self.cluster_scores, _ = evaluate_six_factors(
            self.units, self.clusters, edges, weights
        )
        self.tuned = tune_thresholds_on_val(
            self.units, self.clusters, self.fact_scores, self.cluster_scores, {"parametric_budget_ratio": 0.35}
        )
        self.budget = max(1, int(len(self.units) * 0.35))

    def test_all_policies_respect_budget(self):
        for policy in (
            "B1_conventional_rag",
            "B2_parametric_only",
            "B3_naive_hybrid",
            "B4_frequency_based",
            "B_retconf",
            "B_allot",
            "A8_cluster_only",
            "B_fact_only",
            "B5_kam3_rag",
            "A1_no_reusability",
            "A7_no_stability_volatility",
        ):
            decs, tel = allocate_units(
                policy,
                self.units,
                self.clusters,
                self.fact_scores,
                self.cluster_scores,
                config=self.tuned,
                budget_limit=self.budget,
            )
            self.assertEqual(len(decs), len(self.units))
            self.assertLessEqual(tel["internalized_count"], self.budget)
            if policy == "B1_conventional_rag":
                self.assertEqual(tel["internalized_count"], 0)
            for u in self.units:
                if not (u.has_provenance and u.permitted and not u.has_contradiction):
                    self.assertEqual(decs[u.unit_id].allocation, "N")


if __name__ == "__main__":
    unittest.main()
