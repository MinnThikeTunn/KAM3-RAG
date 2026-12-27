"""Contract tests for knowledge clustering and six-factor evaluation."""

from __future__ import annotations

import unittest

import numpy as np

from kam3_rag.core.clustering import kmeans_clustering, leiden_clustering
from kam3_rag.core.corpus import build_corpus_from_splits
from kam3_rag.core.factors import evaluate_six_factors
from kam3_rag.demo import _make_synthetic_splits


class TestClusteringAndFactors(unittest.TestCase):
    def setUp(self):
        train, val, test = _make_synthetic_splits()
        self.units, self.stats = build_corpus_from_splits("hotpotqa", train, val, test, seed=42)
        rng = np.random.default_rng(42)
        embs = rng.normal(size=(len(self.units), 32)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        if len(self.units) >= 4:
            embs[1] = embs[0] + 0.05 * rng.normal(size=32).astype(np.float32)
            embs[1] /= np.linalg.norm(embs[1])
        self.embs = embs

    def test_leiden_and_kmeans_clusters(self):
        self.assertGreater(self.stats["total_units"], 30)
        clusters, edges, weights, meta = leiden_clustering(
            self.units, self.embs, semantic_threshold=0.2, min_edge_weight=0.1, seed=42
        )
        self.assertGreater(len(clusters), 0)
        self.assertEqual(meta["num_clusters"], len(clusters))
        km_clusters, km_meta = kmeans_clustering(
            self.units, self.embs, target_cluster_size=6, edges=edges, seed=42
        )
        self.assertGreater(len(km_clusters), 0)
        self.assertEqual(km_meta["method"], "kmeans")

    def test_six_factors_distinct_and_bounded(self):
        clusters, edges, weights, _ = leiden_clustering(
            self.units, self.embs, semantic_threshold=0.2, min_edge_weight=0.1, seed=42
        )
        fact_scores, cluster_scores, diag = evaluate_six_factors(self.units, clusters, edges, weights)
        self.assertEqual(len(fact_scores), len(self.units))
        self.assertEqual(len(cluster_scores), len(clusters))
        self.assertTrue(diag["stability_volatility_distinct"])
        for fs in fact_scores.values():
            for val in fs.as_vector():
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)
            self.assertGreaterEqual(fs.retrieval_difficulty, 0.0)
            self.assertLessEqual(fs.retrieval_difficulty, 1.0)


if __name__ == "__main__":
    unittest.main()
