"""Contract tests for the allocation registry, invalidation, safe-P routing, and runmark."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from kam3_rag.core.allocator import allocate_units, tune_thresholds_on_val
from kam3_rag.core.clustering import leiden_clustering
from kam3_rag.core.corpus import build_corpus_from_splits
from kam3_rag.core.factors import evaluate_six_factors
from kam3_rag.core.registry import AllocationRegistry
from kam3_rag.core.retrieval import ExternalMemoryStore
from kam3_rag.core.router import decide_query_route
from kam3_rag.core.runmark import config_fingerprint, is_complete, mark_complete, verify_or_write_identity
from kam3_rag.demo import _make_synthetic_splits


class TestRegistryAndRouter(unittest.TestCase):
    def setUp(self):
        train, val, test = _make_synthetic_splits()
        self.units, _ = build_corpus_from_splits("hotpotqa", train, val, test, seed=42)
        rng = np.random.default_rng(42)
        embs = rng.normal(size=(len(self.units), 32)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        self.embs = embs
        clusters, edges, weights, _ = leiden_clustering(
            self.units, embs, semantic_threshold=0.2, min_edge_weight=0.1, seed=42
        )
        fs, cs, _ = evaluate_six_factors(self.units, clusters, edges, weights)
        cfg = tune_thresholds_on_val(self.units, clusters, fs, cs, {"parametric_budget_ratio": 0.4})
        self.decs, _ = allocate_units(
            "B5_kam3_rag", self.units, clusters, fs, cs, config=cfg, budget_limit=max(1, int(len(self.units) * 0.4))
        )

    def test_invalidation_rank4_stale_fallback_and_safe_p(self):
        with tempfile.TemporaryDirectory() as td:
            reg = AllocationRegistry(Path(td) / "registry.sqlite")
            try:
                reg.register_decisions(
                    self.decs,
                    source_versions={u.unit_id: u.version for u in self.units},
                    adapter_version="kam3_test",
                    policy_version="B5_kam3_rag",
                )
                target = next((u for u in self.units if self.decs[u.unit_id].allocation in ("P", "H")), self.units[0])
                if self.decs[target.unit_id].allocation == "P":
                    rt_low, _, _, _ = decide_query_route(
                        [target], reg, match_scores=[0.50], trained_unit_ids={target.unit_id}, safe_p_min_score=0.80
                    )
                    self.assertEqual(rt_low, "H")
                upd = reg.apply_source_update(target.unit_id, new_version=target.version + 1, enable_invalidation=True)
                if self.decs[target.unit_id].allocation in ("P", "H"):
                    self.assertTrue(upd["invalidated"])
                    others = [u for u in self.units if u.unit_id != target.unit_id][:3]
                    rt4, _, fb4, st4 = decide_query_route([*others, target], reg)
                    self.assertEqual(rt4, "N")
                    self.assertTrue(fb4)
                    self.assertTrue(st4)
                reg.export_snapshot(Path(td) / "snapshot.json")
            finally:
                reg.close()

        store = ExternalMemoryStore(self.units, self.embs)
        dt = store.update_unit(self.units[0].unit_id, "Updated value.", new_version=99, timestamp=1)
        self.assertGreaterEqual(dt, 0.0)
        self.assertEqual(store.units[0].version, 99)

    def test_runmark_completion_and_identity_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            verify_or_write_identity(root, {"dataset": "hotpotqa", "seed": 42})
            verify_or_write_identity(root, {"dataset": "hotpotqa", "seed": 42})
            with self.assertRaises(ValueError):
                verify_or_write_identity(root, {"dataset": "2wikimultihopqa", "seed": 42})

            fp = config_fingerprint({"dataset": "hotpotqa", "seed": 42})
            run_dir = root / "B5_kam3_rag_s42"
            self.assertFalse(is_complete(run_dir, expected_fingerprint=fp))
            mark_complete(run_dir, run_id="B5_kam3_rag_s42", fingerprint=fp)
            self.assertTrue(is_complete(run_dir, expected_fingerprint=fp))
            self.assertFalse(is_complete(run_dir, expected_fingerprint="deadbeefdeadbeef"))


if __name__ == "__main__":
    unittest.main()
