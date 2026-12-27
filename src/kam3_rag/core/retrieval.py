"""Versioned External Memory Store (FAISS + BGE) and RAG prompt formatting.

Supports live incremental unit updates for controlled longitudinal update benchmarks
and logs update propagation latency.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from kam3_rag.core.schemas import KnowledgeUnit


def format_rag_user_prompt(question: str, retrieved_units: Sequence[KnowledgeUnit], max_chars_per_unit: int = 550) -> str:
    """Format retrieved passages + question consistently across all RAG / Hybrid methods."""
    if not retrieved_units:
        return f"Question: {question.strip()}\nAnswer:"
    blocks = []
    for idx, u in enumerate(retrieved_units, start=1):
        snippet = u.text.strip()
        if len(snippet) > max_chars_per_unit:
            snippet = snippet[:max_chars_per_unit].rsplit(" ", 1)[0] + "..."
        blocks.append(f"[{idx}] {u.title}: {snippet}")
    ctx_str = "\n".join(blocks)
    return f"Context:\n{ctx_str}\n\nQuestion: {question.strip()}\nAnswer:"


def format_parametric_user_prompt(question: str) -> str:
    """Format question without external context (pure parametric route P)."""
    return f"Question: {question.strip()}\nAnswer:"


class ExternalMemoryStore:
    """Versioned dense vector store over KnowledgeUnits (FAISS IndexFlatIP + numpy fallback)."""

    def __init__(
        self,
        units: Sequence[KnowledgeUnit],
        embeddings: np.ndarray,
        embedder: Any | None = None,
    ) -> None:
        self.units: list[KnowledgeUnit] = list(units)
        self.id_to_idx: dict[str, int] = {u.unit_id: i for i, u in enumerate(self.units)}
        self.title_to_indices: dict[str, list[int]] = {}
        for i, u in enumerate(self.units):
            self.title_to_indices.setdefault(u.title.lower(), []).append(i)

        embs = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        self.embeddings: np.ndarray = (embs / np.where(norms > 1e-8, norms, 1.0)).astype(np.float32)
        self.dim: int = int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0
        self.embedder = embedder
        self._index: Any = None
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        try:
            import faiss  # type: ignore

            idx = faiss.IndexFlatIP(self.dim)
            if len(self.units) > 0:
                idx.add(self.embeddings)
            self._index = idx
        except Exception:
            self._index = None

    def search_by_vectors(self, q_vecs: np.ndarray, top_k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        k = min(top_k, len(self.units))
        if k == 0:
            return np.zeros((len(q_vecs), 0), dtype=np.float32), np.zeros((len(q_vecs), 0), dtype=np.int64)
        qv = np.asarray(q_vecs, dtype=np.float32)
        if self._index is not None:
            scores, indices = self._index.search(qv, k)
            return scores, indices
        sims = qv @ self.embeddings.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        sc = np.take_along_axis(sims, idx, axis=1)
        return sc.astype(np.float32), idx.astype(np.int64)

    def retrieve(self, q_vec: np.ndarray, top_k: int = 5) -> tuple[list[KnowledgeUnit], list[float], float]:
        t0 = time.perf_counter()
        qv = np.asarray(q_vec, dtype=np.float32).reshape(1, -1)
        scores, indices = self.search_by_vectors(qv, top_k=top_k)
        units_out: list[KnowledgeUnit] = []
        scores_out: list[float] = []
        for s, i in zip(scores[0], indices[0]):
            ii = int(i)
            if 0 <= ii < len(self.units):
                units_out.append(self.units[ii])
                scores_out.append(float(s))
        return units_out, scores_out, time.perf_counter() - t0

    def retrieve_batch(self, q_vecs: np.ndarray, top_k: int = 5) -> tuple[list[list[KnowledgeUnit]], list[list[float]], float]:
        t0 = time.perf_counter()
        scores, indices = self.search_by_vectors(q_vecs, top_k=top_k)
        all_units: list[list[KnowledgeUnit]] = []
        all_scores: list[list[float]] = []
        for row_s, row_i in zip(scores, indices):
            u_row: list[KnowledgeUnit] = []
            s_row: list[float] = []
            for s, i in zip(row_s, row_i):
                ii = int(i)
                if 0 <= ii < len(self.units):
                    u_row.append(self.units[ii])
                    s_row.append(float(s))
            all_units.append(u_row)
            all_scores.append(s_row)
        elapsed = time.perf_counter() - t0
        return all_units, all_scores, elapsed

    def update_unit(
        self,
        unit_id: str,
        new_text: str,
        new_version: int,
        timestamp: int,
        new_embedding: np.ndarray | None = None,
    ) -> float:
        """Update a KnowledgeUnit in external storage and refresh its vector embedding."""
        t0 = time.perf_counter()
        idx = self.id_to_idx.get(unit_id)
        if idx is None:
            raise KeyError(f"Unit not found in ExternalMemoryStore: {unit_id}")
        u = self.units[idx]
        u.text = new_text
        u.version = new_version
        u.timestamp = timestamp
        u.update_history.append(timestamp)
        if new_embedding is not None:
            vec = np.asarray(new_embedding, dtype=np.float32).reshape(-1)
        elif self.embedder is not None:
            vec = self.embedder.encode_passages([f"{u.title}: {new_text}"])[0]
        else:
            vec = self.embeddings[idx]
        norm = float(np.linalg.norm(vec))
        self.embeddings[idx] = vec / (norm if norm > 1e-8 else 1.0)
        self._rebuild_index()
        return time.perf_counter() - t0

    def storage_bytes_estimate(self) -> dict[str, int]:
        text_bytes = sum(len(u.title.encode("utf-8")) + len(u.text.encode("utf-8")) for u in self.units)
        vec_bytes = int(self.embeddings.nbytes)
        return {
            "text_bytes": text_bytes,
            "vector_bytes": vec_bytes,
            "total_bytes": text_bytes + vec_bytes,
        }


def populate_train_retrieval_stats(
    units: Sequence[KnowledgeUnit],
    store: ExternalMemoryStore,
    train_rows: Sequence[dict[str, Any]],
    embedder: Any,
    max_queries: int = 800,
    top_k: int = 5,
) -> None:
    """Annotate corpus units with dense-retrieval score & margin statistics strictly from `train`."""
    subset = list(train_rows)[:max_queries]
    if not subset or not units:
        return
    queries = [str(r.get("question", "")) for r in subset]
    q_vecs = embedder.encode_queries(queries)
    scores, indices = store.search_by_vectors(q_vecs, top_k=top_k)

    score_sums = np.zeros(len(units), dtype=np.float64)
    margin_sums = np.zeros(len(units), dtype=np.float64)
    counts = np.zeros(len(units), dtype=np.int64)

    for row_s, row_i in zip(scores, indices):
        if len(row_i) == 0:
            continue
        top1 = float(row_s[0])
        top2 = float(row_s[1]) if len(row_s) > 1 else 0.0
        margin = max(0.0, top1 - top2)
        for rank, idx in enumerate(row_i):
            ii = int(idx)
            if 0 <= ii < len(units):
                score_sums[ii] += float(row_s[rank])
                margin_sums[ii] += margin
                counts[ii] += 1

    for i, u in enumerate(units):
        if counts[i] > 0:
            u.train_avg_top_score = round(float(score_sums[i] / counts[i]), 4)
            u.train_avg_margin = round(float(margin_sums[i] / counts[i]), 4)
