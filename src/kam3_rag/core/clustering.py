"""Hybrid Semantic & Relationship-Based Knowledge Clustering.

- Relationship weight: w_ij = alpha * S_semantic + beta * S_entity + gamma * S_dependency
- Community detection via Leiden (igraph + leidenalg)
- Alternative clustering baseline: K-Means (ablation)
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from kam3_rag.core.schemas import KnowledgeCluster, KnowledgeUnit


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def build_knowledge_graph_edges(
    units: Sequence[KnowledgeUnit],
    embeddings: np.ndarray,
    alpha_semantic: float = 0.50,
    beta_entity: float = 0.30,
    gamma_dependency: float = 0.20,
    knn_k: int = 12,
    min_edge_weight: float = 0.35,
    semantic_threshold: float = 0.45,
) -> tuple[list[tuple[int, int]], list[float], list[float], dict[str, Any]]:
    """Build sparse weighted undirected graph edges (i, j) combining semantic, entity, and dep links."""
    n = len(units)
    if n <= 1:
        return [], [], [], {"num_nodes": n, "num_edges": 0}

    embs = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    embs_norm = embs / norms

    id_to_idx = {u.unit_id: i for i, u in enumerate(units)}
    ent_sets = [{e.lower() for e in u.entities} for u in units]
    dep_sets = [{id_to_idx[d] for d in u.dependencies if d in id_to_idx} for u in units]

    # Candidate edges from semantic top-k neighbors (via FAISS if installed, else numpy chunked)
    k = min(knn_k + 1, n)
    cand_pairs: dict[tuple[int, int], float] = {}

    try:
        import faiss  # type: ignore

        index = faiss.IndexFlatIP(embs_norm.shape[1])
        index.add(embs_norm)
        scores, indices = index.search(embs_norm, k)
        for i in range(n):
            for score, j in zip(scores[i], indices[i]):
                j_int = int(j)
                if j_int == i or j_int < 0:
                    continue
                if float(score) < semantic_threshold:
                    continue
                a, b = (i, j_int) if i < j_int else (j_int, i)
                if float(score) > cand_pairs.get((a, b), -1.0):
                    cand_pairs[(a, b)] = float(score)
    except Exception:
        # Pure-numpy fallback for local tests / CPU without FAISS
        chunk = 256
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            sims = embs_norm[start:end] @ embs_norm.T
            for offset in range(end - start):
                i = start + offset
                row = sims[offset]
                row[i] = -1.0
                top_idx = np.argpartition(row, -min(knn_k, n - 1))[-min(knn_k, n - 1) :]
                for j_int in top_idx:
                    s = float(row[j_int])
                    if s < semantic_threshold:
                        continue
                    a, b = (i, int(j_int)) if i < int(j_int) else (int(j_int), i)
                    if s > cand_pairs.get((a, b), -1.0):
                        cand_pairs[(a, b)] = s

    # Also add explicit dependency links
    for i in range(n):
        for j in dep_sets[i]:
            if j == i:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in cand_pairs:
                cand_pairs[(a, b)] = max(0.0, float(embs_norm[a] @ embs_norm[b]))

    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    sem_sims: list[float] = []
    for (a, b), s_sem in cand_pairs.items():
        s_sem_pos = max(0.0, min(1.0, s_sem))
        s_ent = _jaccard(ent_sets[a], ent_sets[b])
        s_dep = 1.0 if (b in dep_sets[a] or a in dep_sets[b]) else 0.0
        w = alpha_semantic * s_sem_pos + beta_entity * s_ent + gamma_dependency * s_dep
        if w >= min_edge_weight:
            edges.append((a, b))
            weights.append(round(float(w), 6))
            sem_sims.append(round(float(s_sem_pos), 6))

    meta = {
        "num_nodes": n,
        "num_edges": len(edges),
        "candidate_pairs": len(cand_pairs),
        "mean_edge_weight": round(sum(weights) / max(len(weights), 1), 4),
    }
    return edges, weights, sem_sims, meta


def _finalize_clusters(
    units: list[KnowledgeUnit],
    membership: Sequence[int],
    edges: Sequence[tuple[int, int]],
    sem_sims: Sequence[float],
    method: str,
) -> tuple[list[KnowledgeCluster], dict[str, Any]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(membership):
        groups[int(cid)].append(idx)

    # Map node -> cluster_int for internal edge counting
    node_to_c = [int(c) for c in membership]
    int_edges: dict[int, int] = defaultdict(int)
    int_sem_sum: dict[int, float] = defaultdict(float)
    for (a, b), s_sem in zip(edges, sem_sims):
        ca, cb = node_to_c[a], node_to_c[b]
        if ca == cb:
            int_edges[ca] += 1
            int_sem_sum[ca] += s_sem

    clusters: list[KnowledgeCluster] = []
    sizes: list[int] = []
    for sorted_idx, (cid_int, member_indices) in enumerate(sorted(groups.items(), key=lambda x: (-len(x[1]), x[0]))):
        cid = f"C{sorted_idx:04d}"
        m_size = len(member_indices)
        sizes.append(m_size)
        e_cnt = int_edges.get(cid_int, 0)
        is_singleton = m_size <= 1
        if is_singleton:
            density = 0.0
            mean_sem = 0.0
            cohesion = 0.0
        else:
            max_edges = m_size * (m_size - 1) / 2.0
            density = min(1.0, e_cnt / max(max_edges, 1.0))
            mean_sem = int_sem_sum.get(cid_int, 0.0) / max(e_cnt, 1) if e_cnt > 0 else 0.0
            cohesion = round(0.5 * density + 0.5 * mean_sem, 4)

        u_ids: list[str] = []
        has_contra = False
        for i in member_indices:
            units[i].cluster_id = cid
            u_ids.append(units[i].unit_id)
            if units[i].has_contradiction:
                has_contra = True

        clusters.append(
            KnowledgeCluster(
                cluster_id=cid,
                unit_ids=u_ids,
                cohesion=cohesion,
                internal_density=round(density, 4),
                mean_semantic_sim=round(mean_sem, 4),
                edge_count=e_cnt,
                is_singleton=is_singleton,
                has_contradiction=has_contra,
                method=method,
            )
        )

    singleton_count = sum(1 for c in clusters if c.is_singleton)
    non_singleton_cohesions = [c.cohesion for c in clusters if not c.is_singleton]
    summary = {
        "method": method,
        "num_clusters": len(clusters),
        "singleton_clusters": singleton_count,
        "mean_cluster_size": round(sum(sizes) / max(len(sizes), 1), 3),
        "max_cluster_size": max(sizes) if sizes else 0,
        "mean_cohesion_non_singleton": round(
            sum(non_singleton_cohesions) / max(len(non_singleton_cohesions), 1), 4
        ),
    }
    return clusters, summary


def leiden_clustering(
    units: list[KnowledgeUnit],
    embeddings: np.ndarray,
    alpha_semantic: float = 0.50,
    beta_entity: float = 0.30,
    gamma_dependency: float = 0.20,
    knn_k: int = 12,
    min_edge_weight: float = 0.35,
    semantic_threshold: float = 0.45,
    resolution: float = 1.0,
    seed: int = 42,
) -> tuple[list[KnowledgeCluster], list[tuple[int, int]], list[float], dict[str, Any]]:
    """Run Hybrid Graph + Leiden Community Detection."""
    edges, weights, sem_sims, graph_meta = build_knowledge_graph_edges(
        units=units,
        embeddings=embeddings,
        alpha_semantic=alpha_semantic,
        beta_entity=beta_entity,
        gamma_dependency=gamma_dependency,
        knn_k=knn_k,
        min_edge_weight=min_edge_weight,
        semantic_threshold=semantic_threshold,
    )

    n = len(units)
    if n <= 1:
        clusters, c_meta = _finalize_clusters(units, [0] * n, edges, sem_sims, method="leiden")
        return clusters, edges, weights, {**graph_meta, **c_meta}

    try:
        import igraph as ig  # type: ignore
        import leidenalg  # type: ignore

        g = ig.Graph(n=n, edges=edges, directed=False)
        if weights:
            g.es["weight"] = weights
        partition = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight" if weights else None,
            resolution_parameter=resolution,
            seed=seed,
        )
        membership = list(partition.membership)
        modularity = float(partition.modularity) if edges else 0.0
        method_used = "leiden"
    except Exception:
        # Pure-Python connected-components fallback when igraph/leidenalg not installed locally
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in edges:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        membership = [find(i) for i in range(n)]
        modularity = 0.0
        method_used = "connected_components_fallback"

    clusters, c_meta = _finalize_clusters(units, membership, edges, sem_sims, method=method_used)
    c_meta["modularity"] = round(modularity, 4)
    return clusters, edges, weights, {**graph_meta, **c_meta}


def kmeans_clustering(
    units: list[KnowledgeUnit],
    embeddings: np.ndarray,
    target_cluster_size: int = 8,
    edges: Sequence[tuple[int, int]] | None = None,
    seed: int = 42,
) -> tuple[list[KnowledgeCluster], dict[str, Any]]:
    """Alternative clustering baseline (K-Means on embeddings) for clustering ablation."""
    n = len(units)
    if n <= 1:
        return _finalize_clusters(units, [0] * n, [], [], method="kmeans")

    k = max(2, min(n, int(math.ceil(n / max(target_cluster_size, 1)))))
    embs = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs_norm = embs / np.where(norms > 1e-8, norms, 1.0)

    try:
        from sklearn.cluster import MiniBatchKMeans  # type: ignore

        km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=min(256, n), n_init=3)
        membership = km.fit_predict(embs_norm).tolist()
    except Exception:
        # Simple deterministic hash-bucket fallback if sklearn unavailable
        membership = [i % k for i in range(n)]

    use_edges = list(edges) if edges is not None else []
    sem_sims = [max(0.0, float(embs_norm[a] @ embs_norm[b])) for a, b in use_edges]
    clusters, meta = _finalize_clusters(units, membership, use_edges, sem_sims, method="kmeans")
    meta["requested_k"] = k
    return clusters, meta
