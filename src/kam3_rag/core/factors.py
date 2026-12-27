"""Six-Factor Knowledge Evaluation & Redundancy Analysis.

Computes normalized vector s_i = (R_i, C_i, S_i, V_i, T_i, D_i) in [0, 1]^6
with operationally DISTINCT Stability (expected intrinsic persistence) and
Volatility (observed historical change rate).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from kam3_rag.core.schemas import FactorScores, KnowledgeCluster, KnowledgeUnit

FACTOR_NAMES = (
    "reusability",
    "cohesion",
    "stability",
    "volatility",
    "traceability",
    "change_impact",
)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _compute_dependency_blast_radius(
    n: int,
    edges: Sequence[tuple[int, int]],
    weights: Sequence[float],
) -> list[float]:
    """Compute normalized 1-hop + discounted 2-hop weighted blast radius in [0, 1]."""
    if n == 0:
        return []
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), w in zip(edges, weights):
        adj[a].append((b, float(w)))
        adj[b].append((a, float(w)))

    raw = [0.0] * n
    for i in range(n):
        one_hop = sum(w for _, w in adj[i])
        two_hop_nodes: set[int] = set()
        for nbr, _ in adj[i]:
            for nbr2, _ in adj[nbr]:
                if nbr2 != i:
                    two_hop_nodes.add(nbr2)
        raw[i] = one_hop + 0.25 * len(two_hop_nodes)

    # Use log1p + 99th-percentile normalization so a single hub node doesn't crush all others
    log_raw = np.log1p(np.array(raw, dtype=np.float64))
    scale = float(np.percentile(log_raw, 99)) if n > 10 else float(log_raw.max())
    if scale <= 1e-9:
        return [0.0] * n
    return [round(_clamp01(float(v) / scale), 4) for v in log_raw]


def evaluate_six_factors(
    units: Sequence[KnowledgeUnit],
    clusters: Sequence[KnowledgeCluster],
    edges: Sequence[tuple[int, int]],
    weights: Sequence[float],
    reuse_mu: float = 2.0,
    observation_window_T: float = 1.0,
    volatility_delta_t: float = 1.0,
    current_time: int = 0,
) -> tuple[dict[str, FactorScores], dict[str, FactorScores], dict[str, Any]]:
    """Compute fact-level and cluster-level six-factor vectors + correlation report."""
    n = len(units)
    id_to_idx = {u.unit_id: i for i, u in enumerate(units)}
    cluster_map = {c.cluster_id: c for c in clusters}
    blast = _compute_dependency_blast_radius(n, edges, weights)

    # Max dependency degree for cold-start reusability prior
    max_dep = max((len(u.dependencies) for u in units), default=1) or 1

    fact_scores: dict[str, FactorScores] = {}
    for i, u in enumerate(units):
        # 1. Reusability: 1 - exp(-u_i / (mu * T)) with weak cold-start proxy from graph degree
        usage = float(u.train_hit_count)
        if usage > 0:
            r_val = 1.0 - math.exp(-usage / max(reuse_mu * observation_window_T, 1e-6))
            conf = 0.90
        else:
            deg_proxy = len(u.dependencies) / max_dep
            r_val = 0.25 * deg_proxy
            conf = 0.55

        # 2. Cohesion: cluster-level graph cohesion inherited by unit
        cl = cluster_map.get(u.cluster_id)
        c_val = cl.cohesion if cl is not None else 0.0

        # 3. Stability: expected intrinsic persistence (domain cues + recency bonus)
        if u.update_history:
            gap = max(1, current_time - max(u.update_history))
            recency_factor = min(1.0, 0.55 + 0.04 * gap)
        else:
            recency_factor = 1.0
        s_val = _clamp01(u.intrinsic_stability * recency_factor)

        # 4. Volatility: observed empirical change rate 1 - exp(-lambda * delta_t)
        #    Strictly distinct from intrinsic_stability!
        n_changes = len(u.update_history)
        obs_span = max(12.0, float(current_time - min(u.update_history)) if u.update_history else 12.0)
        lambda_rate = (n_changes / obs_span) * 6.0  # scaled to observation window
        v_val = 1.0 - math.exp(-lambda_rate * volatility_delta_t)

        # 5. Traceability: combines source verification requirement (T_req) & provenance completeness (T_prov)
        t_prov = 1.0 if (u.has_provenance and u.source_doc_id) else 0.0
        t_req = _clamp01(u.traceability_req)
        # High traceability score signals strong need/capability for source-linked verification
        t_val = _clamp01(0.75 * t_req + 0.25 * t_prov)

        # 6. Change Impact: dependency blast radius in knowledge graph
        d_val = blast[i] if i < len(blast) else 0.0

        # Train-only retrieval difficulty signal for B_quality (zero val/test leakage)
        ret_diff = _clamp01(1.0 - float(getattr(u, "train_avg_top_score", 0.5)))

        fact_scores[u.unit_id] = FactorScores(
            reusability=round(_clamp01(r_val), 4),
            cohesion=round(_clamp01(c_val), 4),
            stability=round(_clamp01(s_val), 4),
            volatility=round(_clamp01(v_val), 4),
            traceability=round(_clamp01(t_val), 4),
            change_impact=round(_clamp01(d_val), 4),
            confidence=round(conf, 4),
            traceability_provenance=round(t_prov, 4),
            traceability_req=round(t_req, 4),
            retrieval_difficulty=round(ret_diff, 4),
        )

    # Conservative upper-quantile (p80) cluster aggregation:
    # prevents a single volatile outlier from poisoning 200 stable units in a cluster;
    # individual outliers are still caught by fact-level exception screening.
    cluster_scores: dict[str, FactorScores] = {}
    for c in clusters:
        fs_list = [fact_scores[uid] for uid in c.unit_ids if uid in fact_scores]
        if not fs_list:
            cluster_scores[c.cluster_id] = FactorScores()
            continue
        confs = [f.confidence for f in fs_list]
        conf_sum = sum(confs) or 1.0

        r_agg = sum(f.reusability * f.confidence for f in fs_list) / conf_sum
        c_agg = c.cohesion
        s_agg = sum(f.stability * f.confidence for f in fs_list) / conf_sum
        v_agg = float(np.percentile([f.volatility for f in fs_list], 80))
        t_req_agg = float(np.percentile([f.traceability_req for f in fs_list], 80))
        t_prov_agg = min(f.traceability_provenance for f in fs_list)
        t_agg = _clamp01(0.75 * t_req_agg + 0.25 * t_prov_agg)
        d_agg = float(np.percentile([f.change_impact for f in fs_list], 80))
        rd_agg = sum(f.retrieval_difficulty * f.confidence for f in fs_list) / conf_sum

        cluster_scores[c.cluster_id] = FactorScores(
            reusability=round(_clamp01(r_agg), 4),
            cohesion=round(_clamp01(c_agg), 4),
            stability=round(_clamp01(s_agg), 4),
            volatility=round(_clamp01(v_agg), 4),
            traceability=round(_clamp01(t_agg), 4),
            change_impact=round(_clamp01(d_agg), 4),
            confidence=round(sum(confs) / len(confs), 4),
            traceability_provenance=round(t_prov_agg, 4),
            traceability_req=round(t_req_agg, 4),
            retrieval_difficulty=round(_clamp01(rd_agg), 4),
        )

    report = compute_factor_diagnostics(fact_scores)
    return fact_scores, cluster_scores, report


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt((dx * dx).sum() * (dy * dy).sum()))
    if denom < 1e-12:
        return 0.0
    return float((dx * dy).sum() / denom)


def _rankdata(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(arr), dtype=np.float64)
    return ranks


def compute_factor_diagnostics(fact_scores: dict[str, FactorScores]) -> dict[str, Any]:
    """Compute summary stats and 6x6 Pearson/Spearman correlation matrix."""
    if not fact_scores:
        return {"count": 0}
    mat = np.array([fs.as_vector() for fs in fact_scores.values()], dtype=np.float64)
    stats: dict[str, dict[str, float]] = {}
    for k, name in enumerate(FACTOR_NAMES):
        col = mat[:, k]
        stats[name] = {
            "mean": round(float(col.mean()), 4),
            "std": round(float(col.std()), 4),
            "min": round(float(col.min()), 4),
            "max": round(float(col.max()), 4),
        }

    pearson: dict[str, dict[str, float]] = {}
    spearman: dict[str, dict[str, float]] = {}
    ranks = np.column_stack([_rankdata(mat[:, k]) for k in range(mat.shape[1])])
    for i, ni in enumerate(FACTOR_NAMES):
        pearson[ni] = {}
        spearman[ni] = {}
        for j, nj in enumerate(FACTOR_NAMES):
            pearson[ni][nj] = round(_pearson(mat[:, i], mat[:, j]), 4)
            spearman[ni][nj] = round(_pearson(ranks[:, i], ranks[:, j]), 4)

    sv_pearson = pearson["stability"]["volatility"]
    sv_spearman = spearman["stability"]["volatility"]
    return {
        "count": len(fact_scores),
        "factor_stats": stats,
        "pearson_correlation": pearson,
        "spearman_correlation": spearman,
        "stability_volatility_pearson": sv_pearson,
        "stability_volatility_spearman": sv_spearman,
        "stability_volatility_distinct": abs(sv_pearson) < 0.95,
    }
