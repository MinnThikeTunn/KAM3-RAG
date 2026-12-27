"""Two-Stage Hierarchical Knowledge Allocation + All Baselines & Ablations.

Supports:
- B1: conventional_rag          (all N)
- B2: parametric_only           (eligible top-budget -> P, no routine retrieval)
- B3: naive_hybrid              (eligible top-budget -> H, always retrieve + adapter)
- B4: frequency_based           (rank by train access frequency -> P)
- B-RetConf: retrieval_confidence (low dense margin / hard retrieval -> H/P)
- B-ALLOT: allot_inspired       (marginal parametric benefit under budget, no cluster/maintenance factors)
- A8: cluster_only              (6-factor cluster default a_j^C, no fact exceptions)
- Fact-Only: fact_only          (6-factor independent evaluation for every fact)
- B5 / A0 / A9: kam3_rag        (6-factor hierarchical cluster default + selective fact exceptions)
- A1-A7: ablation_no_*          (drop individual factors / stability+volatility together)
"""

from __future__ import annotations

import time
from typing import Any, Sequence

from kam3_rag.core.schemas import AllocationDecision, FactorScores, KnowledgeCluster, KnowledgeUnit, MemoryConfig

DEFAULT_WEIGHTS: dict[str, float] = {
    "reusability": 0.25,
    "cohesion": 0.15,
    "stability": 0.15,
    "volatility": 0.15,
    "traceability": 0.15,
    "change_impact": 0.15,
}

ABLATION_DROP_MAP: dict[str, tuple[str, ...]] = {
    "A1_no_reusability": ("reusability",),
    "A2_no_cohesion": ("cohesion",),
    "A3_no_stability": ("stability",),
    "A4_no_volatility": ("volatility",),
    "A5_no_traceability": ("traceability",),
    "A6_no_change_impact": ("change_impact",),
    "A7_no_stability_volatility": ("stability", "volatility"),
}


def check_eligibility(unit: KnowledgeUnit) -> tuple[bool, str]:
    """Stage 1: Hard eligibility screening."""
    if not unit.has_provenance:
        return False, "missing_provenance"
    if not unit.permitted:
        return False, "governance_not_permitted"
    if unit.has_contradiction:
        return False, "unresolved_contradiction"
    if not unit.text.strip():
        return False, "empty_content"
    return True, "ok"


def renormalize_weights(
    weights: dict[str, float],
    drop_factors: Sequence[str] = (),
) -> dict[str, float]:
    kept = {k: (0.0 if k in drop_factors else max(0.0, float(v))) for k, v in weights.items()}
    total = sum(kept.values())
    if total <= 1e-12:
        n = max(1, len(kept) - len(drop_factors))
        return {k: (0.0 if k in drop_factors else 1.0 / n) for k in kept}
    return {k: v / total for k, v in kept.items()}


def compute_suitability(
    scores: FactorScores,
    weights: dict[str, float],
    drop_factors: Sequence[str] = (),
) -> float:
    """Stage 2 preliminary suitability score U_i in [0, 1]."""
    w = renormalize_weights(weights, drop_factors=drop_factors)
    # Traceability requirement slightly favors hybrid verification rather than pure parametric
    return round(
        w.get("reusability", 0.0) * scores.reusability
        + w.get("cohesion", 0.0) * scores.cohesion
        + w.get("stability", 0.0) * scores.stability
        + w.get("volatility", 0.0) * (1.0 - scores.volatility)
        + w.get("traceability", 0.0) * scores.traceability_provenance
        + w.get("change_impact", 0.0) * (1.0 - scores.change_impact),
        5,
    )


def compute_net_benefit(
    scores: FactorScores,
    suitability: float,
    use_maintenance_cost: bool = True,
) -> float:
    """Estimate net internalization utility U_i^net = B_reuse + B_quality - C_maint.

    Includes B_i^quality using train-only retrieval
    difficulty and cluster cohesion, so hard-to-retrieve cohesive clusters receive
    priority for Hybrid (H) memory coordination.
    """
    quality_benefit = 0.70 * scores.retrieval_difficulty + 0.30 * scores.cohesion
    benefit = 0.45 * suitability + 0.25 * scores.reusability + 0.30 * quality_benefit
    if not use_maintenance_cost:
        return round(benefit, 5)
    maint_cost = 0.28 * scores.volatility + 0.22 * scores.change_impact + 0.08 * (1.0 - scores.stability)
    return round(benefit - maint_cost, 5)


def _decide_config(
    scores: FactorScores,
    suitability: float,
    theta_internalize: float,
    theta_hybrid_trace: float,
    theta_hybrid_vol: float,
    use_traceability: bool = True,
    use_volatility: bool = True,
) -> MemoryConfig:
    if suitability < theta_internalize:
        return "N"
    needs_verify = use_traceability and scores.traceability_req >= theta_hybrid_trace
    is_moderately_volatile = use_volatility and scores.volatility >= theta_hybrid_vol
    if needs_verify or is_moderately_volatile:
        return "H"
    return "P"


def _apply_budget_cap(
    decisions: dict[str, AllocationDecision],
    budget_limit: int,
    rank_key_fn,
) -> None:
    """Enforce equal internalization budget |P| + |H| <= budget_limit across policies."""
    internalized = [d for d in decisions.values() if d.allocation in ("P", "H")]
    if len(internalized) <= budget_limit:
        return
    internalized.sort(key=rank_key_fn, reverse=True)
    allowed_ids = {d.unit_id for d in internalized[:budget_limit]}
    for d in decisions.values():
        if d.allocation in ("P", "H") and d.unit_id not in allowed_ids:
            d.allocation = "N"
            d.rationale = (d.rationale + "|budget_demoted_to_N").strip("|")


def allocate_units(
    policy_name: str,
    units: Sequence[KnowledgeUnit],
    clusters: Sequence[KnowledgeCluster],
    fact_scores: dict[str, FactorScores],
    cluster_scores: dict[str, FactorScores],
    config: dict[str, Any] | None = None,
    budget_limit: int | None = None,
) -> tuple[dict[str, AllocationDecision], dict[str, Any]]:
    """Run the specified allocation policy and record full efficiency telemetry."""
    t0 = time.perf_counter()
    cfg = config or {}
    weights = cfg.get("weights", DEFAULT_WEIGHTS)
    theta_int = float(cfg.get("theta_internalize", 0.48))
    theta_htrace = float(cfg.get("theta_hybrid_trace", 0.55))
    theta_hvol = float(cfg.get("theta_hybrid_vol", 0.45))
    exc_delta = float(cfg.get("exception_delta", 0.15))
    exc_vol = float(cfg.get("exception_vol_threshold", 0.50))
    exc_imp = float(cfg.get("exception_impact_threshold", 0.65))
    exc_trace = float(cfg.get("exception_trace_threshold", 0.70))
    budget_ratio = float(cfg.get("parametric_budget_ratio", 0.35))
    max_budget = budget_limit if budget_limit is not None else max(1, int(len(units) * budget_ratio))

    drop_factors = ABLATION_DROP_MAP.get(policy_name, ())
    use_trace = "traceability" not in drop_factors
    use_vol = "volatility" not in drop_factors

    decisions: dict[str, AllocationDecision] = {}
    eval_count = 0
    exception_eval_count = 0
    cluster_eval_count = 0

    unit_map = {u.unit_id: u for u in units}

    # --- B1: Conventional RAG (all N) ---
    if policy_name in ("B1_conventional_rag", "conventional_rag"):
        for u in units:
            ok, reason = check_eligibility(u)
            decisions[u.unit_id] = AllocationDecision(
                unit_id=u.unit_id,
                cluster_id=u.cluster_id,
                default_allocation="N",
                allocation="N",
                eligible=ok,
                suitability=0.0,
                net_benefit=0.0,
                is_exception=False,
                rationale="external_only_baseline",
                policy_name=policy_name,
                scores=fact_scores.get(u.unit_id, FactorScores()),
            )
            eval_count += 1

    # --- B2: Parametric-Only / B3: Naive Hybrid ---
    elif policy_name in ("B2_parametric_only", "parametric_only", "B3_naive_hybrid", "naive_hybrid"):
        target: MemoryConfig = "P" if "parametric" in policy_name else "H"
        for u in units:
            ok, reason = check_eligibility(u)
            eval_count += 1
            alloc: MemoryConfig = target if ok else "N"
            decisions[u.unit_id] = AllocationDecision(
                unit_id=u.unit_id,
                cluster_id=u.cluster_id,
                default_allocation=alloc,
                allocation=alloc,
                eligible=ok,
                suitability=1.0 if ok else 0.0,
                net_benefit=1.0 if ok else -1.0,
                is_exception=False,
                rationale=f"{policy_name}:{reason}",
                policy_name=policy_name,
                scores=fact_scores.get(u.unit_id, FactorScores()),
            )
        _apply_budget_cap(
            decisions,
            max_budget,
            rank_key_fn=lambda d: (d.scores.reusability, d.scores.cohesion, d.unit_id),
        )

    # --- B4: Frequency-Based Allocation ---
    elif policy_name in ("B4_frequency_based", "frequency_based"):
        for u in units:
            ok, reason = check_eligibility(u)
            fs = fact_scores.get(u.unit_id, FactorScores())
            eval_count += 1
            alloc = "P" if ok and (u.train_hit_count > 0 or fs.reusability >= 0.15) else "N"
            decisions[u.unit_id] = AllocationDecision(
                unit_id=u.unit_id,
                cluster_id=u.cluster_id,
                default_allocation=alloc,
                allocation=alloc,
                eligible=ok,
                suitability=fs.reusability,
                net_benefit=fs.reusability,
                is_exception=False,
                rationale=f"freq_hits={u.train_hit_count}:{reason}",
                policy_name=policy_name,
                scores=fs,
            )
        _apply_budget_cap(decisions, max_budget, rank_key_fn=lambda d: (d.suitability, d.unit_id))

    # --- B-RetConf: Retrieval-Confidence Allocation ---
    elif policy_name in ("B_retconf", "retrieval_confidence"):
        for u in units:
            ok, reason = check_eligibility(u)
            fs = fact_scores.get(u.unit_id, FactorScores())
            eval_count += 1
            # Low retrieval margin => harder to retrieve => prioritize hybrid/parametric
            hardness = 1.0 - max(0.0, min(1.0, u.train_avg_margin * 4.0))
            alloc = "H" if (ok and hardness >= 0.55) else "N"
            decisions[u.unit_id] = AllocationDecision(
                unit_id=u.unit_id,
                cluster_id=u.cluster_id,
                default_allocation=alloc,
                allocation=alloc,
                eligible=ok,
                suitability=round(hardness, 5),
                net_benefit=round(hardness, 5),
                is_exception=False,
                rationale=f"ret_hardness={hardness:.3f}:{reason}",
                policy_name=policy_name,
                scores=fs,
            )
        _apply_budget_cap(decisions, max_budget, rank_key_fn=lambda d: (d.suitability, d.unit_id))

    # --- B-ALLOT: ALLOT-Inspired Marginal-Benefit Selective LoRA ---
    elif policy_name in ("B_allot", "allot_inspired"):
        # Uses text/retrieval signals & relation degree under a fixed budget,
        # WITHOUT cluster defaults, stability/volatility, or change-impact awareness.
        for u in units:
            ok, reason = check_eligibility(u)
            fs = fact_scores.get(u.unit_id, FactorScores())
            eval_count += 1
            difficulty = 1.0 - max(0.0, min(1.0, u.train_avg_top_score))
            rel_signal = min(1.0, len(u.dependencies) / 10.0)
            marginal_val = 0.55 * fs.reusability + 0.30 * difficulty + 0.15 * rel_signal
            # ALLOT chooses among P, H, N (no maintenance penalty)
            if not ok:
                alloc = "N"
            elif marginal_val >= 0.52:
                alloc = "P"
            elif marginal_val >= 0.32:
                alloc = "H"
            else:
                alloc = "N"
            decisions[u.unit_id] = AllocationDecision(
                unit_id=u.unit_id,
                cluster_id=u.cluster_id,
                default_allocation=alloc,
                allocation=alloc,
                eligible=ok,
                suitability=round(marginal_val, 5),
                net_benefit=round(marginal_val, 5),
                is_exception=False,
                rationale=f"allot_marginal={marginal_val:.3f}:{reason}",
                policy_name=policy_name,
                scores=fs,
            )
        _apply_budget_cap(decisions, max_budget, rank_key_fn=lambda d: (d.net_benefit, d.unit_id))

    # --- Fact-Only Six-Factor Allocation ---
    elif policy_name in ("B_fact_only", "fact_only"):
        for u in units:
            ok, reason = check_eligibility(u)
            fs = fact_scores.get(u.unit_id, FactorScores())
            eval_count += 1
            suit = compute_suitability(fs, weights, drop_factors=drop_factors)
            net_b = compute_net_benefit(fs, suit, use_maintenance_cost=True)
            alloc = (
                "N"
                if not ok
                else _decide_config(fs, suit, theta_int, theta_htrace, theta_hvol, use_trace, use_vol)
            )
            decisions[u.unit_id] = AllocationDecision(
                unit_id=u.unit_id,
                cluster_id=u.cluster_id,
                default_allocation=alloc,
                allocation=alloc,
                eligible=ok,
                suitability=suit,
                net_benefit=net_b,
                is_exception=False,
                rationale=f"fact_only:suit={suit:.3f}:{reason}",
                policy_name=policy_name,
                scores=fs,
            )
        _apply_budget_cap(decisions, max_budget, rank_key_fn=lambda d: (d.net_benefit, d.suitability))

    # --- A8: Cluster-Only Six-Factor Allocation (no fact-level exceptions) ---
    elif policy_name in ("A8_cluster_only", "cluster_only"):
        for c in clusters:
            cs = cluster_scores.get(c.cluster_id, FactorScores())
            cluster_eval_count += 1
            eval_count += 1
            c_suit = compute_suitability(cs, weights, drop_factors=drop_factors)
            c_net = compute_net_benefit(cs, c_suit, use_maintenance_cost=True)
            c_elig = all(check_eligibility(unit_map[uid])[0] for uid in c.unit_ids if uid in unit_map)
            default_alloc: MemoryConfig = (
                "N"
                if not c_elig
                else _decide_config(cs, c_suit, theta_int, theta_htrace, theta_hvol, use_trace, use_vol)
            )
            for uid in c.unit_ids:
                u = unit_map.get(uid)
                if u is None:
                    continue
                fs = fact_scores.get(uid, FactorScores())
                ok, reason = check_eligibility(u)
                decisions[uid] = AllocationDecision(
                    unit_id=uid,
                    cluster_id=c.cluster_id,
                    default_allocation=default_alloc,
                    allocation=default_alloc if ok else "N",
                    eligible=ok,
                    suitability=c_suit,
                    net_benefit=c_net,
                    is_exception=False,
                    rationale=f"cluster_only:c_suit={c_suit:.3f}:{reason}",
                    policy_name=policy_name,
                    scores=fs,
                )
        _apply_budget_cap(decisions, max_budget, rank_key_fn=lambda d: (d.net_benefit, d.suitability))

    # --- B5 / A0 / A9 / A1-A7: Hierarchical KAM³-RAG (Cluster Default + Fact Exceptions) ---
    else:
        for c in clusters:
            cs = cluster_scores.get(c.cluster_id, FactorScores())
            cluster_eval_count += 1
            eval_count += 1
            c_suit = compute_suitability(cs, weights, drop_factors=drop_factors)
            c_net = compute_net_benefit(cs, c_suit, use_maintenance_cost=True)
            default_alloc = _decide_config(cs, c_suit, theta_int, theta_htrace, theta_hvol, use_trace, use_vol)

            for uid in c.unit_ids:
                u = unit_map.get(uid)
                if u is None:
                    continue
                fs = fact_scores.get(uid, FactorScores())
                ok, reason = check_eligibility(u)
                if not ok:
                    exception_eval_count += 1
                    eval_count += 1
                    decisions[uid] = AllocationDecision(
                        unit_id=uid,
                        cluster_id=c.cluster_id,
                        default_allocation=default_alloc,
                        allocation="N",
                        eligible=False,
                        suitability=0.0,
                        net_benefit=-1.0,
                        is_exception=(default_alloc != "N"),
                        exception_reason=reason,
                        rationale=f"ineligible:{reason}",
                        policy_name=policy_name,
                        scores=fs,
                    )
                    continue

                # Lightweight exception screening trigger (avoids full re-evaluation of homogeneous facts)
                flag_reasons: list[str] = []
                if use_vol and fs.volatility >= exc_vol:
                    flag_reasons.append("high_volatility")
                if fs.change_impact >= exc_imp:
                    flag_reasons.append("high_change_impact")
                if use_trace and fs.traceability_req >= exc_trace:
                    flag_reasons.append("high_traceability_req")
                if abs(fs.reusability - cs.reusability) >= exc_delta:
                    flag_reasons.append("reuse_divergence")

                if flag_reasons:
                    exception_eval_count += 1
                    eval_count += 1
                    f_suit = compute_suitability(fs, weights, drop_factors=drop_factors)
                    f_net = compute_net_benefit(fs, f_suit, use_maintenance_cost=True)
                    final_alloc = _decide_config(
                        fs, f_suit, theta_int, theta_htrace, theta_hvol, use_trace, use_vol
                    )
                    # Conservative override: volatile or high-impact facts cannot be pure P
                    if final_alloc == "P" and (
                        (use_vol and fs.volatility >= exc_vol) or fs.change_impact >= exc_imp
                    ):
                        final_alloc = "H"
                    is_exc = final_alloc != default_alloc
                    decisions[uid] = AllocationDecision(
                        unit_id=uid,
                        cluster_id=c.cluster_id,
                        default_allocation=default_alloc,
                        allocation=final_alloc,
                        eligible=True,
                        suitability=f_suit,
                        net_benefit=f_net,
                        is_exception=is_exc,
                        exception_reason=",".join(flag_reasons) if is_exc else "",
                        rationale=f"exception_eval({'/'.join(flag_reasons)}):f_suit={f_suit:.3f}",
                        policy_name=policy_name,
                        scores=fs,
                    )
                else:
                    # Inherit cluster default without full fact re-evaluation
                    decisions[uid] = AllocationDecision(
                        unit_id=uid,
                        cluster_id=c.cluster_id,
                        default_allocation=default_alloc,
                        allocation=default_alloc,
                        eligible=True,
                        suitability=c_suit,
                        net_benefit=c_net,
                        is_exception=False,
                        rationale=f"inherited_cluster_default:{default_alloc}",
                        policy_name=policy_name,
                        scores=fs,
                    )

        _apply_budget_cap(decisions, max_budget, rank_key_fn=lambda d: (d.net_benefit, d.suitability))

    elapsed = round(time.perf_counter() - t0, 5)
    counts = {"P": 0, "N": 0, "H": 0}
    exc_count = 0
    for d in decisions.values():
        counts[d.allocation] = counts.get(d.allocation, 0) + 1
        if d.is_exception:
            exc_count += 1

    telemetry = {
        "policy_name": policy_name,
        "total_units": len(units),
        "budget_limit": max_budget,
        "allocation_counts": counts,
        "internalized_count": counts["P"] + counts["H"],
        "eval_count": eval_count,
        "cluster_eval_count": cluster_eval_count,
        "exception_eval_count": exception_eval_count,
        "override_count": exc_count,
        "eval_reduction_vs_fact_only": round(1.0 - (eval_count / max(len(units), 1)), 4),
        "allocation_time_sec": elapsed,
    }
    return decisions, telemetry


def tune_thresholds_on_val(
    units: Sequence[KnowledgeUnit],
    clusters: Sequence[KnowledgeCluster],
    fact_scores: dict[str, FactorScores],
    cluster_scores: dict[str, FactorScores],
    base_config: dict[str, Any],
) -> dict[str, Any]:
    """Grid-search KAM³-RAG thresholds using corpus/eligibility proxies (zero test access).

    Targets balanced P/H/N coverage under budget while keeping volatile/high-trace
    facts out of pure parametric memory (P).
    """
    best_score = -1e9
    best_params: dict[str, Any] = dict(base_config)
    budget_limit = max(1, int(len(units) * float(base_config.get("parametric_budget_ratio", 0.35))))

    for theta_int in (0.32, 0.36, 0.40, 0.44, 0.48):
        for theta_htrace in (0.45, 0.55, 0.65):
            for theta_hvol in (0.35, 0.45, 0.55):
                cand = {
                    **base_config,
                    "theta_internalize": theta_int,
                    "theta_hybrid_trace": theta_htrace,
                    "theta_hybrid_vol": theta_hvol,
                }
                decs, tel = allocate_units(
                    "B5_kam3_rag",
                    units,
                    clusters,
                    fact_scores,
                    cluster_scores,
                    config=cand,
                    budget_limit=budget_limit,
                )
                counts = tel["allocation_counts"]
                # Prefer healthy utilization of the equal budget (0.85-1.0 of budget_limit)
                # without exposing volatile/high-traceability facts to pure parametric memory (P).
                vol_in_p = sum(
                    1
                    for d in decs.values()
                    if d.allocation == "P" and d.scores.volatility >= 0.40
                )
                trace_in_p = sum(
                    1
                    for d in decs.values()
                    if d.allocation == "P" and d.scores.traceability_req >= 0.65
                )
                p_frac = counts["P"] / max(len(units), 1)
                h_frac = counts["H"] / max(len(units), 1)
                internal_count = counts["P"] + counts["H"]
                util_ratio = internal_count / max(budget_limit, 1)
                avg_suit = (
                    sum(d.net_benefit for d in decs.values() if d.allocation in ("P", "H"))
                    / max(internal_count, 1)
                )
                obj = (
                    1.2 * avg_suit
                    + 0.55 * min(util_ratio, 1.0)
                    + 0.25 * (1.0 if p_frac >= 0.02 and h_frac >= 0.15 else 0.0)
                    - 0.02 * vol_in_p
                    - 0.015 * trace_in_p
                    + 0.15 * tel["eval_reduction_vs_fact_only"]
                )
                if obj > best_score:
                    best_score = obj
                    best_params = {**cand, "val_tuning_objective": round(obj, 4)}

    return best_params
