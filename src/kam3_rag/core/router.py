"""Registry-Based Online Memory Router & Batched Evaluator.

Coordinates P / N / H routing across one shared 4-bit Qwen3-4B base model:
- Route N: disables LoRA adapter (clean external RAG, zero parametric contamination).
- Route P: enables LoRA adapter WITHOUT retrieval context in prompt (saves tokens & latency).
- Route H: enables LoRA adapter WITH top-k external retrieved evidence in prompt.
- Stale/rejected fallback: automatically routes to N using fresh external storage.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

from kam3_rag.core.metrics import (
    containment_accuracy,
    detect_stale_answer,
    evidence_metrics,
    exact_match_score,
    token_f1_score,
)
from kam3_rag.core.models import generate_answers_batch
from kam3_rag.core.registry import AllocationRegistry
from kam3_rag.core.retrieval import (
    ExternalMemoryStore,
    format_parametric_user_prompt,
    format_rag_user_prompt,
)
from kam3_rag.core.schemas import KnowledgeUnit, MemoryConfig, QueryTelemetry


def decide_query_route(
    matched_units: Sequence[KnowledgeUnit],
    registry: AllocationRegistry,
    force_mode: str | None = None,
    match_scores: Sequence[float] | None = None,
    trained_unit_ids: set[str] | None = None,
    safe_p_min_score: float = 0.80,
) -> tuple[MemoryConfig, list[str], bool, bool]:
    """Determine effective query route from matched KnowledgeUnits via AllocationRegistry.

    Precedence (conservative for freshness, verification, and multi-hop accuracy):
    - If stale hit triggers fallback -> `N` (fresh external evidence, adapter disabled).
    - Pure `P` (skip retrieval) is taken ONLY if both top-2 matched units are `P`,
      share the same cluster, were actually trained into the adapter (when known),
      and retrieval confidence meets `safe_p_min_score`.
    - Otherwise if any matched unit is `P` or `H` -> `H` (adapter + retrieved evidence).
    - Else if all matched units are `N` -> `N` (clean external RAG, adapter disabled).
    """
    if force_mode == "always_N":
        return "N", ["N"] * len(matched_units), False, False
    if not matched_units:
        return "N", [], False, False

    # Check stale status across ALL retrieved units (top_k), not only top-2,
    # so any query touching a recently updated/stale passage falls back to clean N.
    any_stale = False
    any_fallback = False
    for u in matched_units:
        _, fb_u, st_u = registry.effective_route(u.unit_id)
        if st_u:
            any_stale = True
        if fb_u:
            any_fallback = True

    top_units = matched_units[:2]  # Top-2 matched units dominate multi-hop query routing
    routes: list[str] = []
    for u in top_units:
        rt, _, _ = registry.effective_route(u.unit_id)
        routes.append(rt)

    if any_stale:
        return "N", routes, True, True
    if all(r == "P" for r in routes):
        if trained_unit_ids is not None:
            same_cluster = len({u.cluster_id for u in top_units if u.cluster_id}) <= 1
            all_trained = all(u.unit_id in trained_unit_ids for u in top_units)
            high_conf = (float(match_scores[0]) >= safe_p_min_score) if (match_scores and len(match_scores) > 0) else False
            if same_cluster and all_trained and high_conf:
                return "P", routes, any_fallback, False
            return "H", routes, any_fallback, False
        return "P", routes, any_fallback, False
    if all(r == "N" for r in routes):
        return "N", routes, any_fallback, False
    return "H", routes, any_fallback, False


def evaluate_queries(
    rows: Sequence[dict[str, Any]],
    store: ExternalMemoryStore,
    registry: AllocationRegistry,
    embedder: Any,
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    top_k: int = 5,
    batch_size: int = 8,
    max_new_tokens: int = 32,
    force_mode: str | None = None,
    has_adapter: bool = True,
    updated_meta_map: dict[str, dict[str, str]] | None = None,
    trained_unit_ids: set[str] | None = None,
    safe_p_min_score: float = 0.80,
) -> list[QueryTelemetry]:
    """Execute full retrieval -> registry routing -> batched generation -> telemetry scoring."""
    if not rows:
        return []

    questions = [str(r.get("question", "")) for r in rows]
    t_ret0 = time.perf_counter()
    q_vecs = embedder.encode_queries(questions)
    all_retrieved, all_scores, batch_ret_sec = store.retrieve_batch(q_vecs, top_k=top_k)
    total_ret_sec = time.perf_counter() - t_ret0
    per_q_ret_sec = total_ret_sec / len(rows)

    # Plan routes in O(|Q|) via AllocationRegistry
    t_route0 = time.perf_counter()
    route_groups: dict[MemoryConfig, list[int]] = {"N": [], "P": [], "H": []}
    route_info: list[tuple[MemoryConfig, list[str], bool, bool]] = []
    for i, ret_units in enumerate(all_retrieved):
        info = decide_query_route(
            ret_units,
            registry,
            force_mode=force_mode,
            match_scores=all_scores[i] if i < len(all_scores) else None,
            trained_unit_ids=trained_unit_ids,
            safe_p_min_score=safe_p_min_score,
        )
        route_info.append(info)
        route_groups[info[0]].append(i)
    per_q_route_sec = (time.perf_counter() - t_route0) / len(rows)

    # Execute batched generation per route (ensures adapter disabled strictly on N)
    preds_map: dict[int, tuple[str, int, int, float]] = {}

    for rt in ("N", "P", "H"):
        idxs = route_groups[rt]
        if not idxs:
            continue
        prompts: list[str] = []
        for i in idxs:
            if rt == "P":
                prompts.append(format_parametric_user_prompt(questions[i]))
            else:
                prompts.append(format_rag_user_prompt(questions[i], all_retrieved[i]))

        use_adapter = has_adapter and (rt in ("P", "H"))
        t_gen0 = time.perf_counter()
        if not use_adapter and hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                outputs = generate_answers_batch(
                    model,
                    tokenizer,
                    prompts,
                    system_prompt=system_prompt,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                    deterministic=True,
                )
        else:
            outputs = generate_answers_batch(
                model,
                tokenizer,
                prompts,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                deterministic=True,
            )
        gen_elapsed = time.perf_counter() - t_gen0
        per_q_gen = gen_elapsed / len(idxs)
        for i, (ans, in_tok, out_tok) in zip(idxs, outputs):
            preds_map[i] = (ans, in_tok, out_tok, per_q_gen)

    # Assemble QueryTelemetry with EM/F1/Evidence/Freshness metrics
    results: list[QueryTelemetry] = []
    for i, row in enumerate(rows):
        qid = str(row.get("id", f"q_{i}"))
        gold_ans = str(row.get("answer", ""))
        gold_titles = sorted({str(sf.get("title", "")) for sf in row.get("supporting_facts", []) if sf.get("title")})
        rt, routes_matched, fb, st_hit = route_info[i]
        ret_units = all_retrieved[i]
        ret_titles = [u.title for u in ret_units] if rt in ("N", "H") else []
        used_ret = rt in ("N", "H")
        used_adp = has_adapter and (rt in ("P", "H"))

        ans, in_tok, out_tok, gen_sec = preds_map[i]
        em = exact_match_score(ans, gold_ans)
        f1 = token_f1_score(ans, gold_ans)
        cont = containment_accuracy(ans, gold_ans)
        ev = evidence_metrics(ret_titles, gold_titles)

        is_upd = False
        old_ans = ""
        is_stale_ans = False
        if updated_meta_map and qid in updated_meta_map:
            is_upd = True
            old_ans = updated_meta_map[qid].get("old_answer", "")
            is_stale_ans = detect_stale_answer(ans, gold_ans, old_ans)

        results.append(
            QueryTelemetry(
                qid=qid,
                dataset=str(row.get("dataset", "")),
                question=questions[i],
                gold_answer=gold_ans,
                predicted_answer=ans,
                route=rt,
                routes_matched=routes_matched,
                retrieved_titles=ret_titles,
                gold_titles=gold_titles,
                used_adapter=used_adp,
                used_retrieval=used_ret,
                fallback_triggered=fb,
                stale_hit=st_hit,
                in_tokens=in_tok,
                out_tokens=out_tok,
                retrieval_sec=round(per_q_ret_sec if used_ret else 0.0, 5),
                routing_sec=round(per_q_route_sec, 6),
                gen_sec=round(gen_sec, 5),
                total_sec=round((per_q_ret_sec if used_ret else 0.0) + per_q_route_sec + gen_sec, 5),
                em=round(em, 4),
                f1=round(f1, 4),
                containment=round(cont, 4),
                evidence_recall=round(ev["recall"], 4),
                evidence_precision=round(ev["precision"], 4),
                sf_coverage=round(ev["sf_coverage"], 4),
                is_updated_query=is_upd,
                old_answer=old_ans,
                is_stale_answer=is_stale_ans,
            )
        )
    return results
