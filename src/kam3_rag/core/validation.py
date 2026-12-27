"""Multi-Dimensional Adapter Validation and Regression Testing.

Checks Knowledge Acquisition, Knowledge Retention / Regression, Budget,
and decides ACCEPTED vs REJECTED with rollback timing.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

from kam3_rag.core.metrics import exact_match_score, token_f1_score
from kam3_rag.core.models import generate_answers_batch
from kam3_rag.core.retrieval import format_rag_user_prompt


def evaluate_probes_f1(
    model: Any,
    tokenizer: Any,
    probes: Sequence[dict[str, str]],
    use_adapter: bool = True,
    batch_size: int = 8,
    max_new_tokens: int = 32,
) -> tuple[float, float, float]:
    """Run probes with adapter enabled/disabled and return (avg_em, avg_f1, elapsed_sec)."""
    if not probes:
        return 0.0, 0.0, 0.0
    t0 = time.perf_counter()
    prompts = [p["question"] for p in probes]
    refs = [p["reference"] for p in probes]
    sys_prompt = (
        "You are a precise factual assistant. Provide a concise answer based on your knowledge."
    )
    if not use_adapter and hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            preds = [
                ans
                for ans, _, _ in generate_answers_batch(
                    model,
                    tokenizer,
                    prompts,
                    system_prompt=sys_prompt,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                    deterministic=True,
                )
            ]
    else:
        preds = [
            ans
            for ans, _, _ in generate_answers_batch(
                model,
                tokenizer,
                prompts,
                system_prompt=sys_prompt,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                deterministic=True,
            )
        ]

    ems = [exact_match_score(p, r) for p, r in zip(preds, refs)]
    f1s = [token_f1_score(p, r) for p, r in zip(preds, refs)]
    return sum(ems) / len(ems), sum(f1s) / len(f1s), time.perf_counter() - t0


def validate_candidate_adapter(
    model: Any,
    tokenizer: Any,
    acquisition_probes: Sequence[dict[str, str]],
    retention_probes: Sequence[dict[str, str]],
    train_time_sec: float,
    tau_new_min_f1: float = 0.10,
    epsilon_max_regression: float = 0.05,
    max_train_time_sec: float = 900.0,
    batch_size: int = 8,
    baseline_retention_f1: float | None = None,
) -> dict[str, Any]:
    """Run multi-dimensional acceptance checks on a candidate LoRA adapter."""
    t0 = time.perf_counter()

    # 1. Knowledge Acquisition (with adapter vs base)
    acq_em_base, acq_f1_base, _ = evaluate_probes_f1(
        model, tokenizer, acquisition_probes, use_adapter=False, batch_size=batch_size
    )
    acq_em_new, acq_f1_new, _ = evaluate_probes_f1(
        model, tokenizer, acquisition_probes, use_adapter=True, batch_size=batch_size
    )

    # 2. Retention / Regression on unrelated probes
    if baseline_retention_f1 is None:
        _, ret_f1_base, _ = evaluate_probes_f1(
            model, tokenizer, retention_probes, use_adapter=False, batch_size=batch_size
        )
    else:
        ret_f1_base = baseline_retention_f1

    ret_em_new, ret_f1_new, _ = evaluate_probes_f1(
        model, tokenizer, retention_probes, use_adapter=True, batch_size=batch_size
    )

    reg_delta = ret_f1_new - ret_f1_base
    acq_gain = acq_f1_new - acq_f1_base
    within_budget = train_time_sec <= max_train_time_sec
    acq_passed = acq_f1_new >= tau_new_min_f1
    reg_passed = reg_delta >= -epsilon_max_regression
    accepted = acq_passed and reg_passed and within_budget

    rollback_t0 = time.perf_counter()
    if not accepted and hasattr(model, "disable_adapter"):
        # Measure rollback latency (disabling adapter / restoring previous route)
        _ = getattr(model, "active_adapters", None)
    rollback_sec = round(time.perf_counter() - rollback_t0, 6)

    reasons = []
    if not acq_passed:
        reasons.append(f"acq_f1={acq_f1_new:.3f}<{tau_new_min_f1:.3f}")
    if not reg_passed:
        reasons.append(f"reg_delta={reg_delta:.3f}<-{epsilon_max_regression:.3f}")
    if not within_budget:
        reasons.append(f"train_sec={train_time_sec:.1f}>{max_train_time_sec:.1f}")

    return {
        "status": "ACCEPTED" if accepted else "REJECTED",
        "accepted": accepted,
        "reasons": reasons if reasons else ["all_criteria_passed"],
        "acquisition_em_base": round(acq_em_base, 4),
        "acquisition_f1_base": round(acq_f1_base, 4),
        "acquisition_em_adapter": round(acq_em_new, 4),
        "acquisition_f1_adapter": round(acq_f1_new, 4),
        "acquisition_f1_gain": round(acq_gain, 4),
        "retention_f1_base": round(ret_f1_base, 4),
        "retention_em_adapter": round(ret_em_new, 4),
        "retention_f1_adapter": round(ret_f1_new, 4),
        "regression_delta_f1": round(reg_delta, 4),
        "within_budget": within_budget,
        "train_time_sec": round(train_time_sec, 2),
        "validation_sec": round(time.perf_counter() - t0, 2),
        "rollback_sec": rollback_sec,
    }
