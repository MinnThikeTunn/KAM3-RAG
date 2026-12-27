"""Evaluation metrics, statistical tests, and multi-objective utility for KAM³-RAG."""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from typing import Any, Sequence


def normalize_answer(s: str) -> str:
    """Standard SQuAD / HotpotQA answer normalization."""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s or ""))))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def token_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def containment_accuracy(prediction: str, ground_truth: str) -> float:
    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(ground_truth)
    if not norm_gold:
        return 0.0
    return 1.0 if norm_gold in norm_pred else 0.0


def evidence_metrics(retrieved_titles: Sequence[str], gold_titles: Sequence[str]) -> dict[str, float]:
    """Compute supporting-title recall, precision, and full supporting-fact coverage."""
    gold_set = {t.strip().lower() for t in gold_titles if t}
    ret_set = {t.strip().lower() for t in retrieved_titles if t}
    if not gold_set:
        return {"recall": 1.0, "precision": 1.0 if not ret_set else 0.0, "sf_coverage": 1.0}
    if not ret_set:
        return {"recall": 0.0, "precision": 0.0, "sf_coverage": 0.0}
    hit = len(gold_set & ret_set)
    recall = hit / len(gold_set)
    precision = hit / len(ret_set)
    sf_coverage = 1.0 if gold_set.issubset(ret_set) else 0.0
    return {"recall": recall, "precision": precision, "sf_coverage": sf_coverage}


def detect_stale_answer(prediction: str, new_answer: str, old_answer: str) -> bool:
    """Return True if prediction matches the pre-update (stale) answer better than the new answer."""
    if not old_answer:
        return False
    f1_old = token_f1_score(prediction, old_answer)
    f1_new = token_f1_score(prediction, new_answer)
    em_old = exact_match_score(prediction, old_answer)
    em_new = exact_match_score(prediction, new_answer)
    if em_new > 0.5:
        return False
    if em_old > 0.5:
        return True
    return f1_old > f1_new and f1_old >= 0.5


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    n = len(values)
    mu = sum(values) / n
    if n < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    return mu, math.sqrt(var)


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap 95% confidence interval for mean(A - B)."""
    assert len(scores_a) == len(scores_b), "Paired scores must have identical length"
    n = len(scores_a)
    if n == 0:
        return {"diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    obs_mean = sum(diffs) / n
    rng = random.Random(seed)
    boot_means = []
    for _ in range(n_bootstrap):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        boot_means.append(sample_sum / n)
    boot_means.sort()
    lo_idx = int((alpha / 2.0) * n_bootstrap)
    hi_idx = min(n_bootstrap - 1, int((1.0 - alpha / 2.0) * n_bootstrap))
    return {
        "diff_mean": round(obs_mean, 5),
        "ci_low": round(boot_means[lo_idx], 5),
        "ci_high": round(boot_means[hi_idx], 5),
    }


def paired_permutation_pvalue(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_perms: int = 5000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation test p-value for mean(A - B) != 0."""
    assert len(scores_a) == len(scores_b), "Paired scores must have identical length"
    n = len(scores_a)
    if n == 0:
        return 1.0
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    obs = abs(sum(diffs) / n)
    if obs == 0.0:
        return 1.0
    rng = random.Random(seed)
    ge_count = 0
    for _ in range(n_perms):
        total = 0.0
        for d in diffs:
            total += d if rng.random() < 0.5 else -d
        if abs(total / n) >= obs - 1e-12:
            ge_count += 1
    return (ge_count + 1) / (n_perms + 1)


def mcnemar_exact_pvalue(correct_a: Sequence[float], correct_b: Sequence[float]) -> float:
    """Exact two-sided McNemar test p-value for paired binary correctness."""
    b = sum(1 for a, c in zip(correct_a, correct_b) if a >= 0.5 and c < 0.5)
    c = sum(1 for a, c2 in zip(correct_a, correct_b) if a < 0.5 and c2 >= 0.5)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Binomial tail sum: 2 * sum_{i=0..k} C(n, i) * 0.5^n
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_prob = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_prob)
    return min(1.0, 2.0 * tail)


def aggregate_telemetry(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-query telemetry records into summary metrics."""
    n = len(records)
    if n == 0:
        return {"count": 0}

    def avg(key: str) -> float:
        return sum(float(r.get(key, 0.0)) for r in records) / n

    route_counts: dict[str, int] = {"P": 0, "N": 0, "H": 0}
    for r in records:
        rt = str(r.get("route", "N"))
        route_counts[rt] = route_counts.get(rt, 0) + 1

    retrieved_count = sum(1 for r in records if r.get("used_retrieval"))
    fallback_count = sum(1 for r in records if r.get("fallback_triggered"))
    stale_hit_count = sum(1 for r in records if r.get("stale_hit"))

    updated_recs = [r for r in records if r.get("is_updated_query")]
    stale_ans_rate = (
        sum(1 for r in updated_recs if r.get("is_stale_answer")) / len(updated_recs)
        if updated_recs
        else 0.0
    )

    return {
        "count": n,
        "em": round(avg("em"), 5),
        "f1": round(avg("f1"), 5),
        "containment": round(avg("containment"), 5),
        "evidence_recall": round(avg("evidence_recall"), 5),
        "evidence_precision": round(avg("evidence_precision"), 5),
        "sf_coverage": round(avg("sf_coverage"), 5),
        "avg_in_tokens": round(avg("in_tokens"), 2),
        "avg_out_tokens": round(avg("out_tokens"), 2),
        "total_in_tokens": int(sum(int(r.get("in_tokens", 0)) for r in records)),
        "total_out_tokens": int(sum(int(r.get("out_tokens", 0)) for r in records)),
        "avg_retrieval_sec": round(avg("retrieval_sec"), 5),
        "avg_routing_sec": round(avg("routing_sec"), 6),
        "avg_gen_sec": round(avg("gen_sec"), 5),
        "avg_total_sec": round(avg("total_sec"), 5),
        "retrieval_rate": round(retrieved_count / n, 5),
        "fallback_rate": round(fallback_count / n, 5),
        "stale_hit_rate": round(stale_hit_count / n, 5),
        "stale_answer_rate": round(stale_ans_rate, 5),
        "freshness": round(1.0 - stale_ans_rate, 5),
        "route_counts": route_counts,
    }


def compute_lifecycle_utility(
    quality_f1: float,
    freshness: float,
    traceability: float,
    norm_infer_cost: float,
    norm_adapt_cost: float,
    norm_maint_cost: float,
    weights: dict[str, float] | None = None,
) -> float:
    """Compute normalized multi-objective lifecycle utility."""
    w = weights or {
        "alpha_quality": 0.40,
        "beta_freshness": 0.25,
        "gamma_traceability": 0.10,
        "lambda_infer_cost": 0.10,
        "lambda_adapt_cost": 0.08,
        "lambda_maint_cost": 0.07,
    }
    return (
        w["alpha_quality"] * quality_f1
        + w["beta_freshness"] * freshness
        + w["gamma_traceability"] * traceability
        - w["lambda_infer_cost"] * norm_infer_cost
        - w["lambda_adapt_cost"] * norm_adapt_cost
        - w["lambda_maint_cost"] * norm_maint_cost
    )
