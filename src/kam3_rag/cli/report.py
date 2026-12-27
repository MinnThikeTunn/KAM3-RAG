"""`kam3-rag report`: aggregate summaries, statistical tests, and failure-case taxonomy.

Normalizes historical artifact names so generated public reports use canonical
`B5_kam3_rag` / `B_allot` identifiers cleanly.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from kam3_rag.config import get_results_dir
from kam3_rag.core.metrics import (
    compute_lifecycle_utility,
    mcnemar_exact_pvalue,
    mean_std,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
)

_ABSTAIN_RE = re.compile(
    r"\b(unknown|not provided|no such|not mentioned|cannot determine|not specified|"
    r"none of the provided|no information|not stated|n/a|unable to)\b",
    re.IGNORECASE,
)


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("report", help="Generate experiment_report.md, summary_tables.csv, and failure taxonomy.")
    p.add_argument("--results-dir", type=Path, default=None, help="Override results directory.")
    p.set_defaults(func=execute)


def _canonical_policy(raw: str, *, is_corpus_only: bool = False) -> str:
    mapping = {
        "B5_kam3_rag_v2": "B5_kam3_rag",
        "B_allot_v2": "B_allot",
    }
    if raw in mapping:
        return mapping[raw]
    if is_corpus_only and raw in ("B5_kam3_rag", "B_allot"):
        return f"{raw}_corpus_only"
    return raw


def _resolve_root(results_dir: Path, name: str) -> Path:
    base = results_dir / name
    nested = base / name
    if nested.is_dir() and any(nested.glob("*.json")):
        return nested
    return base


def _load_preds(run_dir: Path) -> dict[str, dict[str, Any]]:
    p = run_dir / "predictions.jsonl"
    if not p.exists():
        hits = list(run_dir.rglob("predictions.jsonl"))
        if not hits:
            return {}
        p = hits[0]
    out: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                out[str(row["qid"])] = row
    return out


def _group_multiseed(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_pol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        by_pol[r["policy"]].append(r)

    rows = []
    for pol, items in by_pol.items():
        em_m, em_s = mean_std([float(x["em"]) for x in items])
        f1_m, f1_s = mean_std([float(x["f1"]) for x in items])
        ev_m, _ = mean_std([float(x["evidence_recall"]) for x in items])
        ret_m, _ = mean_std([float(x["retrieval_rate"]) for x in items])
        tok_m, _ = mean_std([float(x["avg_in_tokens"]) for x in items])
        lat_m, _ = mean_std([float(x["avg_total_sec"]) for x in items])
        trn_m, _ = mean_std([float(x.get("train_sec", 0.0)) for x in items])
        evalc_m, _ = mean_std([float(x.get("eval_count", 0)) for x in items])
        adp_m, _ = mean_std([float(x.get("adapter_mb", 0.0)) for x in items])
        rows.append(
            {
                "policy": pol,
                "n_seeds": len(items),
                "em_mean": em_m,
                "em_std": em_s,
                "f1_mean": f1_m,
                "f1_std": f1_s,
                "ev_recall": ev_m,
                "retrieval_rate": ret_m,
                "avg_in_tokens": tok_m,
                "avg_total_sec": lat_m,
                "train_sec": trn_m,
                "eval_count": evalc_m,
                "adapter_mb": adp_m,
            }
        )
    return rows


def _classify_record(r: dict[str, Any]) -> str:
    em = float(r.get("em", 0.0))
    f1 = float(r.get("f1", 0.0))
    evr = float(r.get("evidence_recall", 0.0))
    cont = float(r.get("containment", 0.0))
    pred = str(r.get("predicted_answer", ""))
    if em >= 0.999:
        return "correct_em"
    if _ABSTAIN_RE.search(pred):
        return "abstention_refusal"
    if evr < 0.999:
        return "retrieval_miss"
    if cont >= 0.999 or f1 >= 0.45:
        return "span_lexical_near_miss"
    if f1 > 0.0:
        return "partial_wrong_span"
    return "multihop_reasoning_error"


def _mine_failures(results_dir: Path) -> dict[str, Any] | None:
    hp_kam_path = _resolve_root(results_dir, "hotpotqa_main_v2") / "B5_kam3_rag_v2_s42"
    hp_allot_path = _resolve_root(results_dir, "hotpotqa_allot_v2") / "B_allot_v2_s42"
    hp_b1_path = _resolve_root(results_dir, "hotpotqa_main") / "B1_conventional_rag_s42"
    if not hp_kam_path.exists():
        hp_kam_path = _resolve_root(results_dir, "hotpotqa_main") / "B5_kam3_rag_s42"
    if not hp_allot_path.exists():
        hp_allot_path = _resolve_root(results_dir, "hotpotqa_main") / "B_allot_s42"

    w_kam_path = _resolve_root(results_dir, "2wiki_main_v2") / "B5_kam3_rag_v2_s42"
    w_allot_path = _resolve_root(results_dir, "2wiki_main_v2") / "B_allot_v2_s42"

    payload: dict[str, Any] = {}
    for label, kp, ap, bp in (
        ("hotpotqa", hp_kam_path, hp_allot_path, hp_b1_path),
        ("2wikimultihopqa", w_kam_path, w_allot_path, None),
    ):
        kam_preds = _load_preds(kp) if kp.exists() else {}
        allot_preds = _load_preds(ap) if ap.exists() else {}
        b1_preds = _load_preds(bp) if (bp and bp.exists()) else {}
        if not kam_preds:
            continue
        counts: Counter[str] = Counter()
        examples: dict[str, list[dict[str, Any]]] = {}
        for qid, r in kam_preds.items():
            cat = _classify_record(r)
            counts[cat] += 1
            if cat != "correct_em" and len(examples.get(cat, [])) < 3:
                examples.setdefault(cat, []).append(
                    {
                        "qid": qid,
                        "question": r["question"],
                        "gold": r["gold_answer"],
                        "pred_kam3_rag": r["predicted_answer"],
                        "route": r["route"],
                        "ev_recall": r["evidence_recall"],
                        "f1": r["f1"],
                        "pred_allot": allot_preds[qid]["predicted_answer"] if qid in allot_preds else "",
                        "f1_allot": allot_preds[qid]["f1"] if qid in allot_preds else None,
                        "pred_b1": b1_preds[qid]["predicted_answer"] if qid in b1_preds else "",
                    }
                )
        by_route: dict[str, dict[str, Any]] = {}
        for rt in ("P", "N", "H"):
            subset = [r for r in kam_preds.values() if r["route"] == rt]
            if subset:
                by_route[rt] = {
                    "n": len(subset),
                    "em": round(sum(r["em"] for r in subset) / len(subset), 4),
                    "f1": round(sum(r["f1"] for r in subset) / len(subset), 4),
                    "ev_recall": round(sum(r["evidence_recall"] for r in subset) / len(subset), 4),
                }
        common = sorted(set(kam_preds.keys()) & set(allot_preds.keys()))
        kam_wins = [q for q in common if kam_preds[q]["f1"] > allot_preds[q]["f1"] + 0.05]
        allot_wins = [q for q in common if allot_preds[q]["f1"] > kam_preds[q]["f1"] + 0.05]
        payload[label] = {
            "n_total": len(kam_preds),
            "taxonomy_counts": dict(counts),
            "by_route": by_route,
            "head_to_head_vs_allot": {
                "kam3_rag_wins": len(kam_wins),
                "allot_wins": len(allot_wins),
                "ties": len(common) - len(kam_wins) - len(allot_wins),
            },
            "representative_examples": examples,
        }
    return payload if payload else None


def _normalize_update_row(s: dict[str, Any]) -> dict[str, Any]:
    """Read both historical (`final_*`) and canonical update summary schemas."""
    prop_ms = s.get("prop_ms_per_changed_fact")
    if prop_ms is None:
        prop_ms = float(s.get("avg_propagation_sec", 0.0)) * 1000.0
    return {
        "system": s["system"],
        "invalidation_enabled": bool(s.get("invalidation_enabled", s.get("enable_invalidation", False))),
        "freshness": float(s.get("freshness", s.get("final_freshness", 0.0))),
        "stale_answer_rate": float(s.get("stale_answer_rate", s.get("final_stale_answer_rate", 0.0))),
        "updated_em": float(s.get("updated_em", s.get("final_updated_em", 0.0))),
        "updated_f1": float(s.get("updated_f1", s.get("final_updated_f1", 0.0))),
        "retention_delta_f1": float(s.get("retention_delta_f1", 0.0)),
        "fallback_rate": float(s.get("fallback_rate", s.get("final_fallback_rate", 0.0))),
        "prop_ms": float(prop_ms),
        "invalidated_entries": int(s.get("invalidated_entries", s.get("total_invalidated_entries", 0))),
    }


def execute(args: argparse.Namespace) -> int:
    results_dir = args.results_dir or get_results_dir()
    results_dir.mkdir(parents=True, exist_ok=True)

    md_lines: list[str] = [
        "# KAM³-RAG Experimental Report",
        "",
        "Generated automatically via `kam3-rag report` from saved experiment artifacts.",
        "Reports all baselines, ablations, negative results, costs, and statistical tests transparently.",
        "",
    ]
    csv_rows: list[dict[str, Any]] = []

    hp_root = _resolve_root(results_dir, "hotpotqa_main")
    hp_sum_path = hp_root / "benchmark_summary.json"
    hp_summary = json.loads(hp_sum_path.read_text(encoding="utf-8")) if hp_sum_path.exists() else None
    upd_root = _resolve_root(results_dir, "hotpotqa_updates")
    upd_sum_path = upd_root / "updates_summary.json"
    upd_summary = json.loads(upd_sum_path.read_text(encoding="utf-8")) if upd_sum_path.exists() else None

    if hp_summary:
        # Label earlier corpus-only-trainer B5/ALLOT runs distinctly so canonical B5_kam3_rag / B_allot
        # always refer to the fair format-aligned trainer without any `_v2` suffix.
        merged_runs: list[dict[str, Any]] = []
        has_final_kam3 = (_resolve_root(results_dir, "hotpotqa_main_v2") / "B5_kam3_rag_v2_s42" / "metrics.json").exists()
        has_final_allot = (_resolve_root(results_dir, "hotpotqa_allot_v2") / "B_allot_v2_s42" / "metrics.json").exists()

        for r in hp_summary["runs"]:
            rr = dict(r)
            rr["policy"] = _canonical_policy(
                rr["policy"],
                is_corpus_only=(
                    (rr["policy"] == "B5_kam3_rag" and has_final_kam3)
                    or (rr["policy"] == "B_allot" and has_final_allot)
                ),
            )
            merged_runs.append(rr)

        def _append_metrics(metrics_path: Path, canonical_name: str) -> None:
            if metrics_path.exists():
                m = json.loads(metrics_path.read_text(encoding="utf-8"))
                merged_runs.append(
                    {
                        "run_id": m["run_id"],
                        "policy": canonical_name,
                        "seed": m["seed"],
                        **m["summary"],
                        "eval_count": m["allocation_telemetry"]["eval_count"],
                        "internalized_count": m["allocation_telemetry"]["internalized_count"],
                        "train_sec": m["training_metrics"].get("train_sec", 0.0),
                        "adapter_mb": m.get("adapter_mb", 0.0),
                        "storage_mb": m.get("storage_mb", 0.0),
                        "validation_status": m.get("validation_result", {}).get("status", "N/A"),
                    }
                )

        _append_metrics(_resolve_root(results_dir, "hotpotqa_main_v2") / "B5_kam3_rag_v2_s42" / "metrics.json", "B5_kam3_rag")
        _append_metrics(_resolve_root(results_dir, "hotpotqa_allot_v2") / "B_allot_v2_s42" / "metrics.json", "B_allot")

        ms_sum_path = _resolve_root(results_dir, "hotpotqa_multiseed_v2") / "multiseed_summary.json"
        if ms_sum_path.exists():
            ms_data = json.loads(ms_sum_path.read_text(encoding="utf-8"))
            existing_ids = {(r["policy"], r["seed"]) for r in merged_runs}
            for r in ms_data.get("runs", []):
                rr = dict(r)
                rr["policy"] = _canonical_policy(rr["policy"])
                if (rr["policy"], rr["seed"]) not in existing_ids:
                    merged_runs.append(rr)

        grouped = _group_multiseed(merged_runs)

        # Merge updates for freshness column
        merged_upd_systems: list[dict[str, Any]] = []
        upd_final_kam3 = _resolve_root(results_dir, "hotpotqa_updates_v2") / "B5_kam3_rag_v2" / "metrics.json"
        upd_final_allot = _resolve_root(results_dir, "hotpotqa_allot_v2") / "updates_B_allot_v2" / "metrics.json"
        if upd_summary:
            for s in upd_summary["systems"]:
                ss = dict(s)
                ss["system"] = _canonical_policy(
                    ss["system"],
                    is_corpus_only=(
                        (ss["system"] == "B5_kam3_rag" and upd_final_kam3.exists())
                        or (ss["system"] == "B_allot" and upd_final_allot.exists())
                    ),
                )
                merged_upd_systems.append(ss)
        if upd_final_kam3.exists():
            uv = json.loads(upd_final_kam3.read_text(encoding="utf-8"))["overall_summary"]
            uv["system"] = "B5_kam3_rag"
            merged_upd_systems.append(uv)
        if upd_final_allot.exists():
            ua = json.loads(upd_final_allot.read_text(encoding="utf-8"))["overall_summary"]
            ua["system"] = "B_allot"
            merged_upd_systems.append(ua)

        fresh_map = {s["system"]: _normalize_update_row(s)["freshness"] for s in merged_upd_systems}
        max_lat = max((r["avg_total_sec"] for r in grouped), default=1.0) or 1.0
        max_trn = max((r["train_sec"] for r in grouped), default=1.0) or 1.0
        max_eval = max((r["eval_count"] for r in grouped), default=1.0) or 1.0

        c_meta = json.loads((hp_root / "cluster_meta.json").read_text(encoding="utf-8")) if (hp_root / "cluster_meta.json").exists() else {}
        md_lines += [
            "## 1. Main Benchmark — HotpotQA (Test Set)",
            "",
            f"- **Base LLM:** `{hp_summary['llm']['model_id']}` (rev `{hp_summary['llm']['revision'][:10]}`, 4-bit NF4)",
            f"- **Test Size:** {hp_summary['test_size']} questions | **Corpus Units:** {c_meta.get('num_nodes', 'N/A')} | "
            f"**Leiden Clusters:** {c_meta.get('num_clusters', 'N/A')} (modularity `{c_meta.get('modularity', 'N/A')}`)",
            "",
            "| Policy | Seeds | EM (mean±std) | F1 (mean±std) | EvRecall | RetRate | Avg InTok | Latency (s/q) | Train (s) | Alloc Evals | Freshness* | Utility |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        order = [
            "B1_conventional_rag",
            "B2_parametric_only",
            "B3_naive_hybrid",
            "B4_frequency_based",
            "B_retconf",
            "B_allot_corpus_only",
            "B_allot",
            "A8_cluster_only",
            "B_fact_only",
            "B5_kam3_rag_corpus_only",
            "B5_kam3_rag",
        ]
        grouped_sorted = sorted(grouped, key=lambda x: order.index(x["policy"]) if x["policy"] in order else 99)
        for row in grouped_sorted:
            fresh = fresh_map.get(row["policy"], 0.65)
            util = compute_lifecycle_utility(
                quality_f1=row["f1_mean"],
                freshness=fresh,
                traceability=row["ev_recall"],
                norm_infer_cost=row["avg_total_sec"] / max_lat,
                norm_adapt_cost=row["train_sec"] / max_trn,
                norm_maint_cost=row["eval_count"] / max_eval,
            )
            em_str = f"{row['em_mean']:.4f}±{row['em_std']:.4f}" if row["n_seeds"] > 1 else f"{row['em_mean']:.4f}"
            f1_str = f"{row['f1_mean']:.4f}±{row['f1_std']:.4f}" if row["n_seeds"] > 1 else f"{row['f1_mean']:.4f}"
            fresh_str = f"{fresh:.3f}" if row["policy"] in fresh_map else "N/A"
            md_lines.append(
                f"| `{row['policy']}` | {row['n_seeds']} | {em_str} | {f1_str} | {row['ev_recall']:.4f} | "
                f"{row['retrieval_rate']:.2f} | {row['avg_in_tokens']:.0f} | {row['avg_total_sec']:.3f} | "
                f"{row['train_sec']:.1f} | {int(round(row['eval_count']))} | {fresh_str} | **{util:.4f}** |"
            )
            csv_rows.append(
                {
                    "suite": "hotpotqa_main",
                    "policy": row["policy"],
                    "n_seeds": row["n_seeds"],
                    "em_mean": round(row["em_mean"], 5),
                    "em_std": round(row["em_std"], 5),
                    "f1_mean": round(row["f1_mean"], 5),
                    "f1_std": round(row["f1_std"], 5),
                    "ev_recall": round(row["ev_recall"], 5),
                    "retrieval_rate": round(row["retrieval_rate"], 4),
                    "avg_in_tokens": round(row["avg_in_tokens"], 2),
                    "avg_total_sec": round(row["avg_total_sec"], 4),
                    "train_sec": round(row["train_sec"], 2),
                    "eval_count": int(round(row["eval_count"])),
                    "freshness": round(fresh, 4) if row["policy"] in fresh_map else "",
                    "utility": round(util, 5),
                }
            )
        md_lines += ["", "*Freshness is taken from the simulated controlled longitudinal update experiment (Section 4).*", ""]

        # Paired statistical tests (seed=42)
        ref_dir = _resolve_root(results_dir, "hotpotqa_main_v2") / "B5_kam3_rag_v2_s42"
        if not ref_dir.exists():
            ref_dir = hp_root / "B5_kam3_rag_s42"
        ref_preds = _load_preds(ref_dir)
        if ref_preds:
            md_lines += [
                "### 1.1 Statistical Significance Tests (HotpotQA, `seed=42`, `B5_kam3_rag` vs. Competitors)",
                "",
                "| Comparator | ΔF1 (KAM³-RAG − Base) | 95% Bootstrap CI | Perm p (F1) | McNemar p (EM) |",
                "|---|---:|---|---:|---:|",
            ]
            comparators: list[tuple[str, Path]] = []
            if has_final_allot:
                comparators.append(("B_allot", _resolve_root(results_dir, "hotpotqa_allot_v2") / "B_allot_v2_s42"))
                comparators.append(("B_allot_corpus_only", hp_root / "B_allot_s42"))
            else:
                comparators.append(("B_allot", hp_root / "B_allot_s42"))
            for p_name in (
                "B1_conventional_rag",
                "B2_parametric_only",
                "B3_naive_hybrid",
                "B4_frequency_based",
                "B_retconf",
                "A8_cluster_only",
                "B_fact_only",
            ):
                comparators.append((p_name, hp_root / f"{p_name}_s42"))
            if has_final_kam3:
                comparators.append(("B5_kam3_rag_corpus_only", hp_root / "B5_kam3_rag_s42"))

            for label, b_dir in comparators:
                b_preds = _load_preds(b_dir)
                common = sorted(set(ref_preds.keys()) & set(b_preds.keys()))
                if not common:
                    continue
                f1_a = [float(ref_preds[q]["f1"]) for q in common]
                f1_b = [float(b_preds[q]["f1"]) for q in common]
                em_a = [float(ref_preds[q]["em"]) for q in common]
                em_b = [float(b_preds[q]["em"]) for q in common]
                ci = paired_bootstrap_ci(f1_a, f1_b, n_bootstrap=2000, seed=42)
                p_perm = paired_permutation_pvalue(f1_a, f1_b, n_perms=5000, seed=42)
                p_mc = mcnemar_exact_pvalue(em_a, em_b)
                md_lines.append(
                    f"| `{label}` | {ci['diff_mean']:+.4f} | [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] | "
                    f"{p_perm:.4f} | {p_mc:.4f} |"
                )
            md_lines.append("")

        # Six-Factor Diagnostics
        fdiag_path = hp_root / "factor_diagnostics.json"
        if fdiag_path.exists():
            fd = json.loads(fdiag_path.read_text(encoding="utf-8"))
            md_lines += [
                "### 1.2 Six-Factor Diagnostics & Stability vs. Volatility Check",
                "",
                f"- **Stability–Volatility Pearson r:** `{fd['stability_volatility_pearson']}` "
                f"(Spearman `{fd['stability_volatility_spearman']}`, distinct=`{fd['stability_volatility_distinct']}`)",
                "",
                "| Factor | Mean | Std | Min | Max |",
                "|---|---:|---:|---:|---:|",
            ]
            for fn, st in fd["factor_stats"].items():
                md_lines.append(f"| `{fn}` | {st['mean']:.4f} | {st['std']:.4f} | {st['min']:.4f} | {st['max']:.4f} |")
            md_lines.append("")

    # 2. Ablations
    ab_root = _resolve_root(results_dir, "hotpotqa_ablations")
    ab_sum_path = ab_root / "ablations_summary.json"
    if ab_sum_path.exists():
        ab = json.loads(ab_sum_path.read_text(encoding="utf-8"))
        base_f1 = next((float(r["f1"]) for r in ab["variants"] if r["variant"] == "A0_full_kam3"), 0.0)
        md_lines += [
            "## 2. Ablation Studies — HotpotQA (A0–A8 + K-Means vs. Leiden)",
            "",
            "| Variant | EM | F1 | ΔF1 vs. A0 | EvRecall | RetRate | Alloc Evals | Overrides | Train (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in ab["variants"]:
            df1 = float(r["f1"]) - base_f1
            md_lines.append(
                f"| `{r['variant']}` | {r['em']:.4f} | {r['f1']:.4f} | {df1:+.4f} | {r['evidence_recall']:.4f} | "
                f"{r['retrieval_rate']:.2f} | {r['eval_count']} | {r['override_count']} | {r['train_sec']:.1f} |"
            )
            csv_rows.append(
                {
                    "suite": "hotpotqa_ablations",
                    "policy": r["variant"],
                    "n_seeds": 1,
                    "em_mean": r["em"],
                    "em_std": 0.0,
                    "f1_mean": r["f1"],
                    "f1_std": 0.0,
                    "ev_recall": r["evidence_recall"],
                    "retrieval_rate": r["retrieval_rate"],
                    "avg_in_tokens": r.get("avg_in_tokens", ""),
                    "avg_total_sec": r.get("avg_total_sec", ""),
                    "train_sec": r["train_sec"],
                    "eval_count": r["eval_count"],
                    "freshness": "",
                    "utility": "",
                }
            )
        md_lines.append("")

    # 3. Cross-Dataset Generalization — 2WikiMultiHopQA
    w2_root = _resolve_root(results_dir, "2wiki_main_v2")
    w2_sum_path = w2_root / "benchmark_summary.json"
    if w2_sum_path.exists():
        w2 = json.loads(w2_sum_path.read_text(encoding="utf-8"))
        cm = w2.get("cluster_meta", {})
        md_lines += [
            "## 3. Cross-Dataset Generalization — 2WikiMultiHopQA (Frozen HotpotQA Policy)",
            "",
            f"- **Test Size:** {w2['test_size']} questions | **Corpus Units:** {cm.get('num_nodes', 'N/A')} | "
            f"**Leiden Clusters:** {cm.get('num_clusters', 'N/A')} (modularity `{cm.get('modularity', 'N/A')}`)",
            "",
            "| Policy | EM | F1 | EvRecall | RetRate | Avg InTok | Latency (s/q) | Train (s) | Alloc Evals |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in w2["runs"]:
            cname = _canonical_policy(r["policy"])
            md_lines.append(
                f"| `{cname}` | {r['em']:.4f} | {r['f1']:.4f} | {r['evidence_recall']:.4f} | {r['retrieval_rate']:.2f} | "
                f"{r['avg_in_tokens']:.0f} | {r['avg_total_sec']:.3f} | {r.get('train_sec', 0.0):.1f} | {r.get('eval_count', 0)} |"
            )
            csv_rows.append(
                {
                    "suite": "2wiki_main",
                    "policy": cname,
                    "n_seeds": 1,
                    "em_mean": r["em"],
                    "em_std": 0.0,
                    "f1_mean": r["f1"],
                    "f1_std": 0.0,
                    "ev_recall": r["evidence_recall"],
                    "retrieval_rate": r["retrieval_rate"],
                    "avg_in_tokens": r["avg_in_tokens"],
                    "avg_total_sec": r["avg_total_sec"],
                    "train_sec": r.get("train_sec", 0.0),
                    "eval_count": r.get("eval_count", 0),
                    "freshness": "",
                    "utility": "",
                }
            )
        md_lines.append("")

        w2u_path = _resolve_root(results_dir, "2wiki_updates_v2") / "updates_summary.json"
        if w2u_path.exists():
            w2u = json.loads(w2u_path.read_text(encoding="utf-8"))
            md_lines += [
                "### 3.1 Simulated Longitudinal Updates — 2WikiMultiHopQA (t = 0 → 3)",
                "",
                "| System | Invalidation | Freshness | Stale Rate | Updated EM | Updated F1 | Ret ΔF1 | Fallback | Prop (ms/fact) | Invalidated |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for s in w2u["systems"]:
                ns = _normalize_update_row(s)
                cname = _canonical_policy(ns["system"])
                md_lines.append(
                    f"| `{cname}` | `{ns['invalidation_enabled']}` | **{ns['freshness']:.4f}** | {ns['stale_answer_rate']:.4f} | "
                    f"{ns['updated_em']:.4f} | {ns['updated_f1']:.4f} | {ns['retention_delta_f1']:+.4f} | "
                    f"{ns['fallback_rate']:.3f} | {ns['prop_ms']:.2f} | {ns['invalidated_entries']} |"
                )
            md_lines.append("")

    # 4. Simulated Longitudinal Updates — HotpotQA
    if upd_summary:
        md_lines += [
            "## 4. Controlled Simulated Longitudinal Updates (HotpotQA, t = 0 → 3)",
            "",
            "> **Disclosure:** Explicitly simulated counterfactual edits (45 changed facts across 3 steps, 60 unaffected retention queries).",
            "",
            "| System | Invalidation | Freshness | Stale Rate | Updated EM | Updated F1 | Ret ΔF1 | Fallback Rate | Prop (ms/fact) | Invalidated |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in merged_upd_systems:
            ns = _normalize_update_row(s)
            md_lines.append(
                f"| `{ns['system']}` | `{ns['invalidation_enabled']}` | **{ns['freshness']:.4f}** | {ns['stale_answer_rate']:.4f} | "
                f"{ns['updated_em']:.4f} | {ns['updated_f1']:.4f} | {ns['retention_delta_f1']:+.4f} | "
                f"{ns['fallback_rate']:.3f} | {ns['prop_ms']:.2f} | {ns['invalidated_entries']} |"
            )
            csv_rows.append(
                {
                    "suite": "hotpotqa_updates",
                    "policy": ns["system"],
                    "n_seeds": 1,
                    "em_mean": ns["updated_em"],
                    "em_std": 0.0,
                    "f1_mean": ns["updated_f1"],
                    "f1_std": 0.0,
                    "ev_recall": "",
                    "retrieval_rate": "",
                    "avg_in_tokens": "",
                    "avg_total_sec": ns["prop_ms"] / 1000.0,
                    "train_sec": "",
                    "eval_count": ns["invalidated_entries"],
                    "freshness": ns["freshness"],
                    "utility": "",
                }
            )
        md_lines.append("")

    # Write outputs
    report_path = results_dir / "experiment_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    csv_path = results_dir / "summary_tables.csv"
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    failures = _mine_failures(results_dir)
    if failures:
        (results_dir / "failure_case_analysis.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    print(f"[report] Wrote {report_path}")
    print(f"[report] Wrote {csv_path} ({len(csv_rows)} rows)")
    if failures:
        print(f"[report] Wrote {results_dir / 'failure_case_analysis.json'}")
    return 0
