"""`kam3-rag demo`: zero-GPU deterministic end-to-end synthetic demo."""

from __future__ import annotations

import argparse
from pathlib import Path

from kam3_rag.demo import run_demo


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("demo", help="Run deterministic zero-GPU synthetic KAM³-RAG demo.")
    p.add_argument("--output", type=Path, default=Path("runs/demo"), help="Directory for demo summary JSON.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    p.set_defaults(func=execute)


def execute(args: argparse.Namespace) -> int:
    summary = run_demo(output_dir=args.output, seed=args.seed)
    print(f"KAM³-RAG Synthetic Demo (seed={summary['seed']})")
    print(f"  Corpus units: {summary['corpus_units']} | Clusters: {summary['clusters']} ({summary['clustering_method']})")
    print(
        f"  Stability-Volatility Pearson r: {summary['stability_volatility_pearson']} "
        f"(distinct={summary['stability_volatility_distinct']})"
    )
    print(f"  Equal budget limit: {summary['budget_limit']}")
    print("\n  Policy                    P   H   N   Evals   Reduction")
    print("  -------------------------------------------------------")
    for row in summary["policies"]:
        print(
            f"  {row['policy']:<24} {row['P']:>2}  {row['H']:>2}  {row['N']:>2}  "
            f"{row['eval_count']:>6}  {row['eval_reduction']*100:>8.1f}%"
        )
    ex = summary["training_examples"]
    rc = summary["registry_update_check"]
    print(
        f"\n  Training examples: {ex['generated']} (train_qa={ex['train_qa']}, corpus={ex['corpus']}, "
        f"zero_leakage={ex['zero_leakage_passed']})"
    )
    print(
        f"  Registry update check: invalidated={rc['invalidated']}, "
        f"rank4_fallback={rc['rank4_fallback_route']} (stale_hit={rc['stale_hit']})"
    )
    print(f"  Saved summary: {Path(args.output) / 'demo_summary.json'}")
    return 0
