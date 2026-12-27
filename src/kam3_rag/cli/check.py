"""`kam3-rag check`: preflight readiness check."""

from __future__ import annotations

import argparse
import json

from kam3_rag.preflight import check_environment


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("check", help="Run preflight checks for configs, packages, GPU, and splits.")
    p.add_argument("--require-gpu", action="store_true", help="Fail if CUDA / GPU stack is unavailable.")
    p.add_argument("--dataset", choices=("hotpotqa", "2wikimultihopqa"), default=None, help="Verify prepared splits.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    p.set_defaults(func=execute)


def execute(args: argparse.Namespace) -> int:
    report = check_environment(require_gpu=args.require_gpu, dataset=args.dataset)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for c in report.checks:
            status = "PASS" if c.ok else ("FAIL" if c.required else "WARN")
            print(f"[{status}] {c.name:<28} {c.detail}")
        print(f"\nOverall: {'READY' if report.ok else 'INCOMPLETE'}")
    return 0 if report.ok else 1
