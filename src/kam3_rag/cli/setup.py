"""`kam3-rag setup`: download, normalize, split, and verify datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kam3_rag.config import get_data_dir, load_compute_config
from kam3_rag.datasets import get_adapter


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("setup", help="Prepare deterministic train/val/test dataset splits.")
    p.add_argument(
        "--dataset",
        choices=("hotpotqa", "2wikimultihopqa", "all"),
        default="all",
        help="Dataset to prepare.",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic split seed.")
    p.add_argument("--n-train", type=int, default=None, help="Override pilot train split size.")
    p.add_argument("--n-val", type=int, default=None, help="Override pilot val split size.")
    p.add_argument("--n-test", type=int, default=None, help="Override pilot test split size.")
    p.add_argument("--data-dir", type=Path, default=None, help="Output data root override.")
    p.set_defaults(func=execute)


def execute(args: argparse.Namespace) -> int:
    comp_cfg = load_compute_config()
    pd = comp_cfg.get("pilot_defaults", {})
    n_train = int(args.n_train if args.n_train is not None else pd.get("pilot_train_size", 3000))
    n_val = int(args.n_val if args.n_val is not None else pd.get("pilot_val_size", 500))
    n_test = int(args.n_test if args.n_test is not None else pd.get("pilot_test_size", 500))
    data_root = args.data_dir or get_data_dir()

    targets = ("hotpotqa", "2wikimultihopqa") if args.dataset == "all" else (args.dataset,)
    manifest: dict[str, dict] = {}
    for name in targets:
        adapter = get_adapter(name)
        out_dir = data_root / "processed" / name
        print(f"[setup] Preparing {name} -> {out_dir} (seed={args.seed}, {n_train}/{n_val}/{n_test})")
        meta = adapter.prepare(out_dir, n_train=n_train, n_val=n_val, n_test=n_test, seed=args.seed)
        if not meta["integrity"]["passed"]:
            raise RuntimeError(f"Split integrity / leakage check failed for {name}: {meta['integrity']}")
        manifest[name] = meta
        print(f"[setup] Verified {name}: zero ID/question leakage")

    manifest_path = data_root / "manifests" / "dataset_setup_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[setup] Wrote manifest: {manifest_path}")
    return 0
