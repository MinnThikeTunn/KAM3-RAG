"""Fast preflight readiness checks before launching GPU experiments."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kam3_rag.config import find_repo_root, get_data_dir, load_experiment_config


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    required: bool = True


@dataclass
class PreflightReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks if c.required)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [
                {"name": c.name, "ok": c.ok, "required": c.required, "detail": c.detail}
                for c in self.checks
            ],
        }


def _check_import(module_name: str, *, required: bool, hint: str = "") -> CheckResult:
    try:
        mod = importlib.import_module(module_name)
        ver = getattr(mod, "__version__", "installed")
        return CheckResult(name=f"pkg:{module_name}", ok=True, detail=str(ver), required=required)
    except Exception:
        msg = "missing" + (f" ({hint})" if hint else "")
        return CheckResult(name=f"pkg:{module_name}", ok=False, detail=msg, required=required)


def check_environment(
    *,
    require_gpu: bool = False,
    dataset: str | None = None,
    data_dir: Path | None = None,
) -> PreflightReport:
    """Verify configs, core/optional packages, GPU availability, and prepared splits."""
    report = PreflightReport()
    root = find_repo_root()
    exp_cfg_path = root / "configs" / "experiment.yaml"

    # 1. Config check
    try:
        cfg = load_experiment_config(exp_cfg_path)
        agg = cfg.get("factors", {}).get("cluster_aggregation", {})
        report.checks.append(
            CheckResult(
                name="config:experiment.yaml",
                ok=True,
                detail=f"ok (volatility_agg={agg.get('volatility')}, leiden_res={cfg.get('clustering', {}).get('leiden_resolution')})",
            )
        )
    except Exception as exc:
        report.checks.append(CheckResult(name="config:experiment.yaml", ok=False, detail=str(exc)))

    # 2. Core CPU dependencies
    report.checks.append(_check_import("numpy", required=True))
    report.checks.append(_check_import("yaml", required=True))

    # 3. Optional GPU / ML dependencies
    for mod in ("torch", "transformers", "peft", "bitsandbytes", "sentence_transformers", "faiss", "igraph", "leidenalg"):
        report.checks.append(
            _check_import(mod, required=require_gpu, hint="install with: pip install -e '.[gpu]'")
        )

    # 4. CUDA check
    cuda_ok = False
    cuda_detail = "torch not installed"
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cuda_ok = True
            cuda_detail = f"{props.name} ({round(props.total_memory / (1024**3), 1)} GB)"
        else:
            cuda_detail = "CUDA unavailable (CPU only)"
    except Exception:
        pass
    report.checks.append(
        CheckResult(name="hardware:cuda", ok=cuda_ok, detail=cuda_detail, required=require_gpu)
    )

    # 5. Dataset splits (when requested)
    if dataset:
        d_root = data_dir or get_data_dir()
        split_dir = d_root / "processed" / dataset
        present = all((split_dir / f"{s}.jsonl").is_file() for s in ("train", "val", "test"))
        detail = str(split_dir) if present else f"missing splits (run: kam3-rag setup --dataset {dataset})"
        report.checks.append(CheckResult(name=f"dataset:{dataset}", ok=present, detail=detail, required=True))

    return report
