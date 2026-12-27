"""Portable configuration, .env loading, path resolution, and environment metadata."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root via `pyproject.toml`, env override, or package parent."""
    override = os.environ.get("KAM3_RAG_ROOT") or os.environ.get("KAMRAG_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    origin = (start or Path(__file__).resolve()).parent
    for candidate in (origin, *origin.parents):
        if (candidate / "pyproject.toml").is_file() or (candidate / "configs" / "experiment.yaml").is_file():
            return candidate
    return Path.cwd().resolve()


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from `.env` using setdefault (shell environment wins)."""
    env_path = path or (find_repo_root() / ".env")
    if not env_path.is_file():
        return
    try:
        text = env_path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or not all(c.isalnum() or c == "_" for c in key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_dotenv()


def _env_path(primary: str, fallback_env: str | None, default: Path) -> Path:
    raw = os.environ.get(primary) or (os.environ.get(fallback_env) if fallback_env else None)
    if raw:
        return Path(raw).expanduser().resolve()
    return default.resolve()


def get_runs_dir() -> Path:
    return _env_path("KAM3_RAG_RUNS_DIR", "KAMRAG_RUNS_DIR", find_repo_root() / "runs")


def get_results_dir() -> Path:
    return _env_path("KAM3_RAG_RESULTS_DIR", "KAMRAG_RESULTS_DIR", find_repo_root() / "results")


def get_cache_dir() -> Path:
    return _env_path("KAM3_RAG_CACHE_DIR", "KAMRAG_CACHE_DIR", find_repo_root() / "cache")


def get_data_dir() -> Path:
    return _env_path("KAM3_RAG_DATA_DIR", "KAMRAG_DATA_DIR", find_repo_root() / "data")


def get_adapters_dir() -> Path:
    return _env_path("KAM3_RAG_ADAPTERS_DIR", None, find_repo_root() / "adapters")


def load_experiment_config(cfg_path: Path | None = None) -> dict[str, Any]:
    path = cfg_path or (find_repo_root() / "configs" / "experiment.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_compute_config(cfg_path: Path | None = None) -> dict[str, Any]:
    path = cfg_path or (find_repo_root() / "configs" / "compute.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_env_text(git_commit: str = "unknown") -> str:
    """Capture reproducibility metadata without requiring GPU packages."""
    lines = [
        f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}",
        f"git_commit: {git_commit}",
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.platform()}",
    ]
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            lines.append(f"gpu: {props.name}")
            lines.append(f"vram_gb: {round(props.total_memory / (1024**3), 2)}")
            lines.append(f"cuda: {torch.version.cuda}")
        else:
            lines.append("gpu: CPU_ONLY")
    except Exception:
        lines.append("gpu: TORCH_NOT_INSTALLED")

    try:
        disk = shutil.disk_usage(find_repo_root())
        lines.append(f"disk_free_gb: {round(disk.free / (1024**3), 2)}")
    except Exception:
        pass

    for pkg in (
        "numpy",
        "yaml",
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
        "sentence_transformers",
        "faiss",
        "igraph",
        "leidenalg",
    ):
        try:
            mod = __import__(pkg)
            lines.append(f"{pkg}: {getattr(mod, '__version__', 'installed')}")
        except Exception:
            lines.append(f"{pkg}: missing")
    return "\n".join(lines) + "\n"
