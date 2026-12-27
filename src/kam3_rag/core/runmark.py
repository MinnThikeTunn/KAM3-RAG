"""Atomic run-completion markers and config-identity guards for safe experiment resume."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

MARKER_FILE = ".kam3_complete"
IDENTITY_FILE = "run_identity.json"
SCHEMA_VERSION = 1


def config_fingerprint(payload: dict[str, Any]) -> str:
    """Compute a deterministic short SHA-256 digest of a JSON-serializable config dict."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def mark_complete(
    run_dir: Path,
    *,
    run_id: str,
    fingerprint: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically record that a run finished successfully under `fingerprint`."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "fingerprint": fingerprint,
        "completed_at": time.time(),
    }
    if extra:
        record.update(extra)
    tmp_path = run_dir / f"{MARKER_FILE}.{os.getpid()}.tmp"
    final_path = run_dir / MARKER_FILE
    tmp_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, final_path)
    return final_path


def read_marker(run_dir: Path) -> dict[str, Any] | None:
    path = Path(run_dir) / MARKER_FILE
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def is_complete(run_dir: Path, *, expected_fingerprint: str | None = None) -> bool:
    """Return True iff `run_dir` has a valid completion marker matching `expected_fingerprint`."""
    marker = read_marker(run_dir)
    if not marker or marker.get("schema_version") != SCHEMA_VERSION:
        return False
    if expected_fingerprint is not None and marker.get("fingerprint") != expected_fingerprint:
        return False
    return True


def verify_or_write_identity(output_dir: Path, identity: dict[str, Any]) -> None:
    """Ensure a resumed output directory never silently mixes incompatible configs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    id_path = output_dir / IDENTITY_FILE
    normalized = json.loads(json.dumps(identity, sort_keys=True, default=str))
    if id_path.is_file():
        existing = json.loads(id_path.read_text(encoding="utf-8"))
        if existing != normalized:
            raise ValueError(
                f"Output directory '{output_dir}' belongs to a different experiment configuration. "
                "Use a new --output-dir or KAM3_RAG_RUNS_DIR."
            )
    else:
        tmp = output_dir / f"{IDENTITY_FILE}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(normalized, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, id_path)
