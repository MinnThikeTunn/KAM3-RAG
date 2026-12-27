"""Versioned Allocation Registry (SQLite + JSON snapshot).

Supports:
- Recording cluster defaults, fact-level exceptions, six-factor scores, source/adapter versions.
- Fast O(1) lookup at query time.
- Version-aware update invalidation: when a source changes, affected P/H entries are marked
  `stale` and safely routed to `N` (external evidence) until a new adapter passes validation.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Sequence

from kam3_rag.core.schemas import AllocationDecision, MemoryConfig, RegistryEntry


class AllocationRegistry:
    """Persistent SQLite-backed versioned allocation registry with in-memory fast cache."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self._cache: dict[str, RegistryEntry] = {}
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS allocations (
                unit_id TEXT PRIMARY KEY,
                cluster_id TEXT NOT NULL,
                default_allocation TEXT NOT NULL,
                allocation TEXT NOT NULL,
                is_exception INTEGER NOT NULL,
                eligible INTEGER NOT NULL,
                source_version INTEGER NOT NULL,
                adapter_version TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                rationale TEXT NOT NULL,
                validation_status TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_at REAL NOT NULL,
                meta_json TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS update_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unit_id TEXT NOT NULL,
                old_version INTEGER,
                new_version INTEGER,
                event TEXT NOT NULL,
                timestamp REAL NOT NULL
            )
            """
        )
        self.conn.commit()

    def register_decisions(
        self,
        decisions: dict[str, AllocationDecision],
        source_versions: dict[str, int],
        adapter_version: str = "none",
        policy_version: str = "v1",
        validation_status: str = "ACCEPTED",
    ) -> None:
        now = time.time()
        rows = []
        self._cache.clear()
        for uid, d in decisions.items():
            status = "active" if validation_status == "ACCEPTED" else "rejected"
            entry = RegistryEntry(
                unit_id=uid,
                cluster_id=d.cluster_id,
                default_allocation=d.default_allocation,
                allocation=d.allocation if (status == "active" or d.allocation == "N") else "N",
                is_exception=d.is_exception,
                eligible=d.eligible,
                source_version=int(source_versions.get(uid, 1)),
                adapter_version=adapter_version if d.allocation in ("P", "H") else "none",
                policy_version=policy_version,
                scores_json=json.dumps(d.scores.to_dict()),
                rationale=d.rationale,
                validation_status=validation_status,
                status=status,  # type: ignore[arg-type]
                updated_at=now,
                meta_json=json.dumps({"exception_reason": d.exception_reason}),
            )
            self._cache[uid] = entry
            rows.append(
                (
                    entry.unit_id,
                    entry.cluster_id,
                    entry.default_allocation,
                    entry.allocation,
                    int(entry.is_exception),
                    int(entry.eligible),
                    entry.source_version,
                    entry.adapter_version,
                    entry.policy_version,
                    entry.scores_json,
                    entry.rationale,
                    entry.validation_status,
                    entry.status,
                    entry.updated_at,
                    entry.meta_json,
                )
            )

        self.conn.executemany(
            """
            INSERT OR REPLACE INTO allocations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows,
        )
        self.conn.commit()

    def lookup(self, unit_id: str) -> RegistryEntry | None:
        return self._cache.get(unit_id)

    def apply_source_update(
        self,
        unit_id: str,
        new_version: int,
        dependent_ids: Sequence[str] = (),
        enable_invalidation: bool = True,
    ) -> dict[str, Any]:
        """Handle source version change; mark affected P/H entries stale when enabled."""
        t0 = time.perf_counter()
        entry = self._cache.get(unit_id)
        if entry is None:
            return {"unit_id": unit_id, "found": False, "invalidated": False}

        old_ver = entry.source_version
        invalidated_ids: list[str] = []
        now = time.time()

        if enable_invalidation:
            entry.source_version = new_version
            entry.updated_at = now
            if entry.allocation in ("P", "H"):
                entry.status = "stale"
                invalidated_ids.append(unit_id)
            self.conn.execute(
                "UPDATE allocations SET source_version=?, status=?, updated_at=? WHERE unit_id=?",
                (entry.source_version, entry.status, now, unit_id),
            )
            # Flag directly dependent units for review if currently pure P
            for dep_id in dependent_ids:
                dep = self._cache.get(dep_id)
                if dep and dep.allocation == "P" and dep.status == "active":
                    dep.status = "stale"
                    dep.updated_at = now
                    invalidated_ids.append(dep_id)
                    self.conn.execute(
                        "UPDATE allocations SET status=?, updated_at=? WHERE unit_id=?",
                        ("stale", now, dep_id),
                    )
            self.conn.execute(
                "INSERT INTO update_log(unit_id, old_version, new_version, event, timestamp) VALUES (?,?,?,?,?)",
                (unit_id, old_ver, new_version, "source_update_invalidated", now),
            )
            self.conn.commit()
        else:
            self.conn.execute(
                "INSERT INTO update_log(unit_id, old_version, new_version, event, timestamp) VALUES (?,?,?,?,?)",
                (unit_id, old_ver, new_version, "source_update_ignored_no_invalidation", now),
            )
            self.conn.commit()

        return {
            "unit_id": unit_id,
            "found": True,
            "old_version": old_ver,
            "new_version": new_version,
            "invalidated": len(invalidated_ids) > 0,
            "invalidated_ids": invalidated_ids,
            "propagation_sec": round(time.perf_counter() - t0, 6),
        }

    def effective_route(self, unit_id: str) -> tuple[MemoryConfig, bool, bool]:
        """Return (route, fallback_triggered, stale_hit) for a KnowledgeUnit."""
        entry = self._cache.get(unit_id)
        if entry is None:
            return "N", False, False
        if entry.status == "stale":
            # Safe fallback to fresh external evidence until re-validation passes
            return "N", True, True
        if entry.status == "rejected":
            return "N", True, False
        return entry.allocation, False, False

    def export_snapshot(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "count": len(self._cache),
            "status_counts": self.status_counts(),
            "entries": [e.to_dict() for e in self._cache.values()],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self._cache.values():
            counts[e.status] = counts.get(e.status, 0) + 1
        return counts

    def close(self) -> None:
        self.conn.close()
