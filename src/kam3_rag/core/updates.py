"""Simulated Controlled Longitudinal Knowledge-Update Benchmark (t = 0 -> 3).

Explicitly labeled as SIMULATED updates.
Creates deterministic, verifiable counterfactual fact substitutions in supporting
paragraphs and matching evaluation questions so stale-answer rates and freshness
can be measured objectively without relying on LLM judges.
"""

from __future__ import annotations

import copy
import random
import re
from typing import Any, Sequence

from kam3_rag.core.schemas import KnowledgeUnit

_CITY_SWAPS = [
    "Zurich", "Kyoto", "Lisbon", "Oslo", "Vienna", "Prague", "Toronto", "Melbourne",
    "Singapore", "Dublin", "Helsinki", "Stockholm", "Geneva", "Brussels", "Warsaw",
]
_PERSON_SWAPS = [
    "Marcus Vance", "Elena Rostova", "Henrik Lindqvist", "Nadia Kowalski",
    "Arthur Pendelton", "Sofia Morales", "Julian Mercer", "Claire Beaumont",
    "Victor Takahashi", "Hannah Alverez", "David Sterling", "Lydia Novak",
]


def _pick_replacement(old_answer: str, rng: random.Random) -> str:
    """Create a deterministic, distinct replacement value preserving answer type."""
    ans = old_answer.strip()
    if re.fullmatch(r"\d{4}", ans):
        yr = int(ans)
        delta = rng.choice([-7, -5, -3, 3, 5, 7])
        new_yr = max(1850, min(2025, yr + delta))
        if new_yr == yr:
            new_yr += 3
        return str(new_yr)
    if re.fullmatch(r"\d+", ans):
        n = int(ans)
        return str(n + rng.choice([3, 7, 11, 13]))
    if ans.lower() in ("yes", "no"):
        return "no" if ans.lower() == "yes" else "yes"
    if len(ans.split()) <= 2 and ans[:1].isupper():
        pool = [c for c in _CITY_SWAPS if c.lower() != ans.lower()]
        return rng.choice(pool)
    pool = [p for p in _PERSON_SWAPS if p.lower() != ans.lower()]
    return rng.choice(pool)


def build_simulated_update_schedule(
    eval_rows: Sequence[dict[str, Any]],
    units: Sequence[KnowledgeUnit],
    num_steps: int = 3,
    changes_per_step: int = 15,
    retention_eval_size: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct a controlled t=1..T simulated update schedule + unaffected retention set.

    Guarantees:
    - Each updated evaluation row has its exact old_answer replaced verbatim in one
      matching KnowledgeUnit sentence -> unambiguous stale-answer detection!
    - Retention rows have NO overlapping supporting titles with updated units.
    """
    rng = random.Random(seed + 505)
    title_to_units: dict[str, list[KnowledgeUnit]] = {}
    for u in units:
        title_to_units.setdefault(u.title.lower(), []).append(u)

    total_needed = num_steps * changes_per_step
    candidates: list[tuple[dict[str, Any], KnowledgeUnit, str, str]] = []

    shuffled_rows = list(eval_rows)
    rng.shuffle(shuffled_rows)
    used_unit_ids: set[str] = set()
    used_qids: set[str] = set()

    for row in shuffled_rows:
        ans = str(row.get("answer", "")).strip()
        if not ans or len(ans) < 3 or ans.lower() in ("yes", "no"):
            continue
        sf_titles = {str(sf.get("title", "")).strip().lower() for sf in row.get("supporting_facts", [])}
        matched_unit: KnowledgeUnit | None = None
        for t in sf_titles:
            for u in title_to_units.get(t, []):
                if u.unit_id in used_unit_ids:
                    continue
                if re.search(re.escape(ans), u.text, flags=re.IGNORECASE):
                    matched_unit = u
                    break
            if matched_unit is not None:
                break
        if matched_unit is None:
            continue
        new_ans = _pick_replacement(ans, rng)
        new_text, count = re.subn(
            re.escape(ans), new_ans, matched_unit.text, count=0, flags=re.IGNORECASE
        )
        if count > 0 and new_text != matched_unit.text:
            used_unit_ids.add(matched_unit.unit_id)
            used_qids.add(str(row.get("id", "")))
            candidates.append((row, matched_unit, new_ans, new_text))
        if len(candidates) >= total_needed:
            break

    steps: list[dict[str, Any]] = []
    for t in range(1, num_steps + 1):
        chunk = candidates[(t - 1) * changes_per_step : t * changes_per_step]
        step_events = []
        for row, unit, new_ans, new_text in chunk:
            updated_row = copy.deepcopy(row)
            old_ans = str(row["answer"]).strip()
            updated_row["answer"] = new_ans
            step_events.append(
                {
                    "step": t,
                    "qid": str(row["id"]),
                    "unit_id": unit.unit_id,
                    "title": unit.title,
                    "old_answer": old_ans,
                    "new_answer": new_ans,
                    "old_text": unit.text,
                    "new_text": new_text,
                    "updated_row": updated_row,
                }
            )
        steps.append({"step": t, "events": step_events})

    updated_titles = {ev["title"].lower() for st in steps for ev in st["events"]}
    retention_rows = []
    for row in shuffled_rows:
        qid = str(row.get("id", ""))
        if qid in used_qids:
            continue
        sf_titles = {str(sf.get("title", "")).strip().lower() for sf in row.get("supporting_facts", [])}
        if not (sf_titles & updated_titles):
            retention_rows.append(row)
        if len(retention_rows) >= retention_eval_size:
            break

    return {
        "is_simulated": True,
        "seed": seed,
        "num_steps": num_steps,
        "total_events": sum(len(s["events"]) for s in steps),
        "retention_count": len(retention_rows),
        "steps": steps,
        "retention_rows": retention_rows,
    }
