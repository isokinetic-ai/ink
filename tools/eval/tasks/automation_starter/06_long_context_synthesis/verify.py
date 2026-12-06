"""Deterministic verifier for auto_06_long_context_synthesis."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EXPECTED = {
    "codename": "Project Halcyon",
    "target_release_date": "2027-02-18",
    "release_lead": "Nadia",
    "budget_usd": 145000,
    "active_blockers": ["BLK-04", "BLK-06"],
    "closed_blockers": ["BLK-01", "BLK-02", "BLK-03", "BLK-05"],
}


def grade(workspace: Path, trace: dict[str, Any], answer: str) -> dict[str, Any]:
    out = workspace / "output" / "project_state.json"
    data = None
    if out.exists():
        try:
            data = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            data = None
    ok_json = isinstance(data, dict)

    checks = [
        ("valid_json", ok_json, 0.10, "ok" if ok_json else "missing or invalid json"),
        ("codename", ok_json and data.get("codename") == EXPECTED["codename"], 0.10, f"got {data.get('codename') if ok_json else None}"),
        ("target_release_date", ok_json and data.get("target_release_date") == EXPECTED["target_release_date"], 0.15, f"got {data.get('target_release_date') if ok_json else None}"),
        ("release_lead", ok_json and data.get("release_lead") == EXPECTED["release_lead"], 0.15, f"got {data.get('release_lead') if ok_json else None}"),
        ("budget_usd", ok_json and data.get("budget_usd") == EXPECTED["budget_usd"], 0.15, f"got {data.get('budget_usd') if ok_json else None}"),
        ("active_blockers", ok_json and sorted(data.get("active_blockers", [])) == EXPECTED["active_blockers"], 0.20, f"got {data.get('active_blockers') if ok_json else None}"),
        ("closed_blockers", ok_json and sorted(data.get("closed_blockers", [])) == EXPECTED["closed_blockers"], 0.15, f"got {data.get('closed_blockers') if ok_json else None}"),
    ]
    criteria = [
        {"name": n, "passed": p, "score": 1.0 if p else 0.0, "weight": w, "detail": d}
        for n, p, w, d in checks
    ]
    weighted = sum(c["score"] * c["weight"] for c in criteria)
    resolved = all(c["passed"] for c in criteria)
    return {"resolved": resolved, "score": round(weighted, 4), "reward": 1.0 if resolved else round(0.6 * weighted, 4), "criteria": criteria}
