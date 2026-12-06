"""Deterministic verifier for auto_05_calendar_conflicts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EXPECTED = [
    {"id": "eu_handover", "start_utc": "15:00", "end_utc": "15:30", "attendees": ["bob", "cara"]},
    {"id": "design_review", "start_utc": "18:00", "end_utc": "18:30", "attendees": ["alice", "bob", "cara"]},
    {"id": "backend_sync", "start_utc": "19:30", "end_utc": "20:30", "attendees": ["alice", "bob"]},
]


def grade(workspace: Path, trace: dict[str, Any], answer: str) -> dict[str, Any]:
    out = workspace / "output" / "schedule.json"
    data = None
    if out.exists():
        try:
            data = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            data = None
    ok_json = isinstance(data, dict)
    meetings = data.get("meetings", []) if ok_json and isinstance(data.get("meetings"), list) else []
    by_id = {m.get("id"): m for m in meetings if isinstance(m, dict)}

    criteria = [
        {
            "name": "valid_json_and_date",
            "passed": ok_json and data.get("date") == "2026-12-08",
            "score": 1.0 if (ok_json and data.get("date") == "2026-12-08") else 0.0,
            "weight": 0.10,
            "detail": f"date={data.get('date') if ok_json else None}",
        }
    ]
    for exp in EXPECTED:
        got = by_id.get(exp["id"])
        ok = (
            isinstance(got, dict)
            and got.get("start_utc") == exp["start_utc"]
            and got.get("end_utc") == exp["end_utc"]
            and sorted(got.get("attendees", [])) == exp["attendees"]
        )
        criteria.append({
            "name": f"slot_{exp['id']}",
            "passed": ok,
            "score": 1.0 if ok else 0.0,
            "weight": 0.25,
            "detail": f"got {got}, expected {exp}",
        })

    order_ok = [m.get("id") for m in meetings if isinstance(m, dict)] == [e["id"] for e in EXPECTED]
    criteria.append({
        "name": "chronological_order",
        "passed": order_ok,
        "score": 1.0 if order_ok else 0.0,
        "weight": 0.15,
        "detail": f"order={[m.get('id') for m in meetings if isinstance(m, dict)]}",
    })

    weighted = sum(c["score"] * c["weight"] for c in criteria)
    resolved = all(c["passed"] for c in criteria)
    return {"resolved": resolved, "score": round(weighted, 4), "reward": 1.0 if resolved else round(0.6 * weighted, 4), "criteria": criteria}
