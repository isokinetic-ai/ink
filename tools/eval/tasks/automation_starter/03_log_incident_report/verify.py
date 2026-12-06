"""Deterministic verifier for auto_03_log_incident_report."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def grade(workspace: Path, trace: dict[str, Any], answer: str) -> dict[str, Any]:
    out = workspace / "output" / "incident.json"
    data = None
    if out.exists():
        try:
            data = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            data = None

    ok_json = isinstance(data, dict)
    checks = [
        ("valid_json", ok_json, 0.10, "ok" if ok_json else "missing or invalid json"),
        ("failing_endpoint", ok_json and data.get("failing_endpoint") == "/v1/invoices/export", 0.15, f"got {data.get('failing_endpoint') if ok_json else None}"),
        ("root_cause_service", ok_json and data.get("root_cause_service") == "db", 0.15, f"got {data.get('root_cause_service') if ok_json else None}"),
        ("root_cause_error_code", ok_json and data.get("root_cause_error_code") == "ERR_POOL_EXHAUSTED", 0.20, f"got {data.get('root_cause_error_code') if ok_json else None}"),
        ("affected_request_ids", ok_json and sorted(data.get("affected_request_ids", [])) == ["req_003", "req_005", "req_007"], 0.15, f"got {data.get('affected_request_ids') if ok_json else None}"),
        ("first_error_ts", ok_json and data.get("first_error_ts") == "2026-11-15T14:02:02Z", 0.10, f"got {data.get('first_error_ts') if ok_json else None}"),
        ("last_error_ts", ok_json and data.get("last_error_ts") == "2026-11-15T14:03:18Z", 0.10, f"got {data.get('last_error_ts') if ok_json else None}"),
        ("total_5xx_count", ok_json and data.get("total_5xx_count") == 3, 0.05, f"got {data.get('total_5xx_count') if ok_json else None}"),
    ]
    criteria = [
        {"name": n, "passed": p, "score": 1.0 if p else 0.0, "weight": w, "detail": d}
        for n, p, w, d in checks
    ]
    weighted = sum(c["score"] * c["weight"] for c in criteria)
    resolved = all(c["passed"] for c in criteria)
    return {"resolved": resolved, "score": round(weighted, 4), "reward": 1.0 if resolved else round(0.6 * weighted, 4), "criteria": criteria}
