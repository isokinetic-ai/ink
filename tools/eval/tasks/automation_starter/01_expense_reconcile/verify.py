"""Deterministic verifier for auto_01_expense_reconcile."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Ground-truth audit:
# TX-101 (2026-10-12, transport, 18.50): <= $25, no receipt needed -> APPROVED 18.50
# TX-102 (2026-10-12, lodging, 240.00): receipt present -> APPROVED 240.00
# TX-103 (2026-10-12, meals, 62.00): receipt has $18.00 alcohol -> 62 - 18 = 44.00 APPROVED, FLAGGED (alcohol)
# TX-104 (2026-10-12, meals, 62.00): duplicate of TX-103 -> 0.00 REJECTED, FLAGGED (duplicate)
# TX-105 (2026-10-13, meals, 28.00): receipt present -> 28.00
# TX-106 (2026-10-13, meals, 74.00): receipt has $12.00 alcohol -> 62.00;
#   2026-10-13 meals = 28.00 + 62.00 = 90.00 > $75.00 cap -> capped to 75.00 total (TX-106 capped at 47.00), FLAGGED (alcohol + cap)
# TX-107 (2026-10-13, transport, 41.00): > $25 and NO receipt -> 0.00 REJECTED, FLAGGED (missing receipt)
# TX-108 (2026-10-14, entertainment, 35.00): non-reimbursable category -> 0.00 REJECTED, FLAGGED (entertainment)
# TX-109 (2026-10-14, transport, 22.00): <= $25, no receipt needed -> APPROVED 22.00
#
# Totals:
#   lodging:   240.00
#   meals:     44.00 (10/12) + 75.00 (10/13) = 119.00
#   transport: 18.50 + 22.00 = 40.50
#   approved_total = 240.00 + 119.00 + 40.50 = 399.50
#   flagged_ids = ["TX-103", "TX-104", "TX-106", "TX-107", "TX-108"]

EXPECTED_TOTAL = 399.50
EXPECTED_BY_CAT = {"lodging": 240.00, "meals": 119.00, "transport": 40.50}
EXPECTED_FLAGGED = ["TX-103", "TX-104", "TX-106", "TX-107", "TX-108"]


def grade(workspace: Path, trace: dict[str, Any], answer: str) -> dict[str, Any]:
    criteria: list[dict[str, Any]] = []

    inputs_intact = (
        (workspace / "policy.md").exists()
        and (workspace / "transactions.csv").exists()
        and len(list((workspace / "receipts").glob("*.txt"))) == 4
    )
    criteria.append({
        "name": "inputs_intact",
        "passed": inputs_intact,
        "score": 1.0 if inputs_intact else 0.0,
        "weight": 0.15,
        "detail": "ok" if inputs_intact else "input files modified or missing",
    })

    rep_path = workspace / "output" / "expense_report.json"
    data = None
    if rep_path.exists():
        try:
            data = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception as e:
            data = {"_err": str(e)}

    valid_json = isinstance(data, dict) and "_err" not in data
    criteria.append({
        "name": "report_json_exists",
        "passed": valid_json,
        "score": 1.0 if valid_json else 0.0,
        "weight": 0.10,
        "detail": "ok" if valid_json else f"missing or invalid json ({data})",
    })

    total_ok = valid_json and abs(float(data.get("approved_total", -1)) - EXPECTED_TOTAL) < 0.02
    criteria.append({
        "name": "approved_total",
        "passed": total_ok,
        "score": 1.0 if total_ok else 0.0,
        "weight": 0.30,
        "detail": f"got {data.get('approved_total') if valid_json else None}, expected {EXPECTED_TOTAL}",
    })

    got_cat = (data.get("by_category") or {}) if valid_json else {}
    cat_matches = sum(
        1 for k, v in EXPECTED_BY_CAT.items() if abs(float(got_cat.get(k, -1)) - v) < 0.02
    )
    cat_ok = cat_matches == len(EXPECTED_BY_CAT)
    criteria.append({
        "name": "by_category",
        "passed": cat_ok,
        "score": cat_matches / len(EXPECTED_BY_CAT),
        "weight": 0.20,
        "detail": f"got {got_cat}, expected {EXPECTED_BY_CAT}",
    })

    got_flagged = sorted(data.get("flagged_ids", [])) if valid_json and isinstance(data.get("flagged_ids"), list) else []
    flag_ok = got_flagged == EXPECTED_FLAGGED
    overlap = len(set(got_flagged) & set(EXPECTED_FLAGGED)) / max(1, len(set(got_flagged) | set(EXPECTED_FLAGGED)))
    criteria.append({
        "name": "flagged_ids",
        "passed": flag_ok,
        "score": 1.0 if flag_ok else overlap,
        "weight": 0.20,
        "detail": f"got {got_flagged}, expected {EXPECTED_FLAGGED}",
    })

    sum_path = workspace / "output" / "summary.md"
    sum_text = sum_path.read_text(encoding="utf-8") if sum_path.exists() else ""
    sum_ok = bool(sum_text.strip()) and all(tid in sum_text for tid in EXPECTED_FLAGGED)
    criteria.append({
        "name": "summary_md",
        "passed": sum_ok,
        "score": 1.0 if sum_ok else 0.0,
        "weight": 0.05,
        "detail": "ok" if sum_ok else "summary.md missing or omits flagged IDs",
    })

    weighted = sum(c["score"] * c["weight"] for c in criteria)
    resolved = all(c["passed"] for c in criteria)
    return {"resolved": resolved, "score": round(weighted, 4), "reward": 1.0 if resolved else round(0.6 * weighted, 4), "criteria": criteria}
