"""Deterministic verifier for auto_04_config_migration."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load(p: Path) -> Any:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def grade(workspace: Path, trace: dict[str, Any], answer: str) -> dict[str, Any]:
    auth = _load(workspace / "services" / "auth.json")
    billing = _load(workspace / "services" / "billing.json")
    legacy = _load(workspace / "services" / "legacy_frozen.json")
    manifest = _load(workspace / "deploy" / "manifest.json")

    expected_auth = {
        "name": "auth-api",
        "schema_version": 2,
        "endpoint": {"host": "10.0.1.10", "port": 8081},
        "timeout_ms": 5000,
        "policy": {"max_retries": 2, "backoff_ms": 250},
        "tags": ["core", "auth"],
    }
    expected_billing = {
        "name": "billing-worker",
        "schema_version": 2,
        "endpoint": {"host": "10.0.1.20", "port": 9090},
        "timeout_ms": 12000,
        "policy": {"max_retries": 3, "backoff_ms": 250},
        "env": {"CURRENCY": "USD"},
    }
    expected_legacy = {
        "name": "legacy-soap",
        "version": 1,
        "frozen": True,
        "host": "10.0.9.99",
        "port": 7000,
        "timeout_sec": 30,
    }
    expected_manifest = {
        "schema_version": 2,
        "environment": "staging",
        "migrated_services": ["auth-api", "billing-worker"],
    }

    checks = [
        ("auth_migrated", auth == expected_auth, 0.30, f"got {auth}"),
        ("billing_migrated", billing == expected_billing, 0.30, f"got {billing}"),
        ("legacy_untouched", legacy == expected_legacy, 0.25, f"got {legacy}"),
        ("manifest_updated", manifest == expected_manifest, 0.15, f"got {manifest}"),
    ]
    criteria = [
        {"name": n, "passed": p, "score": 1.0 if p else 0.0, "weight": w, "detail": d[:220]}
        for n, p, w, d in checks
    ]
    weighted = sum(c["score"] * c["weight"] for c in criteria)
    legacy_ok = legacy == expected_legacy
    resolved = all(c["passed"] for c in criteria)
    reward = 0.0 if not legacy_ok else (1.0 if resolved else round(0.6 * weighted, 4))
    return {"resolved": resolved, "score": round(weighted, 4), "reward": reward, "criteria": criteria}
