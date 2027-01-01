"""Build an offline, side-by-side viewer from an existing compare_neo.py run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from trace_failures import LABELS, breakdown, classify


def project(trace):
    # Cumulative messages repeat the entire conversation; turns already contain
    # the calls and results. Never import the task pack, verifier or hidden files.
    return {k: trace[k] for k in ("request_id", "prompt", "summary", "turns", "final_answer", "error", "suite") if k in trace}


def load_attempt(root, row):
    attempt = {key: row.get(key) for key in ("model", "effort", "passed", "seconds", "tokens", "error", "criteria")}
    attempt.update(requests=[], warnings=[])
    # Rebuild paths so archived runs can move between machines. Do not follow
    # absolute paths from a supplied episodes file.
    path = (root / row["effort"] / row["model"] / f"rollout_{row['rollout']}" /
            "tasks" / row["task"] / "trace.requests.jsonl")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Trace path outside the comparison directory")
    try:
        with path.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream, 1):
                try:
                    trace = json.loads(line)
                    request = project(trace)
                    request["context_limit"] = (trace.get("transport") or {}).get("context_limit")
                    request["children"] = []
                    for child in trace.get("exploration_ids", []):
                        if not re.fullmatch("[a-fA-F0-9-]+", child):
                            raise ValueError("invalid child ID")
                        file = Path(str(path) + ".agents") / (child + ".json")
                        if not file.resolve().is_relative_to(root):
                            raise ValueError("invalid child path")
                        try:
                            request["children"].append(project(json.loads(file.read_text(encoding="utf-8"))))
                        except (OSError, ValueError, TypeError):
                            attempt["warnings"].append(f"Request {index}: child trace unavailable")
                    attempt["requests"].append(request)
                except (TypeError, ValueError):
                    attempt["warnings"].append(f"Request {index}: malformed trace")
                    attempt["requests"].append(None)  # preserve later alignments
    except (OSError, UnicodeError):
        attempt["warnings"].append("Trace file unavailable")
    if not attempt["requests"] and not attempt["warnings"]:
        attempt["warnings"].append("No requests recorded")
    identity = {k: row[k] for k in ("task", "rollout", "model", "effort", "passed")}
    # Bind reviews to actual executions, independent of the report location.
    fingerprint = json.dumps([identity, attempt], sort_keys=True).encode()
    attempt["meta"] = dict(identity, attempt_id=hashlib.sha256(fingerprint).hexdigest(),
                           trace=str(path.relative_to(root)))
    return attempt


def cases_for(root, rows):
    groups = {}
    for row in rows:
        key = row["task"], row["rollout"]
        group = groups.setdefault(key, {"task": key[0], "rollout": key[1], "attempts": []})
        attempt = load_attempt(root.resolve(), row)
        attempt["failure"] = classify(attempt)
        if any((a["model"], a["effort"]) == (attempt["model"], attempt["effort"]) for a in group["attempts"]):
            raise ValueError(f"Duplicate configuration for {key}")
        group["attempts"].append(attempt)
    return list(groups.values())


def apply_reviews(cases, source, *, allow_unreviewed=False):
    attempts = {a["meta"]["attempt_id"]: a for c in cases for a in c["attempts"]}
    reviews = {}
    if source:
        for i, line in enumerate(source.read_text(encoding="utf-8").split("\n"), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if allow_unreviewed and isinstance(row, dict) and row.get("reviewed") is False:
                continue
            uid = row.get("attempt_id") if isinstance(row, dict) else None
            a = attempts.get(uid) if isinstance(uid, str) else None
            if not a or uid in reviews or any(row.get(k) != v for k, v in a["meta"].items()):
                raise ValueError(f"Unknown, mismatched or duplicate attempt on review line {i}")
            manual = row.get("manual")
            if (row.get("version") != 1 or row.get("reviewed") is not True
                    or not isinstance(row.get("note"), str) or "manual" not in row
                    or (manual is not None and (not a["failure"] or not isinstance(manual, str)
                                                 or manual not in LABELS))):
                raise ValueError(f"Invalid review on line {i}")
            reviews[uid] = dict(manual=manual, note=row["note"])

    for uid, a in attempts.items():
        a["automatic"] = a["failure"]
        a["review"] = reviews.get(uid)
        if a["review"] and a["review"]["manual"]:
            a["failure"] = dict(a["automatic"], category=a["review"]["manual"])
        yield dict(a["meta"], version=1, reviewed=uid in reviews,
                   automatic=(a["automatic"] or {}).get("category"),
                   effective=(a["failure"] or {}).get("category"),
                   **(a["review"] or dict(manual=None, note="")))


def build(root, rows=None, reviews=None):
    if reviews and reviews.resolve() in {(root / name).resolve() for name in ("labels.jsonl", "failures.json", "traces.html")}:
        raise ValueError("Keep the review export separate from generated reports")
    if rows is None:
        with (root / "episodes.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("No comparison episodes found")
    manifest = root / "manifest.json"
    info = json.loads(manifest.read_text()) if manifest.exists() else {}
    options = info.get("options", {})
    cases = cases_for(root, rows)
    automatic = breakdown(cases)
    labels = list(apply_reviews(cases, reviews))
    groups = breakdown(cases)
    (root / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in labels))
    summary = dict(labels=LABELS, groups=groups, automatic_groups=automatic)
    (root / "failures.json").write_text(json.dumps(summary, indent=2) + "\n")
    data = dict(cases=cases, labels=LABELS, groups=groups, host=info.get("host"), limits={
        k: options[k] for k in ("max_tokens", "max_turns", "seed") if k in options})
    template = Path(__file__).with_name("trace_compare.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output = root / "traces.html"
    output.write_text(template.replace("__INK_DATA__", payload), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing episodes.jsonl and the matching trace folders")
    parser.add_argument("--reviews", type=Path, help="Apply a viewer review JSONL export")
    args = parser.parse_args()
    try:
        print(build(args.run, reviews=args.reviews))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
