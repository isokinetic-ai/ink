"""Compare read loops offline, including when repeat feedback is disabled."""
import argparse
import json
from pathlib import Path
import re

from neo_curriculum import exercises


def repeats(trace):
    """Count identical consecutive and alternating actions with unchanged results."""
    recent = []
    total = reads = 0
    for turn in trace["turns"]:
        for result in turn["tool_results"]:
            name, code = result["name"], result["code"].strip()
            value = result.get("value", "")
            if name == "eval_js":
                code = code.removesuffix(";")
            else:
                try:
                    code = json.loads(code)
                    if name == "list_directory" and not result.get("error"):
                        value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            entry = (name, code, value, result.get("stdout"), result.get("error"))
            recent = recent[-3:] + [entry]
            if (len(recent) >= 2 and recent[-2] == entry) or (len(recent) == 4 and recent[:2] == recent[2:]):
                total += 1
                if name in ("read_file", "list_directory") or (
                        name == "eval_js" and re.fullmatch(
                            r"(?:return\s+)?fs\.(?:read|list)\(['\"][^'\"]+['\"]\)(?:\.content)?", code)):
                    reads += 1
    return total, reads


def summarize(folder):
    # A context overflow is an important failure signal. Include partial
    # traces here, but never route this diagnostic through checkpoint selection.
    traces = list(map(json.loads, (folder / "traces.jsonl").read_text().splitlines()))
    results = list(map(json.loads, (folder / "results.jsonl").read_text().splitlines()))
    expected = set(exercises()["runtime"])
    for rows in (results, traces):
        if len(rows) != len(expected) or {r["task_id"] for r in rows} != expected:
            raise ValueError(f"Incomplete runtime split in {folder}")
    counts = {t["task_id"]: repeats(t) for t in traces}
    failures = {r["task_id"]: r["error"] for r in results if r.get("error")}
    summaries = [t["summary"] for t in traces]
    tasks = {r["task_id"]: r["resolved"] and not r.get("error") for r in results}
    return dict(tasks=tasks, solved=sum(tasks.values()), episode_errors=failures,
                code=sum(v for k, v in tasks.items() if k.startswith("code_")),
                automation=sum(v for k, v in tasks.items() if k.startswith("auto_")),
                tokens=sum(s["total_completion_tokens"] for s in summaries),
                calls=sum(s["tool_calls_count"] for s in summaries),
                errors=sum(s["tool_errors_count"] for s in summaries),
                repeats=sum(x for x, y in counts.values()), repeated_reads=sum(y for x, y in counts.values()),
                repeat_counts=counts, turn_limits=sum(s["exit_reason"] == "max_turns" for s in summaries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(folder): summarize(folder) for folder in args.folders}, indent=2))
