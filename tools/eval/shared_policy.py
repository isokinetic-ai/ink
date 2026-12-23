"""Bounded harness proposals and paired checkpoint selection for Ink and Blot."""
from __future__ import annotations

import json
from pathlib import Path

from autoresearch import summarize_results

# Never copy model output, workspace data or verifier feedback into the next prompt.
RULES = (
    (("Can't find variable: require", "Can't find variable: global", "Cannot declare a const variable twice:"),
     "Use fs, state, search and transcript directly without imports or redeclarations. Example: return fs.list('.')"),
    (("is not a function",),
     "Read file text with fs.read(path).content and check existence with fs.stat(path).exists."),
    (("Can't find variable:",),
     "Keep cross-call values on state. Return the data you need to inspect in the same call."),
    (("max_turns", "length_truncated"),
     "Batch related reads, make the requested changes promptly, then verify the result."),
)


def propose(run: Path, current: str, tried=()) -> str:
    counts = [0] * len(RULES)
    for line in (run / "traces.jsonl").read_text().splitlines():
        trace = json.loads(line)
        if trace["eval"].get("error") or trace["eval"].get("resolved"):
            continue
        events = [trace["summary"]["exit_reason"]]
        events.extend(m["content"].split("\n", 1)[0] for m in trace["messages"]
                      if m["role"] == "tool" and (m.get("content") or "").startswith("ERROR:"))
        for event in events:
            for i, (patterns, _) in enumerate(RULES):
                if any(p in event for p in patterns):
                    counts[i] += 1
                    break
    for i in sorted(range(len(counts)), key=counts.__getitem__, reverse=True):
        hint = RULES[i][1]
        candidate = (current + "\n" + hint).strip()
        if counts[i] and hint not in current and candidate not in tried:
            return candidate
    return current


def checked_metrics(run: Path, expected: int) -> dict:
    metrics = summarize_results(run)
    if expected < 1 or metrics["n"] != expected or len(metrics["per_task"]) != expected:
        raise ValueError(f"Incomplete validation in {run}, expected {expected} distinct tasks")
    for line in (run / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("error") or (row.get("harness_summary") or {}).get("exit_reason") in (None, "error"):
            raise ValueError(f"Invalid validation episode in {run}: {row['task_id']}")
    return metrics


def improves(previous, candidate, floor):
    """Require a win on at least one suite without sacrificing the other."""
    if candidate[1]["resolve_rate"] < floor:
        return False
    better = False
    for old, new in zip(previous, candidate):
        if old["per_task"].keys() != new["per_task"].keys():
            raise ValueError("Validation task IDs changed")
        if new["resolved"] < old["resolved"] or new["mean_reward"] < old["mean_reward"]:
            return False
        better |= new["resolved"] > old["resolved"] or new["mean_reward"] > old["mean_reward"]
    return better


def curate(dirs, validation, output, fmt):
    from export_training import export_grpo, export_sft, load_traces_from_dirs

    held_out = {tid for metrics in validation for tid in metrics["per_task"]}
    clean = []
    for trace in load_traces_from_dirs([Path(d) for d in dirs]):
        if not trace.get("task_id") or trace["task_id"] in held_out:
            raise ValueError(f"Missing or held-out training ID: {trace.get('task_id')}")
        verdict = trace.get("eval") or {}
        if verdict.get("error") or trace.get("summary", {}).get("exit_reason") != "completed":
            continue
        if fmt == "sft" and not verdict.get("resolved"):
            continue
        clean.append(trace)
    if fmt == "sft":
        return export_sft(clean, output, min_reward=1, max_tool_errors=None,
                          include_reasoning=True, dedup_best_per_task=True)
    export_grpo(clean, output, include_reasoning=True)
    groups = output.read_text().splitlines()
    signal = [line for line in groups if json.loads(line)["has_learning_signal"]]
    print(f"Groups with reward variance: {len(signal)}/{len(groups)}")
    output.write_text("".join(line + "\n" for line in signal))
    return len(signal)
