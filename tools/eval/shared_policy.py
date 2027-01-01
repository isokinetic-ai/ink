"""Bounded harness proposals and paired checkpoint selection for Ink and Blot."""
from __future__ import annotations

from typing import Any
import json
from pathlib import Path


# Never copy model output, workspace data or verifier feedback into the next prompt.
RULES = (
    (("ModuleNotFoundError",),
     "Only the Python standard library is available. Use json, csv, re and pathlib."),
    (("NameError",),
     "Define or import a name before using it. Names from an earlier successful call are still there."),
    (("FileNotFoundError", "there is no "),
     "Use relative paths, and names from the list of files in the request."),
    (("max_turns", "length_truncated"),
     "Batch related reads, make the requested changes promptly, then verify the result."),
)


def summarize_results(run_dir: Path) -> dict[str, Any]:
    res_path = run_dir / "results.jsonl"
    if not res_path.exists():
        return {"n": 0, "resolved": 0, "resolve_rate": 0.0, "mean_reward": 0.0}
    rows = [json.loads(l) for l in res_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(rows)
    if n == 0:
        return {"n": 0, "resolved": 0, "resolve_rate": 0.0, "mean_reward": 0.0}

    resolved = sum(1 for r in rows if r.get("resolved"))
    mean_reward = sum(float(r.get("reward", 0.0)) for r in rows) / n
    mean_score = sum(float(r.get("score", 0.0)) for r in rows) / n
    turns = [int((r.get("harness_summary") or {}).get("total_turns", 0)) for r in rows]
    peak_ctx = [int((r.get("harness_summary") or {}).get("peak_context_tokens", 0)) for r in rows]
    tps = [
        float((r.get("harness_summary") or {}).get("mean_tokens_per_second", 0.0))
        for r in rows
        if float((r.get("harness_summary") or {}).get("mean_tokens_per_second", 0.0)) > 0
    ]
    tool_calls = sum(int((r.get("harness_summary") or {}).get("tool_calls_count", 0)) for r in rows)
    tool_errs = sum(int((r.get("harness_summary") or {}).get("tool_errors_count", 0)) for r in rows)
    tr_ops = sum(int((r.get("harness_summary") or {}).get("transcript_ops_count", 0)) for r in rows)
    sx_ops = sum(int((r.get("harness_summary") or {}).get("suffix_seed_count", 0)) for r in rows)
    len_trunc = sum(1 for r in rows if (r.get("harness_summary") or {}).get("exit_reason") == "length_truncated")
    http_errs = sum(1 for r in rows if (r.get("harness_summary") or {}).get("exit_reason") == "error")

    per_task = {
        str(r["task_id"]): {
            "resolved": bool(r.get("resolved")),
            "reward": round(float(r.get("reward", 0.0)), 3),
            "turns": int((r.get("harness_summary") or {}).get("total_turns", 0)),
            "peak_ctx": int((r.get("harness_summary") or {}).get("peak_context_tokens", 0)),
            "exit": (r.get("harness_summary") or {}).get("exit_reason", "?"),
        }
        for r in rows
    }

    return {
        "n": n,
        "resolved": resolved,
        "resolve_rate": resolved / n,
        "mean_score": round(mean_score, 4),
        "mean_reward": round(mean_reward, 4),
        "mean_turns": round(sum(turns) / n, 1),
        "mean_peak_ctx": int(sum(peak_ctx) / n),
        "mean_tok_s": round(sum(tps) / max(1, len(tps)), 1),
        "tool_calls": tool_calls,
        "tool_errors": tool_errs,
        "tool_error_rate": round(tool_errs / max(1, tool_calls), 4),
        "transcript_ops": tr_ops,
        "suffix_seeds": sx_ops,
        "length_truncations": len_trunc,
        "http_errors": http_errs,
        "per_task": per_task,
    }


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
