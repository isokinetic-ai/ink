#!/usr/bin/env python3
"""Export InkHarness evaluation traces into SFT, DPO, or GRPO training datasets.

Designed to feed directly into:
  - Google Colab (TRL `SFTTrainer` / `GRPOTrainer` / Unsloth / Hugging Face PEFT LoRA)
  - Local M5 Max MLX LoRA fine-tuning
and convert the trained adapter straight back to ink with:
  python3 tools/convert_lora.py ADAPTER_DIR -o harness.gguf

Usage:
  # Export passing trajectories for SFT warm-start LoRA:
  python3 tools/eval/export_training.py eval_runs/run_1 eval_runs/run_2 \
      --format sft --min-reward 1.0 --out training_data/sft.jsonl

  # Export multi-rollout groups with scalar rewards for GRPO / RL analysis:
  python3 tools/eval/export_training.py eval_runs/rl_rollouts \
      --format grpo --out training_data/grpo_groups.jsonl

  # Export (chosen, rejected) trajectory pairs for DPO / rejection-sampling:
  python3 tools/eval/export_training.py eval_runs/rl_rollouts \
      --format dpo --out training_data/dpo_pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

EVAL_JS_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "eval_js",
            "description": (
                "Execute JavaScript in the persistent workspace sandbox with fs, search, "
                "transcript, and suffix globals. Return a value or use console.log."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "JavaScript code to execute. Top-level `return` is supported.",
                    }
                },
                "required": ["code"],
            },
        },
    }
]


def load_traces_from_dirs(run_dirs: list[Path]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for rd in run_dirs:
        tjsonl = rd / "traces.jsonl"
        if tjsonl.exists():
            for line in tjsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    tr = json.loads(line)
                    tr["_source_run"] = str(rd)
                    items.append(tr)
            continue
        rjsonl = rd / "results.jsonl"
        if rjsonl.exists():
            for line in rjsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                tp = rec.get("trace_path")
                if tp and Path(tp).exists():
                    tr = json.loads(Path(tp).read_text(encoding="utf-8"))
                    tr["eval"] = {
                        "resolved": rec.get("resolved", False),
                        "score": rec.get("score", 0.0),
                        "reward": rec.get("reward", 0.0),
                        "rollout": rec.get("rollout", 0),
                        "criteria": rec.get("criteria", []),
                    }
                    tr["_source_run"] = str(rd)
                    items.append(tr)
    return items


def trace_tools(trace):
    return json.loads(trace["tool_schema_json"]) if trace.get("tool_schema_json") else EVAL_JS_TOOL_SCHEMA


def clean_messages(trace: dict[str, Any], *, use_full: bool = True, include_reasoning: bool = True) -> list[dict[str, Any]]:
    raw = trace.get("full_messages") if (use_full and trace.get("full_messages")) else trace.get("messages", [])
    cleaned: list[dict[str, Any]] = []
    for m in raw:
        entry: dict[str, Any] = {"role": m["role"]}
        if m.get("content") is not None:
            entry["content"] = m["content"]
        if include_reasoning and m.get("reasoning_content"):
            entry["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            entry["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            entry["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            entry["name"] = m["name"]
        cleaned.append(entry)
    return cleaned


def export_sft(
    traces: list[dict[str, Any]],
    out_path: Path,
    *,
    min_reward: float,
    max_tool_errors: Optional[int],
    include_reasoning: bool,
    dedup_best_per_task: bool,
) -> int:
    candidates: list[dict[str, Any]] = []
    for tr in traces:
        ev = tr.get("eval") or {}
        reward = float(ev.get("reward", 0.0))
        if reward < min_reward:
            continue
        summ = tr.get("summary") or {}
        if max_tool_errors is not None and int(summ.get("tool_errors_count", 0)) > max_tool_errors:
            continue
        msgs = clean_messages(tr, use_full=True, include_reasoning=include_reasoning)
        if len(msgs) < 3:
            continue
        candidates.append(
            {
                "messages": msgs,
                "tools": trace_tools(tr),
                "metadata": {
                    "suite": tr.get("suite"),
                    "node_compatibility": bool(tr.get("node_compatibility")),
                    "task_id": tr.get("task_id"),
                    "reward": reward,
                    "score": float(ev.get("score", 0.0)),
                    "resolved": bool(ev.get("resolved", False)),
                    "total_turns": int(summ.get("total_turns", 0)),
                    "tool_errors": int(summ.get("tool_errors_count", 0)),
                    "model": (tr.get("transport") or {}).get("model"),
                    "lora": (tr.get("transport") or {}).get("lora"),
                },
            }
        )

    if dedup_best_per_task:
        best: dict[str, dict[str, Any]] = {}
        for row in candidates:
            tid = str(row["metadata"]["task_id"])
            prev = best.get(tid)
            if prev is None:
                best[tid] = row
                continue
            # Prefer higher reward, then fewer tool errors, then fewer turns
            cur_key = (row["metadata"]["reward"], -row["metadata"]["tool_errors"], -row["metadata"]["total_turns"])
            prev_key = (prev["metadata"]["reward"], -prev["metadata"]["tool_errors"], -prev["metadata"]["total_turns"])
            if cur_key > prev_key:
                best[tid] = row
        candidates = list(best.values())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in candidates:
            f.write(json.dumps(row) + "\n")
    return len(candidates)


def group_by_runtime(traces):
    # A Node call is executable only under the same capability set.
    grouped = defaultdict(list)
    for tr in traces:
        key = (str(tr.get("task_id", "unknown")), tr.get("tool_schema_json") or "",
               bool(tr.get("node_compatibility")))
        grouped[key].append(tr)
    return grouped


def export_grpo(traces: list[dict[str, Any]], out_path: Path, *, include_reasoning: bool) -> int:
    grouped = group_by_runtime(traces)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for (tid, _, node_compat), group in sorted(grouped.items()):
            rewards = [float((g.get("eval") or {}).get("reward", 0.0)) for g in group]
            mean_r = sum(rewards) / max(1, len(rewards))
            std_r = (sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards))) ** 0.5
            rollouts = []
            for g, r in zip(group, rewards):
                adv = (r - mean_r) / std_r if std_r > 1e-6 else 0.0
                rollouts.append(
                    {
                        "rollout": int((g.get("eval") or {}).get("rollout", 0)),
                        "resolved": bool((g.get("eval") or {}).get("resolved", False)),
                        "reward": r,
                        "advantage": round(adv, 4),
                        "messages": clean_messages(g, use_full=True, include_reasoning=include_reasoning),
                        "summary": g.get("summary", {}),
                    }
                )
            row = {
                "task_id": tid,
                "node_compatibility": node_compat,
                "suite": group[0].get("suite"),
                "prompt": group[0].get("prompt", ""),
                "tools": trace_tools(group[0]),
                "mean_reward": round(mean_r, 4),
                "reward_std": round(std_r, 4),
                "has_learning_signal": std_r > 1e-6,
                "rollouts": rollouts,
            }
            f.write(json.dumps(row) + "\n")
            written += 1
    return written


def export_dpo(traces: list[dict[str, Any]], out_path: Path, *, margin: float, include_reasoning: bool) -> int:
    grouped = group_by_runtime(traces)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for (tid, _, node_compat), group in sorted(grouped.items()):
            scored = sorted(
                group,
                key=lambda g: (
                    float((g.get("eval") or {}).get("reward", 0.0)),
                    -int((g.get("summary") or {}).get("tool_errors_count", 0)),
                    -int((g.get("summary") or {}).get("total_turns", 0)),
                ),
                reverse=True,
            )
            if len(scored) < 2:
                continue
            best, worst = scored[0], scored[-1]
            r_best = float((best.get("eval") or {}).get("reward", 0.0))
            r_worst = float((worst.get("eval") or {}).get("reward", 0.0))
            if r_best - r_worst < margin:
                continue
            best_msgs = clean_messages(best, use_full=True, include_reasoning=include_reasoning)
            worst_msgs = clean_messages(worst, use_full=True, include_reasoning=include_reasoning)
            prompt_msgs = best_msgs[:2]  # system + user
            row = {
                "task_id": tid,
                "node_compatibility": node_compat,
                "suite": best.get("suite"),
                "tools": trace_tools(best),
                "prompt": prompt_msgs,
                "chosen": best_msgs[2:],
                "rejected": worst_msgs[2:],
                "chosen_reward": r_best,
                "rejected_reward": r_worst,
            }
            f.write(json.dumps(row) + "\n")
            written += 1
    return written


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Export InkHarness traces to SFT / GRPO / DPO JSONL")
    p.add_argument("run_dirs", nargs="+", type=Path, help="One or more eval run directories")
    p.add_argument("--format", choices=["sft", "grpo", "dpo"], default="sft", help="Export format")
    p.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    p.add_argument("--min-reward", type=float, default=1.0, help="Min reward for SFT export (default: 1.0)")
    p.add_argument("--max-tool-errors", type=int, default=None, help="Optional cap on tool errors for SFT")
    p.add_argument("--dedup-best", action="store_true", help="Keep only the best trajectory per task_id in SFT")
    p.add_argument("--margin", type=float, default=0.3, help="Minimum chosen-rejected reward margin for DPO")
    p.add_argument("--no-reasoning", action="store_true", help="Strip reasoning_content from exported messages")
    args = p.parse_args(argv)

    traces = load_traces_from_dirs(args.run_dirs)
    if not traces:
        print("No traces found in the provided run directories.", file=sys.stderr)
        return 1

    inc_r = not args.no_reasoning
    if args.format == "sft":
        n = export_sft(
            traces,
            args.out,
            min_reward=args.min_reward,
            max_tool_errors=args.max_tool_errors,
            include_reasoning=inc_r,
            dedup_best_per_task=args.dedup_best,
        )
    elif args.format == "grpo":
        n = export_grpo(traces, args.out, include_reasoning=inc_r)
    else:
        n = export_dpo(traces, args.out, margin=args.margin, include_reasoning=inc_r)

    print(f"Exported {n} {args.format.upper()} record(s) from {len(traces)} trace(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
