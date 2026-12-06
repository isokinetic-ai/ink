#!/usr/bin/env python3
"""Autoresearch-style harness prompt & hyperparameter optimizer for InkHarness.

Systematically sweeps minimal system prompts, SWE-bench instance prompt styles,
reasoning effort, tool output caps, and sampling/LoRA settings against a fixed
evaluation slice, maintaining a live leaderboard (`leaderboard.md`) and structured
experiment log (`experiments.jsonl`) with KEEP / DISCARD decisions.

Usage:
  # Run built-in minimal-prompt + settings sweep on 5 SWE-bench dev tasks:
  python3 tools/eval/autoresearch.py --server http://127.0.0.1:8080 --ctx 65536 --workers 4 --limit 5

  # Run a custom JSON experiment matrix:
  python3 tools/eval/autoresearch.py --plan my_arms.json --server http://127.0.0.1:8080

  # Resume an interrupted sweep and validate winner on automation suite:
  python3 tools/eval/autoresearch.py --out eval_runs/autoresearch_... --resume --validate-automation
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent.parent

# Ultra-minimal FreeHand + Code Mode prompt (~165 words) emphasizing bounded reads,
# template literals, and direct edit-then-test iteration without repro ceremony bloat.
ULTRA_TERSE_SYSTEM_PROMPT = """\
You are a coding and automation assistant in workspace: {{workspace}}.
Tool: `eval_js({ code })` — runs JavaScript in a sandboxed JavaScriptCore VM.
Batch related searches/reads/edits in one call and return only concise slices. Use JS template literals (`...`) for multiline strings or shell commands. Store cross-turn data on `state`.

Globals:
- `fs`: `read(path, startLine?, endLine?) -> {content, totalLines}`, `write(path, content)`, `edit(path, oldText, newText, replaceAll?)`, `list(dir?)`, `stat(path)`, `remove(path)` (jailed; maps `/testbed` to workspace).
- `search`: `glob(pattern) -> string[]`, `grep(pattern, pathOrGlob?, maxResults?) -> [{file, line, text}]`.
- `transcript`: `list()`, `get(i)`, `replace(i, summary)`, `prune(indices)` — compress stale outputs when `ctx` grows.
- `suffix`: `seed(pathsOrText)`, `stats()` — index files you edit.
- `sh`: `run(command, timeoutSec?) -> {exitCode, stdout, stderr}` (runs in `/testbed`).
- `state`, `console`.

Keep reasoning brief and move quickly from reading to editing and running tests. After each tool result, `[meter: ...]` shows `ctx` and `tok/s`."""


DEFAULT_SWEBENCH_ARMS: list[dict[str, Any]] = [
    {
        "name": "arm0_default_workflow",
        "description": "Default InkHarness prompt + mini-swe-agent workflow, max_output=16384, effort=low, temp=0",
        "swebench_prompt_style": "workflow",
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_output_chars": 16384,
        "max_turns": 40,
    },
    {
        "name": "arm1_compact_6k_concise",
        "description": "Default system prompt + concise instance prompt, max_output=6000 (prevents context bloat), effort=low",
        "swebench_prompt_style": "concise",
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_output_chars": 6000,
        "max_turns": 40,
    },
    {
        "name": "arm2_terse_minimal_6k",
        "description": "Ultra-terse ~165-word FreeHand system prompt + minimal instance prompt, max_output=6000, effort=low",
        "system_prompt": ULTRA_TERSE_SYSTEM_PROMPT,
        "swebench_prompt_style": "minimal",
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_output_chars": 6000,
        "max_turns": 40,
    },
    {
        "name": "arm3_concise_effort_med",
        "description": "Concise instance prompt + max_output=6000 + reasoning_effort=medium, temp=0",
        "swebench_prompt_style": "concise",
        "reasoning_effort": "medium",
        "temperature": 0.0,
        "max_output_chars": 6000,
        "max_turns": 40,
    },
    {
        "name": "arm4_terse_concise_8k_med",
        "description": "Ultra-terse system prompt + concise instance prompt, max_output=8000, reasoning_effort=medium",
        "system_prompt": ULTRA_TERSE_SYSTEM_PROMPT,
        "swebench_prompt_style": "concise",
        "reasoning_effort": "medium",
        "temperature": 0.0,
        "max_output_chars": 8000,
        "max_turns": 40,
    },
]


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


def rank_key(metrics: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Higher is better: prioritize real solves, then reward, then clean/compact trajectories."""
    return (
        float(metrics.get("resolve_rate", 0.0)),
        float(metrics.get("mean_reward", 0.0)),
        -float(metrics.get("http_errors", 0)),
        -float(metrics.get("tool_error_rate", 1.0)),
        -float(metrics.get("mean_peak_ctx", 999999)) / 100000.0,
    )


def render_leaderboard(experiments: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        "# InkHarness Autoresearch Leaderboard",
        "",
        "| Arm | Decision | Resolved | Reward | Turns | Peak Ctx | Tool Err% | LenTrunc | Tok/s | Wall | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    all_tasks: list[str] = []
    for exp in experiments:
        for tid in sorted((exp["metrics"].get("per_task") or {}).keys()):
            if tid not in all_tasks:
                all_tasks.append(tid)

    for exp in experiments:
        m = exp["metrics"]
        lines.append(
            f"| `{exp['name']}` | **{exp['decision']}** | "
            f"{m['resolved']}/{m['n']} ({100.0 * m['resolve_rate']:.0f}%) | "
            f"{m['mean_reward']:.3f} | {m.get('mean_turns', 0):.1f} | "
            f"{m.get('mean_peak_ctx', 0):,} | {100.0 * m.get('tool_error_rate', 0):.1f}% | "
            f"{m.get('length_truncations', 0)} | {m.get('mean_tok_s', 0):.1f} | "
            f"{exp.get('wall_seconds', 0):.0f}s | {exp.get('description', '')} |"
        )

    if all_tasks:
        lines.extend(["", "## Per-Task Matrix", ""])
        hdr = "| Task | " + " | ".join(f"`{e['name']}`" for e in experiments) + " |"
        sep = "|---|" + "|".join("---" for _ in experiments) + "|"
        lines.extend([hdr, sep])
        for tid in all_tasks:
            cells = []
            for e in experiments:
                pt = (e["metrics"].get("per_task") or {}).get(tid)
                if not pt:
                    cells.append("—")
                elif pt["resolved"]:
                    cells.append(f"PASS ({pt['turns']}t)")
                else:
                    cells.append(f"FAIL ({pt['turns']}t, {pt['exit']})")
            lines.append(f"| `{tid}` | " + " | ".join(cells) + " |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_arm(
    arm: dict[str, Any],
    arm_dir: Path,
    *,
    server: str,
    suite: str,
    split: str,
    ids: Optional[str],
    limit: Optional[int],
    ctx: int,
    workers: int,
    lora: Optional[str],
    resume: bool,
) -> tuple[dict[str, Any], float]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(EVAL_DIR / "run_eval.py"),
        "--suite",
        suite,
        "--server",
        server,
        "--ctx",
        str(ctx),
        "--workers",
        str(workers),
        "--out",
        str(arm_dir),
        "--reasoning-effort",
        str(arm.get("reasoning_effort", "low")),
        "--temperature",
        str(arm.get("temperature", 0.0)),
        "--max-turns",
        str(arm.get("max_turns", 40)),
    ]
    if suite in ("swebench", "all"):
        cmd.extend(["--split", split])
        cmd.extend(["--swebench-prompt-style", str(arm.get("swebench_prompt_style", "workflow"))])
    if ids:
        cmd.extend(["--ids", ids])
    elif limit is not None:
        cmd.extend(["--limit", str(limit)])
    if arm.get("max_output_chars") is not None:
        cmd.extend(["--max-output-chars", str(arm["max_output_chars"])])
    if arm.get("system_prompt"):
        sp_file = arm_dir / "system_prompt.txt"
        sp_file.write_text(str(arm["system_prompt"]), encoding="utf-8")
        cmd.extend(["--system-prompt-file", str(sp_file)])
    elif arm.get("system_prompt_file"):
        cmd.extend(["--system-prompt-file", str(arm["system_prompt_file"])])
    if arm.get("extra_system"):
        cmd.extend(["--extra-system", str(arm["extra_system"])])
    arm_lora = arm.get("lora") or lora
    if arm_lora:
        cmd.extend(["--lora", str(arm_lora)])
    if resume:
        cmd.append("--resume")

    t0 = time.monotonic()
    proc = subprocess.run(cmd, check=False)
    wall = time.monotonic() - t0
    if proc.returncode != 0:
        print(f"[warn] arm {arm['name']} exited with code {proc.returncode}", file=sys.stderr)
    return summarize_results(arm_dir), wall


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Autoresearch harness & prompt optimizer for InkHarness")
    p.add_argument("--plan", type=Path, default=None, help="JSON file containing a list of arm configs")
    p.add_argument("--arms", default=None, help="Comma-separated subset of arm names to run")
    p.add_argument("--suite", choices=["swebench", "automation", "all"], default="swebench")
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--ids", default=None, help="Comma-separated task IDs")
    p.add_argument("--limit", type=int, default=5, help="Task limit when --ids is omitted")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--ctx", type=int, default=65536)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lora", default=None, help="Optional LoRA adapter applied to all arms")
    p.add_argument("--out", type=Path, default=None, help="Autoresearch output directory")
    p.add_argument("--resume", action="store_true", help="Resume existing arm directories")
    p.add_argument("--validate-automation", action="store_true", help="Run winning arm on automation starter pack")
    args = p.parse_args(argv)

    arms = json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else list(DEFAULT_SWEBENCH_ARMS)
    if args.arms:
        wanted = {x.strip() for x in args.arms.split(",") if x.strip()}
        arms = [a for a in arms if a["name"] in wanted]
    if not arms:
        print("No arms selected.", file=sys.stderr)
        return 1

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    root = (args.out or (REPO_ROOT / "eval_runs" / f"autoresearch_{stamp}")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "experiments.jsonl"
    board_path = root / "leaderboard.md"

    experiments: list[dict[str, Any]] = []
    best_key: Optional[tuple[float, float, float, float, float]] = None
    best_arm: Optional[dict[str, Any]] = None

    print(f"=== InkHarness Autoresearch ({len(arms)} arm(s)) -> {root} ===")
    for idx, arm in enumerate(arms, start=1):
        name = arm["name"]
        print(f"\n>>> [{idx}/{len(arms)}] {name}: {arm.get('description', '')}", flush=True)
        arm_dir = root / name
        metrics, wall = run_arm(
            arm,
            arm_dir,
            server=args.server,
            suite=args.suite,
            split=args.split,
            ids=args.ids,
            limit=args.limit,
            ctx=args.ctx,
            workers=args.workers,
            lora=args.lora,
            resume=args.resume,
        )
        k = rank_key(metrics)
        if best_key is None or k > best_key:
            decision = "KEEP (NEW BEST)"
            best_key = k
            best_arm = arm
        else:
            decision = "DISCARD"

        record = {
            "name": name,
            "description": arm.get("description", ""),
            "decision": decision,
            "wall_seconds": round(wall, 1),
            "config": arm,
            "metrics": metrics,
            "run_dir": str(arm_dir),
        }
        experiments.append(record)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        render_leaderboard(experiments, board_path)
        print(
            f"<<< {name}: {decision} | resolved={metrics['resolved']}/{metrics['n']} "
            f"reward={metrics['mean_reward']:.3f} peak_ctx={metrics.get('mean_peak_ctx', 0)} "
            f"errs={100.0 * metrics.get('tool_error_rate', 0):.1f}% wall={wall:.0f}s",
            flush=True,
        )

    if args.validate_automation and best_arm is not None:
        print(f"\n>>> Validating winning arm `{best_arm['name']}` on automation starter pack...", flush=True)
        val_dir = root / f"validate_automation_{best_arm['name']}"
        val_metrics, val_wall = run_arm(
            best_arm,
            val_dir,
            server=args.server,
            suite="automation",
            split=args.split,
            ids=None,
            limit=None,
            ctx=args.ctx,
            workers=args.workers,
            lora=args.lora,
            resume=args.resume,
        )
        print(
            f"<<< Automation validation ({best_arm['name']}): "
            f"resolved={val_metrics['resolved']}/{val_metrics['n']} "
            f"reward={val_metrics['mean_reward']:.3f} wall={val_wall:.0f}s",
            flush=True,
        )

    print(f"\nLeaderboard written to: {board_path}")
    print(board_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
