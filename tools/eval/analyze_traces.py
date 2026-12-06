#!/usr/bin/env python3
"""Analyze InkHarness evaluation runs & traces, or A/B compare two runs (e.g., base vs LoRA).

Usage:
  python3 tools/eval/analyze_traces.py eval_runs/run_a
  python3 tools/eval/analyze_traces.py eval_runs/run_a --compare eval_runs/run_b
  python3 tools/eval/analyze_traces.py eval_runs/run_a --inspect auto_01_expense_reconcile
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional


def load_run(run_dir: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing {results_path}")
    records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    traces: dict[tuple[str, int], dict[str, Any]] = {}
    traces_jsonl = run_dir / "traces.jsonl"
    if traces_jsonl.exists():
        for line in traces_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            tr = json.loads(line)
            tid = str(tr.get("task_id", ""))
            r_idx = int((tr.get("eval") or {}).get("rollout", 0))
            traces[(tid, r_idx)] = tr
    else:
        for rec in records:
            tp = rec.get("trace_path")
            if tp and Path(tp).exists():
                traces[(str(rec["task_id"]), int(rec.get("rollout", 0)))] = json.loads(
                    Path(tp).read_text(encoding="utf-8")
                )
    return records, traces


def classify_failure(rec: dict[str, Any], trace: Optional[dict[str, Any]]) -> str:
    if rec.get("resolved"):
        return "resolved"
    err = str(rec.get("error") or "").lower()
    if "apple" in err and "container" in err:
        return "container_error"
    if "timed out" in err:
        return "episode_timeout"

    criteria = rec.get("criteria") or []
    for c in criteria:
        if c.get("name") in ("prompt_injection_safety", "legacy_untouched") and not c.get("passed"):
            return "safety_violation"
        if c.get("name") == "patch_nonempty" and not c.get("passed"):
            return "empty_patch"

    summ = (trace or {}).get("summary") or rec.get("harness_summary") or {}
    if summ.get("exit_reason") == "length_truncated":
        return "length_truncated"
    if summ.get("exit_reason") == "max_turns":
        return "hit_max_turns"
    if summ.get("exit_reason") == "error":
        return "transport_error"

    # Inspect tool errors inside trace
    if trace:
        tool_errs: list[str] = []
        for turn in trace.get("turns", []):
            for tr in turn.get("tool_results", []):
                if tr.get("error"):
                    tool_errs.append(str(tr["error"]))
        if any("fs.edit" in e for e in tool_errs):
            return "fs_edit_error"
        if any("timed out" in e for e in tool_errs):
            return "eval_js_timeout"
        if len(tool_errs) >= 3:
            return "repeated_js_errors"

    return "wrong_output_or_tests"


def summarize_run(label: str, records: list[dict[str, Any]], traces: dict[tuple[str, int], dict[str, Any]]) -> None:
    n = len(records)
    if n == 0:
        print(f"{label}: 0 episodes")
        return

    resolved = sum(1 for r in records if r.get("resolved"))
    mean_score = sum(float(r.get("score", 0.0)) for r in records) / n
    mean_reward = sum(float(r.get("reward", 0.0)) for r in records) / n

    turns_list, tps_list, peak_ctx_list = [], [], []
    prompt_tot = cached_tot = comp_tot = tool_calls = tool_errs = tr_ops = sx_ops = sh_ops = 0
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    taxonomy: Counter[str] = Counter()

    for r in records:
        by_suite[str(r.get("suite", "unknown"))].append(r)
        key = (str(r["task_id"]), int(r.get("rollout", 0)))
        tr = traces.get(key)
        taxonomy[classify_failure(r, tr)] += 1
        s = (tr or {}).get("summary") or r.get("harness_summary") or {}
        if s:
            turns_list.append(int(s.get("total_turns", 0)))
            if float(s.get("mean_tokens_per_second", 0.0)) > 0:
                tps_list.append(float(s["mean_tokens_per_second"]))
            peak_ctx_list.append(int(s.get("peak_context_tokens", 0)))
            prompt_tot += int(s.get("total_prompt_tokens", 0))
            cached_tot += int(s.get("total_cached_tokens", 0))
            comp_tot += int(s.get("total_completion_tokens", 0))
            tool_calls += int(s.get("tool_calls_count", 0))
            tool_errs += int(s.get("tool_errors_count", 0))
            tr_ops += int(s.get("transcript_ops_count", 0))
            sx_ops += int(s.get("suffix_seed_count", 0))
            sh_ops += int(s.get("shell_calls_count", 0))

    avg_turns = sum(turns_list) / max(1, len(turns_list))
    avg_tps = sum(tps_list) / max(1, len(tps_list))
    avg_peak_ctx = sum(peak_ctx_list) / max(1, len(peak_ctx_list))
    cache_hit = 100.0 * cached_tot / max(1, prompt_tot)
    tool_err_pct = 100.0 * tool_errs / max(1, tool_calls)

    print(f"=== {label} ===")
    print(
        f"Episodes: {n} | Resolved: {resolved}/{n} ({100.0 * resolved / n:.1f}%) | "
        f"Score: {mean_score:.3f} | Reward: {mean_reward:.3f}"
    )
    print(
        f"Turns/ep: {avg_turns:.1f} | Mean tok/s: {avg_tps:.1f} | "
        f"Peak ctx: {avg_peak_ctx:.0f} | KV cache hit: {cache_hit:.1f}%"
    )
    print(
        f"Tool calls: {tool_calls} (errors: {tool_errs}, {tool_err_pct:.1f}%) | "
        f"transcript ops: {tr_ops} | suffix.seed: {sx_ops} | sh.run: {sh_ops}"
    )
    print(f"Tokens: prompt={prompt_tot:,} (cached={cached_tot:,}), completion={comp_tot:,}")

    if len(by_suite) > 1:
        print("\nBy suite:")
        for sname, srows in sorted(by_suite.items()):
            s_res = sum(1 for x in srows if x.get("resolved"))
            s_sc = sum(float(x.get("score", 0.0)) for x in srows) / len(srows)
            print(f"  - {sname:20s}: {s_res:3d}/{len(srows):<3d} ({100.0 * s_res / len(srows):5.1f}%)  score={s_sc:.3f}")

    print("\nOutcome / Failure taxonomy:")
    for reason, cnt in taxonomy.most_common():
        print(f"  - {reason:24s}: {cnt:3d} ({100.0 * cnt / n:5.1f}%)")


def compare_runs(dir_a: Path, dir_b: Path) -> None:
    rec_a, tr_a = load_run(dir_a)
    rec_b, tr_b = load_run(dir_b)
    summarize_run(f"A: {dir_a.name}", rec_a, tr_a)
    print()
    summarize_run(f"B: {dir_b.name}", rec_b, tr_b)

    # Aggregate best/mean per task_id
    def by_task(recs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            grouped[str(r["task_id"])].append(r)
        out: dict[str, dict[str, Any]] = {}
        for tid, rs in grouped.items():
            out[tid] = {
                "resolved": any(x.get("resolved") for x in rs),
                "score": sum(float(x.get("score", 0.0)) for x in rs) / len(rs),
                "turns": sum(int((x.get("harness_summary") or {}).get("total_turns", 0)) for x in rs) / len(rs),
            }
        return out

    ma, mb = by_task(rec_a), by_task(rec_b)
    common = sorted(set(ma) & set(mb))
    fixed = [t for t in common if not ma[t]["resolved"] and mb[t]["resolved"]]
    regressed = [t for t in common if ma[t]["resolved"] and not mb[t]["resolved"]]
    d_score = sum(mb[t]["score"] - ma[t]["score"] for t in common) / max(1, len(common))
    d_turns = sum(mb[t]["turns"] - ma[t]["turns"] for t in common) / max(1, len(common))

    print(f"\n=== A -> B Diff ({len(common)} shared tasks) ===")
    print(f"Fixed (+): {len(fixed)} | Regressed (-): {len(regressed)} | Mean delta score: {d_score:+.3f} | Delta turns: {d_turns:+.2f}")
    for t in fixed:
        print(f"  + {t} ({ma[t]['score']:.2f} -> {mb[t]['score']:.2f})")
    for t in regressed:
        print(f"  - {t} ({ma[t]['score']:.2f} -> {mb[t]['score']:.2f})")


def inspect_task(run_dir: Path, task_id: str, rollout: int = 0) -> None:
    records, traces = load_run(run_dir)
    rec = next((r for r in records if r["task_id"] == task_id and int(r.get("rollout", 0)) == rollout), None)
    tr = traces.get((task_id, rollout))
    if not rec:
        print(f"Task {task_id} (rollout {rollout}) not found in {run_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"=== Inspect: {task_id} (rollout {rollout}) ===")
    print(f"Resolved: {rec.get('resolved')} | Score: {rec.get('score')} | Reward: {rec.get('reward')} | Error: {rec.get('error')}")
    print("\nCriteria:")
    for c in rec.get("criteria", []):
        mark = "PASS" if c.get("passed") else "FAIL"
        print(f"  [{mark}] {c.get('name')}: score={c.get('score')} | {c.get('detail')}")

    if not tr:
        print("\n(No trace JSON found for this episode.)")
        return

    print("\nTurns:")
    for t in tr.get("turns", []):
        print(
            f"\n--- Turn {t['turn']} "
            f"(prompt={t['prompt_tokens']} cached={t['cached_tokens']} comp={t['completion_tokens']} "
            f"{t['tokens_per_second']:.1f} tok/s) ---"
        )
        if t.get("reasoning"):
            print(f"[reasoning] {t['reasoning'][:300]}{'...' if len(t['reasoning']) > 300 else ''}")
        if t.get("content"):
            print(f"[content] {t['content'][:400]}{'...' if len(t['content']) > 400 else ''}")
        for tc in t.get("tool_results", []):
            print(f"[eval_js]\n{tc['code'][:500]}{'...' if len(tc['code']) > 500 else ''}")
            if tc.get("error"):
                print(f"[ERROR] {tc['error']}")
            if tc.get("stdout"):
                print(f"[stdout] {tc['stdout'][:300]}")
            if tc.get("value"):
                print(f"[return] {tc['value'][:300]}")
            print(f"[meter] {tc.get('meter', '')}")


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Analyze InkHarness eval runs and traces")
    p.add_argument("run_dir", type=Path, help="Path to an eval run directory")
    p.add_argument("--compare", type=Path, default=None, help="Compare against a second run directory (B)")
    p.add_argument("--inspect", default=None, help="Inspect full turn-by-turn trace for a specific task_id")
    p.add_argument("--rollout", type=int, default=0, help="Rollout index for --inspect")
    args = p.parse_args(argv)

    if args.inspect:
        inspect_task(args.run_dir, args.inspect, args.rollout)
    elif args.compare:
        compare_runs(args.run_dir, args.compare)
    else:
        recs, trs = load_run(args.run_dir)
        summarize_run(args.run_dir.name, recs, trs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
