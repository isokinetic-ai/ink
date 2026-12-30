"""Replay trusted Ink eval exports on X100 and X125, one model and effort at a time."""
from __future__ import annotations

import argparse
import hashlib
from contextlib import contextmanager
from datetime import datetime
import json
import os
import platform
from pathlib import Path
import re
from statistics import mean, median
from urllib.parse import urlencode
import subprocess
import sys
import time

from trace_compare import build as build_viewer
from run_eval import REPO_ROOT, check_server_health, make_ink_invoker
from suites.automation import _load_task_from_dir, run_automation_task
from suites.base import HarnessRunConfig

MODELS = {"X100": "1 bit", "X125": "1.25 bit"}
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")


def hardware():
    chip = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                          capture_output=True, text=True).stdout.strip() or platform.machine()
    return f"{chip} · macOS {platform.mac_ver()[0]}"


def task_files(root, depth=2):
    # Never interpret a project's own workspace/task.json as another eval.
    if (root / "task.json").is_file():
        yield root / "task.json"
    elif depth:
        for child in sorted(root.iterdir()):
            if child.is_dir() and not child.is_symlink():
                yield from task_files(child, depth - 1)


def exports(roots):
    """Accept a task, an exported pack, or the ~/.ink/evals directory."""
    selected = {}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Not a directory: {root}")
        found = False
        for path in task_files(root):
            data = json.loads(path.read_text())
            if data.get("category") != "interactive_coding":
                continue
            task = _load_task_from_dir(path.parent.resolve(), "automation")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", task.task_id) or task.metadata.get("allow_exec"):
                raise ValueError(f"Invalid export ID or unrestricted shell access in {path}")
            prompts = task.metadata.get("conversation")
            if not (isinstance(prompts, list) and prompts and all(isinstance(p, str) and p for p in prompts)
                    and task.metadata["workspace_dir"] and task.metadata["verify_py"]):
                raise ValueError(f"Incomplete conversation export: {path}")
            if task.task_id in selected and selected[task.task_id] != task:
                raise ValueError(f"Duplicate task ID: {task.task_id}")
            selected[task.task_id] = task
            found = True
        if not found:
            raise ValueError(f"No exported coding tasks under {root}")
    return [selected[key] for key in sorted(selected)]


def check_holdout(adapter, tasks):
    metadata = json.loads(Path(str(adapter) + ".dpo.json").read_text())
    if hashlib.sha256(adapter.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("Adapter does not match DPO training metadata")
    if metadata.get("init_lora"):
        raise ValueError("Cannot certify a held-out split for a warm start without its training history")
    for task in tasks:
        prompt = task.metadata["conversation"][0].strip()
        if (task.task_id in metadata["task_ids"] or
                hashlib.sha256(prompt.encode()).hexdigest() in metadata["prompt_hashes"]):
            raise ValueError(f"Training overlap for {task.task_id}. Use held-out tasks.")
    return metadata["sha256"]


@contextmanager
def server(binary, model, folder, ctx, adapter=None):
    # The OS chooses the port. Only connect to the endpoint announced by our child.
    env = os.environ.copy()
    for key in ("INK_SIDECAR", "INK_CACHE_MB", "INK_DENSE"):
        env.pop(key, None)
    env.update(INK_RAM_MB="2560", INK_NO_SUFFIX="1")
    cmd = [str(binary), str(model), "--host", "127.0.0.1", "--port", "0", "--ctx", str(ctx),
           "--slots", "1", "--dense", "s2"]
    if adapter:
        cmd.extend(["--lora", f"dpo={adapter.resolve()}"])
    log = folder / "server.log"
    with log.open("w") as stream:
        proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while proc.poll() is None and time.monotonic() < deadline:
                match = re.search(r"listening on (http://127\.0\.0\.1:\d+) ", log.read_text(errors="replace"))
                if match:
                    url = match.group(1)
                    check_server_health(url)
                    yield url, proc
                    return
                time.sleep(.2)
            raise RuntimeError(f"Server failed to start. See {log}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def usage(path, prompts, effort):
    """Do not count the cumulative final trace again. Child time overlaps its parent."""
    totals = dict(prompt=0, cached=0, completion=0)
    count = 0

    def add(trace):
        summary = trace["summary"]
        for key in totals:
            totals[key] += summary[f"total_{key}_tokens"]

    with path.open() as stream:
        for line in stream:
            trace = json.loads(line)
            if count >= len(prompts) or trace["prompt"] != prompts[count] or trace["transport"]["reasoning_effort"] != effort:
                raise ValueError("Trace does not match the requested prompt or effort")
            add(trace)
            count += 1
            for child in trace.get("exploration_ids", []):
                if not re.fullmatch("[a-fA-F0-9-]+", child):
                    raise ValueError("Invalid child trace ID")
                add(json.loads((Path(str(path) + ".agents") / f"{child}.json").read_text()))
    if count != len(prompts):
        raise ValueError(f"Recorded {count}/{len(prompts)} requests")
    totals["total"] = totals["prompt"] + totals["completion"]
    return totals


def episode(task, cfg, folder, model, rollout):
    invoke = make_ink_invoker(cfg, rollout_idx=rollout)
    solve = 0.0

    def timed(*args):
        nonlocal solve
        start = time.monotonic()
        result = invoke(*args)
        solve += time.monotonic() - start
        return result

    result = run_automation_task(task, cfg, timed, folder)
    requests = folder / "tasks" / task.task_id / "trace.requests.jsonl"
    error = result.error
    try:
        tokens = usage(requests, task.metadata["conversation"], cfg.reasoning_effort)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        tokens = None
        error = error or str(exc)
    return dict(model=model, effort=cfg.reasoning_effort, task=task.task_id, rollout=rollout,
                passed=result.resolved and not error, seconds=solve, wall_seconds=result.elapsed_seconds,
                tokens=tokens, error=error, trace=str(requests), criteria=result.criteria)


def summarize(rows):
    wins = [r for r in rows if r["passed"]]
    measured = [r["tokens"] for r in rows if r["tokens"] is not None]
    return dict(attempts=len(rows), passed=len(wins), success_rate=len(wins) / len(rows),
                errors=sum(bool(r["error"]) for r in rows), mean_seconds=mean(r["seconds"] for r in rows),
                median_pass_seconds=median(r["seconds"] for r in wins) if wins else None,
                measured=len(measured), mean_tokens={k: mean(t[k] for t in measured) if measured else None
                                                   for k in ("prompt", "cached", "completion", "total")})


def report(rows, efforts, expected, out, host="", labels=MODELS):
    def fmt(x, places=1):
        return "—" if x is None else f"{x:,.{places}f}"

    left, right = labels
    summary = []
    lines = ["# Neo eval comparison", "",
             "| Effort | Model | Passed | Success | Mean s | Median pass s | Input | Cached | Output | Total | Errors |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for effort in efforts:
        for model, label in labels.items():
            group = [r for r in rows if r["effort"] == effort and r["model"] == model]
            if len(group) != expected:
                continue
            s = summarize(group)
            summary.append(dict(model=model, effort=effort, **s))
            tokens = " | ".join(fmt(t, 0) for t in s["mean_tokens"].values())
            lines.append(f"| {effort} | {model} ({label}) | {s['passed']}/{expected} | {s['success_rate']:.1%} "
                         f"| {fmt(s['mean_seconds'])} | {fmt(s['median_pass_seconds'])} | {tokens} | {s['errors']} |")
    lines += ["", "Solve time includes tool calls and excludes server startup, staging and grading. "
              "Tokens are means across fully traced attempts, including subagents. Cached tokens are part of input.",
              f"Host: {host}. One slot, 2,560 MB expert cache, S2 dense weights.",
             f"Missing token totals for {sum(r['tokens'] is None for r in rows)} attempts. Errors count as failures.",
              "", "[Compare traces side by side](traces.html)", "", "## Paired outcomes", "",
              f"| Effort | Task | Rollout | {left} | {right} |", "|---|---|---:|---|---|"]
    pairs = {}
    for row in rows:
        key = row["effort"], row["task"], row["rollout"]
        status = "error" if row["error"] else "pass" if row["passed"] else "fail"
        total = row["tokens"]["total"] if row["tokens"] else None
        pairs.setdefault(key, {})[row["model"]] = f"{status} · {row['seconds']:.2f}s · {fmt(total, 0)} tokens"
    for (effort, task, rollout), pair in pairs.items():
        anchor = urlencode(dict(task=task, r=rollout, a=f"{left} · {effort}", b=f"{right} · {effort}"))
        lines.append(f"| {effort} | [{task}](traces.html#{anchor}) | {rollout} | {pair.get(left, '—')} | {pair.get(right, '—')} |")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines[2:4 + len(summary)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", nargs="+", required=True, type=Path, help="Trusted export pack(s) or parent directory")
    parser.add_argument("--efforts", nargs="+", choices=EFFORTS, default=["none", "low", "medium", "high"],
                        help="Effort modes to compare (default: none low medium high)")
    parser.add_argument("--models-dir", type=Path, default=Path(os.getenv("INK_MODELS_DIR") or REPO_ROOT / "models"))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "eval_runs" / datetime.now().strftime("neo_%Y%m%d_%H%M%S"))
    parser.add_argument("--rollouts", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--episode-timeout", type=float, default=900)
    parser.add_argument("--native-files", action="store_true")
    parser.add_argument("--adapter", type=Path, help="Compare a DPO GGUF against its unadapted Neo base")
    parser.add_argument("--base-model", choices=MODELS, help="Neo quantization for --adapter (default X100)")
    args = parser.parse_args()
    if args.base_model and not args.adapter:
        parser.error("--base-model requires --adapter")
    if not 0 <= args.temperature <= 2:
        parser.error("Temperature must be between 0 and 2")
    if len(set(args.efforts)) != len(args.efforts) or min(args.rollouts, args.max_tokens, args.max_turns, args.ctx, args.episode_timeout) <= 0:
        parser.error("Use distinct efforts and positive limits")
    try:
        tasks = exports(args.tasks_dir)
        adapter_hash = check_holdout(args.adapter, tasks) if args.adapter else None
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    models = {name: args.models_dir.resolve() / f"Inkling-2-Mini-Full-{name}-k4.gguf" for name in MODELS}
    labels = MODELS
    if args.adapter:
        base = args.base_model or "X100"
        labels = {base: MODELS[base], base + "-DPO": MODELS[base] + " + DPO"}
        models = {name: models[base] for name in labels}
    ink, binary = [REPO_ROOT / ".build/release" / name for name in ("ink", "ink-server")]
    for path in [ink, binary, *models.values(), *(Path(str(m) + ".inkx") for m in models.values())]:
        if not path.is_file():
            parser.error(f"Missing {path}")
    runtime = ink.resolve().parent / "InkPython"
    if not (os.access(runtime / "wasmtime", os.X_OK) and
            all((runtime / f).is_file() for f in ("python.wasm", "python312.zip"))):
        parser.error("Missing InkPython runtime. Run make ink-python.")
    out = args.out.resolve()
    if out.exists():
        parser.error(f"Choose a new output directory: {out}")
    out.mkdir(mode=0o700, parents=True)
    manifest = dict(host=hardware(), options=vars(args), tasks={t.task_id: t.metadata["source_dir"] for t in tasks},
                    models=models, adapter_sha256=adapter_hash, context=args.ctx, slots=1, ram_mb=2560, system_prompt="built-in Python")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    expected = len(tasks) * args.rollouts
    rows = []
    print(f"{expected * len(models) * len(args.efforts)} attempts → {out}", flush=True)
    for effort in args.efforts:
        for name, model in models.items():
            folder = out / effort / name
            folder.mkdir(parents=True)
            print(f"Loading {name} · {effort}", flush=True)
            adapter = args.adapter if name.endswith("-DPO") else None
            with server(binary, model, folder, args.ctx, adapter) as (url, proc):
                cfg = HarnessRunConfig(ink_bin=ink, lora="dpo" if adapter else None, server_url=url, reasoning_effort=effort,
                                       temperature=args.temperature, seed=args.seed, max_tokens=args.max_tokens,
                                       context_limit=args.ctx, max_turns=args.max_turns, native_files=args.native_files,
                                       python_wasi=True, episode_timeout=args.episode_timeout)
                for task in tasks:
                    for rollout in range(args.rollouts):
                        row = episode(task, cfg, folder / f"rollout_{rollout}", name, rollout)
                        if proc.poll() is not None:
                            raise RuntimeError(f"Server exited. See {folder / 'server.log'}")
                        rows.append(row)
                        with (out / "episodes.jsonl").open("a") as stream:
                            print(json.dumps(row), file=stream)
                        status = row["error"] or ("PASS" if row["passed"] else "FAIL")
                        print(f"  {task.task_id} #{rollout}: {status} ({row['seconds']:.2f}s)", flush=True)
            table = report(rows, args.efforts, expected, out, manifest["host"], labels)
            print(table, flush=True)
    print(out / "report.md")
    print(build_viewer(out, rows))
    return int(any(r["error"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
