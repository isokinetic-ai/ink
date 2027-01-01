#!/usr/bin/env python3
"""Unified evaluation & rollout driver for InkHarness (Coding + OpenClaw-style Automation).

Examples:
  # Run the built-in OpenClaw-style automation starter pack natively on macOS:
  python3 tools/eval/run_eval.py --suite automation --server http://127.0.0.1:8080 --workers 4

  # Run an external PinchBench or ShellBench task directory:
  python3 tools/eval/run_eval.py --suite automation --tasks-dir ~/pinchbench/tasks --server http://127.0.0.1:8080

  # Run a 10-task SWE-bench Verified dev slice using Apple's `container` microVMs (no Docker/Podman):
  python3 tools/eval/run_eval.py --suite swebench --split dev --limit 10 --workers 2 --server http://127.0.0.1:8080

  # Run BOTH suites in one benchmark pass with a LoRA adapter & 4x GRPO rollouts:
  python3 tools/eval/run_eval.py --suite all --limit 10 --lora harness --temperature 0.6 --rollouts 4 --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from suites.automation import DEFAULT_STARTER_DIR, load_automation_tasks, run_automation_task
from suites.base import EvalRecord, HarnessRunConfig, TaskSpec
from suites.harbor import fit_python, load_harbor_tasks, run_harbor_task
from suites.swebench import (
    DEFAULT_CACHE_PATH,
    DEFAULT_IMAGE_TEMPLATE,
    load_swebench_tasks,
    run_swebench_task,
)


def default_ink_bin() -> Path:
    for rel in (".build/release/ink", ".build/debug/ink"):
        p = REPO_ROOT / rel
        if p.exists():
            return p
    return REPO_ROOT / ".build/release/ink"


@contextmanager
def bash_container(cfg, workspace, cmd):
    if not cfg.bash_image:
        yield
        return
    binary = cfg.container_bin or "container"
    name = "ink-bash-" + uuid.uuid4().hex
    subprocess.run([binary, "run", "-d", "--rm", "--name", name, "--network", "none",
                    "--cpus", "1", "--memory", "512M", "-v", f"{workspace.resolve()}:/work",
                    "--entrypoint", "/bin/sleep", cfg.bash_image, "infinity"],
                   check=True, timeout=120, stdout=subprocess.DEVNULL)
    try:
        cmd.extend(["--bash", "--container", name, "--container-workdir", "/work", "--container-bin", binary])
        yield
    finally:
        subprocess.run([binary, "stop", name], check=True, timeout=60, stdout=subprocess.DEVNULL)


def check_server_health(server_url: str) -> dict[str, Any]:
    url = server_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        # Fallback to /v1/models for generic OpenAI-compatible servers (e.g. frontier teacher API)
        with urllib.request.urlopen(server_url.rstrip("/") + "/v1/models", timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))


def make_ink_invoker(cfg: HarnessRunConfig, rollout_idx: int = 0):
    """Build an `InkInvoker` closure that executes `.build/release/ink` and captures its trace JSON."""

    def invoke(
        task: TaskSpec,
        workspace_dir: Path,
        trace_json_path: Path,
        container_name: Optional[str],
        container_workdir: Optional[str],
        container_setup: Optional[str],
        extra_system: Optional[str],
        allow_exec: bool,
    ) -> tuple[int, str, str, Optional[dict[str, Any]]]:
        prompt_file = trace_json_path.parent / f"prompt_{task.task_id}.txt"
        prompt_file.parent.mkdir(parents=True, exist_ok=True)
        conversation = task.metadata.get("conversation")
        if conversation is not None:
            if not isinstance(conversation, list) or not conversation or not all(isinstance(p, str) and p for p in conversation):
                raise ValueError("conversation must be a nonempty list of prompts")
            prompt_file = prompt_file.with_suffix(".json")
            prompt_file.write_text(json.dumps(conversation, ensure_ascii=False), encoding="utf-8")
        else:
            prompt_file.write_text(task.prompt, encoding="utf-8")

        cmd = [
            str(cfg.ink_bin),
            "--server",
            cfg.server_url,
            "--dir",
            str(workspace_dir),
            "--model-name",
            cfg.model_name,
            "--reasoning-effort",
            cfg.reasoning_effort,
            "--temperature",
            str(cfg.temperature),
            "--max-tokens",
            str(cfg.max_tokens),
            "--ctx",
            str(cfg.context_limit),
            "--max-turns",
            str(cfg.max_turns),
            "--trace",
            str(trace_json_path),
            "--task-id",
            task.task_id,
            "--suite",
            task.suite,
            "--conversation-file" if conversation is not None else "--prompt-file",
            str(prompt_file),
            "--quiet",
        ]
        if conversation is not None:
            turns_path = trace_json_path.with_suffix(".requests.jsonl")
            turns_path.write_text("", encoding="utf-8")
            cmd.extend(["--trace-jsonl", str(turns_path)])
        if cfg.python_wasi:
            cmd.append("--python-ink" if cfg.python_bridge else "--python")
        if cfg.swift_build:
            cmd.append("--swift-build")
        if cfg.native_files:
            cmd.append("--native-files")
        if cfg.redirect_reads:
            cmd.append("--redirect-reads")
        if cfg.reasoning_rewind:
            cmd.append("--reasoning-rewind")
        if cfg.detect_repeats:
            cmd.append("--detect-repeats")
        if cfg.helper_server:
            cmd.extend(["--helper-server", cfg.helper_server, "--helper-turns", str(cfg.helper_turns)])
        if cfg.helper_first:
            cmd.extend(["--helper-first", str(cfg.helper_first)])
        if cfg.helper_unsure:
            cmd.extend(["--helper-unsure", str(cfg.helper_unsure)])
        if cfg.helper_thinks:
            cmd.append("--helper-thinks")
        if cfg.helper_random:
            cmd.extend(["--helper-random", str(cfg.helper_random)])
        if cfg.lora:
            cmd.extend(["--lora", cfg.lora, "--lora-scale", str(cfg.lora_scale)])
        for key in ("top_k", "top_p", "min_p", "tool_temperature", "reasoning_loop_temperature", "reasoning_repeat_margin", "presence_penalty", "frequency_penalty"):
            value = getattr(cfg, key)
            if value is not None:
                cmd.extend(["--" + key.replace("_", "-"), str(value)])
        if cfg.seed is not None:
            cmd.extend(["--seed", str(cfg.seed + rollout_idx)])
        elif rollout_idx > 0:
            cmd.extend(["--seed", str(1000 + rollout_idx)])
        if cfg.eval_timeout is not None:
            cmd.extend(["--eval-timeout", str(cfg.eval_timeout)])
        if cfg.max_output_chars is not None:
            cmd.extend(["--max-output-chars", str(cfg.max_output_chars)])
        if cfg.system_prompt_file is not None:
            cmd.extend(["--system-prompt-file", str(cfg.system_prompt_file)])
        if allow_exec and not container_name and not cfg.python_bridge:
            cmd.append("--commands")
        if container_name:
            cmd.extend(["--container", container_name])
            if container_workdir:
                cmd.extend(["--container-workdir", container_workdir])
            if cfg.container_bin:
                cmd.extend(["--container-bin", cfg.container_bin])
            if container_setup:
                cmd.extend(["--container-setup", container_setup])
        elif cfg.python_wasi and container_workdir:
            cmd.extend(["--python-root", container_workdir])
            for name, place in task.metadata.get("add_dirs", {}).items():
                cmd.extend(["--add-dir", f"{place}::{name}"])
            if runner := task.metadata.get("command_runner"):
                cmd.extend(["--command-runner", str(runner)])
        if extra_system:
            extra_file = trace_json_path.parent / "extra_system.txt"
            extra_file.write_text(extra_system, encoding="utf-8")
            cmd.extend(["--extra-system-file", str(extra_file)])

        try:
            with bash_container(cfg, workspace_dir, cmd):
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.episode_timeout)
            rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            rc = -1
            stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = (
                (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
                + f"\n[episode timed out after {cfg.episode_timeout:.0f}s]"
            )

        trace_data: Optional[dict[str, Any]] = None
        if trace_json_path.exists():
            try:
                trace_data = json.loads(trace_json_path.read_text(encoding="utf-8"))
            except Exception:
                trace_data = None
        return rc, stdout, stderr, trace_data

    return invoke


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Unified InkHarness evaluation & RL rollout suite (SWE-bench Verified + OpenClaw Automation)"
    )
    p.add_argument(
        "--suite",
        choices=["automation", "swebench", "harbor", "all"],
        default="automation",
        help="Which benchmark suite(s) to run",
    )
    p.add_argument("--server", default="http://127.0.0.1:8080", help="OpenAI-compatible ink-server URL")
    p.add_argument("--ink-bin", type=Path, default=default_ink_bin(), help="Path to `ink` CLI binary")
    p.add_argument("--model-name", default="inkling-2-mini", help="Model name sent to server")
    p.add_argument("--lora", default=None, help="Optional LoRA adapter name loaded in ink-server")
    p.add_argument("--lora-scale", type=float, default=1.0, help="LoRA scale")
    p.add_argument("--reasoning-effort", default="low", help="Reasoning effort (none|minimal|low|medium|high)")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (use >0 with --rollouts >1)")
    p.add_argument("--top-k", type=int)
    p.add_argument("--top-p", type=float)
    p.add_argument("--min-p", type=float)
    p.add_argument("--reasoning-rewind", action="store_true")
    p.add_argument("--reasoning-repeat-margin", type=float)
    p.add_argument("--reasoning-loop-temperature", type=float)
    p.add_argument("--tool-temperature", type=float)
    p.add_argument("--presence-penalty", type=float)
    p.add_argument("--frequency-penalty", type=float)
    p.add_argument("--seed", type=int, default=None, help="Base RNG seed (incremented per rollout)")
    p.add_argument("--max-tokens", type=int, default=4096, help="Max completion tokens per turn")
    p.add_argument("--ctx", type=int, default=32768, help="Server context limit for meter reporting")
    p.add_argument("--max-turns", type=int, default=24, help="Max tool-use turns per episode")
    p.add_argument("--eval-timeout", type=float, default=None, help="Per code tool call timeout (seconds)")
    p.add_argument("--max-output-chars", type=int, default=None, help="Max tool output chars before truncation")
    p.add_argument("--episode-timeout", type=float, default=600.0, help="Max wall time per episode (seconds)")
    p.add_argument("--allow-exec", action="store_true", help="Let Python run Bash commands in automation tasks")
    p.add_argument("--system-prompt-file", type=Path, default=None, help="Override InkHarness system prompt from file")
    p.add_argument("--bash-image", help="Run Bash in a fresh offline Apple container per automation episode")
    p.add_argument("--network", action="store_true", help="harbor: give task containers a network")
    p.add_argument("--python-ink", dest="python_bridge", action="store_true")
    p.add_argument("--python", dest="python_wasi", action="store_true")
    p.add_argument("--commands", action="store_true", help="with --suite harbor --python: Python's bash() and subprocess run in the task's container")
    p.add_argument("--swift-build", action="store_true", help="Enable local Xcode builds for Swift app tasks")
    p.add_argument("--native-files", action="store_true")
    p.add_argument("--redirect-reads", action="store_true")
    p.add_argument("--detect-repeats", action="store_true")
    p.add_argument("--helper-server", help="Server with a larger version of the model, which takes over for a few turns when the agent is stuck")
    p.add_argument("--helper-turns", type=int, default=3)
    p.add_argument("--helper-first", type=int, help="The helper takes this many turns at the start")
    p.add_argument("--helper-unsure", type=int, help="The helper rewrites turns with this many unsure tokens")
    p.add_argument("--helper-thinks", action="store_true", help="With --helper-unsure: it writes only the thought, the usual model the rest")
    p.add_argument("--helper-random", type=float, help="For comparison: the helper rewrites this many turns per 1,000 tokens, at random")
    p.add_argument("--extra-system", default=None, help="Optional extra system prompt instructions")
    p.add_argument(
        "--swebench-prompt-style",
        choices=["minimal", "concise", "workflow"],
        default="minimal",
        help="SWE-bench instance prompt template style (default: minimal)",
    )

    # Parallelism & RL rollouts
    p.add_argument("--workers", type=int, default=2, help="Parallel task workers (match ink-server --slots)")
    p.add_argument("--rollouts", type=int, default=1, help="Rollouts per task (e.g. 4 or 8 for pass@k / GRPO)")

    # SWE-bench Verified options (Apple Containerization)
    p.add_argument("--swebench-dataset", type=Path, default=None, help="Local SWE-bench Verified JSON/JSONL file")
    p.add_argument("--swebench-cache", type=Path, default=DEFAULT_CACHE_PATH, help="HF download cache path")
    p.add_argument("--split", choices=["all", "dev", "test"], default="dev", help="SWE-bench deterministic split")
    p.add_argument("--repo", default=None, help="Filter SWE-bench tasks by repo substring (e.g. django)")
    p.add_argument("--image-template", default=DEFAULT_IMAGE_TEMPLATE, help="OCI image template for SWE-bench")
    p.add_argument("--container-bin", default=None, help="Explicit path to Apple `container` binary")
    p.add_argument("--vm-cpus", type=int, default=4, help="vCPUs per Apple microVM")
    p.add_argument("--vm-memory", default="4G", help="RAM per Apple microVM")

    # Automation (OpenClaw / PinchBench / ShellBench) options
    p.add_argument(
        "--tasks-dir",
        type=Path,
        default=None,
        help=f"Automation tasks dir (default: {DEFAULT_STARTER_DIR})",
    )
    p.add_argument("--category", default=None, help="Filter automation tasks by category")
    p.add_argument("--judge-url", default=None, help="Optional OpenAI-compatible URL for rubric-only tasks")
    p.add_argument("--judge-model", default=None, help="Optional model name for rubric judging")
    p.add_argument("--keep-workspaces", action="store_true", help="Keep post-run automation workspaces for inspection")

    # Selection & Output
    p.add_argument("--ids", default=None, help="Comma-separated task IDs to run")
    p.add_argument("--limit", type=int, default=None, help="Limit number of tasks per suite")
    p.add_argument("--offset", type=int, default=0, help="Skip first N tasks")
    p.add_argument("--out", type=Path, default=None, help="Output run directory (default: eval_runs/<timestamp>)")
    p.add_argument("--resume", action="store_true", help="Skip (task_id, rollout) pairs already in results.jsonl")
    p.add_argument("--list", action="store_true", help="List selected tasks and exit without running")
    p.add_argument("--skip-health-check", action="store_true", help="Skip initial server /health check")
    args = p.parse_args(argv)
    if args.python_bridge:
        args.python_wasi = True
        if args.native_files:
            p.error("--python-ink and --native-files are exclusive")
    if args.swift_build and not (args.python_wasi and args.native_files and args.suite == "automation"):
        p.error("--swift-build requires --suite automation --python --native-files")
    if args.bash_image and (args.suite != "automation" or args.python_wasi or args.native_files or
                            args.allow_exec or args.system_prompt_file):
        p.error("--bash-image is a standalone automation profile")
    if args.commands and not (args.suite == "harbor" and args.python_wasi):
        p.error("--commands requires --suite harbor --python")
    if args.suite == "automation" and not args.python_wasi and not args.bash_image:
        args.python_wasi = args.native_files = True   # ink's default
    if args.top_k is not None and not 0 <= args.top_k <= 2147483647:
        p.error("--top-k must be a nonnegative 32-bit integer")
    if args.tool_temperature is not None and not 0 <= args.tool_temperature <= 2:
        p.error("--tool-temperature must be in [0, 2]")
    if args.reasoning_rewind and (args.reasoning_loop_temperature is not None or
                                  args.reasoning_repeat_margin is not None or
                                  args.presence_penalty or args.frequency_penalty):
        p.error("--reasoning-rewind cannot be combined with penalties or adaptive temperature")
    if args.reasoning_repeat_margin is not None and not 0 < args.reasoning_repeat_margin <= 5:
        p.error("--reasoning-repeat-margin must be in (0, 5]")
    if args.reasoning_loop_temperature is not None and not args.temperature < args.reasoning_loop_temperature <= 2:
        p.error("--reasoning-loop-temperature must exceed --temperature and be at most 2")
    return args


def make_config(args: argparse.Namespace) -> HarnessRunConfig:
    return HarnessRunConfig(
        ink_bin=args.ink_bin.resolve(),
        server_url=args.server,
        model_name=args.model_name,
        lora=args.lora,
        lora_scale=args.lora_scale,
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        reasoning_rewind=args.reasoning_rewind,
        reasoning_repeat_margin=args.reasoning_repeat_margin,
        reasoning_loop_temperature=args.reasoning_loop_temperature,
        tool_temperature=args.tool_temperature,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty,
        seed=args.seed,
        max_tokens=args.max_tokens,
        context_limit=args.ctx,
        max_turns=args.max_turns,
        eval_timeout=args.eval_timeout,
        max_output_chars=args.max_output_chars,
        episode_timeout=args.episode_timeout,
        allow_exec=args.allow_exec,
        container_bin=args.container_bin,
        system_prompt_file=args.system_prompt_file.resolve() if args.system_prompt_file else None,
        extra_system=args.extra_system,
        redirect_reads=args.redirect_reads,
        bash_image=args.bash_image, python_bridge=args.python_bridge,
        python_wasi=args.python_wasi, commands=args.commands,
        native_files=args.native_files, swift_build=args.swift_build, detect_repeats=args.detect_repeats, helper_server=args.helper_server, helper_turns=args.helper_turns, helper_first=args.helper_first, helper_unsure=args.helper_unsure, helper_random=args.helper_random, helper_thinks=args.helper_thinks,
    )


def infrastructure_error(record: dict[str, Any]) -> bool:
    """Whether an episode (or its trace) ended because the machinery failed, which says nothing about the model."""
    error = record.get("error") or (record.get("eval") or {}).get("error")
    return str(error or "").startswith("infrastructure")


def drop_infrastructure_errors(path: Path) -> int:
    """Move such lines of a .jsonl file to NAME.infrastructure.jsonl beside it; returns how many."""
    if not path.exists():
        return 0
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = [l for l in lines if infrastructure_error(json.loads(l))]
    if bad:
        with path.with_suffix(".infrastructure.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n".join(bad) + "\n")
        path.write_text("".join(l + "\n" for l in lines if l not in set(bad)), encoding="utf-8")
    return len(bad)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    id_list = [x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else None

    tasks: list[TaskSpec] = []
    if args.suite in ("automation", "all"):
        auto_tasks = load_automation_tasks(
            tasks_dir=args.tasks_dir,
            ids=id_list,
            category=args.category,
            limit=args.limit,
            offset=args.offset,
        )
        tasks.extend(auto_tasks)

    if args.suite in ("swebench", "all"):
        swe_tasks = load_swebench_tasks(
            dataset_path=args.swebench_dataset,
            cache_path=args.swebench_cache,
            ids=id_list,
            repo=args.repo,
            split=None if args.split == "all" else args.split,
            limit=args.limit,
            offset=args.offset,
            image_template=args.image_template,
            prompt_style=args.swebench_prompt_style,
        )
        tasks.extend(swe_tasks)

    if args.suite == "harbor":
        if not args.tasks_dir:
            print("--suite harbor needs --tasks-dir", file=sys.stderr)
            return 2
        found, left_out = load_harbor_tasks(args.tasks_dir, id_list, args.limit, args.offset), {}
        if args.python_wasi:   # works on a local copy of each task's folder, see suites/local_files.py
            found, left_out = fit_python(found, args.commands)
            for k, v in left_out.items():
                print(f"left out {k}: {v}")
        tasks.extend(found)

    if not tasks:
        print("No tasks matched the given filters.", file=sys.stderr)
        return 1

    if args.list:
        print(f"Selected {len(tasks)} task(s):")
        for idx, t in enumerate(tasks, start=1):
            print(f"  {idx:3d}. [{t.suite}] {t.task_id} ({t.category})")
        return 0

    if any(t.metadata.get("hidden_tests") and (args.allow_exec or t.metadata.get("allow_exec"))
           for t in tasks) and not args.bash_image:
        print("Hidden tests require workspace isolation. Remove --allow-exec or use --bash-image.", file=sys.stderr)
        return 2

    if not args.ink_bin.exists():
        print(f"Error: ink binary not found at {args.ink_bin}. Run `make ink` first.", file=sys.stderr)
        return 2

    if not args.skip_health_check:
        try:
            health = check_server_health(args.server)
            print(f"Connected to server {args.server} ({health.get('status', 'ok')})")
        except Exception as exc:
            print(f"Error: cannot reach server at {args.server}: {exc}", file=sys.stderr)
            return 2

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{args.suite}_{args.lora or 'base'}_{stamp}"
    run_dir = (args.out or (REPO_ROOT / "eval_runs" / tag)).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = run_dir / "results.jsonl"
    traces_jsonl = run_dir / "traces.jsonl"

    cfg = make_config(args)

    manifest = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "suite": args.suite,
        "task_count": len(tasks),
        "rollouts": args.rollouts,
        "workers": args.workers,
        "server": args.server,
        "model_name": args.model_name,
        "lora": args.lora,
        "lora_scale": args.lora_scale,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "reasoning_rewind": args.reasoning_rewind,
        "reasoning_repeat_margin": args.reasoning_repeat_margin,
        "reasoning_loop_temperature": args.reasoning_loop_temperature,
        "tool_temperature": args.tool_temperature,
        "presence_penalty": args.presence_penalty,
        "frequency_penalty": args.frequency_penalty,
        "seed": args.seed,
        "max_turns": args.max_turns,
        "extra_system": args.extra_system,
        "max_tokens": args.max_tokens,
        "guard_bash": os.environ.get("INK_GUARD_BASH") == "1",
        "bootstrap_bash": os.environ.get("INK_BOOTSTRAP_BASH") == "1",
        "redirect_reads": args.redirect_reads,
        "bash_image": args.bash_image, "python_bridge": args.python_bridge,
        "python_wasi": args.python_wasi, "commands": args.commands,
        "native_files": args.native_files, "swift_build": args.swift_build, "detect_repeats": args.detect_repeats, "helper_server": args.helper_server, "helper_turns": args.helper_turns, "helper_first": args.helper_first, "helper_unsure": args.helper_unsure, "helper_random": args.helper_random, "helper_thinks": args.helper_thinks,
        "ctx": args.ctx,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Resume support
    completed_keys: set[tuple[str, int]] = set()
    existing_records: list[dict[str, Any]] = []
    if args.resume and results_jsonl.exists():
        redo = drop_infrastructure_errors(results_jsonl)
        drop_infrastructure_errors(traces_jsonl)
        if redo:
            print(f"Redoing {redo} episode(s) that a container or other infrastructure error ended")
        for line in results_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            existing_records.append(rec)
            completed_keys.add((str(rec["task_id"]), int(rec.get("rollout", 0))))

    work_items: list[tuple[TaskSpec, int]] = []
    for task in tasks:
        for r in range(args.rollouts):
            if (task.task_id, r) not in completed_keys:
                work_items.append((task, r))

    print(
        f"Running {len(work_items)} episode(s) ({len(tasks)} task(s) x {args.rollouts} rollout(s)) "
        f"with {args.workers} worker(s) -> {run_dir}"
    )

    write_lock = threading.Lock()
    all_records: list[dict[str, Any]] = list(existing_records)
    t_start = time.monotonic()

    def run_one(item: tuple[TaskSpec, int]) -> dict[str, Any]:
        task, rollout_idx = item
        ep_dir = run_dir if args.rollouts == 1 else (run_dir / f"rollout_{rollout_idx}")
        invoker = make_ink_invoker(cfg, rollout_idx=rollout_idx)
        if task.suite == "swebench_verified":
            rec = run_swebench_task(
                task,
                cfg,
                invoker,
                ep_dir,
                cpus=args.vm_cpus,
                memory=args.vm_memory,
            )
        elif task.suite == "harbor":
            rec = run_harbor_task(task, cfg, invoker, ep_dir, network=args.network)
        else:
            rec = run_automation_task(
                task,
                cfg,
                invoker,
                ep_dir,
                judge_url=args.judge_url,
                judge_model=args.judge_model,
                keep_workspace=args.keep_workspaces,
            )
        rec_dict = rec.to_dict()
        rec_dict["rollout"] = rollout_idx

        with write_lock:
            with results_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec_dict) + "\n")
            if rec.trace_path and Path(rec.trace_path).exists():
                try:
                    tr = json.loads(Path(rec.trace_path).read_text(encoding="utf-8"))
                    tr["eval"] = {
                        "resolved": rec.resolved,
                        "score": rec.score,
                        "reward": rec.reward,
                        "rollout": rollout_idx,
                        "criteria": rec.criteria,
                        "error": rec.error,
                    }
                    with traces_jsonl.open("a", encoding="utf-8") as tf:
                        tf.write(json.dumps(tr) + "\n")
                except Exception:
                    pass
            status = "PASS" if rec.resolved else "FAIL"
            summ = rec.harness_summary
            turns = summ.get("total_turns", 0)
            tps = summ.get("mean_tokens_per_second", 0.0)
            err_note = f" | err={rec.error[:70]}" if rec.error else ""
            r_tag = f" r={rollout_idx}" if args.rollouts > 1 else ""
            print(
                f"  [{status}] {task.suite}:{task.task_id}{r_tag} "
                f"score={rec.score:.2f} reward={rec.reward:.2f} "
                f"turns={turns} tok/s={tps:.1f} time={rec.elapsed_seconds:.1f}s{err_note}",
                flush=True,
            )
        return rec_dict

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(run_one, item) for item in work_items]
        for fut in concurrent.futures.as_completed(futs):
            all_records.append(fut.result())

    elapsed_total = time.monotonic() - t_start
    broken = sum(1 for r in all_records if infrastructure_error(r))
    all_records = [r for r in all_records if not infrastructure_error(r)]
    total = len(all_records)
    resolved_n = sum(1 for r in all_records if r.get("resolved"))
    mean_score = sum(float(r.get("score", 0.0)) for r in all_records) / max(1, total)
    mean_reward = sum(float(r.get("reward", 0.0)) for r in all_records) / max(1, total)

    # pass@k summary if multiple rollouts
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in all_records:
        by_task.setdefault(str(r["task_id"]), []).append(r)
    pass_at_k = sum(1 for rs in by_task.values() if any(x.get("resolved") for x in rs))

    print("\n" + "=" * 72)
    print(f"Run complete in {elapsed_total:.1f}s -> {run_dir}")
    print(
        f"Resolved: {resolved_n}/{total} ({100.0 * resolved_n / max(1, total):.1f}%) | "
        f"Mean score: {mean_score:.3f} | Mean reward: {mean_reward:.3f}"
    )
    if args.rollouts > 1:
        print(f"pass@{args.rollouts}: {pass_at_k}/{len(by_task)} ({100.0 * pass_at_k / max(1, len(by_task)):.1f}%)")
    if broken:
        print(f"Left out: {broken} episode(s) ended by infrastructure errors; run again with --resume to redo them")
    print(f"Inspect traces:  python3 tools/eval/analyze_traces.py {run_dir}")
    print(f"Export training: python3 tools/eval/export_training.py {run_dir} --format sft")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
