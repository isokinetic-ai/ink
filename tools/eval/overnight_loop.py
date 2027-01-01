#!/usr/bin/env python3
"""Unattended overnight self-improvement loop for InkHarness + Inkling 2 Mini on Apple Silicon.

Automates the full collect -> curate -> train (local MLX QLoRA) -> convert (.gguf) ->
validate (held-out SWE-bench + OpenClaw automation gate) -> KEEP/DISCARD -> optional
prompt co-optimization loop across multiple rounds.

Design guarantees:
  - Strict train/val split: trains ONLY on disjoint SWE-bench tasks (default: `test` split
    tasks) and validates ONLY on held-out `dev` tasks + the 6-task automation starter pack.
  - Zero GPU/RAM contention: cleanly stops `ink-server` before MLX QLoRA training and
    restarts it with the candidate `.gguf` LoRA for validation.
  - Crash-resumable (`--resume`) with live `OVERNIGHT_REPORT.md` & `state.json`.

Example (kick off before bed on M5 Max):
  python3 tools/eval/overnight_loop.py \
      --model models/Inkling-2-Mini-AD-IQ2_M.gguf \
      --dspark models/dspark-Inkling-2-Mini-Q8_0.gguf \
      --rounds 3 --train-tasks 12 --rollouts 4 --val-tasks 10 --workers 4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from shared_policy import checked_metrics, curate, improves, propose


def default_mlx_python() -> str:
    candidates = [
        "/opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11",
        *sorted(str(p) for p in Path("/opt/homebrew/Cellar/omlx").glob("*/libexec/bin/python3*") if p.is_file()),
        shutil.which("python3") or sys.executable,
    ]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return sys.executable


class ManagedInkServer:
    """Starts and stops `.build/release/ink-server` cleanly between eval and MLX training phases."""

    def __init__(
        self,
        *,
        server_bin: Path,
        model_path: Path,
        dspark_path: Optional[Path],
        port: int,
        ctx: int,
        slots: int,
        kv_format: str,
        kv_sparse: int,
        prefill_mode: str,
        cache_dir: Path,
        lora_path: Optional[Path] = None,
        lora_name: str = "active",
        log_path: Optional[Path] = None,
    ) -> None:
        self.server_bin = server_bin
        self.model_path = model_path
        self.dspark_path = dspark_path
        self.port = port
        self.ctx = ctx
        self.slots = slots
        self.kv_format = kv_format
        self.kv_sparse = kv_sparse
        self.prefill_mode = prefill_mode
        self.cache_dir = cache_dir
        self.lora_path = lora_path
        self.lora_name = lora_name
        self.log_path = log_path
        self.url = f"http://127.0.0.1:{port}"
        self._proc: Optional[subprocess.Popen] = None
        self._log_fh = None

    def start(self, timeout_s: float = 120.0) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.server_bin),
            str(self.model_path),
            "--port",
            str(self.port),
            "--ctx",
            str(self.ctx),
            "--slots",
            str(self.slots),
            "--suffix",
            "--checkpoints",
            "8",
            "--cache-dir",
            str(self.cache_dir),
        ]
        if self.kv_sparse > 0:
            cmd.extend(["--kv-sparse", str(self.kv_sparse)])
        if self.dspark_path and self.dspark_path.exists():
            cmd.extend(["--dspark", str(self.dspark_path)])
        if self.lora_path and not self.lora_path.is_file():
            raise FileNotFoundError(self.lora_path)
        if self.lora_path:
            cmd.extend(["--lora", f"{self.lora_name}={self.lora_path}"])

        env = os.environ.copy()
        if self.prefill_mode:
            env["INK_PF"] = self.prefill_mode
        if self.kv_format:
            env["INK_KV"] = self.kv_format

        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self.log_path.open("a", encoding="utf-8")
            stdout_dst = self._log_fh
            stderr_dst = subprocess.STDOUT
        else:
            stdout_dst = subprocess.DEVNULL
            stderr_dst = subprocess.DEVNULL

        self._proc = subprocess.Popen(cmd, env=env, stdout=stdout_dst, stderr=stderr_dst)

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"ink-server exited early (code {self._proc.returncode}); check {self.log_path}"
                )
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.5)
        self.stop()
        raise RuntimeError(f"ink-server did not become healthy on {self.url} within {timeout_s:.0f}s")

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def __enter__(self) -> "ManagedInkServer":
        try:
            self.start()
        except Exception:
            self.stop()
            raise
        return self

    def __exit__(self, *args) -> None:
        self.stop()


def run_cmd(cmd: list[str], *, check: bool = True) -> int:
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def write_report(state: dict[str, Any], report_path: Path) -> None:
    lines = [
        "# InkHarness Overnight Self-Improvement Report",
        "",
        f"- **Started:** {state.get('started_at')}",
        f"- **Updated:** {dt.datetime.now(dt.timezone.utc).isoformat()}",
        f"- **Model:** `{state.get('model')}` (`INK_KV={state.get('kv_format')}`, `--kv-sparse {state.get('kv_sparse')}`, `INK_PF={state.get('prefill_mode')}`)",
        f"- **Best LoRA:** `{state.get('best_lora') or '(base model)'}`",
        "",
        "| Round | Decision | Val SWE-bench | Val Reward | Val Peak Ctx | Val Err% | Automation Gate | Train Examples | LoRA |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for entry in state.get("rounds", []):
        sv = entry.get("val_swebench") or {}
        av = entry.get("val_automation") or {}
        sv_str = f"{sv.get('resolved', 0)}/{sv.get('n', 0)} ({100.0 * sv.get('resolve_rate', 0.0):.0f}%)" if sv.get("n") else "—"
        av_str = f"{av.get('resolved', 0)}/{av.get('n', 0)} ({100.0 * av.get('resolve_rate', 0.0):.0f}%)" if av.get("n") else "—"
        lines.append(
            f"| `{entry['label']}` | **{entry['decision']}** | {sv_str} | "
            f"{sv.get('mean_reward', 0.0):.3f} | {sv.get('mean_peak_ctx', 0):,} | "
            f"{100.0 * sv.get('tool_error_rate', 0.0):.1f}% | {av_str} | "
            f"{entry.get('train_examples', 0)} | `{Path(entry['lora_path']).name if entry.get('lora_path') else 'base'}` |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unattended overnight LoRA + prompt optimization loop for InkHarness")
    # Model & server settings (matching real-world deployment config)
    p.add_argument("--neo", action="store_true", help="Use Neo 2GB without DSpark and enable shared prompt search")
    p.add_argument("--model", type=Path, default=REPO_ROOT / "models/Inkling-2-Mini-AD-IQ2_M.gguf")
    p.add_argument("--dspark", type=Path, default=REPO_ROOT / "models/dspark-Inkling-2-Mini-Q8_0.gguf")
    p.add_argument("--server-bin", type=Path, default=REPO_ROOT / ".build/release/ink-server")
    p.add_argument("--port", type=int, default=8089, help="Dedicated localhost port for managed ink-server")
    p.add_argument("--ctx", type=int, default=65536)
    p.add_argument("--workers", type=int, default=4, help="Parallel workers & server slots")
    p.add_argument("--kv-format", default="q4", choices=["q4", "q8", "f16", "f32"])
    p.add_argument("--kv-sparse", type=int, default=32)
    p.add_argument("--prefill-mode", default="fast", choices=["fast", "exact", "f32"])

    # Loop schedule & train/val split (strictly disjoint!)
    p.add_argument("--rounds", type=int, default=3, help="Number of collect -> train -> validate rounds")
    p.add_argument("--val-split", default="dev", choices=["dev", "test"], help="Held-out SWE-bench validation split")
    p.add_argument("--val-tasks", type=int, default=10, help="Number of held-out SWE-bench validation tasks")
    p.add_argument("--val-offset", type=int, default=0)
    p.add_argument("--train-split", default="test", choices=["test", "dev"], help="Disjoint SWE-bench training split")
    p.add_argument("--train-tasks", type=int, default=12, help="New SWE-bench training tasks explored per round")
    p.add_argument("--train-offset", type=int, default=0, help="Starting offset in --train-split")
    p.add_argument("--rollouts", type=int, default=4, help="Rollouts per training task (temperature > 0)")
    p.add_argument("--train-automation-dir", type=Path, help="Trusted, disjoint automation tasks to collect alongside SWE-bench")
    p.add_argument("--train-temp", type=float, default=0.6, help="Exploration sampling temperature for rollouts")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--reasoning-effort", default="low")

    # MLX QLoRA training settings
    p.add_argument("--mlx-python", default=default_mlx_python(), help="Python binary with mlx + omlx installed")
    p.add_argument("--mlx-model", type=Path, default=None, help="Override local MLX Inkling-2-Mini model dir")
    p.add_argument("--init-lora", type=Path, default=None, help="Optional initial ink .gguf LoRA")
    p.add_argument("--seed-runs", nargs="*", type=Path, default=[], help="Optional existing eval_runs to seed SFT pool")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--train-steps", type=int, default=40, help="MLX optimizer steps per round")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--train-format", choices=["sft", "grpo"], default="sft", help="Training data export format")

    # Prompt co-optimization & control
    p.add_argument("--reopt-prompt", action="store_true", help="Test a shared prompt change from training failures before each adapter update")
    p.add_argument("--min-automation-pass", type=float, default=0.83, help="Automation gate min resolve rate (5/6 = 0.83)")
    p.add_argument("--out", type=Path, default=None, help="Output directory (default: eval_runs/overnight_<ts>)")
    p.add_argument("--resume", action="store_true", help="Resume an existing overnight run directory")
    p.add_argument("--dry-run", action="store_true", help="Print full execution plan and exit without running")
    args = p.parse_args(argv)
    if args.neo:
        args.model = REPO_ROOT / "models/Inkling-2-Mini-Neo-2GB.gguf"
        args.dspark = None
        args.reopt_prompt = True
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    if args.val_split == args.train_split:
        val_range = range(args.val_offset, args.val_offset + args.val_tasks)
        train_range = range(args.train_offset, args.train_offset + args.train_tasks * args.rounds)
        overlap = set(val_range) & set(train_range)
        if overlap:
            print(
                f"ERROR: train and val ranges overlap on split '{args.val_split}' ({len(overlap)} indices)! "
                "Use disjoint splits (e.g. --val-split dev --train-split test) or non-overlapping offsets.",
                file=sys.stderr,
            )
            return 2

    if args.train_automation_dir:
        from suites.automation import load_automation_tasks
        tasks = load_automation_tasks(tasks_dir=args.train_automation_dir)
        ids = {t.task_id for t in tasks}
        if not tasks or len(ids) != len(tasks) or ids.intersection(t.task_id for t in load_automation_tasks()):
            raise ValueError("Expected distinct automation training IDs outside the validation pack")
        if any(not t.metadata.get("verify_py") or t.metadata.get("allow_exec") for t in tasks):
            raise ValueError("Automation training requires local verifiers and shell-free tasks")
        print(f"Automation training pool: {len(tasks)} tasks from {args.train_automation_dir}")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    root = (args.out or (REPO_ROOT / "eval_runs" / f"overnight_{stamp}")).resolve()
    state_path = root / "state.json"
    report_path = root / "OVERNIGHT_REPORT.md"
    kv_cache_dir = root / "kv_cache"

    if args.dry_run:
        print("=== InkHarness Overnight Self-Improvement Plan (DRY RUN) ===")
        print(f"Output dir:       {root}")
        print(f"Base model:       {args.model} (KV={args.kv_format}, sparse={args.kv_sparse}, PF={args.prefill_mode})")
        print(f"MLX Python:       {args.mlx_python}")
        print(f"Validation gate:  SWE-bench {args.val_split}[{args.val_offset}:{args.val_offset + args.val_tasks}] + Automation (6 tasks, min {args.min_automation_pass:.0%})")
        for r in range(1, args.rounds + 1):
            t0 = args.train_offset + (r - 1) * args.train_tasks
            t1 = t0 + args.train_tasks
            print(
                f"  Round {r}: explore SWE-bench {args.train_split}[{t0}:{t1}] x {args.rollouts} rollouts (temp={args.train_temp}) "
                f"{'-> test shared prompt ' if args.reopt_prompt else ''}-> export {args.train_format.upper()} -> train MLX QLoRA (r={args.rank}, {args.train_steps} steps, seq={args.max_seq_len}) "
                f"-> validate -> KEEP/DISCARD"
            )
        return 0

    if not args.server_bin.exists():
        print(f"ERROR: ink-server binary not found at {args.server_bin}. Run `make` first.", file=sys.stderr)
        return 2
    if not args.model.exists():
        print(f"ERROR: model GGUF not found at {args.model}.", file=sys.stderr)
        return 2

    root.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) for k, v in vars(args).items() if k not in ("resume", "rounds", "dry_run")}
    if args.train_automation_dir is None:
        config.pop("train_automation_dir")
    if not state_path.exists() and any(root.iterdir()):
        raise ValueError("Output directory has no run state. Choose an empty directory.")
    if state_path.exists() and not args.resume:
        raise ValueError("Use --resume or a new output directory")
    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("config") != config:
            raise ValueError("Run configuration changed. Use a new output directory.")
    else:
        state = {
            "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "model": str(args.model),
            "kv_format": args.kv_format,
            "kv_sparse": args.kv_sparse,
            "prefill_mode": args.prefill_mode,
            "best_lora": str(args.init_lora.resolve()) if args.init_lora else None,
            "config": config,
            "extra_system": "",
            "collected_run_dirs": [str(p.resolve()) for p in args.seed_runs],
            "rounds": [],
        }

    def save_state() -> None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(state_path)
        (root / "best_extra_system.txt").write_text(state["extra_system"], encoding="utf-8")
        write_report(state, report_path)

    active_server: list[Optional[ManagedInkServer]] = [None]

    def _handle_signal(signum, _frame):
        print(f"\n[overnight] caught signal {signum}, stopping managed ink-server...", flush=True)
        if active_server[0] is not None:
            active_server[0].stop()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    def make_server(lora_path: Optional[Path], log_name: str) -> ManagedInkServer:
        srv = ManagedInkServer(
            server_bin=args.server_bin,
            model_path=args.model,
            dspark_path=args.dspark,
            port=args.port,
            ctx=args.ctx,
            slots=args.workers,
            kv_format=args.kv_format,
            kv_sparse=args.kv_sparse,
            prefill_mode=args.prefill_mode,
            cache_dir=kv_cache_dir,
            lora_path=lora_path,
            lora_name="active",
            log_path=root / "logs" / log_name,
        )
        active_server[0] = srv
        return srv

    def eval_checkpoint(label: str, lora_path: Optional[Path], out_subdir: Path, prompt: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
        sv_dir = out_subdir / "val_swebench"
        av_dir = out_subdir / "val_automation"
        with make_server(lora_path, f"server_{label}_val.log") as srv:
            base_flags = [
                sys.executable,
                str(EVAL_DIR / "run_eval.py"),
                "--server",
                srv.url,
                "--ctx",
                str(args.ctx),
                "--workers",
                str(args.workers),
                "--reasoning-effort",
                args.reasoning_effort,
                "--temperature",
                "0.0",
                "--max-tokens", str(args.max_tokens),
                "--max-turns", str(args.max_turns),
                "--resume",
            ]
            if prompt:
                base_flags.extend(["--extra-system", prompt])
            if lora_path:
                base_flags.extend(["--lora", "active"])

            # 1. OpenClaw Automation Gate (fast ~2 min)
            run_cmd(base_flags + ["--suite", "automation", "--out", str(av_dir)])
            # 2. Held-out SWE-bench Validation Slice
            run_cmd(
                base_flags
                + [
                    "--suite",
                    "swebench",
                    "--split",
                    args.val_split,
                    "--offset",
                    str(args.val_offset),
                    "--limit",
                    str(args.val_tasks),
                    "--out",
                    str(sv_dir),
                ]
            )
        active_server[0] = None
        return checked_metrics(sv_dir, args.val_tasks), checked_metrics(av_dir, 6)

    completed_labels = {r["label"] for r in state["rounds"]}

    if not state_path.exists():
        save_state()

    # ---- Round 0: Baseline Evaluation ----
    if "round_0_baseline" not in completed_labels:
        print("\n=== [Round 0] Baseline Validation ===", flush=True)
        init_p = Path(state["best_lora"]) if state["best_lora"] else None
        sv_m, av_m = eval_checkpoint("round_0_baseline", init_p, root / "round_0_baseline")
        state["best_metrics"] = (sv_m, av_m)
        state["rounds"].append(
            {
                "label": "round_0_baseline",
                "decision": "BASELINE",
                "lora_path": state["best_lora"],
                "train_examples": 0,
                "val_swebench": sv_m,
                "val_automation": av_m,
            }
        )
        save_state()

    # ---- Rounds 1..R: Explore -> Curate -> Train -> Validate -> Keep/Discard ----
    for r in range(1, args.rounds + 1):
        label = f"round_{r}"
        if label in completed_labels:
            print(f"\n=== [{label}] already completed (resume) ===", flush=True)
            continue

        r_dir = root / label
        r_dir.mkdir(parents=True, exist_ok=True)
        best_lora = Path(state["best_lora"]) if state["best_lora"] else None

        # Phase A: Multi-rollout exploration on disjoint SWE-bench training tasks
        train_off = args.train_offset + (r - 1) * args.train_tasks
        explore_dir = r_dir / "explore_rollouts"
        print(
            f"\n=== [{label} / Phase A] Explore SWE-bench {args.train_split}[{train_off}:{train_off + args.train_tasks}] "
            f"x {args.rollouts} rollouts (temp={args.train_temp}) ===",
            flush=True,
        )
        with make_server(best_lora, f"server_{label}_explore.log") as srv:
            exp_cmd = [
                sys.executable,
                str(EVAL_DIR / "run_eval.py"),
                "--suite",
                "all" if args.train_automation_dir else "swebench",
                "--split",
                args.train_split,
                "--offset",
                str(train_off),
                "--limit",
                str(args.train_tasks),
                "--rollouts",
                str(args.rollouts),
                "--temperature",
                str(args.train_temp),
                "--max-tokens", str(args.max_tokens),
                "--seed",
                str(100 * r),
                "--max-turns",
                str(args.max_turns),
                "--reasoning-effort",
                args.reasoning_effort,
                "--ctx",
                str(args.ctx),
                "--workers",
                str(args.workers),
                "--server",
                srv.url,
                "--out",
                str(explore_dir),
                "--resume",
            ]
            if args.train_automation_dir:
                exp_cmd.extend(["--tasks-dir", str(args.train_automation_dir)])
            if best_lora:
                exp_cmd.extend(["--lora", "active"])
            if state["extra_system"]:
                exp_cmd.extend(["--extra-system", state["extra_system"]])
            run_cmd(exp_cmd)
        active_server[0] = None

        if str(explore_dir) not in state["collected_run_dirs"]:
            state["collected_run_dirs"].append(str(explore_dir))

        # Test harness changes independently, even when no trajectory passed.
        prompt_label = label + "_prompt"
        if args.reopt_prompt and prompt_label not in completed_labels and (explore_dir / "traces.jsonl").exists():
            tried = {entry.get("extra_system") for entry in state["rounds"]
                     if entry["lora_path"] == state["best_lora"]}
            prompt = propose(explore_dir, state["extra_system"], tried)
            if prompt != state["extra_system"]:
                scores = eval_checkpoint(prompt_label, best_lora, r_dir / "prompt", prompt)
                keep = improves(state["best_metrics"], scores, args.min_automation_pass)
                if keep:
                    state["extra_system"] = prompt
                    state["best_metrics"] = scores
                state["rounds"].append({
                    "label": prompt_label, "decision": "KEEP" if keep else "DISCARD",
                    "extra_system": prompt, "lora_path": state["best_lora"],
                    "val_swebench": scores[0], "val_automation": scores[1],
                })
                save_state()

        # Phase B: Export accumulated winning / advantage-weighted trajectories
        train_jsonl = r_dir / f"train_{args.train_format}.jsonl"
        n_examples = curate(state["collected_run_dirs"], state["best_metrics"],
                            train_jsonl, args.train_format)
        if n_examples == 0:
            print(f"[{label}] No trainable passing examples collected yet — skipping training this round.", flush=True)
            state["rounds"].append(
                {
                    "label": label,
                    "decision": "SKIPPED (0 examples)",
                    "lora_path": state["best_lora"],
                    "train_examples": 0,
                    "val_swebench": {},
                    "val_automation": {},
                }
            )
            save_state()
            continue

        # Phase C: Local Apple Silicon MLX QLoRA training (ink-server is STOPPED -> full GPU & 128 GB RAM!)
        cand_gguf = r_dir / f"lora_{label}.gguf"
        cand_peft = r_dir / f"peft_{label}"
        print(f"\n=== [{label} / Phase C] Train MLX QLoRA on {n_examples} trajectory record(s) ===", flush=True)
        train_cmd = [
            args.mlx_python,
            str(EVAL_DIR / "train_mlx_lora.py"),
            "--data",
            str(train_jsonl),
            "--out",
            str(cand_gguf),
            "--peft-out",
            str(cand_peft),
            "--rank",
            str(args.rank),
            "--alpha",
            str(args.alpha),
            "--steps",
            str(args.train_steps),
            "--grad-accum",
            str(args.grad_accum),
            "--lr",
            str(args.lr),
            "--max-seq-len",
            str(args.max_seq_len),
            "--reasoning-effort",
            args.reasoning_effort,
            "--seed",
            str(42 + r),
        ]
        if args.mlx_model:
            train_cmd.extend(["--mlx-model", str(args.mlx_model)])
        if best_lora:
            train_cmd.extend(["--init-lora", str(best_lora)])
        run_cmd(train_cmd)

        # Phase D: Validate candidate LoRA on held-out SWE-bench + Automation safety gate
        print(f"\n=== [{label} / Phase D] Validate {cand_gguf.name} on held-out SWE-bench + Automation ===", flush=True)
        sv_m, av_m = eval_checkpoint(label, cand_gguf, r_dir, state["extra_system"])

        if improves(state["best_metrics"], (sv_m, av_m), args.min_automation_pass):
            decision = "KEEP (NEW BEST)"
            shutil.copy2(cand_gguf, root / "best_lora.gguf")
            state["best_lora"] = str(cand_gguf)
            state["best_metrics"] = (sv_m, av_m)
        else:
            decision = "DISCARD (shared validation gate)"

        state["rounds"].append(
            {
                "label": label,
                "decision": decision,
                "lora_path": str(cand_gguf),
                "train_examples": n_examples,
                "val_swebench": sv_m,
                "val_automation": av_m,
            }
        )
        save_state()

    print(f"\nOvernight loop complete! Report written to: {report_path}")
    print(report_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
