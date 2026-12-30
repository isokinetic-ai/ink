"""Split trusted Ink coding exports, collect preferences, train, and compare both Neo bases."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from urllib.parse import urlencode

from compare_neo import exports, MODELS, EFFORTS
from export_preferences import pairs
from overnight_loop import default_mlx_python

HERE = Path(__file__).resolve().parent


def split_tasks(tasks, seed, fraction):
    groups = defaultdict(list)
    for task in tasks:
        groups[task.metadata["conversation"][0].strip()].append(task.task_id)
    if len(groups) < 2 or not 0 < fraction < 1:
        raise ValueError("Need two distinct opening prompts and a holdout fraction between 0 and 1")
    order = sorted(groups, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).digest())
    n = max(1, min(len(order) - 1, round(len(order) * fraction)))
    return {side: sorted(t for p in prompts for t in groups[p])
            for side, prompts in [("train", order[n:]), ("heldout", order[:n])]}


def restore_split(path, tasks):
    data = json.loads(path.read_text())
    split = {side: data[side] for side in ("train", "heldout")}
    if any(not isinstance(ids, list) or not all(isinstance(k, str) for k in ids) for ids in split.values()):
        raise ValueError("Saved split must contain lists of task IDs")
    ids = split["train"] + split["heldout"]
    if not all(split.values()) or len(ids) != len(set(ids)) or set(ids) != set(tasks):
        raise ValueError("Saved split must partition the supplied tasks exactly")

    def prompts(side):
        return {tasks[k].metadata["conversation"][0].strip() for k in split[side]}

    if prompts("train") & prompts("heldout"):
        raise ValueError("An opening prompt crosses the saved split")
    return split


def write_json(path, data):
    path.write_text(json.dumps(data, default=str, indent=2) + "\n")


def matched(rows, model, effort, tasks, rollouts):
    index = {}
    for row in rows:
        if row["effort"] == effort:
            key = row["task"], row["rollout"], row["model"]
            if key in index:
                raise ValueError(f"Duplicate result {key}")
            index[key] = row
    for task in tasks:
        for i in range(rollouts):
            a, b = (index.get((task, i, name)) for name in (model, model + "-DPO"))
            if not a or not b or a["error"] or b["error"]:
                outcome = "error"
            elif a["passed"] == b["passed"]:
                outcome = "both_pass" if a["passed"] else "both_fail"
            else:
                outcome = "regression" if a["passed"] else "gain"
            yield dict(model=model, effort=effort, task=task, rollout=i, outcome=outcome,
                       base=a, adapter=b)


def report(out, tasks, efforts, rollouts):
    def fmt(v):
        return "—" if v is None else f"{v:+.1f}"

    lines = ["# Held-out DPO comparison", "",
             "Deltas are adapter minus base. Rates and means exclude missing or errored pairs.", "",
             "| Base | Effort | Base pass | DPO pass | Δ pp | Gains | Regressions | Both pass | Both fail | Errors | Δ s | Δ tokens |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    details, summary, records = [], [], []
    for model in MODELS:
        rows = [json.loads(line) for line in (out / model / "episodes.jsonl").read_text().splitlines()]
        for effort in efforts:
            group = list(matched(rows, model, effort, tasks, rollouts))
            records.extend(group)
            counts = Counter(r["outcome"] for r in group)
            valid = [r for r in group if r["outcome"] != "error"]
            n = len(valid)
            base = counts["both_pass"] + counts["regression"]
            dpo = counts["both_pass"] + counts["gain"]
            delta = 100 * (dpo - base) / n if n else None
            seconds = mean(r["adapter"]["seconds"] - r["base"]["seconds"] for r in valid) if n else None
            tokens = [r["adapter"]["tokens"]["total"] - r["base"]["tokens"]["total"]
                      for r in valid if r["adapter"]["tokens"] and r["base"]["tokens"]]
            tok = mean(tokens) if tokens else None
            summary.append(dict(model=model, effort=effort, valid=n, base_passed=base, adapter_passed=dpo,
                                base_rate=base / n if n else None, adapter_rate=dpo / n if n else None,
                                delta_pp=delta, gains=counts["gain"], regressions=counts["regression"],
                                both_pass=counts["both_pass"], both_fail=counts["both_fail"], errors=counts["error"],
                                delta_seconds=seconds, delta_tokens=tok, measured_tokens=len(tokens)))
            lines.append(f"| [{model}]({model}/report.md) | {effort} | {base}/{n} | {dpo}/{n} | {fmt(delta)} | "
                         f"{counts['gain']} | {counts['regression']} | {counts['both_pass']} | "
                         f"{counts['both_fail']} | {counts['error']} | {fmt(seconds)} | {fmt(tok)} |")
            for r in group:
                if r["outcome"] in ("gain", "regression", "error"):
                    anchor = urlencode(dict(task=r["task"], r=r["rollout"], a=f"{model} · {effort}",
                                            b=f"{model}-DPO · {effort}"))
                    details.append(f"- {r['outcome']} · {model} · {effort} · "
                                   f"[{r['task']} #{r['rollout']}]({model}/traces.html#{anchor})")
    write_json(out / "summary.json", summary)
    (out / "outcomes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "report.md").write_text("\n".join(lines + ["", "## Changed outcomes and errors", ""] +
                                             (details or ["No changed outcomes or errors."])) + "\n")
    print(out / "report.md")


def run(args):
    tasks = {t.task_id: t for t in exports(args.tasks_dir)}
    split = restore_split(args.split, tasks) if args.split else split_tasks(tasks.values(), args.seed, args.holdout)
    out = args.out.resolve()
    out.mkdir(parents=True, mode=0o700)
    write_json(out / "split.json", dict(**split, options=vars(args),
               sources={k: v.metadata["source_dir"] for k, v in tasks.items()}))
    print(f"{len(split['train'])} train, {len(split['heldout'])} held out → {out}", flush=True)
    if args.split_only:
        return

    def execute(cmd, comparison=None):
        cmd = list(map(str, cmd))
        with (out / "commands.jsonl").open("a") as log:
            print(json.dumps(cmd), file=log)
        result = subprocess.run(cmd)
        # compare_neo returns 1 after writing a complete viewer for episode errors.
        if result.returncode == 1 and comparison and (comparison / "traces.html").exists():
            return True
        result.check_returncode()
        return False

    model_flags = ["--models-dir", args.models_dir] if args.models_dir else []

    def compare(side, dest, *extra):
        cmd = [sys.executable, HERE / "compare_neo.py", "--tasks-dir",
                 *(tasks[k].metadata["source_dir"] for k in split[side]),
                 "--out", dest, "--efforts", *args.efforts, "--seed", args.seed,
                 "--rollouts", args.rollouts, "--max-tokens", args.max_tokens,
                 "--max-turns", args.max_turns, "--ctx", args.ctx, *model_flags, *extra]
        return execute(cmd, comparison=dest)

    source = args.run.resolve() if args.run else out / "collection"
    had_errors = False
    if not args.run:
        had_errors = compare("train", source)
    stats = Counter()
    data = out / "pairs.jsonl"
    train = set(split["train"])
    with data.open("x") as stream:
        for row in pairs(source, args.reviews, stats, allow_unreviewed=args.run is None):
            task = row["task_id"]
            if task not in train:
                continue
            users = [m["content"] for m in row["prompt"] + row["chosen"] if m["role"] == "user"]
            if users != tasks[task].metadata["conversation"]:
                raise ValueError(f"Source conversation mismatch for {task}")
            print(json.dumps(row), file=stream)
            stats["exported"] += 1
    write_json(out / "preferences.json", stats)
    if not stats["exported"]:
        raise ValueError("No eligible training splits. Inspect preferences.json and the collection traces.")
    adapter = out / "adapter.gguf"
    base_flags = []
    if args.train_base != "mlx":
        model_dir = args.models_dir or HERE.parents[1] / "models"
        gguf = model_dir / f"Inkling-2-Mini-Full-{args.train_base}-k4.gguf"
        base_flags = ["--neo-gguf", gguf]
    execute([args.mlx_python, HERE / "train_mlx_lora.py", "--objective", "dpo", "--data", data,
             "--out", adapter, "--seed", args.seed, "--steps", args.steps, "--beta", args.beta,
             "--rank", args.rank, "--alpha", args.alpha, "--grad-accum", args.grad_accum,
             "--max-seq-len", args.max_seq_len, "--reasoning-effort", args.train_effort, *base_flags])
    for model in MODELS:
        had_errors |= compare("heldout", out / model, "--adapter", adapter, "--base-model", model)
    report(out, split["heldout"], args.efforts, args.rollouts)
    if had_errors:
        raise ValueError("Episode errors recorded. Inspect the collection and held-out reports.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks-dir", type=Path, nargs="+", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--run", type=Path, help="Existing comparison, requires --reviews")
    p.add_argument("--reviews", type=Path)
    p.add_argument("--split", type=Path, help="Reuse a previous split.json with the same task IDs")
    p.add_argument("--split-only", action="store_true")
    p.add_argument("--holdout", type=float, default=.2)
    p.add_argument("--efforts", nargs="+", choices=EFFORTS, default=["none", "low", "medium", "high"])
    p.add_argument("--train-base", choices=["mlx", *MODELS], default="mlx",
                   help="Frozen DPO base, independent of the two deployment evaluations")
    p.add_argument("--models-dir", type=Path, default=Path(os.environ["INK_MODELS_DIR"]) if os.getenv("INK_MODELS_DIR") else None)
    p.add_argument("--train-effort", choices=EFFORTS, default="low")
    p.add_argument("--mlx-python", default=default_mlx_python())
    p.add_argument("--seed", type=int, default=42)
    defaults = dict(rollouts=1, max_tokens=4096, max_turns=24, ctx=16384,
                    steps=40, rank=16, alpha=32., beta=.1, grad_accum=4, max_seq_len=2048)
    for name, default in defaults.items():
        p.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    args = p.parse_args()
    if len(set(args.efforts)) != len(args.efforts):
        p.error("Efforts must be distinct")
    if any(not math.isfinite(vars(args)[k]) or vars(args)[k] <= 0 for k in defaults):
        p.error("Use positive training and evaluation settings")
    if bool(args.run) != bool(args.reviews):
        p.error("Supply --run and --reviews together")
    try:
        run(args)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
