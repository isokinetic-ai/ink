"""Run paired Neo harness and local LoRA experiments on the file-tool course."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from neo_curriculum import exercises, materialize
from overnight_loop import ManagedInkServer, REPO_ROOT, EVAL_DIR, default_mlx_python
from shared_policy import checked_metrics, curate, improves


def scores(folder, split):
    tasks = exercises()[split]
    checked_metrics(folder, len(tasks))
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    if {r["task_id"] for r in rows} != set(tasks):
        raise ValueError("Unexpected task IDs")
    result = []
    for domain in ("code", "auto"):
        records = [r for r in rows if r["task_id"].startswith(domain + "_")]
        solved = sum(r["resolved"] for r in records)
        summaries = [r["harness_summary"] for r in records]
        result.append(dict(per_task={r["task_id"]: r["resolved"] for r in records},
                           resolved=solved, resolve_rate=solved / len(records),
                           mean_reward=sum(r["reward"] for r in records) / len(records),
                           calls=sum(s["tool_calls_count"] for s in summaries),
                           errors=sum(s["tool_errors_count"] for s in summaries),
                           tokens=sum(s["total_completion_tokens"] for s in summaries)))
    return result


def check_rollouts(folder, split):
    expected = {(name, i) for name in exercises()[split] for i in range(2)}
    traces = [json.loads(line) for line in (folder / "traces.jsonl").read_text().splitlines()]
    actual = {(t["task_id"], t["eval"]["rollout"]) for t in traces}
    if len(traces) != len(expected) or actual != expected or any(t["eval"].get("error") for t in traces):
        raise ValueError(f"Invalid training rollouts in {folder}")


def check_experiment(root, prompt, flags=()):
    # A resume must not mix different fixtures, verifiers or prompt versions.
    sources = [prompt, EVAL_DIR / "neo_curriculum.py", EVAL_DIR / "neo_grade.py",
               EVAL_DIR / "train_mlx_lora.py", EVAL_DIR / "shared_policy.py", Path(__file__)]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    hashes["harness_flags"] = list(flags)
    manifest = root / "experiment.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != hashes:
            raise ValueError("Experiment inputs changed. Choose a new output directory.")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("No experiment manifest. Choose a new output directory.")
    else:
        root.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(hashes, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--node-compat", action="store_true")
    parser.add_argument("--native-files", action="store_true")
    parser.add_argument("--redirect-reads", action="store_true")
    parser.add_argument("--detect-repeats", action="store_true")
    parser.add_argument("--port", type=int, default=18972)
    args = parser.parse_args()
    root = args.out.resolve()
    if root.exists() and any(root.iterdir()) and not args.resume:
        parser.error("Choose an empty directory or use --resume for this experiment")
    prompt = REPO_ROOT / "Sources/InkHarness/neo_prompt.txt"
    flags = [flag for flag, enabled in (("--node-compat", args.node_compat),
                                        ("--native-files", args.native_files),
                                        ("--redirect-reads", args.redirect_reads),
                                        ("--detect-repeats", args.detect_repeats)) if enabled]
    check_experiment(root, prompt, flags)
    materialize(root / "tasks")
    report = []

    def run(label, split, policy, adapter=None, collect=False):
        folder = root / label
        if not (folder / "complete").exists():
            with ManagedInkServer(server_bin=REPO_ROOT / ".build/release/ink-server",
                                  model_path=REPO_ROOT / "models/Inkling-2-Mini-Neo-2GB.gguf",
                                  dspark_path=None, port=args.port, ctx=16384, slots=4,
                                  kv_format="", kv_sparse=0, prefill_mode="",
                                  cache_dir=root / "cache", lora_path=adapter,
                                  log_path=root / (label + ".log")) as server:
                cmd = [sys.executable, str(EVAL_DIR / "run_eval.py"), "--suite", "automation",
                       "--server", server.url, "--ctx", "16384", "--workers", "4",
                       "--max-turns", "12", "--max-tokens", "768", "--seed", "42",
                       "--tasks-dir", str(root / "tasks" / split), "--out", str(folder), "--resume"]
                if policy:
                    cmd.extend(["--system-prompt-file", str(policy), *flags])
                if adapter:
                    cmd.extend(["--lora", "active"])
                if collect:
                    cmd.extend(["--temperature", "0.5", "--rollouts", "2"])
                subprocess.run(cmd, check=True)
        if collect:
            check_rollouts(folder, split)
            result = folder
        else:
            result = scores(folder, split)
        (folder / "complete").touch()
        return result

    def record(label, metrics, decision):
        report.append(dict(label=label, metrics=metrics, decision=decision))
        (root / "report.json").write_text(json.dumps(report, indent=2))
        print(label, [m["resolved"] for m in metrics], decision, flush=True)

    best = run("base", "dev", None)
    record("base", best, "baseline")
    candidate = run("compact", "dev", prompt)
    accept = improves(best, candidate, 0)
    record("compact", candidate, "keep" if accept else "discard")
    policy = prompt if accept else None
    if accept:
        best = candidate
    adapter = None
    pool = []
    held = best + [{"per_task": tasks} for split, tasks in exercises().items() if not split.startswith("train")]
    for i in range(1, 4):
        name = f"round{i}"
        pool.append(run(name + "_train", f"train{i}", policy, adapter, collect=True))
        data = root / (name + ".jsonl")
        count = curate(pool, held, data, "sft")
        if not count:
            record(name, [], "no completed wins")
            continue
        model = root / (name + ".gguf")
        if not model.exists():
            partial = model.with_suffix(".partial.gguf")
            cmd = [default_mlx_python(), str(EVAL_DIR / "train_mlx_lora.py"), "--data", str(data),
                   "--out", str(partial), "--steps", str(min(count, 4)), "--grad-accum", "1",
                   "--rank", "8", "--alpha", "16", "--max-seq-len", "1536", "--seed", str(42+i)]
            if adapter:
                cmd.extend(["--init-lora", str(adapter)])
            subprocess.run(cmd, check=True)
            partial.replace(model)
        candidate = run(name, "dev", policy, model)
        accept = improves(best, candidate, 0)
        record(name, candidate, "keep" if accept else "discard")
        if accept:
            best, adapter = candidate, model
    (root / "winner.json").write_text(json.dumps(dict(prompt=str(policy) if policy else None,
                                                       flags=flags if policy else [],
                                                       adapter=str(adapter) if adapter else None)))
    record("audit_base", run("audit_base", "audit", None), "audit")
    record("audit_winner", run("audit_winner", "audit", policy, adapter), "audit")


if __name__ == "__main__":
    main()
