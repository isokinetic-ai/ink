"""Compare Neo file tools and repeat feedback using the same local ink-server."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from neo_curriculum import materialize
from run_neo_course import EVAL_DIR, REPO_ROOT, scores

ARMS = {"base": [], "files": ["--native-files"], "repeats": ["--detect-repeats"],
        "both": ["--native-files", "--detect-repeats"],
        "mixed": ["--native-files"], "mixed_repeats": ["--native-files", "--detect-repeats"]}


def summarize(folder, split):
    code, auto = scores(folder, split)
    calls = Counter()
    hints = 0
    traces = [json.loads(line) for line in (folder / "traces.jsonl").read_text().splitlines()]
    task_ids = set(code["per_task"]) | set(auto["per_task"])
    if len(traces) != len(task_ids) or {t["task_id"] for t in traces} != task_ids:
        raise ValueError(f"Incomplete traces in {folder}")
    for trace in traces:
        for turn in trace["turns"]:
            for result in turn["tool_results"]:
                calls[result["name"]] += 1
                hints += bool(result.get("repeat_hint"))
    return dict(code=code["resolved"], automation=auto["resolved"], solved=code["resolved"]+auto["resolved"],
                tasks={**code["per_task"], **auto["per_task"]}, calls=dict(calls), hints=hints,
                errors=code["errors"]+auto["errors"], tokens=code["tokens"]+auto["tokens"])


def choose(results):
    # Rank challengers before the holdout. Always compare one even if all lose.
    def key(label):
        row = results[label]
        return (row["solved"], min(row["code"], row["automation"]), -row["errors"], -row["tokens"])
    return max((name for name in results if name != "base"), key=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:18972")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reuse-comparison", action="store_true",
                        help="Reuse the four initial arms, then run both mixed prompts and the holdout")
    args = parser.parse_args()
    root = args.out.resolve()
    if root.exists() and any(root.iterdir()) and not args.reuse_comparison:
        parser.error("Use a fresh directory for each comparison")
    materialize(root / "tasks")

    prompt = REPO_ROOT / "Sources/InkHarness/neo_prompt.txt"
    direct = EVAL_DIR / "neo_direct.txt"

    def run(label, split):
        folder = root / (label if split == "compare" else "holdout_" + label)
        if not (split == "compare" and args.reuse_comparison and not label.startswith("mixed")):
            if folder.exists():
                raise ValueError(f"Refusing to mix runs in {folder}")
            subprocess.run([sys.executable, str(EVAL_DIR / "run_eval.py"), "--suite", "automation",
                            "--server", args.server, "--ctx", "16384", "--workers", "4",
                            "--max-turns", "12", "--max-tokens", "768", "--seed", "42",
                            "--system-prompt-file", str(direct if label in ("files", "both") else prompt),
                            "--tasks-dir", str(root / "tasks" / split), "--out", str(folder), *ARMS[label]], check=True)
        manifest = json.loads((folder / "manifest.json").read_text())
        if any(manifest.get(key) != expected for key, expected in
               {"ctx": 16384, "max_turns": 12, "temperature": 0.0, "seed": 42, "lora": None}.items()):
            raise ValueError(f"Unexpected evaluation settings in {folder}")
        for flag in ("--native-files", "--detect-repeats"):
            if bool(manifest.get(flag[2:].replace("-", "_"))) != (flag in ARMS[label]):
                raise ValueError(f"Wrong tool settings in {folder}")
        return summarize(folder, split)

    comparison = {name: run(name, "compare") for name in ARMS}
    challenger = choose(comparison)
    report = dict(comparison=comparison, challenger=challenger, holdout={})
    path = root / "comparison.json"
    path.write_text(json.dumps(report, indent=2))
    for label in ("base", challenger):
        report["holdout"][label] = run(label, "holdout")
        path.write_text(json.dumps(report, indent=2))
    print(path)


if __name__ == "__main__":
    main()
