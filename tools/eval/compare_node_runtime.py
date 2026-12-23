"""Paired runtime-only and runtime-plus-prompt checks on a local Neo server."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from compare_neo_tools import summarize
from neo_curriculum import materialize
from run_neo_course import EVAL_DIR, REPO_ROOT

# Count attempted APIs, including calls in invalid JS. This is a diagnostic,
# not a substitute for grading files or observing actual function invocations.
NODE_STYLE = re.compile(r"\brequire\s*\(|\bprocess\.cwd|\bfs\.(?:promises|readFile|writeFile|readdir|statSync|existsSync)|\bpath\.(?:join|resolve)")


def measure(folder, split="runtime"):
    metrics = summarize(folder, split)
    redirected_tasks = {}
    exits = {}
    redirects = 0
    hits = 0
    errors = 0
    for line in (folder / "traces.jsonl").read_text().splitlines():
        trace = json.loads(line)
        task = trace["task_id"]
        exits[task] = trace["summary"]["exit_reason"]
        for turn in trace["turns"]:
            for result in turn["tool_results"]:
                if result.get("read_redirect"):
                    redirects += 1
                    redirected_tasks.setdefault(task, []).append(turn["turn"])
                if result["name"] == "eval_js" and NODE_STYLE.search(result["code"]):
                    hits += 1
                    errors += bool(result.get("error"))
    return dict(metrics, redirects=redirects, redirect_turns=redirected_tasks, exits=exits,
                node_style_snippets=hits, node_style_errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:18972")
    parser.add_argument("--redirect", action="store_true", help="Cross read redirection with Node compatibility")
    args = parser.parse_args()
    root = args.out.resolve()
    if root.exists() and any(root.iterdir()):
        parser.error("Use an empty directory for a new comparison")
    materialize(root / "tasks")
    report = {}
    arms = ("control", "node", "redirect", "both") if args.redirect else ("control", "compat", "node_prompt")
    for label in arms:
        prompt = EVAL_DIR / "neo_node.txt" if label == "node_prompt" else REPO_ROOT / "Sources/InkHarness/neo_prompt.txt"
        cmd = [sys.executable, str(EVAL_DIR / "run_eval.py"), "--suite", "automation",
               "--server", args.server, "--ctx", "16384", "--workers", "4",
               "--max-turns", "12", "--max-tokens", "768", "--seed", "42",
               "--system-prompt-file", str(prompt), "--native-files", "--detect-repeats",
               "--tasks-dir", str(root / "tasks/runtime"), "--out", str(root / label)]
        if label in ("redirect", "both"):
            cmd.append("--redirect-reads")
        if label in ("compat", "node_prompt", "node", "both"):
            cmd.append("--node-compat")
        subprocess.run(cmd, check=True)
        report[label] = measure(root / label)
        (root / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
