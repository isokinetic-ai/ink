"""Score the two-by-two Neo reasoning intervention experiment, including exposure."""
import argparse
import json
from pathlib import Path

from compare_adaptive import inspect_run


def compare(root):
    report = {}
    for seed in (42, 43):
        paths = {
            "baseline": root/"neo_sampling"/("nucleus" if seed == 42 else "nucleus43"),
            "temperature": root/"neo_adaptive"/f"reasoning{seed}",
            "penalty": root/"neo_repeat"/f"penalty{seed}",
            "both": root/"neo_repeat"/f"both{seed}",
        }
        for name, folder in paths.items():
            adaptive = name in ("temperature", "both")
            penalty = name in ("penalty", "both")
            extra = {"reasoning_repeat_margin": .6} if penalty else {}
            result = inspect_run(folder, seed, False, adaptive, extra)
            manifest = json.loads((folder/"manifest.json").read_text())
            if (manifest["max_turns"] != 12 or manifest["ctx"] != 16384 or manifest["lora"]
                    or not manifest["native_files"] or not manifest["detect_repeats"]
                    or manifest.get("redirect_reads") or manifest["node_compat"]):
                raise ValueError(f"Unexpected harness settings for {folder}")
            hits = {}
            for trace in map(json.loads, (folder/"traces.jsonl").read_text().splitlines()):
                for turn in trace["turns"]:
                    n = turn["reasoning_penalties"] if penalty else 0
                    if n:
                        hits.setdefault(trace["task_id"], []).append(
                            dict(turn=turn["turn"], count=n, finish=turn["finish_reason"]))
            result["penalty_events"] = hits
            result["affected_episodes"] = len(hits)
            result["affected_solved"] = sum(result["tasks"][task] for task in hits)
            result["affected_turns"] = sum(map(len, hits.values()))
            result["penalties"] = sum(t["count"] for rows in hits.values() for t in rows)
            report.setdefault(name, {})[seed] = result
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("eval_runs"))
    args = p.parse_args()
    results = compare(args.root)
    (args.root/"neo_repeat/comparison.json").write_text(json.dumps(results, indent=2))
    for name, runs in results.items():
        print(name, {k: sum(r[k] for r in runs.values()) for k in
                     ("solved", "code", "automation", "turn_limits", "tokens", "errors", "repeats",
                      "penalties", "affected_turns", "affected_episodes", "affected_solved", "reasoning_boosts")})
