"""Compare peak window occupancy on the same solved task and seed."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median

from compare_progress import summarize
from export_training import trace_tools

PROFILES = ("python", "files", "bash")
NATIVE = {"read_file", "list_directory", "edit_file", "write_file"}


def measure(root, profile):
    totals = Counter()
    episodes = {}
    cold, warm = [], []
    for seed in (42, 43):
        folder = root / f"{profile}{seed}"
        meta = json.loads((folder / "manifest.json").read_text())
        expected = dict(seed=seed, workers=4, max_turns=12, ctx=16384, native_files=profile == "files",
                        python_wasi=profile != "bash", detect_repeats=True, node_compat=False,
                        redirect_reads=False, lora=None, reasoning_effort="low", temperature=.6,
                        top_p=.95, min_p=.02, reasoning_rewind=False)
        if any(meta[k] != v for k, v in expected.items()) or meta.get("python_bridge"):
            raise ValueError(f"Unexpected configuration in {folder}")
        result = summarize(folder)
        if result["episode_errors"]:
            raise ValueError(result["episode_errors"])
        totals.update({k: result[k] for k in ("solved", "code", "automation", "tokens", "calls", "errors", "repeats", "turn_limits")})
        expected_tools = {"bash"} if profile == "bash" else {"eval_python"}
        if profile == "files":
            expected_tools.update(NATIVE)
        for trace in map(json.loads, (folder / "traces.jsonl").read_text().splitlines()):
            config = trace["transport"]
            if (config["max_tokens"] != 768 or config["seed"] != seed or
                    config["sampling"] != dict(min_p=.02, top_p=.95) or
                    {t["function"]["name"] for t in trace_tools(trace)} != expected_tools):
                raise ValueError(f"Unexpected tools or sampling in {folder}")
            task = trace["task_id"]
            turns = trace["turns"]
            calls = [r for t in turns for r in t["tool_results"]]
            py = [r["elapsed_seconds"] * 1000 for r in calls if r["name"] == "eval_python"]
            cold.extend(py[:1])
            warm.extend(py[1:])
            bash_py = sum(r["name"] == "bash" and bool(re.search(r"\bpython(?:3(?:\.\d+)?)?\b", r["code"])) for r in calls)
            totals["bash_python_mentions"] += bash_py
            if profile == "bash":
                rejected = [r for r in calls if (r.get("error") or "").startswith("bash expects one string")]
                starts_python = [r for r in calls if r not in rejected and
                                 re.match(r"^\s*python(?:3(?:\.\d+)?)?(?:\s|$)", r["code"])]
                totals["invalid_arguments"] += len(rejected)
                totals["starts_python"] += len(starts_python)
                totals["starts_python_exit_zero"] += sum(not r.get("error") for r in starts_python)
            totals["native_calls"] += sum(r["name"] in NATIVE for r in calls)
            totals["script_errors"] += sum(bool(r.get("error")) for r in calls if r["name"] in ("bash", "eval_python"))
            peak = max(t["prompt_tokens"] + t["completion_tokens"] for t in turns)
            assert peak == trace["summary"]["peak_context_tokens"]
            episodes[f"{task}/{seed}"] = dict(solved=result["tasks"][task], peak=peak,
                                               first_prompt=turns[0]["prompt_tokens"], turns=len(turns),
                                               completion=trace["summary"]["total_completion_tokens"],
                                               tools=dict(Counter(r["name"] for r in calls)), bash_python_mentions=bash_py)
    return dict(total=dict(totals), episodes=episodes,
                median_peak=median(row["peak"] for row in episodes.values()),
                median_initial=median(row["first_prompt"] for row in episodes.values()),
                first_ms=median(cold) if cold else None, warm_ms=median(warm) if warm else None,
                first_count=len(cold), warm_count=len(warm))


def matched(profiles, names):
    shared = sorted(set.intersection(*[{k for k, r in profiles[n]["episodes"].items() if r["solved"]} for n in names]))
    stats = {}
    for name in names:
        rows = [profiles[name]["episodes"][k] for k in shared]
        stats[name] = {key: sum(r[key] for r in rows) for key in ("peak", "completion", "turns", "first_prompt")}
        stats[name]["lowest_peak"] = sum(all(profiles[name]["episodes"][k]["peak"] < profiles[other]["episodes"][k]["peak"]
                                             for other in names if other != name) for k in shared)
    return dict(shared=shared, totals=stats)


def compare(root):
    profiles = {n: measure(root, n) for n in PROFILES}
    pairs = {"-".join(names): matched(profiles, names) for names in [*combinations(PROFILES, 2), PROFILES]}
    return dict(profiles=profiles, matched=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("eval_runs/neo_persistent"))
    root = parser.parse_args().root
    report = compare(root)
    (root / "comparison.json").write_text(json.dumps(report, indent=2))
    for name, item in report["profiles"].items():
        print(name, {k: v for k, v in item.items() if k != "episodes"})
    for names, item in report["matched"].items():
        print(names, len(item["shared"]), item["totals"])
