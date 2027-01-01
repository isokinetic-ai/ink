"""Compare Python + native tool quality across Inkling target GGUFs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from compare_persistent import measure, matched
from run_model_matrix import TARGETS


def score(folder, reference):
    result = measure(folder, "files")
    timing, turns, errors, first_python, first_tool = [], [], Counter(), Counter(), Counter()
    for seed in (42, 43):
        f = f"files{seed}/traces.jsonl"
        controls = {r["task_id"]: r for r in map(json.loads, (reference / f).read_text().splitlines())}
        for t in map(json.loads, (folder / f).read_text().splitlines()):
            base = controls[t["task_id"]]
            if (t["transport"] != base["transport"] or t["full_messages"][:2] != base["full_messages"][:2]
                    or json.loads(t["tool_schema_json"]) != json.loads(base["tool_schema_json"])
                    or t["turns"][0]["prompt_tokens"] != base["turns"][0]["prompt_tokens"]):
                raise ValueError(f"Unmatched prompts, tools or transport in {folder}/{f}")
            timing.append(t["summary"]["elapsed_seconds"])
            turns.append(len(t["turns"]))
            calls = [a for turn in t["turns"] for a in turn["tool_results"]]
            if calls:
                first_tool[calls[0]["name"]] += 1
            scripts = [a for a in calls if a["name"] == "eval_python"]
            if scripts:
                first_python["error" if scripts[0].get("error") else "ok"] += 1
            for a in scripts:
                if a.get("error"):
                    line = ((a.get("stdout") or "").strip().splitlines() or [a["error"]])[-1]
                    errors[line.partition(":")[0][:60]] += 1
    result.update(median_seconds=median(timing), median_turns=median(turns), first_tool=first_tool,
                  first_python=first_python, python_error_types=errors)
    return result


def compare(root):
    profiles = {}
    for name, suffix in TARGETS.items():
        meta = json.loads((root / f"{name}.json").read_text())
        cmd = meta["command"]
        if Path(cmd[1]).name != f"Inkling-2-Mini-{suffix}.gguf" or "--suffix" not in cmd or "--dflash" in cmd:
            raise ValueError(f"Unexpected model or decoding setup for {name}")
        profiles[name] = score(root / name, root / "q4")
        profiles[name]["server"] = meta
    pairs = {}
    for a, b in [("q4", "iq2"), ("iq2", "neo8"), ("neo8", "neo4"), ("q4", "neo4")]:
        pair = matched(profiles, (a, b))
        for left, right in [(a, b), (b, a)]:
            pair[left + "_only"] = [k for k, v in profiles[left]["episodes"].items()
                                    if v["solved"] and not profiles[right]["episodes"][k]["solved"]]
        pairs[a + "-" + b] = pair
    return dict(profiles=profiles, matched=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("eval_runs/neo_m5"))
    root = parser.parse_args().root
    report = compare(root)
    (root / "comparison.json").write_text(json.dumps(report, indent=2))
    for name, r in report["profiles"].items():
        print(name, r["total"], r["first_python"], r["median_peak"], r["median_turns"])
