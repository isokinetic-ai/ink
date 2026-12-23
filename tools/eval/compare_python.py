"""Compare the same eight Neo file tasks with Python bridge, separate tools, and JS."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median

from compare_progress import summarize
from compare_sampling import reasoning_stats
from export_training import trace_tools


def score(folder, arm, seed):
    manifest = json.loads((folder / "manifest.json").read_text())
    expected = dict(seed=seed, max_turns=12, ctx=16384, workers=4, native_files=arm != "bridge",
                    python_wasi=arm != "js", detect_repeats=True, node_compat=False,
                    redirect_reads=False, lora=None, reasoning_effort="low", temperature=.6,
                    top_p=.95, min_p=.02, reasoning_rewind=False)
    if any(manifest[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected settings in {folder}")
    result = summarize(folder)
    traces = list(map(json.loads, (folder / "traces.jsonl").read_text().splitlines()))
    tools = {"eval_js" if arm == "js" else "eval_python"}
    if arm != "bridge":
        tools.update(["read_file", "write_file", "edit_file", "list_directory"])
    for trace in traces:
        transport = trace["transport"]
        if (transport["max_tokens"] != 768 or transport["seed"] != seed or
                transport["sampling"] != {"min_p": .02, "top_p": .95} or
                {t["function"]["name"] for t in trace_tools(trace)} != tools):
            raise ValueError(f"Unexpected trace settings in {folder}")
    calls = [tool for t in traces for turn in t["turns"] for tool in turn["tool_results"]]
    py = [t for t in calls if t["name"] == "eval_python"]
    # Source references are a usage proxy, not a count of executed host calls.
    refs = [len(re.findall(r"\bink\.(?:read_file|write_file|edit_file|list_directory)\s*\(", t["code"])) for t in py]
    result.update(reasoning=reasoning_stats(traces),
                  runtime_calls=sum(t["name"] in ("eval_python", "eval_js") for t in calls),
                  runtime_errors=sum(t["name"] in ("eval_python", "eval_js") and bool(t.get("error")) for t in calls),
                  file_only_solves=sum(result["tasks"][t["task_id"]] and not any(
                      a["name"] in ("eval_python", "eval_js") for turn in t["turns"] for a in turn["tool_results"]
                  ) for t in traces),
                  by_tool=dict(Counter(t["name"] for t in calls)),
                  scripts_referencing_ink=sum(n > 0 for n in refs), multi_function_scripts=sum(n > 1 for n in refs),
                  tool_seconds=sum(t["elapsed_seconds"] for t in calls),
                  median_python_seconds=median(t["elapsed_seconds"] for t in py) if py else None,
                  error_types=dict(Counter((t.get("stdout") or t["error"]).strip().splitlines()[-1][:120]
                                           for t in calls if t.get("error"))))
    return result


def compare(root):
    report = {}
    for arm in ("bridge", "separate", "js"):
        runs = [score(root / f"{arm}{seed}", arm, seed) for seed in (42, 43)]
        total = {k: sum(r[k] for r in runs) for k in
                 ("solved", "code", "automation", "tokens", "calls", "errors", "repeats", "turn_limits",
                  "runtime_calls", "runtime_errors", "file_only_solves",
                  "scripts_referencing_ink", "multi_function_scripts", "tool_seconds")}
        report[arm] = dict(total=total, seeds=dict(zip((42, 43), runs)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("eval_runs/neo_python"))
    root = parser.parse_args().root
    report = compare(root)
    (root / "comparison.json").write_text(json.dumps(report, indent=2))
    for arm, result in report.items():
        print(arm, result["total"])
