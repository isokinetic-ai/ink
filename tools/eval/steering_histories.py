"""Assemble paired turn histories from earlier unadapted Neo runs."""
import json
from pathlib import Path
from probe_read_loops import cases


def collect(root):
    original = root / "neo_demos/edit_cases.jsonl"
    yield from original.read_text().splitlines()
    for run in ("neo_demos/base", "neo_runtime/control", "neo_runtime/compat",
                "neo_redirect/node", "neo_runtime/node_prompt"):
        for line in (root/run/"traces.jsonl").read_text().splitlines():
            trace = json.loads(line)
            if trace["task_id"].startswith("code_") and any(x[0] == "repeat" for x in cases(trace)):
                yield line


if __name__ == "__main__":
    root = Path("eval_runs")
    (root/"neo_heads/histories.jsonl").write_text("\n".join(collect(root))+"\n")
