"""Validate matched Neo runtime splits and count actual rewind exposure."""
import argparse
import json
from pathlib import Path

from compare_adaptive import inspect_run


def compare(root):
    report = {"saved": {}, "baseline": {}, "rewind": {}}
    for seed in (42, 43):
        for arm in report:
            enabled = arm == "rewind"
            folder = (root / "neo_rewind" / f"{arm}{seed}" if arm != "saved" else
                      root / "neo_sampling" / ("nucleus" if seed == 42 else "nucleus43"))
            settings = {"reasoning_rewind": True} if enabled else {}
            result = inspect_run(folder, seed, False, False, settings)
            manifest = json.loads((folder / "manifest.json").read_text())
            expected = dict(max_turns=12, ctx=16384, workers=4, native_files=True, detect_repeats=True,
                            node_compat=False, redirect_reads=False, lora=None, reasoning_effort="low")
            if any(manifest.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Unexpected harness settings in {folder}")
            hits = []
            for trace in map(json.loads, (folder / "traces.jsonl").read_text().splitlines()):
                if trace["transport"]["max_tokens"] != 768:
                    raise ValueError("Unexpected token cap")
                for turn in trace["turns"]:
                    if turn["completion_tokens"] > 768:
                        raise ValueError("Exceeded token cap")
                    if enabled:
                        count, lost = turn["reasoning_rewinds"], turn["rewound_tokens"]
                        if count not in (0, 1) or bool(count) != bool(lost) or not 0 <= lost < turn["completion_tokens"]:
                            raise ValueError("Invalid rewind usage")
                        if count:
                            hits.append(dict(task=trace["task_id"], turn=turn["turn"],
                                             discarded=lost, finish=turn["finish_reason"]))
            affected = {h["task"] for h in hits}
            result.update(rewinds=len(hits), rewind_events=hits, discarded=sum(h["discarded"] for h in hits),
                          affected=len(affected), affected_solved=sum(result["tasks"][t] for t in affected))
            report[arm][seed] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("eval_runs"))
    root = parser.parse_args().root
    report = compare(root)
    (root / "neo_rewind/comparison.json").write_text(json.dumps(report, indent=2))
    for name, runs in report.items():
        print(name, {k: sum(r[k] for r in runs.values()) for k in
                     ("solved", "code", "automation", "turn_limits", "tokens", "errors", "repeats",
                      "repeated_reads", "rewinds", "discarded", "affected", "affected_solved")})
