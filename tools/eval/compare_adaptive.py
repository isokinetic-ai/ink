"""Compare identical runtime splits and verify sampling settings and intervention counts."""
import argparse
import json
from pathlib import Path

from compare_sampling import measure


def inspect_run(folder, seed, tools, adaptive, extra=None):
    result = measure(folder)
    settings = result["settings"]
    expected = {"top_p": .95, "min_p": .02}
    if extra:
        expected.update(extra)
    if tools:
        expected["tool_temperature"] = 0
    if adaptive:
        expected["reasoning_loop_temperature"] = 1
    if settings != dict(temperature=.6, sampling=expected, seed=seed):
        raise ValueError(f"Unexpected sampling configuration in {folder}: {settings}")
    stats = {"reasoning_boosts": 0, "boosted_tokens": 0, "tool_temperature_tokens": 0}
    events = []
    for trace in map(json.loads, (folder/"traces.jsonl").read_text().splitlines()):
        if trace["transport"].get("sampling") != expected or trace["transport"].get("seed") != seed:
            raise ValueError("Sampling settings changed during the run")
        for turn in trace["turns"]:
            for key in stats:
                stats[key] += turn[key] if tools or adaptive else 0
            if turn.get("reasoning_boosts"):
                events.append(dict(task=trace["task_id"], turn=turn["turn"], boosts=turn["reasoning_boosts"],
                                   tokens=turn["boosted_tokens"], finish=turn["finish_reason"]))
    if (not tools and stats["tool_temperature_tokens"]) or (tools and not stats["tool_temperature_tokens"]):
        raise ValueError("Unexpected tool temperature usage")
    if (not adaptive and stats["reasoning_boosts"]) or stats["boosted_tokens"] > 32*stats["reasoning_boosts"]:
        raise ValueError("Unexpected burst count or length")
    result.update(stats, events=events)
    return result


def compare(root, filters=False):
    report = {}
    for seed in (42, 43):
        baseline = root/"neo_sampling"/("nucleus" if seed == 42 else "nucleus43")
        extras = {"topk": {"top_k": 20}, "presence": {"presence_penalty": .2}} if filters else {}
        for arm in ("baseline", "tools", "adaptive", "reasoning", *extras):
            folder = baseline if arm == "baseline" else root/"neo_adaptive"/f"{arm}{seed}"
            metrics = inspect_run(folder, seed, arm in ("tools", "adaptive"), arm in ("adaptive", "reasoning"), extras.get(arm))
            report.setdefault(arm, {})[seed] = metrics
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("eval_runs"))
    p.add_argument("--filters", action="store_true", help="Include top-k and presence penalty trials")
    args = p.parse_args()
    report = compare(args.root, args.filters)
    (args.root/"neo_adaptive/comparison.json").write_text(json.dumps(report, indent=2))
    for arm, runs in report.items():
        for seed, result in runs.items():
            print(arm, seed, {k: result[k] for k in ("solved", "repeats", "errors", "tokens",
                                                     "turn_limits", "reasoning_boosts", "boosted_tokens")})
