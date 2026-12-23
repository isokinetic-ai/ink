"""Teacher-force the recorded loop and measure the mass left by each sampling filter."""
from collections import Counter
import argparse
import json
from pathlib import Path

import numpy as np
from head_probe import Engine, AutoTokenizer, default_mlx_model_dir, encode_ink_trajectory, resolve_special_ids
from export_training import trace_tools


def support(logits, temperature, k):
    weights = np.exp((logits-logits.max())/temperature)
    ids = np.flatnonzero(weights >= .02)
    ids = ids[np.argsort(-weights[ids])]
    if k:
        ids = ids[:k]
    mass = np.cumsum(weights[ids], dtype=np.float64)
    return ids[:1+np.searchsorted(mass, .95*mass[-1])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    t = json.loads(args.trace.read_text())
    tok = AutoTokenizer.from_pretrained(str(default_mlx_model_dir()), local_files_only=True)
    sp = resolve_special_ids(tok)
    history = t["full_messages"]
    # In this fixture the eighth turn exhausted its budget and was dropped.
    call_id = t["turns"][6]["tool_results"][-1]["tool_call_id"]
    boundary = next(i for i, m in enumerate(history) if m.get("tool_call_id") == call_id)
    prompt = encode_ink_trajectory(tok, sp, history[:boundary+1], trace_tools(t), "low")[0]
    ids = tok.encode(t["turns"][7]["reasoning"], add_special_tokens=False)
    spans = [tuple(ids[i:i+8]) for i in range(len(ids)-7)]
    phrase, count = Counter(spans).most_common(1)[0]
    if count < 3:
        raise ValueError("Expected repeated phrase")
    start = [i+8 for i, span in enumerate(spans) if span == phrase][2]
    engine = Engine()
    rows = []
    seen = np.zeros(201024, dtype=bool)
    seen[ids[:start]] = True
    try:
        engine.prefix(prompt+[sp["model"],sp["think"]]+ids[:start-1])
        for i in range(start, min(start+256, len(ids))):
            x = engine.step(ids[i-1])
            greedy = int(x.argmax())
            loop = tuple(ids[i-7:i]+[greedy]) in spans[max(0,i+1-192):i-14]
            row = dict(position=i, repeats=loop, chosen_greedy=greedy == ids[i])
            penalized = x - np.float32(.2)*seen
            row["penalty_flip"] = int(penalized.argmax()) != greedy
            for temp in (.6, 1.0):
                normal = support(x, temp, 0)
                capped = support(x, temp, 20)
                adjusted = support(penalized, temp, 0)
                row[str(temp)] = dict(choices=len(normal), cap_changes=not np.array_equal(normal, capped),
                                      penalty_choices=len(adjusted), penalty_changes=not np.array_equal(normal, adjusted))
            seen[ids[i]] = True
            rows.append(row)
    finally:
        engine.close()
    report = {}
    for label, samples in (("all", rows), ("repeat", [r for r in rows if r["repeats"]])):
        report[label] = dict(n=len(samples), penalty_flips=sum(r["penalty_flip"] for r in samples), greedy=sum(r["chosen_greedy"] for r in samples))
        for key in ("0.6", "1.0"):
            report[label][key] = dict(one_choice=sum(r[key]["choices"] == 1 for r in samples),
                                      cap_changes=sum(r[key]["cap_changes"] for r in samples),
                                      penalty_changes=sum(r[key]["penalty_changes"] for r in samples),
                                      penalty_one=sum(r[key]["penalty_choices"] == 1 for r in samples),
                                      max_choices=max((r[key]["choices"] for r in samples), default=0))
    print(report)
    args.output.write_text(json.dumps(dict(summary=report, positions=rows), indent=2))


if __name__ == "__main__":
    main()
