"""Generate verified, model-neutral coding and automation reference trajectories."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from verified import automation, configs, query, sequence, strings
from verified.common import Case, js, require

MAKERS = dict(sequence=sequence.make, query=query.make, ledger=automation.ledger, events=automation.events,
              strings=strings.make, configs=configs.make)


def cases(seed=71, variants=6):
    by_split = {name: [] for name in ("train", "dev", "test")}
    for track in MAKERS:
        pairs = [(a,b) for a in range(8) for b in range(8)]
        # Assignment never depends on the fixture seed or number of variants.
        random.Random("split-v1-"+track).shuffle(pairs)
        for j,(a,b) in enumerate(pairs):
            split = "train" if j < 54 else "dev" if j < 59 else "test"
            for c in range(8):
                for variant in range(variants):
                    by_split[split].append(Case(track,a,b,c,variant,seed,split))
    for split, items in by_split.items():
        random.Random(f"{seed}-{split}").shuffle(items)
        yield split, items


def generate(root, seed, variants):
    require(variants > 0, "need positive variant count")
    root.mkdir(parents=True, exist_ok=False)
    seen, all_prompts, all_actions = set(), set(), set()
    report = dict(seed=seed, variants=variants, splits={})
    for split, items in cases(seed, variants):
        counts, families, prompts, actions = Counter(), set(), set(), set()
        pending = []
        with (root/(split+".jsonl")).open("w") as out, (root/(split+".tasks.jsonl")).open("w") as specs:
            for case in items:
                row, spec, *tests = MAKERS[case.track](case)
                prompt = row["messages"][1]["content"]
                key = hashlib.sha256(js([prompt,spec["initial"]]).encode()).digest()
                action = hashlib.sha256(js([c["function"] for m in row["messages"]
                    for c in m.get("tool_calls", []) if c["function"]["name"] != "read_file"]).encode()).digest()
                if prompt in all_prompts or action in all_actions or key in seen:
                    continue
                pending.extend(tests)
                if len(pending) >= 256:
                    strings.verify(pending)
                    pending.clear()
                all_prompts.add(prompt)
                all_actions.add(action)
                seen.add(key)
                prompts.add(prompt)
                actions.add(action)
                counts[case.track] += 1
                families.add(case.family)
                out.write(js(row)+"\n")
                specs.write(js(dict(task_id=case.key, prompt=prompt, **spec))+"\n")
        if pending:
            strings.verify(pending)
        stats = dict(traces=sum(counts.values()), families=len(families), prompts=len(prompts),
                     distinct_action_sequences=len(actions), tracks=counts)
        report["splits"][split] = stats
        print(split,stats,flush=True)
    (root/"manifest.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--variants", type=int, default=6)
    args = p.parse_args()
    generate(args.out, args.seed, args.variants)
