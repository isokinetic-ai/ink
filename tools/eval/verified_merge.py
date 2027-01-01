"""Interleave compiler-verified additions with an existing shared dataset."""
import argparse
from collections import Counter
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import random
import re

from verified.common import js, require

TRACKS = ("swift","swiftui","swiftfix","swiftpm","npm","pip","uv")


def normalize(text):
    text = re.sub(r"(?m)^WARNING: The directory .*cache has been disabled.*\n", "", text)
    text = re.sub(r"/(?:private/)?var/folders/[^\s\"]+?/ink-pkg-[\w-]+", ".", text)
    text = re.sub(r"/(?:private/)?tmp/ink-pkg-[\w-]+", ".", text)
    text = re.sub(r"(?m)^(Using CPython [\d.]+) interpreter at: .*$", r"\1", text)
    return re.sub(r" in [0-9.]+(?:ms|s)(?=\n|$)", "", text)


def merge(base, additions, dest):
    dest.mkdir(parents=True, exist_ok=False)
    report = dict(base=base.name, splits={})
    prompts, actions = set(), set()
    for split in ("train","dev","test"):
        rows, families, counts = [], set(), Counter()

        def accept(row,spec,original=False):
            prompt = row["messages"][1]["content"]
            digest = hashlib.sha256(js([tc["function"] for msg in row["messages"]
                for tc in msg.get("tool_calls",[]) if tc["function"]["name"]!="read_file"]).encode()).digest()
            if prompt in prompts or digest in actions:
                require(not original, "duplicate base record")
                return
            prompts.add(prompt)
            actions.add(digest)
            counts[row["metadata"]["track"]] += 1
            families.add(row["family"])
            rows.append((js(row),js(spec)))

        with (base/(split+".jsonl")).open() as f, (base/(split+".tasks.jsonl")).open() as s:
            for record,fixture in zip_longest(f,s):
                accept(json.loads(record),json.loads(fixture),True)
        for track in TRACKS:
            with (additions/(track+".jsonl")).open() as stream:
                for line in stream:
                    row, spec = json.loads(line)
                    if row["split"] != split:
                        continue
                    for msg in row["messages"]:
                        if msg.get("name") in ("bash","build_swift"):
                            msg["content"] = normalize(msg["content"])
                    require(not any(p in js([row,spec]) for p in ("/Users/","/private/var/","/var/folders/","/opt/homebrew/")),row["task_id"])
                    accept(row,dict(task_id=row["task_id"],prompt=row["messages"][1]["content"],**spec))
        random.Random("apple-v1-"+split).shuffle(rows)
        with (dest/(split+".jsonl")).open("w") as f, (dest/(split+".tasks.jsonl")).open("w") as s:
            for record,fixture in rows:
                f.write(record+"\n")
                s.write(fixture+"\n")
        report["splits"][split] = dict(traces=len(rows),families=len(families),prompts=len(rows),
                                       distinct_action_sequences=len(rows),tracks=counts)
        print(split,len(rows),counts)
    (dest/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("additions",type=Path)
    p.add_argument("dest",type=Path)
    args = p.parse_args()
    merge(args.base,args.additions,args.dest)
