"""Read-only corpus checks. Never execute tool arguments from disk."""
import argparse
from collections import Counter
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np
from verified.common import js, require


def audit(root, base=None, selection="inkling"):
    require(selection in ("inkling","glimmer","both"), "unknown tokenizer")
    manifest = json.loads((root/"manifest.json").read_text())
    seen_tasks, seen_prompts, seen_actions, families = set(), set(), set(), set()
    for split in ("train", "dev", "test"):
        group, tasks = set(), []
        counts = Counter()
        original = {}
        if base:
            with (base/(split+".jsonl")).open() as rows, (base/(split+".tasks.jsonl")).open() as fixtures:
                for line, fixture in zip_longest(rows, fixtures):
                    original[json.loads(line)["task_id"]] = hashlib.sha256((line+fixture).encode()).digest()
        with (root/(split+".jsonl")).open() as rows, (root/(split+".tasks.jsonl")).open() as fixtures:
            for line, fixture in zip_longest(rows,fixtures):
                require(line and fixture, "missing row")
                row, task = json.loads(line), json.loads(fixture)
                key = row["task_id"]
                require(key == task["task_id"] and key not in seen_tasks and row["split"] == split, key)
                seen_tasks.add(key)
                track = row["metadata"]["track"]
                counts[track] += 1
                if key in original:
                    require(original.pop(key) == hashlib.sha256((line+fixture).encode()).digest(), key)
                if track == "swiftfix":
                    builds = [m["content"] for m in row["messages"] if m.get("name") == "build_swift"]
                    require(len(builds)==2 and "error:" in builds[0] and "Build failed" in builds[0]
                            and "Build succeeded" in builds[1],key)
                if track in ("swiftpm","pip","npm","uv"):
                    require(row["messages"][-2].get("name")=="bash",key)
                    for path,text in task["initial"].items():
                        require("/Users/" not in text and not Path(path).is_absolute() and ".." not in Path(path).parts,key)
                group.add(row["family"])
                tasks.append(key)
                messages = row["messages"]
                prompt = messages[1]["content"]
                require(prompt == task["prompt"] and prompt not in seen_prompts, key)
                seen_prompts.add(prompt)
                require(messages[0]["role"] == "system" and messages[1]["role"] == "user" and
                        messages[-1]["role"] == "assistant" and messages[-1]["content"] and
                        len(messages)%2 == 1, key)
                schema = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
                actions, links = [], set()
                for msg, result in zip(messages[2:-1:2], messages[3:-1:2]):
                    call, = msg["tool_calls"]
                    fn = call["function"]
                    require(msg["role"] == "assistant" and result["role"] == "tool" and
                            call["id"] == result["tool_call_id"] and call["id"] not in links and
                            result["name"] == fn["name"] and result["content"], key)
                    links.add(call["id"])
                    require(set(fn["arguments"]) == set(schema[fn["name"]]["required"]) and
                            all(isinstance(x,str) for x in fn["arguments"].values()), key)
                    if fn["name"] != "read_file":
                        actions.append(fn)
                digest = hashlib.sha256(js(actions).encode()).digest()
                require(actions and digest not in seen_actions,key)
                seen_actions.add(digest)
                require(any(task["initial"].get(p) != v for p,v in task["changes"].items()),key)
        require(len(tasks) == manifest["splits"][split]["traces"] and not families & group,split)
        require(not original and counts == manifest["splits"][split]["tracks"],split)
        families.update(group)
        for model, names in (("glimmer", ("ids","mask")), ("inkling", ("tokens","loss_mask"))):
            if selection not in ("both", model):
                continue
            with np.load(root/model/(split+".npz"),allow_pickle=False) as data:
                offsets = data["offsets"]
                require(data["tasks"].tolist() == tasks and set(data["families"]) == group,model)
                require(len(offsets) == len(tasks)+1 and offsets[0] == 0 and np.all(np.diff(offsets)>0),model)
                require(len(data[names[0]]) == offsets[-1],model)
                mask = data[names[1]]
                require(len(mask) == offsets[-1] and np.all(mask <= 1),model)
                counts = np.add.reduceat(mask, offsets[:-1], dtype=np.int64)
                require(np.all(counts > 0) and np.all(counts < np.diff(offsets)),model)
                stats = json.loads((root/model/"stats.json").read_text())[split]
                require(counts.sum() == stats["assistant_tokens"] and offsets[-1] == stats["tokens"],model)
        print(split,len(tasks),"verified records,",len(group),"disjoint families")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--base",type=Path)
    p.add_argument("--model", choices=("inkling","glimmer","both"), default="inkling")
    args = p.parse_args()
    audit(args.root,args.base,args.model)
