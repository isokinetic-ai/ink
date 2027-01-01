"""Make local Glimmer contexts from curated successes and replayed file operations."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from eval.teacher_curriculum import exercises

# Entire families used in the original Glimmer pilot's test split.
DEV = {"auto_overdue", "auto_markdown", "code_normalize", "code_utf8"}


def reference(prompt, initial, changes):
    files = initial.copy()
    messages = [dict(role="user", content=prompt)]

    def call(name, **args):
        path = args["path"]
        if name == "read_file":
            result = files[path]
        elif name == "edit_file":
            old = args["old_text"]
            if not old or files[path].count(old) != 1:
                raise ValueError("Ambiguous edit")
            files[path] = files[path].replace(old, args["new_text"])
            result = dict(path=path, replacements=1)
        elif name == "write_file":
            files[path] = args["content"]
            result = dict(path=path, bytes=len(files[path].encode()))
        else:
            raise ValueError(name)
        ident = f"call_{len(messages)}"
        function = dict(name=name, arguments=args)
        messages.append(dict(role="assistant", tool_calls=[dict(id=ident, type="function", function=function)]))
        text = result if isinstance(result, str) else json.dumps(result, indent=2)
        messages.append(dict(role="tool", name=name, tool_call_id=ident, content="return:\n"+text))

    for path in initial:
        call("read_file", path=path)
    for path, target in changes.items():
        if path in initial:
            # Use whole lines, expanding to the full file when the match is ambiguous.
            left, right = initial[path].splitlines(True), target.splitlines(True)
            while len(left) > 1 and right and left[0] == right[0]:
                left.pop(0)
                right.pop(0)
            while len(left) > 1 and right and left[-1] == right[-1]:
                left.pop()
                right.pop()
            old, new = "".join(left), "".join(right)
            if initial[path].count(old) != 1:
                old, new = initial[path], target
            call("edit_file", path=path, old_text=old, new_text=new)
        else:
            call("write_file", path=path, content=target)
        call("read_file", path=path)
    if files != {**initial, **changes}:
        raise ValueError(prompt)
    messages.append(dict(role="assistant", content="Updated and checked " + ", ".join(changes) + "."))
    return messages


def corpus(path):
    curated = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("split", "train") != "train" or r["task_id"] in curated:
            raise ValueError(r["task_id"])
        curated[r["task_id"]] = r
    sample = next(iter(curated.values()))
    for i in range(10):
        for family, spec in exercises(i)["train"].items():
            task = f"v{i:03d}_{family}"
            if task in curated:
                r = curated.pop(task)
                if r["family"] != family or r["messages"][1]["content"] != spec[0]:
                    raise ValueError(f"Curriculum mismatch for {task}")
                messages, tools, source = r["messages"], r["tools"], r["teacher"]
                for m in messages:
                    m.pop("reasoning_content", None)
                    if m["role"] == "tool":
                        m["content"] = re.sub(r"\n\[meter: [^\n]*\]$", "", m["content"])
                    for tc in m.get("tool_calls", []):
                        fn = tc["function"]
                        if isinstance(fn["arguments"], str):
                            fn["arguments"] = json.loads(fn["arguments"])
            else:
                messages = [sample["messages"][0]] + reference(*spec)
                tools, source = sample["tools"], "reference"
            yield dict(task_id=task, family=family, domain=family.split("_")[0],
                       split="dev" if family in DEV else "train", source=source,
                       messages=messages, tools=tools)
    if curated:
        raise ValueError(f"Unknown task IDs: {list(curated)[:4]}")


def main():
    import numpy as np
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("training_data/iq2_teacher/combined/clean.jsonl"))
    p.add_argument("--out", type=Path, default=Path("training_data/glimmer"))
    args = p.parse_args()
    path = snapshot_download("meta-models/Muse-Glimmer-1.5-30B", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    rows = list(corpus(args.data))
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        records = [r for r in rows if r["split"] == split]
        ids, mask, offsets = [], [], [0]
        for r in records:
            enc = tok.apply_chat_template(r["messages"], tools=r["tools"], reasoning_effort="low",
                tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
                add_generation_prompt=False)
            if not any(enc["assistant_masks"]) or len(enc["input_ids"]) != len(enc["assistant_masks"]):
                raise ValueError(r["task_id"])
            ids.extend(enc["input_ids"])
            mask.extend(enc["assistant_masks"])
            offsets.append(len(ids))
        np.savez(args.out / (split+".npz"), ids=np.array(ids, np.int32),
                 mask=np.array(mask, bool), offsets=np.array(offsets),
                 tasks=np.array([r["task_id"] for r in records]))
        (args.out / (split+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in records))
        print(split, len(records), len(set(r["family"] for r in records)), Counter(
            r["source"] for r in records), len(ids), sum(mask))


if __name__ == "__main__":
    main()
