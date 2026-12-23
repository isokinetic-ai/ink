"""Select one clean, verified Python + Tools demonstration per training instance."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from compare_progress import repeats


def language(task):
    if task["category"] != "code":
        return "automation"
    return {"ts": "typescript", "swift": "swift", "rs": "rust", "go": "go"}.get(
        task["id"].split("_")[2], "python")


def reject(t, tasks):
    task = t["task_id"]
    if task not in tasks or t["prompt"] != tasks[task]["prompt"]:
        raise ValueError(f"Unknown or held-out task {task}")
    s = t["summary"]
    if not t["eval"]["resolved"] or s["exit_reason"] != "completed":
        return "unsolved"
    if s["tool_errors_count"]:
        return "recovery"
    if any(u["finish_reason"] not in ("stop", "tool_calls") for u in t["turns"]):
        return "incomplete"
    if repeats(t)[0]:
        return "repeat"
    messages = t["full_messages"]
    if ([m["content"] for m in messages if m["role"] == "user"] != [t["prompt"]]
            or messages[-1]["role"] != "assistant" or not messages[-1].get("content", "").strip()):
        return "incomplete"
    names = {x["function"]["name"] for x in json.loads(t["tool_schema_json"])}
    if not {"eval_python", "read_file"} <= names:
        return "schema"
    results = [r for u in t["turns"] for r in u["tool_results"]]
    if not results or any(r.get("error") or r.get("truncated") for r in results):
        return "bad_result"
    pending, seen = {}, []
    for m in messages:
        if m["role"] == "tool":
            key = m["tool_call_id"]
            if key not in pending or pending.pop(key) != m["name"]:
                return "linkage"
            seen.append((key, m["name"]))
        elif pending:
            return "linkage"
        for c in m.get("tool_calls", []):
            fn = c["function"]
            if c["id"] in pending or fn["name"] not in names:
                return "linkage"
            try:
                if not isinstance(json.loads(fn["arguments"]), dict):
                    return "arguments"
            except (ValueError, TypeError):
                return "arguments"
            pending[c["id"]] = fn["name"]
    if pending or seen != [(r["tool_call_id"], r["name"]) for r in results]:
        return "linkage"
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("curriculum", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+", help="QUANT=run_directory, in teacher preference order")
    p.add_argument("--challenge", action="store_true", help="Export challenge tasks separately for evaluation only")
    args = p.parse_args()
    root = args.curriculum / ("challenge" if args.challenge else "train")
    tasks = {f.parent.name: json.loads(f.read_text()) for f in root.glob("*/task.json")}
    chosen, attempted = {}, set()
    for spec in args.runs:
        quant, folder = spec.split("=", 1)
        run = Path(folder)
        config = json.loads((run/"manifest.json").read_text())
        if not (config["python_wasi"] and config["native_files"] and config["reasoning_effort"] == "low"):
            raise ValueError(spec)
        counts = Counter()
        for line in (run/"traces.jsonl").read_text().splitlines():
            t = json.loads(line)
            task = t["task_id"]
            attempted.add(task)
            reason = reject(t, tasks)
            counts[reason or "clean"] += 1
            if reason or task in chosen:
                continue
            chosen[task] = dict(task_id=task, split=root.name, family=task.split("_", 1)[1],
                                domain=tasks[task]["category"], language=language(tasks[task]), teacher=quant, run=str(run),
                                seed=config["seed"], messages=t["full_messages"],
                                tools=json.loads(t["tool_schema_json"]))
        print(spec, dict(counts))
    if not chosen:
        raise ValueError("No usable traces")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"clean.jsonl").open("w") as dst, (args.out/"traces.jsonl").open("w") as replay:
        for task, row in sorted(chosen.items()):
            print(json.dumps(row), file=dst)
            print(json.dumps(dict(task_id=task, full_messages=row["messages"], tool_schema_json=row["tools"],
                                  eval=dict(resolved=True), teacher=row["teacher"])), file=replay)
    for task in sorted(attempted - chosen.keys()):
        shutil.copytree(root/task, args.out/"retry"/task)
    print(len(chosen), "selected", Counter((r["teacher"], r["domain"]) for r in chosen.values()),
          len(attempted)-len(chosen), "retry")


if __name__ == "__main__":
    main()
