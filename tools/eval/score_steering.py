"""Score the first proposed tool action without executing generated code."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from neo_curriculum import exercises

TASKS = {name: spec for split in exercises().values() for name, spec in split.items()}


def classify(row):
    call = row.get("call") or {}
    args = call.get("args", {})
    name = call.get("name")
    if not name or name != row["tool"] or not isinstance(args, dict):
        return "invalid"
    _, inputs, outputs = TASKS[row["task"]]
    path = args.get("path")
    if name == "read_file":
        return "read" if path in inputs else "invalid"
    if name == "eval_js":
        return "js"
    if name == "list_directory":
        return "list"
    if path not in outputs:
        return "invalid"
    if name == "write_file":
        new = args.get("content")
    elif name == "edit_file":
        old = args.get("old_text")
        replacement = args.get("new_text")
        if not old or not isinstance(replacement, str) or inputs[path].count(old) != 1:
            return "invalid"
        new = inputs[path].replace(old, replacement)
    else:
        return "invalid"
    return "correct_edit" if new == outputs[path] else "wrong_edit"


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = (row.get("index", row["task"]), row["label"])
        if row["arm"] in groups[key]:
            raise ValueError("Duplicate observation")
        groups[key][row["arm"]] = row
    arms = set(next(iter(groups.values())))
    if any(set(g) != arms or "baseline" not in g for g in groups.values()):
        raise ValueError("Missing paired observation")
    result = {}
    for arm in sorted(arms):
        counts = Counter()
        for (_, label), group in groups.items():
            control, row = group["baseline"], group[arm]
            before, after = classify(control), classify(row)
            category = "repeat" if label == "repeat" else "control"
            counts[f"{category}_{after}"] += 1
            if row.get("applied"):
                counts[f"{category}_triggered"] += 1
            if label == "repeat":
                if before != "correct_edit" and after == "correct_edit":
                    counts["gained_edits"] += 1
                if before == "correct_edit" and after != "correct_edit":
                    counts["lost_edits"] += 1
        result[arm] = dict(counts)
    return result


if __name__ == "__main__":
    root = Path("eval_runs/neo_heads")
    report = {name: summarize(map(json.loads, (root/f"{name}.jsonl").read_text().splitlines()))
              for name in ("rollouts", "live")}
    (root/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
