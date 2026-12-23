"""Compare greedy and sampled Neo runs, including repeated literal read attempts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from compare_progress import summarize

READ = re.compile(r"""\bfs\.(?:promises\.)?(?:read|readFileSync|readFile|list|readdirSync)\(\s*(['"])([^'"\n]+)\1""")
CHANGE = re.compile(r"\bfs\.(?:promises\.)?(?:write|edit|append|unlink|rename|mkdir|rm|copy)")


def revisits(trace):
    # Conservative proxy for cross-turn rereads. Count a path once per turn.
    # Skip transforms with writes, reset on any possible change or error.
    seen = set()
    attempts = again = 0
    for turn in trace["turns"]:
        paths = set()
        dirty = False
        for result in turn["tool_results"]:
            name, code = result["name"], result["code"]
            if result.get("error") or name in ("write_file", "edit_file"):
                dirty = True
            elif name in ("read_file", "list_directory"):
                paths.add(json.loads(code)["path"].removeprefix("./"))
            elif name == "eval_js":
                if CHANGE.search(code):
                    dirty = True
                else:
                    paths.update(m[2].removeprefix("./") for m in READ.finditer(code))
        if dirty:
            seen.clear()
        else:
            attempts += len(paths)
            again += len(seen & paths)
            seen.update(paths)
    return attempts, again


def reasoning_stats(traces):
    # Fixed 768-token cap. Track short repeated phrases separately from tool actions.
    peaks = []
    for trace in traces:
        for turn in trace["turns"]:
            words = re.findall(r"\w+", (turn.get("reasoning") or "").lower())
            phrases = Counter(tuple(words[i:i+8]) for i in range(len(words)-7))
            peaks.append(max(phrases.values(), default=0))
    return dict(turns=len(peaks), repeated_phrase_turns=sum(x >= 3 for x in peaks),
                max_phrase_count=max(peaks, default=0))


def measure(folder):
    result = summarize(folder)
    traces = list(map(json.loads, (folder / "traces.jsonl").read_text().splitlines()))
    result["reasoning"] = reasoning_stats(traces)
    result["read_paths"], result["revisits"] = map(sum, zip(*(revisits(t) for t in traces)))
    result["settings"] = {k: traces[0]["transport"].get(k) for k in ("temperature", "sampling", "seed")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(f): measure(f) for f in args.folders}, indent=2))
