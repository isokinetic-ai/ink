"""Export graded Neo splits with reviewed failures as conversational DPO pairs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from export_training import clean_messages, trace_tools
from trace_compare import apply_reviews, cases_for
from trace_failures import LABELS


def trajectory(root, attempt, reasoning):
    """Use cumulative history once, checking that earlier requests survived."""
    path = root / attempt["meta"]["trace"]
    history, prompts, setup = [], [], None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            trace = json.loads(line)
            messages = clean_messages(trace, include_reasoning=reasoning)
            current = dict(tools=trace_tools(trace), suite=trace.get("suite"),
                           node_compatibility=trace.get("node_compatibility"))
            if setup is not None and current != setup:
                raise ValueError("Changed tool environment")
            setup = current
            if not history:
                if not messages or messages[0]["role"] != "system":
                    raise ValueError("Missing system message")
                history = messages[:1]
            new = messages[len(history):]
            if (messages[:len(history)] != history or not new or new[0]["role"] != "user"
                    or not trace["prompt"] or new[0].get("content") != trace["prompt"]
                    or not any(m["role"] == "assistant" and (m.get("content") or m.get("tool_calls"))
                               for m in new)):
                raise ValueError("Incomplete conversation")
            for m in new:
                if m["role"] not in ("user", "assistant", "tool"):
                    raise ValueError("Unexpected message role")
                for call in m.get("tool_calls", []):
                    if not isinstance(call.get("function"), dict):
                        raise ValueError("Malformed tool call")
            prompts.append(trace["prompt"])
            history = messages
    if not prompts:
        raise ValueError("Missing conversation")
    return dict(setup, prompt=history[:2]), prompts, history[2:]


def actions(messages):
    # Generated call IDs and changing tool observations alone are no preference signal.
    return [(m.get("content"), m.get("reasoning_content"),
             [call.get("function") for call in m.get("tool_calls", [])])
            for m in messages if m["role"] == "assistant"]


def pairs(root, reviews, stats, *, axis="any", both=False, category=None, reasoning=False, allow_unreviewed=False):
    rows = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines() if line.strip()]
    cases = cases_for(root, rows)
    labels = {r["attempt_id"]: r for r in apply_reviews(cases, reviews, allow_unreviewed=True)}
    for case in cases:
        wins, losses = [], []
        for a in case["attempts"]:
            label = labels[a["meta"]["attempt_id"]]
            if a["error"] or type(a["passed"]) is not bool:
                stats["run errors"] += 1
                continue
            if not label["reviewed"] and (both or (not allow_unreviewed and not a["passed"])):
                stats["unreviewed attempts"] += 1
                continue
            if not a["passed"] and category and label["effective"] != category:
                continue
            try:
                setup, prompts, messages = trajectory(root, a, reasoning)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                stats["unusable histories"] += 1
                continue
            # Notes remain in the review file, joinable by attempt_id.
            del label["note"]
            (wins if a["passed"] else losses).append((label, setup, prompts, messages))
        for win, setup, prompts, chosen in wins:
            for loss, other, requests, rejected in losses:
                if axis == "model" and win["effort"] != loss["effort"]:
                    continue
                if axis == "effort" and win["model"] != loss["model"]:
                    continue
                if setup != other or prompts != requests:
                    stats["incompatible pairs"] += 1
                    continue
                if actions(chosen) == actions(rejected):
                    stats["identical pairs"] += 1
                    continue
                stats["pairs"] += 1
                yield dict(setup, task_id=case["task"], rollout=case["rollout"],
                           chosen=chosen, rejected=rejected, chosen_reward=1, rejected_reward=0,
                           metadata=dict(chosen=win, rejected=loss))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reviews", required=True, type=Path, help="Viewer reviews.jsonl or rebuilt labels.jsonl")
    parser.add_argument("--out", required=True, type=Path, help="New JSONL file")
    parser.add_argument("--axis", choices=["any", "model", "effort"], default="any",
                        help="Vary only model, only effort, or allow both to vary")
    parser.add_argument("--both-reviewed", action="store_true", help="Require a reviewed winner too")
    parser.add_argument("--category", choices=LABELS, help="Effective failure label")
    parser.add_argument("--include-reasoning", action="store_true")
    args = parser.parse_args()
    stats = Counter()
    try:
        records = pairs(args.run.resolve(), args.reviews, stats, axis=args.axis,
                        both=args.both_reviewed, category=args.category, reasoning=args.include_reasoning)
        first = next(records, None)
        if first is None:
            parser.error(f"No eligible preference pairs ({dict(stats)})")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(first) + "\n")
            for row in records:
                stream.write(json.dumps(row) + "\n")
        print(args.out, dict(stats))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
