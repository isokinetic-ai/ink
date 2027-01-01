"""Paired, single-slot replay of a previously looping turn, without suffix drafts."""
import argparse
from collections import Counter
import json
import urllib.request
from pathlib import Path
from check_neo_hygiene import post, serve
from compare_sampling import reasoning_stats
from export_training import trace_tools


def replay(url, messages, tools, seed, adaptive):
    req = dict(model="inkling-2-mini", messages=messages, tools=tools, reasoning_effort="low",
               temperature=.6, top_p=.95, min_p=.02, tool_temperature=0, seed=seed, max_tokens=768)
    if adaptive:
        req["reasoning_loop_temperature"] = 1.0
    response = post(url, "/v1/chat/completions", req)
    choice = response["choices"][0]
    usage = response["usage"]
    msg = choice["message"]
    reasoning = msg.get("reasoning_content", "")
    stats = reasoning_stats([dict(turns=[dict(reasoning=reasoning)])])
    return dict(seed=seed, adaptive=adaptive, finish=choice["finish_reason"], tokens=usage["completion_tokens"],
                boosts=usage["reasoning_boosts"], boosted_tokens=usage["boosted_tokens"],
                phrase_peak=stats["max_phrase_count"], tools=[x["function"]["name"] for x in msg.get("tool_calls", [])]), reasoning


def streamed_completion(url, req):
    body = dict(req, stream=True, stream_options={"include_usage": True})
    request = urllib.request.Request(url+"/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    parts = []
    with urllib.request.urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk["choices"]:
                parts.append(choice["text"])
                if choice["finish_reason"]:
                    finish = choice["finish_reason"]
            if chunk.get("usage"):
                usage = chunk["usage"]
    return dict(usage=usage, choices=[dict(text="".join(parts), finish_reason=finish)])


def resume(url, history, tools, reasoning, compare_penalty=False, compare_rewind=False):
    prompt = post(url, "/apply-template", dict(messages=history, tools=tools, reasoning_effort="low"))["tokens"]
    markers = post(url, "/tokenize", dict(content="<|message_model|><|content_thinking|>"))["tokens"]
    ids = post(url, "/tokenize", dict(content=reasoning, parse_special=False))["tokens"]
    spans = [tuple(ids[i:i+8]) for i in range(len(ids)-7)]
    phrase, count = Counter(spans).most_common(1)[0]
    if count < 3:
        raise ValueError("No repeated 8-token phrase to resume")
    cut = [i+8 for i, span in enumerate(spans) if span == phrase][2]
    rows = []
    # Equal tool and base temperatures keep every arm on the same sampler.
    # Each arm specifies adaptive temperature, repeat margin, and rewind.
    arms = [(False, False, False), (not compare_rewind, False, compare_rewind)]
    if compare_penalty:
        arms.extend([(False, True, False), (True, True, False)])
    for seed in (43, 42):
        for adaptive, penalty, rewind in arms:
            req = dict(model="inkling-2-mini", prompt=prompt+markers+ids[:cut], temperature=.6, top_p=.95,
                       min_p=.02, seed=seed, tool_temperature=.6 if compare_penalty or compare_rewind else 0, max_tokens=256)
            if penalty:
                req["reasoning_repeat_margin"] = .6
            if adaptive:
                req["reasoning_loop_temperature"] = 1.
            if rewind:
                req["reasoning_rewind"] = True
            response = streamed_completion(url, req) if compare_rewind else post(url, "/v1/completions", req)
            usage, choice = response["usage"], response["choices"][0]
            continuation = choice["text"].split("<|end_message|>")[0]
            stats = reasoning_stats([dict(turns=[dict(reasoning=continuation)])])
            rows.append(dict(seed=seed, adaptive=adaptive, penalty=penalty, penalties=usage.get("reasoning_penalties", 0),
                             prefix_tokens=cut, finish=choice["finish_reason"],
                             generated=usage["completion_tokens"], boosts=usage["reasoning_boosts"],
                             boosted_tokens=usage["boosted_tokens"], tool_tokens=usage["tool_temperature_tokens"],
                             phrase_peak=stats["max_phrase_count"]))
            if compare_rewind:
                rows[-1].update(rewind=rewind, rewinds=usage.get("reasoning_rewinds", 0),
                                discarded=usage.get("rewound_tokens", 0))
                if usage["completion_tokens"] > req["max_tokens"]:
                    raise ValueError("Rewind exceeded the generation budget")
            print(rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare-penalty", action="store_true")
    group.add_argument("--compare-rewind", action="store_true")
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text())
    # The truncated turn was omitted from full_messages. Locate its boundary
    # by the final tool result of the preceding successful call.
    turn = max(trace["turns"], key=lambda t: reasoning_stats([{"turns": [t]}])["max_phrase_count"])
    previous = trace["turns"][turn["turn"]-2]["tool_results"][-1]["tool_call_id"]
    history = trace["full_messages"]
    boundary = next(i for i, m in enumerate(history) if m.get("tool_call_id") == previous)
    pairs = []
    with serve(18976) as url:
        if args.resume or args.compare_rewind:
            rows = resume(url, history[:boundary+1], trace_tools(trace), turn["reasoning"], args.compare_penalty, args.compare_rewind)
            args.output.write_text(json.dumps(rows, indent=2))
            return
        for seed in (43, 42):
            runs = [replay(url, history[:boundary+1], trace_tools(trace), seed, flag) for flag in (False, True)]
            (base, a), (adaptive, b) = runs
            common = next((i for i, (x, y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))
            pairs.append(dict(base=base, adaptive=adaptive, common_chars=common, identical=a==b))
            print(pairs[-1], flush=True)
    args.output.write_text(json.dumps(pairs, indent=2))


if __name__ == "__main__":
    main()
