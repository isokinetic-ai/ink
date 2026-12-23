"""Compare template tokens and cold/warm greedy generations on isolated Neo servers."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from export_training import trace_tools
from train_mlx_lora import default_mlx_model_dir, encode_ink_trajectory, resolve_special_ids


def post(url, path, data):
    req = urllib.request.Request(url+path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


@contextmanager
def serve(port, slots=1):
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([".build/release/ink-server", "models/Inkling-2-Mini-Neo-2GB.gguf",
                             "--port", str(port), "--ctx", "16384", "--slots", str(slots)])
    try:
        for _ in range(200):
            if proc.poll() is not None:
                raise RuntimeError("Server stopped")
            try:
                with urllib.request.urlopen(url+"/health", timeout=1):
                    break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError("Server timeout")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(str(default_mlx_model_dir()), local_files_only=True)
    sp = resolve_special_ids(tok)
    traces = list(map(json.loads, args.traces.read_text().splitlines()))
    report = dict(template=[], cache=[], eos=sp["eos"])
    def generate(url, req):
        r = post(url, "/v1/chat/completions", req)
        return r["choices"][0], r["usage"]["prompt_tokens_details"]["cached_tokens"]
    def canonical(choice):
        for call in choice["message"].get("tool_calls", []):
            call.pop("id", None)
        return choice
    with serve(18973) as url:
        for trace in traces:
            messages = trace["full_messages"]
            tools = trace_tools(trace)
            for i, m in enumerate(messages):
                if m["role"] != "assistant":
                    continue
                req = dict(messages=messages[:i], tools=tools, reasoning_effort="low")
                server = post(url, "/apply-template", req)
                train = encode_ink_trajectory(tok, sp, messages[:i], tools, "low")[0]
                normalized = copy.deepcopy(messages[:i])
                for msg in normalized:
                    for call in msg.get("tool_calls", []):
                        fn = call["function"]
                        if isinstance(fn["arguments"], str):
                            fn["arguments"] = json.loads(fn["arguments"])
                hf = tok.apply_chat_template(normalized, tools=tools, reasoning_effort="low", tokenize=False)
                ids = tok.encode(hf, add_special_tokens=False)
                entry = dict(task=trace["task_id"], index=i, text=hf == server["prompt"],
                             tokens=ids == server["tokens"], trainer=train == server["tokens"],
                             stops=server["tokens"].count(sp["eos"]) == sum(m["role"]=="assistant" for m in normalized))
                if not entry["tokens"] or not entry["trainer"]:
                    entry["lengths"] = [len(ids), len(server["tokens"]), len(train)]
                report["template"].append(entry)
        for k in ("text","tokens","trainer","stops"):
            print(k, sum(r[k] for r in report["template"]), len(report["template"]), flush=True)
        trace = next(t for t in traces if t["task_id"]=="code_defaults")
        a = dict(model="inkling-2-mini", messages=trace["full_messages"][:7], tools=trace_tools(trace),
                 reasoning_effort="low", temperature=0, max_tokens=256, seed=42)
        b = copy.deepcopy(a)
        b["messages"][-1]["content"] = b["messages"][-1]["content"].replace("fast", "safe")
        if b == a:
            raise ValueError("Missing suffix mutation")
        first, cold = generate(url, a)
        warm, hit = generate(url, a)
        branch, shared = generate(url, b)
    with serve(18974) as url:
        fresh, cold_b = generate(url, b)
    report["cache"] = dict(cached=[cold,hit,shared,cold_b], identical=canonical(first)==canonical(warm),
                           branch=canonical(branch)==canonical(fresh),
                           finish=[x["finish_reason"] for x in (first,warm,branch,fresh)])
    with serve(18975, 4) as url, ThreadPoolExecutor(max_workers=4) as pool:
        # Two different lengths and a same-length branch with an edited suffix.
        short = dict(a, messages=a["messages"][:2])
        batch = list(pool.map(lambda req: generate(url, req), [a, b, short, a]))
        replay = list(pool.map(lambda req: generate(url, req), [b, short, a, a]))
    for choice, _ in batch + replay:
        canonical(choice)
    def differences(a, b):
        left, right = a["message"], b["message"]
        changed = {}
        for key in left.keys() | right.keys():
            if left.get(key) == right.get(key):
                continue
            u, v = str(left.get(key)), str(right.get(key))
            first_diff = next((i for i, pair in enumerate(zip(u, v)) if pair[0] != pair[1]), min(len(u),len(v)))
            changed[key] = [first_diff, len(u), len(v)]
        return changed
    def actions(choice):
        return [tc["function"] for tc in choice["message"].get("tool_calls", [])]
    report["batch"] = {
        "actions": [actions(first), actions(warm), actions(batch[0][0]), actions(batch[3][0]),
                    actions(replay[2][0]), actions(replay[3][0])],
        "differences": [differences(batch[i][0], ref) for i, ref in ((0, first), (1, fresh), (3, first))],
        "cold_equal": [canonical(batch[i][0]) == ref for i, ref in ((0, first), (1, fresh), (3, first))],
        "warm_equal": [canonical(replay[i][0]) == canonical(batch[j][0])
                       for i, j in enumerate((1, 2, 0, 3))],
        "cached": [hit for _, hit in replay],
    }
    print(report["batch"])
    print(report["cache"])
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
