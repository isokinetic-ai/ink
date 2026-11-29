#!/usr/bin/env python3
"""Check inkling_ref.py against a running llama-server (atomic-engine) on the same GGUF.

The server greedily continues a prompt and reports the top-k log-probabilities for each
generated token. The reference evaluates prompt + continuation in one pass and must agree:
the same argmax at every generated position, and close log-probabilities.

    llama-server -m MODEL.gguf -c 4096 -np 1 -fa on -ngl all --port 8092 &
    python validate.py MODEL.gguf --server http://127.0.0.1:8092 --gguf-py ~/Sources/atomic-engine/gguf-py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

import numpy as np

PROMPTS = [
    "The three primary colors of light are",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
]


def post(server, path, body):
    req = urllib.request.Request(server + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--server", default="http://127.0.0.1:8092")
    ap.add_argument("--gguf-py")
    ap.add_argument("--n-predict", type=int, default=12)
    ap.add_argument("--layouts", default="split,interleaved")
    args = ap.parse_args()
    if args.gguf_py:
        sys.path.insert(0, args.gguf_py)
    from inkling_ref import Model, Weights, log_softmax

    weights = Weights(args.model)
    failed = False
    for text in PROMPTS:
        prompt = post(args.server, "/tokenize", {"content": text, "add_special": True})["tokens"]
        r = post(args.server, "/completion", {"prompt": prompt, "n_predict": args.n_predict, "temperature": 0,
                                              "n_probs": 5, "cache_prompt": False})
        gen = r["completion_probabilities"]
        gen_ids = [g["id"] for g in gen]
        print(f"\n== {text!r}  prompt={len(prompt)} tokens  server continuation={r['content']!r}")
        for layout in args.layouts.split(","):
            t0 = time.time()
            lp = log_softmax(Model(weights, layout).forward(prompt + gen_ids))
            agree, max_dlp = 0, 0.0
            for j, g in enumerate(gen):
                row = lp[len(prompt) - 1 + j]
                agree += int(np.argmax(row) == g["id"])
                for alt in g["top_logprobs"]:
                    max_dlp = max(max_dlp, abs(float(row[alt["id"]]) - alt["logprob"]))
            ok = agree == len(gen) and max_dlp < 0.25
            failed |= not ok and layout == "split"
            print(f"  w13={layout:11s} argmax agree {agree}/{len(gen)}  max |Δlogprob| top-5 {max_dlp:.3f}"
                  f"  {'OK' if ok else 'MISMATCH'}  ({time.time() - t0:.1f}s)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
