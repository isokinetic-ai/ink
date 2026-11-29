#!/usr/bin/env python3
"""Compare ink's decode logits with the FP32 reference on the same tokens.

    python compare_ink.py MODEL.gguf --tokens 1,2,3 --ink .build/release/ink --gguf-py ~/Sources/atomic-engine/gguf-py

ink decodes one token at a time (KV and conv caches); the reference evaluates the whole
sequence at once. They must agree on every position's argmax, with small log-prob error.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--ink", default=".build/release/ink")
    ap.add_argument("--gguf-py")
    ap.add_argument("--batch", type=int, default=0, help="use ink's batched forward with this many tokens per pass")
    ap.add_argument("--prefill", action="store_true", help="use ink's MMA prefill path")
    ap.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args()
    if args.gguf_py:
        sys.path.insert(0, args.gguf_py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from inkling_ref import Model, Weights, log_softmax, VOCAB

    tokens = [int(t) for t in args.tokens.split(",")]
    with tempfile.TemporaryDirectory() as d:
        dump = os.path.join(d, "ink.f32")
        cmd = [args.ink, "eval", args.model, "--tokens", args.tokens, "--dump", dump]
        if args.batch:
            cmd += ["--batch", str(args.batch)]
        if args.prefill:
            cmd += ["--prefill"]
        env = dict(os.environ)
        env.setdefault("INK_KV", "f32")
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"ink failed: {r.stderr}")
        print(r.stderr.strip().splitlines()[-1])
        ink = np.fromfile(dump, dtype=np.float32).reshape(len(tokens), VOCAB)

    ref = Model(Weights(args.model)).forward(tokens)
    lp_ink, lp_ref = log_softmax(ink.astype(np.float64)), log_softmax(ref.astype(np.float64))
    worst = 0.0
    agree = 0
    for pos in range(len(tokens)):
        top = np.argsort(-lp_ref[pos])[:5]
        d = float(np.max(np.abs(lp_ink[pos, top] - lp_ref[pos, top])))
        worst = max(worst, d)
        same = int(np.argmax(lp_ink[pos]) == top[0])
        agree += same
        print(f"{pos:3d} tok {tokens[pos]:6d}  ref top {top[0]:6d} ({lp_ref[pos, top[0]]:.3f})"
              f"  ink top {int(np.argmax(lp_ink[pos])):6d}  max|Δlp| top-5 {d:.4f} {'' if same else '  <-- differs'}")
    ok = agree == len(tokens) and worst < args.tol
    print(f"argmax agree {agree}/{len(tokens)}, worst top-5 |Δlogprob| {worst:.4f}: {'OK' if ok else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
