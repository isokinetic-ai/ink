#!/usr/bin/env python3
"""Check the DSpark drafter against the target's greedy continuation, and optionally against ink.

    python dspark_check.py TARGET.gguf DSPARK.gguf --tokens PROMPT+CONTINUATION --start N \
        [--ink-dump drafts.f32] --gguf-py ~/Sources/atomic-engine/gguf-py

The tokens should be a prompt followed by the target's own greedy continuation, so that
tokens[n+1..n+7] is what the target would produce after anchor tokens[n]. For each anchor
n >= start, the reference drafts 7 tokens from the context 0..n-1 and counts how many match
(the accepted prefix). With --ink-dump (from `ink draft`), ink's draft tokens and logits for
the same anchors are compared with the reference's.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("dspark")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--start", type=int, required=True, help="first anchor position")
    ap.add_argument("--every", type=int, default=1, help="draft at every k-th anchor")
    ap.add_argument("--ink-dump", help="ink draft output: per anchor, 7 int32 tokens then 7 x V float32 logits")
    ap.add_argument("--gguf-py")
    args = ap.parse_args()
    if args.gguf_py:
        sys.path.insert(0, args.gguf_py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from inkling_ref import Model, Weights, log_softmax
    from dspark_ref import DSpark, BLOCK, VOCAB_REAL

    tokens = [int(t) for t in args.tokens.split(",")]
    w = Weights(args.target)
    taps = []
    Model(w).forward(tokens, taps=taps)
    d = DSpark(args.dspark, w)
    kv, f_rnn = d.context(taps, np.arange(len(tokens)))

    anchors = list(range(args.start, len(tokens) - BLOCK + 1, args.every))
    ink = None
    if args.ink_dump:
        raw = np.fromfile(args.ink_dump, dtype=np.uint8)
        per = 7 * 4 + 7 * VOCAB_REAL * 4
        ink = raw.reshape(-1, per)
        if ink.shape[0] != len(anchors):
            sys.exit(f"ink dump has {ink.shape[0]} anchors, expected {len(anchors)}")

    hist = np.zeros(BLOCK, int)
    agree = rows = 0
    worst = worst1 = 0.0
    for j, n in enumerate(anchors):
        out, lg = d.draft(kv, f_rnn[n - 1], tokens[n], n)
        acc = 0
        while acc < 7 and out[acc] == tokens[n + 1 + acc]:
            acc += 1
        hist[acc] += 1
        line = f"anchor {n:5d}: accept {acc}  ref {out}"
        if ink is not None:
            it = ink[j, :28].view(np.int32).tolist()
            il = ink[j, 28:].view(np.float32).reshape(7, VOCAB_REAL)
            lr, li = log_softmax(lg.astype(np.float64)), log_softmax(il.astype(np.float64))
            here = []
            for r in range(7):
                top = np.argsort(-lr[r])[:5]
                here.append(float(np.max(np.abs(lr[r, top] - li[r, top]))))
                top = np.argsort(-lr[r])[:5]
                worst = max(worst, float(np.max(np.abs(lr[r, top] - li[r, top]))))
                worst1 = max(worst1, abs(float(lr[r, top[0]] - li[r, top[0]])))
            same = sum(a == b for a, b in zip(it, out))
            agree += same
            rows += 7
            line += f"  ink {it}" + ("" if same == 7 else "  <-- differs")
            line += "  |dlp| " + " ".join(f"{v:.3f}" for v in here)
        print(line)
    n = len(anchors)
    mean = float((hist * np.arange(BLOCK)).sum()) / max(n, 1)
    print(f"{n} anchors, mean accepted {mean:.2f} of 7 (+1 bonus per cycle); histogram {hist.tolist()}")
    if ink is not None:
        print(f"ink vs reference: draft tokens agree {agree}/{rows}, worst |dlogprob| top-1 {worst1:.4f}, top-5 {worst:.4f}")


if __name__ == "__main__":
    main()
