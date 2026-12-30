#!/usr/bin/env python3
"""Compare predictions written by `ink-tool force`: how far each option drifts from a reference on the same tokens.

    INK_RAM_MB=2560 INK_STALL_BUDGET=0.6 ink-tool force MODEL.gguf T.i32 1500 89 fast.0.f16
    python tools/reply_drift.py exact fast      # reads exact.*.f16 and fast.*.f16, matched by what stands in for *
"""
import glob
import sys

import numpy as np

VOCAB, REAL = 200064, 200058


def log_probs(path):
    a = np.fromfile(path, np.float16).reshape(-1, VOCAB)[:, :REAL].astype(np.float32)
    a -= a.max(1, keepdims=True)
    return a - np.log(np.exp(a).sum(1, keepdims=True))


ref, options = sys.argv[1], sys.argv[2:]
for name in options:
    kl, same = [], []
    for path in sorted(glob.glob(f"{glob.escape(ref)}.*.f16")):
        try:
            q = log_probs(name + path[len(ref):])
        except FileNotFoundError:
            continue
        p = log_probs(path)
        kl.append((np.exp(p) * (p - q)).sum(1))
        same.append(p.argmax(1) == q.argmax(1))
    if kl:
        each, k = [x.mean() for x in kl], np.concatenate(kl)
        print(f"{name}: {len(kl)} texts, KL {k.mean():.3f} ({min(each):.3f} to {max(each):.3f} by text), "
              f"same first choice {100 * np.concatenate(same).mean():.1f}%, KL above 0.5 on {100 * (k > .5).mean():.1f}%")
