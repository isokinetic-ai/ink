#!/usr/bin/env python3
"""Train the small network that predicts which experts a pass will use, and export it for the engine's prefetcher.

    python tools/expert_prefetch_study.py capture
    python tools/train_expert_prefetch.py --out models/Inkling-2-Mini-Full-TQ15-k4.gguf.inkr

Inputs are the row's token, the three before it, its row number in the pass, and a decayed sum of the experts used by
earlier passes. The output is a probability for each of the 24 x 128 layer/expert pairs. INKR0001 layout, little endian:
magic, 8 x uint32 {vocab, embedding width, hidden width, keys, lags, max rows, 0, 0}, float32 decay, float32 weights
(lag projections, history, row table, norm, hidden weight and bias, output weight and bias, history gain),
then one float32 scale and int8 row per token. Needs the MLX Python described in export_neo_gguf.py.
"""
import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
KEYS, LAGS, ROWS, DECAY = 3072, 4, 16, 0.8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "training_data/expert_prefetch")
    ap.add_argument("--model", type=Path, default=ROOT / "models/Inkling-2-Mini-Full-TQ15-k4.gguf")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--slots", type=int, default=1777)
    a = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from train_dflash2 import load_target_embd_and_lmhead
    rng = np.random.default_rng(0)
    mx.random.seed(0)
    emb = mx.array(load_target_embd_and_lmhead(str(a.model))[0]).astype(mx.float32)
    visit = np.load(a.data / "r4_meta.npz")["visit"]

    def load(name):
        d = np.load(a.data / f"r4_{name}.npz")
        keys = (visit[None, :, None] * 128 + d["ids"].astype(np.int32)).reshape(len(d["tok"]), -1)
        used = np.zeros((len(keys), KEYS), bool)
        used[np.arange(len(keys))[:, None], keys] = True
        starts = np.concatenate([[0], np.cumsum(d["n"])])
        return d["tok"], used, np.repeat(starts[:-1], d["n"]), starts, d["ids"]

    tok, used, first, _, _ = load("train")

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Linear(emb.shape[1], a.width, bias=False)
            self.lag = [nn.Linear(a.width, a.hidden, bias=False) for _ in range(LAGS)]
            self.hist = nn.Linear(KEYS, a.hidden, bias=False)
            self.row = mx.zeros((ROWS, a.hidden))
            self.norm = nn.RMSNorm(a.hidden)
            self.mid = nn.Linear(a.hidden, a.hidden)
            self.out = nn.Linear(a.hidden, KEYS)
            self.gain = mx.ones((KEYS,))

        def __call__(self, t, h, r, table=None):
            x = self.hist(h) + self.row[r]
            for j, lag in enumerate(self.lag):
                x = x + lag(table[t[:, j]] if table is not None else self.table(emb[t[:, j]]))
            x = self.norm(x)
            return self.out(x + nn.relu(self.mid(x))) + self.gain * h

    def history(used, first, end, widths):
        h, after = np.zeros((len(end), KEYS), np.float32), 0
        for w in widths:
            pos = end[:, None] - after - 1 - np.arange(w)
            h += DECAY ** after * (used[np.maximum(pos, 0)] & (pos >= first[:, None])[..., None]).any(1)
            after += w
            if after >= 24:
                break
        return h

    def lags(tok, first, t):
        return np.stack([tok[np.maximum(t - j, first)] for j in range(LAGS)], 1)

    net, opt = Net(), optim.AdamW(learning_rate=1e-3, weight_decay=0.01)
    step = nn.value_and_grad(net, lambda n, t, h, r, y: 100 * nn.losses.binary_cross_entropy(
        n(t, h, r), y, with_logits=True, reduction="mean"))
    start, n = time.time(), 0
    while (left := 1 - (time.time() - start) / a.seconds) > 0:
        opt.learning_rate = 1e-3 * max(0.03, left)
        t = rng.integers(0, len(tok), 768)
        r = rng.integers(0, 6, 768) * (rng.random(768) < 0.7)
        r = np.minimum(r, t - first[t])
        h = history(used, first[t], t - r, rng.choice([1, 1, 1, 2, 3, 4, 5], 24))
        loss, grads = step(net, mx.array(lags(tok, first[t], t)), mx.array(h), mx.array(r),
                           mx.array(used[t].astype(np.float32)))
        opt.update(net, grads)
        mx.eval(net.parameters(), opt.state, loss)
        n += 1
        if n % 1000 == 0:
            print(f"step {n} loss {float(loss):.3f}", flush=True)

    # int8 token table, one scale per row
    table = np.concatenate([np.array(net.table(emb[i:i + 8192])) for i in range(0, emb.shape[0], 8192)])
    scale = np.maximum(np.abs(table).max(1), 1e-9) / 127
    q = np.clip(np.round(table / scale[:, None]), -127, 127).astype(np.int8)
    with open(a.out, "wb") as f:
        f.write(b"INKR0001" + struct.pack("<8If", len(q), a.width, a.hidden, KEYS, LAGS, ROWS, 0, 0, DECAY))
        for w in [*(l.weight for l in net.lag), net.hist.weight, net.row, net.norm.weight, net.mid.weight, net.mid.bias,
                  net.out.weight, net.out.bias, net.gain]:
            f.write(np.array(w.astype(mx.float32)).tobytes())
        f.write(scale.astype(np.float32).tobytes() + q.tobytes())
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB) after {n} steps", flush=True)

    # Replay held-out replies through an LRU cache with the exported table.
    order = np.argsort(-used.sum(0))
    vt, vu, vf, vs, vi = load("val")
    qt = mx.array(q.astype(np.float32) * scale[:, None])
    for w in (1, 4):
        passes = [(s, p) for s, e in zip(vs[:-1], vs[1:]) for p in range(s, e - w + 1, w)][: 4000 // w * 2]
        prob = []
        for i in range(0, len(passes), 128):
            p = np.array([x[1] for x in passes[i:i + 128]])
            h = history(vu, vf[p], p, [w] * 24)
            t = (p[:, None] + np.arange(w)).ravel()
            y = mx.sigmoid(net(mx.array(lags(vt, vf[t], t)), mx.array(np.repeat(h, w, 0)),
                               mx.array(np.tile(np.arange(w), len(p))), qt)).reshape(len(p), w, KEYS)
            prob.append(np.array(1 - mx.prod(1 - y, axis=1)))
        prob = np.concatenate(prob)
        for limit, floor in ((0, 1), (12, 0.5), (16, 0.35), (24, 0.25)):
            last = np.full(KEYS, -np.inf)
            last[order[:a.slots]] = -np.arange(a.slots)
            miss = read = 0

            def put(k, now):
                last[np.where(np.isfinite(last), last, np.inf).argmin()] = -np.inf
                last[k] = now
            for i, (_, p) in enumerate(passes):
                now = i + 1.0
                c = np.where(np.isfinite(last), 0, prob[i])
                for k in np.argsort(-c)[:limit]:
                    if c[k] > floor:
                        put(k, now)
                        read += 1
                for v in range(48):
                    for k in np.unique(visit[v] * 128 + vi[p:p + w, v].astype(int)):
                        if not np.isfinite(last[k]):
                            miss += 1
                            put(k, now)
                        last[k] = now + v / 100
            print(f"rows {w}, up to {limit:2d} with p>{floor}: {miss / len(passes):5.1f} misses, "
                  f"{read / len(passes):5.1f} prefetched per pass", flush=True)


if __name__ == "__main__":
    main()
