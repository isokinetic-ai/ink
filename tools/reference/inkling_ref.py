#!/usr/bin/env python3
"""Reference forward pass for Inkling 2 Mini, in FP32 NumPy, over a GGUF's dequantized weights.

It implements docs/INKLING.md directly: whole-sequence (prefill-style) evaluation with no
incremental cache, so it's easy to check by eye. ink's Metal kernels are validated against it,
and it is itself validated against atomic-engine (see validate.py).

    python inkling_ref.py MODEL.gguf --tokens 1,2,3 --dump out.npz

Requires numpy and gguf-py (pass --gguf-py or put it on PYTHONPATH).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import OrderedDict

import numpy as np

H = 2304
N_LAYERS = 24
GLOBAL = {5, 11, 17, 23}
LOOP_START, LOOP_END, LOOP_PASSES = 6, 18, 3
BLOCK = 6
N_HEAD, N_KV, HEAD_DIM = 24, 8, 128
D_REL, REL_EXTENT, WINDOW = 16, 1024, 1024
N_EXPERT, TOP_K, FF = 128, 8, 1152
ROUTE_SCALE = 8.0
GATE_CAP, UP_CAP, LOGIT_CAP = 4.0, 25.0, 30.0
QK_CLIP, REL_CLIP = 22.627416997969522, 8.0
LOG_FLOOR, LOG_ALPHA = 8192.0, 0.1
VOCAB, VOCAB_REAL = 201024, 200058
EPS = 1e-6
CONV = 4
TAP_VISITS = (5, 23, 41)   # DSpark target features (plus the final normed hidden, "visit 48")


def schedule():
    """(layer, pass) for every visit, in execution order."""
    return ([(i, 0) for i in range(LOOP_START)]
            + [(i, p) for p in range(LOOP_PASSES) for i in range(LOOP_START, LOOP_END)]
            + [(i, 0) for i in range(LOOP_END, N_LAYERS)])


def urms(x):
    x = x.astype(np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)


def softcap(x, c):
    return np.tanh(x / c) * c


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def l2clip(x, gain, threshold):
    """x: [L, heads, d]; gain: [heads, d] or scalar."""
    x = x * gain
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    return x * np.minimum(threshold / (norm + 1e-6), 1.0)


def softmax(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def mix(blocks, partial, query):
    """Attention-residual mix. blocks: list of [L, H]; partial: [L, H]; query: [nq, H] -> [L, nq, H]."""
    src = np.stack([*blocks, partial], axis=1)                       # [L, S, H]
    logits = np.einsum("lsh,qh->lsq", src, query) * (H ** -0.5)
    w = softmax(logits, axis=1)
    return np.einsum("lsq,lsh->lqh", w, src)


def causal_conv(x, w, scale):
    """x: [L, C]; w: [C, 4], tap 3 = current token. Zero initial state."""
    L = x.shape[0]
    xp = np.concatenate([np.zeros((CONV - 1, x.shape[1]), np.float32), x], axis=0)
    out = np.zeros_like(x)
    for j in range(CONV):
        out += w[:, j] * xp[j:j + L]
    return out, xp


def dyn_conv(x, w, dyn, scale):
    """Static conv plus per-token taps dyn: [L, 4 * heads], laid out [lag + 4 * head], lag 0 = current."""
    out, xp = causal_conv(x, w, scale)
    L, C = x.shape
    heads = dyn.shape[1] // CONV
    dyn = dyn.reshape(L, heads, CONV)
    for lag in range(CONV):
        start = CONV - 1 - lag
        window = xp[start:start + L].reshape(L, heads, C // heads)
        out += (window * dyn[:, :, lag:lag + 1]).reshape(L, C)
    return out


class Weights:
    def __init__(self, path, expert_cache=768):
        from gguf import GGUFReader
        from gguf.quants import dequantize
        self._dequantize = dequantize
        self.reader = GGUFReader(path)
        self.t = {t.name: t for t in self.reader.tensors}
        arch = self.reader.fields["general.architecture"].contents()
        if arch != "inkling2_loop":
            raise SystemExit(f"not an Inkling 2 loop GGUF: {arch}")
        self._dense = {}
        self._experts = OrderedDict()
        self._expert_cache = expert_cache

    def has(self, name):
        return name in self.t

    def get(self, name):
        if name not in self._dense:
            t = self.t[name]
            self._dense[name] = np.ascontiguousarray(
                self._dequantize(t.data, t.tensor_type), dtype=np.float32)
        return self._dense[name]

    def row(self, name, i):
        t = self.t[name]
        return self._dequantize(t.data[i], t.tensor_type).astype(np.float32).reshape(-1)

    def expert(self, layer, e):
        key = (layer, e)
        if key in self._experts:
            self._experts.move_to_end(key)
            return self._experts[key]
        gu = self.t[f"blk.{layer}.ffn_gate_up_exps.weight"]
        dn = self.t[f"blk.{layer}.ffn_down_exps.weight"]
        val = (np.ascontiguousarray(self._dequantize(gu.data[e], gu.tensor_type), np.float32),
               np.ascontiguousarray(self._dequantize(dn.data[e], dn.tensor_type), np.float32))
        self._experts[key] = val
        if len(self._experts) > self._expert_cache:
            self._experts.popitem(last=False)
        return val


class Model:
    def __init__(self, weights: Weights, w13_layout="split"):
        self.w = weights
        self.w13_layout = w13_layout

    def p(self, layer, name):
        return self.w.get(f"blk.{layer}.{name}.weight")

    def lin(self, layer, name, x):
        return x @ self.p(layer, name).T

    def ctrl(self, layer, which, x, m):
        z = np.concatenate([urms(x), urms(m)], axis=-1)
        low = self.lin(layer, f"loop_{which}_ctrl_down", z)
        gain = np.tanh(self.lin(layer, f"loop_{which}_ctrl_gain", low))
        forget = np.tanh(self.lin(layer, f"loop_{which}_ctrl_forget", low))
        return (1.0 - forget) * x + gain * m

    def norm(self, name, x):
        return urms(x) * self.w.get(name)

    def attention(self, q, k, v, rel, sink, sliding):
        """q: [L, 24, 128]; k, v: [L, 8, 128]; rel: [L, 24, 1024]; sink: [L, 24] -> [L, 24, 128]."""
        L = q.shape[0]
        d = np.arange(L)[:, None] - np.arange(L)[None, :]               # backward distance
        visible = d >= 0
        if sliding:
            visible &= d < WINDOW
        near = (d >= 0) & (d < REL_EXTENT)
        dclip = np.clip(d, 0, REL_EXTENT - 1)
        out = np.zeros_like(q)
        group = N_HEAD // N_KV
        for hq in range(N_HEAD):
            hk = hq // group
            s = (q[:, hq] @ k[:, hk].T) / math.sqrt(HEAD_DIM)              # [L, L]
            bias = np.take_along_axis(rel[:, hq], dclip, axis=1)
            s = np.where(near, s + bias, s)
            s = np.where(visible, s, -np.inf)
            s = np.concatenate([sink[:, hq:hq + 1], s], axis=1)            # sink column, value 0
            p = softmax(s, axis=1)
            out[:, hq] = p[:, 1:] @ v[:, hk]
        return out

    def moe(self, layer, x):
        logits = x @ self.p(layer, "ffn_gate_inp").T                      # [L, 128]
        scores = sigmoid(logits)
        keyed = scores + self.w.get(f"blk.{layer}.exp_probs_b.bias")
        inds = np.argsort(-keyed, axis=1, kind="stable")[:, :TOP_K]
        picked = np.take_along_axis(scores, inds, axis=1)
        weights = picked / (picked.sum(axis=1, keepdims=True) + 1e-20) * ROUTE_SCALE
        out = np.zeros_like(x)
        for e in np.unique(inds):
            rows, slot = np.nonzero(inds == e)
            gu, dn = self.w.expert(layer, int(e))
            y = x[rows] @ gu.T                                              # [n, 2304]
            if self.w13_layout == "split":
                g, u = y[:, :FF], y[:, FF:]
            else:
                g, u = y[:, 0::2], y[:, 1::2]
            act = softcap(g, GATE_CAP) * sigmoid(g) * softcap(u, UP_CAP)
            out[rows] += (act @ dn.T) * weights[rows, slot][:, None]
        return out, inds

    def layer(self, i, h, blocks, bank, trace):
        L = h.shape[0]
        sliding = i not in GLOBAL
        h_n = urms(h)
        if i == 0:
            xq = xk = xv = h
        else:
            mixed = mix(blocks, h_n, self.w.get(f"blk.{i}.attn_res_query.weight").reshape(-1, H))
            if sliding:
                xq = xk = xv = mixed[:, 0]
            else:
                xq, xk, xv = mixed[:, 0], mixed[:, 1], mixed[:, 2]
        msgs = None
        if bank is not None:
            msgs = mix(bank[0], bank[1], self.w.get(f"blk.{i}.loop_msg_query.weight").reshape(-1, H))
            xq = self.ctrl(i, "q", xq, msgs[:, 0])
            xk = self.ctrl(i, "k", xk, msgs[:, 1])
            xv = self.ctrl(i, "v", xv, msgs[:, 2])
        if sliding:
            xq = self.norm(f"blk.{i}.attn_norm.weight", xq)
            if bank is None:
                xk = xv = xq
            else:
                xk = self.norm(f"blk.{i}.attn_norm.weight", xk)
                xv = self.norm(f"blk.{i}.attn_norm.weight", xv)
        else:
            xq = self.norm(f"blk.{i}.attn_q_inp_norm.weight", xq)
            xk = self.norm(f"blk.{i}.attn_k_inp_norm.weight", xk)
            xv = self.norm(f"blk.{i}.attn_v_inp_norm.weight", xv)

        q = self.lin(i, "attn_q", xq).reshape(L, N_HEAD, HEAD_DIM)
        r = self.lin(i, "attn_rel", xq).reshape(L, N_HEAD, D_REL)
        gate = self.lin(i, "attn_gate", xq)
        sink = self.lin(i, "attn_sink_proj", xq)
        k = self.lin(i, "attn_k", xk)
        v = self.lin(i, "attn_v", xv)
        if sliding:
            s = 1.0 / math.sqrt(CONV + 1)
            k = (causal_conv(k, self.p(i, "attn_k_conv"), s)[0] + k) * s
            v = (causal_conv(v, self.p(i, "attn_v_conv"), s)[0] + v) * s
        else:
            s = 1.0 / math.sqrt(2 * CONV + 1)
            k = (dyn_conv(k, self.p(i, "attn_k_conv"), self.lin(i, "attn_k_conv_proj", xk), s) + k) * s
            v = (dyn_conv(v, self.p(i, "attn_v_conv"), self.lin(i, "attn_v_conv_proj", xv), s) + v) * s
        q = l2clip(q, self.p(i, "attn_q_clip").reshape(N_HEAD, HEAD_DIM), QK_CLIP)
        k = l2clip(k.reshape(L, N_KV, HEAD_DIM), 1.0, QK_CLIP)
        v = urms(v.reshape(L, N_KV, HEAD_DIM))
        r = l2clip(r, self.p(i, "attn_rel_clip").reshape(N_HEAD, D_REL), REL_CLIP)
        if not sliding:
            tau = 1.0 + LOG_ALPHA * np.log(np.maximum((np.arange(L) + 1) / LOG_FLOOR, 1.0))
            q = q * tau[:, None, None]
            r = r * tau[:, None, None]
        rel = r @ self.p(i, "attn_rel_bias").T                              # [L, 24, 1024]
        o = self.attention(q, k, v, rel, sink, sliding).reshape(L, -1)
        a = self.lin(i, "attn_output", o * sigmoid(gate))
        s = 1.0 / math.sqrt(CONV + 1)
        a = (causal_conv(a, self.p(i, "attn_post_conv"), s)[0] + a) * s

        if i % BLOCK == 0:
            blocks.append(h_n)
            resid = a
        else:
            resid = h + a
        y = mix(blocks, urms(resid), self.w.get(f"blk.{i}.ffn_res_query.weight").reshape(-1, H))[:, 0]
        if msgs is not None:
            y = self.ctrl(i, "ffn", y, msgs[:, 3])
        m, inds = self.moe(i, self.norm(f"blk.{i}.ffn_norm.weight", y))
        m = (causal_conv(m, self.p(i, "ffn_post_conv"), s)[0] + m) * s
        out = resid + m
        if trace is not None:
            trace.append({"layer": i, "attn_out": a, "routes": inds, "out": out})
        return out

    def forward(self, tokens, trace=None, taps=None):
        """taps: a list to receive the DSpark features, the residual stream entering each visit
        in TAP_VISITS and the final normed hidden state ([L, H] each)."""
        h = np.stack([self.w.row("token_embd.weight", t) for t in tokens])
        h = self.norm("token_embd_norm.weight", h)
        blocks = []
        prelude = bank = None
        for visit, (i, pss) in enumerate(schedule()):
            if i == LOOP_START and prelude is None:
                prelude = (h, list(blocks))
            elif i == LOOP_START:
                bank = (blocks[len(prelude[1]) + 1:], urms(h))
                h, blocks = prelude[0], list(prelude[1])
            if taps is not None and visit in TAP_VISITS:
                taps.append(h.copy())
            h = self.layer(i, h, blocks, bank if pss else None, trace)
        x = mix(blocks, urms(h), self.w.get("output_res_query.weight").reshape(-1, H))[:, 0]
        x = self.norm("output_norm.weight", x)
        if taps is not None:
            taps.append(x.copy())
        logits = softcap(x @ self.w.get("output.weight").T, LOGIT_CAP)
        logits[:, VOCAB_REAL:] = -np.inf
        return logits


def log_softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    return x - m - np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", required=True, help="comma-separated token ids")
    ap.add_argument("--w13", choices=["split", "interleaved"], default="split")
    ap.add_argument("--gguf-py", help="path to gguf-py (e.g. ~/Sources/atomic-engine/gguf-py)")
    ap.add_argument("--dump", help="write logits and per-visit outputs to this .npz")
    args = ap.parse_args()
    if args.gguf_py:
        sys.path.insert(0, args.gguf_py)
    tokens = [int(t) for t in args.tokens.split(",")]
    model = Model(Weights(args.model), args.w13)
    trace = [] if args.dump else None
    logits = model.forward(tokens, trace)
    lp = log_softmax(logits)
    for pos in range(len(tokens)):
        top = np.argsort(-lp[pos])[:5]
        print(pos, tokens[pos], " ".join(f"{t}:{lp[pos, t]:.3f}" for t in top))
    if args.dump:
        np.savez_compressed(args.dump, tokens=np.array(tokens), logits=logits,
                            visit_out=np.stack([t["out"] for t in trace]),
                            routes=np.stack([t["routes"] for t in trace]))


if __name__ == "__main__":
    main()
