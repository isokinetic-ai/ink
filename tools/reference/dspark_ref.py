#!/usr/bin/env python3
"""Reference DSpark drafter for Inkling 2 Mini, in FP32 NumPy (docs/INKLING.md, "DSpark drafter").

DSpark proposes 7 tokens per block from the target's hidden states:

- **Context:** every committed position p contributes K/V to each draft layer, projected from a
  learned mix of four target features at p: the residual stream entering visits 5, 23 and 41, and
  the final normed hidden state. A fifth mix of the same features at the last committed position
  conditions the recurrent head.
- **Block:** the anchor (the token the target just produced, at position n) and 7 mask embeddings
  run through 3 RoPE transformer layers. They attend to the context and to each other (non-causal).
- **Head:** a small gated RNN walks the block left to right. Row i's logits are the target's
  lm_head of the row's hidden state, plus a correction from the RNN state, which is fed the
  previous row's argmax (the anchor for row 1). Row i predicts the token at position n + i.

Check against the target's greedy continuation (acceptance needs only the target reference):

    python dspark_check.py TARGET.gguf DSPARK.gguf --tokens PROMPT+CONTINUATION --start N --gguf-py ~/Sources/atomic-engine/gguf-py
"""

from __future__ import annotations

import math

import numpy as np

H, N_LAYERS, N_HEAD, N_KV, HD = 2304, 3, 24, 8, 128
SLIDING = (True, False, True)
WINDOW = 1025          # includes the anchor: keys at positions >= n - 1024 are visible
BLOCK = 8
ROPE_BASE = 1e6
EPS = 1e-6
CAP = 30.0
RANK = 256
VOCAB_REAL = 200058


def rms(x, w=None):
    x = x.astype(np.float32)
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return y * w if w is not None else y


def rope(x, pos):
    """NeoX RoPE. x: [L, heads, 128]; pos: [L]."""
    half = HD // 2
    inv = ROPE_BASE ** (-np.arange(half, dtype=np.float64) * 2 / HD)
    ang = pos[:, None].astype(np.float64) * inv[None, :]
    c, s = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class DSpark:
    def __init__(self, path, target):
        """target: inkling_ref.Weights, for token_embd and output (the draft shares them)."""
        from gguf import GGUFReader
        from gguf.quants import dequantize
        r = GGUFReader(path)
        arch = r.fields["general.architecture"].contents()
        if arch != "dflash":
            raise SystemExit(f"not a DSpark GGUF: {arch}")
        self.t = {t.name: t for t in r.tensors}
        self._dq = dequantize
        self._cache = {}
        self.target = target

    def g(self, name):
        if name not in self._cache:
            t = self.t[name]
            self._cache[name] = np.ascontiguousarray(self._dq(t.data, t.tensor_type), dtype=np.float32)
        return self._cache[name]

    def l(self, i, name):
        return self.g(f"blk.{i}.{name}.weight")

    def context(self, feats, pos):
        """feats: [4][L, H] target features; pos: [L]. Returns per-layer (K [L,8,128], V) and f_rnn [L, H]."""
        F = np.stack(feats, axis=1)                                              # [L, 4, H]
        kv = []
        for i in range(N_LAYERS):
            c = rms(np.einsum("lth,t->lh", F, self.l(i, "ctx_mix")), self.l(i, "ctx_norm"))
            k = (c @ self.l(i, "attn_k_ctx").T).reshape(-1, N_KV, HD)
            v = (c @ self.l(i, "attn_v_ctx").T).reshape(-1, N_KV, HD)
            kv.append((rope(rms(k, self.l(i, "attn_k_ctx_norm")), pos), v))
        f_rnn = rms(np.einsum("lth,t->lh", F, self.g("markov_ctx_mix.weight")), self.g("markov_ctx_norm.weight"))
        return kv, f_rnn

    def draft(self, kv, f_prev, anchor, n):
        """kv: per-layer context K/V for positions 0..n-1 (rows indexed by position); f_prev: f_rnn at
        position n-1; anchor: the token at position n. Returns 7 draft tokens and their logits [7, V]."""
        x0 = rms(self.target.row("token_embd.weight", anchor), self.g("token_embd_norm.weight"))
        h = np.concatenate([x0[None], self.g("mask_embd.weight")], axis=0)           # [8, H]
        pos = np.arange(n, n + BLOCK)
        for i in range(N_LAYERS):
            a = rms(h, self.l(i, "attn_norm"))
            q = rope(rms((a @ self.l(i, "attn_q").T).reshape(BLOCK, N_HEAD, HD), self.l(i, "attn_q_norm")), pos)
            k = rope(rms((a @ self.l(i, "attn_k").T).reshape(BLOCK, N_KV, HD), self.l(i, "attn_k_norm")), pos)
            v = (a @ self.l(i, "attn_v").T).reshape(BLOCK, N_KV, HD)
            lo = max(0, n - (WINDOW - 1)) if SLIDING[i] else 0
            K = np.concatenate([kv[i][0][lo:n], k], axis=0)
            V = np.concatenate([kv[i][1][lo:n], v], axis=0)
            o = np.zeros((BLOCK, N_HEAD, HD), np.float32)
            for hq in range(N_HEAD):
                hk = hq // (N_HEAD // N_KV)
                s = q[:, hq] @ K[:, hk].T / math.sqrt(HD)
                s = np.exp(s - s.max(axis=1, keepdims=True))
                o[:, hq] = (s / s.sum(axis=1, keepdims=True)) @ V[:, hk]
            h = h + o.reshape(BLOCK, -1) @ self.l(i, "attn_output").T
            f = rms(h, self.l(i, "ffn_norm"))
            g, u = f @ self.l(i, "ffn_gate").T, f @ self.l(i, "ffn_up").T
            h = h + (g * sigmoid(g) * u) @ self.l(i, "ffn_down").T
        hid = rms(h, self.g("output_norm.weight"))
        base = hid @ self.target.get("output.weight")[:VOCAB_REAL].T                     # [8, V]
        w1, w2, b2 = self.g("markov_w1.weight"), self.g("markov_w2.weight"), self.g("markov_w2.bias")
        jw, jb = self.g("joint_proj.weight"), self.g("joint_proj.bias")
        state = np.zeros(RANK, np.float32)
        prev = anchor
        out, logits = [], []
        for i in range(1, BLOCK):
            p = jw @ np.concatenate([state, w1[prev], hid[i], f_prev]) + jb
            gate, cand, lat = sigmoid(p[:RANK]), np.tanh(p[RANK:2 * RANK]), np.tanh(p[2 * RANK:])
            state = cand + gate * (state - cand)
            lg = base[i] + w2 @ lat + b2
            lg = np.tanh(lg / CAP) * CAP
            prev = int(np.argmax(lg))                                               # first maximum
            out.append(prev)
            logits.append(lg)
        return out, np.stack(logits)
