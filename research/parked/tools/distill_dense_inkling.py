#!/usr/bin/env python3
"""
Unrolled-Core Dense Inkling-2-Mini Distillation & ANE-Quantization Feasibility Suite (MLX).

Converts the 128-expert looped Inkling-2-Mini teacher into a 100% dense ANE-native Inkling:
  - Preserves pretrained embeddings, lm_head, tokenizer, chat template, attention (rel_bias +
    sink + gate + short convs), attention-residual mixb, and loop controllers.
  - Unrolls the 3 core loop passes' FFNs into 48 unique dense SwiGLU FFNs (6 prelude +
    36 unique core visits + 6 coda), matching AFM Core's ~2.8B unique-parameter budget
    while keeping A18 Pro ANE prefill at ~1,340–1,920 tok/s and free L=8 verify!

Pipeline:
  Stage 0 (Ridge Init, ~60s):
    - Initializes each visit's W13 [2*FF, H] from that specific visit's top-K REAP experts
      (K = FF // 1152) using `I_reap_visit[v]` from `reap_stats.npz`.
    - Streams `calib_seqs.npz` through the unpruned 128-expert teacher, accumulating exact
      FP32 normal equations `G[v] = A^T A` and `C[v] = A^T Y_teacher` per visit, then solves
      closed-form ridge regression for optimal W2[v] = solve(G[v] + lam*I, C[v])^T.
    - Reports per-visit R^2 / cosine similarity and Step-0 6-domain yardstick KL/PPL.

  Stage 1 (End-to-End Top-64 KL + CE Distillation):
    - Trains all 48 dense FFNs (FP32 master weights, BF16 forward matmuls) + mergeable
      rank-32 dense attention LoRAs + residual queries + loop controllers + norms against
      the unpruned 128-expert teacher's top-64 log-probs (+ optional CE anchor).
    - Supports both fast `calib_seqs` (94K tok) diagnostic and `combined` (~750K tok with
      `neo_dflash2_v2/train.seqbin`) full distillation.

  Stage 2 (Post-Training ANE Quantization Evaluation + Sample Generations):
    - Evaluates exact ANE `w4_pc` (per-channel MSE-clipped INT4), `lut3_tensor_sc` (3-bit
      per-tensor Lloyd-Max LUT + per-row FP16 scale), and `lut2_tensor_sc` on the exact same
      6-domain yardstick, plus runs greedy text generation on coding/math/prose prompts.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import struct
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from eval_sub2bit import dequant_expert_proj_mx, dequant_linear_mx
from prune_experts import default_mlx_model_dir, evaluate_model_on_yardstick, load_ragged_npz


def load_seqbin(path: pathlib.Path) -> list[np.ndarray]:
    """Load sequences from DFlash2 `train.seqbin` (`int32 n_seqs`, then `[int32 len, int32 toks...]`)."""
    data = path.read_bytes()
    off = 0
    (n_seqs,) = struct.unpack_from("<i", data, off)
    off += 4
    seqs: list[np.ndarray] = []
    for _ in range(n_seqs):
        (slen,) = struct.unpack_from("<i", data, off)
        off += 4
        arr = np.frombuffer(data, dtype=np.int32, count=slen, offset=off).copy()
        off += 4 * slen
        seqs.append(arr)
    return seqs


def build_combined_teacher_cache(
    mlx_model_dir: pathlib.Path,
    seqs: list[np.ndarray],
    out_path: pathlib.Path,
    top_k: int = 64,
    max_seq_len: int = 768,
) -> None:
    """Precompute unpruned 128E teacher top-K log-probs for an arbitrary sequence list."""
    import mlx.core as mx
    import mlx_lm
    import omlx.patches.inkling2 as i2

    i2.apply_inkling2_patch()
    t0 = time.monotonic()
    model, _ = mlx_lm.load(str(mlx_model_dir))
    for layer in model.layers:
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post
    print(f"[teacher] Loaded unpruned 128E teacher in {time.monotonic() - t0:.2f}s", flush=True)

    all_ids, all_lp = [], []
    kept_seqs = []
    offs = [0]
    seq_offs = [0]
    tot = 0
    ts0 = time.monotonic()
    for si, seq in enumerate(seqs):
        seq = seq[: max_seq_len + 1]
        T = len(seq) - 1
        if T < 32:
            continue
        inp = mx.array(seq[:-1][None, :], dtype=mx.int32)
        logits = model(inp)[0].astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        logp = logits - lse
        idx = mx.argpartition(-logp, kth=top_k - 1, axis=-1)[:, :top_k]
        lp = mx.take_along_axis(logp, idx, axis=-1)
        mx.eval(idx, lp)
        all_ids.append(np.array(idx, dtype=np.int32))
        all_lp.append(np.array(lp, dtype=np.float16))
        kept_seqs.append(seq.astype(np.int32))
        tot += T
        offs.append(tot)
        seq_offs.append(seq_offs[-1] + len(seq))
        if (si + 1) % 50 == 0 or (si + 1) == len(seqs):
            dt = time.monotonic() - ts0
            print(
                f"[teacher] {si + 1:4d}/{len(seqs)} seqs | {tot:,} preds | {tot/max(dt,1e-3):.0f} tok/s",
                flush=True,
            )
        if (si + 1) % 32 == 0:
            mx.clear_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        tokens=np.concatenate(kept_seqs, axis=0),
        seq_offsets=np.array(seq_offs, dtype=np.int64),
        top_ids=np.concatenate(all_ids, axis=0),
        top_logp=np.concatenate(all_lp, axis=0),
        offsets=np.array(offs, dtype=np.int64),
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[teacher] Saved {out_path} ({mb:.1f} MiB, {len(kept_seqs)} seqs, {tot:,} preds)", flush=True)
    del model
    mx.clear_cache()


# ---------------------------------------------------------------------------
# ANE-Native Fake Quantization (matches research/parked/tools/ane_prefill_probe.mm 1:1!)
# ---------------------------------------------------------------------------
def fake_quant_w4_pc_mx(w_f32):
    """Per-output-row symmetric MSE-clipped INT4 ([-8, 7], FP16 scale) — matches AneDFlash2Ctx & static_w4_pc_conv."""
    import mlx.core as mx

    amax = mx.max(mx.abs(w_f32), axis=-1, keepdims=True)
    best_err = mx.full(amax.shape, 1e30, dtype=mx.float32)
    best_wq = w_f32
    for k in range(7):
        alpha = 1.0 - 0.05 * k
        sc = mx.maximum(amax * alpha / 7.5, 1e-7).astype(mx.float16).astype(mx.float32)
        q = mx.clip(mx.round(w_f32 / sc), -8.0, 7.0)
        wq = q * sc
        err = mx.sum((w_f32 - wq) ** 2, axis=-1, keepdims=True)
        better = err < best_err
        best_err = mx.where(better, err, best_err)
        best_wq = mx.where(better, wq, best_wq)
    return best_wq


def fake_quant_lut_tensor_sc_mx(w_f32, bits: int = 3):
    """Per-tensor Lloyd-Max Gaussian LUT (2^bits entries) + per-row FP16 scale — matches static_lut{2,3,4}_tensor_sc!"""
    import mlx.core as mx

    # Optimal Lloyd-Max centroids for N(0, 1) (normalized so variance=1):
    if bits == 2:
        centroids = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32)
    elif bits == 3:
        centroids = np.array([-2.1520, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520], dtype=np.float32)
    else:  # bits == 4
        centroids = np.array(
            [-2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881, -0.1284,
              0.1284,  0.3881,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326],
            dtype=np.float32,
        )
    c_mx = mx.array(centroids, dtype=mx.float32)  # [M]

    # Per-row RMS scale (1-step MSE refinement over scale multiplier)
    rms = mx.sqrt(mx.mean(w_f32 * w_f32, axis=-1, keepdims=True) + 1e-12)
    best_err = mx.full(rms.shape, 1e30, dtype=mx.float32)
    best_wq = w_f32
    for mult in (0.90, 0.96, 1.00, 1.05, 1.12):
        sc = mx.maximum(rms * mult, 1e-7).astype(mx.float16).astype(mx.float32)
        wn = w_f32 / sc  # [out, in]
        # Nearest centroid via midpoints (fast, low-memory!)
        mids = 0.5 * (c_mx[:-1] + c_mx[1:])  # [M-1]
        # idx = sum(wn[..., None] > mids, axis=-1)
        idx = mx.sum((wn[..., None] > mids).astype(mx.int32), axis=-1)
        wq = c_mx[idx] * sc
        err = mx.sum((w_f32 - wq) ** 2, axis=-1, keepdims=True)
        better = err < best_err
        best_err = mx.where(better, err, best_err)
        best_wq = mx.where(better, wq, best_wq)
    return best_wq


# ---------------------------------------------------------------------------
# Stage 0: Per-Visit Top-K Expert Init + Exact Closed-Form Ridge W2 Solver
# ---------------------------------------------------------------------------
def compute_ridge_dense_init(
    mlx_model_dir: pathlib.Path,
    reap_stats_path: pathlib.Path,
    calib_seqs: list[np.ndarray],
    ff_width: int,
    out_init_path: pathlib.Path,
    use_softcap: bool = True,
    ridge_rel: float = 1e-2,
    max_calib_seqs: int = 156,
) -> dict[str, Any]:
    """Compute exact per-visit (48 visits) W13 + Ridge-optimal W2 initialization from 128E teacher."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    import omlx.patches.inkling2 as i2
    from omlx.patches.inkling2.model import _softcapped_swiglu

    i2.apply_inkling2_patch()
    assert ff_width % 1152 == 0, f"ff_width ({ff_width}) must be a multiple of 1152 (expert width)"
    k_exps = ff_width // 1152

    stats = np.load(reap_stats_path, allow_pickle=False)
    I_reap_visit = stats["I_reap_visit"]  # [48, 128]
    assert I_reap_visit.shape == (48, 128)

    t0 = time.monotonic()
    model, _ = mlx_lm.load(str(mlx_model_dir))
    for layer in model.layers:
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post
    schedule = model.args.text.layer_schedule()  # 48 (layer, pass) pairs
    visit_map = {(l, p): v for v, (l, p) in enumerate(schedule)}
    n_layers = len(model.layers)
    H = model.args.text.hidden_size
    gcap = mx.array(model.args.text.mlp_gate_softcap, dtype=mx.float32)
    ucap = mx.array(model.args.text.mlp_up_softcap, dtype=mx.float32)
    print(
        f"[ridge] Loaded 128E teacher in {time.monotonic() - t0:.2f}s | "
        f"Building 48-visit dense FF={ff_width} (top-{k_exps} experts/visit, softcap={use_softcap})",
        flush=True,
    )

    # 1. Extract W13 [2*FF, H] per visit (dequantized once per layer, sliced per visit!)
    # Store as [48] list of BF16 MX arrays: W13_gate [FF, H], W13_up [FF, H]
    # Note: in oMLX Inkling2Experts, w13 rows are interleaved [gate0, up0, gate1, up1, ...].
    w13_gate_v: list[Any] = [None] * 48
    w13_up_v: list[Any] = [None] * 48
    top_e_per_visit: list[list[int]] = [[] for _ in range(48)]

    for li in range(n_layers):
        # Find all visits belonging to layer li
        v_list = [v for v, (l, _) in enumerate(schedule) if l == li]
        # Dequantize all 128 experts of layer li once -> [128, 2304, 2304]
        w13_all = dequant_expert_proj_mx(model.layers[li].mlp.experts.w13)  # FP32 [128, 2304, 2304]
        for v in v_list:
            top_e = np.argsort(-I_reap_visit[v], kind="stable")[:k_exps].tolist()
            top_e_per_visit[v] = top_e
            idx = mx.array(top_e, dtype=mx.int32)
            sel = w13_all[idx]  # [K, 2304, 2304]
            g = sel[:, 0::2, :].reshape(ff_width, H).astype(mx.bfloat16)
            u = sel[:, 1::2, :].reshape(ff_width, H).astype(mx.bfloat16)
            mx.eval(g, u)
            w13_gate_v[v] = g
            w13_up_v[v] = u
        del w13_all
        mx.clear_cache()
    print(f"[ridge] Extracted all 48 visit W13 matrices ({48*2*ff_width*H*2/1e9:.2f} GB BF16)", flush=True)

    # 2. Stream calib_seqs through the 128E teacher and accumulate FP32 normal equations
    # G[v] = sum A^T A [FF, FF], C[v] = sum A^T Y [FF, H], y_norm2[v] = sum ||Y||^2
    # All 48 matrices in FP32 take ~6.1 GB at FF=4608 (easily fits in 128 GB M5 Max!).
    G_list = [np.zeros((ff_width, ff_width), dtype=np.float32) for _ in range(48)]
    C_list = [np.zeros((ff_width, H), dtype=np.float32) for _ in range(48)]
    y_energy = np.zeros(48, dtype=np.float64)
    tok_count = np.zeros(48, dtype=np.int64)
    pass_counter = [0] * n_layers

    class RidgeCollectorMoE(nn.Module):
        def __init__(self, layer_idx: int, orig_mlp):
            super().__init__()
            self.layer_idx = layer_idx
            self.orig_mlp = orig_mlp

        def __call__(self, x: mx.array) -> mx.array:
            y = self.orig_mlp(x)  # Exact 128E teacher output [B, L, H]
            p_idx = pass_counter[self.layer_idx]
            pass_counter[self.layer_idx] += 1
            v = visit_map[(self.layer_idx, p_idx)]

            xf = x.reshape(-1, H).astype(mx.bfloat16)
            yf = y.reshape(-1, H).astype(mx.float32)
            g = xf @ w13_gate_v[v].T
            u = xf @ w13_up_v[v].T
            if use_softcap:
                act = _softcapped_swiglu(g, u, gcap, ucap).astype(mx.float32)
            else:
                gf = g.astype(mx.float32)
                act = (gf * mx.sigmoid(gf) * u.astype(mx.float32))
            # Accumulate on GPU in FP32 then move small chunk to numpy
            gt = (act.T @ act).astype(mx.float32)
            ct = (act.T @ yf).astype(mx.float32)
            ye = mx.sum(yf * yf)
            mx.eval(gt, ct, ye)
            G_list[v] += np.array(gt, dtype=np.float32)
            C_list[v] += np.array(ct, dtype=np.float32)
            y_energy[v] += float(ye)
            tok_count[v] += int(xf.shape[0])
            return y

    for li in range(n_layers):
        model.layers[li].mlp = RidgeCollectorMoE(li, model.layers[li].mlp)

    use_seqs = calib_seqs[:max_calib_seqs]
    t1 = time.monotonic()
    tot_toks = 0
    for si, seq in enumerate(use_seqs):
        for i in range(n_layers):
            pass_counter[i] = 0
        inp = mx.array(seq[None, :], dtype=mx.int32)
        out = model(inp)
        mx.eval(out)
        tot_toks += len(seq)
        if (si + 1) % 20 == 0 or (si + 1) == len(use_seqs):
            dt = time.monotonic() - t1
            print(
                f"[ridge] {si + 1:3d}/{len(use_seqs)} seqs | {tot_toks:,} toks | "
                f"{tot_toks/max(dt,1e-3):.0f} tok/s | {dt:.1f}s",
                flush=True,
            )
        if (si + 1) % 16 == 0:
            mx.clear_cache()

    del model
    mx.clear_cache()

    # 3. Solve closed-form Ridge regression per visit and compute exact R^2!
    tensors: dict[str, Any] = {}
    r2_list = []
    t_solve = time.monotonic()
    for v in range(48):
        G = G_list[v].astype(np.float64)
        C = C_list[v].astype(np.float64)
        # Adaptive ridge penalty relative to mean diagonal energy
        mean_diag = float(np.mean(np.diag(G))) + 1e-8
        lam = ridge_rel * mean_diag
        G[np.diag_indices_from(G)] += lam
        # Solve (G + lam I) W2^T = C  -> W2_T [FF, H], W2 [H, FF]
        W2_T = np.linalg.solve(G, C)
        # Reconstruction residual energy: ||Y||^2 - 2 tr(W2_T^T C) + tr(W2_T^T G_orig W2_T)
        # Using G_orig = G - lam I:
        # Note: C^T W2_T is inner product <Y, Y_hat>; ||Y_hat||^2 = tr(W2_T^T (G - lam I) W2_T)
        # Since (G) W2_T = C -> W2_T^T G W2_T = W2_T^T C, so:
        # ||Y - Y_hat||^2 = ||Y||^2 - tr(W2_T^T C) - lam * ||W2_T||_F^2
        proj_energy = float(np.sum(W2_T * C))
        w2_frob2 = float(np.sum(W2_T * W2_T))
        res_energy = max(0.0, y_energy[v] - proj_energy - lam * w2_frob2)
        r2 = 1.0 - res_energy / max(y_energy[v], 1e-12)
        r2_list.append(r2)

        tensors[f"v{v}.w_gate"] = w13_gate_v[v]
        tensors[f"v{v}.w_up"] = w13_up_v[v]
        tensors[f"v{v}.w_down"] = mx.array(W2_T.T.astype(np.float32)).astype(mx.bfloat16)
        G_list[v] = None  # free RAM immediately
        C_list[v] = None

    print(
        f"[ridge] Solved 48 visits in {time.monotonic() - t_solve:.1f}s | "
        f"Mean R^2 = {100.0 * np.mean(r2_list):.2f}% | "
        f"min={100.0 * np.min(r2_list):.2f}% (v{int(np.argmin(r2_list))}) | "
        f"max={100.0 * np.max(r2_list):.2f}% (v{int(np.argmax(r2_list))})",
        flush=True,
    )
    print(
        f"        Prelude(0..5)={100*np.mean(r2_list[0:6]):.1f}% | "
        f"CoreP0(6..17)={100*np.mean(r2_list[6:18]):.1f}% | "
        f"CoreP1(18..29)={100*np.mean(r2_list[18:30]):.1f}% | "
        f"CoreP2(30..41)={100*np.mean(r2_list[30:42]):.1f}% | "
        f"Coda(42..47)={100*np.mean(r2_list[42:48]):.1f}%",
        flush=True,
    )

    out_init_path.parent.mkdir(parents=True, exist_ok=True)
    mx.eval(list(tensors.values()))
    tmp = str(out_init_path) + ".tmp.safetensors"
    mx.save_safetensors(tmp, tensors)
    pathlib.Path(tmp).replace(out_init_path)
    meta = {
        "ff_width": ff_width,
        "use_softcap": use_softcap,
        "ridge_rel": ridge_rel,
        "calib_tokens": int(tot_toks),
        "r2_mean": float(np.mean(r2_list)),
        "r2_per_visit": [float(x) for x in r2_list],
        "top_experts_per_visit": top_e_per_visit,
    }
    out_init_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ridge] Saved Stage-0 Ridge init -> {out_init_path}", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Unrolled-Core Dense Inkling MLX Model Builder
# ---------------------------------------------------------------------------
def convert_to_unrolled_dense_inkling(
    model,
    init_path: pathlib.Path,
    *,
    ff_width: int,
    use_softcap: bool = True,
    dense_attn_rank: int = 32,
    use_checkpoint: bool = True,
    loop_passes: int = 3,
):
    """Replace all 24 Inkling2MoE modules with 48 unique dense SwiGLU FFNs (FP32 master, BF16 matmul)."""
    import mlx.core as mx
    import mlx.nn as nn
    from omlx.patches.inkling2.model import _softcapped_swiglu

    init_tensors = mx.load(str(init_path))
    schedule = model.args.text.layer_schedule()  # 48 (layer, pass) pairs
    H = model.args.text.hidden_size
    gcap = mx.array(model.args.text.mlp_gate_softcap, dtype=mx.float32)
    ucap = mx.array(model.args.text.mlp_up_softcap, dtype=mx.float32)

    class DenseSwiGLUFFN(nn.Module):
        def __init__(self, wg, wu, wd, softcap: bool, ckpt: bool):
            super().__init__()
            # FP32 master weights, BF16 matmuls (Phase 22 numerical stability rule!)
            self.w_gate = wg.astype(mx.float32)
            self.w_up = wu.astype(mx.float32)
            self.w_down = wd.astype(mx.float32)
            self._softcap = softcap
            self._ckpt = ckpt

        def _forward_raw(self, x, wg, wu, wd):
            xb = x.astype(mx.bfloat16)
            g = xb @ wg.astype(mx.bfloat16).T
            u = xb @ wu.astype(mx.bfloat16).T
            if self._softcap:
                act = _softcapped_swiglu(g, u, gcap, ucap).astype(mx.bfloat16)
            else:
                gf = g.astype(mx.float32)
                act = (gf * mx.sigmoid(gf) * u.astype(mx.float32)).astype(mx.bfloat16)
            return (act @ wd.astype(mx.bfloat16).T).astype(x.dtype)

        def __call__(self, x):
            if self._ckpt:
                return mx.checkpoint(self._forward_raw)(x, self.w_gate, self.w_up, self.w_down)
            return self._forward_raw(x, self.w_gate, self.w_up, self.w_down)

    class VisitDenseFFN(nn.Module):
        """Dispatches to visit-specific DenseSwiGLUFFN based on pass counter (reset per forward call)."""

        def __init__(self, ffns: list[DenseSwiGLUFFN]):
            super().__init__()
            self.ffns = ffns
            self._pass_idx = 0
            self._on_first = None

        def reset_pass(self):
            self._pass_idx = 0

        def __call__(self, x):
            if self._on_first is not None:
                self._on_first()
            p = self._pass_idx
            self._pass_idx = (p + 1) % len(self.ffns)
            return self.ffns[p](x)

    class DenseLoRA(nn.Module):
        def __init__(self, base, in_dim: int, out_dim: int, r: int, alpha: float):
            super().__init__()
            self.base = base
            self.scale = float(alpha / r)
            self.lora_a = mx.random.normal((r, in_dim), dtype=mx.float32) * (1.0 / math.sqrt(in_dim))
            self.lora_b = mx.zeros((out_dim, r), dtype=mx.float32)

        def __call__(self, x):
            y = self.base(x)
            xb = x.astype(mx.bfloat16)
            delta = ((xb @ self.lora_a.astype(mx.bfloat16).T) @ self.lora_b.astype(mx.bfloat16).T).astype(y.dtype) * self.scale
            return y + delta

    model.freeze()

    # Optional 2-pass core schedule (36 visits)
    if loop_passes != 3:
        core = model.args.text.loop_core
        n = model.args.text.num_hidden_layers
        new_sched = (
            [(i, 0) for i in range(core.start)]
            + [(i, p) for p in range(loop_passes) for i in core]
            + [(i, 0) for i in range(core.stop, n)]
        )
        model.model._schedule = tuple(new_sched)

    # Unfreeze final attention-residual query & final norm
    model.model.final_input.unfreeze(keys=["query"])
    model.model.norm.weight = model.model.norm.weight.astype(mx.float32)
    model.model.norm.unfreeze(keys=["weight"])

    visit_routers: list[VisitDenseFFN] = []
    for li, layer in enumerate(model.layers):
        v_list = [v for v, (l, _) in enumerate(schedule) if l == li]
        if loop_passes < len(v_list):
            v_list = v_list[:loop_passes]
        ffns = [
            DenseSwiGLUFFN(
                init_tensors[f"v{v}.w_gate"],
                init_tensors[f"v{v}.w_up"],
                init_tensors[f"v{v}.w_down"],
                softcap=use_softcap,
                ckpt=use_checkpoint,
            )
            for v in v_list
        ]
        router = VisitDenseFFN(ffns)
        layer.mlp = router
        visit_routers.append(router)

        # Unfreeze residual queries, loop controllers, norms
        if li > 0:
            layer.attn_input.unfreeze(keys=["query"])
        layer.mlp_input.unfreeze(keys=["query"])
        if hasattr(layer, "loop_message"):
            layer.loop_message.unfreeze(keys=["query"])
            layer.unfreeze(keys=["loop_down", "loop_gain_forget"])
        for nname in ("attn_norm", "q_input_norm", "k_input_norm", "v_input_norm", "mlp_norm"):
            if hasattr(layer, nname):
                nm = getattr(layer, nname)
                nm.weight = nm.weight.astype(mx.float32)
                nm.unfreeze(keys=["weight"])

        # Attach mergeable LoRA on dense attention projections
        if dense_attn_rank > 0:
            attn = layer.attn
            dq = attn.n_heads * attn.head_dim
            dkv = attn.dkv
            dr = attn.n_heads * attn.d_rel
            if attn.sliding:
                out_in = dq + dkv + dkv + dr + dq + attn.n_heads
                attn.in_proj = DenseLoRA(attn.in_proj, H, out_in, dense_attn_rank, float(dense_attn_rank))
                attn.in_proj.base.freeze()
            else:
                out_q = dq + dr + dq + attn.n_heads
                out_kv = dkv + attn.n_kv * attn.conv_k
                attn.q_proj = DenseLoRA(attn.q_proj, H, out_q, dense_attn_rank, float(dense_attn_rank))
                attn.k_proj = DenseLoRA(attn.k_proj, H, out_kv, dense_attn_rank, float(dense_attn_rank))
                attn.v_proj = DenseLoRA(attn.v_proj, H, out_kv, dense_attn_rank, float(dense_attn_rank))
                attn.q_proj.base.freeze()
                attn.k_proj.base.freeze()
                attn.v_proj.base.freeze()
            attn.o_proj = DenseLoRA(attn.o_proj, dq, H, dense_attn_rank, float(dense_attn_rank))
            attn.o_proj.base.freeze()

        # Disable compiled closures + checkpoint attention
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post
        if use_checkpoint:
            orig_attend = layer.attn.attend

            def _make_ckpt_attend(fn):
                ckpt_fn = mx.checkpoint(lambda q, k, v, rel, sink: fn(q, k, v, rel, sink, None))

                def _wrapped(q, k, v, rel, sink, kv=None):
                    if kv is None:
                        return ckpt_fn(q, k, v, rel, sink)
                    return fn(q, k, v, rel, sink, kv)

                return _wrapped

            layer.attn.attend = _make_ckpt_attend(orig_attend)

    # Layer 0 always runs first on every forward pass; reset all pass counters cleanly there.
    def _reset_all():
        for r in visit_routers:
            r.reset_pass()

    visit_routers[0]._on_first = _reset_all
    mx.eval(model.parameters())
    return model, visit_routers


def evaluate_ane_quant(model, val_seqs, val_teacher, mode: str) -> dict[str, float]:
    """Temporarily replace dense FFN + dense attn weights with ANE-quantized equivalents and score on yardstick."""
    import mlx.core as mx
    import mlx.nn as nn

    backups = []

    def qfn(w):
        if mode == "w4_pc":
            return fake_quant_w4_pc_mx(w)
        if mode == "lut3_sc":
            return fake_quant_lut_tensor_sc_mx(w, bits=3)
        if mode == "lut2_sc":
            return fake_quant_lut_tensor_sc_mx(w, bits=2)
        if mode == "w4_attn_lut3_ffn":
            return None
        raise ValueError(mode)

    class FixedLinear(nn.Module):
        def __init__(self, w_bf16):
            super().__init__()
            self._w = w_bf16

        def __call__(self, x):
            return (x.astype(mx.bfloat16) @ self._w.T).astype(x.dtype)

    for layer in model.layers:
        # Quantize dense attention projections (merge LoRA first!)
        attn = layer.attn
        proj_names = ["in_proj", "o_proj"] if attn.sliding else ["q_proj", "k_proj", "v_proj", "o_proj"]
        for pname in proj_names:
            orig = getattr(attn, pname)
            backups.append((attn, pname, orig))
            if hasattr(orig, "lora_a"):
                w = dequant_linear_mx(orig.base) + (orig.lora_b @ orig.lora_a) * orig.scale
            else:
                w = dequant_linear_mx(orig)
            wq = fake_quant_w4_pc_mx(w) if mode == "w4_attn_lut3_ffn" else qfn(w)
            wq = wq.astype(mx.bfloat16)
            mx.eval(wq)
            setattr(attn, pname, FixedLinear(wq))

        # Quantize all dense FFNs in this layer
        for ffn in layer.mlp.ffns:
            backups.append((ffn, "w_gate", ffn.w_gate))
            backups.append((ffn, "w_up", ffn.w_up))
            backups.append((ffn, "w_down", ffn.w_down))
            ffn_q = (lambda w: fake_quant_lut_tensor_sc_mx(w, bits=3)) if mode == "w4_attn_lut3_ffn" else qfn
            ffn.w_gate = ffn_q(ffn.w_gate).astype(mx.float32)
            ffn.w_up = ffn_q(ffn.w_up).astype(mx.float32)
            ffn.w_down = ffn_q(ffn.w_down).astype(mx.float32)
            mx.eval(ffn.w_gate, ffn.w_up, ffn.w_down)

    res = evaluate_model_on_yardstick(model, val_seqs, val_teacher)

    # Restore exact weights
    for obj, attr, orig in backups:
        setattr(obj, attr, orig)
    mx.clear_cache()
    return res


def run_greedy_samples(model, tokenizer) -> None:
    """Print short greedy generations on 3 concrete prompts (code, math, prose) to sanity-check coherence."""
    import mlx.core as mx

    prompts = [
        ("code", "Write a concise Python function `merge_intervals(intervals)` that merges overlapping intervals and returns them sorted."),
        ("math", "A train travels 180 km at 60 km/h and then 120 km at 40 km/h. What is its average speed for the entire trip? Show brief steps."),
        ("prose", "Write a vivid two-sentence opening to a short story about a lighthouse keeper hearing a radio broadcast from the future."),
    ]
    print("\n[samples] Greedy 96-token generations:", flush=True)
    for tag, user_msg in prompts:
        msgs = [{"role": "user", "content": user_msg}]
        try:
            ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
        except Exception:
            ids = tokenizer.encode(user_msg)
        toks = list(ids)
        for _ in range(96):
            inp = mx.array([toks], dtype=mx.int32)
            logits = model(inp)[0, -1]
            nxt = int(mx.argmax(logits).item())
            toks.append(nxt)
            if nxt in (200006, 200002, getattr(tokenizer, "eos_token_id", -1)):
                break
        gen_text = tokenizer.decode(toks[len(ids) :])
        clean = gen_text.replace("\n", "\\n")
        print(f"  [{tag:5s}] {clean[:280]}", flush=True)


def save_dense_checkpoint(model, out_path: pathlib.Path, meta: dict[str, Any]) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    tensors = {}
    for k, v in tree_flatten(model.trainable_parameters()):
        # Save dense FFN weights in BF16 (half disk size, ~3 GB), small params in FP32
        if ".ffns." in k:
            tensors[k] = v.astype(mx.bfloat16)
        else:
            tensors[k] = v.astype(mx.float32)
    mx.eval(list(tensors.values()))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".tmp.safetensors"
    mx.save_safetensors(tmp, tensors)
    pathlib.Path(tmp).replace(out_path)
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b")
    ap.add_argument("--work-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/dense_ane")
    ap.add_argument("--mlx-model", type=pathlib.Path, default=default_mlx_model_dir())
    ap.add_argument("--ff-width", type=int, default=4608, help="Dense FFN intermediate width (multiple of 1152)")
    ap.add_argument("--loop-passes", type=int, default=3, help="Core loop passes (3=48v, 2=36v)")
    ap.add_argument("--no-softcap", action="store_true", help="Use plain SwiGLU instead of Inkling softcapped SwiGLU")
    ap.add_argument("--ridge-rel", type=float, default=1e-2, help="Relative ridge lambda for Stage 0")
    ap.add_argument("--init-only", action="store_true", help="Run Stage 0 Ridge init + Step-0 yardstick eval only")
    ap.add_argument("--corpus", choices=["track_b", "combined", "online_all"], default="track_b",
                    help="track_b=94K calib_seqs; combined=~750K cached; online_all=~1.4M online 128E teacher + hidden MSE")
    ap.add_argument("--hidden-weight", type=float, default=1.0,
                    help="Weight for per-visit normalized hidden-state MSE loss (online_all mode)")
    ap.add_argument("--hidden-stride", type=int, default=4,
                    help="Tap every Nth visit for hidden-state matching (4 = 12 taps across 48 visits)")
    ap.add_argument("--resume", type=pathlib.Path, default=None,
                    help="Optional safetensors checkpoint to resume dense FFNs/adapters from")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--attn-lr-scale", type=float, default=0.5)
    ap.add_argument("--ce-weight", type=float, default=0.10)
    ap.add_argument("--dense-rank", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--eval-quant", action="store_true", help="Evaluate ANE w4_pc & lut3_sc after training")
    ap.add_argument("--samples", action="store_true", help="Run 3 greedy text generation samples after training")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    use_softcap = not args.no_softcap
    args.work_dir.mkdir(parents=True, exist_ok=True)
    tag = f"dense_ff{args.ff_width}_p{args.loop_passes}_{'sc' if use_softcap else 'plain'}"
    init_path = args.work_dir / f"ridge_init_ff{args.ff_width}_{'sc' if use_softcap else 'plain'}.safetensors"

    calib_seqs, _ = load_ragged_npz(args.data_dir / "calib_seqs.npz")
    val_seqs, _ = load_ragged_npz(args.data_dir / "val_yardstick.npz")
    val_teacher = dict(np.load(args.data_dir / "val_teacher.npz", allow_pickle=False))

    # Stage 0: Ridge initialization (cached to disk!)
    if not init_path.exists():
        compute_ridge_dense_init(
            args.mlx_model,
            args.data_dir / "reap_stats.npz",
            calib_seqs,
            ff_width=args.ff_width,
            out_init_path=init_path,
            use_softcap=use_softcap,
            ridge_rel=args.ridge_rel,
        )
    else:
        print(f"[ridge] Reusing cached Stage-0 init: {init_path}", flush=True)

    # Prepare training corpus + teacher top-64 log-probs (or online 128E teacher)
    online_teacher = (args.corpus == "online_all")
    if args.corpus == "track_b":
        tc = np.load(args.data_dir / "calib_teacher_top64.npz", allow_pickle=False)
        tc_ids, tc_lp, tc_offs = tc["top_ids"], tc["top_logp"], tc["offsets"]
        train_items = []
        for si, seq in enumerate(calib_seqs):
            s0, s1 = int(tc_offs[si]), int(tc_offs[si + 1])
            T = min(len(seq) - 1, args.max_seq_len)
            if T < 32:
                continue
            train_items.append((seq[: T + 1], tc_ids[s0 : s0 + T], tc_lp[s0 : s0 + T]))
    elif args.corpus == "combined":
        comb_path = args.work_dir / "combined_teacher_top64.npz"
        if not comb_path.exists():
            d2_seqs = load_seqbin(REPO_ROOT / "training_data/neo_dflash2_v2/train.seqbin")
            all_seqs = list(calib_seqs) + d2_seqs
            print(f"[teacher] Building combined teacher cache over {len(all_seqs)} seqs...", flush=True)
            build_combined_teacher_cache(args.mlx_model, all_seqs, comb_path, top_k=64, max_seq_len=768)
        cd = np.load(comb_path, allow_pickle=False)
        flat_toks = cd["tokens"]
        seq_offs = cd["seq_offsets"]
        tc_ids, tc_lp, tc_offs = cd["top_ids"], cd["top_logp"], cd["offsets"]
        train_items = []
        for si in range(len(seq_offs) - 1):
            seq = flat_toks[seq_offs[si] : seq_offs[si + 1]]
            s0 = int(tc_offs[si])
            T = min(len(seq) - 1, args.max_seq_len)
            if T < 32:
                continue
            train_items.append((seq[: T + 1], tc_ids[s0 : s0 + T], tc_lp[s0 : s0 + T]))
    else:
        # online_all: combine calib_seqs + neo_dflash2_v2 + neo_dflash2_v3_k4 (~1.4M tokens!)
        all_raw = list(calib_seqs)
        for p_rel in ("training_data/neo_dflash2_v2/train.seqbin", "training_data/neo_dflash2_v3_k4/train.seqbin"):
            fp = REPO_ROOT / p_rel
            if fp.exists():
                all_raw.extend(load_seqbin(fp))
        train_items = []
        tot_train_toks = 0
        for seq in all_raw:
            T = min(len(seq) - 1, args.max_seq_len)
            if T < 32:
                continue
            train_items.append((seq[: T + 1], None, None))
            tot_train_toks += T
        print(f"[online] Loaded {len(train_items)} sequences ({tot_train_toks:,} tokens) for online teacher distillation", flush=True)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    import mlx_lm
    import omlx.patches.inkling2 as i2
    from omlx.patches.inkling2 import kernels as ik

    i2.apply_inkling2_patch()
    mx.random.seed(args.seed)
    random.seed(args.seed)

    def _diff_attn_res_mix(blocks, partial_n, query, scale):
        src = mx.stack([*blocks, partial_n], axis=-2)
        logits = (src @ query.T) * scale
        w = mx.softmax(logits, axis=-2, precise=True)
        return w.swapaxes(-1, -2) @ src

    ik.attn_res_mix = _diff_attn_res_mix
    ik._use_flash = lambda *a, **kw: False

    t0 = time.monotonic()
    model, tokenizer = mlx_lm.load(str(args.mlx_model))
    model, _ = convert_to_unrolled_dense_inkling(
        model,
        init_path,
        ff_width=args.ff_width,
        use_softcap=use_softcap,
        dense_attn_rank=args.dense_rank,
        use_checkpoint=not args.init_only,
        loop_passes=args.loop_passes,
    )
    if args.resume is not None and args.resume.exists():
        res_t = mx.load(str(args.resume))
        model.load_weights(list(res_t.items()), strict=False)
        mx.eval(model.parameters())
        print(f"[dense] Resumed weights from {args.resume}", flush=True)

    teacher_model = None
    tap_visits: list[int] = []
    if online_teacher and not args.init_only:
        tt0 = time.monotonic()
        teacher_model, _ = mlx_lm.load(str(args.mlx_model))
        for tl in teacher_model.layers:
            tl._pre_compiled = tl._pre
            tl._post_compiled = tl._post
        teacher_model.freeze()
        if args.hidden_weight > 0.0 and args.loop_passes == 3:
            # Capture evenly spaced visit inputs + final normed output (visit 48)
            tap_visits = list(range(args.hidden_stride, 48, args.hidden_stride)) + [48]
        print(
            f"[online] Loaded 128E teacher in {time.monotonic() - tt0:.2f}s | "
            f"hidden_weight={args.hidden_weight} | tap_visits={tap_visits}",
            flush=True,
        )

    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(
        f"[dense] Built {tag} in {time.monotonic() - t0:.2f}s | "
        f"Trainable={n_train/1e6:.1f}M | corpus={args.corpus} ({len(train_items)} seqs)",
        flush=True,
    )

    r0 = evaluate_model_on_yardstick(model, val_seqs, val_teacher)
    print(
        f"[dense] step   0 (Ridge init) | val KL={r0['kl']:.4f} | PPL={r0['ppl']:.3f} "
        f"(dPPL={r0['delta_ppl']:+.3f}) | Top1={r0['top1_agree']:.1f}% | "
        f"code={r0.get('kl_code',0):.4f} math={r0.get('kl_math',0):.4f} json={r0.get('kl_json',0):.4f} "
        f"prose={r0.get('kl_prose',0):.4f} docs={r0.get('kl_docs',0):.4f} tool={r0.get('kl_tool_trace',0):.4f}",
        flush=True,
    )
    if args.init_only:
        return 0

    best_kl = r0["kl"]
    out_ckpt = args.work_dir / f"{tag}_{args.corpus}.safetensors"
    warmup = max(8, args.steps // 10)

    def lr_for_step(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def loss_fn(m, inp_arr, tgt_arr, t_ids_arr, t_lp_arr, t_hids=None):
        if t_hids is not None and len(tap_visits) > 0:
            s_cap = {v: None for v in tap_visits}
            h_final = m.model(inp_arr, capture=s_cap)
            logits = m.logits_from_hidden(h_final)[0].astype(mx.float32)
        else:
            s_cap = None
            logits = m(inp_arr)[0].astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        logp = logits - lse
        s_lp = mx.take_along_axis(logp, t_ids_arr, axis=-1)
        t_p = mx.exp(t_lp_arr)
        kl = mx.mean(mx.sum(t_p * (t_lp_arr - s_lp), axis=-1))
        total = kl
        if args.ce_weight > 0.0:
            ce = mx.mean(-mx.take_along_axis(logp, tgt_arr[:, None], axis=-1).squeeze(-1))
            total = total + args.ce_weight * ce
        if s_cap is not None and t_hids is not None and args.hidden_weight > 0.0:
            # Scale-invariant normalized MSE across tapped visits (48x denser gradient signal!)
            h_loss = mx.array(0.0, dtype=mx.float32)
            for vi, v in enumerate(tap_visits):
                hs = s_cap[v][0].astype(mx.float32)
                ht = t_hids[vi]
                diff2 = mx.mean((hs - ht) ** 2, axis=-1)
                ref2 = mx.mean(ht * ht, axis=-1) + 1e-4
                h_loss = h_loss + mx.mean(diff2 / ref2)
            h_loss = h_loss / float(len(tap_visits))
            total = total + args.hidden_weight * h_loss
        return total

    value_and_grad = nn.value_and_grad(model, loss_fn)

    def scale_named_grads(grads, scale_inv: float, attn_scale: float):
        def _rec(node, path=""):
            if isinstance(node, dict):
                return {k: _rec(v, f"{path}.{k}" if path else k) for k, v in node.items()}
            if isinstance(node, list):
                return [_rec(v, f"{path}.{i}") for i, v in enumerate(node)]
            mult = scale_inv * (1.0 if ".ffns." in path else attn_scale)
            return node * mult

        return _rec(grads)

    order = list(range(len(train_items)))
    random.shuffle(order)
    cursor = 0
    history = [{"step": 0, "val": r0}]
    t_train = time.monotonic()

    for step in range(args.steps):
        cur_lr = lr_for_step(step)
        optimizer.learning_rate = cur_lr
        acc_grads = None
        step_loss = 0.0
        step_toks = 0

        for _ in range(args.grad_accum):
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0
            seq, tids, tlp = train_items[order[cursor]]
            cursor += 1
            inp_arr = mx.array(seq[:-1][None, :], dtype=mx.int32)
            tgt_arr = mx.array(seq[1:], dtype=mx.int32)
            t_hids = None
            if online_teacher:
                t_cap = {v: None for v in tap_visits} if tap_visits else None
                th = teacher_model.model(inp_arr, capture=t_cap)
                tlogits = teacher_model.logits_from_hidden(th)[0].astype(mx.float32)
                tlse = mx.logsumexp(tlogits, axis=-1, keepdims=True)
                tlogp = tlogits - tlse
                tids_arr = mx.stop_gradient(mx.argpartition(-tlogp, kth=63, axis=-1)[:, :64])
                tlp_arr = mx.stop_gradient(mx.take_along_axis(tlogp, tids_arr, axis=-1))
                if t_cap is not None:
                    t_hids = [mx.stop_gradient(t_cap[v][0].astype(mx.float32)) for v in tap_visits]
                    mx.eval(tids_arr, tlp_arr, *t_hids)
                else:
                    mx.eval(tids_arr, tlp_arr)
            else:
                tids_arr = mx.array(tids, dtype=mx.int32)
                tlp_arr = mx.array(tlp, dtype=mx.float32)

            loss, grads = value_and_grad(model, inp_arr, tgt_arr, tids_arr, tlp_arr, t_hids)
            mx.eval(loss, grads)
            step_loss += float(loss)
            step_toks += len(seq) - 1
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                mx.eval(acc_grads)

        acc_grads = scale_named_grads(acc_grads, 1.0 / args.grad_accum, args.attn_lr_scale)
        sq_norm = sum(float(mx.sum(g.astype(mx.float32) ** 2)) for _, g in tree_flatten(acc_grads))
        gnorm = math.sqrt(max(0.0, sq_norm))
        if gnorm > 1.0:
            clip = 1.0 / (gnorm + 1e-6)
            acc_grads = tree_map(lambda g: g * clip, acc_grads)

        optimizer.update(model, acc_grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        mx.clear_cache()

        avg_loss = step_loss / args.grad_accum
        if (step + 1) % 10 == 0 or step == 0 or (step + 1) == args.steps:
            elapsed = time.monotonic() - t_train
            print(
                f"  step {step + 1:4d}/{args.steps} | train_loss={avg_loss:.4f} | gnorm={gnorm:.2f} | "
                f"lr={cur_lr:.2e} | toks={step_toks} | peak={mx.get_peak_memory()/1e9:.1f}GB | {elapsed:.0f}s",
                flush=True,
            )

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            rv = evaluate_model_on_yardstick(model, val_seqs, val_teacher)
            mx.clear_cache()
            improved = rv["kl"] < best_kl
            if improved:
                best_kl = rv["kl"]
                save_dense_checkpoint(
                    model,
                    out_ckpt,
                    {
                        "tag": tag,
                        "corpus": args.corpus,
                        "ff_width": args.ff_width,
                        "loop_passes": args.loop_passes,
                        "use_softcap": use_softcap,
                        "step": step + 1,
                        "val_zero_shot": r0,
                        "val_best": rv,
                        "elapsed_sec": time.monotonic() - t_train,
                    },
                )
            mark = " *BEST*" if improved else ""
            print(
                f"[dense] step {step + 1:4d} EVAL    | val KL={rv['kl']:.4f} | PPL={rv['ppl']:.3f} "
                f"(dPPL={rv['delta_ppl']:+.3f}) | Top1={rv['top1_agree']:.1f}% | "
                f"code={rv.get('kl_code',0):.4f} math={rv.get('kl_math',0):.4f} json={rv.get('kl_json',0):.4f} "
                f"prose={rv.get('kl_prose',0):.4f} docs={rv.get('kl_docs',0):.4f} tool={rv.get('kl_tool_trace',0):.4f}{mark}",
                flush=True,
            )
            history.append({"step": step + 1, "val": rv})

    out_ckpt.with_name(out_ckpt.stem + "_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[dense] DONE in {(time.monotonic() - t_train)/60:.1f} min | Best val KL={best_kl:.4f} -> {out_ckpt}", flush=True)

    if args.eval_quant:
        for qmode in ("w4_pc", "w4_attn_lut3_ffn", "lut3_sc"):
            rq = evaluate_ane_quant(model, val_seqs, val_teacher, qmode)
            print(
                f"[quant:{qmode:16s}] val KL={rq['kl']:.4f} | PPL={rq['ppl']:.3f} "
                f"(dPPL={rq['delta_ppl']:+.3f}) | Top1={rq['top1_agree']:.1f}% | "
                f"code={rq.get('kl_code',0):.4f} math={rq.get('kl_math',0):.4f} json={rq.get('kl_json',0):.4f} "
                f"prose={rq.get('kl_prose',0):.4f}",
                flush=True,
            )

    if args.samples and tokenizer is not None:
        run_greedy_samples(model, tokenizer)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
