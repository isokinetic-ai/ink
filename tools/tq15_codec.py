#!/usr/bin/env python3
"""
Track B (Step B4) — Hadamard-Rotated Sub-2-Bit Trellis (`TQ1_5`, `TQ1_25`, `TQ1_75`),
FWHT-128, and Dense `q3_step4` (`Q3_G32` / `Q3_G64`) Codecs & MLX Simulators.

Key formats:
  - FWHT-128: exact orthogonal Walsh-Hadamard transform (block size 128, divides both
    2304 = 18*128 and 1152 = 9*128 cleanly). Self-inverse: H @ H.T == I.
  - TQ1_5 (1.625 bpw): FWHT-128 + L=9 or L=10 antipodal shift-register trellis
    (3 bits / 2 weights = 192 bits = 24 B + 2 B FP16 scale = 26 B / 128 weights).
    Uses circular (tail-biting) 192-bit stream -> 0 extra init-state bits and full SQNR!
  - TQ1_25 (1.375 bpw): FWHT-128 + L=10 antipodal trellis (5 bits / 4 weights = 20 B + 2 B = 22 B / 128).
  - TQ1_75 (1.875 bpw): FWHT-128 + L=10 antipodal trellis (7 bits / 4 weights = 28 B + 2 B = 30 B / 128).
  - Q2_LM (2.125 bpw): FWHT-128 + scalar 2-bit Lloyd-Max (32 B + 2 B = 34 B / 128).
  - Q3_G32 (4.0 bpw) / Q3_G64 (3.5 bpw): group-32 / group-64 3-bit affine dense weights
    matching `q3_step4` (512 B) and `q3_g64_step4` (448 B).
"""

from __future__ import annotations

import pathlib
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exact Orthogonal FWHT-128 (NumPy & MLX)
# ---------------------------------------------------------------------------

def hadamard_matrix(n: int = 128) -> np.ndarray:
    """Return normalized n x n Sylvester Hadamard matrix (H @ H.T == I, H == H.T)."""
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return (H * (1.0 / np.sqrt(float(n)))).astype(np.float32)


_H128_NP: np.ndarray | None = None


def fwht128_np(x: np.ndarray) -> np.ndarray:
    """Apply normalized FWHT-128 along the last dimension (must be divisible by 128)."""
    global _H128_NP
    if _H128_NP is None:
        _H128_NP = hadamard_matrix(128)
    orig_shape = x.shape
    assert orig_shape[-1] % 128 == 0, f"Last dim {orig_shape[-1]} not divisible by 128"
    xr = x.astype(np.float32).reshape(-1, 128)
    out = xr @ _H128_NP
    return out.reshape(orig_shape)


def fwht128_mx(x):
    """Apply normalized FWHT-128 along the last dimension in MLX."""
    import mlx.core as mx
    global _H128_NP
    if _H128_NP is None:
        _H128_NP = hadamard_matrix(128)
    H = mx.array(_H128_NP, dtype=mx.float32)
    orig_shape = x.shape
    xr = x.astype(mx.float32).reshape(-1, 128)
    out = (xr @ H).reshape(orig_shape)
    return out


# ---------------------------------------------------------------------------
# Dense Q4_1 / Q3_G32 / Q3_G64 Affine Quantization (Exact Match to Metal)
# ---------------------------------------------------------------------------

def fake_quant_affine_mx(w, bits: int = 3, group_size: int = 32, als_iters: int = 3):
    """Exact group-wise affine quantize -> dequantize matching q4_step4 / q3_step4 Metal kernels (with ALS)."""
    import mlx.core as mx
    orig_shape = w.shape
    wf = w.astype(mx.float32).reshape(-1, group_size)
    wmin = mx.min(wf, axis=-1, keepdims=True)
    wmax = mx.max(wf, axis=-1, keepdims=True)
    levels = float((1 << bits) - 1)
    d = (wmax - wmin) / levels
    m = wmin
    for _ in range(als_iters):
        inv_d = mx.where(d > 1e-12, 1.0 / d, 0.0)
        q = mx.clip(mx.round((wf - m) * inv_d), 0.0, levels)
        # Least-squares fit for (d, m): min sum (q*d + m - wf)^2
        n = float(group_size)
        sq = mx.sum(q, axis=-1, keepdims=True)
        sq2 = mx.sum(q * q, axis=-1, keepdims=True)
        sw = mx.sum(wf, axis=-1, keepdims=True)
        sqw = mx.sum(q * wf, axis=-1, keepdims=True)
        det = n * sq2 - sq * sq
        d_new = (n * sqw - sq * sw) / mx.where(det > 1e-8, det, 1.0)
        m_new = (sw - d_new * sq) / n
        d = mx.where((det > 1e-8) & (d_new > 0.0), d_new, d)
        m = mx.where((det > 1e-8) & (d_new > 0.0), m_new, m)
    d_h = d.astype(mx.float16).astype(mx.float32)
    m_h = m.astype(mx.float16).astype(mx.float32)
    inv_d = mx.where(d_h > 1e-12, 1.0 / d_h, 0.0)
    q = mx.clip(mx.round((wf - m_h) * inv_d), 0.0, levels)
    wq = (q * d_h + m_h).reshape(orig_shape)
    return wq.astype(w.dtype)


# ---------------------------------------------------------------------------
# FWHT-128 + Scalar 2-bit Lloyd-Max (2.125 bpw reference)
# ---------------------------------------------------------------------------

_LM2_LEVELS = np.array([-1.5104176, -0.45278004, 0.45278004, 1.5104176], dtype=np.float32)


def fake_quant_fwht_lm2_mx(w):
    """FWHT-128 + 2-bit Lloyd-Max with FP16 per-128 scale (2.125 bpw)."""
    import mlx.core as mx
    orig_shape = w.shape
    wr = fwht128_mx(w).reshape(-1, 128)
    sig = mx.sqrt(mx.mean(wr * wr, axis=-1, keepdims=True) + 1e-12)
    wn = wr / sig
    # Thresholds at -0.9816, 0.0, +0.9816
    lv = mx.array(_LM2_LEVELS, dtype=mx.float32)
    idx = (
        (wn >= -0.9815988).astype(mx.int32)
        + (wn >= 0.0).astype(mx.int32)
        + (wn >= 0.9815988).astype(mx.int32)
    )
    wh_u = lv[idx]
    # Optimal FP16 scale per 128 block
    alpha = (mx.sum(wr * wh_u, axis=-1, keepdims=True) / (mx.sum(wh_u * wh_u, axis=-1, keepdims=True) + 1e-12))
    alpha = alpha.astype(mx.float16).astype(mx.float32)
    wh = wh_u * alpha
    return fwht128_mx(wh.reshape(orig_shape)).astype(w.dtype)


# ---------------------------------------------------------------------------
# Ultra-Fast Metal GPU Seam-Centered Circular Trellis Encoders (`mx.fast.metal_kernel`)
# ---------------------------------------------------------------------------

_METAL_TQ15_KERNELS: dict[int, object] = {}


def _get_tq15_metal_kernel(L: int):
    """Compile and cache Metal GPU kernel for seam-centered circular TQ1_5 (L=9 or L=10, K=3, V=2)."""
    if L in _METAL_TQ15_KERNELS:
        return _METAL_TQ15_KERNELS[L]
    import mlx.core as mx
    assert L in (9, 10), f"Unsupported TQ1_5 L={L}"
    S_BITS = L - 3
    N_STATES = 1 << S_BITS
    HALF_LUT = 1 << (L - 1)
    SHIFT_HI = S_BITS - 3

    source = f"""
    constexpr uint S_BITS   = {S_BITS}u;
    constexpr uint N_STATES = {N_STATES}u;
    constexpr uint HALF_LUT = {HALF_LUT}u;
    constexpr uint SHIFT_HI = {SHIFT_HI}u;

    uint blk = threadgroup_position_in_grid.x;
    uint s   = thread_position_in_threadgroup.x; // 0 .. N_STATES-1

    threadgroup float x_raw[128];
    threadgroup float x_n[128];
    threadgroup float wh[128];
    threadgroup float cost_a[N_STATES];
    threadgroup float cost_b[N_STATES];
    threadgroup uchar back[64 * N_STATES];
    threadgroup float red[128];
    threadgroup uint  s_seam_tg;
    threadgroup float alpha_tg;

    // 1. Load 128 rotated weights & compute RMS sigma
    const device float* xb = x_in + blk * 128u;
    float ss = 0.0f;
    for (uint i = s; i < 128u; i += N_STATES) {{
        float v = xb[i];
        x_raw[i] = v;
        ss += v * v;
    }}
    red[s] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = N_STATES >> 1; stride > 0u; stride >>= 1) {{
        if (s < stride) red[s] += red[s + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float inv_sig = rsqrt(red[0] * (1.0f / 128.0f) + 1e-12f);
    for (uint i = s; i < 128u; i += N_STATES) {{
        x_n[i] = x_raw[i] * inv_sig;
    }}

    // 2. Cache the 4 positive LUT pairs for this state `s` in registers!
    float2 val[4];
    for (uint hi = 0u; hi < 4u; ++hi) {{
        uint idx = (hi << S_BITS) | s;
        val[hi] = float2(lut_base[idx * 2u], lut_base[idx * 2u + 1u]);
    }}

    // 3. Pass 1: 32 unconstrained steps centered on seam 63->0 (t = 48..63, 0..15)
    cost_a[s] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < 32u; ++step) {{
        uint t_orig = (48u + step) & 63u;
        float x0 = x_n[t_orig * 2u];
        float x1 = x_n[t_orig * 2u + 1u];
        threadgroup float* c_prev = (step & 1u) ? cost_b : cost_a;
        threadgroup float* c_cur  = (step & 1u) ? cost_a : cost_b;

        float best = 1e30f;
        uchar best_hi = 0u;
        uint s_shr = s >> 3u;
        for (uint hi = 0u; hi < 8u; ++hi) {{
            uint ps = (hi << SHIFT_HI) | s_shr;
            float2 v = (hi < 4u) ? val[hi] : -val[hi - 4u];
            float d0 = x0 - v.x;
            float d1 = x1 - v.y;
            float c = c_prev[ps] + d0 * d0 + d1 * d1;
            if (c < best) {{
                best = c;
                best_hi = (uchar)hi;
            }}
        }}
        c_cur[s] = best;
        back[step * N_STATES + s] = best_hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (s == 0u) {{
        // step 31 wrote into cost_b (since 31 is odd -> wait: step 0 wrote cost_b, step 1 wrote cost_a, ..., step 31 wrote cost_a!)
        uint cur = 0u;
        float bv = cost_a[0];
        for (uint k = 1u; k < N_STATES; ++k) {{
            if (cost_a[k] < bv) {{ bv = cost_a[k]; cur = k; }}
        }}
        // Backtrack 16 steps (step=31 down to 16) to reach state entering step=16 (t_orig=0)
        for (int step = 31; step >= 16; --step) {{
            uint hi = (uint)back[uint(step) * N_STATES + cur];
            cur = (hi << SHIFT_HI) | (cur >> 3u);
        }}
        s_seam_tg = cur;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s_seam = s_seam_tg;

    // 4. Pass 2: exact circular Viterbi (start == end == s_seam) over t = 0..63
    cost_a[s] = (s == s_seam) ? 0.0f : 1e20f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < 64u; ++t) {{
        float x0 = x_n[t * 2u];
        float x1 = x_n[t * 2u + 1u];
        threadgroup float* c_prev = (t & 1u) ? cost_b : cost_a;
        threadgroup float* c_cur  = (t & 1u) ? cost_a : cost_b;

        float best = 1e30f;
        uchar best_hi = 0u;
        uint s_shr = s >> 3u;
        for (uint hi = 0u; hi < 8u; ++hi) {{
            uint ps = (hi << SHIFT_HI) | s_shr;
            float2 v = (hi < 4u) ? val[hi] : -val[hi - 4u];
            float d0 = x0 - v.x;
            float d1 = x1 - v.y;
            float c = c_prev[ps] + d0 * d0 + d1 * d1;
            if (c < best) {{
                best = c;
                best_hi = (uchar)hi;
            }}
        }}
        c_cur[s] = best;
        back[t * N_STATES + s] = best_hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // 5. Backtrack circular path, pack 6 x uint32 bits, and materialize unscaled wh[128]
    if (s == 0u) {{
        uint cur = s_seam;
        uint bwords[6] = {{0u, 0u, 0u, 0u, 0u, 0u}};
        for (int t = 63; t >= 0; --t) {{
            uint hi = (uint)back[uint(t) * N_STATES + cur];
            uint idx = (hi << S_BITS) | cur;
            uint bcode = cur & 7u;
            uint bit_pos = 189u - 3u * uint(t);
            uint w_idx = bit_pos >> 5u;
            uint sh = bit_pos & 31u;
            bwords[w_idx] |= (bcode << sh);
            if (sh > 29u) {{
                bwords[w_idx + 1u] |= (bcode >> (32u - sh));
            }}
            bool neg = (idx >= HALF_LUT);
            uint bidx = neg ? (idx - HALF_LUT) : idx;
            float sgn = neg ? -1.0f : 1.0f;
            wh[uint(t) * 2u]      = sgn * lut_base[bidx * 2u];
            wh[uint(t) * 2u + 1u] = sgn * lut_base[bidx * 2u + 1u];
            cur = (hi << SHIFT_HI) | (cur >> 3u);
        }}
        device uint* bo = out_bits + blk * 6u;
        for (uint k = 0u; k < 6u; ++k) bo[k] = bwords[k];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Compute exact optimal FP16 scale alpha and write out_q & out_scale
    float num = 0.0f, den = 0.0f;
    for (uint i = s; i < 128u; i += N_STATES) {{
        num += x_raw[i] * wh[i];
        den += wh[i] * wh[i];
    }}
    red[s] = num;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = N_STATES >> 1; stride > 0u; stride >>= 1) {{
        if (s < stride) red[s] += red[s + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float tot_num = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    red[s] = den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = N_STATES >> 1; stride > 0u; stride >>= 1) {{
        if (s < stride) red[s] += red[s + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float tot_den = red[0];
    if (s == 0u) {{
        half ah = half(tot_num / (tot_den + 1e-12f));
        out_scales[blk] = ah;
        alpha_tg = float(ah);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = alpha_tg;
    device float* qo = out_q + blk * 128u;
    for (uint i = s; i < 128u; i += N_STATES) {{
        qo[i] = wh[i] * a;
    }}
    """
    kern = mx.fast.metal_kernel(
        name=f"tq15_encode_L{L}",
        input_names=["x_in", "lut_base"],
        output_names=["out_q", "out_scales", "out_bits"],
        source=source,
    )
    _METAL_TQ15_KERNELS[L] = kern
    return kern


_METAL_TQ125_KERNEL = None


def _get_tq125_metal_kernel():
    """Compile and cache Metal GPU kernel for seam-centered circular TQ1_25 (L=10, K=5, V=4, 32 states)."""
    global _METAL_TQ125_KERNEL
    if _METAL_TQ125_KERNEL is not None:
        return _METAL_TQ125_KERNEL
    import mlx.core as mx
    source = """
    constexpr uint N_STATES = 32u;
    constexpr uint HALF_LUT = 512u;
    uint blk = threadgroup_position_in_grid.x;
    uint s   = thread_position_in_threadgroup.x; // 0..31

    threadgroup float x_raw[128];
    threadgroup float x_n[128];
    threadgroup float wh[128];
    threadgroup float cost_a[32];
    threadgroup float cost_b[32];
    threadgroup uchar back[32 * 32];
    threadgroup float red[32];
    threadgroup uint  s_seam_tg;
    threadgroup float alpha_tg;

    const device float* xb = x_in + blk * 128u;
    float ss = 0.0f;
    for (uint i = s; i < 128u; i += 32u) {
        float v = xb[i];
        x_raw[i] = v;
        ss += v * v;
    }
    red[s] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 16u; stride > 0u; stride >>= 1) {
        if (s < stride) red[s] += red[s + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sig = rsqrt(red[0] * (1.0f / 128.0f) + 1e-12f);
    for (uint i = s; i < 128u; i += 32u) x_n[i] = x_raw[i] * inv_sig;

    // Pass 1: 16 steps across seam 31->0 (t = 24..31, 0..7)
    cost_a[s] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 0u; step < 16u; ++step) {
        uint t_orig = (24u + step) & 31u;
        float4 xv = float4(x_n[t_orig*4u], x_n[t_orig*4u+1u], x_n[t_orig*4u+2u], x_n[t_orig*4u+3u]);
        threadgroup float* c_prev = (step & 1u) ? cost_b : cost_a;
        threadgroup float* c_cur  = (step & 1u) ? cost_a : cost_b;
        float best = 1e30f;
        uchar best_hi = 0u;
        for (uint hi = 0u; hi < 32u; ++hi) {
            uint idx = (hi << 5u) | s;
            bool neg = (idx >= HALF_LUT);
            uint bidx = neg ? (idx - HALF_LUT) : idx;
            float4 lv = float4(lut_base[bidx*4u], lut_base[bidx*4u+1u], lut_base[bidx*4u+2u], lut_base[bidx*4u+3u]);
            if (neg) lv = -lv;
            float4 d = xv - lv;
            float c = c_prev[hi] + dot(d, d);
            if (c < best) { best = c; best_hi = (uchar)hi; }
        }
        c_cur[s] = best;
        back[step * 32u + s] = best_hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (s == 0u) {
        uint cur = 0u;
        float bv = cost_a[0];
        for (uint k = 1u; k < 32u; ++k) if (cost_a[k] < bv) { bv = cost_a[k]; cur = k; }
        for (int step = 15; step >= 8; --step) cur = (uint)back[uint(step) * 32u + cur];
        s_seam_tg = cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s_seam = s_seam_tg;

    // Pass 2: circular over t = 0..31
    cost_a[s] = (s == s_seam) ? 0.0f : 1e20f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0u; t < 32u; ++t) {
        float4 xv = float4(x_n[t*4u], x_n[t*4u+1u], x_n[t*4u+2u], x_n[t*4u+3u]);
        threadgroup float* c_prev = (t & 1u) ? cost_b : cost_a;
        threadgroup float* c_cur  = (t & 1u) ? cost_a : cost_b;
        float best = 1e30f;
        uchar best_hi = 0u;
        for (uint hi = 0u; hi < 32u; ++hi) {
            uint idx = (hi << 5u) | s;
            bool neg = (idx >= HALF_LUT);
            uint bidx = neg ? (idx - HALF_LUT) : idx;
            float4 lv = float4(lut_base[bidx*4u], lut_base[bidx*4u+1u], lut_base[bidx*4u+2u], lut_base[bidx*4u+3u]);
            if (neg) lv = -lv;
            float4 d = xv - lv;
            float c = c_prev[hi] + dot(d, d);
            if (c < best) { best = c; best_hi = (uchar)hi; }
        }
        c_cur[s] = best;
        back[t * 32u + s] = best_hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (s == 0u) {
        uint cur = s_seam;
        for (int t = 31; t >= 0; --t) {
            uint hi = (uint)back[uint(t) * 32u + cur];
            uint idx = (hi << 5u) | cur;
            bool neg = (idx >= HALF_LUT);
            uint bidx = neg ? (idx - HALF_LUT) : idx;
            float sgn = neg ? -1.0f : 1.0f;
            for (uint k = 0u; k < 4u; ++k) wh[uint(t)*4u + k] = sgn * lut_base[bidx*4u + k];
            cur = hi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float num = 0.0f, den = 0.0f;
    for (uint i = s; i < 128u; i += 32u) { num += x_raw[i] * wh[i]; den += wh[i] * wh[i]; }
    red[s] = num; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 16u; stride > 0u; stride >>= 1) { if (s < stride) red[s] += red[s+stride]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float tot_num = red[0]; threadgroup_barrier(mem_flags::mem_threadgroup);
    red[s] = den; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 16u; stride > 0u; stride >>= 1) { if (s < stride) red[s] += red[s+stride]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    if (s == 0u) { half ah = half(tot_num / (red[0] + 1e-12f)); out_scales[blk] = ah; alpha_tg = float(ah); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = alpha_tg;
    device float* qo = out_q + blk * 128u;
    for (uint i = s; i < 128u; i += 32u) qo[i] = wh[i] * a;
    """
    _METAL_TQ125_KERNEL = mx.fast.metal_kernel(
        name="tq125_encode_L10",
        input_names=["x_in", "lut_base"],
        output_names=["out_q", "out_scales"],
        source=source,
    )
    return _METAL_TQ125_KERNEL


# ---------------------------------------------------------------------------
# Antipodal Shift-Register Trellis Codec (TQ1_5 / TQ1_25 / TQ1_75)
# ---------------------------------------------------------------------------

class TrellisCodec:
    """Antipodal shift-register trellis quantizer with block size 128 and FP16 LUT & scale.

    Parameters:
      L         : window size in bits (e.g. 9 or 10). LUT has 2^(L-1) FP16 vectors of length V;
                  MSB flips the sign so full 2^L table is antipodal with half the LUT size.
      K_bits    : bits shifted in per step (3 for 1.50 bpw, 5 for 1.25 bpw, 7 for 1.75 bpw).
      V_weights : weights emitted per step (2 for 1.50 bpw, 4 for 1.25/1.75 bpw).
      circular  : if True, uses tail-biting (circular 192-bit stream, 0 extra init bits).
    """

    def __init__(self, L: int = 9, K_bits: int = 3, V_weights: int = 2, base_lut: np.ndarray | None = None):
        self.L = L
        self.K_bits = K_bits
        self.V_weights = V_weights
        self.S_bits = L - K_bits
        self.n_states = 1 << self.S_bits
        self.n_trans = 1 << K_bits
        self.half_lut = 1 << (L - 1)
        self.T_steps = 128 // V_weights
        assert 128 % V_weights == 0

        # Precompute predecessor tables: idx = (s << K_bits) | b, ns = idx & (n_states - 1)
        preds_s = [[] for _ in range(self.n_states)]
        preds_b = [[] for _ in range(self.n_states)]
        for s in range(self.n_states):
            for b in range(self.n_trans):
                idx = (s << K_bits) | b
                ns = idx & (self.n_states - 1)
                preds_s[ns].append(s)
                preds_b[ns].append(b)
        self.pred_s = np.array(preds_s, dtype=np.int32)
        self.pred_b = np.array(preds_b, dtype=np.int32)
        self.pred_idx = (self.pred_s << K_bits) | self.pred_b

        if base_lut is not None:
            self.base_lut = np.ascontiguousarray(base_lut, dtype=np.float16)
        else:
            rng = np.random.default_rng(202600 + L * 100 + K_bits * 10 + V_weights)
            b = rng.standard_normal((self.half_lut, V_weights)).astype(np.float32)
            b /= np.std(b)
            self.base_lut = b.astype(np.float16)

    @property
    def full_lut_f32(self) -> np.ndarray:
        b = self.base_lut.astype(np.float32)
        return np.concatenate([b, -b], axis=0)

    def train_gaussian_lut(self, n_iters: int = 30, batch_blocks: int = 4096, seed: int = 1234) -> float:
        """Train canonical FP16 antipodal LUT on i.i.d. N(0, 1) blocks using MLX GPU Viterbi."""
        import mlx.core as mx
        mx.random.seed(seed)
        for it in range(n_iters):
            Xtr = mx.random.normal((batch_blocks, 128), dtype=mx.float32)
            idxs = self.viterbi_indices_mx(Xtr, tail_bite_passes=1)
            xp = np.array(Xtr, dtype=np.float32).reshape(batch_blocks, self.T_steps, self.V_weights)
            is_neg = idxs >= self.half_lut
            bidx = np.where(is_neg, idxs - self.half_lut, idxs)
            sgn = np.where(is_neg, -1.0, 1.0)[..., None]
            sums = np.zeros((self.half_lut, self.V_weights), dtype=np.float64)
            cnts = np.zeros(self.half_lut, dtype=np.int64)
            np.add.at(sums, bidx.reshape(-1), (xp * sgn).reshape(-1, self.V_weights))
            np.add.at(cnts, bidx.reshape(-1), 1)
            b_cur = self.base_lut.astype(np.float32)
            m = cnts > 0
            b_cur[m] = (sums[m] / cnts[m, None]).astype(np.float32)
            self.base_lut = b_cur.astype(np.float16)

        # Evaluate final SQNR on fresh Gaussian blocks
        Xte = mx.random.normal((2048, 128), dtype=mx.float32)
        Xh = self.quantize_dequantize_blocks_mx(Xte, tail_bite_passes=2)
        x_np = np.array(Xte, dtype=np.float32)
        xh_np = np.array(Xh, dtype=np.float32)
        return float(10.0 * np.log10(np.mean(x_np ** 2) / np.mean((x_np - xh_np) ** 2)))

    def viterbi_indices_mx(self, x_norm_mx, tail_bite_passes: int = 2, chunk_blocks: int = 4096) -> np.ndarray:
        """GPU-accelerated Viterbi encoder returning [B, T_steps] transition indices in 0..2^L-1.

        For `tail_bite_passes == 2`:
          Pass 1 starts unconstrained -> finds optimal end state `s_end`.
          Pass 2 starts fixed at `s_end` -> guarantees exact circular (tail-biting) validity
          with 0 extra initial-state bits!
        """
        import mlx.core as mx

        B_total = int(x_norm_mx.shape[0])
        ps_mx = mx.array(self.pred_s, dtype=mx.int32)
        pi_mx = mx.array(self.pred_idx, dtype=mx.int32)
        lut_mx = mx.array(self.full_lut_f32, dtype=mx.float32)
        pred_val_mx = lut_mx[pi_mx]  # [n_states, deg, V]

        ps_np = self.pred_s
        pi_np = self.pred_idx
        out_all = np.empty((B_total, self.T_steps), dtype=np.int32)

        for b0 in range(0, B_total, chunk_blocks):
            b1 = min(B_total, b0 + chunk_blocks)
            B = b1 - b0
            xp = x_norm_mx[b0:b1].reshape(B, self.T_steps, self.V_weights)

            # Pass 1: unconstrained start to find best circular anchor state
            cost = mx.zeros((B, self.n_states), dtype=mx.float32)
            back_j = []
            for t in range(self.T_steps):
                diff = xp[:, t, None, None, :] - pred_val_mx[None, :, :, :]
                err = mx.sum(diff * diff, axis=-1)
                tot = cost[:, ps_mx] + err
                bj = mx.argmin(tot, axis=-1).astype(mx.uint8)
                cost = mx.min(tot, axis=-1)
                if tail_bite_passes == 1:
                    back_j.append(bj)

            if tail_bite_passes >= 2:
                # Best end state from pass 1 becomes both start AND end state for pass 2!
                anchor = mx.argmin(cost, axis=-1)  # [B]
                ar_mx = mx.arange(self.n_states)[None, :]
                cost = mx.where(ar_mx == anchor[:, None], 0.0, 1e9).astype(mx.float32)
                back_j = []
                for t in range(self.T_steps):
                    diff = xp[:, t, None, None, :] - pred_val_mx[None, :, :, :]
                    err = mx.sum(diff * diff, axis=-1)
                    tot = cost[:, ps_mx] + err
                    bj = mx.argmin(tot, axis=-1).astype(mx.uint8)
                    cost = mx.min(tot, axis=-1)
                    back_j.append(bj)
                mx.eval(anchor, *back_j)
                cur = np.array(anchor, dtype=np.int32)
            else:
                mx.eval(cost, *back_j)
                cur = np.array(mx.argmin(cost, axis=-1), dtype=np.int32)

            bj_np = np.stack([np.array(x) for x in back_j], axis=1)  # [B, T_steps, n_states]
            ar = np.arange(B)
            idxs = np.empty((B, self.T_steps), dtype=np.int32)
            for t in range(self.T_steps - 1, -1, -1):
                j = bj_np[ar, t, cur]
                idxs[:, t] = pi_np[cur, j]
                cur = ps_np[cur, j]
            out_all[b0:b1] = idxs

        return out_all

    def pack_blocks_tq15(self, w_rot_blocks_np: np.ndarray, idxs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pack circular TQ1_5 (K_bits=3, V=2, 64 steps -> 192 bits = 6 uint32) + FP16 scale.

        Bit layout: step t's 3-bit transition `b_t = idxs[:, t] & 7` is placed at bits `[3*t .. 3*t + 2]`
        of the 192-bit little-endian stream `bits[0..5]`.
        Because the trellis is circular (tail-biting), the L-bit index at step `t` is EXACTLY
        the L bits ending at bit `3*t + 2`, wrapping modulo 192:
          `bit_start = (3 * t + 3 - L) mod 192`!
        """
        assert self.K_bits == 3 and self.V_weights == 2
        B = w_rot_blocks_np.shape[0]
        lut = self.full_lut_f32
        wh_u = lut[idxs].reshape(B, 128)
        alpha = (
            np.sum(w_rot_blocks_np * wh_u, axis=1)
            / (np.sum(wh_u * wh_u, axis=1) + 1e-12)
        ).astype(np.float16)

        # Pack 64 x 3-bit transitions into 6 x uint32 (LSB-first: bit 3*t is LSB of step t's 3-bit code)
        # Note: in idx = (s << 3) | b, the 3 bits shifted in are MSB-first in the shift register:
        # so to make shift-register reading a single right-shift on a little-endian word, we place
        # step t's 3 bits in big-endian bit order inside the 192-bit stream?
        # Even simpler: place step t's 3 bits at bit offset `3*t` with reversed order, OR:
        # Let's define the canonical stream cleanly:
        #   In 192-bit integer `S` (stored as 6 uint32s `u[0..5]`):
        #   step 0 occupies bits 191..189 (highest), step 1 bits 188..186, ..., step 63 bits 2..0!
        #   OR little-endian: step t's `b_t` is placed at `[3*t .. 3*t+2]`, and step t reads the
        #   previous transitions `(b_{t-2}, b_{t-1}, b_t)` where `b_t` is the LOWEST 3 bits!
        #   Wait: if `b_t` is at `[3*t .. 3*t+2]` (higher bit position than `b_{t-1}`), then
        #   extracting bits `[3*t+2 .. 3*t+3-L]` puts `b_t` in the HIGH bits instead of LOW bits!
        #   Instead, if we store step `t` at bit offset `189 - 3*t` (so `t=0` is at MSB 189..191 and
        #   `t=63` is at LSB 0..2), then `(b_{t-2} << 6) | (b_{t-1} << 3) | b_t` is LITERALLY a single
        #   contiguous L-bit slice starting at bit `189 - 3*t`!!
        #   Check: for t=2 (L=9): bits `(189-6) .. (189-6+8) = 183..191` = `[b_0 (189..191) | b_1 (186..188) | b_2 (183..185)]`!
        #   Right-shifting by `189 - 3*t` and masking `0x1FF` gives `(b_0 << 6) | (b_1 << 3) | b_2` == EXACT `idx[t]`!!
        b_codes = (idxs & 7).astype(np.uint64)  # [B, 64]
        bits = np.zeros((B, 6), dtype=np.uint32)
        for t in range(64):
            bit_pos = 189 - 3 * t  # 189 down to 0
            w_idx = bit_pos >> 5
            sh = bit_pos & 31
            val = b_codes[:, t]
            bits[:, w_idx] |= ((val << sh) & 0xFFFFFFFF).astype(np.uint32)
            if sh > 29:
                bits[:, w_idx + 1] |= ((val >> (32 - sh)) & 0xFFFFFFFF).astype(np.uint32)
        return alpha, bits

    def unpack_blocks_tq15(self, scales: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """Exact bit-for-bit reference decoder matching the Metal GPU kernel!"""
        B = scales.shape[0]
        mask = (1 << self.L) - 1
        lut = self.full_lut_f32
        out = np.empty((B, 64, 2), dtype=np.float32)
        for t in range(64):
            bit_pos = 189 - 3 * t  # lowest bit of L-bit window
            # Extract L bits starting at bit_pos, wrapping modulo 192
            w0 = bit_pos >> 5
            sh = bit_pos & 31
            lo = bits[:, w0].astype(np.uint64) >> sh
            rem = 32 - sh
            if rem < self.L:
                w1 = (w0 + 1) % 6
                hi = bits[:, w1].astype(np.uint64) << rem
                idx = ((lo | hi) & mask).astype(np.int32)
            else:
                idx = (lo & mask).astype(np.int32)
            out[:, t, :] = lut[idx]
        return out.reshape(B, 128) * scales.astype(np.float32)[:, None]

    def encode_tq15_blocks_mx(self, w_rot_blocks_mx):
        """Metal GPU seam-centered circular TQ1_5 encoder returning `(out_q, out_scales, out_bits)`.

        Exact bit-for-bit match with `unpack_blocks_tq15(scales, bits)`!
        """
        import mlx.core as mx
        assert self.K_bits == 3 and self.V_weights == 2 and self.L in (9, 10)
        kern = _get_tq15_metal_kernel(self.L)
        B = int(w_rot_blocks_mx.shape[0])
        x_in = mx.contiguous(w_rot_blocks_mx.astype(mx.float32))
        lut_in = mx.contiguous(mx.array(self.base_lut.astype(np.float32)))
        n_threads = self.n_states
        out_q, out_scales, out_bits = kern(
            inputs=[x_in, lut_in],
            grid=(B * n_threads, 1, 1),
            threadgroup=(n_threads, 1, 1),
            output_shapes=[(B, 128), (B,), (B, 6)],
            output_dtypes=[mx.float32, mx.float16, mx.uint32],
        )
        return out_q, out_scales, out_bits

    def quantize_dequantize_blocks_mx(self, w_rot_blocks_mx, tail_bite_passes: int = 2):
        """Quantize & dequantize [B, 128] rotated blocks (exact FP16 LUT & FP16 scale)."""
        import mlx.core as mx
        if tail_bite_passes >= 2 and self.K_bits == 3 and self.V_weights == 2 and self.L in (9, 10):
            out_q, _, _ = self.encode_tq15_blocks_mx(w_rot_blocks_mx)
            return out_q
        if tail_bite_passes >= 2 and self.K_bits == 5 and self.V_weights == 4 and self.L == 10:
            kern = _get_tq125_metal_kernel()
            B = int(w_rot_blocks_mx.shape[0])
            x_in = mx.contiguous(w_rot_blocks_mx.astype(mx.float32))
            lut_in = mx.contiguous(mx.array(self.base_lut.astype(np.float32)))
            out_q, _ = kern(
                inputs=[x_in, lut_in],
                grid=(B * 32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(B, 128), (B,)],
                output_dtypes=[mx.float32, mx.float16],
            )
            return out_q
        B = int(w_rot_blocks_mx.shape[0])
        sig = mx.sqrt(mx.mean(w_rot_blocks_mx * w_rot_blocks_mx, axis=-1, keepdims=True) + 1e-12)
        wn = w_rot_blocks_mx / sig
        idxs = self.viterbi_indices_mx(wn, tail_bite_passes=tail_bite_passes)
        lut_mx = mx.array(self.full_lut_f32, dtype=mx.float32)
        wh_u = lut_mx[mx.array(idxs, dtype=mx.int32)].reshape(B, 128)
        alpha = (
            mx.sum(w_rot_blocks_mx * wh_u, axis=-1, keepdims=True)
            / (mx.sum(wh_u * wh_u, axis=-1, keepdims=True) + 1e-12)
        ).astype(mx.float16).astype(mx.float32)
        return wh_u * alpha

    def fake_quant_matrix_mx(self, w_mx, tail_bite_passes: int = 2):
        """Apply FWHT-128 -> Trellis quant/dequant -> inverse FWHT-128 on any [..., K] matrix."""
        orig_shape = w_mx.shape
        wr = fwht128_mx(w_mx).reshape(-1, 128)
        wh = self.quantize_dequantize_blocks_mx(wr, tail_bite_passes=tail_bite_passes)
        return fwht128_mx(wh.reshape(orig_shape)).astype(w_mx.dtype)

    def save_lut(self, path: pathlib.Path) -> None:
        np.savez(
            path,
            L=np.array([self.L], dtype=np.int32),
            K_bits=np.array([self.K_bits], dtype=np.int32),
            V_weights=np.array([self.V_weights], dtype=np.int32),
            base_lut=self.base_lut,
        )

    @classmethod
    def load_lut(cls, path: pathlib.Path) -> "TrellisCodec":
        d = np.load(path)
        return cls(
            L=int(d["L"][0]),
            K_bits=int(d["K_bits"][0]),
            V_weights=int(d["V_weights"][0]),
            base_lut=d["base_lut"],
        )


def verify_tq15_bitexact():
    """Unit test proving circular pack_blocks_tq15 -> unpack_blocks_tq15 is bit-exact!"""
    import mlx.core as mx
    codec = TrellisCodec(L=9, K_bits=3, V_weights=2)
    sqnr = codec.train_gaussian_lut(n_iters=10, batch_blocks=1024)
    rng = np.random.default_rng(99)
    W = rng.standard_normal((128, 128)).astype(np.float32)
    W_rot = fwht128_np(W)
    sig = np.sqrt(np.mean(W_rot ** 2, axis=1, keepdims=True) + 1e-12)
    idxs = codec.viterbi_indices_mx(mx.array(W_rot / sig), tail_bite_passes=2)
    scales, bits = codec.pack_blocks_tq15(W_rot, idxs)
    W_dec = codec.unpack_blocks_tq15(scales, bits)
    # Direct reconstruction from idxs
    W_ref = codec.full_lut_f32[idxs].reshape(128, 128) * scales.astype(np.float32)[:, None]
    max_diff = float(np.max(np.abs(W_dec - W_ref)))
    assert max_diff == 0.0, f"Bit-pack mismatch: max_diff={max_diff}"
    print(f"[tq15_codec] Bit-exact circular pack/unpack verified (max_diff={max_diff:.1f}, SQNR={sqnr:.2f} dB)")


if __name__ == "__main__":
    verify_tq15_bitexact()
