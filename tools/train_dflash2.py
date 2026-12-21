#!/usr/bin/env python3
"""
Quant-Aware DFlash 2 Fine-Tuning Pipeline (Apple Silicon MLX).

Fine-tunes a DFlash 2 drafter GGUF directly on hidden-state taps extracted from a
quantized Inkling-2-Mini target model (`ink-tool taps MODEL.gguf --in seqs.bin --out taps.bin`)
and exports a drop-in Q8_0 GGUF ready for `ink` / `ink-server` / `ink-tool pack --dense q4|q6|q8`.

Features:
  - Exact DFlash 2 math matching ink's Metal kernels (verified via --verify-parity)
  - Compound DFlash 2 loss: decay-weighted unary CE + top-16 candidate path selector CE
  - Optional Q4 group-32 affine straight-through QAT (`--qat q4`) matched to `INKD0001 --dense q4`
  - Fast dense-backbone tuning (keeps sparse 200K-vocab selector codebooks frozen by default,
    or tunes them at a scaled LR with `--selector-lr-scale`)
  - Exact simulated acceptance-length evaluation (`tok/pass`) on held-out validation sequences
"""

import argparse
import json
import math
import os
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

VOCAB_REAL = 200058
H = 2304
FF = 6912
N_LAYERS = 5
N_Q_HEADS = 32
N_KV_HEADS = 8
HEAD_DIM = 128
DBLOCK = 8
MASK_TOK = 200056
CONV_GROUPS = 144
CONV_GROUP_SIZE = 16
SEL_RANK = 256
SEL_TOPK = 16
ROPE_THETA = 10000.0
SOFTCAP = 30.0
RMS_EPS = 1e-6


# ------------------------------------------------------------------ GGUF I/O (F32, Q8_0, Q6_K, Q4_K)

def _gguf_read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _gguf_skip_val(f, t: int):
    if t in (0, 1, 7):
        f.seek(1, 1)
    elif t in (2, 3):
        f.seek(2, 1)
    elif t in (4, 5, 6):
        f.seek(4, 1)
    elif t == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif t in (10, 11, 12):
        f.seek(8, 1)
    elif t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et == 8:
            for _ in range(cnt):
                f.seek(struct.unpack("<Q", f.read(8))[0], 1)
        else:
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
            f.seek(cnt * sz, 1)


def parse_gguf_header(path: str) -> Tuple[int, Dict[str, Tuple[Tuple[int, ...], int, int]]]:
    """Returns (data_off, {name: (dims_ggml_order, ttype, rel_offset)})."""
    with open(path, "rb") as f:
        magic, ver, n_t, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"{path}: not a GGUF file"
        align = 32
        for _ in range(n_kv):
            k = _gguf_read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and t == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                _gguf_skip_val(f, t)
        tensors = {}
        for _ in range(n_t):
            name = _gguf_read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, off)
        pos = f.tell()
        data_off = (pos + align - 1) // align * align
        return data_off, tensors


def dequant_q8_0(raw: bytes, nelem: int) -> np.ndarray:
    nb = nelem // 32
    arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
    qs = arr[:, 2:].view(np.int8).astype(np.float32)           # [nb, 32]
    return (qs * d).reshape(-1)


def quantize_q8_0(w: np.ndarray) -> bytes:
    wf = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(wf), axis=1, keepdims=True)
    d_f32 = amax / 127.0
    d_f16 = d_f32.astype(np.float16)
    d_eff = d_f16.astype(np.float32)
    inv = np.where(d_eff > 0.0, 1.0 / d_eff, 0.0)
    qs = np.clip(np.rint(wf * inv), -127, 127).astype(np.int8)
    nb = wf.shape[0]
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequant_q6_k(raw: bytes, nelem: int) -> np.ndarray:
    nsb = nelem // 256
    arr = np.frombuffer(raw, dtype=np.uint8, count=nsb * 210).reshape(nsb, 210)
    ql = arr[:, :128]
    qh = arr[:, 128:192]
    sc = arr[:, 192:208].view(np.int8).astype(np.float32)
    d = arr[:, 208:210].copy().view(np.float16).astype(np.float32)  # [nsb, 1]
    out = np.empty((nsb, 256), dtype=np.float32)
    for n in range(2):
        ql0 = ql[:, n * 64:n * 64 + 32]
        ql1 = ql[:, n * 64 + 32:n * 64 + 64]
        qhn = qh[:, n * 32:n * 32 + 32]
        q1 = ((ql0 & 0x0F) | (((qhn >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql1 & 0x0F) | (((qhn >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql0 >> 4) | (((qhn >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql1 >> 4) | (((qhn >> 6) & 3) << 4)).astype(np.int32) - 32
        is_idx = np.arange(32) // 16
        s1 = d * sc[:, n * 8 + 0 + is_idx]
        s2 = d * sc[:, n * 8 + 2 + is_idx]
        s3 = d * sc[:, n * 8 + 4 + is_idx]
        s4 = d * sc[:, n * 8 + 6 + is_idx]
        out[:, n * 128 + 0:n * 128 + 32] = q1 * s1
        out[:, n * 128 + 32:n * 128 + 64] = q2 * s2
        out[:, n * 128 + 64:n * 128 + 96] = q3 * s3
        out[:, n * 128 + 96:n * 128 + 128] = q4 * s4
    return out.reshape(-1)


def dequant_q4_k(raw: bytes, nelem: int) -> np.ndarray:
    nsb = nelem // 256
    arr = np.frombuffer(raw, dtype=np.uint8, count=nsb * 144).reshape(nsb, 144)
    d = arr[:, 0:2].copy().view(np.float16).astype(np.float32)      # [nsb, 1]
    dmin = arr[:, 2:4].copy().view(np.float16).astype(np.float32)   # [nsb, 1]
    scb = arr[:, 4:16]                                              # [nsb, 12]
    qs = arr[:, 16:144]                                             # [nsb, 128]
    sc = np.empty((nsb, 8), dtype=np.float32)
    mn = np.empty((nsb, 8), dtype=np.float32)
    for j in range(4):
        sc[:, j] = (scb[:, j] & 63).astype(np.float32)
        mn[:, j] = (scb[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        sc[:, j] = ((scb[:, j + 4] & 0x0F) | ((scb[:, j - 4] >> 6) << 4)).astype(np.float32)
        mn[:, j] = ((scb[:, j + 4] >> 4) | ((scb[:, j] >> 6) << 4)).astype(np.float32)
    out = np.empty((nsb, 256), dtype=np.float32)
    for j in range(4):
        q = qs[:, j * 32:(j + 1) * 32]
        out[:, j * 64:j * 64 + 32] = (d * sc[:, 2 * j:2 * j + 1]) * (q & 0x0F) - (dmin * mn[:, 2 * j:2 * j + 1])
        out[:, j * 64 + 32:j * 64 + 64] = (d * sc[:, 2 * j + 1:2 * j + 2]) * (q >> 4) - (dmin * mn[:, 2 * j + 1:2 * j + 2])
    return out.reshape(-1)


def load_gguf_tensor(f, data_off: int, info: Tuple[Tuple[int, ...], int, int], max_rows: Optional[int] = None) -> np.ndarray:
    dims, ttype, rel_off = info
    # GGML dims are reversed relative to row-major numpy shape
    shape = tuple(reversed(dims))
    if max_rows is not None and len(shape) == 2 and shape[0] > max_rows:
        shape = (max_rows, shape[1])
    nelem = int(np.prod(shape))
    f.seek(data_off + rel_off)
    if ttype == 0:  # F32
        arr = np.frombuffer(f.read(nelem * 4), dtype=np.float32).copy()
    elif ttype == 8:  # Q8_0
        arr = dequant_q8_0(f.read((nelem // 32) * 34), nelem)
    elif ttype == 14:  # Q6_K
        arr = dequant_q6_k(f.read((nelem // 256) * 210), nelem)
    elif ttype == 12:  # Q4_K
        arr = dequant_q4_k(f.read((nelem // 256) * 144), nelem)
    else:
        raise ValueError(f"Unsupported GGUF tensor type {ttype}")
    return arr.reshape(shape)


def export_dflash2_gguf(base_gguf_path: str, out_gguf_path: str, weights: Dict[str, np.ndarray], num_layers: int = N_LAYERS):
    """Clone header from base Q8_0 DFlash 2 GGUF (updating block_count if slimmed) and write F32/Q8_0 tensors."""
    if num_layers == N_LAYERS:
        data_off, tensors = parse_gguf_header(base_gguf_path)
        with open(base_gguf_path, "rb") as fb:
            header_bytes = fb.read(data_off)
        max_end = data_off
        for name, (dims, ttype, rel_off) in tensors.items():
            nelem = int(np.prod(dims))
            nbytes = nelem * 4 if ttype == 0 else (nelem // 32) * 34
            max_end = max(max_end, data_off + rel_off + nbytes)
        tmp_path = out_gguf_path + ".tmp"
        with open(tmp_path, "wb") as fo:
            fo.write(header_bytes)
            if max_end > len(header_bytes):
                fo.seek(max_end - 1)
                fo.write(b"\x00")
            for name, (dims, ttype, rel_off) in tensors.items():
                arr = weights[name]
                fo.seek(data_off + rel_off)
                if ttype == 0:
                    fo.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
                elif ttype == 8:
                    fo.write(quantize_q8_0(arr))
                else:
                    raise ValueError(f"Base GGUF tensor {name} has type {ttype}; expected F32(0) or Q8_0(8)")
        os.replace(tmp_path, out_gguf_path)
        return

    # Slimmed GGUF writer (e.g. 3-layer Neo drafter): copy all KVs updating dflash.block_count, keep only present tensors
    with open(base_gguf_path, "rb") as f:
        magic, ver, n_t, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF"
        align = 32
        raw_kvs = []
        for _ in range(n_kv):
            k = _gguf_read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            p0 = f.tell()
            _gguf_skip_val(f, vt)
            p1 = f.tell()
            f.seek(p0)
            vb = f.read(p1 - p0)
            if k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", vb)[0]
            if k == "dflash.block_count" and vt == 4:
                vb = struct.pack("<I", num_layers)
            raw_kvs.append((k, vt, vb))
        kept = []
        for _ in range(n_t):
            name = _gguf_read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, _ = struct.unpack("<IQ", f.read(12))
            if name in weights:
                kept.append((name, dims, ttype))

    def pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out_t = []
    cur = 0
    for name, dims, ttype in kept:
        nelem = int(np.prod(dims))
        nbytes = nelem * 4 if ttype == 0 else (nelem // 32) * 34
        cur = (cur + align - 1) // align * align
        out_t.append((name, dims, ttype, cur, nbytes))
        cur += nbytes

    hdr = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(out_t), len(raw_kvs)))
    for k, vt, vb in raw_kvs:
        hdr += pstr(k) + struct.pack("<I", vt) + vb
    for name, dims, ttype, rel_off, _ in out_t:
        hdr += pstr(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ttype, rel_off)
    doff = (len(hdr) + align - 1) // align * align
    hdr += b"\x00" * (doff - len(hdr))

    tmp_path = out_gguf_path + ".tmp"
    with open(tmp_path, "wb") as fo:
        fo.write(hdr)
        for name, dims, ttype, rel_off, nbytes in out_t:
            pad = (doff + rel_off) - fo.tell()
            if pad > 0:
                fo.write(b"\x00" * pad)
            arr = weights[name]
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes() if ttype == 0 else quantize_q8_0(arr)
            assert len(raw) == nbytes
            fo.write(raw)
    os.replace(tmp_path, out_gguf_path)


# ------------------------------------------------------------------ Tap Dataset Reader (INKT0001)

def load_taps_file(path: str) -> List[Dict[str, np.ndarray]]:
    """Zero-copy memmap reader for INKT0001 tap files (handles 10+ GB datasets instantaneously)."""
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    assert bytes(mm[:8]) == b"INKT0001", f"{path}: bad magic {bytes(mm[:8])!r}"
    n_seqs, has_am = struct.unpack_from("<II", mm, 8)
    off = 16
    seqs = []
    for _ in range(n_seqs):
        slen = struct.unpack_from("<I", mm, off)[0]
        off += 4
        toks = np.ndarray((slen,), dtype=np.int32, buffer=mm, offset=off).copy()
        off += slen * 4
        am = None
        if has_am:
            am = np.ndarray((slen,), dtype=np.int32, buffer=mm, offset=off).copy()
            off += slen * 4
        taps = np.ndarray((slen, 9216), dtype=np.float16, buffer=mm, offset=off)
        off += slen * 9216 * 2
        seqs.append({"tokens": toks, "argmax": am, "taps": taps, "_mm": mm})
    return seqs


def load_val_domains(val_taps_path: Optional[str], val_meta_path: Optional[str], n_val: int) -> Optional[List[str]]:
    meta = val_meta_path
    if not meta and val_taps_path:
        cand = os.path.join(os.path.dirname(os.path.abspath(val_taps_path)), "val_meta.jsonl")
        if os.path.isfile(cand):
            meta = cand
    if not meta or not os.path.isfile(meta):
        return None
    domains = []
    with open(meta, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            domains.append(str(obj.get("domain", "other")))
    return domains if len(domains) == n_val else None


# ------------------------------------------------------------------ Exact MLX DFlash 2 Model + Q4 / ANE-W4 STE QAT

def rms_norm(x: mx.array, w: mx.array, eps: float = RMS_EPS) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv * w.astype(mx.float32)).astype(x.dtype)


def fake_quant_q4_g32(w: mx.array) -> mx.array:
    """Group-32 affine 4-bit straight-through estimator matching ink's q4_step4 (INKD0001 --dense q4)."""
    orig_shape = w.shape
    wf = w.astype(mx.float32).reshape(-1, 32)
    wmin = mx.min(wf, axis=-1, keepdims=True)
    wmax = mx.max(wf, axis=-1, keepdims=True)
    scale = (wmax - wmin) / 15.0
    inv = mx.where(scale > 1e-12, 1.0 / scale, 0.0)
    q = mx.clip(mx.round((wf - wmin) * inv), 0.0, 15.0)
    wq = (q * scale + wmin).reshape(orig_shape).astype(w.dtype)
    # Straight-through estimator: forward uses wq, backward passes gradient to w
    return w + mx.stop_gradient(wq - w)


def fake_quant_ane_w8(w: mx.array) -> mx.array:
    """Per-output-row symmetric INT8 [-127, 127] with FP16 scale matching AneDFlash2Ctx::emit_quant_mat(use_int8=true)."""
    wf = w.astype(mx.float32)
    am = mx.max(mx.abs(mx.stop_gradient(wf)), axis=-1, keepdims=True)
    sh = mx.maximum(am / 127.0, 1e-7).astype(mx.float16).astype(mx.float32)
    inv = mx.where(sh > 0.0, 1.0 / sh, 0.0)
    q = mx.clip(mx.round(wf * inv), -127.0, 127.0)
    wq = (q * sh).astype(w.dtype)
    return w + mx.stop_gradient(wq - w)


def compute_ane_w4_scale(w: mx.array) -> mx.array:
    """Exact 13-point MSE clip search matching AneDFlash2Ctx::emit_quant_mat(use_int8=false) in ink_engine.mm."""
    wf = mx.stop_gradient(w).astype(mx.float32)
    am = mx.max(mx.abs(wf), axis=-1, keepdims=True)
    best_err = mx.full(am.shape, 1e30, dtype=mx.float32)
    best_sc = mx.maximum(am / 7.5, 1e-7)
    for k in range(13):
        alpha = 1.0 - 0.04 * float(k)
        sc = mx.maximum(am * (alpha / 7.5), 1e-7)
        inv = 1.0 / sc
        q = mx.clip(mx.round(wf * inv), -8.0, 7.0)
        e = wf - q * sc
        err = mx.sum(e * e, axis=-1, keepdims=True)
        better = err < best_err
        best_err = mx.where(better, err, best_err)
        best_sc = mx.where(better, sc, best_sc)
    return best_sc.astype(mx.float16).astype(mx.float32)


def fake_quant_ane_w4(w: mx.array, cached_scale: Optional[mx.array] = None) -> mx.array:
    """Per-output-row symmetric MSE-clipped INT4 [-8, 7] STE matching AneDFlash2Ctx::emit_quant_mat(use_int8=false)."""
    sh = cached_scale if cached_scale is not None else compute_ane_w4_scale(w)
    wf = w.astype(mx.float32)
    inv = mx.where(sh > 0.0, 1.0 / sh, 0.0)
    q = mx.clip(mx.round(wf * inv), -8.0, 7.0)
    wq = (q * sh).astype(w.dtype)
    return w + mx.stop_gradient(wq - w)


def apply_neox_rope(x: mx.array, positions: mx.array, theta: float = ROPE_THETA) -> mx.array:
    """Exact NeoX RoPE matching ink's head_norm_rope: pairs (i, i + 64) for i in 0..63."""
    # x: [..., n_heads, 128], positions: [...] matching leading dims of x without head/dim
    half = HEAD_DIM // 2
    idx = mx.arange(half, dtype=mx.float32)
    inv_freq = 1.0 / (theta ** (2.0 * idx / float(HEAD_DIM)))  # [64]
    angles = positions[..., None].astype(mx.float32) * inv_freq  # [..., 64]
    c = mx.cos(angles)[..., None, :]  # [..., 1, 64]
    s = mx.sin(angles)[..., None, :]
    xf = x.astype(mx.float32)
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    return mx.concatenate([y0, y1], axis=-1).astype(x.dtype)


def d2_conv_block(x: mx.array, dyn: mx.array, base: mx.array, side: int) -> mx.array:
    """
    Exact 2-tap grouped causal conv within each DBLOCK=8 draft block.
    x:    [B, D, 2304]
    dyn:  [B, D, 576]  (side 0 = [0:288], side 1 = [288:576]; within each side: tap0=[0:144], tap1=[144:288])
    base: [2, 2, 2304] (side, tap, H)
    """
    B, D, _ = x.shape
    dy = dyn[:, :, side * 288:(side + 1) * 288]  # [B, D, 288]
    dy0 = mx.repeat(dy[:, :, :144], CONV_GROUP_SIZE, axis=-1)   # [B, D, 2304]
    dy1 = mx.repeat(dy[:, :, 144:], CONV_GROUP_SIZE, axis=-1)   # [B, D, 2304]
    w0 = base[side, 0][None, None, :] + dy0
    w1 = base[side, 1][None, None, :] + dy1
    y = w0 * x
    # Causal tap 1 within the D-token block (pos 0 has no tap-1 predecessor)
    zeros = mx.zeros((B, 1, H), dtype=x.dtype)
    x_prev = mx.concatenate([zeros, x[:, :-1, :]], axis=1)
    y = y + w1 * x_prev
    return y


class QLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.weight = mx.zeros((out_dim, in_dim), dtype=mx.float32)

    def __call__(self, x: mx.array, quant_mode: str = "none", cached_scale: Optional[mx.array] = None) -> mx.array:
        if quant_mode == "q4":
            w = fake_quant_q4_g32(self.weight)
        elif quant_mode == "ane_w4":
            w = fake_quant_ane_w4(self.weight, cached_scale=cached_scale)
        elif quant_mode == "ane_w8":
            w = fake_quant_ane_w8(self.weight)
        else:
            w = self.weight
        return mx.matmul(x, w.astype(x.dtype).T)


class DFlash2Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = mx.ones((H,), dtype=mx.float32)
        self.attn_conv_base = mx.zeros((2, 2, H), dtype=mx.float32)
        self.attn_conv_proj = QLinear(H, 576)
        self.q = QLinear(H, 4096)
        self.k = QLinear(H, 1024)
        self.v = QLinear(H, 1024)
        self.q_norm = mx.ones((HEAD_DIM,), dtype=mx.float32)
        self.k_norm = mx.ones((HEAD_DIM,), dtype=mx.float32)
        self.out = QLinear(4096, H)
        self.ffn_norm = mx.ones((H,), dtype=mx.float32)
        self.ffn_conv_base = mx.zeros((2, 2, H), dtype=mx.float32)
        self.ffn_conv_proj = QLinear(H, 576)
        self.gate = QLinear(H, FF)
        self.up = QLinear(H, FF)
        self.down = QLinear(FF, H)

    def project_ctx_kv(self, ctx: mx.array, ctx_pos: mx.array, qat_mode: str) -> Tuple[mx.array, mx.array]:
        # ctx: [S, H], ctx_pos: [S] -> K, V: [S, 8, 128]
        # Note: dspark_inject runs on GPU with INKD0001 --dense q4 even when live backbone runs on ANE W4!
        kv_qm = "q4" if qat_mode in ("q4", "ane_w4") else "none"
        S = ctx.shape[0]
        kc = self.k(ctx, kv_qm).reshape(S, N_KV_HEADS, HEAD_DIM)
        kc = rms_norm(kc, self.k_norm)
        kc = apply_neox_rope(kc, ctx_pos)
        vc = self.v(ctx, kv_qm).reshape(S, N_KV_HEADS, HEAD_DIM)
        return kc, vc

    def __call__(
        self,
        h: mx.array,          # [B, D, H]
        anchors: mx.array,    # [B] int32 anchor position in sequence
        kc_all: mx.array,     # [S, 8, 128]
        vc_all: mx.array,     # [S, 8, 128]
        ctx_pos: mx.array,    # [S] int32
        qat_mode: str = "none",
        ane_scales: Optional[Dict[str, mx.array]] = None,
    ) -> mx.array:
        B, D, _ = h.shape
        S = kc_all.shape[0]
        conv_qm = "ane_w8" if qat_mode == "ane_w4" else qat_mode
        lin_qm = qat_mode
        sc = ane_scales or {}
        # 1. Attention block
        a = rms_norm(h, self.attn_norm)
        dyn = self.attn_conv_proj(a, conv_qm)
        y = d2_conv_block(a, dyn, self.attn_conv_base.astype(a.dtype), side=0)
        q = self.q(y, lin_qm, sc.get("q")).reshape(B, D, N_Q_HEADS, HEAD_DIM)
        kl = self.k(y, lin_qm, sc.get("k")).reshape(B, D, N_KV_HEADS, HEAD_DIM)
        vl = self.v(y, lin_qm, sc.get("v")).reshape(B, D, N_KV_HEADS, HEAD_DIM)
        q = rms_norm(q, self.q_norm)
        kl = rms_norm(kl, self.k_norm)
        bpos = anchors[:, None] + mx.arange(D, dtype=mx.int32)[None, :]  # [B, D]
        q = apply_neox_rope(q, bpos)
        kl = apply_neox_rope(kl, bpos)

        # GQA 4:1 attention: each block b attends to ctx positions in [max(0, bpos-2047), anchor_b) AND all D live keys
        # Transpose to [B, 8, 4, D, 128] vs K_ctx [1, 8, 1, S, 128] and K_live [B, 8, 1, D, 128]
        q_g = q.reshape(B, D, N_KV_HEADS, 4, HEAD_DIM).transpose(0, 2, 3, 1, 4) * (1.0 / math.sqrt(HEAD_DIM))
        kc_g = kc_all.transpose(1, 0, 2)[None, :, None, :, :]            # [1, 8, 1, S, 128]
        vc_g = vc_all.transpose(1, 0, 2)[None, :, None, :, :]            # [1, 8, 1, S, 128]
        kl_g = kl.transpose(0, 2, 1, 3)[:, :, None, :, :]                # [B, 8, 1, D, 128]
        vl_g = vl.transpose(0, 2, 1, 3)[:, :, None, :, :]                # [B, 8, 1, D, 128]

        # Context scores [B, 8, 4, D, S]
        sc_ctx = mx.matmul(q_g.astype(mx.float32), kc_g.astype(mx.float32).swapaxes(-1, -2))
        # Mask: allow ctx_pos < anchor AND ctx_pos >= bpos - 2047
        valid_hi = ctx_pos[None, None, :] < anchors[:, None, None]       # [B, 1, S]
        valid_lo = ctx_pos[None, None, :] >= (bpos[:, :, None] - 2047)   # [B, D, S]
        valid = valid_hi & valid_lo                                      # [B, D, S]
        sc_ctx = mx.where(valid[:, None, None, :, :], sc_ctx, -1e9)

        # Live block scores [B, 8, 4, D, D] (non-causal within block!)
        sc_live = mx.matmul(q_g.astype(mx.float32), kl_g.astype(mx.float32).swapaxes(-1, -2))

        sc_all = mx.concatenate([sc_ctx, sc_live], axis=-1)              # [B, 8, 4, D, S + D]
        probs = mx.softmax(sc_all, axis=-1)
        p_ctx = probs[..., :S].astype(vc_g.dtype)
        p_live = probs[..., S:].astype(vl_g.dtype)
        o = mx.matmul(p_ctx, vc_g) + mx.matmul(p_live, vl_g)             # [B, 8, 4, D, 128]
        o = o.transpose(0, 3, 1, 2, 4).reshape(B, D, 4096)

        oa = self.out(o, lin_qm, sc.get("out"))
        h = h + d2_conv_block(oa, dyn, self.attn_conv_base.astype(oa.dtype), side=1)

        # 2. FFN block
        a = rms_norm(h, self.ffn_norm)
        dyn = self.ffn_conv_proj(a, conv_qm)
        y = d2_conv_block(a, dyn, self.ffn_conv_base.astype(a.dtype), side=0)
        g = self.gate(y, lin_qm, sc.get("gate"))
        u = self.up(y, lin_qm, sc.get("up"))
        act = nn.silu(g) * u
        da = self.down(act, lin_qm, sc.get("down"))
        h = h + d2_conv_block(da, dyn, self.ffn_conv_base.astype(da.dtype), side=1)
        return h


class DFlash2Model(nn.Module):
    def __init__(self, num_layers: int = N_LAYERS):
        super().__init__()
        self.num_layers = num_layers
        self.tok_norm = mx.ones((H,), dtype=mx.float32)
        self.out_norm = mx.ones((H,), dtype=mx.float32)
        self.fc = QLinear(4 * H, H)
        self.enc_norm = mx.ones((H,), dtype=mx.float32)
        self.sel_hid = QLinear(H, SEL_RANK)
        self.sel_prev = mx.zeros((VOCAB_REAL, SEL_RANK), dtype=mx.bfloat16)
        self.sel_next = mx.zeros((VOCAB_REAL, SEL_RANK), dtype=mx.bfloat16)
        self.layers = [DFlash2Layer() for _ in range(num_layers)]

    def compute_ane_scales(self) -> List[Dict[str, mx.array]]:
        """Precompute exact per-row MSE-optimal FP16 INT4 scales for all ANE-W4 matrices."""
        scales = []
        flat = []
        for layer in self.layers:
            d = {}
            for name in ("q", "k", "v", "out", "gate", "up", "down"):
                s = compute_ane_w4_scale(getattr(layer, name).weight)
                d[name] = s
                flat.append(s)
            scales.append(d)
        mx.eval(*flat)
        return scales

    def forward_blocks(
        self,
        taps: mx.array,          # [S, 4*H] bfloat16/float16
        anchors: mx.array,       # [B] int32 anchor positions in [1, S - DBLOCK]
        anchor_toks: mx.array,   # [B] int32 token at anchor position
        embd_table: mx.array,    # [VOCAB_REAL, H] frozen target embedding
        qat_mode: str = "none",
        ane_scales: Optional[List[Dict[str, mx.array]]] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Returns (hid[B, DBLOCK-1, H], gate[B, DBLOCK-1, 256]) for draft positions 1..7."""
        S = taps.shape[0]
        B = anchors.shape[0]
        ctx_pos = mx.arange(S, dtype=mx.int32)
        fc_qm = "q4" if qat_mode in ("q4", "ane_w4") else "none"
        sel_qm = "ane_w8" if qat_mode == "ane_w4" else qat_mode
        ctx = rms_norm(self.fc(taps, fc_qm), self.enc_norm)  # [S, H]

        # Build block token IDs [anchor, MASK, ..., MASK]: [B, 8]
        masks = mx.full((B, DBLOCK - 1), MASK_TOK, dtype=mx.int32)
        btoks = mx.concatenate([anchor_toks[:, None], masks], axis=1)  # [B, 8]
        h = rms_norm(embd_table[btoks], self.tok_norm)                 # [B, 8, H]

        for li, layer in enumerate(self.layers):
            kc, vc = layer.project_ctx_kv(ctx, ctx_pos, qat_mode)
            l_sc = ane_scales[li] if ane_scales is not None else None
            h = layer(h, anchors, kc, vc, ctx_pos, qat_mode=qat_mode, ane_scales=l_sc)

        hid = rms_norm(h[:, 1:, :], self.out_norm)        # [B, 7, H]
        gate = self.sel_hid(hid, sel_qm)                  # [B, 7, 256]
        return hid, gate

    def load_from_gguf(self, path: str, train_selector: bool = False, src_layer_indices: Optional[List[int]] = None):
        data_off, tensors = parse_gguf_header(path)
        with open(path, "rb") as f:
            def ld(name, dtype=mx.float32, max_rows=None):
                return mx.array(load_gguf_tensor(f, data_off, tensors[name], max_rows=max_rows)).astype(dtype)

            sel_dt = mx.float32 if train_selector else mx.bfloat16
            self.tok_norm = ld("token_embd_norm.weight", mx.float32)
            self.out_norm = ld("output_norm.weight", mx.float32)
            self.fc.weight = ld("fc.weight")
            self.enc_norm = ld("enc.output_norm.weight", mx.float32)
            self.sel_hid.weight = ld("selector_hidden.weight")
            self.sel_prev = ld("selector_predecessor.weight", sel_dt, max_rows=VOCAB_REAL)
            self.sel_next = ld("selector_successor.weight", sel_dt, max_rows=VOCAB_REAL)
            src_ids = src_layer_indices if src_layer_indices is not None else list(range(len(self.layers)))
            for i, l in enumerate(self.layers):
                p = f"blk.{src_ids[i]}"
                l.attn_norm = ld(f"{p}.attn_norm.weight", mx.float32)
                l.attn_conv_base = ld(f"{p}.attn_conv_base", mx.float32)
                l.attn_conv_proj.weight = ld(f"{p}.attn_conv_proj.weight")
                l.q.weight = ld(f"{p}.attn_q.weight")
                l.k.weight = ld(f"{p}.attn_k.weight")
                l.v.weight = ld(f"{p}.attn_v.weight")
                l.q_norm = ld(f"{p}.attn_q_norm.weight", mx.float32)
                l.k_norm = ld(f"{p}.attn_k_norm.weight", mx.float32)
                l.out.weight = ld(f"{p}.attn_output.weight")
                l.ffn_norm = ld(f"{p}.ffn_norm.weight", mx.float32)
                l.ffn_conv_base = ld(f"{p}.ffn_conv_base", mx.float32)
                l.ffn_conv_proj.weight = ld(f"{p}.ffn_conv_proj.weight")
                l.gate.weight = ld(f"{p}.ffn_gate.weight")
                l.up.weight = ld(f"{p}.ffn_up.weight")
                l.down.weight = ld(f"{p}.ffn_down.weight")
        mx.eval(self.parameters())

    def to_gguf_dict(self) -> Dict[str, np.ndarray]:
        def np32(x): return np.array(x.astype(mx.float32))
        d = {
            "token_embd_norm.weight": np32(self.tok_norm),
            "output_norm.weight": np32(self.out_norm),
            "fc.weight": np32(self.fc.weight),
            "enc.output_norm.weight": np32(self.enc_norm),
            "selector_hidden.weight": np32(self.sel_hid.weight),
            "selector_predecessor.weight": np32(self.sel_prev),
            "selector_successor.weight": np32(self.sel_next),
        }
        for i, l in enumerate(self.layers):
            p = f"blk.{i}"
            d[f"{p}.attn_norm.weight"] = np32(l.attn_norm)
            d[f"{p}.attn_conv_base"] = np32(l.attn_conv_base)
            d[f"{p}.attn_conv_proj.weight"] = np32(l.attn_conv_proj.weight)
            d[f"{p}.attn_q.weight"] = np32(l.q.weight)
            d[f"{p}.attn_k.weight"] = np32(l.k.weight)
            d[f"{p}.attn_v.weight"] = np32(l.v.weight)
            d[f"{p}.attn_q_norm.weight"] = np32(l.q_norm)
            d[f"{p}.attn_k_norm.weight"] = np32(l.k_norm)
            d[f"{p}.attn_output.weight"] = np32(l.out.weight)
            d[f"{p}.ffn_norm.weight"] = np32(l.ffn_norm)
            d[f"{p}.ffn_conv_base"] = np32(l.ffn_conv_base)
            d[f"{p}.ffn_conv_proj.weight"] = np32(l.ffn_conv_proj.weight)
            d[f"{p}.ffn_gate.weight"] = np32(l.gate.weight)
            d[f"{p}.ffn_up.weight"] = np32(l.up.weight)
            d[f"{p}.ffn_down.weight"] = np32(l.down.weight)
        return d


def load_target_embd_and_lmhead(target_gguf: str) -> Tuple[mx.array, mx.array]:
    t0 = time.time()
    data_off, tensors = parse_gguf_header(target_gguf)
    with open(target_gguf, "rb") as f:
        embd = load_gguf_tensor(f, data_off, tensors["token_embd.weight"], max_rows=VOCAB_REAL)
        lm_head = load_gguf_tensor(f, data_off, tensors["output.weight"], max_rows=VOCAB_REAL)
    embd_mx = mx.array(embd, dtype=mx.bfloat16)
    lm_mx = mx.array(lm_head, dtype=mx.bfloat16)
    mx.eval(embd_mx, lm_mx)
    print(f"Loaded frozen target embd {embd_mx.shape} + lm_head {lm_mx.shape} in {time.time() - t0:.2f}s", flush=True)
    return embd_mx, lm_mx


# ------------------------------------------------------------------ Compound DFlash 2 Loss & Eval

def dflash2_loss(
    model: DFlash2Model,
    taps: mx.array,            # [S, 9216]
    anchors: mx.array,         # [B] int32
    anchor_toks: mx.array,     # [B] int32
    prev_toks: mx.array,       # [B, 7] int32 (teacher-forced predecessor tokens for selector)
    target_toks: mx.array,     # [B, 7] int32 (target tokens at anchor+1 .. anchor+7)
    embd_table: mx.array,
    lm_head: mx.array,
    pos_weights: mx.array,     # [7] float32 decay weights
    sel_weight: float = 0.5,
    qat_mode: str = "none",
    ane_scales: Optional[List[Dict[str, mx.array]]] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    hid, gate = model.forward_blocks(
        taps, anchors, anchor_toks, embd_table, qat_mode=qat_mode, ane_scales=ane_scales
    )  # [B,7,H], [B,7,256]
    # Unary logits [B, 7, V]
    logits = mx.matmul(hid, lm_head.T).astype(mx.float32)

    # 1. Base decay-weighted unary CE (apply 30*tanh(x/30) softcap matching target & DFlash 2 training)
    logits_cap = SOFTCAP * mx.tanh(logits / SOFTCAP)
    unary_ce = nn.losses.cross_entropy(logits_cap, target_toks, reduction="none")  # [B, 7]
    base_loss = mx.mean(mx.sum(unary_ce * pos_weights[None, :], axis=-1) / mx.sum(pos_weights))

    # 2. Top-16 candidate selector CE (replace miss policy so target is always in top-16)
    logits_sg = mx.stop_gradient(logits)
    top_idx = mx.argpartition(-logits_sg, kth=SEL_TOPK - 1, axis=-1)[..., :SEL_TOPK]  # [B, 7, 16]
    in_top = mx.any(top_idx == target_toks[:, :, None], axis=-1)                     # [B, 7]
    top_vals_sg = mx.take_along_axis(logits_sg, top_idx, axis=-1)                    # [B, 7, 16]
    min_slot = mx.argmin(top_vals_sg, axis=-1, keepdims=True)                        # [B, 7, 1]
    slot_arange = mx.arange(SEL_TOPK, dtype=mx.int32)[None, None, :]
    repl_mask = (~in_top[:, :, None]) & (slot_arange == min_slot)
    cids = mx.where(repl_mask, target_toks[:, :, None], top_idx)                     # [B, 7, 16]
    sel_target = mx.argmax((cids == target_toks[:, :, None]).astype(mx.int32), axis=-1)

    u_c = mx.take_along_axis(logits, cids, axis=-1)                                  # [B, 7, 16]
    p_emb = model.sel_prev[prev_toks].astype(mx.float32)                             # [B, 7, 256]
    s_emb = model.sel_next[cids].astype(mx.float32)                                  # [B, 7, 16, 256]
    pg = p_emb * gate.astype(mx.float32)                                             # [B, 7, 256]
    corr = mx.sum(pg[:, :, None, :] * s_emb, axis=-1)                                # [B, 7, 16]
    raw = u_c + corr
    scores = SOFTCAP * mx.tanh(raw / SOFTCAP)
    sel_ce = nn.losses.cross_entropy(scores, sel_target, reduction="none")           # [B, 7]
    sel_loss = mx.mean(mx.sum(sel_ce * pos_weights[None, :], axis=-1) / mx.sum(pos_weights))

    total = base_loss + sel_weight * sel_loss
    return total, base_loss, sel_loss


def dflash2_target_kl_loss(
    model: DFlash2Model,
    taps: mx.array,            # [S, 9216]
    anchors: mx.array,         # [B] int32
    anchor_toks: mx.array,     # [B] int32
    prev_toks: mx.array,       # [B, 7] int32
    target_toks: mx.array,     # [B, 7] int32
    embd_table: mx.array,
    lm_head: mx.array,
    pos_weights: mx.array,     # [7] float32 decay weights
    sel_weight: float = 0.5,
    ce_weight: float = 0.2,
    tv_weight: float = 0.0,
    frontier_boost: float = 0.0,
    root2_weight: float = 0.0,
    kl_temp: float = 1.0,
    qat_mode: str = "none",
    ane_scales: Optional[List[Dict[str, mx.array]]] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    """
    Direct Target-Model Full-Vocab KL + Optional Total Variation + Chain-Frontier & Root-Top2 Distillation:
      - Reconstructs exact 200,058-vocab softcapped logits of the quantized target model directly
        from tap3 (`taps[:, 3*H:4*H] @ lm_head.T`), with ZERO dependence on any stale reference drafter.
      - Unary loss: KL(P_target || P_drafter) + ce_weight * CE + tv_weight * 3*TV
      - Selector loss: KL(P_target[cids] || P_sel[cids]) + ce_weight * CE + tv_weight * 3*TV
      - Optional frontier_boost: runs a fast stop-gradient 7-step greedy selector chain to locate each
        block's exact break position k* and boosts loss weight at k* (and k*+1) to directly extend chain length.
      - Optional root2_weight: upweights position-0 selector CE on blocks where target_0 falls outside top-2.
    """
    hid, gate = model.forward_blocks(
        taps, anchors, anchor_toks, embd_table, qat_mode=qat_mode, ane_scales=ane_scales
    )
    logits = mx.matmul(hid, lm_head.T).astype(mx.float32)  # [B, 7, V]
    s_cap = SOFTCAP * mx.tanh(logits / SOFTCAP)
    s_logp = nn.log_softmax(s_cap / kl_temp, axis=-1)

    # Exact target softcapped distribution at positions anchors + 0..6 (predicting anchors + 1..7)
    t_idx = anchors[:, None] + mx.arange(DBLOCK - 1, dtype=mx.int32)[None, :]
    t_raw = mx.matmul(taps[t_idx, 3 * H:4 * H], lm_head.T).astype(mx.float32)
    t_cap = mx.stop_gradient(SOFTCAP * mx.tanh(t_raw / SOFTCAP))
    t_logp = mx.stop_gradient(nn.log_softmax(t_cap / kl_temp, axis=-1))
    t_p = mx.stop_gradient(mx.exp(t_logp))
    # Split sum(t_p * (t_logp - s_logp)) so backward only retains t_p (not t_logp)
    t_neg_ent = mx.stop_gradient(mx.sum(t_p * t_logp, axis=-1))
    kl_u = (t_neg_ent - mx.sum(t_p * s_logp, axis=-1)) * (kl_temp * kl_temp)

    u_per_pos = kl_u
    if ce_weight > 0.0:
        ce_u = nn.losses.cross_entropy(s_cap, target_toks, reduction="none")
        u_per_pos = u_per_pos + ce_weight * ce_u
    if tv_weight > 0.0:
        tv_u = 1.0 - mx.sum(mx.minimum(t_p, mx.exp(s_logp)), axis=-1)
        u_per_pos = u_per_pos + (tv_weight * 3.0) * tv_u

    # Top-16 candidate pool from student unary logits (with target replace-min-on-miss)
    logits_sg = mx.stop_gradient(logits)
    top_idx = mx.argpartition(-logits_sg, kth=SEL_TOPK - 1, axis=-1)[..., :SEL_TOPK]
    in_top = mx.any(top_idx == target_toks[:, :, None], axis=-1)
    min_slot = mx.argmin(mx.take_along_axis(logits_sg, top_idx, axis=-1), axis=-1, keepdims=True)
    slot_ar = mx.arange(SEL_TOPK, dtype=mx.int32)[None, None, :]
    cids = mx.where((~in_top[:, :, None]) & (slot_ar == min_slot), target_toks[:, :, None], top_idx)
    sel_target = mx.argmax((cids == target_toks[:, :, None]).astype(mx.int32), axis=-1)

    u_c = mx.take_along_axis(logits, cids, axis=-1)
    p_emb = model.sel_prev[prev_toks].astype(mx.float32)
    s_emb = model.sel_next[cids].astype(mx.float32)
    corr = mx.sum((p_emb * gate.astype(mx.float32))[:, :, None, :] * s_emb, axis=-1)
    stu_scores = SOFTCAP * mx.tanh((u_c + corr) / SOFTCAP)
    stu_c_logp = nn.log_softmax(stu_scores / kl_temp, axis=-1)

    t_c = mx.stop_gradient(mx.take_along_axis(t_cap, cids, axis=-1))
    t_c_logp = mx.stop_gradient(nn.log_softmax(t_c / kl_temp, axis=-1))
    t_c_p = mx.stop_gradient(mx.exp(t_c_logp))
    kl_s = mx.sum(t_c_p * (t_c_logp - stu_c_logp), axis=-1) * (kl_temp * kl_temp)
    s_per_pos = kl_s
    ce_s = nn.losses.cross_entropy(stu_scores, sel_target, reduction="none") if (ce_weight > 0.0 or root2_weight > 0.0) else None
    if ce_weight > 0.0:
        s_per_pos = s_per_pos + ce_weight * ce_s
    if tv_weight > 0.0:
        tv_s = 1.0 - mx.sum(mx.minimum(t_c_p, mx.exp(stu_c_logp)), axis=-1)
        s_per_pos = s_per_pos + (tv_weight * 3.0) * tv_s

    # Per-block dynamic position weights: optionally boost exact greedy chain break frontier k* (and k*+1)
    if frontier_boost > 0.0:
        u_c_sg = mx.stop_gradient(u_c)
        gate_sg = mx.stop_gradient(gate.astype(mx.float32))
        s_emb_sg = mx.stop_gradient(s_emb)
        cur_prev = anchor_toks
        matches = []
        for k in range(DBLOCK - 1):
            pe = mx.stop_gradient(model.sel_prev[cur_prev].astype(mx.float32))
            sc_k = u_c_sg[:, k, :] + mx.sum((pe * gate_sg[:, k, :])[:, None, :] * s_emb_sg[:, k, :, :], axis=-1)
            best_j = mx.argmax(sc_k, axis=-1)
            pred_k = mx.take_along_axis(cids[:, k, :], best_j[:, None], axis=-1)[:, 0]
            matches.append((pred_k == target_toks[:, k]).astype(mx.float32))
            cur_prev = pred_k
        match_mat = mx.stack(matches, axis=1)  # [B, 7]
        ones_col = mx.ones((match_mat.shape[0], 1), dtype=mx.float32)
        alive = mx.concatenate([ones_col, mx.cumprod(match_mat[:, :-1], axis=1)], axis=1)
        is_break = alive * (1.0 - match_mat)
        zeros_col = mx.zeros((match_mat.shape[0], 1), dtype=mx.float32)
        after_break = mx.concatenate([zeros_col, is_break[:, :-1]], axis=1)
        bw = mx.stop_gradient(pos_weights[None, :] * (1.0 + frontier_boost * is_break + (0.5 * frontier_boost) * after_break))
        bw_sum = mx.sum(bw, axis=-1)
        unary_loss = mx.mean(mx.sum(u_per_pos * bw, axis=-1) / bw_sum)
        sel_loss = mx.mean(mx.sum(s_per_pos * bw, axis=-1) / bw_sum)
    else:
        w_sum = mx.sum(pos_weights)
        unary_loss = mx.mean(mx.sum(u_per_pos * pos_weights[None, :], axis=-1) / w_sum)
        sel_loss = mx.mean(mx.sum(s_per_pos * pos_weights[None, :], axis=-1) / w_sum)

    if root2_weight > 0.0:
        # Extra position-0 selector weight on blocks where target_0 is outside the top-2 root candidates
        sc0_sg = mx.stop_gradient(stu_scores[:, 0, :])  # [B, 16]
        t0_sc = mx.take_along_axis(sc0_sg, sel_target[:, 0:1], axis=-1)  # [B, 1]
        n_higher = mx.sum((sc0_sg > t0_sc).astype(mx.int32), axis=-1)    # [B]
        root2_miss = mx.stop_gradient((n_higher >= 2).astype(mx.float32))
        r2_loss = mx.mean((1.0 + 2.0 * root2_miss) * ce_s[:, 0])
        sel_loss = sel_loss + root2_weight * r2_loss

    total = unary_loss + sel_weight * sel_loss
    return total, unary_loss, sel_loss


def dflash2_kl_anchor_loss(
    model: DFlash2Model,
    ref_model: DFlash2Model,   # frozen BF16 base drafter (KL anchor)
    taps: mx.array,            # [S, 9216]
    anchors: mx.array,         # [B] int32
    anchor_toks: mx.array,     # [B] int32
    prev_toks: mx.array,       # [B, 7] int32
    target_toks: mx.array,     # [B, 7] int32
    embd_table: mx.array,
    lm_head: mx.array,
    pos_weights: mx.array,     # [7] float32 decay weights
    alpha_target: float = 0.35,
    sel_weight: float = 0.5,
    qat_mode: str = "none",
    ane_scales: Optional[List[Dict[str, mx.array]]] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Legacy KL-Anchored Speculative Distillation Loss (kept for ablation comparison)."""
    ref_hid, ref_gate = ref_model.forward_blocks(taps, anchors, anchor_toks, embd_table, qat_mode="none")
    ref_logits = mx.stop_gradient(mx.matmul(ref_hid, lm_head.T).astype(mx.float32))
    ref_cap = mx.stop_gradient(SOFTCAP * mx.tanh(ref_logits / SOFTCAP))
    ref_gate = mx.stop_gradient(ref_gate.astype(mx.float32))

    hid, gate = model.forward_blocks(
        taps, anchors, anchor_toks, embd_table, qat_mode=qat_mode, ane_scales=ane_scales
    )
    logits = mx.matmul(hid, lm_head.T).astype(mx.float32)
    s_cap = SOFTCAP * mx.tanh(logits / SOFTCAP)
    s_logp = nn.log_softmax(s_cap, axis=-1)

    logits_sg = mx.stop_gradient(logits)
    top_idx = mx.argpartition(-logits_sg, kth=SEL_TOPK - 1, axis=-1)[..., :SEL_TOPK]
    in_top = mx.any(top_idx == target_toks[:, :, None], axis=-1)
    min_slot = mx.argmin(mx.take_along_axis(logits_sg, top_idx, axis=-1), axis=-1, keepdims=True)
    slot_ar = mx.arange(SEL_TOPK, dtype=mx.int32)[None, None, :]
    cids = mx.where((~in_top[:, :, None]) & (slot_ar == min_slot), target_toks[:, :, None], top_idx)

    p_emb = model.sel_prev[prev_toks].astype(mx.float32)
    s_emb = model.sel_next[cids].astype(mx.float32)

    stu_u_c = mx.take_along_axis(logits, cids, axis=-1)
    stu_corr = mx.sum((p_emb * gate.astype(mx.float32))[:, :, None, :] * s_emb, axis=-1)
    stu_scores = SOFTCAP * mx.tanh((stu_u_c + stu_corr) / SOFTCAP)

    ref_u_c = mx.stop_gradient(mx.take_along_axis(ref_logits, cids, axis=-1))
    ref_corr = mx.stop_gradient(mx.sum((p_emb * ref_gate)[:, :, None, :] * s_emb, axis=-1))
    ref_scores = mx.stop_gradient(SOFTCAP * mx.tanh((ref_u_c + ref_corr) / SOFTCAP))

    ref_logp = nn.log_softmax(ref_cap, axis=-1)
    ref_p = mx.exp(ref_logp)
    kl_u = mx.sum(ref_p * (ref_logp - s_logp), axis=-1)
    anchor_u = mx.mean(mx.sum(kl_u * pos_weights[None, :], axis=-1) / mx.sum(pos_weights))

    ref_c_logp = nn.log_softmax(ref_scores, axis=-1)
    ref_c_p = mx.exp(ref_c_logp)
    stu_c_logp = nn.log_softmax(stu_scores, axis=-1)
    kl_s = mx.sum(ref_c_p * (ref_c_logp - stu_c_logp), axis=-1)
    anchor_s = mx.mean(mx.sum(kl_s * pos_weights[None, :], axis=-1) / mx.sum(pos_weights))
    anchor_loss = anchor_u + sel_weight * anchor_s

    if alpha_target > 0.0:
        t_idx = anchors[:, None] + mx.arange(DBLOCK - 1, dtype=mx.int32)[None, :]
        t_raw = mx.matmul(taps[t_idx, 3 * H:4 * H], lm_head.T).astype(mx.float32)
        t_cap = mx.stop_gradient(SOFTCAP * mx.tanh(t_raw / SOFTCAP))
        t_p = mx.softmax(t_cap, axis=-1)
        s_p = mx.exp(s_logp)
        tv_u = 1.0 - mx.sum(mx.minimum(t_p, s_p), axis=-1)
        target_u = mx.mean(mx.sum(tv_u * pos_weights[None, :], axis=-1) / mx.sum(pos_weights))

        t_c = mx.stop_gradient(mx.take_along_axis(t_cap, cids, axis=-1))
        t_c_p = mx.softmax(t_c, axis=-1)
        stu_c_p = mx.exp(stu_c_logp)
        tv_s = 1.0 - mx.sum(mx.minimum(t_c_p, stu_c_p), axis=-1)
        target_s = mx.mean(mx.sum(tv_s * pos_weights[None, :], axis=-1) / mx.sum(pos_weights))
        target_loss = (target_u + sel_weight * target_s) * 3.0
    else:
        target_loss = mx.array(0.0, dtype=mx.float32)

    total = (1.0 - alpha_target) * anchor_loss + alpha_target * target_loss
    return total, anchor_loss, target_loss


T_USER = 200000
T_MODEL = 200001


def assistant_start_pos(toks: np.ndarray, min_pos: int) -> int:
    """Return the first generated assistant token index (after the final <|message_user|> ... <|message_model|>)."""
    user_idxs = np.where(toks == T_USER)[0]
    if len(user_idxs) > 0:
        last_user = int(user_idxs[-1])
        model_idxs = np.where(toks[last_user + 1:] == T_MODEL)[0]
        if len(model_idxs) > 0:
            # First generated token after <|message_model|> (and <|content_thinking|>/<|content_text|>)
            return max(min_pos, last_user + 1 + int(model_idxs[0]) + 1)
    return min_pos


def evaluate_acceptance(
    model: DFlash2Model,
    seqs: List[Dict[str, np.ndarray]],
    embd_table: mx.array,
    lm_head: mx.array,
    stride: int = 8,
    min_pos: int = 24,
    qat_mode: str = "none",
    use_argmax: bool = False,
    domains: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Exact greedy chain acceptance simulation (d2_select_chain) + top-2 root recall + per-domain metrics."""
    ane_scales = model.compute_ane_scales() if qat_mode == "ane_w4" else None
    tot_blocks = 0
    tot_acc_chain = 0
    pos_hits = np.zeros(DBLOCK - 1, dtype=np.int64)
    unary_top16_hits = 0
    unary_tot = 0
    root_top2_hits = 0
    dom_stats: Dict[str, List[int]] = {}  # domain -> [blocks, acc_sum, root2_sum]

    for si, seq in enumerate(seqs):
        toks = seq["tokens"]
        am = seq["argmax"]
        S = len(toks)
        lo = assistant_start_pos(toks, min_pos)
        if S <= lo + DBLOCK:
            continue
        anchor_list = list(range(lo, S - DBLOCK, stride))
        if not anchor_list:
            continue
        dom = domains[si] if domains is not None else None
        taps_mx = mx.array(seq["taps"], dtype=mx.bfloat16)

        # Chunk anchor evaluation so long val sequences stay bounded in VRAM
        cids_chunks = []
        uval_chunks = []
        gate_chunks = []
        for a0 in range(0, len(anchor_list), 64):
            sub = anchor_list[a0:a0 + 64]
            anchors_mx = mx.array(np.array(sub, dtype=np.int32))
            anchor_toks_mx = mx.array(toks[sub].astype(np.int32))
            hid, gate = model.forward_blocks(
                taps_mx, anchors_mx, anchor_toks_mx, embd_table, qat_mode=qat_mode, ane_scales=ane_scales
            )
            logits = mx.matmul(hid, lm_head.T).astype(mx.float32)  # [b, 7, V]
            top_idx = mx.argpartition(-logits, kth=SEL_TOPK - 1, axis=-1)[..., :SEL_TOPK]
            top_val = mx.take_along_axis(logits, top_idx, axis=-1)
            mx.eval(top_idx, top_val, gate)
            cids_chunks.append(np.array(top_idx))
            uval_chunks.append(np.array(top_val))
            gate_chunks.append(np.array(gate.astype(mx.float32)))

        cids_np = np.concatenate(cids_chunks, axis=0)
        uval_np = np.concatenate(uval_chunks, axis=0)
        gate_np = np.concatenate(gate_chunks, axis=0)

        # Run autoregressive greedy path selection matching d2_select_chain, plus root top-2 tracking
        B = len(anchor_list)
        prev = np.array([toks[a] for a in anchor_list], dtype=np.int32)
        preds = np.zeros((B, DBLOCK - 1), dtype=np.int32)
        root_top2 = np.zeros((B, 2), dtype=np.int32)
        for k in range(DBLOCK - 1):
            p_emb = np.array(model.sel_prev[mx.array(prev)].astype(mx.float32))
            s_emb = np.array(model.sel_next[mx.array(cids_np[:, k, :])].astype(mx.float32))
            corr = np.einsum("bd,bkd->bk", p_emb * gate_np[:, k, :], s_emb)
            raw = uval_np[:, k, :] + corr
            sc = SOFTCAP * np.tanh(raw / SOFTCAP)
            if k == 0:
                order = np.argsort(-sc, axis=-1)
                root_top2[:, 0] = cids_np[np.arange(B), 0, order[:, 0]]
                root_top2[:, 1] = cids_np[np.arange(B), 0, order[:, 1]]
                best_j = order[:, 0]
            else:
                best_j = np.argmax(sc, axis=-1)
            prev = cids_np[np.arange(B), k, best_j]
            preds[:, k] = prev

        for bi, a in enumerate(anchor_list):
            gt = [int(am[a + k]) if (use_argmax and am is not None) else int(toks[a + 1 + k]) for k in range(DBLOCK - 1)]
            acc = 0
            for k in range(DBLOCK - 1):
                if gt[k] in cids_np[bi, k]:
                    unary_top16_hits += 1
                unary_tot += 1
            for k in range(DBLOCK - 1):
                if preds[bi, k] == gt[k]:
                    acc += 1
                    pos_hits[k] += 1
                else:
                    break
            r2 = 1 if (gt[0] == root_top2[bi, 0] or gt[0] == root_top2[bi, 1]) else 0
            root_top2_hits += r2
            tot_acc_chain += acc
            tot_blocks += 1
            if dom is not None:
                ds = dom_stats.setdefault(dom, [0, 0, 0])
                ds[0] += 1
                ds[1] += acc
                ds[2] += r2

    mean_acc = tot_acc_chain / max(tot_blocks, 1)
    by_domain = {
        d: {
            "blocks": v[0],
            "tok_per_pass": 1.0 + v[1] / max(v[0], 1),
            "mean_acc": v[1] / max(v[0], 1),
            "root_top2": v[2] / max(v[0], 1),
        }
        for d, v in sorted(dom_stats.items())
    }
    return {
        "blocks": tot_blocks,
        "tok_per_pass": 1.0 + mean_acc,
        "mean_acc": mean_acc,
        "top16_recall": unary_top16_hits / max(unary_tot, 1),
        "root_top2_recall": root_top2_hits / max(tot_blocks, 1),
        "pos_acc": (pos_hits / max(tot_blocks, 1)).tolist(),
        "by_domain": by_domain,
    }


def format_val_line(step_str: str, tag: str, m: Dict[str, object]) -> str:
    s = (f"[{step_str}] VAL ({tag:6s}): {m['tok_per_pass']:.3f} tok/pass "
         f"(acc={m['mean_acc']:.3f}, top16={m['top16_recall']*100:.1f}%, "
         f"root2={m['root_top2_recall']*100:.1f}%, "
         f"pos={[round(x, 2) for x in m['pos_acc']]})")
    by_d = m.get("by_domain") or {}
    if by_d:
        parts = [f"{d}={v['mean_acc']:.2f}({v['tok_per_pass']:.2f})" for d, v in by_d.items()]
        s += "\n             domains: " + "  ".join(parts)
    return s


def main():
    ap = argparse.ArgumentParser(description="Quant-Aware DFlash 2 Fine-Tuning (Apple Silicon MLX)")
    ap.add_argument("--target", required=True, help="Target Inkling-2-Mini GGUF (for frozen embd + lm_head)")
    ap.add_argument("--drafter", required=True, help="Base DFlash 2 Q8_0 GGUF to fine-tune")
    ap.add_argument("--train-taps", required=True, help="Training INKT0001 taps file from ink-tool taps")
    ap.add_argument("--val-taps", default=None, help="Validation INKT0001 taps file")
    ap.add_argument("--val-meta", default=None, help="Optional val_meta.jsonl for per-domain val metrics")
    ap.add_argument("--out", default=None, help="Output fine-tuned Q8_0 GGUF path")
    ap.add_argument("--steps", type=int, default=200, help="Optimizer steps")
    ap.add_argument("--blocks-per-seq", type=int, default=16, help="Random 8-token blocks sampled per sequence step")
    ap.add_argument("--grad-accum", type=int, default=4, help="Sequences accumulated per optimizer step")
    ap.add_argument("--lr", type=float, default=5e-6, help="Peak learning rate")
    ap.add_argument("--warmup", type=int, default=20, help="Linear warmup steps")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--decay-gamma", type=float, default=0.25, help="Exponential position decay gamma")
    ap.add_argument("--sel-weight", type=float, default=0.5, help="Weight on top-16 selector loss")
    ap.add_argument("--ce-weight", type=float, default=0.2, help="Hard CE weight in target_kl loss")
    ap.add_argument("--tv-weight", type=float, default=0.0, help="Total Variation overlap weight in target_kl loss")
    ap.add_argument("--frontier-boost", type=float, default=0.0, help="Extra weight multiplier at each block's exact greedy chain break frontier k*")
    ap.add_argument("--root2-weight", type=float, default=0.0, help="Extra pos-0 selector CE weight for root top-2 recall")
    ap.add_argument("--kl-temp", type=float, default=1.0, help="Distillation temperature in target_kl loss")
    ap.add_argument("--loss", choices=["target_kl", "kl_anchor", "ce"], default="target_kl",
                    help="Training objective (target_kl recommended)")
    ap.add_argument("--alpha", type=float, default=0.35, help="Target TV adaptation weight in legacy kl_anchor loss")
    ap.add_argument("--mode", choices=["full", "adapters"], default="full",
                    help="full: fc+layers+sel_hid+norms; adapters: fc+enc_norm+sel_hid+out_norm")
    ap.add_argument("--train-selector", action="store_true", help="Also train sparse 200K selector codebooks")
    ap.add_argument("--selector-lr-scale", type=float, default=0.33,
                    help="LR multiplier for sel_prev/sel_next when --train-selector is set")
    ap.add_argument("--qat", choices=["none", "q4", "ane_w4"], default="none",
                    help="Straight-through QAT mode (ane_w4 matches MacBook Neo Stage 3 ANE INT4 + GPU Q4)")
    ap.add_argument("--num-layers", type=int, default=N_LAYERS, help="Student DFlash 2 layer count (e.g. 3 for compact Neo drafter)")
    ap.add_argument("--src-layers", default=None, help="Comma-separated source layer indices to init from (e.g. '0,2,4' or '0,1,3,4')")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--min-pos", type=int, default=24, help="Minimum anchor position (skip system/prompt header)")
    ap.add_argument("--use-argmax", action="store_true", help="Use target prefill argmax instead of sequence tokens")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true", help="Evaluate drafter (BF16, Q4, ANE-W4) and exit")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    mx.random.seed(args.seed)

    embd_table, lm_head = load_target_embd_and_lmhead(args.target)
    model = DFlash2Model(num_layers=args.num_layers)
    t0 = time.time()
    if args.src_layers:
        src_ids = [int(x) for x in args.src_layers.split(",")]
        assert len(src_ids) == args.num_layers, f"--src-layers length {len(src_ids)} != --num-layers {args.num_layers}"
    else:
        _, hdr_tensors = parse_gguf_header(args.drafter)
        src_n_layers = sum(1 for k in hdr_tensors if k.endswith(".attn_norm.weight") and k.startswith("blk."))
        if src_n_layers == args.num_layers:
            src_ids = list(range(args.num_layers))
        elif args.num_layers == 3 and src_n_layers >= 5:
            src_ids = [0, 2, 4]
        elif args.num_layers == 4 and src_n_layers >= 5:
            src_ids = [0, 1, 3, 4]
        else:
            src_ids = list(range(args.num_layers))
    model.load_from_gguf(args.drafter, train_selector=args.train_selector, src_layer_indices=src_ids)
    print(f"Loaded {args.num_layers}-layer DFlash 2 drafter from {args.drafter} (init layers {src_ids}) in {time.time() - t0:.2f}s", flush=True)

    train_seqs = load_taps_file(args.train_taps)
    val_seqs = load_taps_file(args.val_taps) if args.val_taps else train_seqs[:max(1, len(train_seqs) // 10)]
    val_domains = load_val_domains(args.val_taps, args.val_meta, len(val_seqs))
    print(f"Loaded {len(train_seqs)} train seqs ({sum(len(s['tokens']) for s in train_seqs)} toks), "
          f"{len(val_seqs)} val seqs ({sum(len(s['tokens']) for s in val_seqs)} toks)"
          + (f", domains={sorted(set(val_domains))}" if val_domains else ""), flush=True)

    qat_mode = args.qat
    base_metrics = evaluate_acceptance(
        model, val_seqs, embd_table, lm_head, min_pos=args.min_pos, qat_mode="none",
        use_argmax=args.use_argmax, domains=val_domains
    )
    print(format_val_line("Step    0", "BF16", base_metrics), flush=True)
    q4_m = evaluate_acceptance(
        model, val_seqs, embd_table, lm_head, min_pos=args.min_pos, qat_mode="q4",
        use_argmax=args.use_argmax, domains=val_domains
    )
    print(format_val_line("Step    0", "Q4", q4_m), flush=True)
    ane_m = evaluate_acceptance(
        model, val_seqs, embd_table, lm_head, min_pos=args.min_pos, qat_mode="ane_w4",
        use_argmax=args.use_argmax, domains=val_domains
    )
    print(format_val_line("Step    0", "ANE-W4", ane_m), flush=True)
    if args.eval_only:
        return

    assert args.out, "--out is required when training"
    if args.mode == "adapters":
        model.freeze()
        model.unfreeze(keys=["fc", "enc_norm", "sel_hid", "out_norm"], recurse=True)
        print("Adapter mode: training fc + enc_norm + sel_hid + out_norm only", flush=True)
    elif not args.train_selector:
        model.freeze(keys=["sel_prev", "sel_next"], recurse=False)
        print(f"Full dense mode: frozen sparse 200K selector codebooks; training fc + {args.num_layers} layers + sel_hid + norms", flush=True)
    else:
        print(f"Full + selector mode: training all weights (selector LR scale = {args.selector_lr_scale})", flush=True)

    ref_model = None
    if args.loss == "kl_anchor":
        ref_model = DFlash2Model()
        ref_model.load_from_gguf(args.drafter, train_selector=False)
        ref_model.freeze()
        print(f"Loaded frozen BF16 reference drafter for legacy KL-anchored distillation (alpha={args.alpha:.2f})", flush=True)
    elif args.loss == "target_kl":
        print(f"Direct Target-KL distillation (ce={args.ce_weight:.2f}, tv={args.tv_weight:.2f}, "
              f"frontier={args.frontier_boost:.2f}, root2={args.root2_weight:.2f}, T={args.kl_temp:.2f}, "
              f"sel={args.sel_weight:.2f}, decay_gamma={args.decay_gamma:.2f}, qat={qat_mode})", flush=True)

    pos_weights = mx.array([math.exp(-args.decay_gamma * k) for k in range(DBLOCK - 1)], dtype=mx.float32)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * float(step + 1) / max(1, args.warmup)
        prog = float(step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=lr_at(0), weight_decay=args.weight_decay)
    sel_optimizer = (
        optim.AdamW(learning_rate=lr_at(0) * args.selector_lr_scale, weight_decay=args.weight_decay)
        if (args.train_selector and args.selector_lr_scale != 1.0) else None
    )

    def loss_fn(model, taps, anchors, anchor_toks, prev_toks, target_toks, ane_scales):
        if args.loss == "target_kl":
            tot, u_l, s_l = dflash2_target_kl_loss(
                model, taps, anchors, anchor_toks, prev_toks, target_toks,
                embd_table, lm_head, pos_weights,
                sel_weight=args.sel_weight, ce_weight=args.ce_weight,
                tv_weight=args.tv_weight, frontier_boost=args.frontier_boost,
                root2_weight=args.root2_weight, kl_temp=args.kl_temp,
                qat_mode=qat_mode, ane_scales=ane_scales,
            )
            return tot, (u_l, s_l)
        if args.loss == "kl_anchor":
            tot, a_l, t_l = dflash2_kl_anchor_loss(
                model, ref_model, taps, anchors, anchor_toks, prev_toks, target_toks,
                embd_table, lm_head, pos_weights,
                alpha_target=args.alpha, sel_weight=args.sel_weight,
                qat_mode=qat_mode, ane_scales=ane_scales,
            )
            return tot, (a_l, t_l)
        tot, bl, sl = dflash2_loss(
            model, taps, anchors, anchor_toks, prev_toks, target_toks,
            embd_table, lm_head, pos_weights, sel_weight=args.sel_weight,
            qat_mode=qat_mode, ane_scales=ane_scales,
        )
        return tot, (bl, sl)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    valid_train = [
        (s, assistant_start_pos(s["tokens"], args.min_pos))
        for s in train_seqs
        if len(s["tokens"]) > assistant_start_pos(s["tokens"], args.min_pos) + DBLOCK + 2
    ]
    assert valid_train, "No training sequences long enough!"

    init_m = ane_m if qat_mode == "ane_w4" else (q4_m if qat_mode == "q4" else base_metrics)
    best_tpp = float(init_m["tok_per_pass"])
    best_weights = None
    eval_tag = "ANE-W4" if qat_mode == "ane_w4" else ("Q4" if qat_mode == "q4" else "BF16")

    t_start = time.time()
    for step in range(1, args.steps + 1):
        cur_lr = lr_at(step - 1)
        optimizer.learning_rate = cur_lr
        if sel_optimizer is not None:
            sel_optimizer.learning_rate = cur_lr * args.selector_lr_scale

        # Refresh exact ANE-W4 per-row MSE scales once per optimizer step (shared across grad_accum microbatches)
        ane_scales = model.compute_ane_scales() if qat_mode == "ane_w4" else None

        accum_grads = None
        step_tot = 0.0
        step_bl = 0.0
        step_sl = 0.0

        for _ in range(args.grad_accum):
            seq, lo = valid_train[int(rng.integers(0, len(valid_train)))]
            toks = seq["tokens"]
            am = seq["argmax"]
            S = len(toks)
            hi = S - DBLOCK
            n_b = min(args.blocks_per_seq, hi - lo)
            anchors_np = np.sort(rng.choice(np.arange(lo, hi, dtype=np.int32), size=n_b, replace=False))
            anchor_toks_np = toks[anchors_np]
            target_np = np.stack([
                [int(am[a + k]) if (args.use_argmax and am is not None) else int(toks[a + 1 + k]) for k in range(DBLOCK - 1)]
                for a in anchors_np
            ], axis=0).astype(np.int32)
            prev_np = np.concatenate([anchor_toks_np[:, None], target_np[:, :-1]], axis=1).astype(np.int32)

            taps_mx = mx.array(seq["taps"], dtype=mx.bfloat16)
            (loss_v, (bl_v, sl_v)), grads = loss_and_grad(
                model, taps_mx, mx.array(anchors_np), mx.array(anchor_toks_np),
                mx.array(prev_np), mx.array(target_np), ane_scales
            )
            mx.eval(loss_v, bl_v, sl_v, grads)
            step_tot += float(loss_v)
            step_bl += float(bl_v)
            step_sl += float(sl_v)
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)

        inv_ga = 1.0 / float(args.grad_accum)
        accum_grads = tree_map(lambda g: g * inv_ga, accum_grads)
        sq_norms = [mx.sum(g.astype(mx.float32) ** 2) for _, g in tree_flatten(accum_grads)]
        gnorm = mx.sqrt(mx.sum(mx.stack(sq_norms)))
        clip_scale = mx.minimum(1.0, 1.0 / (gnorm + 1e-6))
        accum_grads = tree_map(lambda g: g * clip_scale.astype(g.dtype), accum_grads)

        if sel_optimizer is not None:
            sel_grads = {k: accum_grads[k] for k in ("sel_prev", "sel_next") if k in accum_grads}
            main_grads = {k: v for k, v in accum_grads.items() if k not in ("sel_prev", "sel_next")}
            optimizer.update(model, main_grads)
            if sel_grads:
                sel_optimizer.update(model, sel_grads)
            mx.eval(model.parameters(), optimizer.state, sel_optimizer.state)
        else:
            optimizer.update(model, accum_grads)
            mx.eval(model.parameters(), optimizer.state)

        if step % 10 == 0 or step == 1:
            dt = time.time() - t_start
            l1, l2 = (
                ("anchor", "target") if args.loss == "kl_anchor"
                else ("unary", "sel") if args.loss == "target_kl"
                else ("base", "sel")
            )
            print(f"[Step {step:4d}/{args.steps}] loss={step_tot*inv_ga:.4f} "
                  f"({l1}={step_bl*inv_ga:.4f}, {l2}={step_sl*inv_ga:.4f}, gnorm={float(gnorm):.2f}) "
                  f"lr={cur_lr:.2e} ({step/dt:.2f} step/s)", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate_acceptance(
                model, val_seqs, embd_table, lm_head, min_pos=args.min_pos,
                qat_mode=qat_mode, use_argmax=args.use_argmax, domains=val_domains
            )
            print(format_val_line(f"Step {step:4d}", eval_tag, m), flush=True)
            if float(m["tok_per_pass"]) > best_tpp:
                best_tpp = float(m["tok_per_pass"])
                best_weights = model.to_gguf_dict()
                print(f"  -> New best VAL ({eval_tag}): {best_tpp:.3f} tok/pass (acc={m['mean_acc']:.3f}, root2={m['root_top2_recall']*100:.1f}%)! Exporting checkpoint...", flush=True)
                export_dflash2_gguf(args.drafter, args.out, best_weights, num_layers=args.num_layers)

    if best_weights is None:
        best_weights = model.to_gguf_dict()
        print(f"Exporting final {args.num_layers}-layer Q8_0 GGUF -> {args.out} (best val={best_tpp:.3f} tok/pass)...", flush=True)
        export_dflash2_gguf(args.drafter, args.out, best_weights, num_layers=args.num_layers)
    print(f"Done! Best checkpoint at {args.out} ({os.path.getsize(args.out) / (1024*1024):.1f} MiB, best VAL {eval_tag}={best_tpp:.3f} tok/pass)", flush=True)


if __name__ == "__main__":
    main()
