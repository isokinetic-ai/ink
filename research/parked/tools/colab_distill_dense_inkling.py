#!/usr/bin/env python3
"""
Colab H100/A100 PyTorch/CUDA Distillation for Path A: Unrolled-Core Dense Inkling-2-Mini.

Distills the unpruned 128-expert looped Inkling-2-Mini teacher (`mlx-community/Inkling-2-Mini-oQ4e-mtp`)
directly into a 100% dense ANE-native Inkling (FF=4608, 48 unique SwiGLU FFNs, preserving Inkling's
pretrained attention, short convs, attention-residual mix, loop controllers, embeddings, and lm_head).

Key features:
  - Loads the 16.2 GB public HF teacher (`mlx-community/Inkling-2-Mini-oQ4e-mtp`) directly in VRAM
    (~15.5 GB total: BF16 dense/embed/lm_head + native NVFP4 L00..L19 + Affine-4 L20..L23).
  - Student shares the teacher's frozen embed/lm_head/attn base weights (zero duplicate VRAM).
  - Built-in `--verify-teacher` gate checks PyTorch teacher vs MLX `val_teacher.npz` before training.
  - Streams a balanced multi-domain corpus from HuggingFace (FineWeb-Edu, Cosmopedia, Python/Code,
    FineMath, Glaive Function-Calling / UltraChat) packed into fixed-length sequences.
  - Chunked Top-64 KL + 12-tap normalized hidden-state MSE + CE anchor + optional ANE W4 STE QAT.
  - Saves checkpoints 100% compatible with local MLX (`research/parked/tools/distill_dense_inkling.py`).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import pathlib
import queue
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

_NVFP4_DENOM = 448.0 * 6.0
_FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


# ---------------------------------------------------------------------------
# Low-level Inkling-2-Mini math primitives (1:1 parity with omlx/patches/inkling2)
# ---------------------------------------------------------------------------
def host_ram_gb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return 0.0


def trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def probe_grouped_mm(device: torch.device) -> bool:
    """Verify native CUTLASS torch._grouped_mm works cleanly on this GPU (incl. empty groups)."""
    if device.type != "cuda" or not hasattr(torch, "_grouped_mm"):
        return False
    try:
        with torch.no_grad():
            x = torch.randn((10, 2304), dtype=torch.bfloat16, device=device)
            w = torch.randn((4, 2304, 2304), dtype=torch.bfloat16, device=device)
            offs = torch.tensor([3, 3, 7, 10], dtype=torch.int32, device=device)
            y = torch._grouped_mm(x, w.transpose(1, 2), offs=offs)
            ref = torch.cat([
                F.linear(x[0:3], w[0]),
                F.linear(x[3:3], w[1]),
                F.linear(x[3:7], w[2]),
                F.linear(x[7:10], w[3]),
            ], dim=0)
            err = float((y.float() - ref.float()).abs().max().item())
            return math.isfinite(err) and err < 0.25
    except Exception as e:
        print(f"[moe] torch._grouped_mm probe skipped ({e}); using batched F.linear fallback", flush=True)
        return False


def unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def rms_norm_w(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return unit_rms(x, eps) * w.float()


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def l2_clip(x: torch.Tensor, scale: torch.Tensor | float, threshold: float) -> torch.Tensor:
    xf = x.float() * (scale.float() if isinstance(scale, torch.Tensor) else float(scale))
    norm = torch.sqrt((xf * xf).sum(dim=-1, keepdim=True))
    return (xf * torch.clamp(threshold / (norm + 1e-6), max=1.0)).to(x.dtype)


def softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, gcap: float = 4.0, ucap: float = 25.0) -> torch.Tensor:
    gf = gate.float()
    uf = up.float()
    out = (torch.tanh(gf / gcap) * gcap) * torch.sigmoid(gf) * (torch.tanh(uf / ucap) * ucap)
    return out.to(gate.dtype)


def attn_res_mix(blocks: list[torch.Tensor], partial_n: torch.Tensor, query: torch.Tensor, scale: float) -> torch.Tensor:
    """blocks: list of [B, L, H] FP32 unit-RMS; partial_n: [B, L, H] FP32; query: [Q, H] FP32 -> [B, L, Q, H] FP32."""
    src = torch.stack([*blocks, partial_n], dim=-2)  # [B, L, NS, H]
    logits = torch.matmul(src, query.float().t()) * scale  # [B, L, NS, Q]
    w = F.softmax(logits, dim=-2)
    return torch.matmul(w.transpose(-1, -2), src)  # [B, L, Q, H]


def mix_messages(x: torch.Tensor, message: torch.Tensor, down: torch.Tensor, gain_forget: torch.Tensor) -> torch.Tensor:
    """x, message: [N, B, L, H] FP32; down: [N, 2, H, r]; gain_forget: [N, r, 2H] -> [N, B, L, H] FP32."""
    n, b, length, hidden = x.shape
    rows = b * length
    z = torch.stack([unit_rms(x), unit_rms(message)], dim=1).to(torch.bfloat16).float()
    z = z.reshape(2 * n, rows, hidden)
    d = down.float().reshape(2 * n, hidden, -1)
    low = torch.bmm(z, d).reshape(n, 2, rows, -1).sum(dim=1).to(torch.bfloat16).float()
    gates = torch.bmm(low, gain_forget.float()).reshape(n, b, length, 2 * hidden)
    gain = torch.tanh(gates[..., :hidden])
    forget = torch.tanh(gates[..., hidden:])
    return (1.0 - forget) * x + gain * message


def static_conv(x: torch.Tensor, w: torch.Tensor, scale: float) -> torch.Tensor:
    """Depthwise causal conv with zero initial state. x: [B, L, C], w: [C, 4] (w[:, 3] = current token)."""
    xf = x.float()
    wf = w.float()
    k = wf.shape[-1]
    xp = F.pad(xf, (0, 0, k - 1, 0))
    length = xf.shape[1]
    out = wf[:, 0] * xp[:, 0:length]
    for j in range(1, k):
        out = out + wf[:, j] * xp[:, j : j + length]
    out = (out.to(w.dtype).float() + xf) * scale
    return out.to(x.dtype)


def dynamic_conv(x: torch.Tensor, dyn: torch.Tensor, static_w: torch.Tensor, heads: int, scale: float) -> torch.Tensor:
    """Per-token taps static_w[lag] + dyn[head, lag] over k/v channels. x: [B, L, C], static_w: [4, C]."""
    xf = x.float()
    b, length, c = xf.shape
    k = static_w.shape[0]
    xp = F.pad(xf, (0, 0, k - 1, 0))
    dyn_f = dyn.float().reshape(b, length, heads, 1, k)
    sw = static_w.float()
    out = None
    for lag in range(k):
        start = k - 1 - lag
        window = xp[:, start : start + length].reshape(b, length, heads, c // heads)
        tap = sw[lag].reshape(heads, c // heads) + dyn_f[..., lag]
        term = window * tap
        out = term if out is None else out + term
    return ((out.reshape(b, length, c) + xf) * scale).to(x.dtype)


def banded_sink_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    window: int,
) -> torch.Tensor:
    """Exact Inkling-2 banded relative-bias attention with per-query zero-value sink.

    q: [B, HQ, L, D], k/v: [B, HKV, L, D], rel: [B, L, HQ, R], sink: [B, L, HQ] -> [B, HQ, L, D]
    """
    b, hq, length, d = q.shape
    hkv = k.shape[1]
    r = rel.shape[-1]
    zero = torch.zeros((b, hkv, 1, d), dtype=k.dtype, device=k.device)
    kz = torch.cat([zero, k], dim=2)
    vz = torch.cat([zero, v], dim=2)
    if hkv != hq:
        rep = hq // hkv
        kz = kz.repeat_interleave(rep, dim=1)
        vz = vz.repeat_interleave(rep, dim=1)

    idx = torch.arange(length, device=q.device)
    dist = idx[:, None] - idx[None, :]  # [L, L]
    rel_t = rel.transpose(1, 2)  # [B, HQ, L, R]
    gidx = dist.clamp(0, r - 1).view(1, 1, length, length).expand(b, hq, length, length)
    bias = torch.gather(rel_t, dim=-1, index=gidx)

    vis = dist >= 0
    if window > 0:
        vis = vis & (dist < window)
    neg = torch.tensor(float("-inf"), dtype=q.dtype, device=q.device)
    near_mask = torch.where(vis.view(1, 1, length, length), torch.where((dist < r).view(1, 1, length, length), bias, 0.0).to(q.dtype), neg)
    sink_col = sink.transpose(1, 2).unsqueeze(-1).to(q.dtype)  # [B, HQ, L, 1]
    mask = torch.cat([sink_col, near_mask], dim=-1)  # [B, HQ, L, L+1]
    return F.scaled_dot_product_attention(q, kz, vz, attn_mask=mask, scale=scale)


# ---------------------------------------------------------------------------
# Checkpoint Loader (MLX oQ4e-mtp safetensors -> PyTorch CUDA)
# ---------------------------------------------------------------------------
def dequant_mlx_affine8(w_u32: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Dequantize MLX 8-bit affine tensor [O, I/4] uint32 -> [O, I] bf16."""
    out_dim = w_u32.shape[0]
    # View raw little-endian bytes of uint32 as uint8
    w_u8 = w_u32.contiguous().view(torch.uint8).reshape(out_dim, -1, group_size)
    dq = w_u8.float() * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
    return dq.reshape(out_dim, -1).to(torch.bfloat16)


class QuantizedExpertBank(nn.Module):
    """Holds one layer's 128 routed experts in compact NVFP4 (L00..L19) or Affine-4 (L20..L23).

    Supports storing quantized weights on GPU VRAM or pinned CPU RAM (streaming small chunks on demand).
    """

    def __init__(self, mode: str, weight_u32: torch.Tensor, scales: torch.Tensor,
                 biases: torch.Tensor | None = None, global_scale: torch.Tensor | None = None,
                 compute_device: torch.device | None = None, pin_cpu: bool = False):
        super().__init__()
        self.mode = mode  # "nvfp4" or "affine4"
        dev = compute_device or weight_u32.device

        def _prep(t: torch.Tensor) -> torch.Tensor:
            return t.contiguous()

        self.register_buffer("weight_u8", _prep(weight_u32.contiguous().view(torch.uint8)), persistent=False)
        if mode == "nvfp4":
            self.register_buffer("scales_u8", _prep(scales), persistent=False)
            self.register_buffer("post_scale", _prep(global_scale.float() / _NVFP4_DENOM), persistent=False)
            lut_pairs = [[_FP4_E2M1_LUT[b & 0x0F], _FP4_E2M1_LUT[b >> 4]] for b in range(256)]
        else:
            self.register_buffer("scales_bf16", _prep(scales.to(torch.bfloat16)), persistent=False)
            self.register_buffer("biases_bf16", _prep(biases.to(torch.bfloat16)), persistent=False)
            lut_pairs = [[float(b & 0x0F), float(b >> 4)] for b in range(256)]
        # 1 KB L1-resident byte->(lo,hi) BF16 LUT on compute_device: unpacks 2 nibbles in 1 kernel with zero int64 temporaries!
        self.register_buffer("lut256", torch.tensor(lut_pairs, dtype=torch.bfloat16, device=dev), persistent=False)

    @torch.no_grad()
    def dequant_slice(self, c0: int, c1: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Zero-sync, zero-CPU-alloc contiguous slice dequantization [c0:c1] -> ([K, O, I] bf16 on GPU, optional [K] fp32)."""
        dev = self.lut256.device
        wu = self.weight_u8[c0:c1]  # ZERO-COPY contiguous view on CPU or GPU!
        if wu.device != dev:
            wu = wu.to(dev, non_blocking=True)
        k, o, half_i = wu.shape
        vals = F.embedding(wu.to(torch.int32), self.lut256)
        if self.mode == "nvfp4":
            vals = vals.reshape(k, o, -1, 16)
            sc = self.scales_u8[c0:c1]
            if sc.device != dev:
                sc = sc.to(dev, non_blocking=True)
            sc = sc.view(torch.float8_e4m3fn).to(torch.bfloat16)
            w = (vals * sc.unsqueeze(-1)).reshape(k, o, half_i * 2)
            ps = self.post_scale[c0:c1]
            if ps.device != dev:
                ps = ps.to(dev, non_blocking=True)
            return w, ps
        else:
            vals = vals.reshape(k, o, -1, 64)
            sc = self.scales_bf16[c0:c1]
            bi = self.biases_bf16[c0:c1]
            if sc.device != dev:
                sc = sc.to(dev, non_blocking=True)
                bi = bi.to(dev, non_blocking=True)
            w = (vals * sc.unsqueeze(-1) + bi.unsqueeze(-1)).reshape(k, o, half_i * 2)
            return w, None

    @torch.no_grad()
    def dequant_subset(self, e_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dequantize selected experts [K] -> ([K, O, I] bf16 on compute_device, optional [K] fp32 post_scale)."""
        dev = self.lut256.device
        idx = e_ids if e_ids.device == self.weight_u8.device else e_ids.to(self.weight_u8.device)
        wu = self.weight_u8[idx]  # [K, O, I/2] uint8
        if wu.device != dev:
            wu = wu.to(dev, non_blocking=True)
        k, o, half_i = wu.shape
        vals = F.embedding(wu.to(torch.int32), self.lut256)  # [K, O, I/2, 2] bf16
        if self.mode == "nvfp4":
            vals = vals.reshape(k, o, -1, 16)
            sc = self.scales_u8[idx]
            if sc.device != dev:
                sc = sc.to(dev, non_blocking=True)
            sc = sc.view(torch.float8_e4m3fn).to(torch.bfloat16)
            w = (vals * sc.unsqueeze(-1)).reshape(k, o, half_i * 2)
            ps = self.post_scale[idx]
            if ps.device != dev:
                ps = ps.to(dev, non_blocking=True)
            return w, ps
        else:
            vals = vals.reshape(k, o, -1, 64)
            sc = self.scales_bf16[idx]
            bi = self.biases_bf16[idx]
            if sc.device != dev:
                sc = sc.to(dev, non_blocking=True)
                bi = bi.to(dev, non_blocking=True)
            w = (vals * sc.unsqueeze(-1) + bi.unsqueeze(-1)).reshape(k, o, half_i * 2)
            return w, None


class SafetensorShardReader:
    def __init__(self, model_dir: pathlib.Path):
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.wmap: dict[str, str] = idx["weight_map"]
        self._cur_shard: str | None = None
        self._cur_handle: Any = None

    def get(self, key: str) -> torch.Tensor:
        shard = self.wmap[key]
        if shard != self._cur_shard:
            self._cur_handle = safe_open(str(self.model_dir / shard), framework="pt", device="cpu")
            self._cur_shard = shard
        return self._cur_handle.get_tensor(key)

    def has(self, key: str) -> bool:
        return key in self.wmap

    def close(self):
        self._cur_handle = None
        self._cur_shard = None


@dataclass
class InklingCfg:
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window_size: int = 1024
    sconv_kernel_size: int = 4
    n_layers_per_attn_res_block: int = 6
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    final_logit_softcapping: float = 30.0
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    rms_norm_eps: float = 1e-6
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64
    local_layer_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22)

    def is_sliding(self, i: int) -> bool:
        return i in self.local_layer_ids

    def schedule(self, passes: int | None = None) -> list[tuple[int, int]]:
        p = self.num_passes if passes is None else passes
        core = range(self.core_start, self.core_end)
        return [(i, 0) for i in range(self.core_start)] + [(i, pp) for pp in range(p) for i in core] + [(i, 0) for i in range(self.core_end, self.num_hidden_layers)]


# ---------------------------------------------------------------------------
# Frozen Base Weights (shared by Teacher & Student to save VRAM!)
# ---------------------------------------------------------------------------
class SharedInklingBase(nn.Module):
    """Holds all non-expert frozen weights of Inkling-2-Mini in BF16/FP32 on GPU (~1.5 GB)."""

    def __init__(self, cfg: InklingCfg, reader: SafetensorShardReader, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.register_buffer(
            "embed_w",
            dequant_mlx_affine8(reader.get("model.embed.weight"), reader.get("model.embed.scales"), reader.get("model.embed.biases")).to(device),
            persistent=False,
        )
        self.register_buffer("embed_norm_w", reader.get("model.embed_norm.weight").float().to(device), persistent=False)
        self.register_buffer(
            "lm_head_w",
            dequant_mlx_affine8(reader.get("lm_head.weight"), reader.get("lm_head.scales"), reader.get("lm_head.biases")).to(device),
            persistent=False,
        )
        self.register_buffer("final_query", reader.get("model.final_input.query").float().to(device), persistent=False)
        self.register_buffer("norm_w", reader.get("model.norm.weight").float().to(device), persistent=False)
        vb = torch.where(torch.arange(cfg.vocab_size) < cfg.unpadded_vocab_size, 0.0, float("-inf")).float().to(device)
        self.register_buffer("vocab_bias", vb, persistent=False)

        self.layers = nn.ModuleList()
        for i in range(cfg.num_hidden_layers):
            pre = f"model.layers.{i}."
            mod = nn.Module()
            sliding = cfg.is_sliding(i)
            mod.sliding = sliding
            if i > 0:
                mod.register_buffer("attn_query", reader.get(pre + "attn_input.query").float().to(device), persistent=False)
            mod.register_buffer("mlp_query", reader.get(pre + "mlp_input.query").float().to(device), persistent=False)
            if cfg.core_start <= i < cfg.core_end:
                mod.register_buffer("loop_query", reader.get(pre + "loop_message.query").float().to(device), persistent=False)
                mod.register_buffer("loop_down", reader.get(pre + "loop_down").float().to(device), persistent=False)
                mod.register_buffer("loop_gain_forget", reader.get(pre + "loop_gain_forget").float().to(device), persistent=False)
            if sliding:
                mod.register_buffer("in_proj_w", dequant_mlx_affine8(reader.get(pre + "attn.in_proj.weight"), reader.get(pre + "attn.in_proj.scales"), reader.get(pre + "attn.in_proj.biases")).to(device), persistent=False)
                mod.register_buffer("k_conv", reader.get(pre + "attn.k_conv").to(device), persistent=False)
                mod.register_buffer("v_conv", reader.get(pre + "attn.v_conv").to(device), persistent=False)
                mod.register_buffer("attn_norm_w", reader.get(pre + "attn_norm.weight").float().to(device), persistent=False)
            else:
                for p in ("q_proj", "k_proj", "v_proj"):
                    mod.register_buffer(f"{p}_w", dequant_mlx_affine8(reader.get(pre + f"attn.{p}.weight"), reader.get(pre + f"attn.{p}.scales"), reader.get(pre + f"attn.{p}.biases")).to(device), persistent=False)
                mod.register_buffer("k_static", reader.get(pre + "attn.k_static").to(device), persistent=False)
                mod.register_buffer("v_static", reader.get(pre + "attn.v_static").to(device), persistent=False)
                for n in ("q", "k", "v"):
                    mod.register_buffer(f"{n}_input_norm_w", reader.get(pre + f"{n}_input_norm.weight").float().to(device), persistent=False)
            mod.register_buffer("o_proj_w", dequant_mlx_affine8(reader.get(pre + "attn.o_proj.weight"), reader.get(pre + "attn.o_proj.scales"), reader.get(pre + "attn.o_proj.biases")).to(device), persistent=False)
            mod.register_buffer("q_scale", reader.get(pre + "attn.q_scale").to(device), persistent=False)
            mod.register_buffer("r_scale", reader.get(pre + "attn.r_scale").to(device), persistent=False)
            mod.register_buffer("rel_proj", reader.get(pre + "attn.rel_proj").to(device), persistent=False)
            mod.register_buffer("attn_conv", reader.get(pre + "attn_conv").to(device), persistent=False)
            mod.register_buffer("mlp_conv", reader.get(pre + "mlp_conv").to(device), persistent=False)
            mod.register_buffer("mlp_norm_w", reader.get(pre + "mlp_norm.weight").float().to(device), persistent=False)
            self.layers.append(mod)


# ---------------------------------------------------------------------------
# Unpruned 128-Expert Teacher (Online Forward on GPU, ~13.5 GB Experts)
# ---------------------------------------------------------------------------
class Inkling2Teacher(nn.Module):
    def __init__(self, base: SharedInklingBase, reader: SafetensorShardReader, device: torch.device,
                 expert_chunk: int = 8, offload_outer: bool = False):
        super().__init__()
        self.base = base
        self.cfg = base.cfg
        self.expert_chunk = expert_chunk
        self.use_grouped_mm = probe_grouped_mm(device)
        print(f"[moe] Teacher MoE kernel: {'CUTLASS torch._grouped_mm' if self.use_grouped_mm else 'batched F.linear'} (expert_chunk={expert_chunk})", flush=True)
        self.router_w = nn.ParameterList()
        self.router_b = nn.ParameterList()
        self.w13_banks = nn.ModuleList()
        self.w2_banks = nn.ModuleList()

        for i in range(self.cfg.num_hidden_layers):
            pre = f"model.layers.{i}.mlp."
            self.router_w.append(nn.Parameter(reader.get(pre + "router_weight").float().to(device), requires_grad=False))
            self.router_b.append(nn.Parameter(reader.get(pre + "router_bias").float().to(device), requires_grad=False))
            is_core = (self.cfg.core_start <= i < self.cfg.core_end)
            bdev = device if (is_core or not offload_outer) else torch.device("cpu")
            pin = (bdev.type == "cpu" and device.type == "cuda")
            is_nvfp4 = reader.has(pre + "experts.w13.global_scale")
            if is_nvfp4:
                self.w13_banks.append(QuantizedExpertBank(
                    "nvfp4",
                    reader.get(pre + "experts.w13.weight").to(bdev),
                    reader.get(pre + "experts.w13.scales").to(bdev),
                    global_scale=reader.get(pre + "experts.w13.global_scale").to(bdev),
                    compute_device=device,
                    pin_cpu=pin,
                ))
                self.w2_banks.append(QuantizedExpertBank(
                    "nvfp4",
                    reader.get(pre + "experts.w2.weight").to(bdev),
                    reader.get(pre + "experts.w2.scales").to(bdev),
                    global_scale=reader.get(pre + "experts.w2.global_scale").to(bdev),
                    compute_device=device,
                    pin_cpu=pin,
                ))
            else:
                self.w13_banks.append(QuantizedExpertBank(
                    "affine4",
                    reader.get(pre + "experts.w13.weight").to(bdev),
                    reader.get(pre + "experts.w13.scales").to(bdev),
                    biases=reader.get(pre + "experts.w13.biases").to(bdev),
                    compute_device=device,
                    pin_cpu=pin,
                ))
                self.w2_banks.append(QuantizedExpertBank(
                    "affine4",
                    reader.get(pre + "experts.w2.weight").to(bdev),
                    reader.get(pre + "experts.w2.scales").to(bdev),
                    biases=reader.get(pre + "experts.w2.biases").to(bdev),
                    compute_device=device,
                    pin_cpu=pin,
                ))

    @torch.no_grad()
    def _run_moe(self, li: int, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])  # [T, H] bf16
        logits = torch.matmul(flat.float(), self.router_w[li].t())
        scores = torch.sigmoid(logits)
        inds = torch.topk(scores + self.router_b[li], k=self.cfg.num_experts_per_tok, dim=-1).indices  # [T, 8]
        wts = torch.gather(scores, -1, inds)
        wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20) * self.cfg.route_scale  # [T, 8] fp32

        # Group-sort token assignments by expert ID for big Tensor-Core GEMMs!
        n_tok, top_k = inds.shape
        flat_e = inds.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        tok_idx = order // top_k
        sorted_w = wts.reshape(-1)[order]

        counts = torch.bincount(sorted_e, minlength=self.cfg.n_routed_experts)
        offsets = torch.zeros(self.cfg.n_routed_experts + 1, dtype=torch.long, device=x.device)
        offsets[1:] = torch.cumsum(counts, dim=0)
        offsets_cpu = offsets.tolist()

        # Gather all token inputs ONCE into expert-sorted contiguous layout!
        flat_sorted = flat[tok_idx]
        out_f32 = torch.zeros((n_tok, shape[-1]), dtype=torch.float32, device=x.device)
        w13_bank = self.w13_banks[li]
        w2_bank = self.w2_banks[li]
        n_exp = self.cfg.n_routed_experts

        for c0 in range(0, n_exp, self.expert_chunk):
            c1 = min(n_exp, c0 + self.expert_chunk)
            cs0, cs1 = offsets_cpu[c0], offsets_cpu[c1]
            if cs1 == cs0:
                continue
            w13_c, s13_c = w13_bank.dequant_slice(c0, c1)
            w2_c, s2_c = w2_bank.dequant_slice(c0, c1)
            chunk_counts = counts[c0:c1]

            if self.use_grouped_mm:
                offs_c = (offsets[c0 + 1 : c1 + 1] - cs0).to(torch.int32)
                y = torch._grouped_mm(flat_sorted[cs0:cs1], w13_c.transpose(1, 2), offs=offs_c)
                if s13_c is not None:
                    s13_tok = torch.repeat_interleave(s13_c, chunk_counts).to(y.dtype)
                    y = y * s13_tok.unsqueeze(-1)
                act = softcapped_swiglu(y[:, 0::2], y[:, 1::2], self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)
                z = torch._grouped_mm(act, w2_c.transpose(1, 2), offs=offs_c).float()
            else:
                ys = []
                active_spans = []
                pos = 0
                for ci in range(c1 - c0):
                    s0, s1 = offsets_cpu[c0 + ci], offsets_cpu[c0 + ci + 1]
                    if s1 == s0:
                        continue
                    ys.append(F.linear(flat_sorted[s0:s1], w13_c[ci]))
                    active_spans.append((ci, pos, pos + (s1 - s0)))
                    pos += (s1 - s0)
                y = torch.cat(ys, dim=0)
                if s13_c is not None:
                    s13_tok = torch.repeat_interleave(s13_c, chunk_counts).to(y.dtype)
                    y = y * s13_tok.unsqueeze(-1)
                act = softcapped_swiglu(y[:, 0::2], y[:, 1::2], self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)
                zs = [F.linear(act[p0:p1], w2_c[ci]) for ci, p0, p1 in active_spans]
                z = torch.cat(zs, dim=0).float()

            w_chunk = sorted_w[cs0:cs1]
            if s2_c is not None:
                w_chunk = w_chunk * torch.repeat_interleave(s2_c, chunk_counts)
            out_f32.index_add_(0, tok_idx[cs0:cs1], z * w_chunk.unsqueeze(-1))

        return out_f32.to(x.dtype).reshape(shape)

    @torch.no_grad()
    def forward_hidden(self, inputs: torch.Tensor, tap_visits: list[int] | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        cfg = self.cfg
        h = rms_norm_w(F.embedding(inputs, self.base.embed_w), self.base.embed_norm_w, cfg.rms_norm_eps).to(torch.bfloat16)
        blocks: list[torch.Tensor] = []
        prelude = None
        bank = None
        taps: dict[int, torch.Tensor] = {}
        tap_set = set(tap_visits or [])
        sconv_sc = 1.0 / math.sqrt(cfg.sconv_kernel_size + 1)
        dconv_sc = 1.0 / math.sqrt(2 * cfg.sconv_kernel_size + 1)
        attn_sc = cfg.head_dim**-0.5
        res_sc = cfg.hidden_size**-0.5
        dq = cfg.num_attention_heads * cfg.head_dim
        dkv = cfg.num_key_value_heads * cfg.head_dim
        dr = cfg.num_attention_heads * cfg.d_rel
        slide_splits = (dq, dkv, dkv, dr, dq, cfg.num_attention_heads)
        glob_splits = (dq, dr, dq, cfg.num_attention_heads)

        for visit, (idx, loop_pass) in enumerate(cfg.schedule()):
            if idx == cfg.core_start and prelude is None:
                prelude = (h, list(blocks))
            elif idx == cfg.core_start:
                bank = (blocks[len(prelude[1]) + 1 :], unit_rms(h))
                h, blocks = prelude[0], list(prelude[1])
            if visit in tap_set:
                taps[visit] = h.to(torch.bfloat16)

            ly = self.base.layers[idx]
            b, length, _ = h.shape
            h_n = unit_rms(h)
            messages = attn_res_mix(bank[0], bank[1], ly.loop_query, res_sc) if (loop_pass and bank is not None) else None
            if idx == 0:
                xq = xk = xv = h.float()
            else:
                mixed = attn_res_mix(blocks, h_n, ly.attn_query, res_sc)
                if ly.sliding:
                    xq = xk = xv = mixed[:, :, 0]
                else:
                    xq, xk, xv = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2]
            if messages is not None:
                m_out = mix_messages(torch.stack([xq, xk, xv]), messages[:, :, :3].permute(2, 0, 1, 3), ly.loop_down[:3], ly.loop_gain_forget[:3])
                xq, xk, xv = m_out[0], m_out[1], m_out[2]
            if ly.sliding:
                if messages is None:
                    xq_n = rms_norm_w(xq, ly.attn_norm_w, cfg.rms_norm_eps).to(torch.bfloat16)
                    q, k, v, r, gate, sink = F.linear(xq_n, ly.in_proj_w).split(slide_splits, dim=-1)
                else:
                    x3 = torch.cat([
                        rms_norm_w(xq, ly.attn_norm_w, cfg.rms_norm_eps).to(torch.bfloat16),
                        rms_norm_w(xk, ly.attn_norm_w, cfg.rms_norm_eps).to(torch.bfloat16),
                        rms_norm_w(xv, ly.attn_norm_w, cfg.rms_norm_eps).to(torch.bfloat16),
                    ], dim=0)
                    pq, pk, pv = F.linear(x3, ly.in_proj_w).chunk(3, dim=0)
                    q, _, _, r, gate, sink = pq.split(slide_splits, dim=-1)
                    k = pk[..., dq : dq + dkv]
                    v = pv[..., dq + dkv : dq + 2 * dkv]
                k = static_conv(k, ly.k_conv, sconv_sc)
                v = static_conv(v, ly.v_conv, sconv_sc)
            else:
                xq_n = rms_norm_w(xq, ly.q_input_norm_w, cfg.rms_norm_eps).to(torch.bfloat16)
                xk_n = rms_norm_w(xk, ly.k_input_norm_w, cfg.rms_norm_eps).to(torch.bfloat16)
                xv_n = rms_norm_w(xv, ly.v_input_norm_w, cfg.rms_norm_eps).to(torch.bfloat16)
                q, r, gate, sink = F.linear(xq_n, ly.q_proj_w).split(glob_splits, dim=-1)
                kp = F.linear(xk_n, ly.k_proj_w)
                vp = F.linear(xv_n, ly.v_proj_w)
                k = dynamic_conv(kp[..., :dkv], kp[..., dkv:], ly.k_static, cfg.num_key_value_heads, dconv_sc)
                v = dynamic_conv(vp[..., :dkv], vp[..., dkv:], ly.v_static, cfg.num_key_value_heads, dconv_sc)

            q = l2_clip(q.reshape(b, length, cfg.num_attention_heads, cfg.head_dim), ly.q_scale, cfg.qk_l2_clip_threshold).transpose(1, 2)
            k = l2_clip(k.reshape(b, length, cfg.num_key_value_heads, cfg.head_dim), 1.0, cfg.qk_l2_clip_threshold).transpose(1, 2)
            v = unit_rms(v.reshape(b, length, cfg.num_key_value_heads, cfg.head_dim)).to(torch.bfloat16).transpose(1, 2)
            r = l2_clip(r.reshape(b, length, cfg.num_attention_heads, cfg.d_rel), ly.r_scale, cfg.rel_l2_clip_threshold)
            rel = torch.matmul(r, ly.rel_proj.to(r.dtype))

            a_out = banded_sink_attention(q, k, v, rel, sink, attn_sc, cfg.sliding_window_size if ly.sliding else 0)
            a_out = a_out.transpose(1, 2).reshape(b, length, -1)
            a_out = (a_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
            a = static_conv(F.linear(a_out, ly.o_proj_w), ly.attn_conv, sconv_sc)

            is_boundary = (idx % cfg.n_layers_per_attn_res_block == 0)
            if is_boundary:
                blocks.append(h_n)
                residual = a.float()
            else:
                residual = h.float() + a.float()

            y = attn_res_mix(blocks, unit_rms(residual), ly.mlp_query, res_sc)[:, :, 0]
            if messages is not None:
                y = mix_messages(y.unsqueeze(0), messages[:, :, 3].unsqueeze(0), ly.loop_down[3:], ly.loop_gain_forget[3:])[0]
            m = self._run_moe(idx, rms_norm_w(y, ly.mlp_norm_w, cfg.rms_norm_eps).to(torch.bfloat16))
            m = static_conv(m, ly.mlp_conv, sconv_sc)
            h = (residual + m.float()).to(torch.bfloat16)

        x = attn_res_mix(blocks, unit_rms(h), self.base.final_query, res_sc)[:, :, 0]
        out = rms_norm_w(x, self.base.norm_w, cfg.rms_norm_eps).to(torch.bfloat16)
        if len(cfg.schedule()) in tap_set:
            taps[len(cfg.schedule())] = out.to(torch.bfloat16)
        tap_list = [taps[v] for v in (tap_visits or [])]
        return out, tap_list

    @torch.no_grad()
    def topk_logprobs(self, h_final: torch.Tensor, top_k: int = 64, chunk_toks: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact teacher top-K token IDs and log-probs without allocating full [T, V] FP32 logits."""
        flat = h_final.reshape(-1, self.cfg.hidden_size)
        n_tok = flat.shape[0]
        ids_list, lp_list = [], []
        for s0 in range(0, n_tok, chunk_toks):
            s1 = min(n_tok, s0 + chunk_toks)
            lg = F.linear(flat[s0:s1], self.base.lm_head_w).float()
            lg = softcap(lg, self.cfg.final_logit_softcapping) + self.base.vocab_bias
            logp = lg - torch.logsumexp(lg, dim=-1, keepdim=True)
            vals, idx = torch.topk(logp, k=top_k, dim=-1)
            ids_list.append(idx)
            lp_list.append(vals)
        return torch.cat(ids_list, dim=0), torch.cat(lp_list, dim=0)


# ---------------------------------------------------------------------------
# ANE-Native Fake Quantization (W4 Per-Channel STE QAT for Final Polish)
# ---------------------------------------------------------------------------
def ste_w4_pc(w: torch.Tensor) -> torch.Tensor:
    """Straight-through per-row symmetric MSE-clipped INT4 (matches AneStaticDenseCtx / ANE W4)."""
    wf = w.float()
    with torch.no_grad():
        amax = wf.abs().amax(dim=-1, keepdim=True)
        # Fast 3-point alpha search (0.85, 0.92, 1.00) — nearly identical to 7-point, 2.3x faster in QAT
        best_err = torch.full_like(amax, 1e30)
        best_wq = wf
        for alpha in (0.85, 0.92, 1.0):
            sc = (amax * (alpha / 7.5)).clamp(min=1e-7).to(torch.float16).float()
            q = torch.round(wf / sc).clamp(-8.0, 7.0)
            wq = q * sc
            err = (wf - wq).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_wq = torch.where(better, wq, best_wq)
    return (wf + (best_wq - wf).detach()).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Unrolled-Core Dense Inkling Student (FF=4608, 48 Unique Dense SwiGLU FFNs)
# ---------------------------------------------------------------------------
class DenseSwiGLUFFN(nn.Module):
    def __init__(self, hidden: int, ff_width: int, use_softcap: bool = True, device: torch.device | None = None):
        super().__init__()
        # Allocate directly on GPU (saves 6.2 GB host RAM peak!)
        self.w_gate = nn.Parameter(torch.empty((ff_width, hidden), dtype=torch.float32, device=device))
        self.w_up = nn.Parameter(torch.empty((ff_width, hidden), dtype=torch.float32, device=device))
        self.w_down = nn.Parameter(torch.empty((hidden, ff_width), dtype=torch.float32, device=device))
        self.use_softcap = use_softcap
        self.qat_w4 = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = x.to(torch.bfloat16)
        wg = ste_w4_pc(self.w_gate) if self.qat_w4 else self.w_gate.to(torch.bfloat16)
        wu = ste_w4_pc(self.w_up) if self.qat_w4 else self.w_up.to(torch.bfloat16)
        wd = ste_w4_pc(self.w_down) if self.qat_w4 else self.w_down.to(torch.bfloat16)
        g = F.linear(xb, wg)
        u = F.linear(xb, wu)
        if self.use_softcap:
            act = softcapped_swiglu(g, u, 4.0, 25.0)
        else:
            act = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
        return F.linear(act, wd).to(x.dtype)


class DenseLoRAAdapter(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, r: int = 32, device: torch.device | None = None):
        super().__init__()
        self.lora_a = nn.Parameter(torch.randn((r, in_dim), dtype=torch.float32, device=device) * (1.0 / math.sqrt(in_dim)))
        self.lora_b = nn.Parameter(torch.zeros((out_dim, r), dtype=torch.float32, device=device))

    def forward(self, x: torch.Tensor, base_w: torch.Tensor) -> torch.Tensor:
        xb = x.to(torch.bfloat16)
        y = F.linear(xb, base_w)
        delta = F.linear(F.linear(xb, self.lora_a.to(torch.bfloat16)), self.lora_b.to(torch.bfloat16))
        return y + delta


class Inkling2DenseStudent(nn.Module):
    """Unrolled-Core Dense Inkling-2-Mini with parameter naming 100% compatible with distill_dense_inkling.py."""

    def __init__(self, base: SharedInklingBase, ff_width: int = 4608, lora_rank: int = 32,
                 use_softcap: bool = True, loop_passes: int = 3):
        super().__init__()
        self.base = base
        self.cfg = base.cfg
        self.ff_width = ff_width
        self.loop_passes = loop_passes
        self.sched = self.cfg.schedule(loop_passes)
        self.use_checkpoint = True

        # Exact parameter hierarchy matching MLX checkpoint keys (`model.layers.X...`)
        self.model = nn.Module()
        self.model.final_input = nn.Module()
        self.model.final_input.query = nn.Parameter(base.final_query.clone())
        self.model.norm = nn.Module()
        self.model.norm.weight = nn.Parameter(base.norm_w.clone())
        self.model.layers = nn.ModuleList()

        dq = self.cfg.num_attention_heads * self.cfg.head_dim
        dkv = self.cfg.num_key_value_heads * self.cfg.head_dim
        dr = self.cfg.num_attention_heads * self.cfg.d_rel
        h = self.cfg.hidden_size

        dev = base.embed_w.device
        for i in range(self.cfg.num_hidden_layers):
            ly_b = base.layers[i]
            ly = nn.Module()
            if i > 0:
                ly.attn_input = nn.Module()
                ly.attn_input.query = nn.Parameter(ly_b.attn_query.clone())
            ly.mlp_input = nn.Module()
            ly.mlp_input.query = nn.Parameter(ly_b.mlp_query.clone())
            if self.cfg.core_start <= i < self.cfg.core_end:
                ly.loop_message = nn.Module()
                ly.loop_message.query = nn.Parameter(ly_b.loop_query.clone())
                ly.loop_down = nn.Parameter(ly_b.loop_down.clone())
                ly.loop_gain_forget = nn.Parameter(ly_b.loop_gain_forget.clone())

            ly.attn = nn.Module()
            if ly_b.sliding:
                ly.attn_norm = nn.Module()
                ly.attn_norm.weight = nn.Parameter(ly_b.attn_norm_w.clone())
                if lora_rank > 0:
                    ly.attn.in_proj = DenseLoRAAdapter(h, dq + 2 * dkv + dr + dq + self.cfg.num_attention_heads, lora_rank, device=dev)
            else:
                for n in ("q", "k", "v"):
                    nm = nn.Module()
                    nm.weight = nn.Parameter(getattr(ly_b, f"{n}_input_norm_w").clone())
                    setattr(ly, f"{n}_input_norm", nm)
                if lora_rank > 0:
                    ly.attn.q_proj = DenseLoRAAdapter(h, dq + dr + dq + self.cfg.num_attention_heads, lora_rank, device=dev)
                    ly.attn.k_proj = DenseLoRAAdapter(h, dkv + self.cfg.num_key_value_heads * self.cfg.sconv_kernel_size, lora_rank, device=dev)
                    ly.attn.v_proj = DenseLoRAAdapter(h, dkv + self.cfg.num_key_value_heads * self.cfg.sconv_kernel_size, lora_rank, device=dev)
            if lora_rank > 0:
                ly.attn.o_proj = DenseLoRAAdapter(dq, h, lora_rank, device=dev)
            ly.mlp_norm = nn.Module()
            ly.mlp_norm.weight = nn.Parameter(ly_b.mlp_norm_w.clone())

            n_visits_i = sum(1 for l_id, _ in self.sched if l_id == i)
            ly.mlp = nn.Module()
            ly.mlp.ffns = nn.ModuleList([DenseSwiGLUFFN(h, ff_width, use_softcap, device=dev) for _ in range(n_visits_i)])
            self.model.layers.append(ly)

    def set_qat_w4(self, enabled: bool) -> None:
        for ly in self.model.layers:
            for ffn in ly.mlp.ffns:
                ffn.qat_w4 = enabled

    def load_ridge_init(self, path: pathlib.Path) -> None:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            visit_counters = [0] * self.cfg.num_hidden_layers
            for visit, (li, _) in enumerate(self.sched):
                p = visit_counters[li]
                visit_counters[li] += 1
                ffn = self.model.layers[li].mlp.ffns[p]
                ffn.w_gate.data.copy_(f.get_tensor(f"v{visit}.w_gate").to(ffn.w_gate.dtype))
                ffn.w_up.data.copy_(f.get_tensor(f"v{visit}.w_up").to(ffn.w_up.dtype))
                ffn.w_down.data.copy_(f.get_tensor(f"v{visit}.w_down").to(ffn.w_down.dtype))

    def load_mlx_compatible_ckpt(self, path: pathlib.Path) -> None:
        sd = self.state_dict()
        loaded = 0
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in sd:
                    sd[k].copy_(f.get_tensor(k).to(sd[k].dtype))
                    loaded += 1
        print(f"[student] Loaded {loaded}/{len(sd)} trainable tensors from {path}", flush=True)

    def save_mlx_compatible_ckpt(self, path: pathlib.Path, meta: dict[str, Any]) -> None:
        out = {}
        for k, p in self.named_parameters():
            if not p.requires_grad:
                continue
            out[k] = (p.detach().to(torch.bfloat16) if ".ffns." in k else p.detach().float()).cpu()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.safetensors")
        save_safetensors(out, str(tmp))
        del out
        gc.collect()
        tmp.replace(path)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _visit_block(
        self,
        idx: int,
        p_idx: int,
        has_bank: bool,
        h: torch.Tensor,
        blocks_tuple: tuple[torch.Tensor, ...],
        bank_blocks: tuple[torch.Tensor, ...],
        bank_partial: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        ly_b = self.base.layers[idx]
        ly = self.model.layers[idx]
        b, length, _ = h.shape
        sconv_sc = 1.0 / math.sqrt(cfg.sconv_kernel_size + 1)
        dconv_sc = 1.0 / math.sqrt(2 * cfg.sconv_kernel_size + 1)
        attn_sc = cfg.head_dim**-0.5
        res_sc = cfg.hidden_size**-0.5
        dq = cfg.num_attention_heads * cfg.head_dim
        dkv = cfg.num_key_value_heads * cfg.head_dim
        dr = cfg.num_attention_heads * cfg.d_rel
        slide_splits = (dq, dkv, dkv, dr, dq, cfg.num_attention_heads)
        glob_splits = (dq, dr, dq, cfg.num_attention_heads)

        blocks = list(blocks_tuple)
        h_n = unit_rms(h)
        messages = attn_res_mix(list(bank_blocks), bank_partial, ly.loop_message.query, res_sc) if has_bank else None

        if idx == 0:
            xq = xk = xv = h.float()
        else:
            mixed = attn_res_mix(blocks, h_n, ly.attn_input.query, res_sc)
            if ly_b.sliding:
                xq = xk = xv = mixed[:, :, 0]
            else:
                xq, xk, xv = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2]

        if messages is not None:
            m_out = mix_messages(torch.stack([xq, xk, xv]), messages[:, :, :3].permute(2, 0, 1, 3), ly.loop_down[:3], ly.loop_gain_forget[:3])
            xq, xk, xv = m_out[0], m_out[1], m_out[2]

        def proj(adapter_name: str, x_in: torch.Tensor, base_w: torch.Tensor) -> torch.Tensor:
            ad = getattr(ly.attn, adapter_name, None)
            return ad(x_in, base_w) if ad is not None else F.linear(x_in.to(torch.bfloat16), base_w)

        if ly_b.sliding:
            if messages is None:
                xq_n = rms_norm_w(xq, ly.attn_norm.weight, cfg.rms_norm_eps).to(torch.bfloat16)
                q, k, v, r, gate, sink = proj("in_proj", xq_n, ly_b.in_proj_w).split(slide_splits, dim=-1)
            else:
                x3 = torch.cat([
                    rms_norm_w(xq, ly.attn_norm.weight, cfg.rms_norm_eps).to(torch.bfloat16),
                    rms_norm_w(xk, ly.attn_norm.weight, cfg.rms_norm_eps).to(torch.bfloat16),
                    rms_norm_w(xv, ly.attn_norm.weight, cfg.rms_norm_eps).to(torch.bfloat16),
                ], dim=0)
                pq, pk, pv = proj("in_proj", x3, ly_b.in_proj_w).chunk(3, dim=0)
                q, _, _, r, gate, sink = pq.split(slide_splits, dim=-1)
                k = pk[..., dq : dq + dkv]
                v = pv[..., dq + dkv : dq + 2 * dkv]
            k = static_conv(k, ly_b.k_conv, sconv_sc)
            v = static_conv(v, ly_b.v_conv, sconv_sc)
        else:
            xq_n = rms_norm_w(xq, ly.q_input_norm.weight, cfg.rms_norm_eps).to(torch.bfloat16)
            xk_n = rms_norm_w(xk, ly.k_input_norm.weight, cfg.rms_norm_eps).to(torch.bfloat16)
            xv_n = rms_norm_w(xv, ly.v_input_norm.weight, cfg.rms_norm_eps).to(torch.bfloat16)
            q, r, gate, sink = proj("q_proj", xq_n, ly_b.q_proj_w).split(glob_splits, dim=-1)
            kp = proj("k_proj", xk_n, ly_b.k_proj_w)
            vp = proj("v_proj", xv_n, ly_b.v_proj_w)
            k = dynamic_conv(kp[..., :dkv], kp[..., dkv:], ly_b.k_static, cfg.num_key_value_heads, dconv_sc)
            v = dynamic_conv(vp[..., :dkv], vp[..., dkv:], ly_b.v_static, cfg.num_key_value_heads, dconv_sc)

        q = l2_clip(q.reshape(b, length, cfg.num_attention_heads, cfg.head_dim), ly_b.q_scale, cfg.qk_l2_clip_threshold).transpose(1, 2)
        k = l2_clip(k.reshape(b, length, cfg.num_key_value_heads, cfg.head_dim), 1.0, cfg.qk_l2_clip_threshold).transpose(1, 2)
        v = unit_rms(v.reshape(b, length, cfg.num_key_value_heads, cfg.head_dim)).to(torch.bfloat16).transpose(1, 2)
        r = l2_clip(r.reshape(b, length, cfg.num_attention_heads, cfg.d_rel), ly_b.r_scale, cfg.rel_l2_clip_threshold)
        rel = torch.matmul(r, ly_b.rel_proj.to(r.dtype))

        a_out = banded_sink_attention(q, k, v, rel, sink, attn_sc, cfg.sliding_window_size if ly_b.sliding else 0)
        a_out = a_out.transpose(1, 2).reshape(b, length, -1)
        a_out = (a_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
        a = static_conv(proj("o_proj", a_out, ly_b.o_proj_w), ly_b.attn_conv, sconv_sc)

        is_boundary = (idx % cfg.n_layers_per_attn_res_block == 0)
        if is_boundary:
            blocks = [*blocks, h_n]
            residual = a.float()
        else:
            residual = h.float() + a.float()

        y = attn_res_mix(blocks, unit_rms(residual), ly.mlp_input.query, res_sc)[:, :, 0]
        if messages is not None:
            y = mix_messages(y.unsqueeze(0), messages[:, :, 3].unsqueeze(0), ly.loop_down[3:], ly.loop_gain_forget[3:])[0]
        m = ly.mlp.ffns[p_idx](rms_norm_w(y, ly.mlp_norm.weight, cfg.rms_norm_eps).to(torch.bfloat16))
        m = static_conv(m, ly_b.mlp_conv, sconv_sc)
        h_next = (residual + m.float()).to(torch.bfloat16)
        return h_next, h_n

    def forward_hidden(self, inputs: torch.Tensor, tap_visits: list[int] | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        cfg = self.cfg
        with torch.no_grad():
            h = rms_norm_w(F.embedding(inputs, self.base.embed_w), self.base.embed_norm_w, cfg.rms_norm_eps).to(torch.bfloat16)
        h = h.detach().requires_grad_(torch.is_grad_enabled())
        blocks: list[torch.Tensor] = []
        prelude = None
        bank_blocks: tuple[torch.Tensor, ...] = ()
        bank_partial: torch.Tensor | None = None
        taps: dict[int, torch.Tensor] = {}
        tap_set = set(tap_visits or [])
        visit_counters = [0] * cfg.num_hidden_layers

        for visit, (idx, loop_pass) in enumerate(self.sched):
            if idx == cfg.core_start and prelude is None:
                prelude = (h, list(blocks))
            elif idx == cfg.core_start:
                bank_blocks = tuple(blocks[len(prelude[1]) + 1 :])
                bank_partial = unit_rms(h)
                h, blocks = prelude[0], list(prelude[1])
            if visit in tap_set:
                taps[visit] = h.to(torch.bfloat16)

            p_idx = visit_counters[idx]
            visit_counters[idx] += 1
            has_bank = (loop_pass > 0 and bank_partial is not None)

            if self.use_checkpoint and torch.is_grad_enabled():
                # Flatten variable-length tuples into positional tensor args for torch.utils.checkpoint
                nb = len(blocks)
                nbb = len(bank_blocks) if has_bank else 0
                flat_args = [h, *blocks] + (list(bank_blocks) + [bank_partial] if has_bank else [])

                def _fn(*tensors, _idx=idx, _p=p_idx, _hb=has_bank, _nb=nb, _nbb=nbb):
                    _h = tensors[0]
                    _bl = tensors[1 : 1 + _nb]
                    _bb = tensors[1 + _nb : 1 + _nb + _nbb] if _hb else ()
                    _bp = tensors[1 + _nb + _nbb] if _hb else None
                    return self._visit_block(_idx, _p, _hb, _h, _bl, _bb, _bp)

                h, h_n = torch.utils.checkpoint.checkpoint(_fn, *flat_args, use_reentrant=False)
            else:
                h, h_n = self._visit_block(idx, p_idx, has_bank, h, tuple(blocks), bank_blocks if has_bank else (), bank_partial if has_bank else None)

            if idx % cfg.n_layers_per_attn_res_block == 0:
                blocks.append(h_n)

        res_sc = cfg.hidden_size**-0.5
        x = attn_res_mix(blocks, unit_rms(h), self.model.final_input.query, res_sc)[:, :, 0]
        out = rms_norm_w(x, self.model.norm.weight, cfg.rms_norm_eps).to(torch.bfloat16)
        if len(self.sched) in tap_set:
            taps[len(self.sched)] = out.to(torch.bfloat16)
        tap_list = [taps[v] for v in (tap_visits or [])]
        return out, tap_list

    def chunked_distill_loss(
        self,
        h_final: torch.Tensor,
        tgt_ids: torch.Tensor,
        t_top_ids: torch.Tensor,
        t_top_lp: torch.Tensor,
        ce_weight: float = 0.05,
        chunk_toks: int = 256,
    ) -> tuple[torch.Tensor, float]:
        """Memory-efficient Top-64 KL + CE loss by chunking lm_head over tokens (avoids [T, 201024] OOM!)."""
        flat_h = h_final.reshape(-1, self.cfg.hidden_size)
        flat_tgt = tgt_ids.reshape(-1)
        n_tok = flat_h.shape[0]
        total_loss = torch.zeros((), dtype=torch.float32, device=flat_h.device)
        kl_sum = 0.0
        for s0 in range(0, n_tok, chunk_toks):
            s1 = min(n_tok, s0 + chunk_toks)
            w_frac = float(s1 - s0) / float(n_tok)

            def _chunk_fn(hc, tids_c, tlp_c, tg_c):
                lg = F.linear(hc, self.base.lm_head_w).float()
                lg = softcap(lg, self.cfg.final_logit_softcapping) + self.base.vocab_bias
                logp = lg - torch.logsumexp(lg, dim=-1, keepdim=True)
                s_lp = torch.gather(logp, dim=-1, index=tids_c)
                t_p = torch.exp(tlp_c)
                kl = (t_p * (tlp_c - s_lp)).sum(dim=-1).mean()
                if ce_weight > 0.0:
                    ce = (-torch.gather(logp, dim=-1, index=tg_c.unsqueeze(-1)).squeeze(-1)).mean()
                    return kl + ce_weight * ce, kl.detach()
                return kl, kl.detach()

            if torch.is_grad_enabled():
                c_loss, c_kl = torch.utils.checkpoint.checkpoint(
                    _chunk_fn, flat_h[s0:s1], t_top_ids[s0:s1], t_top_lp[s0:s1], flat_tgt[s0:s1], use_reentrant=False
                )
            else:
                c_loss, c_kl = _chunk_fn(flat_h[s0:s1], t_top_ids[s0:s1], t_top_lp[s0:s1], flat_tgt[s0:s1])
            total_loss = total_loss + c_loss * w_frac
            kl_sum += float(c_kl.item()) * w_frac
        return total_loss, kl_sum


# ---------------------------------------------------------------------------
# Stage-0 Ridge Init on GPU (optional if no pre-computed init/checkpoint exists)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_ridge_init_on_gpu(
    teacher: Inkling2Teacher,
    student: Inkling2DenseStudent,
    reap_stats_path: pathlib.Path,
    seq_iter: Iterator[list[int]],
    n_calib_seqs: int = 64,
    calib_batch: int = 8,
    ridge_rel: float = 1e-2,
) -> None:
    """Fast batched GPU Stage-0 init: top-K REAP experts for w_gate/w_up + closed-form Ridge regression for w_down."""
    t_r0 = time.monotonic()
    print(f"[ridge] Computing Stage-0 Ridge init on GPU ({n_calib_seqs} seqs, B={calib_batch}) | RAM={host_ram_gb():.1f}GB...", flush=True)
    reap = np.load(str(reap_stats_path))
    I_visit = reap["I_reap_visit"]  # [48, 128]
    cfg = teacher.cfg
    k_exp = student.ff_width // cfg.intermediate_size
    sched = student.sched
    dev = next(student.parameters()).device

    # 1. Initialize w_gate / w_up from each visit's top-K REAP experts
    visit_counters = [0] * cfg.num_hidden_layers
    for visit, (li, _) in enumerate(sched):
        p = visit_counters[li]
        visit_counters[li] += 1
        top_e = np.argsort(-I_visit[visit])[:k_exp]
        e_t = torch.tensor(top_e, dtype=torch.long, device=dev)
        w13, s13 = teacher.w13_banks[li].dequant_subset(e_t)  # [K, 2*FF_e, H]
        if s13 is not None:
            w13 = (w13.float() * s13[:, None, None]).to(torch.bfloat16)
        wg = w13[:, 0::2, :].reshape(student.ff_width, cfg.hidden_size)
        wu = w13[:, 1::2, :].reshape(student.ff_width, cfg.hidden_size)
        ffn = student.model.layers[li].mlp.ffns[p]
        ffn.w_gate.data.copy_(wg)
        ffn.w_up.data.copy_(wu)
        w2, s2 = teacher.w2_banks[li].dequant_subset(e_t)
        if s2 is not None:
            w2 = (w2.float() * s2[:, None, None]).to(torch.bfloat16)
        ffn.w_down.data.copy_(w2.permute(1, 0, 2).reshape(cfg.hidden_size, student.ff_width) * (1.0 / k_exp))

    # 2. Stream batched calibration sequences through teacher & solve G * W2^T = C per visit
    G = [torch.zeros((student.ff_width, student.ff_width), dtype=torch.float32, device="cpu") for _ in range(len(sched))]
    C = [torch.zeros((student.ff_width, cfg.hidden_size), dtype=torch.float32, device="cpu") for _ in range(len(sched))]
    sconv_sc = 1.0 / math.sqrt(cfg.sconv_kernel_size + 1)
    dconv_sc = 1.0 / math.sqrt(2 * cfg.sconv_kernel_size + 1)
    attn_sc = cfg.head_dim**-0.5
    res_sc = cfg.hidden_size**-0.5
    dq = cfg.num_attention_heads * cfg.head_dim
    dkv = cfg.num_key_value_heads * cfg.head_dim
    dr = cfg.num_attention_heads * cfg.d_rel
    slide_splits = (dq, dkv, dkv, dr, dq, cfg.num_attention_heads)
    glob_splits = (dq, dr, dq, cfg.num_attention_heads)

    done = 0
    while done < n_calib_seqs:
        cur_b = min(calib_batch, n_calib_seqs - done)
        batch_toks = [next(seq_iter)[:-1] for _ in range(cur_b)]
        inp = torch.tensor(batch_toks, dtype=torch.long, device=dev)
        h = rms_norm_w(F.embedding(inp, teacher.base.embed_w), teacher.base.embed_norm_w, cfg.rms_norm_eps).to(torch.bfloat16)
        blocks, prelude, bank = [], None, None
        vc = [0] * cfg.num_hidden_layers
        for visit, (idx, loop_pass) in enumerate(sched):
            if idx == cfg.core_start and prelude is None:
                prelude = (h, list(blocks))
            elif idx == cfg.core_start:
                bank = (blocks[len(prelude[1]) + 1 :], unit_rms(h))
                h, blocks = prelude[0], list(prelude[1])
            ly = teacher.base.layers[idx]
            b, length, _ = h.shape
            h_n = unit_rms(h)
            messages = attn_res_mix(bank[0], bank[1], ly.loop_query, res_sc) if (loop_pass and bank is not None) else None
            if idx == 0:
                xq = xk = xv = h.float()
            else:
                mixed = attn_res_mix(blocks, h_n, ly.attn_query, res_sc)
                xq, xk, xv = (mixed[:, :, 0], mixed[:, :, 0], mixed[:, :, 0]) if ly.sliding else (mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2])
            if messages is not None:
                m_out = mix_messages(torch.stack([xq, xk, xv]), messages[:, :, :3].permute(2, 0, 1, 3), ly.loop_down[:3], ly.loop_gain_forget[:3])
                xq, xk, xv = m_out[0], m_out[1], m_out[2]
            if ly.sliding:
                if messages is None:
                    q, k, v, r, gate, sink = F.linear(rms_norm_w(xq, ly.attn_norm_w, cfg.rms_norm_eps).to(torch.bfloat16), ly.in_proj_w).split(slide_splits, dim=-1)
                else:
                    x3 = torch.cat([rms_norm_w(z, ly.attn_norm_w, cfg.rms_norm_eps).to(torch.bfloat16) for z in (xq, xk, xv)], dim=0)
                    pq, pk, pv = F.linear(x3, ly.in_proj_w).chunk(3, dim=0)
                    q, _, _, r, gate, sink = pq.split(slide_splits, dim=-1)
                    k, v = pk[..., dq : dq + dkv], pv[..., dq + dkv : dq + 2 * dkv]
                k, v = static_conv(k, ly.k_conv, sconv_sc), static_conv(v, ly.v_conv, sconv_sc)
            else:
                q, r, gate, sink = F.linear(rms_norm_w(xq, ly.q_input_norm_w, cfg.rms_norm_eps).to(torch.bfloat16), ly.q_proj_w).split(glob_splits, dim=-1)
                kp = F.linear(rms_norm_w(xk, ly.k_input_norm_w, cfg.rms_norm_eps).to(torch.bfloat16), ly.k_proj_w)
                vp = F.linear(rms_norm_w(xv, ly.v_input_norm_w, cfg.rms_norm_eps).to(torch.bfloat16), ly.v_proj_w)
                k = dynamic_conv(kp[..., :dkv], kp[..., dkv:], ly.k_static, cfg.num_key_value_heads, dconv_sc)
                v = dynamic_conv(vp[..., :dkv], vp[..., dkv:], ly.v_static, cfg.num_key_value_heads, dconv_sc)
            q = l2_clip(q.reshape(b, length, cfg.num_attention_heads, cfg.head_dim), ly.q_scale, cfg.qk_l2_clip_threshold).transpose(1, 2)
            k = l2_clip(k.reshape(b, length, cfg.num_key_value_heads, cfg.head_dim), 1.0, cfg.qk_l2_clip_threshold).transpose(1, 2)
            v = unit_rms(v.reshape(b, length, cfg.num_key_value_heads, cfg.head_dim)).to(torch.bfloat16).transpose(1, 2)
            r = l2_clip(r.reshape(b, length, cfg.num_attention_heads, cfg.d_rel), ly.r_scale, cfg.rel_l2_clip_threshold)
            rel = torch.matmul(r, ly.rel_proj.to(r.dtype))
            a_out = banded_sink_attention(q, k, v, rel, sink, attn_sc, cfg.sliding_window_size if ly.sliding else 0).transpose(1, 2).reshape(b, length, -1)
            a = static_conv(F.linear((a_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16), ly.o_proj_w), ly.attn_conv, sconv_sc)
            if idx % cfg.n_layers_per_attn_res_block == 0:
                blocks.append(h_n)
                residual = a.float()
            else:
                residual = h.float() + a.float()
            y = attn_res_mix(blocks, unit_rms(residual), ly.mlp_query, res_sc)[:, :, 0]
            if messages is not None:
                y = mix_messages(y.unsqueeze(0), messages[:, :, 3].unsqueeze(0), ly.loop_down[3:], ly.loop_gain_forget[3:])[0]
            mlp_in = rms_norm_w(y, ly.mlp_norm_w, cfg.rms_norm_eps).to(torch.bfloat16)
            m = teacher._run_moe(idx, mlp_in)
            p = vc[idx]
            vc[idx] += 1
            ffn = student.model.layers[idx].mlp.ffns[p]
            act = softcapped_swiglu(
                F.linear(mlp_in, ffn.w_gate.to(torch.bfloat16)),
                F.linear(mlp_in, ffn.w_up.to(torch.bfloat16)),
            ).reshape(-1, student.ff_width).float()
            mt = m.reshape(-1, cfg.hidden_size).float()
            G[visit].add_((act.t() @ act).cpu())
            C[visit].add_((act.t() @ mt).cpu())
            del act, mt
            h = (residual + static_conv(m, ly.mlp_conv, sconv_sc).float()).to(torch.bfloat16)
        done += cur_b
        print(f"[ridge] accumulated {done}/{n_calib_seqs} seqs ({time.monotonic()-t_r0:.1f}s) | RAM={host_ram_gb():.1f}GB", flush=True)

    vc = [0] * cfg.num_hidden_layers
    for visit, (idx, _) in enumerate(sched):
        p = vc[idx]
        vc[idx] += 1
        Gv = G[visit].to(dev)
        Cv = C[visit].to(dev)
        lam = float(torch.trace(Gv).item()) / float(student.ff_width) * ridge_rel
        Gv.diagonal().add_(max(lam, 1e-4))
        w2_t = torch.linalg.solve(Gv, Cv)  # [FF, H]
        student.model.layers[idx].mlp.ffns[p].w_down.data.copy_(w2_t.t().to(torch.bfloat16))
        del Gv, Cv, w2_t
    del G, C
    trim_host_ram()
    print(f"[ridge] Stage-0 Ridge init complete in {time.monotonic()-t_r0:.1f}s! | RAM={host_ram_gb():.1f}GB", flush=True)


# ---------------------------------------------------------------------------
# 6-Domain Yardstick Evaluation (1:1 parity with tools/prune_experts.py!)
# ---------------------------------------------------------------------------
def load_ragged_npz(path: pathlib.Path) -> tuple[list[np.ndarray], list[str]]:
    d = np.load(str(path), allow_pickle=False)
    toks, offs = d["tokens"], d["offsets"]
    seqs = [toks[int(offs[i]) : int(offs[i + 1])] for i in range(len(offs) - 1)]
    domains = [str(x) for x in d["domains"]] if "domains" in d else [""] * len(seqs)
    return seqs, domains


@torch.no_grad()
def evaluate_yardstick(model: Inkling2Teacher | Inkling2DenseStudent, val_seqs: list[np.ndarray],
                       val_domains: list[str], val_teacher: dict[str, np.ndarray], device: torch.device) -> dict[str, float]:
    t_ids_all, t_lp_all = val_teacher["top_ids"], val_teacher["top_logp"]
    t_am_all = val_teacher["argmax"] if "argmax" in val_teacher else None
    kl_list, ce_list, t1_list = [], [], []
    dom_kl: dict[str, list[float]] = {}
    dom_ce: dict[str, list[float]] = {}

    cursor = 0
    for si, seq in enumerate(val_seqs):
        T = len(seq) - 1
        s0, s1 = cursor, cursor + T
        cursor = s1
        inp = torch.tensor(seq[:T], dtype=torch.long, device=device).unsqueeze(0)
        tgt = torch.tensor(seq[1 : T + 1], dtype=torch.long, device=device)
        t_ids = torch.tensor(t_ids_all[s0:s1], dtype=torch.long, device=device)
        t_lp = torch.tensor(t_lp_all[s0:s1], dtype=torch.float32, device=device)

        h_final, _ = model.forward_hidden(inp)
        flat = h_final[0]  # [T, H]
        lg = F.linear(flat, model.base.lm_head_w).float()
        lg = softcap(lg, model.cfg.final_logit_softcapping) + model.base.vocab_bias
        logp = lg - torch.logsumexp(lg, dim=-1, keepdim=True)

        s_lp = torch.gather(logp, dim=-1, index=t_ids)
        t_p = torch.exp(t_lp)
        kl_tok = (t_p * (t_lp - s_lp)).sum(dim=-1)
        ce_tok = -torch.gather(logp, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        if t_am_all is not None:
            t_top1 = torch.tensor(t_am_all[s0:s1], dtype=torch.long, device=device)
        else:
            t_top1 = t_ids[torch.arange(T, device=device), t_lp.argmax(dim=-1)]
        s_top1 = logp.argmax(dim=-1)
        agree = (s_top1 == t_top1).float()

        kl_np = kl_tok.cpu().numpy()
        ce_np = ce_tok.cpu().numpy()
        kl_list.append(kl_np)
        ce_list.append(ce_np)
        t1_list.append(agree.cpu().numpy())
        dom = val_domains[si]
        if dom:
            dom_kl.setdefault(dom, []).append(kl_np)
            dom_ce.setdefault(dom, []).append(ce_np)

    all_kl = np.concatenate(kl_list)
    all_ce = np.concatenate(ce_list)
    all_t1 = np.concatenate(t1_list)
    res = {
        "kl": float(all_kl.mean()),
        "kl_p95": float(np.percentile(all_kl, 95)),
        "ce": float(all_ce.mean()),
        "ppl": float(math.exp(min(all_ce.mean(), 20.0))),
        "top1_agree": float(all_t1.mean() * 100.0),
    }
    for dname in sorted(dom_kl.keys()):
        res[f"kl_{dname}"] = float(np.concatenate(dom_kl[dname]).mean())
        res[f"ppl_{dname}"] = float(math.exp(min(np.concatenate(dom_ce[dname]).mean(), 20.0)))
    return res


# ---------------------------------------------------------------------------
# Streaming Multi-Domain Packed Token Mixer (Ungated HuggingFace Datasets)
# ---------------------------------------------------------------------------
def build_streaming_token_mixer(tokenizer, seq_len: int = 512, seed: int = 42) -> Iterator[list[int]]:
    """Streams diverse prose, textbooks, code, math, and tool/chat tokens packed cleanly into seq_len+1."""
    from datasets import load_dataset

    eos = tokenizer.eos_token_id or 200006
    sources_spec = [
        ("fineweb_edu", 0.40, lambda: load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True), lambda ex: ex.get("text", "")),
        ("cosmopedia",  0.15, lambda: load_dataset("HuggingFaceTB/smollm-corpus", name="cosmopedia-v2", split="train", streaming=True), lambda ex: ex.get("text", "")),
        ("python_edu",  0.20, lambda: load_dataset("HuggingFaceTB/smollm-corpus", name="python-edu", split="train", streaming=True), lambda ex: ex.get("text", "")),
        ("finemath",    0.15, lambda: load_dataset("HuggingFaceTB/finemath", name="finemath-4plus", split="train", streaming=True), lambda ex: ex.get("text", "")),
        ("ultrachat",   0.10, lambda: load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True),
         lambda ex: "\n".join(f"{m['role']}: {m['content']}" for m in ex.get("messages", []))),
    ]

    active = []
    for name, weight, loader, extractor in sources_spec:
        try:
            ds = loader()
            it = iter(ds.shuffle(seed=seed, buffer_size=16))
            active.append([name, weight, it, extractor])
            print(f"[data] Connected streaming source: {name} (w={weight:.2f})", flush=True)
        except Exception as e:
            print(f"[data] WARNING: skipping {name} ({e})", flush=True)
    if not active:
        raise RuntimeError("No HuggingFace streaming datasets could be opened!")

    weights = [a[1] for a in active]
    rng = random.Random(seed)
    buf: list[int] = []
    need = seq_len + 1
    q: queue.Queue = queue.Queue(maxsize=16)

    def _producer():
        nonlocal buf
        while True:
            while len(buf) < need:
                src = rng.choices(active, weights=weights, k=1)[0]
                try:
                    ex = next(src[2])
                except StopIteration:
                    continue
                except Exception:
                    continue
                txt = src[3](ex)
                if not txt or len(txt) < 40:
                    continue
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if ids:
                    buf.extend(ids)
                    buf.append(eos)
            chunk = buf[:need]
            buf = buf[need:]
            q.put(chunk)

    th = threading.Thread(target=_producer, daemon=True)
    th.start()
    while True:
        yield q.get()


@torch.no_grad()
def run_greedy_samples(student: Inkling2DenseStudent, tokenizer, device: torch.device) -> None:
    prompts = [
        ("code", "Write a concise Python function `merge_intervals(intervals)` that merges overlapping intervals and returns them sorted."),
        ("math", "A train travels 180 km at 60 km/h and then 120 km at 40 km/h. What is its average speed for the entire trip? Show brief steps."),
        ("prose", "Write a vivid two-sentence opening to a short story about a lighthouse keeper hearing a radio broadcast from the future."),
    ]
    print("\n[samples] Greedy 96-token generations:", flush=True)
    student.use_checkpoint = False
    for tag, msg in prompts:
        try:
            ids = tokenizer.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True)
        except Exception:
            ids = tokenizer.encode(msg)
        toks = list(ids)
        for _ in range(96):
            inp = torch.tensor([toks], dtype=torch.long, device=device)
            hf, _ = student.forward_hidden(inp)
            lg = F.linear(hf[0, -1:], student.base.lm_head_w).float()
            lg = softcap(lg, student.cfg.final_logit_softcapping) + student.base.vocab_bias
            nxt = int(lg.argmax(dim=-1).item())
            toks.append(nxt)
            if nxt in (200006, 200002, getattr(tokenizer, "eos_token_id", -1)):
                break
        print(f"  [{tag:5s}] {tokenizer.decode(toks[len(ids):]).replace(chr(10), ' / ')[:300]}", flush=True)
    student.use_checkpoint = True


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-teacher", type=str, default="mlx-community/Inkling-2-Mini-oQ4e-mtp")
    ap.add_argument("--teacher-dir", type=pathlib.Path, default=pathlib.Path("/content/inkling_teacher"))
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/drive/MyDrive/ink_path_a"))
    ap.add_argument("--val-yardstick", type=pathlib.Path, default=None)
    ap.add_argument("--val-teacher", type=pathlib.Path, default=None)
    ap.add_argument("--reap-stats", type=pathlib.Path, default=None)
    ap.add_argument("--ridge-init", type=pathlib.Path, default=None)
    ap.add_argument("--resume", type=pathlib.Path, default=None)
    ap.add_argument("--verify-teacher", action="store_true", help="Verify PyTorch teacher matches MLX val_teacher.npz and exit")
    ap.add_argument("--ff-width", type=int, default=4608)
    ap.add_argument("--loop-passes", type=int, default=3)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=4, help="Effective tokens/step = batch_size * seq_len * grad_accum")
    ap.add_argument("--expert-chunk", type=int, default=16, help="Teacher experts dequantized per chunk (lower = less VRAM)")
    ap.add_argument("--total-tokens", type=int, default=100_000_000)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--attn-lr-scale", type=float, default=0.4)
    ap.add_argument("--ce-weight", type=float, default=0.05)
    ap.add_argument("--hidden-weight", type=float, default=1.0)
    ap.add_argument("--hidden-weight-end", type=float, default=0.15)
    ap.add_argument("--hidden-stride", type=int, default=4)
    ap.add_argument("--qat-start-frac", type=float, default=0.85, help="Fraction of steps to start ANE W4 STE QAT (1.0=off)")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--use-8bit-adam", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("[script] colab_distill_dense_inkling v5 (grouped_mm + zero-alloc CPU slice + malloc_trim)", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device} | torch={torch.__version__} | RAM={host_ram_gb():.1f}GB", flush=True)
    offload_outer = False
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[env] GPU={torch.cuda.get_device_name(0)} | VRAM={vram_gb:.1f} GB", flush=True)
        # On 40 GB GPUs (A100-40GB): keep 12 core layers (36/48 visits) in VRAM and 12 outer layers in regular CPU RAM (-6.65 GB VRAM!),
        # allowing full B=8 (faster MoE GEMMs!) with ~10 GB free VRAM and <16 GB host RAM!
        if vram_gb < 50.0:
            offload_outer = True
            print(f"[env] 40GB GPU detected -> offloading 12 outer teacher layers to CPU (-6.65 GB VRAM), keeping B={args.batch_size}, expert_chunk={args.expert_chunk}", flush=True)

    # 1. Download teacher weights (text shards + tokenizer only; skips vision/mtp if desired)
    if not (args.teacher_dir / "model.safetensors.index.json").exists():
        from huggingface_hub import snapshot_download
        print(f"[hf] Downloading {args.hf_teacher} -> {args.teacher_dir}...", flush=True)
        snapshot_download(
            repo_id=args.hf_teacher,
            local_dir=str(args.teacher_dir),
            ignore_patterns=["mtp.safetensors", "*.md"],
        )

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.teacher_dir))

    t0 = time.monotonic()
    cfg = InklingCfg()
    reader = SafetensorShardReader(args.teacher_dir)
    base = SharedInklingBase(cfg, reader, device)
    teacher = Inkling2Teacher(base, reader, device, expert_chunk=args.expert_chunk, offload_outer=offload_outer)
    reader.close()
    trim_host_ram()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        print(f"[load] Teacher loaded in {time.monotonic() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB | RAM={host_ram_gb():.1f}GB", flush=True)

    val_seqs = val_domains = val_teacher = None
    if args.val_yardstick and args.val_yardstick.exists() and args.val_teacher and args.val_teacher.exists():
        val_seqs, val_domains = load_ragged_npz(args.val_yardstick)
        val_teacher = dict(np.load(str(args.val_teacher), allow_pickle=False))

    if args.verify_teacher:
        if val_seqs is None:
            raise ValueError("--verify-teacher requires --val-yardstick and --val-teacher!")
        rt = evaluate_yardstick(teacher, val_seqs, val_domains, val_teacher, device)
        print(f"[VERIFY TEACHER] KL(mlx||pt)={rt['kl']:.5f} | PPL={rt['ppl']:.3f} | Top1={rt['top1_agree']:.2f}%", flush=True)
        assert rt["kl"] < 0.05 and rt["top1_agree"] > 95.0, f"Teacher mismatch! {rt}"
        print("[VERIFY TEACHER] PASS! PyTorch CUDA teacher matches MLX teacher!", flush=True)
        return 0

    # 2. Build student directly on GPU (0 GB CPU RAM!) sharing teacher's frozen base weights
    student = Inkling2DenseStudent(base, ff_width=args.ff_width, lora_rank=args.lora_rank, loop_passes=args.loop_passes)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = args.work_dir / f"dense_ff{args.ff_width}_p{args.loop_passes}_latest.safetensors"
    best_ckpt = args.work_dir / f"dense_ff{args.ff_width}_p{args.loop_passes}_best.safetensors"
    ridge_cache = args.work_dir / f"dense_ff{args.ff_width}_p{args.loop_passes}_ridge_init.safetensors"
    alt_ridge = args.work_dir / f"ridge_init_ff{args.ff_width}_sc.safetensors"
    state_json = args.work_dir / f"dense_ff{args.ff_width}_p{args.loop_passes}_state.json"

    # Open ONE shared streaming mixer (reused for Ridge init + training to avoid duplicate PyArrow buffers!)
    stream: Iterator[list[int]] | None = None

    start_step = 0
    best_kl = 1e9
    if latest_ckpt.exists():
        student.load_mlx_compatible_ckpt(latest_ckpt)
        if state_json.exists():
            st = json.loads(state_json.read_text())
            start_step = int(st.get("step", 0))
            best_kl = float(st.get("best_kl", 1e9))
            print(f"[resume] Auto-resuming from {latest_ckpt} at step {start_step} (best_kl={best_kl:.4f})", flush=True)
    elif args.resume and args.resume.exists():
        student.load_mlx_compatible_ckpt(args.resume)
    elif args.ridge_init and args.ridge_init.exists():
        student.load_ridge_init(args.ridge_init)
        print(f"[init] Loaded cached Stage-0 Ridge init from {args.ridge_init}", flush=True)
    elif alt_ridge.exists():
        student.load_ridge_init(alt_ridge)
        print(f"[init] Loaded uploaded Stage-0 Ridge init from {alt_ridge}", flush=True)
    elif ridge_cache.exists():
        student.load_mlx_compatible_ckpt(ridge_cache)
        print(f"[init] Loaded cached Stage-0 Ridge init from {ridge_cache}", flush=True)
    elif args.reap_stats and args.reap_stats.exists():
        stream = build_streaming_token_mixer(tokenizer, seq_len=args.seq_len, seed=args.seed + start_step)
        compute_ridge_init_on_gpu(teacher, student, args.reap_stats, stream, n_calib_seqs=64, calib_batch=args.batch_size)
        student.save_mlx_compatible_ckpt(ridge_cache, {"stage": "ridge_init"})
        print(f"[init] Cached Stage-0 Ridge init -> {ridge_cache}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print("[init] WARNING: no resume/ridge_init/reap_stats provided; using Kaiming random FFN init!", flush=True)
        for ly in student.model.layers:
            for ffn in ly.mlp.ffns:
                nn.init.normal_(ffn.w_gate, std=0.02)
                nn.init.normal_(ffn.w_up, std=0.02)
                nn.init.zeros_(ffn.w_down)

    n_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum
    total_steps = max(1, args.total_tokens // toks_per_step)
    print(f"[student] Trainable={n_train/1e6:.1f}M | toks/step={toks_per_step:,} | total_steps={total_steps:,} ({args.total_tokens/1e6:.1f}M tok)", flush=True)

    # Parameter groups (FFNs at full LR, attention LoRAs + norms + queries at attn_lr_scale)
    ffn_params, other_params = [], []
    for k, p in student.named_parameters():
        if not p.requires_grad:
            continue
        (ffn_params if ".ffns." in k else other_params).append(p)
    param_groups = [
        {"params": ffn_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": other_params, "lr": args.lr * args.attn_lr_scale, "weight_decay": 0.0},
    ]
    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.95))
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))

    if val_seqs is not None:
        r0 = evaluate_yardstick(student, val_seqs, val_domains, val_teacher, device)
        best_kl = min(best_kl, r0["kl"])
        print(f"[eval] step {start_step:5d} | KL={r0['kl']:.4f} | PPL={r0['ppl']:.3f} | Top1={r0['top1_agree']:.1f}% | "
              f"code={r0.get('kl_code',0):.3f} math={r0.get('kl_math',0):.3f} prose={r0.get('kl_prose',0):.3f} tool={r0.get('kl_tool_trace',0):.3f}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tap_visits = list(range(args.hidden_stride, len(student.sched), args.hidden_stride)) + [len(student.sched)] if args.hidden_weight > 0 else []
    if stream is None:
        stream = build_streaming_token_mixer(tokenizer, seq_len=args.seq_len, seed=args.seed + start_step)
    # Pre-warm streaming prefetch queue before starting the throughput timer
    print(f"[data] Pre-warming streaming prefetch buffer... | RAM={host_ram_gb():.1f}GB", flush=True)
    first_seq = next(stream)
    def _stream_with_first():
        yield first_seq
        yield from stream
    data_iter = _stream_with_first()

    warmup = max(20, min(200, total_steps // 20))
    qat_start_step = int(total_steps * args.qat_start_frac)
    t_train = time.monotonic()
    t_win = t_train
    win_steps = 0

    for step in range(start_step, total_steps):
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        if step < warmup:
            lr_mult = float(step + 1) / float(warmup)
        else:
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        optimizer.param_groups[0]["lr"] = args.lr * lr_mult
        optimizer.param_groups[1]["lr"] = args.lr * args.attn_lr_scale * lr_mult
        hw = args.hidden_weight_end + (args.hidden_weight - args.hidden_weight_end) * 0.5 * (1.0 + math.cos(math.pi * float(step) / float(max(1, total_steps))))

        if step == qat_start_step and args.qat_start_frac < 1.0:
            student.set_qat_w4(True)
            print(f"[qat] Enabled ANE-native W4 per-channel STE QAT at step {step}!", flush=True)

        optimizer.zero_grad(set_to_none=True)
        step_kl = 0.0
        step_hl = 0.0
        prof_step = (step - start_step) in (0, 1, 9)
        t_data = t_teach = t_stud = t_bwd = 0.0

        for _ in range(args.grad_accum):
            tp0 = time.monotonic()
            batch_list = [next(data_iter) for _ in range(args.batch_size)]
            batch = torch.tensor(batch_list, dtype=torch.long, device=device)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            if prof_step:
                t_data += time.monotonic() - tp0
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tp1 = time.monotonic()

            with torch.no_grad():
                th_final, t_taps = teacher.forward_hidden(inp, tap_visits=tap_visits)
                t_top_ids, t_top_lp = teacher.topk_logprobs(th_final, top_k=64)
                del th_final
            if prof_step:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_teach += time.monotonic() - tp1
                tp2 = time.monotonic()

            sh_final, s_taps = student.forward_hidden(inp, tap_visits=tap_visits)
            loss_kl_ce, kl_val = student.chunked_distill_loss(sh_final, tgt, t_top_ids, t_top_lp, ce_weight=args.ce_weight)
            loss = loss_kl_ce
            hl_val = 0.0
            if tap_visits and hw > 0.0:
                hl = torch.zeros((), dtype=torch.float32, device=device)
                for st_t, tt_t in zip(s_taps, t_taps):
                    sf, tf = st_t.float(), tt_t.float()
                    diff2 = (sf - tf).pow(2).mean(dim=-1)
                    ref2 = tf.pow(2).mean(dim=-1) + 1e-4
                    hl = hl + (diff2 / ref2).mean()
                hl = hl / float(len(tap_visits))
                loss = loss + hw * hl
                hl_val = float(hl.item())
            if prof_step:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_stud += time.monotonic() - tp2
                tp3 = time.monotonic()

            (loss / float(args.grad_accum)).backward()
            if prof_step:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_bwd += time.monotonic() - tp3
            step_kl += kl_val / float(args.grad_accum)
            step_hl += hl_val / float(args.grad_accum)
            del t_taps, t_top_ids, t_top_lp, sh_final, s_taps, loss, loss_kl_ce

        gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
        optimizer.step()
        if (step + 1) % 20 == 0:
            trim_host_ram()
        win_steps += 1

        if (step + 1) % 10 == 0 or (step - start_step) in (0, 1) or (step + 1) == total_steps:
            now = time.monotonic()
            elapsed = now - t_train
            win_tps = (win_steps * toks_per_step) / max(now - t_win, 1e-3)
            t_win = now
            win_steps = 0
            vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            prof_str = f" | [data={t_data:.1f}s teach={t_teach:.1f}s stud={t_stud:.1f}s bwd={t_bwd:.1f}s]" if prof_step else ""
            print(
                f"  step {step + 1:5d}/{total_steps} | tok={(step + 1) * toks_per_step / 1e6:6.2f}M | "
                f"kl={step_kl:.4f} | h_mse={step_hl:.4f} (w={hw:.2f}) | gn={gnorm:.2f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e} | {win_tps:,.0f} tok/s | peak={vram:.1f}GB | RAM={host_ram_gb():.1f}GB | {elapsed/60:.1f}m{prof_str}",
                flush=True,
            )

        if val_seqs is not None and ((step + 1) % args.eval_every == 0 or (step + 1) == total_steps):
            rv = evaluate_yardstick(student, val_seqs, val_domains, val_teacher, device)
            mark = ""
            if rv["kl"] < best_kl:
                best_kl = rv["kl"]
                mark = " *BEST*"
                student.save_mlx_compatible_ckpt(best_ckpt, {"step": step + 1, "tokens": (step + 1) * toks_per_step, "val": rv, "qat": student.model.layers[0].mlp.ffns[0].qat_w4})
            print(
                f"[eval] step {step + 1:5d} | KL={rv['kl']:.4f} | PPL={rv['ppl']:.3f} | Top1={rv['top1_agree']:.1f}% | "
                f"code={rv.get('kl_code',0):.3f} math={rv.get('kl_math',0):.3f} json={rv.get('kl_json',0):.3f} "
                f"prose={rv.get('kl_prose',0):.3f} docs={rv.get('kl_docs',0):.3f} tool={rv.get('kl_tool_trace',0):.3f}{mark}",
                flush=True,
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == total_steps:
            student.save_mlx_compatible_ckpt(latest_ckpt, {"step": step + 1, "tokens": (step + 1) * toks_per_step, "best_kl": best_kl})
            state_json.write_text(json.dumps({"step": step + 1, "best_kl": best_kl, "tokens": (step + 1) * toks_per_step}, indent=2))

    # Post-training ANE W4 evaluation + greedy samples
    if val_seqs is not None:
        student.set_qat_w4(True)
        rq = evaluate_yardstick(student, val_seqs, val_domains, val_teacher, device)
        print(f"[FINAL W4 ANE EVAL] KL={rq['kl']:.4f} | PPL={rq['ppl']:.3f} | Top1={rq['top1_agree']:.1f}%", flush=True)
    run_greedy_samples(student, tokenizer, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
