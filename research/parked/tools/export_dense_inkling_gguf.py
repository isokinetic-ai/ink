#!/usr/bin/env python3
"""
Path A — Export Distilled Unrolled-Core Dense Inkling-2-Mini to Native `ink` GGUF.

Clones tokenizer, metadata, compact streamed `token_embd` (Q4_K), `output` (Q6_K),
and frozen conv/clip/rel_bias tensors from a base Inkling-2-Mini GGUF
(default: `models/Inkling-2-Mini-AD-IQ2_M.gguf`), merges the distilled attention
LoRAs into the unpruned base attention weights, updates all norms/queries/loop
controllers, drops the MoE expert/router tensors, and writes the 48 (or 36)
visit-indexed dense SwiGLU FFN tensors (`blk.{i}.v{p}.ffn_{gate,up,down}.weight`)
in lossless `Q8_0`.

Works seamlessly with checkpoints from BOTH:
  - Local MLX `research/parked/tools/distill_dense_inkling.py`
  - Colab H100/A100 `research/parked/tools/colab_distill_dense_inkling.py`
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from export_neo_gguf import (
    GGUF_TYPE_F32,
    GGUF_TYPE_Q8_0,
    gguf_tensor_nbytes,
    pack_gguf_str,
    quantize_q8_0,
    read_gguf_raw_kvs_and_tensors,
)

N_LAYERS = 24
LOOP_START = 6
LOOP_END = 18
H = 2304

MOE_DROP_SUBSTRS = (
    ".ffn_gate_inp.",
    ".exp_probs_b.",
    ".ffn_gate_up_exps.",
    ".ffn_down_exps.",
)


def is_global(li: int) -> bool:
    return li in (5, 11, 17, 23)


def dequantize_q8_0(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Dequantize GGUF Q8_0 buffer into float32 [rows, cols]."""
    rows, cols = shape
    assert cols % 32 == 0
    nb = rows * (cols // 32)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
    q = arr[:, 2:].view(np.int8).astype(np.float32)            # [nb, 32]
    return (q * d).reshape(rows, cols)


def load_safetensors_as_f32_dict(path: pathlib.Path) -> dict[str, np.ndarray]:
    """Load safetensors file into float32 numpy arrays (handles BF16 without torch)."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_start = 8 + hdr_len
        out: dict[str, np.ndarray] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(int(x) for x in meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype} for {k}")
            out[k] = arr
        return out


def dequant_mlx_affine_8bit(w_u32: np.ndarray, scales: np.ndarray, biases: np.ndarray, group_size: int = 64) -> np.ndarray:
    """Dequantize MLX 8-bit affine packed uint32 weight -> float32 [out, in]."""
    out_dim, packed_in = w_u32.shape
    in_dim = packed_in * 4
    u8 = np.ascontiguousarray(w_u32, dtype=np.uint32).view(np.uint8).reshape(out_dim, in_dim // group_size, group_size)
    return (u8.astype(np.float32) * scales[:, :, None] + biases[:, :, None]).reshape(out_dim, in_dim)


class BaseAttnWeightProvider:
    """Provides unpruned base attention matrices [out, in] in float32 from MLX shards or base GGUF."""

    def __init__(self, mlx_dir: pathlib.Path | None, base_gguf: pathlib.Path, base_doff: int, base_map: dict[str, tuple[tuple[int, ...], int, int]]):
        self.mlx_dir = mlx_dir
        self.base_gguf = base_gguf
        self.base_doff = base_doff
        self.base_map = base_map
        self.weight_map: dict[str, str] | None = None
        self._shard_cache: dict[str, tuple[int, dict[str, Any]]] = {}

        if mlx_dir is not None and (mlx_dir / "model.safetensors.index.json").exists():
            idx = json.loads((mlx_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.weight_map = idx["weight_map"]
            print(f"[export] Base attention source: MLX teacher {mlx_dir}", flush=True)
        else:
            print(f"[export] Base attention source: base GGUF Q8_0 {base_gguf}", flush=True)

    def _read_mlx_tensor(self, key: str) -> np.ndarray:
        assert self.mlx_dir is not None and self.weight_map is not None
        shard = self.weight_map[key]
        path = self.mlx_dir / shard
        if shard not in self._shard_cache:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            self._shard_cache[shard] = (8 + n, hdr)
        data_start, hdr = self._shard_cache[shard]
        meta = hdr[key]
        dtype = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        off0, off1 = meta["data_offsets"]
        with open(path, "rb") as f:
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
        if dtype == "U32":
            return np.frombuffer(raw, dtype=np.uint32).reshape(shape).copy()
        if dtype == "BF16":
            return (np.frombuffer(raw, dtype=np.uint16).reshape(shape).astype(np.uint32) << 16).view(np.float32)
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unexpected dtype {dtype} for {key}")

    def _read_gguf_q8(self, fb, name: str) -> np.ndarray:
        dims, ttype, boff = self.base_map[name]
        assert ttype == GGUF_TYPE_Q8_0, f"{name} is type {ttype}, expected Q8_0"
        nbytes = gguf_tensor_nbytes(ttype, dims)
        fb.seek(self.base_doff + boff)
        return dequantize_q8_0(fb.read(nbytes), (int(dims[1]), int(dims[0])))

    def get_proj(self, fb, li: int, proj: str) -> np.ndarray:
        if self.weight_map is not None:
            pfx = f"model.layers.{li}.attn.{proj}"
            w = self._read_mlx_tensor(f"{pfx}.weight")
            if w.dtype == np.uint32:
                s = self._read_mlx_tensor(f"{pfx}.scales")
                b = self._read_mlx_tensor(f"{pfx}.biases")
                return dequant_mlx_affine_8bit(w, s, b, group_size=64)
            return w.astype(np.float32)

        # Fallback: assemble from base GGUF Q8_0 tensors
        pfx = f"blk.{li}"
        if proj == "in_proj":
            parts = [
                self._read_gguf_q8(fb, f"{pfx}.attn_q.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_k.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_v.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_rel.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_gate.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_sink_proj.weight"),
            ]
            return np.concatenate(parts, axis=0)
        if proj == "q_proj":
            parts = [
                self._read_gguf_q8(fb, f"{pfx}.attn_q.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_rel.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_gate.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_sink_proj.weight"),
            ]
            return np.concatenate(parts, axis=0)
        if proj == "k_proj":
            return np.concatenate([
                self._read_gguf_q8(fb, f"{pfx}.attn_k.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_k_conv_proj.weight"),
            ], axis=0)
        if proj == "v_proj":
            return np.concatenate([
                self._read_gguf_q8(fb, f"{pfx}.attn_v.weight"),
                self._read_gguf_q8(fb, f"{pfx}.attn_v_conv_proj.weight"),
            ], axis=0)
        if proj == "o_proj":
            return self._read_gguf_q8(fb, f"{pfx}.attn_output.weight")
        raise ValueError(f"Unknown proj {proj}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Export distilled Path A dense unrolled Inkling-2-Mini to GGUF")
    ap.add_argument("--ckpt", type=pathlib.Path, required=True, help="Distilled student safetensors checkpoint")
    ap.add_argument("--base-gguf", type=pathlib.Path, default=REPO_ROOT / "models/Inkling-2-Mini-AD-IQ2_M.gguf")
    ap.add_argument("--mlx-model", type=pathlib.Path, default=None, help="Optional MLX teacher dir for exact base attention weights (default: auto-detect or fallback to --base-gguf)")
    ap.add_argument("--base-from-gguf", action="store_true", help="Force reading base attention weights from --base-gguf instead of MLX teacher")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output GGUF path")
    ap.add_argument("--no-softcap", action="store_true", help="Set dense_ffn_softcap=0 (plain SwiGLU without 4/25 tanh softcaps)")
    ap.add_argument("--name", type=str, default=None, help="Override general.name metadata")
    args = ap.parse_args()

    t0 = time.monotonic()
    print(f"[export] Loading checkpoint {args.ckpt} ...", flush=True)
    ckpt = load_safetensors_as_f32_dict(args.ckpt)

    # Auto-infer FF width and loop_passes from checkpoint
    sample_gate = ckpt["model.layers.0.mlp.ffns.0.w_gate"]
    ff_width, h_dim = int(sample_gate.shape[0]), int(sample_gate.shape[1])
    assert h_dim == H, f"Expected hidden size {H}, got {h_dim}"
    loop_passes = 0
    while f"model.layers.{LOOP_START}.mlp.ffns.{loop_passes}.w_gate" in ckpt:
        loop_passes += 1
    assert loop_passes in (1, 2, 3), f"Unexpected loop_passes={loop_passes}"
    total_visits = LOOP_START + loop_passes * (LOOP_END - LOOP_START) + (N_LAYERS - LOOP_END)
    use_softcap = 0 if args.no_softcap else 1
    model_name = args.name or f"Inkling-2-Mini-Dense-FF{ff_width}-p{loop_passes}"
    print(f"[export] Detected FF={ff_width}, loop_passes={loop_passes} ({total_visits} visits), softcap={use_softcap}, tensors={len(ckpt)}", flush=True)

    align, base_doff, raw_kvs, base_tensors = read_gguf_raw_kvs_and_tensors(args.base_gguf)
    base_map = {name: (dims, ttype, off) for name, dims, ttype, off in base_tensors}

    mlx_dir = None
    if not args.base_from_gguf:
        if args.mlx_model is not None:
            mlx_dir = args.mlx_model
        else:
            cand = pathlib.Path.home() / ".omlx/models/mlx-community/Inkling-2-Mini-oQ4e-mtp"
            try:
                if (cand / "model.safetensors.index.json").exists():
                    mlx_dir = cand
            except PermissionError:
                mlx_dir = None

    attn_provider = BaseAttnWeightProvider(mlx_dir, args.base_gguf, base_doff, base_map)

    # Update metadata KVs
    drop_kv_keys = {
        "inkling2_loop.expert_count",
        "inkling2_loop.expert_used_count",
        "ink.tq15.L",
    }
    new_kvs: list[tuple[str, int, bytes]] = []
    for k, vtype, vbytes in raw_kvs:
        if k in drop_kv_keys:
            continue
        if k == "general.name":
            new_kvs.append((k, 8, pack_gguf_str(model_name)))
        else:
            new_kvs.append((k, vtype, vbytes))
    new_kvs.append(("inkling2_loop.dense_unrolled", 4, struct.pack("<I", 1)))
    new_kvs.append(("inkling2_loop.dense_ff", 4, struct.pack("<I", ff_width)))
    new_kvs.append(("inkling2_loop.dense_ffn_softcap", 4, struct.pack("<I", use_softcap)))
    new_kvs.append(("inkling2_loop.loop_passes", 4, struct.pack("<I", loop_passes)))

    # Build output tensor directory: keep non-MoE base tensors + append per-visit dense FFNs per layer
    out_specs: list[tuple[str, tuple[int, ...], int, int | None]] = []
    layer_inserted: set[int] = set()
    for name, dims, ttype, base_off in base_tensors:
        if any(sub in name for sub in MOE_DROP_SUBSTRS):
            li = int(name.split(".")[1])
            if li not in layer_inserted:
                layer_inserted.add(li)
                n_v = loop_passes if (LOOP_START <= li < LOOP_END) else 1
                for p in range(n_v):
                    out_specs.append((f"blk.{li}.v{p}.ffn_gate.weight", (H, ff_width), GGUF_TYPE_Q8_0, None))
                    out_specs.append((f"blk.{li}.v{p}.ffn_up.weight", (H, ff_width), GGUF_TYPE_Q8_0, None))
                    out_specs.append((f"blk.{li}.v{p}.ffn_down.weight", (ff_width, H), GGUF_TYPE_Q8_0, None))
            continue
        out_specs.append((name, dims, ttype, base_off))

    out_tensors = []
    cur_off = 0
    for name, dims, ttype, base_off in out_specs:
        nbytes = gguf_tensor_nbytes(ttype, dims)
        cur_off = (cur_off + align - 1) // align * align
        out_tensors.append((name, dims, ttype, cur_off, nbytes, base_off))
        cur_off += nbytes

    # Build GGUF header
    hdr = bytearray()
    hdr += struct.pack("<4sIQQ", b"GGUF", 3, len(out_tensors), len(new_kvs))
    for k, vtype, vbytes in new_kvs:
        hdr += pack_gguf_str(k)
        hdr += struct.pack("<I", vtype)
        hdr += vbytes
    for name, dims, ttype, rel_off, *_ in out_tensors:
        hdr += pack_gguf_str(name)
        hdr += struct.pack("<I", len(dims))
        hdr += struct.pack(f"<{len(dims)}Q", *dims)
        hdr += struct.pack("<IQ", ttype, rel_off)
    out_doff = (len(hdr) + align - 1) // align * align
    hdr += b"\x00" * (out_doff - len(hdr))

    top_updates: dict[str, tuple[int, np.ndarray]] = {}
    if "model.final_input.query" in ckpt:
        q = ckpt["model.final_input.query"]
        top_updates["output_res_query.weight"] = (GGUF_TYPE_F32, q[0] if q.ndim == 2 else q)
    if "model.norm.weight" in ckpt:
        top_updates["output_norm.weight"] = (GGUF_TYPE_F32, ckpt["model.norm.weight"])

    def extract_layer_tensors(fb, li: int) -> dict[str, tuple[int, np.ndarray]]:
        res: dict[str, tuple[int, np.ndarray]] = {}
        pfx = f"blk.{li}"
        mpfx = f"model.layers.{li}"
        glob = is_global(li)

        # Norms & residual queries
        if li > 0 and f"{mpfx}.attn_input.query" in ckpt:
            q = ckpt[f"{mpfx}.attn_input.query"]
            res[f"{pfx}.attn_res_query.weight"] = (GGUF_TYPE_F32, q if glob else (q[0] if q.ndim == 2 else q))
        if f"{mpfx}.mlp_input.query" in ckpt:
            q = ckpt[f"{mpfx}.mlp_input.query"]
            res[f"{pfx}.ffn_res_query.weight"] = (GGUF_TYPE_F32, q[0] if q.ndim == 2 else q)
        if f"{mpfx}.mlp_norm.weight" in ckpt:
            res[f"{pfx}.ffn_norm.weight"] = (GGUF_TYPE_F32, ckpt[f"{mpfx}.mlp_norm.weight"])

        def merged_proj(proj: str) -> np.ndarray:
            w = attn_provider.get_proj(fb, li, proj)
            ka = f"{mpfx}.attn.{proj}.lora_a"
            kb = f"{mpfx}.attn.{proj}.lora_b"
            if ka in ckpt and kb in ckpt:
                w = w + (ckpt[kb] @ ckpt[ka])
            return w

        if not glob:
            if f"{mpfx}.attn_norm.weight" in ckpt:
                res[f"{pfx}.attn_norm.weight"] = (GGUF_TYPE_F32, ckpt[f"{mpfx}.attn_norm.weight"])
            W_in = merged_proj("in_proj")
            res[f"{pfx}.attn_q.weight"] = (GGUF_TYPE_Q8_0, W_in[0:3072])
            res[f"{pfx}.attn_k.weight"] = (GGUF_TYPE_Q8_0, W_in[3072:4096])
            res[f"{pfx}.attn_v.weight"] = (GGUF_TYPE_Q8_0, W_in[4096:5120])
            res[f"{pfx}.attn_rel.weight"] = (GGUF_TYPE_Q8_0, W_in[5120:5504])
            res[f"{pfx}.attn_gate.weight"] = (GGUF_TYPE_Q8_0, W_in[5504:8576])
            res[f"{pfx}.attn_sink_proj.weight"] = (GGUF_TYPE_Q8_0, W_in[8576:8600])
        else:
            if f"{mpfx}.q_input_norm.weight" in ckpt:
                res[f"{pfx}.attn_q_inp_norm.weight"] = (GGUF_TYPE_F32, ckpt[f"{mpfx}.q_input_norm.weight"])
            if f"{mpfx}.k_input_norm.weight" in ckpt:
                res[f"{pfx}.attn_k_inp_norm.weight"] = (GGUF_TYPE_F32, ckpt[f"{mpfx}.k_input_norm.weight"])
            if f"{mpfx}.v_input_norm.weight" in ckpt:
                res[f"{pfx}.attn_v_inp_norm.weight"] = (GGUF_TYPE_F32, ckpt[f"{mpfx}.v_input_norm.weight"])
            W_q = merged_proj("q_proj")
            W_k = merged_proj("k_proj")
            W_v = merged_proj("v_proj")
            res[f"{pfx}.attn_q.weight"] = (GGUF_TYPE_Q8_0, W_q[0:3072])
            res[f"{pfx}.attn_rel.weight"] = (GGUF_TYPE_Q8_0, W_q[3072:3456])
            res[f"{pfx}.attn_gate.weight"] = (GGUF_TYPE_Q8_0, W_q[3456:6528])
            res[f"{pfx}.attn_sink_proj.weight"] = (GGUF_TYPE_Q8_0, W_q[6528:6552])
            res[f"{pfx}.attn_k.weight"] = (GGUF_TYPE_Q8_0, W_k[0:1024])
            res[f"{pfx}.attn_k_conv_proj.weight"] = (GGUF_TYPE_Q8_0, W_k[1024:1056])
            res[f"{pfx}.attn_v.weight"] = (GGUF_TYPE_Q8_0, W_v[0:1024])
            res[f"{pfx}.attn_v_conv_proj.weight"] = (GGUF_TYPE_Q8_0, W_v[1024:1056])

        res[f"{pfx}.attn_output.weight"] = (GGUF_TYPE_Q8_0, merged_proj("o_proj"))

        if LOOP_START <= li < LOOP_END:
            if f"{mpfx}.loop_message.query" in ckpt:
                res[f"{pfx}.loop_msg_query.weight"] = (GGUF_TYPE_F32, ckpt[f"{mpfx}.loop_message.query"])
            if f"{mpfx}.loop_down" in ckpt and f"{mpfx}.loop_gain_forget" in ckpt:
                ld = ckpt[f"{mpfx}.loop_down"]          # [4, 2, 2304, 64]
                lgf = ckpt[f"{mpfx}.loop_gain_forget"]  # [4, 64, 4608]
                for ci, cname in enumerate(("q", "k", "v", "ffn")):
                    down_mat = np.concatenate([ld[ci, 0].T, ld[ci, 1].T], axis=1)  # [64, 4608]
                    gain_mat = lgf[ci, :, :H].T                                    # [2304, 64]
                    forg_mat = lgf[ci, :, H:].T                                    # [2304, 64]
                    res[f"{pfx}.loop_{cname}_ctrl_down.weight"] = (GGUF_TYPE_Q8_0, down_mat)
                    res[f"{pfx}.loop_{cname}_ctrl_gain.weight"] = (GGUF_TYPE_Q8_0, gain_mat)
                    res[f"{pfx}.loop_{cname}_ctrl_forget.weight"] = (GGUF_TYPE_Q8_0, forg_mat)

        # Visit-indexed dense FFNs
        n_v = loop_passes if (LOOP_START <= li < LOOP_END) else 1
        for p in range(n_v):
            res[f"{pfx}.v{p}.ffn_gate.weight"] = (GGUF_TYPE_Q8_0, ckpt[f"{mpfx}.mlp.ffns.{p}.w_gate"])
            res[f"{pfx}.v{p}.ffn_up.weight"] = (GGUF_TYPE_Q8_0, ckpt[f"{mpfx}.mlp.ffns.{p}.w_up"])
            res[f"{pfx}.v{p}.ffn_down.weight"] = (GGUF_TYPE_Q8_0, ckpt[f"{mpfx}.mlp.ffns.{p}.w_down"])

        return res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".gguf.tmp")

    layer_cache: dict[int, dict[str, tuple[int, np.ndarray]]] = {}
    tw0 = time.monotonic()
    with open(args.base_gguf, "rb") as fb, open(tmp_path, "wb") as fo:
        fo.write(hdr)
        for name, dims, ttype, rel_off, nbytes, base_off in out_tensors:
            pad = (out_doff + rel_off) - fo.tell()
            assert pad >= 0
            if pad:
                fo.write(b"\x00" * pad)

            if name in top_updates:
                tt, arr = top_updates[name]
                raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
                assert len(raw) == nbytes, f"{name}: {len(raw)} != {nbytes}"
                fo.write(raw)
            elif name.startswith("blk."):
                li = int(name.split(".")[1])
                if li not in layer_cache:
                    layer_cache.clear()
                    layer_cache[li] = extract_layer_tensors(fb, li)
                    print(f"  [L{li:02d}] packing layer ({loop_passes if LOOP_START <= li < LOOP_END else 1}v dense FF={ff_width}) ...", flush=True)
                if name in layer_cache[li]:
                    tt, arr = layer_cache[li][name]
                    raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes() if tt == GGUF_TYPE_F32 else quantize_q8_0(arr)
                    assert len(raw) == nbytes, f"{name}: {len(raw)} != {nbytes} (shape={arr.shape}, dims={dims})"
                    fo.write(raw)
                else:
                    assert base_off is not None
                    fb.seek(base_doff + base_off)
                    fo.write(fb.read(nbytes))
            else:
                assert base_off is not None
                fb.seek(base_doff + base_off)
                rem = nbytes
                while rem > 0:
                    chunk = fb.read(min(rem, 64 * 1024 * 1024))
                    fo.write(chunk)
                    rem -= len(chunk)

    tmp_path.replace(args.out)
    gb = args.out.stat().st_size / (1024 ** 3)
    print(f"[export] DONE -> {args.out} ({gb:.2f} GiB, {len(out_tensors)} tensors) in {time.monotonic() - t0:.1f}s (write {time.monotonic() - tw0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
