#!/usr/bin/env python3
"""
Track B (Step B4) — Export Pruned & Recovered Inkling-2-Mini to Native `ink` GGUF (`TQ1_5`).

Clones the full tokenizer & GGUF v3 metadata from `models/Inkling-2-Mini-AD-IQ2_M.gguf`
(keeping its compact streamed `Q4_K` token_embd and `Q6_K` output lm_head untouched),
applies the pruning plan + merged MLX recovery delta (`recovery_delta.safetensors`),
quantizes surviving MoE experts (`gate_up` de-interleaved to `[gate | up]` + `down`) via
FWHT-128 + canonical circular `TQ1_5` (GGUF type 43, 26 B / 128 weights = 1.625 bpw),
and exports a self-contained ~2.8 GiB GGUF ready for `ink-tool pack --dense q3` (`INKX0003`).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from eval_sub2bit import apply_and_merge_recovery_delta, dequant_linear_mx, get_expert_weight_f32
from prune_experts import default_mlx_model_dir, physical_slice_experts
from tq15_codec import TrellisCodec, fwht128_mx

GGUF_TYPE_F32 = 0
GGUF_TYPE_Q8_0 = 8
GGUF_TYPE_TQ1_5 = 43


def quantize_q8_0(w: np.ndarray) -> bytes:
    wf = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(wf), axis=1, keepdims=True)
    d_f16 = (amax / 127.0).astype(np.float16)
    d_eff = d_f16.astype(np.float32)
    inv = np.where(d_eff > 0.0, 1.0 / d_eff, 0.0)
    qs = np.clip(np.rint(wf * inv), -127, 127).astype(np.int8)
    out = np.empty((wf.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def pack_tq15_tensor(W_mx, codec: TrellisCodec, row_gain_np: np.ndarray | None = None) -> bytes:
    """Encode [E, rows, cols] float32 MLX tensor into GGUF_TYPE_TQ1_5 raw bytes using Metal GPU.

    Layout per 128-weight block (26 bytes):
      - uint16 (float16) scale `d` (2 bytes)
      - uint32[6] circular 192-bit L=9 trellis stream (24 bytes)

    If `row_gain_np` (`[E, rows]` float32) is supplied from Stage-2 QAT polish, each block's
    scale is multiplied by `row_gain_np[e, row]` BEFORE rounding to FP16 (zero runtime overhead!).
    """
    import mlx.core as mx

    E, rows, cols = [int(x) for x in W_mx.shape]
    assert cols % 128 == 0
    nb_row = cols // 128
    buf = bytearray(E * rows * nb_row * 26)
    view = memoryview(buf)
    exp_bytes = rows * nb_row * 26

    for e in range(E):
        w_rot = fwht128_mx(W_mx[e]).reshape(-1, 128)  # [rows * nb_row, 128]
        _, scales_mx, bits_mx = codec.encode_tq15_blocks_mx(w_rot)
        mx.eval(scales_mx, bits_mx)
        scales = np.array(scales_mx, dtype=np.float16)
        bits = np.array(bits_mx, dtype=np.uint32)
        if row_gain_np is not None:
            g = np.repeat(row_gain_np[e].astype(np.float32), nb_row)
            scales = (scales.astype(np.float32) * g).astype(np.float16)
        B = scales.shape[0]
        blk = np.empty((B, 26), dtype=np.uint8)
        blk[:, :2] = scales.view(np.uint8).reshape(B, 2)
        blk[:, 2:] = bits.view(np.uint8).reshape(B, 24)
        view[e * exp_bytes : (e + 1) * exp_bytes] = blk.tobytes()
    return bytes(buf)


def read_gguf_raw_kvs_and_tensors(path: pathlib.Path):
    """Parse raw KV entries (preserving exact binary blobs) and tensor directory from a source GGUF."""
    with open(path, "rb") as f:
        magic, ver, n_t, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def skip_val(t: int):
            if t in (0, 1, 7):
                f.seek(1, 1)
            elif t in (2, 3):
                f.seek(2, 1)
            elif t in (4, 5, 6):
                f.seek(4, 1)
            elif t in (10, 11, 12):
                f.seek(8, 1)
            elif t == 8:
                f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    for _ in range(cnt):
                        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                else:
                    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
                    f.seek(cnt * sz, 1)
            else:
                raise ValueError(f"Unknown GGUF kv type {t}")

        align = 32
        raw_kvs: list[tuple[str, int, bytes]] = []
        for _ in range(n_kv):
            k = read_str()
            vtype = struct.unpack("<I", f.read(4))[0]
            p0 = f.tell()
            skip_val(vtype)
            p1 = f.tell()
            f.seek(p0)
            vbytes = f.read(p1 - p0)
            if k == "general.alignment" and vtype == 4:
                align = struct.unpack("<I", vbytes)[0]
            raw_kvs.append((k, vtype, vbytes))

        tensors = []
        for _ in range(n_t):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype, off))

        pos = f.tell()
        data_off = (pos + align - 1) // align * align
        return align, data_off, raw_kvs, tensors


def gguf_tensor_nbytes(ttype: int, dims: tuple[int, ...]) -> int:
    ne0 = dims[0]
    rows = 1
    for d in dims[1:]:
        rows *= d
    row_b = {
        0: ne0 * 4,
        1: ne0 * 2,
        6: (ne0 // 32) * 22,
        8: (ne0 // 32) * 34,
        12: (ne0 // 256) * 144,
        14: (ne0 // 256) * 210,
        16: (ne0 // 256) * 66,
        20: (ne0 // 32) * 18,
        30: ne0 * 2,
        42: (ne0 // 64) * 18,
        43: (ne0 // 128) * 26,
    }[ttype]
    return row_b * rows


def pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-gguf", type=pathlib.Path, default=REPO_ROOT / "models/Inkling-2-Mini-AD-IQ2_M.gguf")
    ap.add_argument("--mlx-model", type=pathlib.Path, default=default_mlx_model_dir())
    ap.add_argument("--plan", type=pathlib.Path, required=True)
    ap.add_argument("--recovery-delta", type=pathlib.Path, default=None)
    ap.add_argument("--polish-delta", type=pathlib.Path, default=None, help="Optional Stage-2 TQ1_5+Q3 QAT polish safetensors")
    ap.add_argument("--lut", type=pathlib.Path, required=True, help="Canonical TQ1_5 LUT .npz")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--verify-alignment", action="store_true", help="Cross-check dense/loop layout against base GGUF")
    args = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    import omlx.patches.inkling2 as i2

    i2.apply_inkling2_patch()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    counts = [int(c) for c in plan["counts"]]
    keep_indices = [np.array(k, dtype=np.int32) for k in plan["keep_indices"]]
    top_k = args.top_k if args.top_k is not None else int(plan["top_k"])
    codec = TrellisCodec.load_lut(args.lut)

    t0 = time.monotonic()
    model, _ = mlx_lm.load(str(args.mlx_model))
    for layer in model.layers:
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post
    physical_slice_experts(model, keep_indices, top_k=top_k)
    if args.recovery_delta is not None and args.recovery_delta.exists():
        apply_and_merge_recovery_delta(model, args.recovery_delta)
        print(f"[export] Applied & merged Stage-1 recovery delta {args.recovery_delta.name}", flush=True)

    # Optional Stage-2 QAT polish delta (merges dense Q3-STE LoRAs, updates routers/norms/queries/ctrl,
    # and extracts per-row TQ1_5 scale multipliers to absorb into FP16 block scales!)
    polish_gu_gains: dict[int, np.ndarray] = {}
    polish_dn_gains: dict[int, np.ndarray] = {}
    if args.polish_delta is not None and args.polish_delta.exists():
        pt = mx.load(str(args.polish_delta))
        if "model.final_input.query" in pt:
            model.model.final_input.query = pt["model.final_input.query"].astype(mx.float32)
        if "model.norm.weight" in pt:
            model.model.norm.weight = pt["model.norm.weight"].astype(mx.bfloat16)
        for li, layer in enumerate(model.layers):
            pfx = f"model.layers.{li}"
            if f"{pfx}.mlp.router_weight" in pt:
                layer.mlp.router_weight = pt[f"{pfx}.mlp.router_weight"].astype(mx.float32)
            if f"{pfx}.mlp.router_bias" in pt:
                layer.mlp.router_bias = pt[f"{pfx}.mlp.router_bias"].astype(mx.float32)
            if li > 0 and f"{pfx}.attn_input.query" in pt:
                layer.attn_input.query = pt[f"{pfx}.attn_input.query"].astype(mx.float32)
            if f"{pfx}.mlp_input.query" in pt:
                layer.mlp_input.query = pt[f"{pfx}.mlp_input.query"].astype(mx.float32)
            if hasattr(layer, "loop_message") and f"{pfx}.loop_message.query" in pt:
                layer.loop_message.query = pt[f"{pfx}.loop_message.query"].astype(mx.float32)
                layer.loop_down = pt[f"{pfx}.loop_down"].astype(mx.float32)
                layer.loop_gain_forget = pt[f"{pfx}.loop_gain_forget"].astype(mx.float32)
            for nname in ("attn_norm", "q_input_norm", "k_input_norm", "v_input_norm", "mlp_norm"):
                k = f"{pfx}.{nname}.weight"
                if k in pt and hasattr(layer, nname):
                    getattr(layer, nname).weight = pt[k].astype(mx.bfloat16)
            # Merge Stage-2 dense Q3-STE LoRAs
            attn = layer.attn
            for a in (["in_proj", "o_proj"] if attn.sliding else ["q_proj", "k_proj", "v_proj", "o_proj"]):
                ka = f"{pfx}.attn.{a}.lora_a"
                kb = f"{pfx}.attn.{a}.lora_b"
                if ka in pt:
                    W = dequant_linear_mx(getattr(attn, a))
                    W = W + (pt[kb].astype(mx.float32) @ pt[ka].astype(mx.float32))
                    nl = nn.Linear(W.shape[1], W.shape[0], bias=False)
                    nl.weight = W.astype(mx.bfloat16)
                    setattr(attn, a, nl)
            # Extract per-row TQ1_5 scale multipliers (de-interleave w13 gains to match GGUF [gate | up]!)
            k_g13 = f"{pfx}.mlp.experts.w13.row_gain"
            k_g2 = f"{pfx}.mlp.experts.w2.row_gain"
            if k_g13 in pt:
                g13 = np.array(pt[k_g13].astype(mx.float32))
                polish_gu_gains[li] = np.concatenate([g13[:, 0::2], g13[:, 1::2]], axis=1)
            if k_g2 in pt:
                polish_dn_gains[li] = np.array(pt[k_g2].astype(mx.float32))
            mx.eval(layer.parameters())
        print(f"[export] Applied Stage-2 QAT polish delta {args.polish_delta.name}", flush=True)

    print(f"[export] Model ready ({sum(counts)}E, top_k={top_k}) in {time.monotonic() - t0:.1f}s", flush=True)

    align, base_doff, raw_kvs, base_tensors = read_gguf_raw_kvs_and_tensors(args.base_gguf)

    # Update metadata KVs
    new_kvs = []
    for k, vtype, vbytes in raw_kvs:
        if k == "general.name":
            new_kvs.append((k, 8, pack_gguf_str(f"Inkling-2-Mini-Neo-2GB-{sum(counts)}E-k{top_k}")))
        elif k == "inkling2_loop.expert_used_count":
            new_kvs.append((k, 4, struct.pack("<I", top_k)))
        elif k == "inkling2_loop.expert_count":
            new_kvs.append((k, 4, struct.pack("<I", max(counts))))
        else:
            new_kvs.append((k, vtype, vbytes))
    # Embed canonical TQ1_5 LUT metadata (also compiled into ink)
    new_kvs.append(("ink.tq15.L", 4, struct.pack("<I", codec.L)))

    # Build dictionary of updated tensor producers -> (new_dims, new_ttype, payload_bytes)
    # Note: to keep memory low, we stream-write tensor data directly after computing exact sizes!
    updated_meta: dict[str, tuple[tuple[int, ...], int]] = {}
    for name, dims, ttype, _ in base_tensors:
        if ".ffn_gate_up_exps." in name:
            li = int(name.split(".")[1])
            updated_meta[name] = ((2304, 2304, counts[li]), GGUF_TYPE_TQ1_5)
        elif ".ffn_down_exps." in name:
            li = int(name.split(".")[1])
            updated_meta[name] = ((1152, 2304, counts[li]), GGUF_TYPE_TQ1_5)
        elif ".ffn_gate_inp." in name:
            li = int(name.split(".")[1])
            updated_meta[name] = ((2304, counts[li]), GGUF_TYPE_F32)
        elif ".exp_probs_b." in name:
            li = int(name.split(".")[1])
            updated_meta[name] = ((counts[li],), GGUF_TYPE_F32)
        else:
            updated_meta[name] = (dims, ttype)

    # Compute exact new offsets
    out_tensors = []
    cur_off = 0
    for name, dims, ttype, base_off in base_tensors:
        ndims, ntype = updated_meta[name]
        nbytes = gguf_tensor_nbytes(ntype, ndims)
        cur_off = (cur_off + align - 1) // align * align
        out_tensors.append((name, ndims, ntype, cur_off, nbytes, dims, ttype, base_off))
        cur_off += nbytes

    # Pre-extract MLX layer dense matrices helper
    def extract_layer_tensors(li: int) -> dict[str, tuple[int, np.ndarray]]:
        layer = model.layers[li]
        attn = layer.attn
        res: dict[str, tuple[int, np.ndarray]] = {}
        pfx = f"blk.{li}"
        # Norms & queries (F32)
        if li > 0:
            q_arr = np.array(layer.attn_input.query.astype(mx.float32))
            res[f"{pfx}.attn_res_query.weight"] = (GGUF_TYPE_F32, q_arr[0] if attn.sliding else q_arr)
        res[f"{pfx}.ffn_res_query.weight"] = (GGUF_TYPE_F32, np.array(layer.mlp_input.query[0].astype(mx.float32)))
        res[f"{pfx}.ffn_norm.weight"] = (GGUF_TYPE_F32, np.array(layer.mlp_norm.weight.astype(mx.float32)))
        res[f"{pfx}.ffn_gate_inp.weight"] = (GGUF_TYPE_F32, np.array(layer.mlp.router_weight.astype(mx.float32)))
        res[f"{pfx}.exp_probs_b.bias"] = (GGUF_TYPE_F32, np.array(layer.mlp.router_bias.astype(mx.float32)))

        if attn.sliding:
            res[f"{pfx}.attn_norm.weight"] = (GGUF_TYPE_F32, np.array(layer.attn_norm.weight.astype(mx.float32)))
            W_in = np.array(dequant_linear_mx(attn.in_proj), dtype=np.float32)  # [8600, 2304]
            res[f"{pfx}.attn_q.weight"] = (GGUF_TYPE_Q8_0, W_in[0:3072])
            res[f"{pfx}.attn_k.weight"] = (GGUF_TYPE_Q8_0, W_in[3072:4096])
            res[f"{pfx}.attn_v.weight"] = (GGUF_TYPE_Q8_0, W_in[4096:5120])
            res[f"{pfx}.attn_rel.weight"] = (GGUF_TYPE_Q8_0, W_in[5120:5504])
            res[f"{pfx}.attn_gate.weight"] = (GGUF_TYPE_Q8_0, W_in[5504:8576])
            res[f"{pfx}.attn_sink_proj.weight"] = (GGUF_TYPE_Q8_0, W_in[8576:8600])
        else:
            res[f"{pfx}.attn_q_inp_norm.weight"] = (GGUF_TYPE_F32, np.array(layer.q_input_norm.weight.astype(mx.float32)))
            res[f"{pfx}.attn_k_inp_norm.weight"] = (GGUF_TYPE_F32, np.array(layer.k_input_norm.weight.astype(mx.float32)))
            res[f"{pfx}.attn_v_inp_norm.weight"] = (GGUF_TYPE_F32, np.array(layer.v_input_norm.weight.astype(mx.float32)))
            W_q = np.array(dequant_linear_mx(attn.q_proj), dtype=np.float32)
            W_k = np.array(dequant_linear_mx(attn.k_proj), dtype=np.float32)
            W_v = np.array(dequant_linear_mx(attn.v_proj), dtype=np.float32)
            res[f"{pfx}.attn_q.weight"] = (GGUF_TYPE_Q8_0, W_q[0:3072])
            res[f"{pfx}.attn_rel.weight"] = (GGUF_TYPE_Q8_0, W_q[3072:3456])
            res[f"{pfx}.attn_gate.weight"] = (GGUF_TYPE_Q8_0, W_q[3456:6528])
            res[f"{pfx}.attn_sink_proj.weight"] = (GGUF_TYPE_Q8_0, W_q[6528:6552])
            res[f"{pfx}.attn_k.weight"] = (GGUF_TYPE_Q8_0, W_k[0:1024])
            res[f"{pfx}.attn_k_conv_proj.weight"] = (GGUF_TYPE_Q8_0, W_k[1024:1056])
            res[f"{pfx}.attn_v.weight"] = (GGUF_TYPE_Q8_0, W_v[0:1024])
            res[f"{pfx}.attn_v_conv_proj.weight"] = (GGUF_TYPE_Q8_0, W_v[1024:1056])

        res[f"{pfx}.attn_output.weight"] = (GGUF_TYPE_Q8_0, np.array(dequant_linear_mx(attn.o_proj), dtype=np.float32))

        if hasattr(layer, "loop_message"):
            res[f"{pfx}.loop_msg_query.weight"] = (GGUF_TYPE_F32, np.array(layer.loop_message.query.astype(mx.float32)))
            ld = np.array(layer.loop_down.astype(mx.float32))          # [4, 2, 2304, 64]
            lgf = np.array(layer.loop_gain_forget.astype(mx.float32))  # [4, 64, 4608]
            for ci, cname in enumerate(("q", "k", "v", "ffn")):
                down_mat = np.concatenate([ld[ci, 0].T, ld[ci, 1].T], axis=1)  # [64, 4608]
                gain_mat = lgf[ci, :, :2304].T                                 # [2304, 64]
                forg_mat = lgf[ci, :, 2304:].T                                 # [2304, 64]
                res[f"{pfx}.loop_{cname}_ctrl_down.weight"] = (GGUF_TYPE_Q8_0, down_mat)
                res[f"{pfx}.loop_{cname}_ctrl_gain.weight"] = (GGUF_TYPE_Q8_0, gain_mat)
                res[f"{pfx}.loop_{cname}_ctrl_forget.weight"] = (GGUF_TYPE_Q8_0, forg_mat)
        return res

    # Build header bytes
    hdr = bytearray()
    hdr += struct.pack("<4sIQQ", b"GGUF", 3, len(out_tensors), len(new_kvs))
    for k, vtype, vbytes in new_kvs:
        hdr += pack_gguf_str(k)
        hdr += struct.pack("<I", vtype)
        hdr += vbytes
    for name, ndims, ntype, rel_off, *_ in out_tensors:
        hdr += pack_gguf_str(name)
        hdr += struct.pack("<I", len(ndims))
        hdr += struct.pack(f"<{len(ndims)}Q", *ndims)
        hdr += struct.pack("<IQ", ntype, rel_off)
    out_doff = (len(hdr) + align - 1) // align * align
    hdr += b"\x00" * (out_doff - len(hdr))

    top_updates = {
        "output_res_query.weight": (GGUF_TYPE_F32, np.array(model.model.final_input.query[0].astype(mx.float32))),
        "output_norm.weight": (GGUF_TYPE_F32, np.array(model.model.norm.weight.astype(mx.float32))),
    }

    layer_cache: dict[int, dict[str, tuple[int, np.ndarray]]] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".gguf.tmp")

    tw0 = time.monotonic()
    with open(args.base_gguf, "rb") as fb, open(tmp_path, "wb") as fo:
        fo.write(hdr)
        for ti, (name, ndims, ntype, rel_off, nbytes, bdims, btype, boff) in enumerate(out_tensors):
            pad = (out_doff + rel_off) - fo.tell()
            assert pad >= 0
            if pad:
                fo.write(b"\x00" * pad)

            if ".ffn_gate_up_exps." in name:
                li = int(name.split(".")[1])
                te0 = time.monotonic()
                W13 = get_expert_weight_f32(model.layers[li].mlp.experts.w13)  # [E, 2304, 2304] interleaved
                # De-interleave to GGUF layout: [gate 0..1151 | up 0..1151]
                W_gguf = mx.concatenate([W13[:, 0::2, :], W13[:, 1::2, :]], axis=1)
                payload = pack_tq15_tensor(W_gguf, codec, row_gain_np=polish_gu_gains.get(li))
                assert len(payload) == nbytes
                fo.write(payload)
                mx.clear_cache()
                print(f"  [L{li:02d}] packed gate_up ({counts[li]}E, {len(payload)/1e6:.1f} MB) in {time.monotonic()-te0:.1f}s", flush=True)
            elif ".ffn_down_exps." in name:
                li = int(name.split(".")[1])
                te0 = time.monotonic()
                W2 = get_expert_weight_f32(model.layers[li].mlp.experts.w2)  # [E, 2304, 1152]
                payload = pack_tq15_tensor(W2, codec, row_gain_np=polish_dn_gains.get(li))
                assert len(payload) == nbytes
                fo.write(payload)
                mx.clear_cache()
                print(f"  [L{li:02d}] packed down    ({counts[li]}E, {len(payload)/1e6:.1f} MB) in {time.monotonic()-te0:.1f}s", flush=True)
            elif name in top_updates:
                tt, arr = top_updates[name]
                raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
                assert len(raw) == nbytes
                fo.write(raw)
            elif name.startswith("blk."):
                li = int(name.split(".")[1])
                if li not in layer_cache:
                    layer_cache.clear()
                    layer_cache[li] = extract_layer_tensors(li)
                if name in layer_cache[li]:
                    tt, arr = layer_cache[li][name]
                    raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes() if tt == GGUF_TYPE_F32 else quantize_q8_0(arr)
                    assert len(raw) == nbytes, f"{name}: {len(raw)} != {nbytes}"
                    fo.write(raw)
                else:
                    # Copy untouched tensor (convs, clips, rel_bias) byte-for-byte from base GGUF
                    fb.seek(base_doff + boff)
                    fo.write(fb.read(nbytes))
            else:
                # Copy untouched top-level tensor (token_embd Q4_K, token_embd_norm F32, output Q6_K)
                fb.seek(base_doff + boff)
                rem = nbytes
                while rem > 0:
                    chunk = fb.read(min(rem, 64 * 1024 * 1024))
                    fo.write(chunk)
                    rem -= len(chunk)

    tmp_path.replace(args.out)
    gb = args.out.stat().st_size / (1024 ** 3)
    print(f"[export] DONE -> {args.out} ({gb:.2f} GiB) in {time.monotonic() - tw0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
