#!/usr/bin/env python3
"""Convert a Hugging Face PEFT LoRA directory (adapter_model.safetensors + adapter_config.json)
into a GGUF LoRA file loadable by `ink --lora` and `ink-server --lora`.

Supports standard dense attention projections (q/k/v/o/rel/gate/sink/k_conv_proj/v_conv_proj)
and MoE expert projections (gate_proj/up_proj/gate_up_proj/down_proj).
Zero third-party dependencies beyond Python stdlib + numpy (and safetensors if available,
with a built-in pure-Python safetensors reader fallback).
"""
import argparse
import array
import json
import os
import re
import struct
import sys
from pathlib import Path

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_TYPE_F32 = 0
GGUF_TYPE_F16 = 1
GGUF_TYPE_BF16 = 30
GGUF_KV_FLOAT32 = 6
GGUF_KV_STRING = 8

HF_TO_INK_DENSE = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.out_proj": "attn_output",
    "self_attn.rel_proj": "attn_rel",
    "self_attn.gate_proj": "attn_gate",
    "self_attn.sink_proj": "attn_sink",
    "self_attn.k_conv_proj": "attn_k_conv_proj",
    "self_attn.v_conv_proj": "attn_v_conv_proj",
    "attn.q_proj": "attn_q",
    "attn.k_proj": "attn_k",
    "attn.v_proj": "attn_v",
    "attn.o_proj": "attn_output",
}

HF_TO_INK_MOE = {
    "gate_proj": "ffn_gate_exps",
    "up_proj": "ffn_up_exps",
    "gate_up_proj": "ffn_gate_up_exps",
    "down_proj": "ffn_down_exps",
}


def read_safetensors(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        out = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            f.seek(base + off0)
            out[k] = (meta["dtype"], tuple(meta["shape"]), f.read(off1 - off0))
        return out


def to_gguf_bytes(dtype: str, shape: tuple[int, ...], raw: bytes) -> tuple[int, bytes]:
    if dtype == "F16":
        return GGUF_TYPE_F16, raw
    if dtype == "BF16":
        return GGUF_TYPE_BF16, raw
    if dtype == "F32":
        return GGUF_TYPE_F32, raw
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def write_gguf(out_path: Path, kvs: list[tuple[str, int, object]], tensors: list[tuple[str, tuple[int, ...], int, bytes]]):
    alignment = 32

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs))
    for k, vtype, val in kvs:
        buf += pack_str(k)
        buf += struct.pack("<I", vtype)
        if vtype == GGUF_KV_STRING:
            buf += pack_str(val)
        elif vtype == GGUF_KV_FLOAT32:
            buf += struct.pack("<f", float(val))
        else:
            raise ValueError(f"Unsupported kv type {vtype}")

    # Compute tensor data offsets
    offset = 0
    offsets = []
    for name, ne, gtype, data in tensors:
        pad = (alignment - (offset % alignment)) % alignment
        offset += pad
        offsets.append(offset)
        offset += len(data)

    for (name, ne, gtype, _), off in zip(tensors, offsets):
        buf += pack_str(name)
        buf += struct.pack("<I", len(ne))
        for d in ne:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", gtype, off)

    hdr_pad = (alignment - (len(buf) % alignment)) % alignment
    buf += b"\x00" * hdr_pad

    with open(out_path, "wb") as f:
        f.write(buf)
        written = 0
        for (_, _, _, data), off in zip(tensors, offsets):
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(data)
            written += len(data)


def map_key(name: str):
    # Strip PEFT prefix: base_model.model.model.layers.<L>.<rest>.lora_{A,B}[.default].weight
    m = re.search(r"layers\.(\d+)\.(.+?)\.(lora_[AB])(?:\.[^.]+)?\.weight$", name)
    if not m:
        return None
    layer = int(m.group(1))
    sub = m.group(2)
    ab = "lora_a" if m.group(3) == "lora_A" else "lora_b"
    if sub in HF_TO_INK_DENSE:
        return ("dense", layer, HF_TO_INK_DENSE[sub], None, ab)
    mm = re.search(r"experts\.(\d+)\.(\w+)$", sub)
    if mm and mm.group(2) in HF_TO_INK_MOE:
        return ("moe_exp", layer, HF_TO_INK_MOE[mm.group(2)], int(mm.group(1)), ab)
    if sub.endswith("gate_up_proj") or sub.endswith("down_proj") or sub.endswith("gate_proj") or sub.endswith("up_proj"):
        tail = sub.split(".")[-1]
        if tail in HF_TO_INK_MOE:
            return ("moe_3d", layer, HF_TO_INK_MOE[tail], None, ab)
    return None


def main():
    ap = argparse.ArgumentParser(description="Convert HF PEFT LoRA to Inkling 2 GGUF LoRA")
    ap.add_argument("adapter_dir", type=Path, help="PEFT adapter directory (containing adapter_model.safetensors)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output .gguf path")
    ap.add_argument("--alpha", type=float, default=None, help="Override lora_alpha")
    args = ap.parse_args()

    cfg_path = args.adapter_dir / "adapter_config.json"
    st_path = args.adapter_dir / "adapter_model.safetensors"
    if not st_path.exists():
        sys.exit(f"error: missing {st_path}")
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    alpha = args.alpha if args.alpha is not None else float(cfg.get("lora_alpha", cfg.get("r", 16)))

    raw_tensors = read_safetensors(st_path)
    out_tensors = []
    moe_buckets = {}  # (layer, ink_name, ab) -> dict[exp_id, (shape, f16_bytes)]

    for k, (dtype, shape, raw) in sorted(raw_tensors.items()):
        mapped = map_key(k)
        if not mapped:
            continue
        kind, layer, ink_name, eid, ab = mapped
        gtype, data = to_gguf_bytes(dtype, shape, raw)
        if kind == "dense":
            # PyTorch (rows, cols) -> GGUF ne = (cols, rows)
            ne = (shape[1], shape[0])
            out_tensors.append((f"blk.{layer}.{ink_name}.weight.{ab}", ne, gtype, data))
        elif kind == "moe_3d":
            # PyTorch (128, rows, cols) -> GGUF ne = (cols, rows, 128)
            ne = (shape[2], shape[1], shape[0])
            out_tensors.append((f"blk.{layer}.{ink_name}.weight.{ab}", ne, gtype, data))
        elif kind == "moe_exp":
            moe_buckets.setdefault((layer, ink_name, ab), {})[eid] = (shape, gtype, data)

    for (layer, ink_name, ab), exps in sorted(moe_buckets.items()):
        sample_shape, gtype, sample_data = next(iter(exps.values()))
        zero = bytes(len(sample_data))
        packed = b"".join(exps[e][2] if e in exps else zero for e in range(128))
        ne = (sample_shape[1], sample_shape[0], 128)
        out_tensors.append((f"blk.{layer}.{ink_name}.weight.{ab}", ne, gtype, packed))

    if not out_tensors:
        sys.exit("error: no matching Inkling 2 LoRA tensors found in safetensors")

    kvs = [
        ("general.type", GGUF_KV_STRING, "adapter"),
        ("general.architecture", GGUF_KV_STRING, "inkling2_loop"),
        ("adapter.type", GGUF_KV_STRING, "lora"),
        ("adapter.lora.alpha", GGUF_KV_FLOAT32, alpha),
    ]
    write_gguf(args.out, kvs, out_tensors)
    print(f"wrote {len(out_tensors)} tensors (alpha={alpha:g}) to {args.out}")


if __name__ == "__main__":
    main()
