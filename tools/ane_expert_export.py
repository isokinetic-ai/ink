#!/usr/bin/env python3
"""Write one MoE layer (or half) as a compiled-expert ANE program for tools/ane_expert_probe.mm.

Every expert becomes one ANE procedure with 2-bit weights baked in, so the GPU no longer unpacks weights for it.
Weights are FWHT-128 rotated and quantized to four Lloyd-Max levels with one scale per row. Inputs arrive rotated, as
in the engine; the rotation in front of `down` is a grouped convolution inside the graph.

    python tools/ane_expert_export.py layer.npz OUT --widths 256     # needs an MLX Python, see export_neo_gguf.py

layer.npz holds one layer's W13 [E, 2304, 2304] (gate rows, then up rows), W2 [E, 2304, 1152], and captured inputs
X [T, 2304] with routed experts I [T, K].
"""
import argparse
import struct
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tq15_codec import fwht128_mx, hadamard_matrix  # noqa: E402

LEVELS = np.array([-1.5104176, -0.45278004, 0.45278004, 1.5104176], np.float32)
THRESHOLD = 0.9815988
H, FF = 2304, 1152


def quantize(W, iters=6):
    """Indices [R, C] and one scale per row, for weights rotated along their inputs."""
    w = fwht128_mx(W)
    s = mx.sqrt(mx.mean(w * w, axis=1, keepdims=True))
    levels = mx.array(LEVELS)
    for _ in range(iters + 1):
        n = w / s
        idx = (n >= -THRESHOLD).astype(mx.int32) + (n >= 0).astype(mx.int32) + (n >= THRESHOLD).astype(mx.int32)
        u = levels[idx]
        used, s = s, mx.sum(w * u, axis=1, keepdims=True) / mx.sum(u * u, axis=1, keepdims=True)
    return np.array(idx.astype(mx.uint8)), np.array(used)[:, 0], u * used


def pack2(idx):
    q = idx.reshape(-1, 4)
    return (q[:, 0] | q[:, 1] << 2 | q[:, 2] << 4 | q[:, 3] << 6).astype(np.uint8)


class Blob:
    """MIL weight.bin: 64-byte file header, then a 64-byte header in front of every 64-byte-aligned payload."""

    def __init__(self):
        self.data, self.count = bytearray(64), 0
        self.data[4:8] = struct.pack("<I", 2)

    def add(self, dtype, a):
        raw = a.tobytes()
        self.data += bytes(-len(self.data) % 64)
        at = len(self.data)
        self.data += struct.pack("<IIQQ", 0xDEADBEEF, dtype, len(raw), at + 64).ljust(64, b"\0") + raw
        self.count += 1
        self.data[0:4] = struct.pack("<I", self.count)
        return at


def blob(o):
    return f'BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64({o}))'


def conv(x, w, out, shape, groups=1):
    return (f"        tensor<fp16, {shape}> {out} = conv(x = {x}, weight = {w}, strides = tensor<int32, [2]>([1, 1]), "
            f'pad_type = string("valid"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), '
            f"groups = int32({groups}));\n")


def lut(name, rows, cols, o_idx, o_lut, bits=2):
    return (f"        tensor<fp16, [{rows}, {cols}, 1, 1]> {name} = constexpr_lut_to_dense(indices = tensor<uint{bits}, "
            f"[{rows}, {cols}, 1, 1]>({blob(o_idx)}), lut = tensor<fp16, [1, 1, 1, 1, {1 << bits}, 1]>({blob(o_lut)}));\n")


def procedure(name, N, o):
    row = ((2 * N + 63) // 64) * 32          # fp16 elements per IOSurface row
    strides = f"[{H * row}, {H * row}, {row}, 1]"
    surf = f"tensor_buffer<fp16, shape=[1, 1, {H}, {N}], strides={strides}, interleave_factors=[1, 1, 1, 1]>"
    t = lambda c: f"tensor<fp16, [1, {c}, 1, {N}]>"
    scale = lambda n, off: f"        tensor<fp16, [1, {H}, 1, 1]> {n} = const()[name = string(\"{name}_{n}\"), val = tensor<fp16, [1, {H}, 1, 1]>({blob(off)})];\n"
    s = f"    func {name}<ios18>({surf} x) {{\n"
    s += f"        tensor<fp16, [1, 1, {H}, {N}]> x0 = tensor_buffer_to_tensor<ios17>(input = x);\n"
    s += f"        {t(H)} xt = reshape(shape = tensor<int32, [4]>([1, {H}, 1, {N}]), x = x0);\n"
    s += lut("wgu", H, H, o["gu"], o["lut"]) + conv("xt", "wgu", "gu0", f"[1, {H}, 1, {N}]") + scale("sgu", o["sgu"])
    s += f"        {t(H)} gu = mul(x = gu0, y = sgu);\n"
    for v, at in (("g", 0), ("u", FF)):
        s += f"        {t(FF)} {v} = slice_by_size(x = gu, begin = tensor<int32, [4]>([0, {at}, 0, 0]), size = tensor<int32, [4]>([1, {FF}, 1, {N}]));\n"
    for out, op in (("gsc", "mul(x = g, y = fp16(0.25))"), ("gth", "tanh(x = gsc)"), ("gcap", "mul(x = gth, y = fp16(4.0))"),
                    ("gsig", "sigmoid(x = g)"), ("ga", "mul(x = gcap, y = gsig)"), ("usc", "mul(x = u, y = fp16(0.04))"),
                    ("uth", "tanh(x = usc)"), ("ucap", "mul(x = uth, y = fp16(25.0))"), ("h", "mul(x = ga, y = ucap)")):
        s += f"        {t(FF)} {out} = {op};\n"
    s += lut("wh", FF, 128, o["had"], o["hlut"], 1) + conv("h", "wh", "hr", f"[1, {FF}, 1, {N}]", FF // 128)
    s += lut("wdn", H, FF, o["dn"], o["lut"]) + conv("hr", "wdn", "d0", f"[1, {H}, 1, {N}]") + scale("sdn", o["sdn"])
    s += f"        {t(H)} yt = mul(x = d0, y = sdn);\n"
    s += f"        tensor<fp16, [1, 1, {H}, {N}]> yr = reshape(shape = tensor<int32, [4]>([1, 1, {H}, {N}]), x = yt);\n"
    s += f"        {surf} y = tensor_to_tensor_buffer<ios17>(input = yr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>({strides}));\n"
    return s + "    } -> (y);\n"


def activation(y):
    g, u = y[:, :FF], y[:, FF:]
    return mx.tanh(g / 4) * 4 * mx.sigmoid(g) * mx.tanh(u / 25) * 25


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layer", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--widths", type=int, nargs="+", default=[256], help="Token widths, one procedure each per expert")
    ap.add_argument("--experts", type=int, default=64, help="The compiler takes 96 procedures (experts x widths), not 128")
    args = ap.parse_args()
    z = np.load(args.layer)
    X, I = z["X"], z["I"]
    (args.out / "weights").mkdir(parents=True, exist_ok=True)
    bf, mil = Blob(), "program(1.3)\n{\n"
    o_lut = bf.add(1, LEVELS.astype(np.float16))
    had = np.tile((hadamard_matrix(128) > 0).astype(np.uint8), (FF // 128, 1))
    o_had = bf.add(9, np.packbits(had.reshape(-1), bitorder="little"))     # 1-bit
    r = 1 / np.sqrt(128)
    o_hlut = bf.add(1, np.array([-r, r], np.float16))
    N = max(args.widths)
    xs, ys, rows = [], [], []
    W13, W2 = z["W13"], z["W2"]
    for e in range(args.experts):
        (ig, sg, qg), (idn, sd, qd) = quantize(mx.array(W13[e]).astype(mx.float32)), quantize(mx.array(W2[e]).astype(mx.float32))
        o = dict(lut=o_lut, had=o_had, hlut=o_hlut, gu=bf.add(10, pack2(ig)), sgu=bf.add(1, sg.astype(np.float16)),
                 dn=bf.add(10, pack2(idn)), sdn=bf.add(1, sd.astype(np.float16)))
        for w in args.widths:
            mil += procedure(f"e{e}_{w}", w, o)
        # Real inputs routed to this expert, topped up with other tokens; the reference is float math on the same weights.
        x = X[(I == e).any(1)][:N]
        rows.append(len(x))
        x = mx.array(np.concatenate([x, X[:N - len(x)]]))
        xr = fwht128_mx(x)
        y = fwht128_mx(activation(xr @ qg.T)) @ qd.T
        xs.append(np.array(xr.astype(mx.float16)).T)
        ys.append(np.array(y.astype(mx.float16)).T)
    (args.out / "model.mil").write_text(mil + "}\n")
    (args.out / "weights/weight.bin").write_bytes(bf.data)
    np.stack(xs[:16]).tofile(args.out / "x.f16")      # [16, H, N]
    np.stack(ys[:16]).tofile(args.out / "y.f16")
    print(f"{args.experts} experts, widths {args.widths}, {len(bf.data) / 1e6:.0f} MB; routed rows used {rows[:16]}")


if __name__ == "__main__":
    main()
