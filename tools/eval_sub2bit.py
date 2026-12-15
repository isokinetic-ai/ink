#!/usr/bin/env python3
"""
Track B (Step B4) — Controlled Sub-2-Bit Expert & Dense Q3 Quantization Ablation (MLX).

Evaluates candidate dense (`q4_g32`, `q3_g32`, `q3_g64`) and MoE expert (`FWHT-128 + Q2_LM`,
`TQ1_5 L=9/L=10`, `TQ1_25`, `TQ1_75`, and mixed gate_up/down) encodings on the exact same
fixed 5-domain validation yardstick (`val_yardstick.npz` + `val_teacher.npz`), computing
exact resident RAM footprint and quality (KL, PPL, Top-1 agreement) before locking in Metal kernels.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from prune_experts import (
    default_mlx_model_dir,
    evaluate_model_on_yardstick,
    load_ragged_npz,
    physical_slice_experts,
)
from tq15_codec import (
    TrellisCodec,
    fake_quant_affine_mx,
    fake_quant_fwht_lm2_mx,
)


def dequant_linear_mx(lin) -> Any:
    """Dequantize an MLX QuantizedLinear or return raw Linear weight as float32."""
    import mlx.core as mx
    if hasattr(lin, "scales"):
        return mx.dequantize(
            lin.weight,
            lin.scales,
            lin.get("biases"),
            group_size=lin.group_size,
            bits=lin.bits,
            mode=lin.mode,
        ).astype(mx.float32)
    return lin.weight.astype(mx.float32)


def dequant_expert_proj_mx(proj) -> Any:
    """Dequantize an MLX ExpertProj (`nvfp4` / `mxfp8` / `affine`) to exact FP32 [E, out, in]."""
    import mlx.core as mx
    w = mx.dequantize(
        proj.weight,
        proj.scales,
        proj.get("biases"),
        group_size=proj.group_size,
        bits=proj.bits,
        mode=proj.mode,
    ).astype(mx.float32)
    if proj.mode == "nvfp4":
        ps = proj.global_scale * (1.0 / (448.0 * 6.0))
        w = w * ps[:, None, None]
    return w


def apply_and_merge_recovery_delta(model, delta_path: pathlib.Path) -> None:
    """Apply `recovery_delta.safetensors` onto a physically sliced Inkling2 model and merge all LoRAs
    into plain FP32 weights (dense attention projections + surviving w2 experts) with zero runtime overhead."""
    import mlx.core as mx
    import mlx.nn as nn

    meta = json.loads(delta_path.with_suffix(".json").read_text(encoding="utf-8"))
    dense_r = int(meta["meta"].get("dense_rank", 32))
    w2_r = int(meta["meta"].get("w2_rank", 16))
    tensors = mx.load(str(delta_path))

    # 1. Top-level queries & norms
    if "model.final_input.query" in tensors:
        model.model.final_input.query = tensors["model.final_input.query"].astype(mx.float32)
    if "model.norm.weight" in tensors:
        model.model.norm.weight = tensors["model.norm.weight"].astype(mx.bfloat16)

    for li, layer in enumerate(model.layers):
        pfx = f"model.layers.{li}"
        # Routers
        if f"{pfx}.mlp.router_weight" in tensors:
            layer.mlp.router_weight = tensors[f"{pfx}.mlp.router_weight"].astype(mx.float32)
        if f"{pfx}.mlp.router_bias" in tensors:
            layer.mlp.router_bias = tensors[f"{pfx}.mlp.router_bias"].astype(mx.float32)
        # Residual queries & loop controllers
        if li > 0 and f"{pfx}.attn_input.query" in tensors:
            layer.attn_input.query = tensors[f"{pfx}.attn_input.query"].astype(mx.float32)
        if f"{pfx}.mlp_input.query" in tensors:
            layer.mlp_input.query = tensors[f"{pfx}.mlp_input.query"].astype(mx.float32)
        if hasattr(layer, "loop_message") and f"{pfx}.loop_message.query" in tensors:
            layer.loop_message.query = tensors[f"{pfx}.loop_message.query"].astype(mx.float32)
            layer.loop_down = tensors[f"{pfx}.loop_down"].astype(mx.float32)
            layer.loop_gain_forget = tensors[f"{pfx}.loop_gain_forget"].astype(mx.float32)
        # Norms
        for nname in ("attn_norm", "q_input_norm", "k_input_norm", "v_input_norm", "mlp_norm"):
            k = f"{pfx}.{nname}.weight"
            if k in tensors and hasattr(layer, nname):
                getattr(layer, nname).weight = tensors[k].astype(mx.bfloat16)

        # Merge dense attention LoRAs into plain nn.Linear (BF16)
        def merge_lin(mod_attr: str):
            ka = f"{pfx}.attn.{mod_attr}.lora_a"
            kb = f"{pfx}.attn.{mod_attr}.lora_b"
            if ka not in tensors:
                return
            orig = getattr(layer.attn, mod_attr)
            W = dequant_linear_mx(orig)
            a = tensors[ka].astype(mx.float32)  # [r, in]
            b = tensors[kb].astype(mx.float32)  # [out, r]
            W = W + (b @ a)  # scale = alpha/r = 1.0
            new_lin = nn.Linear(W.shape[1], W.shape[0], bias=False)
            new_lin.weight = W.astype(mx.bfloat16)
            setattr(layer.attn, mod_attr, new_lin)

        if dense_r > 0:
            if layer.attn.sliding:
                merge_lin("in_proj")
            else:
                merge_lin("q_proj")
                merge_lin("k_proj")
                merge_lin("v_proj")
            merge_lin("o_proj")

        # Merge w2 LoRA + exp_gain into FP32/BF16 expert weights (stored in DenseExpertProj)
        k_eg = f"{pfx}.mlp.experts.w2.exp_gain"
        k_wa = f"{pfx}.mlp.experts.w2.lora_a"
        k_wb = f"{pfx}.mlp.experts.w2.lora_b"
        if k_eg in tensors or k_wa in tensors:
            orig_w2 = layer.mlp.experts.w2
            # Raw dequantized weight BEFORE global_scale
            raw_w2 = mx.dequantize(
                orig_w2.weight,
                orig_w2.scales,
                orig_w2.get("biases"),
                group_size=orig_w2.group_size,
                bits=orig_w2.bits,
                mode=orig_w2.mode,
            ).astype(mx.float32)
            if k_wa in tensors and w2_r > 0:
                a = tensors[k_wa].astype(mx.float32)  # [E, in, r]
                b = tensors[k_wb].astype(mx.float32)  # [E, r, out]
                # Forward added (x @ a @ b) * scale in raw_w2 output domain -> delta_W_T = a @ b -> delta_W = (a @ b)^T
                delta_w = mx.matmul(a, b).swapaxes(-1, -2)  # [E, out, in]
                raw_w2 = raw_w2 + delta_w
            ps = orig_w2.global_scale * (1.0 / (448.0 * 6.0)) if orig_w2.mode == "nvfp4" else mx.ones((raw_w2.shape[0],), dtype=mx.float32)
            if k_eg in tensors:
                ps = ps * tensors[k_eg].astype(mx.float32)
            merged_w2 = raw_w2 * ps[:, None, None]

            # Replace w2 with a fast BF16 gather_mm wrapper for exact evaluation/quantization
            layer.mlp.experts.w2 = DenseExpertProj(merged_w2.astype(mx.bfloat16))
        mx.eval(layer.parameters())


class DenseExpertProj:
    """Plain BF16 expert projection `[E, out, in]` for exact quantization simulation."""
    def __init__(self, weight_bf16):
        self.weight = weight_bf16  # [E, out, in]
        self.mode = "dense"

    def post_scale(self, idx):
        return None

    def __call__(self, x, idx, sorted_indices):
        import mlx.core as mx
        # gather_mm expects rhs [E, in, out]
        wt = self.weight.swapaxes(-1, -2)
        return mx.gather_mm(x.astype(mx.bfloat16), wt, rhs_indices=idx, sorted_indices=sorted_indices)


def get_expert_weight_f32(proj):
    import mlx.core as mx
    if getattr(proj, "mode", None) == "dense":
        return proj.weight.astype(mx.float32)
    return dequant_expert_proj_mx(proj)


def compute_footprint_mib(total_experts: int, dense_mode: str, gu_bpw: float, dn_bpw: float) -> float:
    non_moe_mib = 54.0 + 138.0 + 70.0  # resident norms/routers/ctrl + lm_q2 + KV_Q4/scratch
    dense_params = 644_677_632
    dense_bpw = {"q8": 8.5, "q4_g32": 5.0, "q3_g32": 4.0, "q3_g64": 3.5}[dense_mode]
    dense_mib = dense_params * dense_bpw / 8.0 / (1024 * 1024)
    gu_mib = total_experts * (2304 * 2304) * gu_bpw / 8.0 / (1024 * 1024)
    dn_mib = total_experts * (2304 * 1152) * dn_bpw / 8.0 / (1024 * 1024)
    return non_moe_mib + dense_mib + gu_mib + dn_mib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b")
    ap.add_argument("--mlx-model", type=pathlib.Path, default=default_mlx_model_dir())
    ap.add_argument("--plan", type=pathlib.Path, required=True)
    ap.add_argument("--recovery-delta", type=pathlib.Path, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--lut-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b/luts")
    args = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    import omlx.patches.inkling2 as i2

    i2.apply_inkling2_patch()
    args.lut_dir.mkdir(parents=True, exist_ok=True)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    top_k = args.top_k if args.top_k is not None else int(plan["top_k"])
    keep_indices = [np.array(k, dtype=np.int32) for k in plan["keep_indices"]]
    total_e = int(plan["total_experts"])

    val_seqs, _ = load_ragged_npz(args.data_dir / "val_yardstick.npz")
    val_teacher = dict(np.load(args.data_dir / "val_teacher.npz", allow_pickle=False))

    # Train or load canonical FP16 Trellis LUTs
    codecs: dict[str, TrellisCodec] = {}
    for cname, (L, K, V) in [
        ("tq15_L9",   (9, 3, 2)),
        ("tq15_L10",  (10, 3, 2)),
        ("tq125_L10", (10, 5, 4)),
    ]:
        lp = args.lut_dir / f"{cname}.npz"
        if lp.exists():
            codecs[cname] = TrellisCodec.load_lut(lp)
            print(f"[sub2b] Loaded cached LUT {lp.name}", flush=True)
        else:
            t0 = time.monotonic()
            c = TrellisCodec(L=L, K_bits=K, V_weights=V)
            sq = c.train_gaussian_lut(n_iters=40, batch_blocks=4096)
            c.save_lut(lp)
            codecs[cname] = c
            print(f"[sub2b] Trained {cname} LUT in {time.monotonic()-t0:.1f}s -> Gaussian SQNR={sq:.2f} dB", flush=True)

    def load_base_recovered():
        m, _ = mlx_lm.load(str(args.mlx_model))
        for layer in m.layers:
            layer._pre_compiled = layer._pre
            layer._post_compiled = layer._post
        physical_slice_experts(m, keep_indices, top_k=top_k)
        if args.recovery_delta is not None and args.recovery_delta.exists():
            apply_and_merge_recovery_delta(m, args.recovery_delta)
        return m

    def quantize_dense_inplace(m, dense_mode: str):
        if dense_mode == "q8":
            return
        bits, gs = {"q4_g32": (4, 32), "q3_g32": (3, 32), "q3_g64": (3, 64)}[dense_mode]
        for layer in m.layers:
            attn = layer.attn
            attrs = ["in_proj", "o_proj"] if attn.sliding else ["q_proj", "k_proj", "v_proj", "o_proj"]
            for a in attrs:
                orig = getattr(attn, a)
                W = dequant_linear_mx(orig)
                Wq = fake_quant_affine_mx(W, bits=bits, group_size=gs)
                nl = nn.Linear(W.shape[1], W.shape[0], bias=False)
                nl.weight = Wq.astype(mx.bfloat16)
                setattr(attn, a, nl)
            mx.eval(layer.attn.parameters())

    def quantize_experts_inplace(m, gu_mode: str, dn_mode: str):
        def q_one(W_f32, mode: str):
            if mode == "fp":
                return W_f32.astype(mx.bfloat16)
            if mode == "q2_lm":
                return fake_quant_fwht_lm2_mx(W_f32).astype(mx.bfloat16)
            codec = codecs[mode]
            # Process expert-by-expert to keep peak GPU RAM tiny!
            E = int(W_f32.shape[0])
            outs = []
            for e in range(E):
                outs.append(codec.fake_quant_matrix_mx(W_f32[e], tail_bite_passes=2).astype(mx.bfloat16))
                if (e + 1) % 16 == 0:
                    mx.eval(outs[-1])
            res = mx.stack(outs, axis=0)
            mx.eval(res)
            return res

        for li, layer in enumerate(m.layers):
            if gu_mode != "fp":
                W13 = get_expert_weight_f32(layer.mlp.experts.w13)
                layer.mlp.experts.w13 = DenseExpertProj(q_one(W13, gu_mode))
            if dn_mode != "fp":
                W2 = get_expert_weight_f32(layer.mlp.experts.w2)
                layer.mlp.experts.w2 = DenseExpertProj(q_one(W2, dn_mode))
            mx.clear_cache()

    bpw_map = {
        "fp": 4.5,
        "q2_lm": 2.125,
        "tq175_L10": 1.875,
        "tq15_L10": 1.625,
        "tq15_L9": 1.625,
        "tq125_L10": 1.375,
    }

    experiments = [
        ("0_recovered_fp",          "q8",     "fp",        "fp"),
        ("1_dense_q4_g32_only",     "q4_g32", "fp",        "fp"),
        ("2_dense_q3_g32_only",     "q3_g32", "fp",        "fp"),
        ("3_dense_q3_g64_only",     "q3_g64", "fp",        "fp"),
        ("4_moe_q2_lm_ref",         "q3_g32", "q2_lm",     "q2_lm"),
        ("5_moe_tq15_L9_all",       "q3_g32", "tq15_L9",   "tq15_L9"),
        ("6_moe_tq15_L10_all",      "q3_g32", "tq15_L10",  "tq15_L10"),
        ("7_moe_tq15_L10_q3g64",    "q3_g64", "tq15_L10",  "tq15_L10"),
        ("8_moe_tq15_L10_q4dense",  "q4_g32", "tq15_L10",  "tq15_L10"),
        ("9_moe_mix_125gu_15dn",    "q3_g32", "tq125_L10", "tq15_L10"),
        ("10_moe_mix_15gu_q2dn",    "q3_g64", "tq15_L10",  "q2_lm"),
    ]

    print(
        f"\n{'Experiment':24s} | {'Footprint':9s} | {'KL':7s} | {'PPL':6s} | {'dPPL':6s} | "
        f"{'Top1%':6s} | {'code':6s} | {'math':6s} | {'json':6s} | {'prose':6s} | {'docs':6s}",
        flush=True,
    )
    print("-" * 116, flush=True)

    all_res = []
    for ename, dmode, gumode, dnmode in experiments:
        t0 = time.monotonic()
        m = load_base_recovered()
        quantize_dense_inplace(m, dmode)
        quantize_experts_inplace(m, gumode, dnmode)
        r = evaluate_model_on_yardstick(m, val_seqs, val_teacher)
        dt = time.monotonic() - t0
        fp_mib = compute_footprint_mib(total_e, dmode, bpw_map[gumode], bpw_map[dnmode])
        print(
            f"{ename:24s} | {fp_mib/1024:6.2f}GiB | {r['kl']:7.4f} | {r['ppl']:6.3f} | {r['delta_ppl']:+6.3f} | "
            f"{r['top1_agree']:5.1f}% | {r.get('kl_code',0):6.4f} | {r.get('kl_math',0):6.4f} | "
            f"{r.get('kl_json',0):6.4f} | {r.get('kl_prose',0):6.4f} | {r.get('kl_docs',0):6.4f}  ({dt:.0f}s)",
            flush=True,
        )
        all_res.append({
            "name": ename,
            "dense": dmode,
            "gu": gumode,
            "dn": dnmode,
            "footprint_mib": fp_mib,
            "metrics": r,
        })
        del m
        mx.clear_cache()

    out_path = args.data_dir / "sub2bit_ablation_results.json"
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\n[sub2b] Saved ablation results -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
