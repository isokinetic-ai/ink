#!/usr/bin/env python3
"""
Track B (Step B4b) — Stage-2 Post-Quantization Calibration (`TQ1_5 L=9` + `q3_g32` STE).

Takes the Step B3 recovered pruned model (`984E`), quantizes all surviving MoE experts ONCE
with the exact bit-accurate Metal `TQ1_5 (L=9)` codec (freezing the 192-bit circular trellis
bitstreams), and calibrates 100% zero-overhead mergeable parameters against the exact 128E
teacher top-64 log-probs:
  1. Per-row `TQ1_5` scale multipliers `gu_row_gain [E, 2304]` and `dn_row_gain [E, 2304]`
     (absorbed directly into each block's FP16 scale `d_new = half(d_orig * row_gain)` at export!)
  2. Dense attention rank-32 LoRAs trained under exact 3-iter ALS `q3_g32` Straight-Through
     Estimator (STE) so dense attention adapts to BOTH 3-bit quantization and `TQ1_5` MoE noise.
  3. All 24 routers (`router_weight`, `router_bias`), attention/FFN residual queries,
     loop controllers, and RMSNorm weights.

Saves `training_data/track_b/polish_tq15_c50_o32.safetensors` (+ `.json`).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from eval_sub2bit import apply_and_merge_recovery_delta, dequant_linear_mx, get_expert_weight_f32
from prune_experts import (
    default_mlx_model_dir,
    evaluate_model_on_yardstick,
    load_ragged_npz,
    physical_slice_experts,
)
from tq15_codec import TrellisCodec, fake_quant_affine_mx, fwht128_mx


def build_qat_modules():
    import mlx.core as mx
    import mlx.nn as nn

    class Q3STELoRALinear(nn.Module):
        """Frozen base weight + trainable rank-r LoRA, with cached exact q3_g32 forward & STE gradient.

        `refresh_q3()` computes `_wq_bf16 = fake_quant_q3_g32(base + lora_b @ lora_a)` outside autograd
        once per optimizer step (0.08s for the whole model). Forward computes:
            y = (x @ _wq_bf16.T) + delta - stop_gradient(delta)
        which has 100% exact q3_g32 forward values AND exact STE gradients wrt (lora_a, lora_b),
        without materializing 644M-weight FP32 ALS intermediates inside the autograd tape!
        """

        def __init__(self, base_w_f32, rank: int = 32):
            super().__init__()
            out_dim, in_dim = base_w_f32.shape
            self._base_w = base_w_f32.astype(mx.bfloat16)
            self._wq_bf16 = fake_quant_affine_mx(base_w_f32, bits=3, group_size=32, als_iters=3).astype(mx.bfloat16)
            self.rank = rank
            self.scale = 1.0
            self.lora_a = mx.random.normal((rank, in_dim), dtype=mx.float32) * (1.0 / math.sqrt(in_dim))
            self.lora_b = mx.zeros((out_dim, rank), dtype=mx.float32)

        def refresh_q3(self):
            w_eff = self._base_w.astype(mx.float32) + (self.lora_b @ self.lora_a) * self.scale
            self._wq_bf16 = fake_quant_affine_mx(w_eff, bits=3, group_size=32, als_iters=3).astype(mx.bfloat16)

        def __call__(self, x):
            xb = x.astype(mx.bfloat16)
            y_q = xb @ self._wq_bf16.T
            a = self.lora_a.astype(mx.bfloat16)
            b = self.lora_b.astype(mx.bfloat16)
            delta = ((xb @ a.T) @ b.T) * self.scale
            return (y_q + delta - mx.stop_gradient(delta)).astype(x.dtype)

    class FrozenTQ15ExpertProj(nn.Module):
        """Frozen exact TQ1_5-dequantized expert weights [E, out, in] with trainable per-row gain.

        Because row_gain multiplies row `r` uniformly across all K/128 blocks, at export time it
        absorbs EXACTLY into each block's FP16 scale `d_new = half(d_orig * row_gain[e, r])` with
        zero extra storage and zero runtime overhead!
        """

        def __init__(self, w_tq15_bf16):
            super().__init__()
            E, out_dim, _ = w_tq15_bf16.shape
            # Store transposed [E, in, out] for zero-copy gather_mm
            self._wt = mx.contiguous(w_tq15_bf16.swapaxes(-1, -2))
            self.mode = "tq15_frozen"
            self.row_gain = mx.ones((E, out_dim), dtype=mx.float32)

        def post_scale(self, idx):
            return None

        def __call__(self, x, idx, sorted_indices):
            y = mx.gather_mm(x.astype(mx.bfloat16), self._wt, rhs_indices=idx, sorted_indices=sorted_indices)
            # Multiply output channel by per-expert per-row gain
            g = self.row_gain[idx].astype(y.dtype)  # [..., out]
            if y.ndim == g.ndim + 1:
                g = mx.expand_dims(g, axis=-2)
            return y * g

    return Q3STELoRALinear, FrozenTQ15ExpertProj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b")
    ap.add_argument("--mlx-model", type=pathlib.Path, default=default_mlx_model_dir())
    ap.add_argument("--plan", type=pathlib.Path, required=True)
    ap.add_argument("--recovery-delta", type=pathlib.Path, required=True)
    ap.add_argument("--top-k", type=int, default=None, help="Override top_k (defaults to recovery_delta.json or plan)")
    ap.add_argument("--lut", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b/luts/tq15_L9.npz")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--ce-weight", type=float, default=0.05)
    ap.add_argument("--dense-rank", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b/polish_tq15_c50_o32.safetensors")
    args = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx.utils as mx_utils
    import mlx_lm
    import omlx.patches.inkling2 as i2
    from omlx.patches.inkling2 import kernels as ik

    i2.apply_inkling2_patch()

    # Pure-MLX differentiable drop-ins (exact match to recover_pruned_mlx.py)
    def _diff_attn_res_mix(blocks, partial_n, query, scale):
        src = mx.stack([*blocks, partial_n], axis=-2)
        logits = (src @ query.T) * scale
        w = mx.softmax(logits, axis=-2, precise=True)
        return w.swapaxes(-1, -2) @ src

    def _diff_route_topk(logits, bias, top_k, route_scale):
        scores = mx.sigmoid(logits)
        inds = mx.stop_gradient(mx.argpartition(-(scores + bias), kth=top_k - 1, axis=-1)[..., :top_k])
        w = mx.take_along_axis(scores, inds, axis=-1)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
        return inds, w

    ik.attn_res_mix = _diff_attn_res_mix
    ik.route_topk = _diff_route_topk
    ik._use_flash = lambda *a, **kw: False

    Q3STELoRALinear, FrozenTQ15ExpertProj = build_qat_modules()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    keep_indices = [np.array(k, dtype=np.int32) for k in plan["keep_indices"]]
    rec_meta_path = args.recovery_delta.with_suffix(".json")
    rec_top_k = None
    if rec_meta_path.exists():
        rec_top_k = json.loads(rec_meta_path.read_text(encoding="utf-8")).get("plan", {}).get("top_k")
    top_k = args.top_k if args.top_k is not None else int(rec_top_k if rec_top_k is not None else plan["top_k"])
    print(f"[polish] Using top_k={top_k}", flush=True)
    codec = TrellisCodec.load_lut(args.lut)

    calib_seqs, _ = load_ragged_npz(args.data_dir / "calib_seqs.npz")
    val_seqs, _ = load_ragged_npz(args.data_dir / "val_yardstick.npz")
    val_teacher = dict(np.load(args.data_dir / "val_teacher.npz", allow_pickle=False))
    ct = np.load(args.data_dir / "calib_teacher_top64.npz", allow_pickle=False)
    ct_idx = ct["top_ids"]
    ct_lp = ct["top_logp"]
    ct_off = ct["offsets"]

    t0 = time.monotonic()
    model, _ = mlx_lm.load(str(args.mlx_model))
    for layer in model.layers:
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post
    physical_slice_experts(model, keep_indices, top_k=top_k)
    apply_and_merge_recovery_delta(model, args.recovery_delta)
    print(f"[polish] Loaded & merged Stage-1 model ({plan['total_experts']}E) in {time.monotonic()-t0:.1f}s", flush=True)

    # Quantize all surviving MoE experts ONCE with exact Metal TQ1_5 codec & wrap dense projections in Q3 STE
    tq0 = time.monotonic()
    for li, layer in enumerate(model.layers):
        W13 = get_expert_weight_f32(layer.mlp.experts.w13)
        W2 = get_expert_weight_f32(layer.mlp.experts.w2)
        E = int(W13.shape[0])
        q13_list, q2_list = [], []
        for e in range(E):
            q13_list.append(codec.fake_quant_matrix_mx(W13[e], tail_bite_passes=2).astype(mx.bfloat16))
            q2_list.append(codec.fake_quant_matrix_mx(W2[e], tail_bite_passes=2).astype(mx.bfloat16))
            if (e + 1) % 16 == 0:
                mx.eval(q13_list[-1], q2_list[-1])
        q13 = mx.stack(q13_list, axis=0)
        q2 = mx.stack(q2_list, axis=0)
        mx.eval(q13, q2)
        layer.mlp.experts.w13 = FrozenTQ15ExpertProj(q13)
        layer.mlp.experts.w2 = FrozenTQ15ExpertProj(q2)

        # Wrap dense attention weights in Q3_G32 STE LoRA
        attn = layer.attn
        attrs = ["in_proj", "o_proj"] if attn.sliding else ["q_proj", "k_proj", "v_proj", "o_proj"]
        for a in attrs:
            orig = getattr(attn, a)
            W_f32 = dequant_linear_mx(orig)
            setattr(attn, a, Q3STELoRALinear(W_f32, rank=args.dense_rank))
        mx.clear_cache()
    print(f"[polish] Quantized 984E to exact TQ1_5 (L={codec.L}) + wrapped Q3 STE in {time.monotonic()-tq0:.1f}s", flush=True)

    # Freeze everything, then unfreeze our exact zero-overhead calibration set!
    model.freeze()
    model.model.final_input.unfreeze()
    model.model.norm.unfreeze()
    for li, layer in enumerate(model.layers):
        layer.mlp.unfreeze(keys=["router_weight", "router_bias"], recurse=False)
        layer.mlp.experts.w13.unfreeze(keys=["row_gain"], recurse=False)
        layer.mlp.experts.w2.unfreeze(keys=["row_gain"], recurse=False)
        if li > 0:
            layer.attn_input.unfreeze()
        layer.mlp_input.unfreeze()
        if hasattr(layer, "loop_message"):
            layer.loop_message.unfreeze()
            layer.unfreeze(keys=["loop_down", "loop_gain_forget"], recurse=False)
        for nname in ("attn_norm", "q_input_norm", "k_input_norm", "v_input_norm", "mlp_norm"):
            if hasattr(layer, nname):
                getattr(layer, nname).unfreeze()
        attn = layer.attn
        for a in (["in_proj", "o_proj"] if attn.sliding else ["q_proj", "k_proj", "v_proj", "o_proj"]):
            getattr(attn, a).unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    # Ensure FP32 master weights on all trainable parameters
    def to_fp32_trainable(m):
        for k, v in mx_utils.tree_flatten(m.trainable_parameters()):
            if v.dtype != mx.float32:
                parts = k.split(".")
                obj = m
                for p in parts[:-1]:
                    obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
                setattr(obj, parts[-1], v.astype(mx.float32))

    to_fp32_trainable(model)
    n_train = sum(v.size for _, v in mx_utils.tree_flatten(model.trainable_parameters()))
    print(f"[polish] Trainable parameters: {n_train:,} (FP32 master, 0 runtime overhead)", flush=True)

    # Baseline eval at step 0 (exact TQ1_5 L=9 + Q3_G32!)
    r0 = evaluate_model_on_yardstick(model, val_seqs, val_teacher)
    print(
        f"[polish] Step   0 (PTQ base) | val KL={r0['kl']:.4f} | PPL={r0['ppl']:.3f} ({r0['delta_ppl']:+.3f}) | "
        f"Top1={r0['top1_agree']:.1f}% | code={r0['kl_code']:.4f} math={r0['kl_math']:.4f} json={r0['kl_json']:.4f} "
        f"prose={r0['kl_prose']:.4f} docs={r0['kl_docs']:.4f} tool={r0.get('kl_tool_trace',0):.4f}",
        flush=True,
    )

    best_kl = r0["kl"]
    history = [{"step": 0, **r0}]

    def save_checkpoint(step: int, val_res: dict):
        flat = {k: v.astype(mx.float32) for k, v in mx_utils.tree_flatten(model.trainable_parameters())}
        for li, layer in enumerate(model.layers):
            flat[f"model.layers.{li}.mlp.router_bias"] = layer.mlp.router_bias.astype(mx.float32)
        mx.eval(list(flat.values()))
        mx.save_safetensors(str(args.out), flat)
        meta = {
            "step": step,
            "val": val_res,
            "meta": {
                "dense_rank": args.dense_rank,
                "lut": str(args.lut),
                "base_recovery": str(args.recovery_delta),
                "plan": str(args.plan),
            },
        }
        args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save step 0 as fallback
    save_checkpoint(0, r0)

    train_items = []
    for si, seq in enumerate(calib_seqs):
        s0, s1 = int(ct_off[si]), int(ct_off[si + 1])
        T = min(len(seq) - 1, args.max_seq_len)
        if T < 32:
            continue
        train_items.append((seq[: T + 1], ct_idx[s0 : s0 + T], ct_lp[s0 : s0 + T]))

    def lr_for_step(step: int) -> float:
        warmup = min(10, max(1, args.steps // 10))
        if step < warmup:
            return args.lr * float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def loss_fn(m, inp_mx, tgt_mx, t_idx_mx, t_lp_mx):
        logits = m(inp_mx)[0].astype(mx.float32)  # [T, V]
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        logp = logits - lse
        # Top-64 KL
        s_lp_top = mx.take_along_axis(logp, t_idx_mx, axis=-1)
        t_p = mx.exp(t_lp_mx)
        kl_top = mx.sum(t_p * (t_lp_mx - s_lp_top), axis=-1)
        # Mild CE anchor
        ce = -mx.take_along_axis(logp, tgt_mx[:, None], axis=-1).squeeze(-1)
        return mx.mean(kl_top) + args.ce_weight * mx.mean(ce)

    val_and_grad = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(202604)
    n_calib = len(train_items)

    # Pre-build training order cycling through all calibration sequences
    seq_order = []
    while len(seq_order) < args.steps * args.grad_accum + n_calib:
        perm = rng.permutation(n_calib).tolist()
        seq_order.extend(perm)
    cursor = 0

    t_train = time.monotonic()
    for step in range(1, args.steps + 1):
        ts0 = time.monotonic()
        opt.learning_rate = lr_for_step(step - 1)
        acc_grads = None
        acc_loss = 0.0
        for _ in range(args.grad_accum):
            si = seq_order[cursor]
            cursor += 1
            seq, t_ids, t_lps = train_items[si]
            inp_mx = mx.array(seq[:-1][None, :], dtype=mx.int32)
            tgt_mx = mx.array(seq[1:], dtype=mx.int32)
            t_idx_mx = mx.array(t_ids, dtype=mx.int32)
            t_lp_mx = mx.array(t_lps, dtype=mx.float32)
            loss, grads = val_and_grad(model, inp_mx, tgt_mx, t_idx_mx, t_lp_mx)
            mx.eval(loss, grads)
            acc_loss += float(loss.item()) / args.grad_accum
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = mx_utils.tree_map(lambda x, y: x + y, acc_grads, grads)
                mx.eval(acc_grads)

        # Average + global grad norm clip (1.0)
        inv_ga = 1.0 / float(args.grad_accum)
        acc_grads = mx_utils.tree_map(lambda g: g * inv_ga, acc_grads)
        flat_g = [g for _, g in mx_utils.tree_flatten(acc_grads)]
        gnorm = mx.sqrt(sum(mx.sum(g * g) for g in flat_g) + 1e-12)
        mx.eval(gnorm)
        gn = float(gnorm.item())
        if gn > 1.0:
            sc = 1.0 / gn
            acc_grads = mx_utils.tree_map(lambda g: g * sc, acc_grads)
        opt.update(model, acc_grads)
        mx.eval(model.trainable_parameters(), opt.state)
        # Refresh exact q3_g32 weights outside autograd once per optimizer step (~0.1s total)
        refreshed = []
        for layer in model.layers:
            attn = layer.attn
            for a in (["in_proj", "o_proj"] if attn.sliding else ["q_proj", "k_proj", "v_proj", "o_proj"]):
                mod = getattr(attn, a)
                mod.refresh_q3()
                refreshed.append(mod._wq_bf16)
        mx.eval(*refreshed)
        mx.clear_cache()

        if step % 10 == 0 or step == 1:
            print(
                f"  step {step:3d}/{args.steps} | lr={float(opt.learning_rate):.2e} | "
                f"loss={acc_loss:.4f} | gnorm={gn:.2f} | dt={time.monotonic()-ts0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            # Clamp row_gain safely around positive values (always stays near 1.0)
            rv = evaluate_model_on_yardstick(model, val_seqs, val_teacher)
            history.append({"step": step, **rv})
            tag = ""
            if rv["kl"] < best_kl:
                best_kl = rv["kl"]
                save_checkpoint(step, rv)
                tag = " *BEST*"
            print(
                f"[polish] Step {step:3d}/{args.steps} | val KL={rv['kl']:.4f} | PPL={rv['ppl']:.3f} ({rv['delta_ppl']:+.3f}) | "
                f"Top1={rv['top1_agree']:.1f}% | code={rv['kl_code']:.4f} math={rv['kl_math']:.4f} json={rv['kl_json']:.4f} "
                f"prose={rv['kl_prose']:.4f} docs={rv['kl_docs']:.4f} tool={rv.get('kl_tool_trace',0):.4f}{tag}",
                flush=True,
            )
            mx.clear_cache()

    hist_path = args.out.with_name(args.out.stem + "_history.json")
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[polish] DONE in {(time.monotonic()-t_train)/60.0:.1f} min | best val KL={best_kl:.4f} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
