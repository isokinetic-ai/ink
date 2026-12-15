#!/usr/bin/env python3
"""
Track B (Step B3) — KL-Anchored Recovery Fine-Tuning for Pruned Inkling-2-Mini (MLX).

Trains a pruned Inkling-2-Mini model (arbitrary per-layer expert counts K_l and top_k)
to match the unpruned 128-expert teacher via Top-64 KL divergence + small CE anchor:
  - FP32 master weights + BF16 matmuls (Phase 22 numerical stability rule)
  - Trainable parameters (100% mergeable with ZERO inference overhead!):
      1. All 24 MoE routers (`router_weight`, optional auxiliary load-balance bias)
      2. Attention-residual queries (`attn_input`, `mlp_input`, `loop_message`, `final_input`)
      3. Core loop controllers (`loop_down`, `loop_gain_forget`) + layer norms
      4. Mergeable Rank-32 LoRA on all dense attention projections (`in_proj`/`q,k,v_proj`, `o_proj`)
      5. Mergeable Rank-16 per-expert LoRA on surviving `ffn_down` (`w2`) experts (`gather_mm`)
  - Saves compact `recovery_delta.safetensors` (~250-350 MB) + JSON metrics log.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time
from typing import Any, Optional

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_ragged_npz(path: pathlib.Path) -> tuple[list[np.ndarray], list[str]]:
    d = np.load(path, allow_pickle=False)
    flat = d["tokens"]
    offs = d["offsets"]
    doms = [str(x) for x in d["domains"]]
    seqs = [flat[offs[i] : offs[i + 1]] for i in range(len(doms))]
    return seqs, doms


def default_mlx_model_dir() -> pathlib.Path:
    return pathlib.Path.home() / ".omlx" / "models" / "mlx-community" / "Inkling-2-Mini-oQ4e-mtp"


def build_calib_teacher(
    mlx_model_dir: pathlib.Path,
    calib_seqs: list[np.ndarray],
    out_path: pathlib.Path,
    top_k: int = 64,
) -> None:
    """Precompute and save top-K teacher log-probs for every calibration sequence."""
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

    all_ids = []
    all_lp = []
    offs = np.zeros(len(calib_seqs) + 1, dtype=np.int64)
    tot = 0
    ts0 = time.monotonic()
    for si, seq in enumerate(calib_seqs):
        T = len(seq) - 1
        inp = mx.array(seq[:-1][None, :], dtype=mx.int32)
        logits = model(inp)[0].astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        logp = logits - lse
        idx = mx.argpartition(-logp, kth=top_k - 1, axis=-1)[:, :top_k]
        lp = mx.take_along_axis(logp, idx, axis=-1)
        mx.eval(idx, lp)
        all_ids.append(np.array(idx, dtype=np.int32))
        all_lp.append(np.array(lp, dtype=np.float16))
        tot += T
        offs[si + 1] = tot
        if (si + 1) % 30 == 0 or (si + 1) == len(calib_seqs):
            dt = time.monotonic() - ts0
            print(f"[teacher] {si + 1:3d}/{len(calib_seqs)} seqs | {tot:,} preds | {tot/max(dt,1e-3):.0f} tok/s", flush=True)
        if (si + 1) % 32 == 0:
            mx.clear_cache()

    np.savez(
        out_path,
        top_ids=np.concatenate(all_ids, axis=0),
        top_logp=np.concatenate(all_lp, axis=0),
        offsets=offs,
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[teacher] Saved {out_path} ({mb:.1f} MiB, {tot:,} positions)", flush=True)
    del model
    mx.clear_cache()


def attach_recovery_adapters(
    model,
    *,
    dense_rank: int = 32,
    dense_alpha: float = 32.0,
    w2_rank: int = 16,
    w2_alpha: float = 16.0,
    train_routers: bool = True,
    train_res_ctrl: bool = True,
    train_norms: bool = True,
):
    """Attach FP32-master-weight, BF16-matmul mergeable adapters to pruned Inkling2 model."""
    import mlx.core as mx
    import mlx.nn as nn

    class DenseLoRA(nn.Module):
        def __init__(self, base, in_dim: int, out_dim: int, r: int, alpha: float):
            super().__init__()
            self.base = base
            self.scale = float(alpha / r)
            self.in_dim = in_dim
            self.out_dim = out_dim
            self.r = r
            # FP32 master weights (Phase 22 stability lesson!)
            self.lora_a = (mx.random.normal((r, in_dim), dtype=mx.float32) * (1.0 / math.sqrt(in_dim)))
            self.lora_b = mx.zeros((out_dim, r), dtype=mx.float32)

        def __call__(self, x):
            y = self.base(x)
            xb = x.astype(mx.bfloat16)
            a = self.lora_a.astype(mx.bfloat16)
            b = self.lora_b.astype(mx.bfloat16)
            delta = ((xb @ a.T) @ b.T).astype(y.dtype) * self.scale
            return y + delta

    class ExpertW2LoRA(nn.Module):
        """Wraps ExpertProj `w2` with per-expert low-rank delta (merged into w2 before quantization)."""
        def __init__(self, base_proj, n_experts: int, out_dim: int, in_dim: int, r: int, alpha: float):
            super().__init__()
            self.base = base_proj
            self.mode = base_proj.mode
            self.bits = base_proj.bits
            self.group_size = base_proj.group_size
            self.n_experts = n_experts
            self.out_dim = out_dim
            self.in_dim = in_dim
            self.r = r
            self.scale = float(alpha / r)
            # FP32 master weights: A [E, in_dim, r], B [E, r, out_dim] for direct gather_mm!
            if r > 0:
                self.lora_a = mx.random.normal((n_experts, in_dim, r), dtype=mx.float32) * (1.0 / math.sqrt(in_dim))
                self.lora_b = mx.zeros((n_experts, r, out_dim), dtype=mx.float32)
            # Also per-expert output scale delta (merged into post_scale / rows of w2)
            self.exp_gain = mx.ones((n_experts,), dtype=mx.float32)

        def post_scale(self, idx):
            ps = self.base.post_scale(idx)
            g = self.exp_gain[idx]
            return g if ps is None else (ps * g)

        def __call__(self, x, idx, sorted_indices):
            y = self.base(x, idx, sorted_indices)
            if self.r > 0:
                # x has shape [N, 1, 1, in_dim] or [..., 1, in_dim]
                xb = x.astype(mx.bfloat16)
                a = self.lora_a.astype(mx.bfloat16)
                b = self.lora_b.astype(mx.bfloat16)
                mid = mx.gather_mm(xb, a, rhs_indices=idx, sorted_indices=sorted_indices)
                delta = mx.gather_mm(mid, b, rhs_indices=idx, sorted_indices=sorted_indices)
                # Divide delta by base post_scale? No, apply scale cleanly in y's domain!
                # Wait: in Inkling2Experts, `z` is multiplied by `s2 = post_scale(inds)` AFTER w2!
                # So adding `delta * self.scale` in `y`'s domain means the effective delta in W2 is
                # `delta_W2_eff = (B^T @ A^T) * scale * s2` (which we absorb identically on merge!).
                y = y + delta.astype(y.dtype) * self.scale
            return y

    model.freeze()

    h = model.args.text.hidden_size
    inter = model.args.text.intermediate_size

    # Unfreeze final attention-residual query and final norm
    if train_res_ctrl:
        model.model.final_input.unfreeze(keys=["query"])
    if train_norms:
        model.model.norm.weight = model.model.norm.weight.astype(mx.float32)
        model.model.norm.unfreeze(keys=["weight"])

    for li, layer in enumerate(model.layers):
        # 1. Routers (FP32)
        if train_routers:
            layer.mlp.router_weight = layer.mlp.router_weight.astype(mx.float32)
            layer.mlp.unfreeze(keys=["router_weight"])

        # 2. Attention-residual queries & loop controllers (already FP32)
        if train_res_ctrl:
            if li > 0:
                layer.attn_input.unfreeze(keys=["query"])
            layer.mlp_input.unfreeze(keys=["query"])
            if hasattr(layer, "loop_message"):
                layer.loop_message.unfreeze(keys=["query"])
                layer.unfreeze(keys=["loop_down", "loop_gain_forget"])

        # 3. Norms (promote to FP32 master weights)
        if train_norms:
            for nname in ("attn_norm", "q_input_norm", "k_input_norm", "v_input_norm", "mlp_norm"):
                if hasattr(layer, nname):
                    nm = getattr(layer, nname)
                    nm.weight = nm.weight.astype(mx.float32)
                    nm.unfreeze(keys=["weight"])

        # 4. Dense attention LoRA (FP32 master, BF16 forward)
        if dense_rank > 0:
            attn = layer.attn
            dq = attn.n_heads * attn.head_dim
            dkv = attn.dkv
            dr = attn.n_heads * attn.d_rel
            if attn.sliding:
                out_in = dq + dkv + dkv + dr + dq + attn.n_heads
                attn.in_proj = DenseLoRA(attn.in_proj, h, out_in, dense_rank, dense_alpha)
                attn.in_proj.base.freeze()
            else:
                out_q = dq + dr + dq + attn.n_heads
                out_kv = dkv + attn.n_kv * attn.conv_k
                attn.q_proj = DenseLoRA(attn.q_proj, h, out_q, dense_rank, dense_alpha)
                attn.k_proj = DenseLoRA(attn.k_proj, h, out_kv, dense_rank, dense_alpha)
                attn.v_proj = DenseLoRA(attn.v_proj, h, out_kv, dense_rank, dense_alpha)
                attn.q_proj.base.freeze()
                attn.k_proj.base.freeze()
                attn.v_proj.base.freeze()
            attn.o_proj = DenseLoRA(attn.o_proj, dq, h, dense_rank, dense_alpha)
            attn.o_proj.base.freeze()

        # 5. Surviving w2 expert LoRA + per-expert gain
        k_l = int(layer.mlp.router_weight.shape[0])
        layer.mlp.experts.w2 = ExpertW2LoRA(
            layer.mlp.experts.w2, k_l, h, inter, w2_rank, w2_alpha
        )
        layer.mlp.experts.w2.base.freeze()

    return model


def save_recovery_delta(model, plan: dict[str, Any], out_path: pathlib.Path, meta: dict[str, Any]) -> None:
    """Save all trainable/updated tensors cleanly to safetensors + JSON metadata."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    tensors = {}
    for k, v in tree_flatten(model.trainable_parameters()):
        tensors[k] = v.astype(mx.float32)
    # Also save router_bias in case it was adjusted
    for li, layer in enumerate(model.layers):
        tensors[f"model.layers.{li}.mlp.router_bias"] = layer.mlp.router_bias.astype(mx.float32)

    mx.eval(list(tensors.values()))
    tmp = str(out_path) + ".tmp.safetensors"
    mx.save_safetensors(tmp, tensors)
    pathlib.Path(tmp).replace(out_path)

    meta_path = out_path.with_suffix(".json")
    full_meta = {
        "plan": plan,
        "meta": meta,
        "tensor_names": sorted(tensors.keys()),
    }
    meta_path.write_text(json.dumps(full_meta, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b")
    ap.add_argument("--mlx-model", type=pathlib.Path, default=default_mlx_model_dir())
    ap.add_argument("--plan", type=pathlib.Path, required=True, help="Pruning plan JSON from prune_experts.py")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output recovery_delta.safetensors")
    ap.add_argument("--top-k", type=int, default=None, help="Override top_k from plan (e.g. 8, 6, 4)")
    ap.add_argument("--steps", type=int, default=200, help="Optimizer update steps")
    ap.add_argument("--grad-accum", type=int, default=4, help="Micro-batches per step")
    ap.add_argument("--lr", type=float, default=1.5e-4, help="Peak LR for LoRA & controllers")
    ap.add_argument("--router-lr-scale", type=float, default=0.5, help="LR multiplier for router weights")
    ap.add_argument("--ce-weight", type=float, default=0.10, help="CE anchor weight alongside KL loss")
    ap.add_argument("--dense-rank", type=int, default=32)
    ap.add_argument("--w2-rank", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--build-teacher-only", action="store_true")
    args = ap.parse_args()

    calib_seqs, _ = load_ragged_npz(args.data_dir / "calib_seqs.npz")
    teacher_calib_path = args.data_dir / "calib_teacher_top64.npz"
    if not teacher_calib_path.exists():
        print("[recover] Precomputing unpruned 128E teacher top-64 log-probs on calib_seqs...", flush=True)
        build_calib_teacher(args.mlx_model, calib_seqs, teacher_calib_path, top_k=64)
    if args.build_teacher_only:
        return 0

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

    # Pure-MLX differentiable drop-ins (exact match to train_mlx_lora.py)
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

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    top_k = args.top_k if args.top_k is not None else int(plan["top_k"])
    plan["top_k"] = top_k
    keep_indices = [np.array(k, dtype=np.int32) for k in plan["keep_indices"]]

    # Load teacher targets & validation yardstick
    tc = np.load(teacher_calib_path, allow_pickle=False)
    tc_ids = tc["top_ids"]
    tc_lp = tc["top_logp"]
    tc_offs = tc["offsets"]

    val_seqs, _ = load_ragged_npz(args.data_dir / "val_yardstick.npz")
    val_teacher = dict(np.load(args.data_dir / "val_teacher.npz", allow_pickle=False))

    # Load & physically slice student model
    t0 = time.monotonic()
    model, _ = mlx_lm.load(str(args.mlx_model))
    import sys
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    from prune_experts import physical_slice_experts, evaluate_model_on_yardstick

    physical_slice_experts(model, keep_indices, top_k=top_k)
    print(
        f"[recover] Loaded & sliced model ({plan['name']}, {plan['total_experts']}E, top_k={top_k}) "
        f"in {time.monotonic() - t0:.2f}s",
        flush=True,
    )

    # Attach mergeable FP32-master adapters
    attach_recovery_adapters(
        model,
        dense_rank=args.dense_rank,
        dense_alpha=float(args.dense_rank),
        w2_rank=args.w2_rank,
        w2_alpha=float(args.w2_rank),
    )

    # Disable compiled closures + enable gradient checkpointing on MLP and attention
    # Note: In Python, __call__ is resolved on the class, so we checkpoint via a thin nn.Module wrapper
    # that keeps parameter paths clean (we only wrap attn.attend, and checkpoint inside Inkling2MoE via class method or helper).
    for layer in model.layers:
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post
        orig_attend = layer.attn.attend

        def _make_ckpt_attend(fn):
            ckpt_fn = mx.checkpoint(lambda q, k, v, rel, sink: fn(q, k, v, rel, sink, None))
            def _wrapped(q, k, v, rel, sink, kv=None):
                if kv is None:
                    return ckpt_fn(q, k, v, rel, sink)
                return fn(q, k, v, rel, sink, kv)
            return _wrapped

        layer.attn.attend = _make_ckpt_attend(orig_attend)

    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(
        f"[recover] Trainable params: {n_train:,} ({n_train*4/1e6:.1f} MB FP32) | "
        f"dense_r={args.dense_rank}, w2_r={args.w2_rank}, steps={args.steps}x{args.grad_accum}",
        flush=True,
    )

    # Baseline zero-shot eval before training
    r0 = evaluate_model_on_yardstick(model, val_seqs, val_teacher)
    print(
        f"[recover] step   0 (zero-shot) | val KL={r0['kl']:.4f} | PPL={r0['ppl']:.3f} "
        f"(dPPL={r0['delta_ppl']:+.3f}) | Top1={r0['top1_agree']:.1f}% | "
        f"code={r0.get('kl_code',0):.4f} math={r0.get('kl_math',0):.4f} json={r0.get('kl_json',0):.4f} "
        f"prose={r0.get('kl_prose',0):.4f} docs={r0.get('kl_docs',0):.4f} tool={r0.get('kl_tool_trace',0):.4f}",
        flush=True,
    )
    best_kl = r0["kl"]

    # Build training examples list (slice to max_seq_len if needed)
    train_items = []
    for si, seq in enumerate(calib_seqs):
        s0, s1 = int(tc_offs[si]), int(tc_offs[si + 1])
        T = min(len(seq) - 1, args.max_seq_len)
        if T < 32:
            continue
        train_items.append((seq[: T + 1], tc_ids[s0 : s0 + T], tc_lp[s0 : s0 + T]))

    warmup = max(8, args.steps // 10)

    def lr_for_step(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def loss_fn(m, inp_arr, tgt_arr, t_ids_arr, t_lp_arr):
        logits = m(inp_arr)[0].astype(mx.float32)  # [T, V]
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        logp = logits - lse

        # Top-64 KL divergence against unpruned 128E teacher
        s_lp = mx.take_along_axis(logp, t_ids_arr, axis=-1)
        t_p = mx.exp(t_lp_arr)
        kl = mx.mean(mx.sum(t_p * (t_lp_arr - s_lp), axis=-1))

        if args.ce_weight > 0.0:
            ce = mx.mean(-mx.take_along_axis(logp, tgt_arr[:, None], axis=-1).squeeze(-1))
            return kl + args.ce_weight * ce
        return kl

    value_and_grad = nn.value_and_grad(model, loss_fn)

    # Helper to scale router gradients slightly if router_lr_scale != 1.0
    def scale_named_grads(grads, scale_inv: float, router_scale: float):
        def _recurse(node, path=""):
            if isinstance(node, dict):
                return {k: _recurse(v, f"{path}.{k}" if path else k) for k, v in node.items()}
            if isinstance(node, list):
                return [_recurse(v, f"{path}.{i}") for i, v in enumerate(node)]
            mult = scale_inv * (router_scale if "router_weight" in path else 1.0)
            return node * mult
        return _recurse(grads)

    order = list(range(len(train_items)))
    random.shuffle(order)
    cursor = 0
    history = [{"step": 0, "val": r0}]
    t_train = time.monotonic()

    args.out.parent.mkdir(parents=True, exist_ok=True)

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
            tids_arr = mx.array(tids, dtype=mx.int32)
            tlp_arr = mx.array(tlp, dtype=mx.float32)

            loss, grads = value_and_grad(model, inp_arr, tgt_arr, tids_arr, tlp_arr)
            mx.eval(loss, grads)
            step_loss += float(loss)
            step_toks += len(seq) - 1
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                mx.eval(acc_grads)

        acc_grads = scale_named_grads(acc_grads, 1.0 / args.grad_accum, args.router_lr_scale)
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
                f"  step {step + 1:3d}/{args.steps} | train_loss={avg_loss:.4f} | gnorm={gnorm:.2f} | "
                f"lr={cur_lr:.2e} | toks={step_toks} | peak={mx.get_peak_memory()/1e9:.1f}GB | {elapsed:.0f}s",
                flush=True,
            )

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            rv = evaluate_model_on_yardstick(model, val_seqs, val_teacher)
            mx.clear_cache()
            improved = rv["kl"] < best_kl
            if improved:
                best_kl = rv["kl"]
                save_recovery_delta(
                    model,
                    plan,
                    args.out,
                    {
                        "step": step + 1,
                        "dense_rank": args.dense_rank,
                        "w2_rank": args.w2_rank,
                        "val_zero_shot": r0,
                        "val_best": rv,
                        "elapsed_sec": time.monotonic() - t_train,
                    },
                )
            mark = " *BEST*" if improved else ""
            print(
                f"[recover] step {step + 1:3d} EVAL     | val KL={rv['kl']:.4f} | PPL={rv['ppl']:.3f} "
                f"(dPPL={rv['delta_ppl']:+.3f}) | Top1={rv['top1_agree']:.1f}% | "
                f"code={rv.get('kl_code',0):.4f} math={rv.get('kl_math',0):.4f} json={rv.get('kl_json',0):.4f} "
                f"prose={rv.get('kl_prose',0):.4f} docs={rv.get('kl_docs',0):.4f} tool={rv.get('kl_tool_trace',0):.4f}{mark}",
                flush=True,
            )
            history.append({"step": step + 1, "val": rv})

    hist_path = args.out.with_name(args.out.stem + "_history.json")
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[recover] DONE in {(time.monotonic() - t_train)/60:.1f} min | Best val KL={best_kl:.4f} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
