#!/usr/bin/env python3
"""
Track B (Step B1) — Collect REAP Expert Importance Scores & Teacher Validation Yardstick (MLX).

Hooks all 24 Inkling2MoE layers (48 visits including the 3-pass core loop) on the full
unpruned 128-expert Inkling-2-Mini MLX model and records per-(layer, expert) and per-(visit, expert):
  - N[l, e]      : activation count
  - W[l, e]      : sum of routing weights sum_t w_{l,e}(t)
  - I_reap[l, e] : REAP importance sum_t w_{l,e}(t) * ||FFN_{l,e}(x_t)||_2
  - I_norm2[l, e]: squared output energy sum_t (w_{l,e}(t) * ||FFN_{l,e}(x_t)||_2)^2

Also computes and saves the unpruned 128-expert teacher reference logits (top-64 IDs & log-probs,
tail probability, exact CE/PPL, argmax) on the fixed 5-domain `val_yardstick.npz` so every
pruning, recovery, and quantization candidate is compared on the exact same yardstick.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import time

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b")
    ap.add_argument("--mlx-model", type=pathlib.Path, default=default_mlx_model_dir())
    ap.add_argument("--top-k-logits", type=int, default=64)
    ap.add_argument("--skip-reap", action="store_true")
    ap.add_argument("--skip-val-teacher", action="store_true")
    args = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    import omlx.patches.inkling2 as i2
    from omlx.patches.inkling2.model import _gather_sort, _scatter_unsort, _softcapped_swiglu

    i2.apply_inkling2_patch()

    t0 = time.monotonic()
    model, _ = mlx_lm.load(str(args.mlx_model))
    print(f"[reap] Loaded {args.mlx_model.name} in {time.monotonic() - t0:.2f}s", flush=True)

    # Disable compiled closures so our instrumentation hooks run cleanly
    for layer in model.layers:
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post

    n_layers = len(model.layers)
    n_experts = model.args.text.n_routed_experts
    schedule = model.args.text.layer_schedule()  # 48 (layer, pass) pairs

    # ------------------------------------------------------------------
    # Part 1: Teacher reference on held-out validation yardstick
    # ------------------------------------------------------------------
    if not args.skip_val_teacher:
        val_seqs, val_doms = load_ragged_npz(args.data_dir / "val_yardstick.npz")
        K = args.top_k_logits
        all_top_ids = []
        all_top_lp = []
        all_tail_p = []
        all_ce = []
        all_argmax = []
        all_seq_doms = []

        tv0 = time.monotonic()
        tot_toks = 0
        for si, (seq, dom) in enumerate(zip(val_seqs, val_doms)):
            inp = mx.array(seq[:-1][None, :], dtype=mx.int32)
            tgt = mx.array(seq[1:], dtype=mx.int32)
            logits = model(inp)[0].astype(mx.float32)  # [T, V]
            # Mask padded vocab IDs exactly like ink
            lse = mx.logsumexp(logits, axis=-1, keepdims=True)
            logp = logits - lse
            # Exact CE on ground-truth next token
            ce = -mx.take_along_axis(logp, tgt[:, None], axis=-1).squeeze(-1)
            # Top-K log-probs
            top_idx = mx.argpartition(-logp, kth=K - 1, axis=-1)[:, :K]
            top_lp = mx.take_along_axis(logp, top_idx, axis=-1)
            # Sort top-K descending so index 0 is exact argmax
            order = mx.argsort(-top_lp, axis=-1)
            top_idx = mx.take_along_axis(top_idx, order, axis=-1)
            top_lp = mx.take_along_axis(top_lp, order, axis=-1)
            top_p_sum = mx.sum(mx.exp(top_lp), axis=-1)
            tail_p = mx.maximum(0.0, 1.0 - top_p_sum)

            mx.eval(top_idx, top_lp, tail_p, ce)
            all_top_ids.append(np.array(top_idx, dtype=np.int32))
            all_top_lp.append(np.array(top_lp, dtype=np.float32))
            all_tail_p.append(np.array(tail_p, dtype=np.float32))
            all_ce.append(np.array(ce, dtype=np.float32))
            all_argmax.append(np.array(top_idx[:, 0], dtype=np.int32))
            all_seq_doms.extend([dom] * (len(seq) - 1))
            tot_toks += len(seq) - 1

        top_ids_cat = np.concatenate(all_top_ids, axis=0)
        top_lp_cat = np.concatenate(all_top_lp, axis=0)
        tail_p_cat = np.concatenate(all_tail_p, axis=0)
        ce_cat = np.concatenate(all_ce, axis=0)
        am_cat = np.concatenate(all_argmax, axis=0)

        out_val = args.data_dir / "val_teacher.npz"
        np.savez(
            out_val,
            top_ids=top_ids_cat,
            top_logp=top_lp_cat,
            tail_prob=tail_p_cat,
            ce=ce_cat,
            argmax=am_cat,
            token_domains=np.array(all_seq_doms),
        )
        dt = time.monotonic() - tv0
        print(f"[reap] Built teacher yardstick ({tot_toks:,} preds in {dt:.1f}s, {tot_toks/dt:.0f} tok/s) -> {out_val}", flush=True)
        print(f"       Overall teacher CE={ce_cat.mean():.4f} | PPL={np.exp(ce_cat.mean()):.3f} | mean tail_p={tail_p_cat.mean():.5f}", flush=True)
        dom_arr = np.array(all_seq_doms)
        for d in sorted(set(all_seq_doms)):
            m = dom_arr == d
            print(f"       domain={d:10s} n={m.sum():5d} | CE={ce_cat[m].mean():.4f} | PPL={np.exp(ce_cat[m].mean()):.3f}", flush=True)
        mx.clear_cache()

    # ------------------------------------------------------------------
    # Part 2: Collect per-layer & per-visit REAP importance scores
    # ------------------------------------------------------------------
    if not args.skip_reap:
        calib_seqs, calib_doms = load_ragged_npz(args.data_dir / "calib_seqs.npz")

        N_layer = np.zeros((n_layers, n_experts), dtype=np.int64)
        W_layer = np.zeros((n_layers, n_experts), dtype=np.float64)
        I_reap = np.zeros((n_layers, n_experts), dtype=np.float64)
        I_norm2 = np.zeros((n_layers, n_experts), dtype=np.float64)
        I_reap_visit = np.zeros((len(schedule), n_experts), dtype=np.float64)
        N_visit = np.zeros((len(schedule), n_experts), dtype=np.int64)

        # Map (layer_idx, pass_idx) -> visit_idx
        visit_map = {(l, p): v for v, (l, p) in enumerate(schedule)}
        pass_counter = [0] * n_layers

        class HookedExperts(nn.Module):
            def __init__(self, layer_idx: int, exp_mod):
                super().__init__()
                self.layer_idx = layer_idx
                self.exp_mod = exp_mod

            def __call__(self, x: mx.array, inds: mx.array, weights: mx.array) -> mx.array:
                exp_mod = self.exp_mod
                layer_idx = self.layer_idx
                xe = mx.expand_dims(x, (-2, -3))
                do_sort = inds.size >= 64
                idx = inds
                inv = None
                if do_sort:
                    xe, idx, inv = _gather_sort(xe, inds)
                y = exp_mod.w13(xe, idx, do_sort)
                s13 = exp_mod.w13.post_scale(idx)
                if s13 is not None:
                    y = y * s13[..., None, None].astype(y.dtype)
                act = _softcapped_swiglu(y[..., 0::2], y[..., 1::2], exp_mod._gcap, exp_mod._ucap)
                z = exp_mod.w2(act, idx, do_sort)
                if do_sort:
                    z = _scatter_unsort(z, inv, inds.shape)
                z = z.squeeze(-2)  # [T, top_k, H]
                s2 = exp_mod.w2.post_scale(inds)
                w_eff = weights * s2 if s2 is not None else weights  # [T, top_k]

                # Compute REAP stats on GPU before returning
                z_f32 = z.astype(mx.float32)
                znorm = mx.sqrt(mx.sum(z_f32 * z_f32, axis=-1) + 1e-12)  # [T, top_k]
                reap_val = w_eff.astype(mx.float32) * znorm               # w_{l,e}(t) * ||FFN_{l,e}(x_t)||_2
                norm2_val = reap_val * reap_val

                flat_i = inds.reshape(-1)
                flat_w = weights.astype(mx.float32).reshape(-1)
                flat_r = reap_val.reshape(-1)
                flat_n2 = norm2_val.reshape(-1)

                # Accumulate via numpy bincount (fast, exact float64)
                mx.eval(flat_i, flat_w, flat_r, flat_n2)
                fi = np.array(flat_i, dtype=np.int32)
                fw = np.array(flat_w, dtype=np.float64)
                fr = np.array(flat_r, dtype=np.float64)
                fn2 = np.array(flat_n2, dtype=np.float64)

                cnt = np.bincount(fi, minlength=n_experts)
                wsum = np.bincount(fi, weights=fw, minlength=n_experts)
                rsum = np.bincount(fi, weights=fr, minlength=n_experts)
                n2sum = np.bincount(fi, weights=fn2, minlength=n_experts)

                p_idx = pass_counter[layer_idx]
                pass_counter[layer_idx] += 1
                v_idx = visit_map[(layer_idx, p_idx)]

                N_layer[layer_idx] += cnt
                W_layer[layer_idx] += wsum
                I_reap[layer_idx] += rsum
                I_norm2[layer_idx] += n2sum
                N_visit[v_idx] += cnt
                I_reap_visit[v_idx] += rsum

                out = mx.sum(z_f32 * w_eff[..., None], axis=-2)
                return out.astype(x.dtype)

        for li, layer in enumerate(model.layers):
            layer.mlp.experts = HookedExperts(li, layer.mlp.experts)

        tr0 = time.monotonic()
        tot_calib_toks = 0
        for si, seq in enumerate(calib_seqs):
            for i in range(n_layers):
                pass_counter[i] = 0
            inp = mx.array(seq[None, :], dtype=mx.int32)
            out = model(inp)
            mx.eval(out)
            tot_calib_toks += len(seq)
            if (si + 1) % 25 == 0 or (si + 1) == len(calib_seqs):
                dt = time.monotonic() - tr0
                print(
                    f"[reap] {si + 1:3d}/{len(calib_seqs)} seqs | {tot_calib_toks:,} toks | "
                    f"{tot_calib_toks / max(dt, 1e-3):.0f} tok/s | {dt:.1f}s",
                    flush=True,
                )
            if (si + 1) % 32 == 0:
                mx.clear_cache()

        out_stats = args.data_dir / "reap_stats.npz"
        np.savez(
            out_stats,
            N=N_layer,
            W=W_layer,
            I_reap=I_reap,
            I_norm2=I_norm2,
            N_visit=N_visit,
            I_reap_visit=I_reap_visit,
            total_tokens=np.array([tot_calib_toks], dtype=np.int64),
        )
        print(f"[reap] Saved REAP expert stats -> {out_stats}", flush=True)

        # Print diagnostic summary of concentration (how much REAP mass top-K experts capture!)
        print("\n[reap] Expert REAP mass captured by top-K experts per layer:", flush=True)
        print("  Layer | Role | Top-32% | Top-48% | Top-56% | Top-64% | Zero-hit | Min/Max ratio", flush=True)
        for l in range(n_layers):
            s = np.sort(I_reap[l])[::-1]
            tot = s.sum() + 1e-12
            role = "CORE" if 6 <= l < 18 else "OUTR"
            zh = int((N_layer[l] == 0).sum())
            ratio = s[0] / max(s[-1], 1e-12)
            print(
                f"  L{l:02d}   | {role} | {100*s[:32].sum()/tot:6.2f}% | {100*s[:48].sum()/tot:6.2f}% | "
                f"{100*s[:56].sum()/tot:6.2f}% | {100*s[:64].sum()/tot:6.2f}% | {zh:8d} | {ratio:8.1f}x",
                flush=True,
            )
        core_56 = np.mean([np.sort(I_reap[l])[::-1][:56].sum() / I_reap[l].sum() for l in range(6, 18)])
        outr_32 = np.mean([np.sort(I_reap[l])[::-1][:32].sum() / I_reap[l].sum() for l in list(range(0, 6)) + list(range(18, 24))])
        all_64 = np.mean([np.sort(I_reap[l])[::-1][:64].sum() / I_reap[l].sum() for l in range(n_layers)])
        print(f"\n  Summary: Core top-56 avg mass = {100*core_56:.2f}% | Outer top-32 avg mass = {100*outr_32:.2f}% | All top-64 avg = {100*all_64:.2f}%", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
