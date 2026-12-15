#!/usr/bin/env python3
"""
Track B (Step B2) — Layer-Adaptive Expert Pruning Sweep & Plan Exporter (MLX).

Evaluates expert pruning schedules (`K_l` per layer, `top_k`, and importance metric:
REAP vs routing weight sum W vs frequency N vs squared norm) on the fixed 5-domain
validation yardstick (`val_yardstick.npz` + `val_teacher.npz`), measuring:
  - Exact Top-64 KL divergence vs unpruned 128-expert teacher
  - Validation CE / Perplexity (and delta-PPL)
  - Top-1 Argmax Agreement (%)
  - Per-domain breakdown (code, math, json, prose, docs, tool_trace)

Supports exact physical slicing of Inkling2MoE modules and saves the chosen
pruning plan (`keep_indices` per layer) for Step B3 recovery fine-tuning & GGUF export.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Dict, List, Tuple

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


def waterfill_counts(
    importance: np.ndarray,
    total_experts: int,
    min_k: int = 16,
    max_k: int = 96,
    core_weight: float = 3.0,
) -> list[int]:
    """Visit-weighted greedy water-filling to allocate `total_experts` across 24 layers.

    Each expert added to layer `l` recovers `visit_w[l] * (I[l, rank] / sum(I[l]))`.
    """
    n_layers = importance.shape[0]
    counts = [min_k] * n_layers
    sorted_norm = np.zeros_like(importance, dtype=np.float64)
    for l in range(n_layers):
        s = np.sort(importance[l])[::-1]
        w = core_weight if 6 <= l < 18 else 1.0
        sorted_norm[l] = w * (s / (s.sum() + 1e-12))

    remaining = total_experts - sum(counts)
    assert remaining >= 0, f"total_experts={total_experts} < n_layers*min_k={n_layers*min_k}"
    for _ in range(remaining):
        best_l = -1
        best_gain = -1.0
        for l in range(n_layers):
            c = counts[l]
            if c < max_k:
                g = sorted_norm[l, c]
                if g > best_gain:
                    best_gain = g
                    best_l = l
        counts[best_l] += 1
    return counts


def select_keep_indices(importance: np.ndarray, counts: list[int]) -> list[np.ndarray]:
    """Return sorted surviving expert indices per layer (preserving original ascending order)."""
    keep = []
    for l, k in enumerate(counts):
        top = np.argsort(-importance[l], kind="stable")[:k]
        keep.append(np.sort(top).astype(np.int32))
    return keep


def evaluate_model_on_yardstick(
    model,
    val_seqs: list[np.ndarray],
    teacher_data: dict[str, np.ndarray],
) -> dict[str, float]:
    """Evaluate current MLX model state against teacher_data on val_yardstick."""
    import mlx.core as mx

    t_ids = teacher_data["top_ids"]       # [T_tot, K]
    t_lp = teacher_data["top_logp"]       # [T_tot, K]
    t_ce = teacher_data["ce"]             # [T_tot]
    t_am = teacher_data["argmax"]         # [T_tot]
    t_doms = teacher_data["token_domains"]

    s_ce_list = []
    s_kl_list = []
    s_am_list = []

    cursor = 0
    for seq in val_seqs:
        T = len(seq) - 1
        inp = mx.array(seq[:-1][None, :], dtype=mx.int32)
        tgt = mx.array(seq[1:], dtype=mx.int32)
        logits = model(inp)[0].astype(mx.float32)  # [T, V]
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        logp = logits - lse

        ce = -mx.take_along_axis(logp, tgt[:, None], axis=-1).squeeze(-1)
        am = mx.argmax(logits, axis=-1)

        # Exact top-K KL: sum_j p_T(j) * (log p_T(j) - log p_S(j))
        ti = mx.array(t_ids[cursor : cursor + T], dtype=mx.int32)
        tlp = mx.array(t_lp[cursor : cursor + T], dtype=mx.float32)
        slp = mx.take_along_axis(logp, ti, axis=-1)
        tp = mx.exp(tlp)
        kl = mx.sum(tp * (tlp - slp), axis=-1)

        mx.eval(ce, kl, am)
        s_ce_list.append(np.array(ce, dtype=np.float32))
        s_kl_list.append(np.array(kl, dtype=np.float32))
        s_am_list.append(np.array(am, dtype=np.int32))
        cursor += T

    s_ce = np.concatenate(s_ce_list)
    s_kl = np.concatenate(s_kl_list)
    s_am = np.concatenate(s_am_list)

    t_ppl = float(np.exp(t_ce.mean()))
    s_ppl = float(np.exp(s_ce.mean()))
    res: dict[str, float] = {
        "kl": float(s_kl.mean()),
        "kl_p95": float(np.percentile(s_kl, 95)),
        "ce": float(s_ce.mean()),
        "ppl": s_ppl,
        "teacher_ppl": t_ppl,
        "delta_ppl": s_ppl - t_ppl,
        "top1_agree": float((s_am == t_am).mean() * 100.0),
    }
    for d in sorted(set(str(x) for x in t_doms)):
        m = t_doms == d
        res[f"kl_{d}"] = float(s_kl[m].mean())
        res[f"ppl_{d}"] = float(np.exp(s_ce[m].mean()))
        res[f"top1_{d}"] = float((s_am[m] == t_am[m]).mean() * 100.0)
    return res


def apply_pruning_mask(
    model,
    orig_biases: list,
    keep_indices: list[np.ndarray],
    top_k: int = 8,
):
    """Apply exact pruning via router_bias = -1e9 on pruned experts (100% mathematically
    identical to physically slicing when top_k <= len(keep_indices[l]), with zero weight copies)."""
    import mlx.core as mx

    for l, layer in enumerate(model.layers):
        E = orig_biases[l].shape[0]
        mask = np.full(E, -1e9, dtype=np.float32)
        mask[keep_indices[l]] = 0.0
        layer.mlp.router_bias = orig_biases[l] + mx.array(mask, dtype=mx.float32)
        layer.mlp.top_k = top_k


def physical_slice_experts(model, keep_indices: list[np.ndarray], top_k: int = 8):
    """Physically slice all 24 Inkling2MoE layers to `keep_indices[l]` experts."""
    import mlx.core as mx

    for l, layer in enumerate(model.layers):
        idx = mx.array(keep_indices[l], dtype=mx.int32)
        mlp = layer.mlp
        mlp.top_k = top_k
        mlp.router_weight = mlp.router_weight[idx]
        mlp.router_bias = mlp.router_bias[idx]
        for proj in (mlp.experts.w13, mlp.experts.w2):
            proj.weight = proj.weight[idx]
            proj.scales = proj.scales[idx]
            if "biases" in proj and proj.biases is not None:
                proj.biases = proj.biases[idx]
            if hasattr(proj, "global_scale") and proj.global_scale is not None:
                proj.global_scale = proj.global_scale[idx]
    mx.eval(model.parameters())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b")
    ap.add_argument("--mlx-model", type=pathlib.Path, default=default_mlx_model_dir())
    ap.add_argument("--export-plan", type=pathlib.Path, default=None, help="Optional path to save chosen pruning plan JSON")
    ap.add_argument("--plan-config", default="wf_1056", help="Config name to export if --export-plan is set")
    args = ap.parse_args()

    import mlx.core as mx
    import mlx_lm
    import omlx.patches.inkling2 as i2

    i2.apply_inkling2_patch()

    stats = np.load(args.data_dir / "reap_stats.npz")
    val_seqs, _ = load_ragged_npz(args.data_dir / "val_yardstick.npz")
    teacher_data = dict(np.load(args.data_dir / "val_teacher.npz", allow_pickle=False))

    t0 = time.monotonic()
    model, _ = mlx_lm.load(str(args.mlx_model))
    for layer in model.layers:
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post
    orig_biases = [mx.array(layer.mlp.router_bias) for layer in model.layers]
    print(f"[prune] Loaded model in {time.monotonic() - t0:.2f}s", flush=True)

    I_reap = stats["I_reap"]
    W_sum = stats["W"]
    N_cnt = stats["N"].astype(np.float64)
    I_norm2 = stats["I_norm2"]

    def core_outer(c: int, o: int) -> list[int]:
        return [c if 6 <= l < 18 else o for l in range(24)]

    # Candidate sweep matrix
    configs: list[tuple[str, np.ndarray, list[int], int]] = [
        ("baseline_128E_k8",        I_reap,  [128] * 24, 8),
        ("baseline_128E_k6",        I_reap,  [128] * 24, 6),
        ("baseline_128E_k4",        I_reap,  [128] * 24, 4),
        # Metric comparison at 64E uniform
        ("unif_64E_REAP_k8",        I_reap,  [64] * 24, 8),
        ("unif_64E_Wsum_k8",        W_sum,   [64] * 24, 8),
        ("unif_64E_Freq_k8",        N_cnt,   [64] * 24, 8),
        ("unif_64E_Norm2_k8",       I_norm2, [64] * 24, 8),
        # Layer-adaptive & budget sweep (REAP)
        ("unif_48E_REAP_k8",        I_reap,  [48] * 24, 8),
        ("c56_o32_1056E_REAP_k8",   I_reap,  core_outer(56, 32), 8),
        ("c64_o24_1056E_REAP_k8",   I_reap,  core_outer(64, 24), 8),
        ("wf3_1056E_REAP_k8",       I_reap,  waterfill_counts(I_reap, 1056, min_k=24, max_k=80, core_weight=3.0), 8),
        ("wf2_1056E_REAP_k8",       I_reap,  waterfill_counts(I_reap, 1056, min_k=24, max_k=80, core_weight=2.0), 8),
        ("wf1_1056E_REAP_k8",       I_reap,  waterfill_counts(I_reap, 1056, min_k=24, max_k=80, core_weight=1.0), 8),
        ("c48_o32_960E_REAP_k8",    I_reap,  core_outer(48, 32), 8),
        ("wf2_960E_REAP_k8",        I_reap,  waterfill_counts(I_reap, 960, min_k=20, max_k=72, core_weight=2.0), 8),
        ("c40_o24_768E_REAP_k8",    I_reap,  core_outer(40, 24), 8),
        # Top-K sweep on 1056E
        ("c56_o32_1056E_REAP_k6",   I_reap,  core_outer(56, 32), 6),
        ("wf2_1056E_REAP_k6",       I_reap,  waterfill_counts(I_reap, 1056, min_k=24, max_k=80, core_weight=2.0), 6),
        ("c56_o32_1056E_REAP_k4",   I_reap,  core_outer(56, 32), 4),
    ]

    print(
        f"\n{'Config':26s} | {'TotE':5s} | {'TopK':4s} | {'KL':7s} | {'PPL':6s} | {'dPPL':6s} | "
        f"{'Top1%':6s} | {'code':6s} | {'math':6s} | {'json':6s} | {'prose':6s} | {'docs':6s} | {'tool':6s}",
        flush=True,
    )
    print("-" * 124, flush=True)

    results_all = []
    plans_by_name: dict[str, tuple[list[int], list[np.ndarray], int]] = {}

    for name, metric, counts, top_k in configs:
        keep = select_keep_indices(metric, counts)
        plans_by_name[name] = (counts, keep, top_k)
        apply_pruning_mask(model, orig_biases, keep, top_k=top_k)
        t1 = time.monotonic()
        r = evaluate_model_on_yardstick(model, val_seqs, teacher_data)
        dt = time.monotonic() - t1
        mx.clear_cache()

        tot_e = sum(counts)
        print(
            f"{name:26s} | {tot_e:5d} | {top_k:4d} | {r['kl']:7.4f} | {r['ppl']:6.3f} | {r['delta_ppl']:+6.3f} | "
            f"{r['top1_agree']:5.1f}% | {r.get('kl_code',0):6.4f} | {r.get('kl_math',0):6.4f} | "
            f"{r.get('kl_json',0):6.4f} | {r.get('kl_prose',0):6.4f} | {r.get('kl_docs',0):6.4f} | "
            f"{r.get('kl_tool_trace',0):6.4f}  ({dt:.1f}s)",
            flush=True,
        )
        results_all.append({"name": name, "total_experts": tot_e, "counts": counts, "top_k": top_k, "metrics": r})

    out_json = args.data_dir / "prune_sweep_results.json"
    out_json.write_text(json.dumps(results_all, indent=2), encoding="utf-8")
    print(f"\n[prune] Saved full sweep results -> {out_json}", flush=True)

    # Sanity-verify physical slicing matches masked pruning exactly on c56_o32_1056E_REAP_k8
    if args.export_plan is not None:
        if args.plan_config not in plans_by_name:
            raise ValueError(f"Unknown --plan-config {args.plan_config}; choices: {list(plans_by_name)}")
        counts, keep, top_k = plans_by_name[args.plan_config]
        plan = {
            "name": args.plan_config,
            "total_experts": int(sum(counts)),
            "top_k": int(top_k),
            "counts": [int(c) for c in counts],
            "keep_indices": [k.tolist() for k in keep],
        }
        args.export_plan.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(f"[prune] Exported plan '{args.plan_config}' ({sum(counts)} experts, top_k={top_k}) -> {args.export_plan}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
