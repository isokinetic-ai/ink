#!/usr/bin/env python3
"""
Audit Track B expert pruning against CURRENT InkHarness traces (native tools + eval_python).

1. Collects resolved teacher-generated traces (full 128E Q4_K / IQ2_M) from eval_runs/.
2. Tokenizes them with the model's own chat template (tools schema included).
3. Runs the unpruned 128-expert MLX teacher with REAP hooks (same math as track_b_reap.py),
   additionally recording, per (layer, routing rank 1..8), how often the selected expert is one the
   Track B plan PRUNED (direct test of the k4-vs-k8 hypothesis).
4. Saves stats to training_data/track_b_harness/harness_reap_stats.npz and prints a comparison against
   the original calib REAP stats (training_data/track_b/reap_stats.npz) and the c50_o32 keep plan.

Run (needs Metal, so outside any sandbox):
  /opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11 tools/harness_reap_audit.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

DEFAULT_RUNS = [
    "eval_runs/neo_m5/q4/files42",
    "eval_runs/neo_m5/q4/files43",
    "eval_runs/neo_m5/iq2/files42",
    "eval_runs/neo_m5/iq2/files43",
    "eval_runs/iq2_teacher/pilot",
]


def load_traces(run_dirs: list[str], resolved_only: bool) -> list[dict]:
    out = []
    for rd in run_dirs:
        tf = REPO_ROOT / rd / "traces.jsonl"
        if not tf.exists():
            print(f"[data] missing {tf}", flush=True)
            continue
        n = k = 0
        for line in tf.open():
            try:
                d = json.loads(line)
            except Exception:
                continue
            n += 1
            ev = d.get("eval") or {}
            if resolved_only and not ev.get("resolved"):
                continue
            msgs = d.get("full_messages") or d.get("messages") or []
            if not msgs:
                continue
            tools = d.get("tool_schema_json")
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except Exception:
                    tools = None
            out.append({"run": rd, "task": d.get("task_id"), "messages": msgs, "tools": tools})
            k += 1
        print(f"[data] {rd}: {k}/{n} traces kept", flush=True)
    return out


def normalize_messages(msgs: list[dict]) -> list[dict]:
    norm = []
    for m in msgs:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        tcs = m.get("tool_calls")
        if tcs:
            new_tcs = []
            for tc in tcs:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function") or {}
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        fn["arguments"] = json.loads(a)
                    except Exception:
                        fn["arguments"] = {"raw": a}
                tc["function"] = fn
                new_tcs.append(tc)
            m["tool_calls"] = new_tcs
        norm.append(m)
    return norm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--all", action="store_true", help="Include unresolved traces too")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--plan", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b/recovery_c50_o32_k8.json")
    ap.add_argument("--calib-stats", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b/reap_stats.npz")
    ap.add_argument("--out-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b_harness")
    ap.add_argument("--mlx-model", type=pathlib.Path, default=None)
    ap.add_argument("--tokenize-only", action="store_true")
    args = ap.parse_args()

    from prune_experts import default_mlx_model_dir

    mlx_dir = args.mlx_model or default_mlx_model_dir()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plan = json.load(open(args.plan))["plan"]
    keep = [set(int(e) for e in ks) for ks in plan["keep_indices"]]
    for alt in ("recovery_c50_o32_k4.json", "recovery_c50_o32_k6.json"):
        p = args.plan.parent / alt
        if p.exists():
            same = [set(map(int, ks)) for ks in json.load(open(p))["plan"]["keep_indices"]] == keep
            print(f"[plan] {alt} keep set identical to k8 plan: {same}", flush=True)

    traces = load_traces(args.runs, resolved_only=not args.all)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(mlx_dir))
    seqs = []
    n_fallback = 0
    for t in traces:
        msgs = normalize_messages(t["messages"])
        try:
            text = tok.apply_chat_template(msgs, tools=t["tools"], tokenize=False, add_generation_prompt=False)
            ids = tok.encode(text, add_special_tokens=False)
        except Exception as e:  # noqa: BLE001
            n_fallback += 1
            from track_b_data import format_trace_messages

            ids = tok.encode(format_trace_messages(t["messages"], max_chars=10**9), add_special_tokens=False)
            if n_fallback == 1:
                print(f"[tok] chat template failed ({type(e).__name__}: {e}); using format_trace_messages fallback", flush=True)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        ids = np.array(ids[: args.max_len], dtype=np.int32)
        seqs.append(ids)
    tot = int(sum(len(s) for s in seqs))
    print(f"[tok] {len(seqs)} sequences, {tot:,} tokens (fallback used {n_fallback}x)", flush=True)
    print("[tok] sample decode (first trace, first 700 chars):\n" + tok.decode(seqs[0].tolist())[:700], flush=True)
    print("[tok] sample decode (first trace, chars 2000-2700):\n" + tok.decode(seqs[0].tolist())[2000:2700], flush=True)
    flat = np.concatenate(seqs)
    offs = np.cumsum([0] + [len(s) for s in seqs]).astype(np.int64)
    np.savez(args.out_dir / "harness_seqs.npz", tokens=flat, offsets=offs,
             domains=np.array(["harness"] * len(seqs)), tasks=np.array([str(t["task"]) for t in traces]))
    if args.tokenize_only:
        return 0

    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    import omlx.patches.inkling2 as i2
    from omlx.patches.inkling2.model import _gather_sort, _scatter_unsort, _softcapped_swiglu

    i2.apply_inkling2_patch()
    t0 = time.monotonic()
    model, _ = mlx_lm.load(str(mlx_dir))
    print(f"[reap] Loaded teacher in {time.monotonic() - t0:.1f}s", flush=True)
    for layer in model.layers:
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post

    n_layers = len(model.layers)
    n_exp = model.args.text.n_routed_experts
    schedule = model.args.text.layer_schedule()
    visit_map = {(l, p): v for v, (l, p) in enumerate(schedule)}
    pass_counter = [0] * n_layers
    top_k = model.args.text.num_experts_per_tok

    keep_mask = np.zeros((n_layers, n_exp), dtype=bool)
    for l in range(n_layers):
        keep_mask[l, list(keep[l])] = True

    N_layer = np.zeros((n_layers, n_exp), dtype=np.int64)
    W_layer = np.zeros((n_layers, n_exp), dtype=np.float64)
    I_reap = np.zeros((n_layers, n_exp), dtype=np.float64)
    I_reap_visit = np.zeros((len(schedule), n_exp), dtype=np.float64)
    N_visit = np.zeros((len(schedule), n_exp), dtype=np.int64)
    rank_slots = np.zeros((n_layers, top_k), dtype=np.int64)
    rank_pruned = np.zeros((n_layers, top_k), dtype=np.int64)
    rank_w_pruned = np.zeros((n_layers, top_k), dtype=np.float64)
    rank_w_total = np.zeros((n_layers, top_k), dtype=np.float64)
    rank_r_pruned = np.zeros((n_layers, top_k), dtype=np.float64)
    rank_r_total = np.zeros((n_layers, top_k), dtype=np.float64)

    class HookedExperts(nn.Module):
        def __init__(self, layer_idx: int, exp_mod):
            super().__init__()
            self.layer_idx = layer_idx
            self.exp_mod = exp_mod

        def __call__(self, x, inds, weights):
            exp_mod = self.exp_mod
            li = self.layer_idx
            xe = mx.expand_dims(x, (-2, -3))
            do_sort = inds.size >= 64
            idx, inv = inds, None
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
            z = z.squeeze(-2)
            s2 = exp_mod.w2.post_scale(inds)
            w_eff = weights * s2 if s2 is not None else weights
            z32 = z.astype(mx.float32)
            znorm = mx.sqrt(mx.sum(z32 * z32, axis=-1) + 1e-12)
            reap_val = w_eff.astype(mx.float32) * znorm
            mx.eval(inds, weights, reap_val)
            fi = np.array(inds, dtype=np.int32).reshape(-1, inds.shape[-1])
            fw = np.array(weights.astype(mx.float32), dtype=np.float64).reshape(fi.shape)
            fr = np.array(reap_val, dtype=np.float64).reshape(fi.shape)

            N_layer[li] += np.bincount(fi.ravel(), minlength=n_exp)
            W_layer[li] += np.bincount(fi.ravel(), weights=fw.ravel(), minlength=n_exp)
            rs = np.bincount(fi.ravel(), weights=fr.ravel(), minlength=n_exp)
            I_reap[li] += rs
            p = pass_counter[li]
            pass_counter[li] += 1
            v = visit_map[(li, p)]
            N_visit[v] += np.bincount(fi.ravel(), minlength=n_exp)
            I_reap_visit[v] += rs

            # Per-rank pruned-slot accounting (rank by routing weight, descending)
            order = np.argsort(-fw, axis=1)
            fi_s = np.take_along_axis(fi, order, axis=1)
            fw_s = np.take_along_axis(fw, order, axis=1)
            fr_s = np.take_along_axis(fr, order, axis=1)
            pruned = ~keep_mask[li][fi_s]
            rank_slots[li] += fi_s.shape[0]
            rank_pruned[li] += pruned.sum(axis=0)
            rank_w_total[li] += fw_s.sum(axis=0)
            rank_w_pruned[li] += (fw_s * pruned).sum(axis=0)
            rank_r_total[li] += fr_s.sum(axis=0)
            rank_r_pruned[li] += (fr_s * pruned).sum(axis=0)

            out = mx.sum(z32 * w_eff[..., None], axis=-2)
            return out.astype(x.dtype)

    for li, layer in enumerate(model.layers):
        layer.mlp.experts = HookedExperts(li, layer.mlp.experts)

    tr0 = time.monotonic()
    done = 0
    for si, seq in enumerate(seqs):
        for i in range(n_layers):
            pass_counter[i] = 0
        out = model(mx.array(seq[None, :], dtype=mx.int32))
        mx.eval(out)
        done += len(seq)
        if (si + 1) % 8 == 0 or si + 1 == len(seqs):
            dt = time.monotonic() - tr0
            print(f"[reap] {si + 1}/{len(seqs)} seqs | {done:,} toks | {done / max(dt, 1e-3):.0f} tok/s", flush=True)
            mx.clear_cache()

    out_stats = args.out_dir / "harness_reap_stats.npz"
    np.savez(out_stats, N=N_layer, W=W_layer, I_reap=I_reap, N_visit=N_visit, I_reap_visit=I_reap_visit,
             rank_slots=rank_slots, rank_pruned=rank_pruned, rank_w_pruned=rank_w_pruned, rank_w_total=rank_w_total,
             rank_r_pruned=rank_r_pruned, rank_r_total=rank_r_total, keep_mask=keep_mask,
             total_tokens=np.array([done], dtype=np.int64))
    print(f"[reap] Saved -> {out_stats}", flush=True)

    # ---------------- Comparison report ----------------
    calib = np.load(args.calib_stats)
    Ic = calib["I_reap"]
    counts = [len(k) for k in keep]
    rows = []
    print("\nLayer | keep | calib mass kept | harness mass kept | harness-optimal kept | overlap(top-keep calib vs harness) | harness exps dropped in harness top-16")
    for l in range(n_layers):
        k = counts[l]
        hm = I_reap[l] / I_reap[l].sum()
        cm = Ic[l] / Ic[l].sum()
        kept_h = hm[keep_mask[l]].sum()
        kept_c = cm[keep_mask[l]].sum()
        opt_h = np.sort(hm)[::-1][:k].sum()
        top_h = set(np.argsort(-hm)[:k].tolist())
        overlap = len(top_h & keep[l]) / k
        top16 = np.argsort(-hm)[:16]
        dropped16 = [int(e) for e in top16 if not keep_mask[l, e]]
        rows.append((kept_c, kept_h, opt_h, overlap))
        print(f"{l:5d} | {k:4d} | {kept_c:15.3f} | {kept_h:17.3f} | {opt_h:20.3f} | {overlap:33.2f} | {dropped16}")
    r = np.array(rows)
    print(f"\nMEAN  | calib kept {r[:,0].mean():.3f} | harness kept {r[:,1].mean():.3f} | harness-optimal {r[:,2].mean():.3f} | overlap {r[:,3].mean():.2f}")

    print("\nPer-rank fraction of routing slots landing on PRUNED experts (all layers):")
    fr_slots = rank_pruned.sum(0) / rank_slots.sum(0)
    fr_w = rank_w_pruned.sum(0) / rank_w_total.sum(0)
    fr_r = rank_r_pruned.sum(0) / rank_r_total.sum(0)
    for j in range(top_k):
        print(f"  rank {j + 1}: slots pruned {fr_slots[j]*100:5.1f}% | routing-weight pruned {fr_w[j]*100:5.1f}% | REAP mass pruned {fr_r[j]*100:5.1f}%")
    print(f"  ranks 1-4 REAP mass pruned: {rank_r_pruned.sum(0)[:4].sum() / rank_r_total.sum(0)[:4].sum()*100:.1f}% | "
          f"ranks 5-8: {rank_r_pruned.sum(0)[4:].sum() / rank_r_total.sum(0)[4:].sum()*100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
