#!/usr/bin/env python3
"""Study which experts agent traces use, and what it costs to restrict or bias routing toward a resident set.

  capture   save every token's routed expert IDs for each trace, plus files for expert_cache_sim.c
  policies  compare routing policies with the unrestricted top-8 model on held-out traces

Runs the unpruned MLX model, so use the MLX Python described in export_neo_gguf.py. --profile traces pick the
resident set and --test traces score it. Both take DOMAIN=traces.jsonl, for example code=eval_runs/x/traces.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
LAYERS, EXPERTS = 24, 128
PROMPT, THINKING, TOOL_CALL, TEXT = range(4)


class Model:
    """MLX model whose MoE routing can be logged, restricted, or biased."""

    def __init__(self):
        import mlx.core as mx
        import mlx_lm
        import omlx.patches.inkling2 as inkling2
        from prune_experts import default_mlx_model_dir
        from transformers import AutoTokenizer
        self.mx = mx
        path = str(default_mlx_model_dir())
        self.tok = AutoTokenizer.from_pretrained(path)
        inkling2.apply_inkling2_patch()
        self.model, _ = mlx_lm.load(path)
        self.visit_layers = np.array([layer for layer, _ in self.model.args.text.layer_schedule()])
        self.policy, self.log, self.cold = {"top_k": 8}, None, []
        for i, layer in enumerate(self.model.layers):
            layer._pre_compiled, layer._post_compiled = layer._pre, layer._post  # uncompiled, so route() can log
            object.__setattr__(layer.mlp, "route", self._route(i, layer.mlp))

    def _route(self, layer, mlp):
        mx = self.mx

        def route(x):
            p = self.policy
            score = mx.sigmoid(x.astype(mx.float32) @ mlp.router_weight.T)
            key = score + mlp.router_bias
            hot = None
            if p.get("hot") is not None:
                hot = p["hot"][:, layer][p["modes"]]  # tokens x experts
                if "cold_ranks" in p:  # cold experts survive only in the first N ranks, else the next hot one
                    rank = mx.argsort(mx.argsort(-key, axis=-1), axis=-1)
                    key = mx.where((hot > 0) | (rank < p["cold_ranks"]), key, -1e9)
                key = key + p.get("bias", 0.0) * hot
            ids = mx.argsort(-key, axis=-1)[:, :p["top_k"]]
            weights = mx.take_along_axis(score, ids, axis=-1)
            weights = weights / (weights.sum(-1, keepdims=True) + 1e-20) * mlp.route_scale
            if hot is not None:
                generated = (p["modes"] != PROMPT)[:, None]
                self.cold.append(mx.sum((mx.take_along_axis(hot, ids, -1) == 0) * generated))
            if self.log is not None:
                self.log.append(ids.astype(mx.uint8))
            return ids.astype(mx.uint32), weights
        return route

    def modes(self, ids):
        """Label each token as prompt or tool output, thinking, tool call, or other model text."""
        def one(text):
            return self.tok.encode(text, add_special_tokens=False)[0]
        start, end = one("<|message_model|>"), one("<|end_message|>")
        kinds = {one("<|content_thinking|>"): THINKING, one("<|content_invoke_tool_json|>"): TOOL_CALL,
                 one("<|content_text|>"): TEXT}
        out, inside, mode = np.zeros(len(ids), int), False, TEXT
        for i, t in enumerate(ids.tolist()):
            if not inside:
                inside, mode = t == start, TEXT
                continue
            mode = kinds.get(t, mode)
            out[i] = mode
            inside = t != end
        return out

    def load(self, specs, max_tokens, limit):
        from harness_reap_audit import normalize_messages
        out = []
        for spec in specs:
            domain, _, path = spec.partition("=")
            rows = [json.loads(line) for line in open(path)][:limit]
            for row in rows:
                messages = row.get("full_messages") or row.get("messages") or []
                if not messages:
                    continue
                tools = row.get("tool_schema_json")
                if isinstance(tools, str):
                    try:
                        tools = json.loads(tools)
                    except ValueError:
                        tools = None
                text = self.tok.apply_chat_template(normalize_messages(messages), tools=tools, tokenize=False,
                                                    add_generation_prompt=False)
                ids = np.array(self.tok.encode(text, add_special_tokens=False)[:max_tokens], np.int32)
                out.append((domain, ids, self.modes(ids)))
        return out

    def routes(self, ids):
        """Top-8 expert IDs as tokens x visits x ranks."""
        self.policy, self.log = {"top_k": 8}, []
        self.mx.eval(self.model.model(self.mx.array(ids[None])), *self.log)
        out, self.log = np.stack([np.array(a) for a in self.log], 1), None
        self.mx.clear_cache()
        return out

    def log_probs(self, ids, modes, policy):
        mx = self.mx
        self.policy, self.cold = dict(policy, modes=mx.array(modes)), []
        hidden = self.model.model(mx.array(ids[None]))[:, mx.array(np.flatnonzero(modes))]
        logits = self.model.logits_from_hidden(hidden)[0].astype(mx.float32)
        return logits - mx.logsumexp(logits, -1, keepdims=True)


def usage(model, traces, routes, domain, modes, top_k):
    """Share of routed slots per layer*128+expert key over tokens in the given modes."""
    counts = np.zeros(LAYERS * EXPERTS)
    for (d, _, m), r in zip(traces, routes):
        if d == domain:
            picked = r[np.isin(m, modes)][:, :, :top_k].astype(int)
            counts += np.bincount((model.visit_layers[None, :, None] * EXPERTS + picked).ravel(), minlength=counts.size)
    return counts / max(counts.sum(), 1)


def mask(counts, slots):
    hot = np.zeros(counts.size, np.float32)
    hot[np.argsort(-counts)[:slots]] = 1
    return hot.reshape(LAYERS, EXPERTS)


def capture(model, args):
    args.out.mkdir(parents=True, exist_ok=True)
    traces = model.load(args.profile, args.max_tokens, args.limit)
    routes = [model.routes(ids) for _, ids, _ in traces]
    np.savez_compressed(args.out / "routes.npz", visit_layers=model.visit_layers,
                        **{f"ids{i}": r for i, r in enumerate(routes)}, **{f"modes{i}": t[2] for i, t in enumerate(traces)})
    domains = sorted({t[0] for t in traces})
    generated = [THINKING, TOOL_CALL, TEXT]
    total = sum(usage(model, traces, routes, d, generated, 8) for d in domains)
    np.argsort(-total).astype(np.int16).tofile(args.out / "order.bin")
    for d in domains:
        rows = [np.concatenate([m[m > 0, None].astype(np.uint8), r[m > 0].reshape(-1, 48 * 8)], 1)
                for (dom, _, m), r in zip(traces, routes) if dom == d]
        np.concatenate(rows).tofile(args.out / f"{d}.bin")
    print(f"wrote {len(traces)} traces to {args.out}")


def policies(model, args):
    mx = model.mx
    profile = model.load(args.profile, args.max_tokens, args.limit)
    routes = [model.routes(ids) for _, ids, _ in profile]
    test = model.load(args.test, args.max_tokens, args.limit)
    domains = sorted({t[0] for t in test})
    if missing := set(domains) - {t[0] for t in profile}:
        raise SystemExit(f"no --profile traces for {sorted(missing)}")
    generated = [THINKING, TOOL_CALL, TEXT]
    general = mask(sum(usage(model, profile, routes, d, generated, args.top_k) for d in domains), args.slots)
    by_mode = {d: np.stack([mask(usage(model, profile, routes, d, m, args.top_k), args.slots)
                            for m in (generated, [THINKING], [TOOL_CALL], generated)]) for d in domains}
    same = {d: np.stack([general] * 4) for d in domains}
    runs = [(f"top-{args.top_k}, all experts", {}, None), ("prune to resident set", {"cold_ranks": 0}, same)]
    runs += [(f"cold experts in top {r} only", {"cold_ranks": r}, same) for r in (2, 3)]
    for b in args.bias:
        runs += [(f"bias {b}, one set", {"bias": b}, same), (f"bias {b}, set per mode", {"bias": b}, by_mode)]

    reference = []
    for _, ids, modes in test:
        lp = model.log_probs(ids, modes, {"top_k": 8})
        top = mx.argpartition(-lp, 64, axis=-1)[:, :64]
        row = (top, mx.take_along_axis(lp, top, -1), mx.argmax(lp, -1))
        mx.eval(*row)
        reference.append(row)
        mx.clear_cache()
    print(f"{sum(int((t[2] > 0).sum()) for t in test)} generated tokens, {args.slots} resident experts")
    for name, policy, hot in runs:
        stats = {d: np.zeros(4) for d in domains}
        for (d, ids, modes), (top, ref_lp, ref_best) in zip(test, reference):
            extra = {"hot": mx.array(hot[d])} if hot else {}
            lp = model.log_probs(ids, modes, {"top_k": args.top_k, **policy, **extra})
            kl = mx.sum(mx.exp(ref_lp) * (ref_lp - mx.take_along_axis(lp, top, -1)))
            hits = mx.sum(mx.argmax(lp, -1) == ref_best)
            cold = sum(model.cold) if model.cold else mx.array(0)
            mx.eval(kl, hits, cold)
            stats[d] += [float(kl), int(hits), int(cold), len(ref_best)]
            mx.clear_cache()
        print(f"{name:28s}", " | ".join(f"{d}: top-1 {100 * h / n:.1f}% KL {k / n:.3f} cold/token {c / n:.1f}"
                                        for d, (k, h, c, n) in stats.items()), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["capture", "policies"])
    ap.add_argument("--profile", nargs="+", required=True, metavar="DOMAIN=TRACES")
    ap.add_argument("--test", nargs="+", default=[], metavar="DOMAIN=TRACES")
    ap.add_argument("--out", type=Path, default=ROOT / "training_data/expert_routing")
    ap.add_argument("--slots", type=int, default=934, help="Resident experts, about 934 in 2 GiB or 1598 in 3 GiB")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--bias", nargs="+", type=float, default=[0.05, 0.15, 0.30])
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--limit", type=int, help="Use only the first N traces of each file")
    args = ap.parse_args()
    if args.command == "policies" and not args.test:
        ap.error("policies needs --test traces")
    {"capture": capture, "policies": policies}[args.command](Model(), args)


if __name__ == "__main__":
    main()
