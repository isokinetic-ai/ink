"""Offline Glimmer structured pruning pilot. Run on the BF16 teacher host."""
import argparse
import json
import random
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from distill_dense_inkling import fake_quant_lut_tensor_sc_mx
from huggingface_hub import snapshot_download
from mlx_lm.models.muse_glimmer import ModelArgs, DecoderLayer
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import load_tokenizer
from tq15_codec import TrellisCodec, fwht128_mx


def budget(a, heads, ff, ctx, codec="lut2"):
    # Start with LUT2 + FP16 row scales, then substitute trellis blocks.
    h, d, n = a.hidden_size, a.head_dim, a.num_hidden_layers
    q, kv = heads * d, a.num_key_value_heads * d
    rows = 2 * q + 2 * kv + 2 * h + 2 * ff
    sizes = dict(attention=n*h*(3*q+2*kv)//4, ffn=n*3*h*ff//4,
                 scales=2*n*rows, norms=2*h*(4*n+1),
                 screen=a.vocab_size*h*34//128,
                 kv=4*kv*sum(min(ctx, a.sliding_window) if t == "sliding_attention"
                             else ctx for t in a.layer_types))
    if codec in ("tq15", "tq125", "mixed"):
        # 20 or 24 bytes of indices plus one half scale per 128 weights.
        block = 22 if codec == "tq125" else 26
        sizes["ffn"] = n*3*h*ff//128*block
        sizes["scales"] -= 2*n*(2*ff+h)
        if codec != "mixed":
            sizes["attention"] = n*h*(3*q+2*kv)//128*block
            sizes["scales"] = 0
        sizes["trellis_lut"] = 4096 if codec == "tq125" else 1024
    sizes["remaining"] = 2**31 - sum(sizes.values())
    return {k: round(v/2**20, 2) for k, v in sizes.items()}


def examples(path, tok, n, length):
    # Disjoint task families, balanced across domains. Re-tokenize text, never Inkling IDs.
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    random.Random(42).shuffle(rows)
    train, test, ids = [], [], []
    used = set()
    for domain in ("auto", "code"):
        pool = [r for r in rows if r["domain"] == domain]
        for dest, count in ((test, 2), (train, n)):
            for _ in range(count):
                r = next(r for r in pool if r["family"] not in used)
                used.add(r["family"])
                ids.append(r["task_id"])
                parts = []
                for m in r["messages"]:
                    if m["role"] == "system":
                        continue
                    parts.append(m["content"] if m.get("content") else
                                 json.dumps([x["function"] for x in m.get("tool_calls", [])]))
                tokens = tok.encode("\n".join(parts), add_special_tokens=False)
                if len(tokens) < length:
                    raise ValueError(f"{r['task_id']} has only {len(tokens)} tokens")
                dest.append(tokens[:length])
    return mx.array(train), mx.array(test), ids


def calibration_examples(args, tok):
    train, test, ids = examples(args.data, tok, args.per_domain, args.length)
    if args.chat_calibration or args.mixed_calibration:
        if not args.distill:
            raise ValueError("chat or mixed calibration requires --distill")
        from glimmer_distill import windows
        n = args.per_domain
        chat, _, calibration = windows(args.distill, "train", 2*n, args.length)
        if args.mixed_calibration:
            # Alternate domain when an odd number of rows has to be split.
            take = [*range((n+1)//2), *range(n, n+n//2)]
            train = mx.concatenate([train[take], chat[:n]])
            plain = ids[2:n+2] + ids[n+4:]
            calibration = [plain[j] for j in take] + calibration[:n]
        else:
            train = chat
        ids = ids[:2] + ids[n+2:n+4] + calibration
    return train, test, ids


class Tap(nn.Module):
    def __init__(self, proj):
        super().__init__()
        self.proj = proj

    def __call__(self, x):
        self.x = x
        return self.proj(x)


def select(x, weight, groups, keep, width):
    # Expected squared contribution including output-column energy.
    x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
    score = mx.mean(x*x, axis=0) * mx.sum(weight.astype(mx.float32)**2, axis=0)
    score = score.reshape(groups, -1, width).sum(axis=-1)
    best = mx.argsort(score, axis=-1)[:, -keep//groups:]
    best = best + mx.arange(groups)[:, None] * score.shape[1]
    return (mx.sort(best.flatten())[:, None]*width + mx.arange(width)).flatten()


def refit(x, w, idx, ridge):
    # Dual ridge update around retained weights. Solve in sample space.
    x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
    z, base = x[:, idx], w[:, idx].astype(mx.float32)
    if ridge == 0:
        return base.astype(w.dtype)
    residual = x @ w.astype(mx.float32).T - z @ base.T
    return update(z, base, residual, ridge).astype(w.dtype)


def update(z, base, residual, ridge):
    gram = z @ z.T
    lam = ridge * mx.mean(mx.diag(gram)) + 1e-8
    inv = mx.linalg.inv(gram + lam * mx.eye(gram.shape[0]), stream=mx.cpu)
    return base + ((z.T @ inv) @ residual).T


class Checkpoint:
    """Read the original BF16 text tensors, retaining at most one shard dict."""
    def __init__(self, path):
        self.path = Path(path)
        self.index = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self.current = None
        self.weights = {}

    def get(self, name):
        shard = self.index[name]
        if shard != self.current:
            self.weights.clear()
            self.weights = mx.load(str(self.path / shard))
            self.current = shard
        w = self.weights.pop(name)
        if w.dtype != mx.bfloat16:
            raise ValueError(f"Expected BF16 for {name}")
        return w

    def layer(self, a, i):
        prefix = f"model.language_model.layers.{i}."
        layer = DecoderLayer(a, i)
        layer.load_weights([(k[len(prefix):], self.get(k)) for k in self.index if k.startswith(prefix)])
        layer.eval()
        return layer


def metrics(a, hidden, norm, head, tokens, teacher):
    hidden = mx.fast.rms_norm(hidden, norm, a.rms_norm_eps)[:, 3:-1:4]
    logits = (hidden @ head.T).astype(mx.float32) * a.output_multiplier
    cap = a.final_logit_softcapping
    logits = cap * mx.tanh(logits / cap)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(lp)
    if teacher is None:
        teacher = lp
    elif not mx.all(mx.isfinite(lp)).item():
        raise ValueError("non-finite student logits")
    kl = (mx.exp(teacher)*(teacher-lp)).sum(axis=-1)
    agree = mx.argmax(lp, axis=-1) == mx.argmax(teacher, axis=-1)
    ce = -mx.take_along_axis(lp, tokens[:, 4::4, None], axis=-1)
    return lp, {domain: dict(kl=mx.mean(kl[s]).item(), agreement=mx.mean(agree[s]).item(),
                             nll=mx.mean(ce[s]).item())
                for domain, s in (("auto", slice(0, 2)), ("code", slice(2, 4)))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("training_data/iq2_teacher/combined/clean.jsonl"))
    p.add_argument("--out", type=Path, default=Path("eval_runs/glimmer_neo"))
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--ff", type=int, default=3840)
    p.add_argument("--ridge", type=float, default=.05)
    p.add_argument("--per-domain", type=int, default=3)
    p.add_argument("--length", type=int, default=128)
    formats = p.add_mutually_exclusive_group()
    formats.add_argument("--lut2", dest="codec", action="store_const", const="lut2")
    formats.add_argument("--codec", choices=("lut2", "tq15", "tq125", "mixed"),
                         help="mixed uses LUT2 attention and TQ1.5 FFNs")
    p.add_argument("--distill", type=Path, help="Directory produced by glimmer_traces.py")
    calibration_group = p.add_mutually_exclusive_group()
    calibration_group.add_argument("--chat-calibration", action="store_true",
                   help="Use Glimmer tool-call windows for pruning and ridge calibration")
    calibration_group.add_argument("--mixed-calibration", action="store_true",
                                   help="Split calibration tokens between plain and chat windows")
    p.add_argument("--distill-traces", type=int, default=36)
    p.add_argument("--export-tq15", action="store_true", help="Export packed TQ1.5 layers for MLX evaluation or Colab")
    p.add_argument("--ctx", type=int, default=4096)
    args = p.parse_args()
    # Large teacher matrices are discarded layer by layer. Avoid retaining
    # their allocations while the compressed student is being evaluated.
    mx.set_cache_limit(128 * 2**20)
    path = snapshot_download("meta-models/Muse-Glimmer-1.5-30B", local_files_only=True)
    checkpoint = Checkpoint(path)
    a = ModelArgs.from_dict(json.loads((Path(path) / "config.json").read_text()))
    tok = load_tokenizer(Path(path), {})
    if not (0 < args.heads <= a.num_attention_heads and args.heads % a.num_key_value_heads == 0
            and 0 < args.ff <= a.intermediate_size and args.ff % 128 == 0
            and args.length >= 8 and args.per_domain > 0 and args.ridge >= 0 and args.ctx > 0):
        p.error("invalid geometry or sampling settings")
    if args.distill and (args.codec != "tq15" or args.length != 128 or args.distill_traces < 1):
        p.error("distillation requires tq15, length 128 and a positive trace count")
    if args.export_tq15:
        if args.codec != "tq15":
            p.error("TQ1.5 export requires --codec tq15")
        export = args.out / "student"
        export.mkdir(parents=True, exist_ok=False)
    train, test, ids = calibration_examples(args, tok)
    report = dict(config=vars(args), tasks=ids, snapshot=path,
                  mib=budget(a, args.heads, args.ff, args.ctx, args.codec or "lut2"))
    print(report["mib"], flush=True)
    embed = checkpoint.get("model.language_model.embed_tokens.weight")
    h = mx.fast.rms_norm(embed[train], None, a.rms_norm_eps)
    initial = mx.fast.rms_norm(embed[test], None, a.rms_norm_eps)
    mx.eval(h, initial)
    pilot = None
    if args.distill:
        from glimmer_distill import Pilot
        pilot = Pilot(args.distill, embed, args.distill_traces, report)
    del embed
    norm = checkpoint.get("model.language_model.norm.weight")
    variants = ["teacher", "ridge", "pruned"]
    if args.codec:
        variants += ["refit_" + args.codec, "ridge_" + args.codec]
    if pilot:
        variants.append("distilled")
    hidden = dict.fromkeys(variants, initial)
    indices = {}
    if args.codec in ("tq15", "tq125", "mixed"):
        lut = "tq125_L10.npz" if args.codec == "tq125" else "tq15_L9.npz"
        trellis = TrellisCodec.load_lut(Path(__file__).resolve().parents[3] / "tools/luts" / lut)

    def quant(w, use_trellis, key=None):
        if args.export_tq15 and key:
            rotated = fwht128_mx(w).reshape(-1, 128)
            decoded, scales, bits = trellis.encode_tq15_blocks_mx(rotated)
            packed[key+".bits"] = bits.view(mx.int32).reshape(w.shape[0], -1, 6)
            packed[key+".scales"] = scales.reshape(w.shape[0], -1)
            q = fwht128_mx(decoded.reshape(w.shape)).astype(w.dtype)
        elif use_trellis:
            q = trellis.fake_quant_matrix_mx(w)
        else:
            q = fake_quant_lut_tensor_sc_mx(w.astype(mx.float32), 2).astype(w.dtype)
        mx.eval(q)
        return q

    for i in range(a.num_hidden_layers):
        layer = checkpoint.layer(a, i)
        window = a.sliding_window if a.layer_types[i] == "sliding_attention" else None
        mask = create_attention_mask(h, None, window_size=window)

        def advance(name):
            hidden[name] = layer(hidden[name], mask=mask)
            mx.eval(hidden[name])

        advance("teacher")
        if pilot:
            pilot.teacher(layer, a, mask, i)
        state = h
        originals = []
        att, mlp = layer.self_attn, layer.mlp
        att.o_proj, mlp.down_proj = Tap(att.o_proj), Tap(mlp.down_proj)
        h = layer(h, mask=mask)
        mx.eval(h)
        ax, fx = att.o_proj.x, mlp.down_proj.x
        att.o_proj, mlp.down_proj = att.o_proj.proj, mlp.down_proj.proj
        for name, x, proj, inputs, groups, keep, width in (
            ("ff", fx, mlp.down_proj, [mlp.gate_proj, mlp.up_proj], 1, args.ff, 1),
            ("att", ax, att.o_proj, [att.q_proj, att.gate_proj], a.num_key_value_heads,
             args.heads, a.head_dim)):
            idx = select(x, proj.weight, groups, keep, width)
            indices[f"{i}.{name}"] = idx
            if x.shape[-1] == keep*width:
                continue
            old = proj.weight
            proj.weight = refit(x, old, idx, args.ridge)
            mx.eval(proj.weight, idx)
            originals.append((proj, old[:, idx]))
            for lin in inputs:
                lin.weight = lin.weight[idx]
                mx.eval(lin.weight)
            mx.eval(originals[-1][1])
        att.n_heads = args.heads
        advance("ridge")
        recovered = [proj.weight for proj, _ in originals]
        for proj, base in originals:
            proj.weight = base
        advance("pruned")
        if args.codec:
            for (proj, _), w in zip(originals, recovered):
                proj.weight = w
            naive = []
            packed = {}
            keys = {id(getattr(block, name)): prefix+"."+name
                    for block, prefix, names in (
                        (att, "self_attn", ("q_proj","k_proj","v_proj","o_proj","gate_proj")),
                        (mlp, "mlp", ("gate_proj","up_proj","down_proj")))
                    for name in names}
            for block, name, inputs, x, kwargs in (
                (att, "o_proj", [att.q_proj, att.k_proj, att.v_proj, att.gate_proj],
                 layer.input_layernorm(state), {"mask": mask}),
                (mlp, "down_proj", [mlp.gate_proj, mlp.up_proj], None, {})):
                if x is None:
                    x = layer.pre_feedforward_layernorm(state + layer.post_attention_layernorm(att_y))
                y = block(x, **kwargs)
                if block is att:
                    att_y = y
                mx.eval(y)
                tq = args.codec in ("tq15", "tq125") or (args.codec == "mixed" and block is mlp)
                for lin in inputs:
                    lin.weight = quant(lin.weight, tq, keys[id(lin)])
                proj = getattr(block, name)
                tap = Tap(proj)
                setattr(block, name, tap)
                approx = block(x, **kwargs)
                setattr(block, name, proj)
                z = tap.x.reshape(-1, tap.x.shape[-1]).astype(mx.float32)
                residual = (y.astype(mx.float32)-approx).reshape(-1, a.hidden_size)
                w = proj.weight
                fitted = update(z, w.astype(mx.float32), residual, args.ridge)
                naive.append((proj, quant(w, tq)))
                proj.weight = quant(fitted.astype(w.dtype), tq, keys[id(proj)])
            advance("refit_" + args.codec)
            if pilot:
                saved = (layer.post_attention_layernorm.weight, layer.post_feedforward_layernorm.weight)
                pilot.student(layer, mask, i)
                advance("distilled")
            if args.export_tq15:
                for name in ("input_layernorm", "post_attention_layernorm",
                             "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                    packed[name+".weight"] = getattr(layer, name).weight
                if i == 0:
                    packed["probe.ids"] = test[:1]
                    packed["probe.output"] = hidden["distilled" if pilot else "refit_tq15"][:1]
                    packed["probe.teacher"] = hidden["teacher"][:1]
                    packed["probe.q"] = att.q_proj.weight[:2]
                    packed["lut"] = mx.array(trellis.full_lut_f32)
                mx.save_safetensors(str(export / f"layer_{i:02d}.safetensors"), packed)
            if pilot:
                layer.post_attention_layernorm.weight, layer.post_feedforward_layernorm.weight = saved
            for proj, w in naive:
                proj.weight = w
            advance("ridge_" + args.codec)
        if i % 10 == 0:
            print("layer", i, "MLX peak MiB", round(mx.get_peak_memory()/2**20), flush=True)
    head = checkpoint.get("lm_head.weight")
    teacher = None
    for name in variants:
        lp, report[name] = metrics(a, hidden[name], norm, head, test, teacher)
        if name == "teacher":
            teacher = lp
    args.out.mkdir(parents=True, exist_ok=True)
    if pilot:
        pilot.finish(a, norm, head, args.out)
    report["mlx_peak_mib"] = round(mx.get_peak_memory()/2**20)
    mx.save_safetensors(str(args.out / "indices.safetensors"), indices)
    if args.export_tq15:
        (export / "config.json").write_text(json.dumps(dict(revision=Path(path).name,
            heads=args.heads, ff=args.ff, layers=a.num_hidden_layers, codec="tq15_L9",
            norm_distilled=bool(pilot)), indent=2))
    summary = json.dumps(report, default=str, indent=2)
    (args.out / "report.json").write_text(summary+"\n")
    print(summary)


if __name__ == "__main__":
    main()
