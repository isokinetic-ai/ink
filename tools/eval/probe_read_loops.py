"""Probe native read vs edit choices on recorded Neo coding turns using local MLX."""
import argparse
import json
from pathlib import Path
from statistics import mean

from export_training import trace_tools
from train_mlx_lora import default_mlx_model_dir, encode_ink_trajectory, resolve_special_ids


def cases(trace):
    """First native call per turn. Only classify JS-free file histories or simple listings."""
    seen, written, sampled = set(), set(), set()
    failures = {r["tool_call_id"] for t in trace["turns"] for r in t["tool_results"] if r.get("error")}
    messages = trace["full_messages"]
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        for j, call in enumerate(message.get("tool_calls", [])):
            if call["id"] in failures:
                return
            fn = call["function"]
            args = json.loads(fn["arguments"])
            name, path = fn["name"], args.get("path")
            if name == "eval_js":
                if not args["code"].startswith("return fs.list("):
                    return
                continue
            if name in ("edit_file", "write_file"):
                written.add(path)
                seen.discard(path)
            if name != "read_file":
                continue
            label = "repeat" if path in seen else "verify" if path in written else "first"
            if not j and label not in sampled:
                yield label, messages[:i], message
                sampled.add(label)
            seen.add(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=default_mlx_model_dir())
    parser.add_argument("--scale", type=float, default=0.9)
    parser.add_argument("--edit-layer", type=int, help="Scale one projection in memory across the full sequence")
    args = parser.parse_args()
    import omlx.patches.inkling2 as i2
    i2.apply_inkling2_patch()
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm

    model, tokenizer = mlx_lm.load(str(args.model))
    sp = resolve_special_ids(tokenizer)
    read, edit = [tokenizer.encode(name, add_special_tokens=False)[0] for name in ("read_file", "edit_file")]
    if read == edit:
        raise ValueError("Expected distinct first tokens")
    print("Comparing", tokenizer.decode([read]), "vs", tokenizer.decode([edit]), flush=True)

    class Scaled(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.scale = 1.0

        def __call__(self, x):
            y = self.base(x)
            return y if self.scale == 1 else (y * self.scale).astype(y.dtype)

    for layer in model.layers:
        layer.attn.o_proj = Scaled(layer.attn.o_proj)
        layer._post_compiled = layer._post

    def score(h):
        logits = model.logits_from_hidden(h[:, -1:])
        return float(logits[0, 0, read] - logits[0, 0, edit])

    def probe(prefix):
        # Same cache for every counterfactual. Scale one shared projection
        # at the decision position, including all visits to that layer.
        cache = model.make_cache()
        mx.eval(model.model(mx.array([prefix]), cache=cache))

        def step():
            branch = model.make_cache()
            for dst, src in zip(branch, cache):
                k, v, n = src[0].state
                dst[0].state = (k[..., :n, :], v[..., :n, :], n)
                conv, pad, lengths = src[1].state
                dst[1].state = (list(conv), pad, lengths)
            return score(model.model(mx.array([[sp["model"]]]), cache=branch))

        base = step()
        shifts = []
        for layer in model.layers:
            layer.attn.o_proj.scale = args.scale
            shifts.append(step() - base)
            layer.attn.o_proj.scale = 1.0
        if abs(step() - base) > 1e-4:
            raise RuntimeError("Cache changed during probe")
        return base, shifts

    def full_edit(ids):
        # Affine quantization stores W = scale * packed_values + bias.
        # Change both terms in memory, with no unpack/requantization pass.
        proj = model.layers[args.edit_layer].attn.o_proj.base
        if proj.mode != "affine" or proj.biases is None:
            raise ValueError("Full edit requires an affine projection")
        scales, biases = proj.scales, proj.biases
        x = mx.array([ids])
        base = score(model.model(x))
        try:
            proj.scales, proj.biases = scales * args.scale, biases * args.scale
            edited = score(model.model(x))
        finally:
            proj.scales, proj.biases = scales, biases
        return base, edited

    rows = []
    for trace in map(json.loads, args.traces.read_text().splitlines()):
        if not trace["task_id"].startswith("code_"):
            continue
        for label, history, turn in cases(trace):
            def encode(messages):
                return encode_ink_trajectory(tokenizer, sp, messages, trace_tools(trace), "low")[0]

            # Include any generated reasoning/text immediately before the first tool.
            ids = encode(history + [turn])
            boundary = ids.index(sp["tooljson"], len(encode(history)))
            start = max(i for i in range(boundary) if ids[i] == sp["model"])
            if ids[start+1] != read:
                raise ValueError("Unexpected tool prefix")
            if args.edit_layer is not None:
                base, edited = full_edit(ids[:start+1])
                rows.append(dict(task=trace["task_id"], label=label, margin=base, edited=edited))
                print(trace["task_id"], label, round(base, 2), round(edited, 2), flush=True)
                continue
            neutral = score(model.model(mx.array([encode(history) + [sp["model"]]])))
            base, shifts = probe(ids[:start])
            rows.append(dict(task=trace["task_id"], label=label, before_reasoning=neutral,
                             margin=base, shifts=shifts))
            print(trace["task_id"], label, round(neutral, 2), round(base, 2), flush=True)
    if args.edit_layer is not None:
        args.output.write_text(json.dumps(dict(model=args.model.name, scale=args.scale, layer=args.edit_layer,
                                               rows=rows), indent=2))
        return
    averages = {label: [mean(values) for values in zip(*(r["shifts"] for r in rows if r["label"] == label))]
                for label in ("first", "repeat", "verify")}
    args.output.write_text(json.dumps(dict(model=args.model.name, scale=args.scale, rows=rows,
                                           mean_shifts=averages), indent=2))


if __name__ == "__main__":
    main()
