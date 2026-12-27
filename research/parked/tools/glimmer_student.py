"""Expand exported Glimmer TQ1.5 layers for MLX evaluation."""
import json
import mlx.core as mx
import mlx.nn as nn
from tq15_codec import fwht128_mx


def unpack(bits, scales, lut):
    words = bits.view(mx.uint32)
    pos = mx.arange(189, -1, -3, dtype=mx.int32).astype(mx.uint32)
    word, shift = pos // 32, pos % 32
    lo = words[..., word] >> shift
    hi = words[..., (word + 1) % 6] << ((32 - shift) % 32)
    idx = (lo | mx.where(shift > 23, hi, 0)) & 511
    blocks = lut[idx].reshape(*scales.shape, 128) * scales[..., None].astype(mx.float32)
    return fwht128_mx(blocks).reshape(bits.shape[0], -1).astype(mx.bfloat16)


class PostNorm(nn.Module):
    def __init__(self, norm, delta):
        super().__init__()
        self.eps = norm.eps
        self.scale = (1 + (norm.weight.astype(mx.float32) + delta)).astype(mx.bfloat16)

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.scale, self.eps)


class Adapted(nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.a, self.b = a.astype(mx.bfloat16), b.astype(mx.bfloat16)

    def __call__(self, x):
        return self.base(x) + (x @ self.a.T) @ self.b.T


def install_student(model, root, adapter=None):
    cfg = json.loads((root / "config.json").read_text())
    if cfg["codec"] != "tq15_L9" or cfg["layers"] != len(model.layers):
        raise ValueError("Incompatible student")
    full_width = (cfg["heads"], cfg["ff"]) == (
        model.args.num_attention_heads, model.args.intermediate_size)
    params = {}
    if adapter:
        params, metadata = mx.load(str(adapter), return_metadata=True)
        if json.loads(metadata["settings"])["revision"] != cfg["revision"]:
            raise ValueError("Adapter revision mismatch")
    for i, layer in enumerate(model.layers):
        data = mx.load(str(root / f"layer_{i:02d}.safetensors"))
        if i == 0:
            lut = data["lut"]
        layer.self_attn.n_heads = cfg["heads"]
        weights = {k:v for k,v in data.items() if k.endswith(".weight")}
        for key, bits in data.items():
            if key.endswith(".bits"):
                name = key[:-5]
                weights[name+".weight"] = unpack(bits, data[name+".scales"], lut)
                # Bound temporary unpack buffers for full-width FFN matrices.
                if full_width:
                    mx.eval(weights[name+".weight"])
        # Only pruned checkpoints need to override the teacher matrix shapes.
        layer.load_weights(list(weights.items()), strict=full_width)
        if i == 0:
            q = layer.self_attn.q_proj.weight[:2].astype(mx.float32)
            if not mx.allclose(q, data["probe.q"].astype(mx.float32), atol=1e-4).item():
                raise ValueError("TQ1.5 decode failed probe")
        if adapter:
            prefix = f"layers.{i}.adapters."
            for name in ("post_attention_layernorm", "post_feedforward_layernorm"):
                norm = getattr(layer, name)
                setattr(layer, name, PostNorm(norm, params.pop(prefix+name)))
            for block, name in (("self_attn","o_proj"), ("mlp","down_proj")):
                obj = getattr(layer, block)
                key = prefix + block + "_" + name
                setattr(obj, name, Adapted(getattr(obj,name), params.pop(key+"_A"), params.pop(key+"_B")))
        mx.eval(layer.parameters())
    if params:
        raise ValueError("Unused adapter tensors")
    mx.clear_cache()


def install_pruned(model, tokenizer, root, ridge_refit, snapshot):
    """Use the exported channel selection on the original, unquantized weights."""
    from pathlib import Path
    from types import SimpleNamespace
    from glimmer_neo import Tap, calibration_examples, create_attention_mask, refit

    report = json.loads((root / "report.json").read_text())
    if snapshot.name != Path(report["snapshot"]).name:
        raise ValueError("Pruning snapshot mismatch")
    cfg = SimpleNamespace(**report["config"])
    indices = mx.load(str(root / "indices.safetensors"))
    args = model.args
    if ridge_refit:
        cfg.data = Path(cfg.data)
        train, _, ids = calibration_examples(cfg, tokenizer)
        if ids != report["tasks"]:
            raise ValueError("Calibration examples changed")
        h = mx.fast.rms_norm(model.model.embed_tokens(train), None, args.rms_norm_eps)
    for i, layer in enumerate(model.layers):
        att, mlp = layer.self_attn, layer.mlp
        ax = fx = None
        if ridge_refit:
            # Propagate the full teacher, before replacing this layer.
            window = args.sliding_window if args.layer_types[i] == "sliding_attention" else None
            mask = create_attention_mask(h, None, window_size=window)
            att.o_proj, mlp.down_proj = Tap(att.o_proj), Tap(mlp.down_proj)
            h = layer(h, mask=mask)
            mx.eval(h)
            ax, fx = att.o_proj.x, mlp.down_proj.x
            att.o_proj, mlp.down_proj = att.o_proj.proj, mlp.down_proj.proj
        for key, width, x, out, inputs in (
            ("att", cfg.heads * args.head_dim, ax, att.o_proj, (att.q_proj, att.gate_proj)),
            ("ff", cfg.ff, fx, mlp.down_proj, (mlp.gate_proj, mlp.up_proj)),
        ):
            idx = indices.pop(f"{i}.{key}")
            if idx.shape != (width,) or not mx.all(idx < out.weight.shape[1]).item() or not mx.all(idx >= 0).item():
                raise ValueError(f"Invalid {key} indices in layer {i}")
            w = out.weight
            out.weight = refit(x, w, idx, cfg.ridge) if ridge_refit else w[:, idx]
            for proj in inputs:
                proj.weight = proj.weight[idx]
            mx.eval(out.weight, *(proj.weight for proj in inputs))
        att.n_heads = cfg.heads
    if indices:
        raise ValueError("Unused pruning indices")
    mx.clear_cache()
    print(f"Pruned BF16: {len(model.layers)} layers, {cfg.heads} heads, FF {cfg.ff}, ridge={ridge_refit}")


def load_qat_layer(layer, path, settings, index):
    """Load the packed PyTorch QAT grid directly into native MLX affine projections."""
    tensors, meta = mx.load(str(path), return_metadata=True)
    if json.loads(meta["settings"]) != settings or int(meta["layer"]) != index:
        raise ValueError(f"QAT checkpoint mismatch at layer {index}")
    for block, names in (("self_attn", ("q","k","v","gate","o")), ("mlp", ("gate","up","down"))):
        module = getattr(layer, block)
        for key in names:
            name = key+"_proj"
            prefix = block+"."+name+"."
            rows, cols = getattr(module,name).weight.shape
            packed, scales, biases = (tensors.pop(prefix+k) for k in ("weight","scales","biases"))
            if (packed.dtype != mx.uint8 or packed.shape != (rows,cols//4) or
                    any(t.dtype != mx.bfloat16 or t.shape != (rows,cols//64)
                        for t in (scales,biases))):
                raise ValueError(f"Invalid QAT tensor at {index}.{prefix}")
            proj = nn.QuantizedLinear(cols,rows,bias=False,group_size=64,bits=2)
            proj.weight, proj.scales, proj.biases = packed.view(mx.uint32), scales, biases
            setattr(module,name,proj)
    if tensors:
        raise ValueError("Unexpected QAT tensors")
    mx.eval(layer.parameters())


def recovery_layers(spec, count):
    """Parse zero-based inclusive ranges, for example 0-3,48-51."""
    selected = set()
    for part in spec.split(","):
        lo, sep, hi = part.partition("-")
        first, last = int(lo), int(hi if sep else lo)
        if not 0 <= first <= last < count:
            raise ValueError(f"Invalid recovery range: {part}")
        selected.update(range(first, last + 1))
    return selected


def install_qat(model, root, snapshot, *, recover=None, precision=3):
    settings = json.loads((root/"config.json").read_text())
    if (settings["revision"] != snapshot.name or settings["layers"] != len(model.layers)
            or (settings["version"],settings["bits"],settings["group"]) != (1,2,64)):
        raise ValueError("Expected a complete 2-bit g64 QAT run for this BF16 snapshot")
    paths = [root/f"layer_{i:02d}.safetensors" for i in range(len(model.layers))]
    if not all(p.is_file() for p in paths):
        raise ValueError("QAT run is incomplete")
    selected = recovery_layers(recover, len(paths)) if recover is not None else set()
    if precision not in (3, 16):
        raise ValueError("Recovery requires 3-bit or BF16 projections")
    extra = 0
    for i, (layer, path) in enumerate(zip(model.layers,paths)):
        if i not in selected:
            load_qat_layer(layer,path,settings,i)
            continue
        for block, count in ((layer.self_attn, 5), (layer.mlp, 3)):
            linears = [m for _,m in block.named_modules() if type(m) is nn.Linear]
            if len(linears) != count or any(m.weight.dtype != mx.bfloat16 for m in linears):
                raise ValueError(f"Unexpected BF16 layout at layer {i}")
            baseline = sum(m.weight.size * 5 // 16 for m in linears)
            del linears
            if precision == 3:
                nn.quantize(block, group_size=64, bits=3, mode="affine")
            mx.eval(block.parameters())
            projections = [m for _,m in block.named_modules()
                           if isinstance(m, nn.QuantizedLinear if precision == 3 else nn.Linear)]
            if len(projections) != count:
                raise ValueError(f"Unexpected recovery layout at layer {i}")
            extra += sum(m.weight.nbytes + (m.scales.nbytes + m.biases.nbytes if precision == 3 else 0)
                         for m in projections) - baseline
    if selected:
        print(f"QAT recovery: bits={precision} layers={sorted(selected)} extra_bytes={extra}")
    mx.clear_cache()
