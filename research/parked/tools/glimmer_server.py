"""Serve a local Muse Glimmer text checkpoint to Ink's OpenAI client."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import server
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx.utils import tree_flatten
from mlx_lm.models.muse_glimmer import Model, ModelArgs
from mlx_lm.utils import load_model, load_tokenizer


class GlimmerText(Model):
    def sanitize(self, weights):
        # Transformers can nest the vision tower beneath model.* as well.
        return super().sanitize({
            k: v for k, v in weights.items()
            if not k.startswith(("model.vision_tower.", "model.vision_adapter.",
                                 "model.vision_projection."))
        })


def load_text(path):
    model, config = load_model(Path(path), lazy=True,
                               get_model_classes=lambda config: (GlimmerText, ModelArgs))
    generation = Path(path) / "generation_config.json"
    defaults = json.loads(generation.read_text()) if generation.is_file() else {}
    eos = defaults.get("eos_token_id", config.get(
        "eos_token_id", config.get("text_config", {}).get("eos_token_id")))
    tokenizer = load_tokenizer(Path(path), {}, eos_token_ids=eos)
    return model, tokenizer, config


class PackedFFN(nn.Module):
    """Ink dense layout: gate rows followed by up rows, one projection."""
    def __init__(self, mlp):
        super().__init__()
        gate, up = mlp.gate_proj, mlp.up_proj
        self.down = mlp.down_proj
        self.gu = gate
        # Preserve packed integer rows and their exact per-group metadata.
        for name in gate.keys():
            if isinstance(gate[name], mx.array):
                gate[name] = mx.concatenate([gate[name], up[name]], axis=0)
        mx.eval(self.gu.parameters())

    def __call__(self, x):
        gate, up = mx.split(self.gu(x), 2, axis=-1)
        return self.down(nn.silu(gate) * up)


def pack(model):
    if not isinstance(model, Model):
        raise ValueError("Expected an MLX Muse Glimmer text model")
    for layer in model.layers:
        mlp = layer.mlp
        g, u = mlp.gate_proj, mlp.up_proj
        if type(g) not in (nn.Linear, nn.QuantizedLinear) or type(g) != type(u):
            continue
        if any(getattr(g, k, None) != getattr(u, k, None)
               for k in ("bits", "group_size", "mode")):
            continue
        if g.keys() != u.keys() or g.weight.shape != u.weight.shape:
            continue
        layer.mlp = PackedFFN(mlp)
    mx.clear_cache()


class GlimmerTokenizer(TokenizerWrapper):
    """Route Glimmer recipients before MLX streams OpenAI deltas to Ink.

    MLX already parses ATEM calls. Without these transitions the surrounding
    recipient headers and self messages are echoed as commentary next turn.
    The server serializes generation, including template rendering.
    """
    def __init__(self, tokenizer, *, start_bash=False):
        self._start_bash = start_bash
        # Reuse the loaded wrapper's detokenizer, EOS set and ATEM parser.
        self.__dict__.update({k: v for k, v in vars(tokenizer).items() if k != "apply_chat_template"})
        self._render = tokenizer.apply_chat_template
        self._names = set()

    def apply_chat_template(self, *args, **kwargs):
        self._names = {tool["function"]["name"] for tool in kwargs.get("tools") or []
                      if tool.get("type") == "function"}
        messages = args[0] if args else kwargs.get("conversation")
        if (self._start_bash and self._names == {"bash"} and messages
                and messages[-1]["role"] == "user" and kwargs.get("add_generation_prompt")):
            prompt = self._render(*args, **{**kwargs, "tokenize": False})
            if not prompt.endswith("<|start|>assistant"):
                raise ValueError("Unexpected Glimmer generation header")
            prompt += " to=bash<|message|>"
            return self.encode(prompt, add_special_tokens=False) if kwargs.get("tokenize", True) else prompt
        return self._render(*args, **kwargs)

    @property
    def response_transitions(self):
        normal = [("<|eom|>", "normal"), ("<|start|>assistant ", "normal")]
        for name in sorted(self._names | {"self", "commentary", "user"}):
            state = "reasoning" if name == "self" else "normal"
            for prefix in ("to=", " to="):
                normal.append((prefix + name + "<|message|>", state))
        return {"normal": normal, "reasoning": [("<|eom|>", "normal")]}


def rotate128(x):
    """Normalized Walsh-Hadamard transform with FP32 butterfly arithmetic."""
    blocks = x.astype(mx.float32).reshape(-1, 128)
    return mx.hadamard_transform(blocks).reshape(x.shape).astype(x.dtype)


class HadamardProjection(nn.Module):
    """Pair the stored W H with x H so the two rotations cancel before quantization."""
    def __init__(self, projection):
        super().__init__()
        self.projection = projection

    def __call__(self, x):
        return self.projection(rotate128(x))


def quantize_projections(model, bits, group_size=64, ffn_bits=None, hadamard=False):
    """Quantize full-width projections directly from BF16, retaining head and embedding."""
    ffn_bits = bits if ffn_bits is None else ffn_bits
    size = 0
    for layer in model.layers:
        for block, precision, count in ((layer.self_attn, bits, 5), (layer.mlp, ffn_bits, 3)):
            if hadamard:
                names = [k for k, v in block.items() if isinstance(v, nn.Linear)]
                if len(names) != count:
                    raise ValueError("Unexpected Glimmer linear layout")
                for name in names:
                    linear = getattr(block, name)
                    if linear.weight.shape[-1] % 128:
                        raise ValueError("Hadamard requires input width divisible by 128")
                    linear.weight = rotate128(linear.weight)
                    mx.eval(linear.weight)
            nn.quantize(block, group_size=group_size, bits=precision, mode="affine")
            mx.eval(block.parameters())
            projections = [m for _, m in block.named_modules() if isinstance(m, nn.QuantizedLinear)]
            if len(projections) != count or any(
                m.bits != precision or m.group_size != group_size for m in projections
            ):
                raise ValueError("Unexpected Glimmer projection count or precision")
            if hadamard:
                for name in names:
                    setattr(block, name, HadamardProjection(getattr(block, name)))
            size += sum(m.weight.nbytes + m.scales.nbytes + m.biases.nbytes for m in projections)
    mx.clear_cache()
    print(f"MLX affine g{group_size}: {len(model.layers)*8} projections, "
          f"attention={bits}, FFN={ffn_bits}, packed bytes={size}, hadamard={hadamard}")


class GlimmerProvider(server.ModelProvider):
    def _load(self, model_path, adapter_path=None, draft_model_path=None):
        if (model_path != self.cli_args.model or adapter_path or draft_model_path):
            raise ValueError("This server only serves the configured local checkpoint")
        model, tokenizer, config = load_text(model_path)
        if self.cli_args.projection_bits:
            quantize_projections(model, self.cli_args.projection_bits,
                                 self.cli_args.projection_group_size or 64, self.cli_args.ffn_bits,
                                 self.cli_args.hadamard)
        if self.cli_args.qat:
            from glimmer_student import install_qat
            install_qat(model, self.cli_args.qat, Path(model_path),
                        recover=self.cli_args.recover_layers, precision=self.cli_args.recover_bits or 3)
        if self.cli_args.pruned_bf16:
            from glimmer_student import install_pruned
            install_pruned(model, tokenizer, self.cli_args.pruned_bf16,
                           self.cli_args.ridge_refit, Path(model_path))
        if self.cli_args.student:
            from glimmer_student import install_student
            install_student(model, self.cli_args.student, self.cli_args.student_adapter)
        if self.cli_args.pack:
            pack(model)
        mx.eval(model.parameters())
        self.processor = server.load_processor(model, config)
        self.model, self.tokenizer = model, GlimmerTokenizer(tokenizer, start_bash=self.cli_args.start_bash)
        self.model_key = (model_path, None, None)
        self.is_batchable = False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", type=Path,
                   help="Local directory (defaults to the cached Meta BF16 snapshot)")
    p.add_argument("--check-bf16", action="store_true",
                   help="Validate text shapes, tokenizer and BF16 weights without serving")
    p.add_argument("--reasoning-effort", choices=("low","medium","high","xhigh"))
    variants = p.add_mutually_exclusive_group()
    variants.add_argument("--projection-bits", type=int, choices=(2, 3, 4),
                          help="MLX affine precision for attention and, by default, FFNs")
    p.add_argument("--hadamard", action="store_true", help="Rotate weights and inputs in 128-channel blocks")
    p.add_argument("--ffn-bits", type=int, choices=(2, 3, 4), help="Override FFN precision")
    p.add_argument("--projection-group-size", type=int, choices=(32, 64), help="Affine group size (default 64)")
    variants.add_argument("--qat", type=Path, help="Complete full-width Colab QAT directory")
    p.add_argument("--recover-layers", help="Replace QAT layers from BF16, e.g. 0-3,48-51 (zero-based inclusive)")
    p.add_argument("--recover-bits", type=int, choices=(3, 16), help="Recovered projection precision (default 3)")
    variants.add_argument("--student", type=Path)
    variants.add_argument("--pruned-bf16", type=Path, help="Export directory with pruning indices and report")
    p.add_argument("--ridge-refit", action="store_true", help="Reconstruct pre-quantization output projections")
    p.add_argument("--student-adapter", type=Path)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--pack", action="store_true", help="Fuse compatible gate/up projections at load")
    p.add_argument("--prefill-step-size", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.set_defaults(adapter_path=None, draft_model=None, pipeline=False,
                   trust_remote_code=False, chat_template="", chat_template_args={},
                   use_default_chat_template=False, allowed_origins=[], temp=0.0,
                   top_p=1.0, top_k=0, min_p=0.0, num_draft_tokens=0,
                   prompt_concurrency=1, decode_concurrency=1, prompt_cache_size=1,
                   prompt_cache_bytes=None, kv_bits=None, kv_group_size=64,
                   quantized_kv_start=0)
    p.add_argument("--start-bash", action="store_true",
                   help="Prefill the bash recipient after user messages in bash-only evaluations")
    args = p.parse_args()
    if args.recover_layers is not None and not args.qat or args.recover_bits and not args.recover_layers:
        p.error("Recovery requires --qat and --recover-layers")
    if args.hadamard and (not args.projection_bits or args.pack):
        p.error("--hadamard requires --projection-bits without --pack")
    if (args.ffn_bits or args.projection_group_size) and not args.projection_bits:
        p.error("--ffn-bits and --projection-group-size require --projection-bits")
    if args.ridge_refit and not args.pruned_bf16:
        p.error("--ridge-refit requires --pruned-bf16")
    if args.reasoning_effort:
        args.chat_template_args = {"reasoning_effort": args.reasoning_effort}
    if args.student_adapter and (not args.student or args.pack):
        p.error("--student-adapter requires --student without --pack")
    if args.prefill_step_size < 1:
        p.error("prefill step size must be positive")
    if args.model is None:
        from huggingface_hub import snapshot_download
        args.model = Path(snapshot_download("meta-models/Muse-Glimmer-1.5-30B",
                                            local_files_only=True))
    config = json.loads((args.model / "config.json").read_text())
    if config.get("model_type") != "muse_glimmer":
        p.error("expected model_type muse_glimmer")
    args.model = str(args.model.resolve())
    if args.check_bf16:
        model, tokenizer, _ = load_text(args.model)
        params = tree_flatten(model.parameters())
        wrong = [k for k, v in params if v.dtype != mx.bfloat16]
        if wrong:
            p.error(f"non-BF16 text weights ({len(wrong)}): {wrong[:5]}")
        if not tokenizer.chat_template:
            p.error("missing chat template")
        size = sum(v.nbytes for _, v in params)
        print(f"{len(model.layers)} layers, {len(params)} BF16 tensors, "
              f"{size / 2**30:.2f} GiB text weights")
        return
    provider = GlimmerProvider(args)
    provider._model_map["muse-glimmer"] = args.model
    server.run("127.0.0.1", args.port, provider)


if __name__ == "__main__":
    main()
