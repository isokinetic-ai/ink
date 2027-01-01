#!/usr/bin/env python3
"""Native Apple Silicon MLX QLoRA trainer for Inkling 2 Mini -> `ink` Q8-t32 GGUF LoRA.

Uses the cached `mlx-community/Inkling-2-Mini-oQ4e-mtp` weights (under `~/.omlx/models/`
by default) via `oMLX`'s `inkling2` MLX implementation, attaches separate per-projection
LoRA adapters across all 24 layers (`attn_q`, `attn_k`, `attn_v`, `attn_rel`, `attn_gate`,
`attn_output`), computes assistant-only masked cross-entropy (SFT / RFT / advantage-weighted
GRPO) or paired DPO, and exports directly to a `.gguf` LoRA loadable by `ink-server --lora` and `ink-tool`.

Run with the oMLX Python environment (which ships `mlx` + `omlx`):
  /opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11 tools/eval/train_mlx_lora.py \
      --data training_data/sft.jsonl --out models/harness-v1.gguf --steps 60 --rank 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
from convert_lora import (  # noqa: E402
    GGUF_KV_FLOAT32,
    GGUF_KV_STRING,
    GGUF_TYPE_F16,
    write_gguf,
)


def default_mlx_model_dir() -> Path:
    candidates = [
        Path.home() / ".omlx" / "models" / "mlx-community" / "Inkling-2-Mini-oQ4e-mtp",
        Path.home() / ".cache" / "huggingface" / "hub" / "models--mlx-community--Inkling-2-Mini-oQ4e-mtp",
    ]
    for c in candidates:
        if (c / "config.json").exists():
            return c
    return candidates[0]


# ------------------------------------------------------------------ Inkling 2 exact chat template
# Mirrors `render_chat()` in `Sources/InkServerCore/server.c` token-for-token so MLX training
# sees the exact same prompt & tool-call format as `ink-server`, with exact assistant loss masks.

SPECIAL_NAMES = {
    "user": "<|message_user|>",
    "model": "<|message_model|>",
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
    "text": "<|content_text|>",
    "think": "<|content_thinking|>",
    "end": "<|end_message|>",
    "eos": "<|content_model_end_sampling|>",
    "xml": "<|content_xml|>",
    "tooljson": "<|content_invoke_tool_json|>",
}


def resolve_special_ids(tokenizer) -> dict[str, int]:
    ids: dict[str, int] = {}
    for k, tok_str in SPECIAL_NAMES.items():
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid is None or tid < 0:
            enc = tokenizer.encode(tok_str, add_special_tokens=False)
            if len(enc) != 1:
                raise RuntimeError(f"Tokenizer missing special token {tok_str} (got {enc})")
            tid = int(enc[0])
        ids[k] = int(tid)
    return ids


def encode_ink_trajectory(
    tokenizer,
    sp: dict[str, int],
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]] = None,
    reasoning_effort: str = "0.2",
) -> tuple[list[int], list[int]]:
    """Render an OpenAI-format trajectory into `(token_ids, loss_mask)` matching `ink-server`."""
    toks: list[int] = []
    mask: list[int] = []

    def push_special(key: str, train: int) -> None:
        toks.append(sp[key])
        mask.append(train)

    def push_text(text: str, train: int) -> None:
        if not text:
            return
        ids = tokenizer.encode(text, add_special_tokens=False)
        toks.extend(int(x) for x in ids)
        mask.extend([train] * len(ids))

    # Tool declarations (always masked out)
    if tools:
        decl_objs = []
        for t in tools:
            fn = t.get("function", t)
            decl_objs.append(
                {
                    "description": fn.get("description", ""),
                    "name": fn["name"],
                    "parameters": fn.get("parameters") or {},
                    "type": t.get("type", "function"),
                }
            )
        push_special("system", 0)
        push_text("tool_declare", 0)
        push_special("xml", 0)
        push_text(json.dumps(decl_objs, sort_keys=True, separators=(",", ":")), 0)
        push_special("end", 0)

    effort_map = {"none": "0", "minimal": "0.1", "low": "0.2", "medium": "0.5", "high": "0.8", "xhigh": "0.95"}
    eff_txt = effort_map.get(str(reasoning_effort).lower(), str(reasoning_effort))
    effort_emitted = False

    for m in messages:
        role = str(m.get("role", ""))
        if role in ("system", "developer"):
            rt = "system"
        elif role == "user":
            rt = "user"
        elif role == "assistant":
            rt = "model"
        elif role == "tool":
            rt = "tool"
        else:
            continue

        is_asst = rt == "model"
        if not effort_emitted and rt != "system":
            push_special("system", 0)
            push_special("text", 0)
            push_text(f"Thinking effort level: {eff_txt}", 0)
            push_special("end", 0)
            effort_emitted = True

        hname = m.get("name") if rt == "tool" else None
        train = int(is_asst and m.get("train", True))

        rc = m.get("reasoning_content") or m.get("reasoning") or ""
        tcs = m.get("tool_calls") or []
        content = m.get("content")

        if is_asst and rc:
            push_special("model", 0)
            push_special("think", train)
            push_text(str(rc), train)
            push_special("end", train)

        if isinstance(content, str) and (content or not (is_asst and (tcs or rc))):
            push_special(rt, 0)
            if hname:
                push_text(str(hname), 0)
            push_special("text", train)
            push_text(content, train)
            push_special("end", train)

        if is_asst and tcs:
            for tc in tcs:
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "eval_js")
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    parsed_args = {"code": str(raw_args)}
                if not isinstance(parsed_args, dict):
                    parsed_args = {"code": str(parsed_args)}
                call_obj = {"name": fname, "args": dict(sorted(parsed_args.items()))}
                push_special("model", 0)
                push_text(fname, train)
                push_special("tooljson", train)
                push_text(json.dumps(call_obj, separators=(",", ":")), train)
                push_special("end", train)

        if is_asst:
            push_special("eos", train)

    return toks, mask


def pack_window(
    toks: list[int],
    mask: list[int],
    max_seq_len: int,
    prefix_keep: int = 768,
) -> list[tuple[list[int], list[int]]]:
    """Keep full short trajectories; for long ones, preserve system+task prefix + decisive tail."""
    if len(toks) <= max_seq_len:
        return [(toks, mask)] if any(mask) else []
    p_len = min(prefix_keep, max_seq_len // 3)
    tail_len = max_seq_len - p_len
    # Take the decisive final window (edits + tests + final answer), plus an earlier exploration window if huge
    windows: list[tuple[list[int], list[int]]] = []
    tail_toks = toks[:p_len] + toks[-tail_len:]
    tail_mask = [0] * p_len + mask[-tail_len:]
    if any(tail_mask):
        windows.append((tail_toks, tail_mask))
    if len(toks) > max_seq_len + tail_len // 2:
        mid_toks = toks[:max_seq_len]
        mid_mask = mask[:max_seq_len]
        if any(mid_mask):
            windows.append((mid_toks, mid_mask))
    return windows


def load_training_examples(
    data_paths: list[Path],
    tokenizer,
    sp: dict[str, int],
    max_seq_len: int,
    reasoning_effort: str = "0.2",
) -> list[tuple[list[int], list[int], float]]:
    """Load SFT and/or GRPO JSONL files into `(token_ids, loss_mask, weight)` windows."""
    examples: list[tuple[list[int], list[int], float]] = []
    for path in data_paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tools = row.get("tools")
            if "rollouts" in row:
                # GRPO format: keep rollouts with positive advantage (or resolved)
                for ro in row["rollouts"]:
                    adv = float(ro.get("advantage", 0.0))
                    rew = float(ro.get("reward", 0.0))
                    if not ro.get("resolved") and adv <= 0.05:
                        continue
                    w = max(0.25, min(2.0, (1.0 + adv) if ro.get("resolved") else adv))
                    toks, mask = encode_ink_trajectory(tokenizer, sp, ro["messages"], tools, reasoning_effort)
                    for wt, wm in pack_window(toks, mask, max_seq_len):
                        examples.append((wt, wm, w))
            elif "messages" in row:
                meta = row.get("metadata") or {}
                rew = float(meta.get("reward", 1.0))
                errs = int(meta.get("tool_errors", 0))
                # Mildly upweight clean, zero-error winning trajectories
                w = max(0.25, rew * (1.0 if errs == 0 else 0.85))
                toks, mask = encode_ink_trajectory(tokenizer, sp, row["messages"], tools, reasoning_effort)
                for wt, wm in pack_window(toks, mask, max_seq_len):
                    examples.append((wt, wm, w))
    return examples


# ------------------------------------------------------------------ MLX Inkling 2 QLoRA

def load_preferences(paths, tokenizer, sp, limit, effort):
    pairs, tasks, prompts = [], set(), set()
    skipped = 0
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = row.get("prompt")
                error = ValueError(f"{path}:{i}: expected a task_id and conversational DPO pair")
                if not isinstance(row.get("task_id"), str) or not row["task_id"] or not prompt or not isinstance(prompt, list):
                    raise error
                if any(not isinstance(m, dict) or m.get("role") not in
                       ("system", "developer", "user", "tool", "assistant") for m in prompt):
                    raise error
                users = [m.get("content") for m in prompt if m.get("role") == "user"]
                if not users or not all(isinstance(u, str) and u.strip() for u in users):
                    raise error
                prefix = [dict(m, train=False) for m in prompt]
                pair = []
                for key in ("chosen", "rejected"):
                    side = row.get(key)
                    if (not isinstance(side, list) or not side or
                            any(not isinstance(m, dict) or m.get("role") not in ("assistant", "tool", "user")
                                for m in side) or side[0]["role"] != "assistant" or
                            not any(m["role"] == "assistant" and m.get("train", True) and
                                    (m.get("content") or m.get("tool_calls") or m.get("reasoning_content"))
                                    for m in side)):
                        raise error
                    ids, mask = encode_ink_trajectory(tokenizer, sp, prefix + side, row.get("tools"), effort)
                    if not any(mask[1:]):
                        raise error
                    # No loss after the last assistant token (often a long tool observation).
                    end = len(mask) - mask[::-1].index(1)
                    pair.append((ids[:end], mask[:end]))
                if pair[0] == pair[1] or any(len(ids) > limit for ids, _ in pair):
                    skipped += 1
                    continue
                pairs.append(pair)
                tasks.add(row["task_id"])
                prompts.add(hashlib.sha256(users[0].strip().encode()).hexdigest())
    print(f"[dpo] {len(pairs)} pairs, {skipped} identical or over length limit", flush=True)
    return pairs, sorted(tasks), sorted(prompts)


def dpo_loss_and_scale(chosen_nll, rejected_nll, reference_gap, beta):
    """Return softplus(-margin) and its derivative w.r.t. chosen NLL."""
    margin = beta * (rejected_nll - chosen_nll - reference_gap)
    if not math.isfinite(margin):
        raise ValueError("Non-finite DPO margin")
    z = math.exp(-abs(margin))
    return max(0., -margin) + math.log1p(z), beta * (z if margin >= 0 else 1.) / (1. + z)


def read_gguf_lora_weights(gguf_path: Path) -> dict[str, tuple[tuple[int, ...], Any]]:
    """Read F16/F32 LoRA tensors from an existing `ink` GGUF adapter for warm-start."""
    import numpy as np

    with open(gguf_path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
        assert magic == 0x46554747, f"Not a GGUF file: {gguf_path}"

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")

        def skip_val(vt):
            if vt in (0, 1, 7):
                f.seek(1, 1)
            elif vt in (2, 3):
                f.seek(2, 1)
            elif vt in (4, 5, 6):
                f.seek(4, 1)
            elif vt in (10, 11, 12):
                f.seek(8, 1)
            elif vt == 8:
                read_str()
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip_val(et)
            else:
                raise ValueError(f"Unsupported GGUF kv type {vt}")

        for _ in range(n_kv):
            _ = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            skip_val(vt)

        infos = []
        for _ in range(n_tensors):
            name = read_str()
            ndim = struct.unpack("<I", f.read(4))[0]
            ne = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
            gtype, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, ne, gtype, off))

        pos = f.tell()
        data_start = (pos + 31) & ~31
        out = {}
        for name, ne, gtype, off in infos:
            f.seek(data_start + off)
            count = 1
            for d in ne:
                count *= d
            # GGUF ne = (cols, rows) -> row-major shape = (rows, cols)
            shape = tuple(reversed(ne))
            if gtype == 1:  # F16
                arr = np.frombuffer(f.read(count * 2), dtype=np.float16).reshape(shape).copy()
            elif gtype == 0:  # F32
                arr = np.frombuffer(f.read(count * 4), dtype=np.float32).reshape(shape).copy()
            else:
                continue
            out[name] = (shape, arr)
    return out


def export_lora_adapters(
    model,
    *,
    rank: int,
    alpha: float,
    out_gguf: Path,
    peft_dir: Optional[Path] = None,
) -> int:
    """Export trained MLX SlicedLoRA weights to native `ink` GGUF and optional HF PEFT dir."""
    import numpy as np

    ink_to_hf = {
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_rel": "self_attn.rel_proj",
        "attn_gate": "self_attn.gate_proj",
        "attn_output": "self_attn.o_proj",
    }

    gguf_tensors = []
    peft_tensors: dict[str, Any] = {}

    for layer_idx, layer in enumerate(model.layers):
        attn = layer.attn
        wrappers = [attn.in_proj, attn.o_proj] if attn.sliding else [attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj]
        for w in wrappers:
            if not hasattr(w, "slice_specs"):
                continue
            for name, _, _ in w.slice_specs:
                a_mx = getattr(w, f"{name}_a")
                b_mx = getattr(w, f"{name}_b")
                a_np = np.array(a_mx.astype(a_mx.dtype).tolist(), dtype=np.float16) if str(a_mx.dtype) == "mlx.core.bfloat16" else np.array(a_mx, dtype=np.float16)
                b_np = np.array(b_mx.astype(b_mx.dtype).tolist(), dtype=np.float16) if str(b_mx.dtype) == "mlx.core.bfloat16" else np.array(b_mx, dtype=np.float16)
                # GGUF ne = (cols, rows) for 2D row-major (rows, cols)
                gguf_tensors.append((f"blk.{layer_idx}.{name}.weight.lora_a", (a_np.shape[1], a_np.shape[0]), GGUF_TYPE_F16, a_np.tobytes()))
                gguf_tensors.append((f"blk.{layer_idx}.{name}.weight.lora_b", (b_np.shape[1], b_np.shape[0]), GGUF_TYPE_F16, b_np.tobytes()))
                if peft_dir is not None and name in ink_to_hf:
                    hf_sub = ink_to_hf[name]
                    peft_tensors[f"base_model.model.model.layers.{layer_idx}.{hf_sub}.lora_A.weight"] = a_np
                    peft_tensors[f"base_model.model.model.layers.{layer_idx}.{hf_sub}.lora_B.weight"] = b_np

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    kvs = [
        ("general.type", GGUF_KV_STRING, "adapter"),
        ("general.architecture", GGUF_KV_STRING, "inkling2_loop"),
        ("adapter.type", GGUF_KV_STRING, "lora"),
        ("adapter.lora.alpha", GGUF_KV_FLOAT32, float(alpha)),
    ]
    write_gguf(out_gguf, kvs, gguf_tensors)

    if peft_dir is not None and peft_tensors:
        import mlx.core as mx

        peft_dir.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(peft_dir / "adapter_model.safetensors"), {k: mx.array(v) for k, v in peft_tensors.items()})
        cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": rank,
            "lora_alpha": alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "rel_proj", "gate_proj"],
        }
        (peft_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    return len(gguf_tensors)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Native Apple Silicon MLX QLoRA trainer for Inkling 2 Mini -> ink GGUF")
    ap.add_argument("--data", nargs="+", type=Path, required=True, help="SFT/GRPO or conversational DPO JSONL files")
    ap.add_argument("--out", type=Path, required=True, help="Output native `ink` GGUF LoRA path")
    ap.add_argument("--peft-out", type=Path, default=None, help="Optional HF PEFT adapter output directory")
    ap.add_argument("--mlx-model", type=Path, default=default_mlx_model_dir(), help="Local MLX Inkling-2-Mini dir")
    ap.add_argument("--neo-gguf", type=Path, help="Train against a full Neo GGUF plus its X100/X125 .inkx. "
                    "--mlx-model supplies only config.json and tokenizer.json in this mode.")
    ap.add_argument("--init-lora", type=Path, default=None, help="Optional existing ink .gguf LoRA to warm-start from")
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank (default: 16)")
    ap.add_argument("--alpha", type=float, default=32.0, help="LoRA alpha (default: 32.0)")
    ap.add_argument("--steps", type=int, default=40, help="Optimizer update steps (default: 40)")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation micro-batches (default: 4)")
    ap.add_argument("--lr", type=float, default=5e-5, help="Peak learning rate (default: 5e-5)")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--max-seq-len", type=int, default=2048, help="Max token length per training window (default: 2048)")
    ap.add_argument("--reasoning-effort", default="low", help="Reasoning effort matching eval server")
    ap.add_argument("--no-checkpoint", action="store_true", help="Disable gradient checkpointing")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed")
    ap.add_argument("--objective", choices=["sft", "dpo"], default="sft")
    ap.add_argument("--beta", type=float, default=0.1, help="Positive DPO inverse temperature")
    args = ap.parse_args(argv)
    dpo = args.objective == "dpo"
    if not math.isfinite(args.beta) or args.beta <= 0 or min(args.steps, args.grad_accum, args.max_seq_len) <= 0:
        ap.error("Use positive beta, steps, accumulation and sequence length")

    # Import MLX + oMLX Inkling 2 patch
    import omlx.patches.inkling2 as i2
    i2.apply_inkling2_patch()
    from omlx.patches.inkling2 import kernels as ik
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    import mlx_lm

    mx.random.seed(args.seed)
    random.seed(args.seed)

    # Pure-MLX differentiable kernel drop-ins for GPU backward pass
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

    t_load = time.monotonic()
    if args.neo_gguf:
        from neo_weights import load
        model, tokenizer, training_base = load(args.neo_gguf, args.mlx_model)
    else:
        model, tokenizer = mlx_lm.load(str(args.mlx_model))
        training_base = dict(model=str(args.mlx_model))
    print(f"[train] loaded {training_base['model']} in {time.monotonic() - t_load:.2f}s", flush=True)

    sp = resolve_special_ids(tokenizer)

    def nll(m, toks_arr, mask_arr):
        logits = m(toks_arr[:, :-1])
        ce = nn.losses.cross_entropy(logits.astype(mx.float32), toks_arr[:, 1:], reduction="none")
        return mx.sum(ce * mask_arr[:, 1:])

    def arrays(side):
        ids, mask = side
        return mx.array([ids], dtype=mx.int32), mx.array([mask], dtype=mx.float32)

    if dpo:
        examples, task_ids, prompts = load_preferences(args.data, tokenizer, sp, args.max_seq_len, args.reasoning_effort)
        if not examples:
            ap.error("No usable preference pairs. Check --max-seq-len")
        # Materialize fixed base log-probability gaps before installing any adapters.
        # If the run is shorter than one epoch, cache just the sampled pairs.
        order = list(range(len(examples)))
        random.shuffle(order)
        selected = order[:args.steps * args.grad_accum]
        reference = {}
        for position, index in enumerate(selected, 1):
            chosen, rejected = examples[index]
            pos = float(nll(model, *arrays(chosen)))
            neg = float(nll(model, *arrays(rejected)))
            reference[index] = neg - pos
            if position == 1 or position % 10 == 0 or position == len(selected):
                print(f"[dpo] reference {position}/{len(selected)}", flush=True)
        mx.clear_cache()
    else:
        examples = load_training_examples(args.data, tokenizer, sp, args.max_seq_len, args.reasoning_effort)
        if not examples:
            print("[train] ERROR: 0 trainable examples produced from input datasets.", file=sys.stderr)
            return 1
        avg_len = sum(len(t) for t, _, _ in examples) / len(examples)
        avg_asst = sum(sum(m) for _, m, _ in examples) / len(examples)
        print(
            f"[train] prepared {len(examples)} window(s) (avg_len={avg_len:.0f} tok, avg_asst={avg_asst:.0f} tok)",
            flush=True,
        )

    class SlicedLoRA(nn.Module):
        def __init__(self, base, in_dim: int, slice_specs: list[tuple[str, int, int]], r: int, alpha: float):
            super().__init__()
            self.base = base
            self.scale = alpha / r
            self.slice_specs = slice_specs
            for name, s0, s1 in slice_specs:
                out_dim = s1 - s0
                setattr(self, f"{name}_a", mx.random.normal((r, in_dim), dtype=mx.bfloat16) * (1.0 / math.sqrt(in_dim)))
                setattr(self, f"{name}_b", mx.zeros((out_dim, r), dtype=mx.bfloat16))

        def __call__(self, x):
            y = self.base(x)
            xb = x.astype(mx.bfloat16)
            parts = []
            cursor = 0
            out_total = y.shape[-1]
            for name, s0, s1 in self.slice_specs:
                if s0 > cursor:
                    parts.append(y[..., cursor:s0])
                a = getattr(self, f"{name}_a")
                b = getattr(self, f"{name}_b")
                delta = ((xb @ a.T) @ b.T).astype(y.dtype) * self.scale
                parts.append(y[..., s0:s1] + delta)
                cursor = s1
            if cursor < out_total:
                parts.append(y[..., cursor:out_total])
            return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)

    model.freeze()
    h = model.args.text.hidden_size
    init_weights = read_gguf_lora_weights(args.init_lora) if (args.init_lora and args.init_lora.exists()) else {}
    if init_weights:
        print(f"[train] warm-starting from {args.init_lora} ({len(init_weights)} tensors)", flush=True)

    for idx, layer in enumerate(model.layers):
        attn = layer.attn
        dq = attn.n_heads * attn.head_dim
        dkv = attn.dkv
        dr = attn.n_heads * attn.d_rel
        if attn.sliding:
            specs = [
                ("attn_q", 0, dq),
                ("attn_k", dq, dq + dkv),
                ("attn_v", dq + dkv, dq + 2 * dkv),
                ("attn_rel", dq + 2 * dkv, dq + 2 * dkv + dr),
                ("attn_gate", dq + 2 * dkv + dr, dq + 2 * dkv + dr + dq),
            ]
            attn.in_proj = SlicedLoRA(attn.in_proj, h, specs, r=args.rank, alpha=args.alpha)
            wrappers = [attn.in_proj]
        else:
            q_specs = [
                ("attn_q", 0, dq),
                ("attn_rel", dq, dq + dr),
                ("attn_gate", dq + dr, dq + dr + dq),
            ]
            attn.q_proj = SlicedLoRA(attn.q_proj, h, q_specs, r=args.rank, alpha=args.alpha)
            attn.k_proj = SlicedLoRA(attn.k_proj, h, [("attn_k", 0, dkv)], r=args.rank, alpha=args.alpha)
            attn.v_proj = SlicedLoRA(attn.v_proj, h, [("attn_v", 0, dkv)], r=args.rank, alpha=args.alpha)
            wrappers = [attn.q_proj, attn.k_proj, attn.v_proj]
        attn.o_proj = SlicedLoRA(attn.o_proj, dq, [("attn_output", 0, h)], r=args.rank, alpha=args.alpha)
        wrappers.append(attn.o_proj)

        # Load warm-start weights if matching rank & shape
        if init_weights:
            for w in wrappers:
                for name, _, _ in w.slice_specs:
                    ka = f"blk.{idx}.{name}.weight.lora_a"
                    kb = f"blk.{idx}.{name}.weight.lora_b"
                    if ka in init_weights and kb in init_weights:
                        sa, arr_a = init_weights[ka]
                        sb, arr_b = init_weights[kb]
                        if sa == getattr(w, f"{name}_a").shape and sb == getattr(w, f"{name}_b").shape:
                            setattr(w, f"{name}_a", mx.array(arr_a).astype(mx.bfloat16))
                            setattr(w, f"{name}_b", mx.array(arr_b).astype(mx.bfloat16))

    # Bypass pre-compiled closures (which capture un-wrapped modules) and enable gradient
    # checkpointing on each layer's MoE MLP + attention pass to keep 2K–8K seq memory low.
    for layer in model.layers:
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post
    if not args.no_checkpoint:
        class CheckpointMLP(nn.Module):
            # Python resolves special methods on the class. Assigning __call__
            # on the individual module would silently retain all expert activations.
            def __init__(self, frozen):
                super().__init__()
                self.frozen = frozen
                self.forward = mx.checkpoint(frozen.__call__)

            def __call__(self, x):
                return self.forward(x)

        for layer in model.layers:
            orig_attend = layer.attn.attend

            def _make_ckpt_attend(fn):
                ckpt_fn = mx.checkpoint(lambda q, k, v, rel, sink: fn(q, k, v, rel, sink, None))

                def _wrapped(q, k, v, rel, sink, kv=None):
                    if kv is None:
                        return ckpt_fn(q, k, v, rel, sink)
                    return fn(q, k, v, rel, sink, kv)

                return _wrapped

            layer.mlp = CheckpointMLP(layer.mlp)
            layer.attn.attend = _make_ckpt_attend(orig_attend)

    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"[train] trainable params: {n_train:,} (r={args.rank}, alpha={args.alpha:g}, ckpt={not args.no_checkpoint})", flush=True)

    warmup = max(2, args.steps // 10)

    def lr_for_step(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

    def loss_fn(m, toks_arr, mask_arr, weight_scalar):
        return nll(m, toks_arr, mask_arr) * weight_scalar / mx.maximum(mx.sum(mask_arr[:, 1:]), 1.)

    value_and_grad = nn.value_and_grad(model, nll if dpo else loss_fn)

    def preference_step(index):
        chosen, rejected = examples[index]
        pos, gp = value_and_grad(model, *arrays(chosen))
        mx.eval(pos, gp)
        neg, gn = value_and_grad(model, *arrays(rejected))
        mx.eval(neg, gn)
        # Chain rule on separate forward/backward passes bounds peak activation memory.
        loss, scale = dpo_loss_and_scale(float(pos), float(neg), reference[index], args.beta)
        grads = tree_map(lambda a, b: (a - b) * scale, gp, gn)
        mx.eval(grads)
        return loss, grads, len(chosen[0]) + len(rejected[0])

    t_train = time.monotonic()
    if not dpo:
        order = list(range(len(examples)))
        random.shuffle(order)
    cursor = 0

    for step in range(args.steps):
        optimizer.learning_rate = lr_for_step(step)
        acc_grads = None
        step_loss = 0.0
        step_toks = 0

        for _ in range(args.grad_accum):
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0
            index = order[cursor]
            cursor += 1
            if dpo:
                loss, grads, count = preference_step(index)
            else:
                ids, mask, weight = examples[index]
                loss, grads = value_and_grad(model, *arrays((ids, mask)), mx.array(weight, dtype=mx.float32))
                mx.eval(loss, grads)
                count = len(ids)
            step_loss += float(loss)
            step_toks += count
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                mx.eval(acc_grads)

        scale_inv = 1.0 / args.grad_accum
        acc_grads = tree_map(lambda g: g * scale_inv, acc_grads)
        # Global gradient norm clipping (1.0)
        sq_norm = sum(float(mx.sum(g.astype(mx.float32) ** 2)) for _, g in tree_flatten(acc_grads))
        if not math.isfinite(sq_norm):
            raise ValueError("Non-finite gradient norm")
        gnorm = math.sqrt(max(0.0, sq_norm))
        if gnorm > 1.0:
            clip = 1.0 / (gnorm + 1e-6)
            acc_grads = tree_map(lambda g: g * clip, acc_grads)

        optimizer.update(model, acc_grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        mx.clear_cache()

        avg_loss = step_loss / args.grad_accum
        if step == 0 or (step + 1) % max(1, min(5, args.steps // 4)) == 0 or step == args.steps - 1:
            print(
                f"  step {step + 1:3d}/{args.steps} | loss={avg_loss:.4f} | gnorm={gnorm:.2f} | "
                f"lr={lr_for_step(step):.2e} | toks={step_toks} | peak_mem={mx.get_peak_memory()/1e9:.1f}GB",
                flush=True,
            )

    n_written = export_lora_adapters(
        model,
        rank=args.rank,
        alpha=args.alpha,
        out_gguf=args.out,
        peft_dir=args.peft_out,
    )
    if dpo:
        metadata = dict(training_base=training_base, task_ids=task_ids, prompt_hashes=prompts, beta=args.beta, pairs=len(examples),
                        steps=args.steps, effort=args.reasoning_effort, init_lora=str(args.init_lora or ""),
                        sha256=hashlib.sha256(args.out.read_bytes()).hexdigest())
        Path(str(args.out) + ".dpo.json").write_text(json.dumps(metadata, indent=2) + "\n")
    dt_total = time.monotonic() - t_train
    print(
        f"[train] DONE in {dt_total:.1f}s -> wrote {n_written} tensors ({args.out.stat().st_size / 1e6:.1f} MB) to {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
