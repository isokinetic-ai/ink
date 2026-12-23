"""Replay clean conversations on the intact MLX model. Routes are replay estimates."""
import argparse
import json
from pathlib import Path

import numpy as np

from train_mlx_lora import default_mlx_model_dir, encode_ink_trajectory, resolve_special_ids


def annotate(ids, sp):
    """Phase and assistant turn for each serialized token, reset per task."""
    phase, turn = [], []
    current, number = "context", 1
    for i, token in enumerate(ids):
        if token == sp["model"]:
            following = ids[i+1]
            current = "reason" if following == sp["think"] else "answer" if following == sp["text"] else "action"
        elif token == sp["tool"]:
            current = "observation"
        elif token == sp["eos"]:
            current = "end"
        phase.append(current)
        turn.append(number - 1 if current == "observation" else 0 if current == "context" else number)
        if token == sp["eos"]:
            number += 1
        if token in (sp["end"], sp["eos"]):
            current = "context"
    return phase, turn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--model", type=Path, default=default_mlx_model_dir())
    p.add_argument("--tokens-only", action="store_true")
    args = p.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    sp = resolve_special_ids(tok)
    rows = list(map(json.loads, (args.folder/"clean.jsonl").read_text().splitlines()))
    ids, masks = zip(*(encode_ink_trajectory(tok, sp, r["messages"], r["tools"], "low") for r in rows))
    offsets = np.cumsum([0] + list(map(len, ids)), dtype=np.int64)
    phases, turns = zip(*(annotate(seq, sp) for seq in ids))
    data = dict(phase=np.concatenate(phases), turn=np.concatenate(turns).astype(np.int32),
                tokens=np.concatenate(ids).astype(np.int32), offsets=offsets,
                loss_mask=np.concatenate(masks).astype(np.uint8),
                tasks=[r["task_id"] for r in rows], domains=[r["domain"] for r in rows],
                languages=[r["language"] for r in rows],
                families=[r["family"] for r in rows], teachers=[r["teacher"] for r in rows],
                replay_model=str(args.model))
    print(len(rows), "sequences", offsets[-1], "tokens", int(data["loss_mask"].sum()), "targets", flush=True)
    np.savez(args.folder/"harness_seqs.npz", **data)
    if args.tokens_only:
        return

    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    import omlx.patches.inkling2 as i2

    i2.apply_inkling2_patch()
    model, _ = mlx_lm.load(str(args.model))
    schedule = model.args.text.layer_schedule()
    visits = []
    routes = []

    class Capture(nn.Module):
        def __init__(self, index, original):
            super().__init__()
            self.index = index
            self.original = original

        def __call__(self, x, inds, weights):
            visits.append(self.index)
            routes.append(mx.take_along_axis(inds, mx.argsort(-weights, axis=-1), axis=-1).astype(mx.uint8))
            return self.original(x, inds, weights)

    if model.args.text.n_routed_experts > 256:
        raise ValueError("Route storage uses uint8")
    for index, layer in enumerate(model.layers):
        layer._pre_compiled = layer._pre
        layer._post_compiled = layer._post
        layer.mlp.experts = Capture(index, layer.mlp.experts)
    all_routes = []
    for i, seq in enumerate(ids):
        visits.clear()
        routes.clear()
        logits = model(mx.array([seq], dtype=mx.int32))
        if visits != [layer for layer, visit in schedule]:
            raise ValueError("Capture order differs from the recurrent schedule")
        ranked = mx.stack(routes, axis=-2)
        mx.eval(logits, ranked)
        expected = (len(seq), len(schedule), model.args.text.num_experts_per_tok)
        if ranked.shape != expected:
            raise ValueError((ranked.shape, expected))
        all_routes.append(np.array(ranked))
        if i % 8 == 0:
            print(i+1, "of", len(ids), flush=True)
            mx.clear_cache()
    np.savez(args.folder/"routes.npz", **data, schedule=schedule, experts=np.concatenate(all_routes))


if __name__ == "__main__":
    main()
