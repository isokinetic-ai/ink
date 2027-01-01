"""Contrastive head steering at an unfinished reasoning phrase, never at tool selection."""
import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from head_probe import Engine, LAYERS, SHAPE, contexts
from train_mlx_lora import default_mlx_model_dir, encode_ink_trajectory, resolve_special_ids


def contrast(engine, tok, sp, training):
    pairs = []
    for row in map(json.loads, training.read_text().splitlines()):
        meta = row["metadata"]
        if meta["recovery"] or not meta["task_id"].startswith("code_"):
            continue
        messages = row["messages"]
        # Only use the history through the first successful read.
        end = next(i for i, m in enumerate(messages) if m["role"] == "tool")
        base = encode_ink_trajectory(tok, sp, messages[:end+1], row["tools"], "low")[0]
        samples = []
        for text in ("I already have the full contents. The exact change is clear. Let me",
                     "I still need to inspect the file and see its contents. Let me"):
            tokens = base + [sp["model"], sp["think"]] + tok.encode(text, add_special_tokens=False)
            engine.prefix(tokens[:-1])
            buf = engine.hook(capture=True)
            engine.step(tokens[-1])
            samples.append(buf.copy())
        pairs.append(samples[0] - samples[1])
    print("Training contrasts", len(pairs), flush=True)
    return np.mean(pairs, axis=0)


def choose(out, direction):
    def load(name):
        with np.load(out / (name+".npz")) as data:
            return data["shifts"], data["heads"]
    repeat, heads = load("code_defaults_repeat")
    first, _ = load("code_defaults_first")
    verify, _ = load("code_version_verify")
    # A negative ablation shift means removing this head favors " edit".
    # Estimate the aligned change from the contrast and penalize control shifts.
    alignment = (direction * heads).sum(-1) / ((heads*heads).sum(-1) + 1e-8)
    rank = np.argsort((repeat * alignment - .15*(abs(first)+abs(verify))).ravel())[::-1]
    selected = np.zeros_like(direction)
    report = []
    for flat in rank[:32]:
        v, h = map(int, np.unravel_index(flat, repeat.shape))
        selected[v, h] = direction[v, h]
        report.append(dict(visit=v, layer=LAYERS[v], head=h, repeat=repeat[v,h],
                           first=first[v,h], verify=verify[v,h]))
    (out/"selected.json").write_text(json.dumps(report, indent=2))
    return selected


def setup():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--training", type=Path, default=Path("eval_runs/neo_demos/train.jsonl"))
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(str(default_mlx_model_dir()), local_files_only=True)
    sp = resolve_special_ids(tok)
    return args, tok, sp, list(contexts(args.traces, tok, sp))


def calibrate(engine, tok, sp, records, args):
    out = args.out
    direction = contrast(engine, tok, sp, args.training)
    np.save(out/"direction.npy", direction)
    selected = choose(out, direction)
    np.save(out/"sparse.npy", selected)
    read, edit = [tok.encode(w, add_special_tokens=False)[0] for w in (" read", " edit")]
    stats = []
    for task, label, ids, stem in records:
        if (task, label) not in {("code_defaults", "repeat"), ("code_defaults", "first"),
                                ("code_version", "verify")}:
            continue
        prefix = ids + tok.encode(stem, add_special_tokens=False)
        engine.prefix(prefix[:-1])
        for name, vector in (("sparse", selected), ("direction", direction)):
            for strength in (0, 0.5, 1, 2, 3, 4):
                engine.hook(-2)[:] = strength * vector
                x = engine.step(prefix[-1], True)
                best = tok.decode([int(x.argmax())])
                margin = float(x[read]-x[edit])
                stats.append(dict(task=task, label=label, vector=name, strength=strength,
                                  margin=margin, top=best))
                print(label, name, strength, round(margin, 2), repr(best), flush=True)
    (out/"calibration.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    args, tok, sp, records = setup()
    engine = Engine()
    try:
        calibrate(engine, tok, sp, records, args)
    finally:
        engine.close()
