"""Frozen TQ Glimmer block distillation on assistant prediction positions."""
from pathlib import Path

import mlx.core as mx
import numpy as np


def windows(path, split, count, length=128):
    """Sample one assistant span per task, rotating families before variants."""
    with np.load(Path(path) / (split + ".npz")) as data:
        ids, mask, offsets, tasks = (data[k] for k in ("ids", "mask", "offsets", "tasks"))
        families = data["families"] if "families" in data else [t.split("_", 1)[1] for t in tasks]
    rng = np.random.default_rng(719)
    groups = {}
    for i in rng.permutation(len(tasks)):
        groups.setdefault(families[i], []).append(i)
    rows, masks, names = [], [], []
    while len(rows) < count:
        if not any(groups.values()):
            raise ValueError("Insufficient distinct traces for requested count")
        for group in groups.values():
            if not group or len(rows) == count:
                continue
            i = group.pop()
            lo, hi = offsets[i:i+2]
            if hi-lo < length:
                continue
            positions = np.flatnonzero(mask[lo:hi])
            center = lo + rng.choice(positions)
            start = int(np.clip(center - length*2//3, lo, hi-length))
            rows.append(ids[start:start+length])
            masks.append(mask[start+1:start+length])
            names.append(str(tasks[i]))
    return mx.array(np.stack(rows)), mx.array(np.stack(masks)), names


def branch(layer, x, mask):
    att = layer.post_attention_layernorm(layer.self_attn(layer.input_layernorm(x), mask=mask))
    ff = layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(x+att)))
    return att, ff


def match(student, target, weights, strength):
    """Regularized per-channel least squares with a prior on the identity."""
    s, t = student.astype(mx.float32), target.astype(mx.float32)
    energy = mx.sum(weights*s*s, axis=(0, 1))
    cross = mx.sum(weights*s*t, axis=(0, 1))
    prior = strength * energy + 1e-6
    return mx.clip((cross+prior)/(energy+prior), .75, 1.25)


def fit(layer, x, targets, mask, selected, strength):
    # Centered RMSNorm multiplies by 1 + weight. Fold learned gains into
    # the existing parameter without changing the trellis codes.
    weights = mx.pad(selected.astype(mx.float32), [(0, 0), (0, 1)])[..., None]
    def adjust(norm, pred, target):
        gain = match(pred, target, weights, strength)
        norm.weight = ((1 + norm.weight.astype(mx.float32))*gain-1).astype(norm.weight.dtype)
        mx.eval(norm.weight)

    att = layer.self_attn(layer.input_layernorm(x), mask=mask)
    adjust(layer.post_attention_layernorm, layer.post_attention_layernorm(att), targets[0])
    y = x + layer.post_attention_layernorm(att)
    ff = layer.mlp(layer.pre_feedforward_layernorm(y))
    adjust(layer.post_feedforward_layernorm, layer.post_feedforward_layernorm(ff), targets[1])


def score(a, states, norm, head, selected):
    """Exact full-vocabulary next-token KL in bounded chunks."""
    indices = mx.array(np.flatnonzero(np.array(selected)).astype(np.int32))
    if indices.size == 0:
        raise ValueError("No assistant predictions")
    totals = {k: [0., 0.] for k in states if k != "teacher"}
    for start in range(0, len(indices), 32):
        def logp(x):
            h = x[:, :-1].reshape(-1, a.hidden_size)[indices[start:start+32]]
            h = mx.fast.rms_norm(h, norm, a.rms_norm_eps)
            cap = a.final_logit_softcapping
            z = (h @ head.T).astype(mx.float32)*a.output_multiplier
            z = cap*mx.tanh(z/cap)
            return z-mx.logsumexp(z, axis=-1, keepdims=True)
        teacher = logp(states["teacher"])
        for key, total in totals.items():
            student = logp(states[key])
            total[0] += mx.sum(mx.exp(teacher)*(teacher-student)).item()
            total[1] += mx.sum(mx.argmax(teacher, -1) == mx.argmax(student, -1)).item()
    return {key: dict(kl=k/len(indices), agreement=n/len(indices), positions=len(indices))
            for key, (k, n) in totals.items()}


class Pilot:
    def __init__(self, path, embed, count, report):
        train, self.selected, names = windows(path, "train", count)
        dev, self.dev_mask, held = windows(path, "dev", 8)
        def families(split):
            with np.load(Path(path) / (split + ".npz")) as data:
                if "families" in data:
                    return set(data["families"])
                return {t.split("_", 1)[1] for t in data["tasks"]}
        if families("train") & families("dev"):
            raise ValueError("Family leakage")
        self.dev_names = held
        self.report = report
        report["distill"] = dict(train=names, dev=held, positions=int(mx.sum(self.selected).item()))
        self.train = embed[train]
        self.dev = dict.fromkeys(("teacher", "baseline", "distilled"), embed[dev])
        mx.eval(self.train, self.dev)
        self.params = {}

    def teacher(self, layer, a, mask, i):
        if i == 0:
            self.train = mx.fast.rms_norm(self.train, None, a.rms_norm_eps)
            self.dev = {k: mx.fast.rms_norm(v, None, a.rms_norm_eps) for k, v in self.dev.items()}
        self.dev["teacher"] = layer(self.dev["teacher"], mask=mask)
        self.targets = branch(layer, self.train, mask)
        mx.eval(self.dev, self.targets)

    def student(self, layer, mask, i):
        self.dev["baseline"] = layer(self.dev["baseline"], mask=mask)
        mx.eval(self.dev["baseline"])
        fit(layer, self.train, self.targets, mask, self.selected, strength=2.)
        self.dev["distilled"] = layer(self.dev["distilled"], mask=mask)
        self.train = self.train + self.targets[0] + self.targets[1]
        mx.eval(self.train, self.dev)
        for name in ("post_attention_layernorm", "post_feedforward_layernorm"):
            self.params[f"model.layers.{i}.{name}.weight"] = getattr(layer, name).weight

    def finish(self, a, norm, head, out):
        for domain in ("code", "auto"):
            selected = mx.array([n.split("_")[1] == domain for n in self.dev_names])
            self.report["distill"][domain] = score(a, self.dev, norm, head, self.dev_mask & selected[:, None])
        mx.save_safetensors(str(out / "distilled_norms.safetensors"), self.params)
