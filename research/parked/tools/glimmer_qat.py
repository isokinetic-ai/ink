"""One-block Glimmer QAT. Embedded in colab_qat_glimmer.ipynb."""
import gc
import hashlib
import io
import zipfile
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from glimmer_colab import Block, norm

REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
GROUP = 64
PROJECTIONS = tuple("self_attn."+k+"_proj" for k in ("q","k","v","gate","o")) + (
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def windows(path, count, length, seed):
    """Select one contiguous window per trace, ending at or after an assistant token."""
    rng = np.random.default_rng(seed)
    with np.load(path, allow_pickle=False) as data:
        offsets, ids, mask = (data[k] for k in ("offsets", "ids", "mask"))
    rows, flags = [], []
    for j in rng.permutation(len(offsets)-1):
        a, b = map(int, offsets[j:j+2])
        if b-a < length:
            continue
        targets = np.flatnonzero(mask[a+1:b]) + a + 1
        if not len(targets):
            continue
        t = int(rng.choice(targets))
        start = int(rng.integers(max(a,t-length+1), min(b-length,t-1)+1))
        rows.append(ids[start:start+length])
        flags.append(mask[start:start+length])
        if len(rows) == count:
            return torch.from_numpy(np.stack(rows)).long(), torch.from_numpy(np.stack(flags)).bool()
    raise ValueError("Insufficient eligible traces")


def mixed_windows(archive, expected_sha, ntrain, ndev, length):
    """Read the fixed, stratified prefixes. Only smoke crops a shorter window."""
    payload = Path(archive).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError("Mixed archive checksum mismatch. Use the ZIP paired with this notebook.")
    result, seen = [], set()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        manifest = json.loads(z.read("manifest.json"))
        if manifest["revision"] != REVISION or manifest["version"] != 1:
            raise ValueError("Incompatible calibration archive")
        for split, count in (("train", ntrain), ("dev", ndev)):
            with np.load(io.BytesIO(z.read("data/"+split+".npz")), allow_pickle=False) as d:
                tasks = set(d["task"].tolist())
                if seen & tasks:
                    raise ValueError("Calibration task overlap")
                seen.update(tasks)
                ids, mask = d["ids"][:count], d["mask"][:count]
                if (len(ids) != count or ids.shape != mask.shape or length > ids.shape[1]
                        or not mask[:,1:].any(1).all()):
                    raise ValueError("Invalid window sizes or assistant targets")
                if length < ids.shape[1]:
                    # Choose the half with more supervised tokens for the smoke check.
                    start = np.where(mask[:,1:length].sum(1) >= mask[:,-length+1:].sum(1),
                                     0, ids.shape[1]-length)
                    cols = start[:,None] + np.arange(length)
                    ids, mask = (np.take_along_axis(x,cols,axis=1) for x in (ids,mask))
                names, counts = np.unique(d["source"][:count],return_counts=True)
                print(split,dict(zip(names.tolist(),counts.tolist())))
                result.extend((torch.from_numpy(ids).long(), torch.from_numpy(mask).bool()))
    return tuple(result)


class Source:
    """Resolve checkpoint shards on demand. No complete model in CPU or GPU RAM."""
    def __init__(self, resolve, device):
        self.resolve, self.device = resolve, device
        self.cfg = json.loads(resolve("config.json").read_text())["text_config"]
        self.index = json.loads(resolve("model.safetensors.index.json").read_text())["weight_map"]

    def get(self, key):
        with safe_open(self.resolve(self.index[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def teacher(self, i):
        prefix = f"model.language_model.layers.{i}."
        weights = {k[len(prefix):]: self.get(k).to(self.device)
                   for k in self.index if k.startswith(prefix)}
        if len(weights) != 12 or any(t.dtype != torch.bfloat16 for t in weights.values()):
            raise ValueError(f"Unexpected BF16 layer {i}")
        return Block(weights, self.cfg, i).eval()

    @torch.no_grad()
    def embed(self, ids):
        emb = self.get("model.language_model.embed_tokens.weight")
        return torch.cat([norm(F.embedding(x, emb).to(self.device),
                               self.cfg["rms_norm_eps"]).cpu() for x in ids.split(4)])


# %% Quantization
def grid(w):
    """MLX affine g64 initialization, signed scale anchored at the larger extreme."""
    x = w.reshape(-1, GROUP)
    lo, hi = torch.aminmax(x, dim=1)
    lo, hi = lo.float(), hi.float().clamp_min(0)
    side = lo.abs() > hi.abs()
    edge = torch.where(side, lo, hi)
    step = ((hi-lo)/3).clamp_min(1e-7)
    step = torch.where(side, step, -step)
    q0 = (edge/step).round()
    return torch.where(q0 == 0, step, edge/q0), torch.where(q0 == 0, 0., edge)


def codes(w, step, edge):
    x = (w.reshape(-1, GROUP) - edge[:, None]) / step[:, None]
    return x.round_().clamp_(0, 3).to(torch.uint8)


def decode(q, scale, bias):
    return (q.float() * scale.bfloat16().float()[:, None] +
            bias.bfloat16().float()[:, None]).bfloat16()


class FakeQ2(torch.autograd.Function):
    """Straight-through weight gradients and exact affine gradients for fixed codes."""
    @staticmethod
    def forward(ctx, w, step, edge, scale, bias):
        q = codes(w, step, edge)
        ctx.save_for_backward(q)
        return decode(q, scale, bias).view_as(w)

    @staticmethod
    def backward(ctx, dy):
        q, = ctx.saved_tensors
        g = dy.float().reshape(-1, GROUP)
        return g.view_as(dy), None, None, (g*q).sum(1), g.sum(1)


class QATBlock(Block):
    def __init__(self, teacher):
        norms = {k:v for k,v in teacher.named_buffers() if v.ndim == 1}
        super().__init__(norms, teacher.cfg, teacher.index)
        self.shadow, self.scales, self.biases = (nn.ParameterDict() for _ in range(3))
        for path in PROJECTIONS:
            name = path.replace(".", "_")
            w = getattr(teacher, name+"_weight").float()
            step, edge = grid(w)
            self.register_buffer(name+"_step", step)
            self.register_buffer(name+"_edge", edge)
            self.shadow[name] = nn.Parameter(w)
            self.scales[name] = nn.Parameter(step.clone())
            self.biases[name] = nn.Parameter(edge.clone())

    def linear(self, name, x):
        weight = FakeQ2.apply(self.shadow[name], getattr(self,name+"_step"),
            getattr(self,name+"_edge"), self.scales[name], self.biases[name])
        return F.linear(x, weight)

    @torch.no_grad()
    def export(self):
        tensors = {}
        for path in PROJECTIONS:
            name = path.replace(".", "_")
            w = self.shadow[name]
            q = codes(w, getattr(self,name+"_step"), getattr(self,name+"_edge"))
            # Four little-endian codes per byte. MLX views four bytes as one uint32.
            q = q.reshape(-1, 4)
            packed = q[:,0] | (q[:,1]<<2) | (q[:,2]<<4) | (q[:,3]<<6)
            tensors[path+".weight"] = packed.reshape(len(w),-1).cpu()
            for suffix, params in (("scales",self.scales), ("biases",self.biases)):
                tensors[path+"."+suffix] = params[name].reshape(len(w),-1).bfloat16().cpu()
        return tensors


def restore(teacher, packed):
    """Reconstruct the saved grid without re-estimating any quantizer parameters."""
    weights = {k:v for k,v in teacher.named_buffers() if v.ndim == 1}
    device = next(teacher.buffers()).device
    for path in PROJECTIONS:
        p, s, b = (packed[path+"."+k].to(device) for k in ("weight","scales","biases"))
        q = torch.stack([(p >> i) & 3 for i in (0,2,4,6)], -1).reshape(-1,GROUP)
        weights[path+".weight"] = decode(q,s.flatten(),b.flatten()).view(len(p),-1)
    return Block(weights,teacher.cfg,teacher.index).eval()


# %% Training
@torch.no_grad()
def propagate(block, inputs):
    device = next(block.buffers()).device
    return torch.cat([block(row.to(device)).cpu() for row in inputs.split(1)])


def relative_error(y, target, x):
    # Normalize by the reference residual, excluding the identity skip.
    return (y.float()-target.float()).square().mean() / (
        (target.float()-x.float()).square().mean().clamp_min(1e-10))


def fit_block(teacher, inputs, targets, settings):
    model = QATBlock(teacher)
    device = next(model.parameters()).device
    n = settings["train"]
    optimizer = torch.optim.AdamW([
        dict(params=model.shadow.parameters(), lr=settings["lr"]),
        dict(params=list(model.scales.parameters())+list(model.biases.parameters()),
             lr=settings["grid_lr"])], weight_decay=0., foreach=False)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(settings["seed"]+teacher.index))
    best, best_step = math.inf, 0
    for step in range(settings["steps"]+1):
        if step:
            j = int(order[(step-1)%n])
            x, target = inputs[j:j+1].to(device), targets[j:j+1].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = relative_error(model(x),target,x)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            del x, target, loss
        if step % settings["eval_every"] == 0 or step == settings["steps"]:
            optimizer.zero_grad(set_to_none=True)
            candidate = model.export()
            block = restore(teacher,candidate)
            pred = propagate(block,inputs[n:])
            score = relative_error(pred,targets[n:],inputs[n:]).item()
            if not math.isfinite(score):
                raise FloatingPointError("Non-finite dev loss")
            if step == 0:
                baseline = score
            if score < best:
                best, best_step, selected = score, step, candidate
            print(f"  step {step:3d}  dev residual NMSE {score:.6f}",flush=True)
            del candidate, block, pred
    return selected, dict(baseline=baseline,best=best,best_step=best_step)


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    os.replace(tmp,path)


def run_blocks(src, ids, settings, run, stop_after=None):
    run.mkdir(exist_ok=True,parents=True)
    config = run/"config.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError("Settings changed. Choose a new run name.")
    atomic_json(config,settings)
    n = settings["train"]
    h = src.embed(ids)
    raw = trained = h[n:]
    history = []
    for i in range(settings["layers"]):
        path = run/f"layer_{i:02d}.safetensors"
        print(f"Layer {i+1}/{settings['layers']}", "replay" if path.exists() else "train",flush=True)
        teacher = src.teacher(i)
        target = propagate(teacher,h)
        # Evaluate the untrained stack on its own evolving dev activations.
        initial = QATBlock(teacher).export()
        raw = propagate(restore(teacher,initial),raw)
        del initial
        if path.exists():
            with safe_open(path,framework="pt",device="cpu") as f:
                metadata = f.metadata()
            if json.loads(metadata["settings"]) != settings or int(metadata["layer"]) != i:
                raise ValueError(f"Wrong checkpoint {path}")
            packed = load_file(path,device="cpu")
            stats = json.loads(metadata["stats"])
        else:
            packed, stats = fit_block(teacher,h,target,settings)
            tmp = path.with_suffix(".partial")
            save_file(packed,tmp,metadata=dict(layer=str(i),settings=json.dumps(settings),
                                              stats=json.dumps(stats)))
            os.replace(tmp,path)
        trained = propagate(restore(teacher,packed),trained)
        h = target
        row = dict(layer=i, **stats)
        for name, state in (("raw",raw),("qat",trained)):
            row[name+"_cos"] = F.cosine_similarity(state.float(),h[n:].float(),dim=-1).mean().item()
        history.append(row)
        print(row,flush=True)
        atomic_json(run/"metrics.json",history)
        del teacher, packed, target
        gc.collect()
        if torch.cuda.is_available():
            print("Peak allocated GiB",round(torch.cuda.max_memory_allocated()/2**30,2))
        if i+1 == stop_after:
            break
    return history, (h[n:],raw,trained)


# %% Final evaluation
@torch.no_grad()
def final_scores(src, states, ids, mask):
    """Compare both full students to BF16 at the same next-token positions."""
    head = src.get("lm_head.weight").to(src.device)
    final = src.get("model.language_model.norm.weight").to(src.device)
    cfg = src.cfg
    labels = ids[:,1:][mask[:,1:]]
    hidden = [x[:,:-1][mask[:,1:]] for x in states]
    totals = {k:dict(ce=0.,agreement=0.,kl=0.) for k in ("teacher","raw","qat")}
    for start in range(0,len(labels),16):
        y = labels[start:start+16].to(src.device)
        for name, h in zip(totals,hidden):
            x = norm(h[start:start+16].to(src.device),cfg["rms_norm_eps"],final)
            cap = cfg["final_logit_softcapping"]
            logits = cap*torch.tanh(F.linear(x,head).float()*(cfg["output_multiplier"]/cap))
            lp = logits.log_softmax(-1)
            if name == "teacher":
                ref = lp
            totals[name]["ce"] += F.nll_loss(lp,y,reduction="sum").item()
            totals[name]["agreement"] += (lp.argmax(-1)==ref.argmax(-1)).sum().item()
            totals[name]["kl"] += (ref.exp()*(ref-lp)).sum().item()
    return dict(positions=len(labels),metrics={k:{m:v/len(labels) for m,v in row.items()}
                                              for k,row in totals.items()})
