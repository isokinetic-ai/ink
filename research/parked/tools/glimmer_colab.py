"""PyTorch core embedded by make_glimmer_notebook.py. No MLX imports."""
import gc
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint


# %% Architecture
def unpack(bits, scales, lut):
    """Decode circular L9 3-bit transitions, then undo the normalized FWHT."""
    device = bits.device
    h = torch.ones(1, 1, device=device)
    for _ in range(7):
        h = torch.cat((torch.cat((h,h),1), torch.cat((h,-h),1)),0)
    h = h / math.sqrt(128)
    pos = 189 - 3*torch.arange(64, device=device)
    word, shift = pos//32, (pos%32).int()
    rows = []
    for b, s in zip(bits.split(256), scales.split(256)):
        # Arithmetic shifts on signed words require zero-filling the high bits.
        lo = (b[...,word].long() & 0xffffffff) >> shift
        hi = b[...,(word+1)%6] << ((32-shift)%32)
        idx = (lo | torch.where(shift>23, hi, 0)) & 511
        block = lut[idx.long()].flatten(-2) * s.float().unsqueeze(-1)
        rows.append((block @ h).flatten(1).bfloat16())
    return torch.cat(rows)


def norm(x, eps, scale=None):
    return F.rms_norm(x, (x.shape[-1],), scale, eps)


def rope(x, theta):
    d = x.shape[-1]
    inv = theta ** (-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
    phase = torch.arange(x.shape[-2],device=x.device)[:,None] * inv
    cos, sin = phase.cos(), phase.sin()
    a,b = x.float().chunk(2,-1)
    return torch.cat((a*cos-b*sin, b*cos+a*sin), -1).to(x.dtype)


class Block(nn.Module):
    """Frozen projections, centered RMS scales and optional output LoRAs."""
    def __init__(self, weights, cfg, index, rank=0):
        super().__init__()
        self.cfg, self.index = cfg, index
        for name, w in weights.items():
            self.register_buffer(name.replace(".","_"), w, persistent=False)
        self.adapters = nn.ParameterDict()
        if rank:
            for name in ("self_attn_o_proj", "mlp_down_proj"):
                w = getattr(self, name+"_weight")
                self.adapters[name+"_A"] = nn.Parameter(torch.randn(rank,w.size(1),device=w.device)/math.sqrt(w.size(1)))
                self.adapters[name+"_B"] = nn.Parameter(torch.zeros(w.size(0),rank,device=w.device))
            for name in ("post_attention_layernorm", "post_feedforward_layernorm"):
                self.adapters[name] = nn.Parameter(torch.zeros_like(getattr(self,name+"_weight"),dtype=torch.float32))

    def linear(self, name, x):
        y = F.linear(x, getattr(self, name+"_weight"))
        if name+"_A" in self.adapters:
            a, b = self.adapters[name+"_A"], self.adapters[name+"_B"]
            y = y + F.linear(F.linear(x,a.to(x.dtype)),b.to(x.dtype))
        return y

    def rms(self, name, x, post=False):
        weight = getattr(self,name+"_weight")
        if name in self.adapters:
            weight = weight.float() + self.adapters[name]
        scale = (1. + weight).to(x.dtype)
        return norm(x, self.cfg["post_norm_eps" if post else "rms_norm_eps"], scale)

    def forward(self, x):
        cfg, i = self.cfg, self.index
        b,t,_ = x.shape
        d = cfg["head_dim"]
        z = self.rms("input_layernorm",x)
        def proj(name):
            return self.linear("self_attn_"+name+"_proj", z).view(b,t,-1,d).transpose(1,2)
        q = norm(proj("q"),cfg["rms_norm_eps"]) * cfg["qk_scale_factor"]
        k = norm(proj("k"),cfg["rms_norm_eps"])
        v = proj("v")
        theta = cfg["layer_rope_theta"][i]
        if theta:
            q, k = rope(q,theta), rope(k,theta)
        # Each example starts at position zero. Inputs never exceed the local window.
        if t > cfg["sliding_window"]:
            raise ValueError("Sequence exceeds the supported local window")
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
        y = y.transpose(1,2).reshape(b,t,-1) * self.linear("self_attn_gate_proj",z).sigmoid()
        x = x + self.rms("post_attention_layernorm",self.linear("self_attn_o_proj",y),True)
        z = self.rms("pre_feedforward_layernorm",x)
        u = F.silu(self.linear("mlp_gate_proj",z)) * self.linear("mlp_up_proj",z)
        return x + self.rms("post_feedforward_layernorm",self.linear("mlp_down_proj",u),True)


class Weights:
    def __init__(self, root, student, device):
        self.root, self.student, self.device = Path(root), Path(student), device
        self.cfg = json.loads((self.root/"config.json").read_text())["text_config"]
        self.index = json.loads((self.root/"model.safetensors.index.json").read_text())["weight_map"]
        self.probe = load_file(str(self.student/"layer_00.safetensors"),device="cpu")

    def get(self, name):
        with safe_open(self.root/self.index[name],framework="pt",device="cpu") as f:
            return f.get_tensor(name).to(self.device)

    def teacher(self,i):
        prefix = f"model.language_model.layers.{i}."
        return Block({k[len(prefix):]:self.get(k) for k in self.index if k.startswith(prefix)},self.cfg,i)

    def compressed(self,i,rank):
        pack = load_file(str(self.student/f"layer_{i:02d}.safetensors"),device=str(self.device))
        lut = self.probe["lut"].to(self.device)
        weights = {k:v for k,v in pack.items() if k.endswith(".weight")}
        for k,bits in pack.items():
            if k.endswith(".bits"):
                key = k[:-5]
                weights[key+".weight"] = unpack(bits,pack[key+".scales"],lut)
        if len(weights)!=12:
            raise ValueError(f"Unexpected layer {i} tensor count")
        return Block(weights,self.cfg,i,rank)

    def shared(self, low_vram=False):
        self.logit_chunk = 32 if low_vram else 64
        name = "model.language_model.embed_tokens.weight"
        if low_vram:
            # Keep the original mmap on the host. Gather only the requested rows.
            with safe_open(self.root/self.index[name],framework="pt",device="cpu") as f:
                self.embedding = f.get_tensor(name)
        else:
            self.embedding = self.get(name)
        self.head = self.get("lm_head.weight")
        self.final = self.get("model.language_model.norm.weight")

    def embed(self, ids):
        rows = F.embedding(ids.to(self.embedding.device),self.embedding)
        return norm(rows.to(self.device),self.cfg["rms_norm_eps"])

    def logits(self, x):
        z = norm(x,self.cfg["rms_norm_eps"],self.final)
        cap = self.cfg["final_logit_softcapping"]
        return cap * torch.tanh(F.linear(z,self.head).float()*(self.cfg["output_multiplier"]/cap))

    @torch.no_grad()
    def check(self):
        x = self.embed(self.probe["probe.ids"].long().to(self.device))
        for key, layer in [("probe.teacher",self.teacher(0)),("probe.output",self.compressed(0,0))]:
            if key=="probe.output":
                torch.testing.assert_close(layer.self_attn_q_proj_weight[:2].cpu().float(),
                    self.probe["probe.q"].float(),atol=1e-4,rtol=.01)
            y = layer(x)
            cos = F.cosine_similarity(y.float(),self.probe[key].to(self.device).float(),dim=-1).mean().item()
            print(key, "MLX/PyTorch cosine",round(cos,6))
            if not cos>.995:
                raise RuntimeError("First-layer parity failed")


# %% Teacher cache
def atomic_save(data,path):
    tmp = path.with_suffix(".partial")
    torch.save(data,tmp)
    os.replace(tmp,path)


def read_split(path, limit, seed):
    with np.load(path,allow_pickle=False) as f:
        offsets, tokens, masks, families = (f[k] for k in ("offsets","ids","mask","families"))
    order = np.random.default_rng(seed).permutation(len(offsets)-1)
    if limit:
        order = order[:limit]
    rows = []
    for j in order:
        lo,hi = offsets[j:j+2]
        if not 2 <= hi-lo <= 2048 or not masks[lo+1:hi].any():
            raise ValueError(f"Invalid trace {j}")
        rows.append((torch.from_numpy(tokens[lo:hi].copy()).long(),torch.from_numpy(masks[lo:hi].copy()).bool()))
    return sorted(rows,key=lambda r:len(r[0])),set(families)


def batch(rows,device):
    ids = nn.utils.rnn.pad_sequence([r[0] for r in rows],batch_first=True).to(device)
    mask = nn.utils.rnn.pad_sequence([r[1] for r in rows],batch_first=True).to(device)
    return ids,mask[:,1:]


@torch.no_grad()
def label_shard(w,rows,k,teacher_batch):
    ids,mask = batch(rows,w.device)
    # One layer resident at a time. Reuse each transfer across the whole shard.
    # Avoid a second full shard and fp32 RMS intermediates during embedding.
    hidden = torch.empty((*ids.shape, w.embedding.shape[1]),device=w.device,dtype=w.embedding.dtype)
    for start in range(0,len(ids),teacher_batch):
        hidden[start:start+teacher_batch].copy_(w.embed(ids[start:start+teacher_batch]))
    for i in range(w.cfg["num_hidden_layers"]):
        layer = w.teacher(i)
        for x in hidden.split(teacher_batch):
            x.copy_(layer(x))
        del layer
    labels = []
    for h,m in zip(hidden,mask):
        values, indices = [],[]
        for part in h[:-1][m].split(getattr(w,"logit_chunk",64)):
            lp = w.logits(part).log_softmax(-1)
            top, which = lp.topk(k,dim=-1)
            values.append(top.cpu())
            indices.append(which.int().cpu())
        labels.append((torch.cat(indices), torch.cat(values)))
    return labels


def make_cache(w,rows,folder,k=32,shard=128,teacher_batch=2):
    folder.mkdir(parents=True,exist_ok=True)
    paths = []
    for start in range(0,len(rows),shard):
        path = folder/f"{start:06d}.pt"
        paths.append(path)
        if path.exists():
            continue
        part = rows[start:start+shard]
        labels = label_shard(w,part,k,teacher_batch)
        atomic_save([(x,m,i,p) for (x,m),(i,p) in zip(part,labels)],path)
        print(folder.name,min(start+shard,len(rows)),"/",len(rows),flush=True)
    return paths


# %% Optimization
def grouped_loss(logits, targets, indices, teacher_lp, ce_weight):
    """Exact KL on teacher top-k categories plus one bucket for the tail."""
    logp = logits.float().log_softmax(-1)
    chosen = logp.gather(1,indices.long())
    mass = teacher_lp.exp()
    rest = (1-mass.sum(-1)).clamp_min(0)
    other = (1-chosen.exp().sum(-1)).clamp_min(1e-8)
    kl = (mass*(teacher_lp-chosen)).sum(-1) + rest*(rest.clamp_min(1e-8).log()-other.log())
    ce = F.nll_loss(logp,targets,reduction="none")
    agree = (logits.argmax(-1)==indices[:,0]).float()
    total = (1-ce_weight)*kl + ce_weight*ce
    return torch.stack([total.sum(),kl.detach().sum(),ce.detach().sum(),agree.sum()])


def evaluate_row(w,layers,row,ce_weight,training):
    ids,mask,indices,teacher = [t.to(w.device) for t in row]
    h = w.embed(ids[None,:-1])
    for layer in layers:
        h = checkpoint(layer,h,use_reentrant=False,preserve_rng_state=False) if training else layer(h)
    h = h[0,mask[1:]]
    targets = ids[1:][mask[1:]]
    if len(h)!=len(indices) or not len(h):
        raise ValueError("Misaligned assistant labels")

    def score(x,y,i,p):
        return grouped_loss(w.logits(x),y,i,p,ce_weight)
    parts = []
    for args in zip(*(t.split(getattr(w,"logit_chunk",64)) for t in (h,targets,indices,teacher))):
        parts.append(checkpoint(score,*args,use_reentrant=False,preserve_rng_state=False)
                     if training else score(*args))
    return torch.stack(parts).sum(0),len(h)


def shard_rows(paths,seed=None):
    paths = list(paths)
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(paths)
    for path in paths:
        rows = torch.load(path,map_location="cpu",weights_only=True)
        if seed is not None:
            rng.shuffle(rows)
        yield from rows


def summarize(totals,n):
    values = (totals/n).tolist()
    if not all(math.isfinite(x) for x in values):
        raise FloatingPointError(values)
    return dict(zip(("loss","kl","ce","agreement"),values))


@torch.no_grad()
def evaluate(w,layers,paths,ce_weight):
    total,n = torch.zeros(4,device=w.device),0
    for row in shard_rows(paths):
        stats,count = evaluate_row(w,layers,row,ce_weight,False)
        total += stats
        n += count
    return summarize(total,n)


def train(w,layers,train_paths,dev_paths,run,settings,stop_after=None):
    """Resume only at completed optimizer steps. No dropout or random augmentation."""
    run.mkdir(exist_ok=True,parents=True)
    params = list(layers.parameters())
    optimizer = torch.optim.AdamW(params,lr=settings["lr"],weight_decay=.01)
    statefile = run/"latest.pt"
    start,step,best = 0,0,float("inf")
    cw = settings["ce_weight"]
    def save_best(score):
        tensors = {"layers."+k:v.detach().cpu().contiguous() for k,v in layers.named_parameters()}
        tmp = run/"best.partial"
        save_file(tensors,str(tmp),metadata={"settings":json.dumps(settings),"metrics":json.dumps(score)})
        os.replace(tmp,run/"best.safetensors")
    if statefile.exists():
        state = torch.load(statefile,map_location="cpu",weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Settings changed. Choose a fresh run directory.")
        layers.load_state_dict(state["trainable"],strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start,step,best = state["seen"], state["step"], state["best"]
        del state
        print("Resuming at",step,"after",start,"traces")
    else:
        initial = evaluate(w,layers,dev_paths,cw)
        print("Dev baseline",initial)
        best = initial["kl"]
        save_best(initial)
    def persist(seen):
        atomic_save(dict(settings=settings,trainable=layers.state_dict(),optimizer=optimizer.state_dict(),
                         step=step,seen=seen,best=best),statefile)
    seen = 0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(settings["epochs"]):
        accum, positions = 0,0
        totals = torch.zeros(4,device=w.device)
        for j,row in enumerate(shard_rows(train_paths,settings["seed"]+epoch)):
            seen += 1
            if seen <= start:
                continue
            stats,n = evaluate_row(w,layers,row,cw,True)
            stats[0].backward()
            totals += stats.detach()
            accum += 1
            positions += n
            last = j+1 == settings["train_size"]
            if accum < settings["accum"] and not last:
                continue
            for p in params:
                if p.grad is not None:
                    p.grad.div_(positions)
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step==1 or step%10==0 or last:
                print("Step",step,summarize(totals,positions),flush=True)
            accum,positions = 0,0
            totals.zero_()
            if step%settings["eval_every"]==0 or last or step==stop_after:
                score = evaluate(w,layers,dev_paths,cw)
                print("Dev",step,score,flush=True)
                if score["kl"] < best:
                    best = score["kl"]
                    save_best(score)
                with (run/"metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(step=step,epoch=epoch,**score))+"\n")
            if last or step%settings["save_every"]==0 or step%settings["eval_every"]==0 or step==stop_after:
                persist(seen)
            if step==stop_after:
                return best
    if seen != settings["epochs"]*settings["train_size"]:
        raise ValueError("Teacher cache does not match training set")
    return best
