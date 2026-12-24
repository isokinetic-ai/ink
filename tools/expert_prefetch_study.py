#!/usr/bin/env python3
"""How well can we predict which experts the next tokens need, and how many cache misses would prefetching avoid?

  capture  replay tokenized rollouts (gen_dflash2_data.py's train.seqbin and val.seqbin) and save top-4 routes
  study    train small predictors on the training routes, then replay the validation routes through an LRU cache

Routes come from the unpruned MLX model with top-4 routing, not the TQ1_5 build. The replay assumes every drafted token
is right and prefetched experts arrive in time, so its savings are upper bounds. Needs the MLX Python described in
export_neo_gguf.py.
"""
import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))


def seqs(p):
    f=open(p,'rb').read(); n=struct.unpack_from('<I',f)[0]; o=4; r=[]
    for _ in range(n):
        L=struct.unpack_from('<I',f,o)[0]; r.append(np.frombuffer(f,np.int32,L,o+4)); o+=4+4*L
    return r


def capture(a):
    from expert_routing import Model
    m = Model(); mx = m.mx; a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / 'r4_meta.npz', visit=m.visit_layers)
    for name in ('val', 'train'):
        T, R, N = [], [], []
        for x in seqs(a.rollouts / f'{name}.seqbin')[:a.limit]:
            m.policy, m.log = {"top_k": 4}, []; mx.eval(m.model.model(mx.array(x[None])), *m.log)
            R.append(np.stack([np.array(r) for r in m.log], 1)); T.append(x); N.append(len(x)); m.log = None; mx.clear_cache()
        np.savez(a.out / f'r4_{name}.npz', tok=np.concatenate(T), ids=np.concatenate(R), n=np.array(N))
        print(name, len(N), 'sequences', sum(N), 'tokens', flush=True)


def study(a):
    import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
    from train_dflash2 import load_target_embd_and_lmhead
    np.random.seed(0); mx.random.seed(0)
    emb,_=load_target_embd_and_lmhead(str(a.model)); emb=emb.astype(mx.float32) if hasattr(emb,'astype') else mx.array(emb)
    vis=np.load(a.out/'r4_meta.npz')['visit']
    def load(n):
        d=np.load(a.out/f'r4_{n}.npz'); k=(vis[None,:,None]*128+d['ids'].astype(np.int32)); return d['tok'],k,np.concatenate([[0],np.cumsum(d['n'])])
    Tt,Kt,Ot=load('train'); Tv,Kv,Ov=load('val')
    E=3072; H=16
    def feats(T,K,O,t,s0,lag):
        # t row positions, history ends at t-lag (routes known), tokens known up to t
        tk=np.stack([T[np.maximum(t-j,s0)] for j in range(4)],1)
        h=np.zeros((len(t),E),np.float32)
        for i,(a,b0,l) in enumerate(zip(t,s0,lag)):
            lo,hi=max(b0,a-l-H),a-l
            if hi>lo: h[i]=np.bincount(K[lo:hi].ravel(),minlength=E)/(4*(hi-lo))
        return tk,h
    class Net(nn.Module):
        def __init__(s,hist,early,d=768):
            super().__init__(); s.p=[nn.Linear(2304,d,bias=False) for _ in range(4)]; s.hist,s.early=hist,early
            s.h=nn.Linear(E,d,bias=False); s.e=nn.Linear(E,d,bias=False); s.n=nn.RMSNorm(d); s.a=nn.Linear(d,d); s.o=nn.Linear(d,E); s.skip=nn.Linear(E,E,bias=False) if hist else None
        def __call__(s,tk,h,ea):
            x=sum(p(emb[tk[:,j]]) for j,p in enumerate(s.p))
            if s.hist: x=x+s.h(h*8)
            if s.early: x=x+s.e(ea)
            x=s.n(x); x=x+nn.gelu(s.a(x)); y=s.o(x); return y+s.skip(h) if s.hist else y
    def multi(K,t,vs=slice(None)):
        m=np.zeros((len(t),E),np.float32); m[np.arange(len(t))[:,None],K[t][:,vs].reshape(len(t),-1)]=1; return m
    starts=np.repeat(Ot[:-1],np.diff(Ot))
    def train(hist,early,bud):
        net=Net(hist,early); opt=optim.AdamW(learning_rate=1e-3,weight_decay=.01); t0=time.time(); n=0
        def loss(net,tk,h,ea,y): return nn.losses.binary_cross_entropy(net(tk,h,ea),y,with_logits=True,reduction='mean')*100
        vg=nn.value_and_grad(net,loss)
        while time.time()-t0<bud:
            opt.learning_rate=1e-3*max(.05,1-(time.time()-t0)/bud)
            t=np.random.randint(0,len(Tt),768); lag=np.random.randint(0,5,768); tk,h=feats(Tt,Kt,Ot,t,starts[t],lag)
            l,g=vg(net,mx.array(tk),mx.array(h),mx.array(multi(Kt,t,slice(0,6))),mx.array(multi(Kt,t))); opt.update(net,g); mx.eval(net.parameters(),opt.state,l); n+=1
        print(f'trained hist={hist} early={early} steps={n} loss={float(l):.3f}',flush=True); return net
    sv=np.repeat(Ov[:-1],np.diff(Ov))
    def score(net,W):
        # per pass: max over rows of P(use)
        t=np.concatenate([np.arange(a,b-W+1,W) for a,b in zip(Ov[:-1],Ov[1:])]); out=[]
        for i in range(0,len(t),256):
            q=t[i:i+256]; r=(q[:,None]+np.arange(W)).ravel(); tk,h=feats(Tv,Kv,Ov,r,sv[r],np.tile(np.arange(W),len(q)))
            p=mx.sigmoid(net(mx.array(tk),mx.array(h),mx.array(multi(Kv,r,slice(0,6))))).reshape(len(q),W,E); out.append(np.array((1-mx.prod(1-p,axis=1)).astype(mx.float32)))
        return t,np.concatenate(out)
    ord0=np.argsort(-np.bincount(Kt.ravel(),minlength=E))
    def sim(W,slots,t,P=None,B=0,th=0.,first=0):
        # LRU cache; before each pass load up to B uncached experts with P>th. first>0: prediction arrives after that visit
        last=np.full(E,-1e18); inn=np.zeros(E,bool); inn[ord0[:slots]]=1; last[ord0[:slots]]=-np.arange(slots); clk=1.
        miss=pre=waste=rs=0; 
        def put(e):
            nonlocal clk
            c=np.where(inn,last,np.inf); inn[int(c.argmin())]=False; inn[e]=True; last[e]=clk
        for i,a in enumerate(t):
            clk+=1; got=[]
            used=Kv[a:a+W]
            for v in range(48):
                if v==first and P is not None and B:
                    c=np.where(inn,0,P[i]); 
                    if first: c=c.copy()
                    cand=np.argpartition(-c,B)[:B]; got=[int(e) for e in cand if c[e]>th]
                    for e in got: put(e)
                m0=miss
                for e in np.unique(used[:,v]):
                    if not inn[e]: miss+=1; put(e)
                    last[e]=clk+v/100
                rs+=miss>m0
            pre+=len(got); u=set(np.unique(used[:,first:])); waste+=sum(e not in u for e in got)
        n=len(t); return miss/n,rs/n,pre/n,waste/n
    nets={'tokens':train(False,False,a.seconds),'tokens+history':train(True,False,a.seconds),'+layers 0-5':train(True,True,a.seconds)}
    sub=lambda t,W: t[:len(t)//(2 if W>1 else 4)]
    for W in (4,1):
        base=None
        for nm,net in nets.items():
            t,P=score(net,W); t=sub(t,W)
            if base is None: base=sim(W,a.slots,t); print(f'\nW={W} passes={len(t)} no prefetch: miss {base[0]:.1f} restarts {base[1]:.1f}',flush=True)
            f=6 if 'layers' in nm else 0
            for B,th in ((16,.5),(24,.3),(40,.15),(64,.08)):
                r=sim(W,a.slots,t,P,B,th,f); print(f'  {nm:16s} max {B:2d} p>{th}: left {r[0]:5.1f} ({100*(1-r[0]/base[0]):3.0f}% avoided) restarts {r[1]:4.1f} prefetched {r[2]:4.1f} wasted {r[3]:4.1f}',flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["capture", "study"])
    ap.add_argument("--rollouts", type=Path, default=ROOT / "training_data/neo_dflash2_v4_full_k4")
    ap.add_argument("--out", type=Path, default=ROOT / "training_data/expert_prefetch")
    ap.add_argument("--model", type=Path, default=ROOT / "models/Inkling-2-Mini-Full-TQ15-k4.gguf")
    ap.add_argument("--slots", type=int, default=1777, help="Cached experts, about 1777 in 3.3 GiB of TQ1_5")
    ap.add_argument("--seconds", type=float, default=60, help="Training time per predictor")
    ap.add_argument("--limit", type=int, help="Use only the first N sequences of each split")
    a = ap.parse_args()
    {"capture": capture, "study": study}[a.command](a)
