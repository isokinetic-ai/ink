#!/usr/bin/env python3
"""How far outputs of `ink-tool eval --dump` are from a reference of u26_ref.py.

  compare_logits.py REF.npy FILE...      .f32 files are logits of the engine, .npy files other runs of the reference
"""
import sys,numpy as np
def load(p,n=None):
    if p.endswith('.npy'): return np.load(p)[:n].astype(np.float64)
    x=np.fromfile(p,'<f4').reshape(-1,201024)[:n].astype(np.float64); x-=x.max(1,keepdims=True); return x-np.log(np.exp(x).sum(1,keepdims=True))
r=load(sys.argv[1]); p=np.exp(r); z=np.where(p>0,r,0)
for f in sys.argv[2:]:
    x=load(f,len(r)); k=(p*(z-np.where(p>0,x,0))).sum(1); print(f"{f.split('/')[-1]:34s} KL mean {k.mean():.4f} median {np.median(k):.4f} worst {k.max():.3f}, other first choice {(x.argmax(1)!=r.argmax(1)).sum()} of {len(r)}")
