#!/usr/bin/env python3
"""Quality of a 3.125 bpw trellis for the dense attention weights, against the 4.0 bpw Q3_1 the Neo uses now.

The trellis works on Hadamard-rotated blocks of 128, which spreads its error evenly over the inputs, so the scaled version
first multiplies each column by a factor fitted to activations from every eighth calibration text. Scoring uses other
calibration texts and the yardstick, with unquantized experts and top-4 routing. Needs training_data/track_b and about
50 GB of memory, and takes several minutes. Run from the repository root with the MLX Python.
"""
import sys,time,pathlib,numpy as np
sys.path.insert(0,'tools')
import mlx.core as mx, mlx.nn as nn, mlx_lm
import omlx.patches.inkling2 as i2
from prune_experts import default_mlx_model_dir,load_ragged_npz
from tq15_codec import fwht128_mx,fake_quant_affine_mx
import eval_sub2bit as E
# generic circular TCQ: V=2 weights per step, K bits per step, S state bits, table 2^(K+S) pairs (antipodal)
def encode(x,lut,K,S):   # x [B,64,2] unit variance
    B,T,_=x.shape; N=1<<S; M=1<<K; idx=np.arange(1<<(K+S))
    prev=idx>>K; new=idx&(N-1)              # window = state<<K | input ; next state = low S bits
    order=np.argsort(new,kind='stable'); pv=mx.array(prev[order].reshape(N,-1)); wi=mx.array(idx[order].reshape(N,-1))
    L=mx.array(lut)[wi]                     # [N,P,2]
    def run(cost,steps,xx):
        back=[]
        for t in steps:
            d=xx[:,t][:,None,None,:]-L[None]; c=cost[:,pv]+(d*d).sum(-1); b=mx.argmin(c,-1); cost=mx.min(c,-1); back.append(b)
        return cost,back
    def trace(cur,back):
        ws=[]
        for b in reversed(back):
            p=mx.take_along_axis(b,cur[:,None],1)[:,0]; ws.append(wi[cur,p]); cur=pv[cur,p]
        return cur,ws[::-1]
    c,b=run(mx.zeros((B,N)),[(48+i)%64 for i in range(32)],x); cur=mx.argmin(c,-1)
    cur,_=trace(cur,b[16:])
    c0=mx.where(mx.arange(N)[None]==cur[:,None],0.0,1e20); c,b=run(c0,range(64),x); _,ws=trace(cur,b)
    return mx.stack(ws,1)
def train(K,S,seed=0,it=30):
    r=np.random.default_rng(seed); n=1<<(K+S); half=n//2
    base=r.normal(size=(half,2)).astype(np.float32); lut=np.concatenate([base,-base])
    x=mx.array(r.normal(size=(6000,64,2)).astype(np.float32))
    for i in range(it):
        w=np.array(encode(x,lut,K,S)).ravel(); X=np.array(x).reshape(-1,2); sg=np.where(w>=half,-1,1)[:,None]; b=w%half
        s=np.zeros((half,2)); np.add.at(s,b,X*sg); cnt=np.bincount(b,minlength=half)[:,None]
        base=np.where(cnt>0,s/np.maximum(cnt,1),base).astype(np.float32); lut=np.concatenate([base,-base])
    w=encode(x,lut,K,S); e=mx.mean((x-mx.array(lut)[w])**2).item(); return lut,-10*np.log10(e)
def fq(W,lut,K,S):
    R=fwht128_mx(W).reshape(-1,64,2); sig=mx.sqrt(mx.mean(R*R,axis=(1,2),keepdims=True)); out=[]
    for i in range(0,R.shape[0],8192):
        r=R[i:i+8192]; q=mx.array(lut)[encode(r/sig[i:i+8192],lut,K,S)]; a=(r*q).sum((1,2),keepdims=True)/(q*q).sum((1,2),keepdims=True); o=q*a.astype(mx.float16).astype(mx.float32); mx.eval(o); out.append(o)
    return fwht128_mx(mx.concatenate(out).reshape(W.shape))
i2.apply_inkling2_patch(); D=pathlib.Path('training_data/track_b'); E.nn=nn
va,vd=load_ragged_npz(D/'val_yardstick.npz'); vt=dict(np.load(D/'val_teacher.npz')); ca,cd=load_ragged_npz(D/'calib_seqs.npz'); ct=dict(np.load(D/'calib_teacher_top64.npz')); co=ct['offsets']
m,_=mlx_lm.load(str(default_mlx_model_dir()))
for l in m.layers:
    l._pre_compiled,l._post_compiled=l._pre,l._post
    for a in('top_k','k','num_experts_per_tok'):
        if hasattr(l.mlp,a): setattr(l.mlp,a,4)
sets={'val':[],'held':[]}; c=0
for s in va: n=len(s)-1; sets['val'].append((s,vt['top_ids'][c:c+n],vt['top_logp'][c:c+n])); c+=n
for i in range(1,len(ca),6): sets['held'].append((ca[i],ct['top_ids'][co[i]:co[i+1]],ct['top_logp'][co[i]:co[i+1]]))
base={}
def ev(name):
    t=time.time(); o=[]
    for k,ss in sets.items():
        v=[];w=[]
        for s,ti,tl in ss:
            lg=m(mx.array(s[:-1][None]))[0].astype(mx.float32); lp=mx.take_along_axis(lg-mx.logsumexp(lg,-1,keepdims=True),mx.array(ti.astype(np.int32)),-1); tl=mx.array(tl.astype(np.float32))
            v.append((mx.exp(tl)*(tl-lp)).sum(-1).mean().item()); w.append(len(s)-1)
        v=np.array(v);w=np.array(w)/sum(w); x=f'{k} KL {(v*w).sum():.4f}'
        if name=='Q3_1': base[k]=v
        elif k in base: d=v-base[k]; x+=f' vs Q3_1 {(d*w).sum():+.4f}±{d.std()/len(d)**.5:.4f}'
        o.append(x)
    print(f'{name:16s} '+' | '.join(o)+f' ({time.time()-t:.0f}s)',flush=True)
names=lambda l:['in_proj','o_proj'] if l.attn.sliding else ['q_proj','k_proj','v_proj','o_proj']
src=[{a:E.dequant_linear_mx(getattr(l.attn,a)).astype(mx.float32) for a in names(l)} for l in m.layers]
class Tap(nn.Module):
    def __init__(s,f,w): super().__init__(); s.f=f; s._s=[mx.zeros(w),0]
    def __call__(s,x): s._s[0]=s._s[0]+(x.astype(mx.float32)**2).reshape(-1,x.shape[-1]).mean(0); s._s[1]+=1; return s.f(x)
taps=[]
for l,sd in zip(m.layers,src):
    r={}
    for a,W in sd.items(): r[a]=Tap(getattr(l.attn,a),W.shape[1]); setattr(l.attn,a,r[a])
    taps.append(r)
for i in range(0,len(ca),8): mx.eval(m(mx.array(ca[i][:-1][None])),[t._s[0] for r in taps for t in r.values()])
rms=[{a:mx.sqrt(t._s[0]/t._s[1]+1e-12) for a,t in r.items()} for r in taps]
r=np.array(rms[9][names(m.layers[9])[0]]); print('layer 9 input rms: median %.3f max %.3f'%(np.median(r),r.max()))
for l,t in zip(m.layers,taps):
    for a in t: setattr(l.attn,a,t[a].f)
luts={(6,4):train(6,4)[0]}
def scaled(W,x,K,St):
    s=mx.sqrt(x/mx.sqrt((W*W).mean(0)+1e-12)); s=s/mx.exp(mx.log(s).mean()); return fq(W*s,luts[K,St],K,St)/s
ev('orig dense')
for n,f in(('Q3_1',lambda W,x:fake_quant_affine_mx(W)),('T3',lambda W,x:fq(W,luts[6,4],6,4)),('T3 scaled',lambda W,x:scaled(W,x,6,4))):
    for l,sd,xs in zip(m.layers,src,rms):
        for a,W in sd.items():
            q=nn.Linear(W.shape[1],W.shape[0],bias=False); q.weight=f(W,xs[a]).astype(mx.bfloat16); mx.eval(q.weight); setattr(l.attn,a,q)
    ev(n)
