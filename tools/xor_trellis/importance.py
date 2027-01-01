"""How much each expert matters when all of them are squeezed together.

  importance.py FORMAT OUT.npz [WINDOWS] [LENGTH]     FORMAT: experts saved by quality.py --save, such as q10+c

Every expert gets a strength from 0 (FORMAT) to 1 (original). All of them move from 0 to 1 together, and the gradient of the KL divergence from the
original experts, averaged over the way (a point per window), splits the whole model's loss into one share per expert. The router is held to its original picks: a changed pick is a jump
that gradients miss, and with picks free the shares found only half the loss. Held picks explain about 80% of the loss at 1 bit, and the shares add up to that. So experts that do harm only
in combination are counted, which measuring one at a time missed: a mix chosen that way lost to plain 1-bit experts. Saved per window with its kind of text, so choices can be checked on windows they weren't made from.
Run from the repository root with the MLX Python.
"""
import sys,time,json,pathlib,numpy as np
sys.path[:0]=['tools','tools/xor_trellis']
import mlx.core as mx, mlx_lm, mlx.nn as nn
import omlx.patches.inkling2 as i2
from omlx.patches.inkling2 import kernels as ik
from omlx.patches.inkling2.model import _softcapped_swiglu
from prune_experts import default_mlx_model_dir,load_ragged_npz
fmt,out=sys.argv[1:3]; NW=int(sys.argv[3]) if len(sys.argv)>3 else 240; LEN=int(sys.argv[4]) if len(sys.argv)>4 else 384
TD=pathlib.Path('training_data'); X=pathlib.Path('eval_runs/xor_trellis')/f'experts_{fmt}'; t0=time.time(); say=lambda *a:print(f'[{time.time()-t0:5.0f}s]',*a,flush=True)
def mix(b,p,query,scale): s=mx.stack([*b,p],axis=-2); return mx.softmax((s@query.T)*scale,axis=-2,precise=True).swapaxes(-1,-2)@s
seen=[]; HELD=[]   # the original experts' picks, kept while measuring
def route(logits,bias,k,scale):
    s=mx.sigmoid(logits); i=mx.stop_gradient(HELD[len(seen)] if HELD else mx.argpartition(-(s+bias),kth=3,axis=-1)[...,:4]); w=mx.take_along_axis(s,i,axis=-1); seen.append(i); return i,w/(w.sum(-1,keepdims=True)+1e-20)*scale
i2.apply_inkling2_patch(); ik.attn_res_mix=mix; ik.route_topk=route; ik._use_flash=lambda *a,**k:False; mx.set_cache_limit(4<<30)
m,_=mlx_lm.load(str(default_mlx_model_dir())); m.freeze(); A=[None]   # the strengths; None: original experts
def outputs(e,x,ids,w13,w2):   # [N,k,H], one output per routed expert
    N,k=ids.shape; f=ids.flatten(); o=mx.stop_gradient(mx.argsort(f)); idx=f[o]; y=w13(x[o//k,None,:],idx,True); q=w13.post_scale(idx)
    if q is not None: y=y*q[:,None,None].astype(y.dtype)
    z=w2(_softcapped_swiglu(y[...,0::2],y[...,1::2],e._gcap,e._ucap),idx,True); q=w2.post_scale(idx)
    if q is not None: z=z*q[:,None,None].astype(z.dtype)
    return z[mx.stop_gradient(mx.argsort(o))].reshape(N,k,-1).astype(mx.float32)
class Probe:
    def __init__(s,e,layer):
        s.e,s.l=e,layer; s.low=[]
        for n in('w13','w2'):
            t=mx.load(str(X/f'{n}_{layer}.safetensors')); p=type(getattr(e,n)).__new__(type(getattr(e,n))); nn.Module.__init__(p)
            for k,v in getattr(e,n).items(): p[k]=v
            for k,v in vars(getattr(e,n)).items():
                if k[0]!='_': object.__setattr__(p,k,v)
            for k,v in t.items(): p[k]=v
            p.mode,p.bits,p.group_size='affine',8,32; p.pop('global_scale',None); s.low.append(p)
    def __call__(s,x,ids,w):
        if A[0] is None: z=outputs(s.e,x,ids,s.e.w13,s.e.w2)
        else: lo=outputs(s.e,x,ids,*s.low); z=lo+A[0][s.l][ids][...,None]*(outputs(s.e,x,ids,s.e.w13,s.e.w2)-lo)
        return (z*w[...,None]).sum(1).astype(x.dtype)
for i,l in enumerate(m.layers):
    l._pre_compiled,l._post_compiled=l._pre,l._post; e=l.mlp.experts; l.mlp.pop('experts',None); object.__setattr__(l.mlp,'experts',Probe(e,i))
    def ck(f): g=mx.checkpoint(lambda q,k,v,r,s:f(q,k,v,r,s,None)); return lambda q,k,v,r,s,kv=None:g(q,k,v,r,s)
    l.attn.attend=ck(l.attn.attend)
def seqbin(p):
    a=np.fromfile(TD/p,dtype=np.int32); o=[]; j=1
    for _ in range(a[0]): n=int(a[j]); o.append(a[j+1:j+1+n]); j+=1+n
    return o
def ragged(f,n,r):
    z=np.load(TD/f); off=z['offsets']; t=z['tokens']; return [t[off[i]:off[i+1]].astype(np.int32) for i in r.permutation(len(off)-1)[:n]]
r=np.random.default_rng(11); ca,_=load_ragged_npz(TD/'track_b/calib_seqs.npz'); held=set(range(1,len(ca),12)); ch=seqbin('neo_dflash2_v4_full_k4/train.seqbin')
P=dict(chat=[ch[i] for i in r.permutation(len(ch))],general=[ca[i] for i in r.permutation(len(ca)) if i not in held],code=ragged('verified_v3/inkling/train.npz',400,r),agent=ragged('recheck/train.npz',400,r))
W=[]
for j in range(NW):
    k=list(P)[j%4]; s=P[k][(j//4)%len(P[k])]; a=int(r.integers(0,max(1,len(s)-LEN))); W.append((k,s[a:a+LEN+1]))
for l in m.layers: l.mlp.top_k=4
def lp(s): p=m(mx.array(s[:-1][None]))[0].astype(mx.float32); return p-mx.logsumexp(p,-1,keepdims=True)
def kl(a,s,t): A[0]=a; seen.clear(); q=lp(s); return (mx.exp(t)*mx.where(mx.isinf(t),0,t-q)).sum(-1).mean()   # unused vocabulary is -inf in both
G=mx.value_and_grad(kl); one=mx.ones((24,128)); F=[]; U=[]; R=[]; E=[]   # a row per window
sch=[a for a,_ in m.model._schedule]; say('ready',f'{mx.get_active_memory()/1e9:.0f} GB, {NW} windows of {LEN}')
def save(): np.savez(out,kinds=list(P),kind=[list(P).index(k) for k,_ in W[:len(F)]],tokens=[len(s)-1 for _,s in W[:len(F)]],share=np.stack(F),total=np.array(E),use=np.stack(U),routes=np.concatenate(R),schedule=sch)   # share: [window, layer, expert], KL a token; total: KL with every expert at FORMAT and the original picks
for j,(k,s) in enumerate(W):
    seen.clear(); HELD.clear(); A[0]=None; t=lp(s); ids=mx.stack(seen[:48],1).astype(mx.uint8); mx.eval(t,ids); HELD[:]=seen[:48]
    e=kl(0*one,s,t); mx.eval(e)
    a=(((j//4)*.618034+.5)%1); _,d=G(a*one,s,t); mx.eval(d); g=-np.array(d).astype(np.float64); mx.clear_cache()   # one point on the way per window, spread evenly
    assert np.isfinite(g).all(); ids=np.array(ids); F.append(g.astype(np.float32)); E.append(e.item()); R.append(ids); u=np.zeros((24,128),np.float32)
    for v,l in enumerate(sch): u[l]+=np.bincount(ids[:,v].ravel(),minlength=128)/(len(s)-1)
    U.append(u)
    if j%20==19 or j==NW-1: save(); say(j+1,f'peak {mx.get_peak_memory()/1e9:.0f} GB, KL a token at {fmt}: {np.mean(E):.3f}, shares add up to {np.mean([f.sum() for f in F]):.3f}')
