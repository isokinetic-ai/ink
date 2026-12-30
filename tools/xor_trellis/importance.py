"""How much each expert matters: the change in the model's predictions if it is squeezed to a low-bit format, or removed.

  importance.py FORMAT OUT.npz [WINDOWS] [LENGTH]     FORMAT: experts saved by quality.py --save, such as q10+c

Fisher estimate. Every expert gets two strengths, 0 now: one moves its weights to FORMAT, the other drops it, so that the router's fifth choice
steps in. With labels drawn from the model's own predictions, half the mean squared gradient of the log likelihood is the KL divergence that the
change would cause, per window. One backward pass covers all 3,072 experts. Every window is saved by itself, with its kind of text: an expert can be rare and still matter,
and choices can be checked on windows they weren't made from. Also saves each window's routes. Run from the repository root with the MLX Python.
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
seen=[]
def route(logits,bias,k,scale):   # the best five, best first; weights are those of a top-4 model, the fifth's on the same scale
    s=mx.sigmoid(logits); i=mx.stop_gradient(mx.argsort(-(s+bias),axis=-1)[...,:5]); w=mx.take_along_axis(s,i,axis=-1); seen.append(i); return i,w/(w[:,:4].sum(-1,keepdims=True)+1e-20)*scale
i2.apply_inkling2_patch(); ik.attn_res_mix=mix; ik.route_topk=route; ik._use_flash=lambda *a,**k:False; mx.set_cache_limit(4<<30)
m,_=mlx_lm.load(str(default_mlx_model_dir())); m.freeze(); A=[None,None]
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
        z=outputs(s.e,x,ids,s.e.w13,s.e.w2); y=(z[:,:4]*w[:,:4,None]).sum(1); four=ids[:,:4]
        x_,w_,z_,y_=map(mx.stop_gradient,(x,w,z,y)); d1=(outputs(s.e,x_,four,*s.low)-z_[:,:4])*w_[:,:4,None]
        tot=w_[:,:4].sum(-1,keepdims=True); f=tot/(tot-w_[:,:4]+w_[:,4:5]); d0=(y_[:,None]-z_[:,:4]*w_[:,:4,None]+z_[:,4:5]*w_[:,4:5,None])*f[...,None]-y_[:,None]
        return (y+(mx.stop_gradient(d1)*A[0][s.l][four][...,None]).sum(1)+(mx.stop_gradient(d0)*A[1][s.l][four][...,None]).sum(1)).astype(x.dtype)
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
def ll(a1,a0,s,y): A[0],A[1]=a1,a0; p=m(mx.array(s[:-1][None]))[0].astype(mx.float32); return mx.take_along_axis(p-mx.logsumexp(p,-1,keepdims=True),y[:,None],1).sum()
G=mx.grad(ll,argnums=(0,1)); Z=mx.zeros((24,128)); F=[]; U=[]; R=[]   # a row per window
sch=[a for a,_ in m.model._schedule]; say('ready',f'{mx.get_active_memory()/1e9:.0f} GB, {NW} windows of {LEN}')
def save(): np.savez(out,kinds=list(P),kind=[list(P).index(k) for k,_ in W[:len(F)]],tokens=[len(s)-1 for _,s in W[:len(F)]],fisher=np.stack(F),use=np.stack(U),routes=np.concatenate(R),schedule=sch)   # fisher: [window; to FORMAT, removed; layer; expert], KL a token
for j,(k,s) in enumerate(W):
    seen.clear(); A[0]=A[1]=Z; p=m(mx.array(s[:-1][None]))[0].astype(mx.float32); y=mx.random.categorical(p); ids=mx.stack(seen[:48],1).astype(mx.uint8); mx.eval(y,ids); seen.clear()
    g=G(Z,Z,s,y); mx.eval(g); g=np.array(mx.stack(g)).astype(np.float64)**2/2/(len(s)-1); assert np.isfinite(g).all(); ids=np.array(ids)[...,:4]; F.append(g.astype(np.float32)); R.append(ids); u=np.zeros((24,128),np.float32)
    for v,l in enumerate(sch): u[l]+=np.bincount(ids[:,v].ravel(),minlength=128)/(len(s)-1)
    U.append(u); mx.clear_cache()
    if j%20==19 or j==NW-1: save(); say(j+1,f'peak {mx.get_peak_memory()/1e9:.0f} GB, KL a token if all squeezed: median {np.median([f[0].sum() for f in F]):.3f}, mean {np.mean([f[0].sum() for f in F]):.3f}')
