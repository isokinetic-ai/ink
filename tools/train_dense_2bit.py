#!/usr/bin/env python3
"""Pilot: train the dense attention weights to work as plain 2-bit codes, with the experts and routers frozen.

Weights are column-scaled and Hadamard-rotated like T3, then stored as d * {-3,-1,1,3} with one d per 128 weights. Training
keeps float weights in code units, rounds them in the forward pass, and matches the unquantized top-8 model's top-64
predictions with top-4 routing. The model runs ordinary un-rotated matrices, so no kernel is needed to judge quality.

  train_dense_2bit.py teacher                        top-64 predictions for the chat texts (once)
  train_dense_2bit.py baseline                       T3 and untrained 2-bit scores (once)
  train_dense_2bit.py train --name NAME [--steps N]  train, score, and save NAME.safetensors
  train_dense_2bit.py control --name NAME            the same training without rounding, to separate out general gains
  train_dense_2bit.py score --runs A,B               score saved runs on texts that don't overlap the training data, and on
                                                     tool-use traces (assistant tokens only)

Scores printed by train and baseline include test texts that overlap the training data; use score for the real result.
Needs training_data/track_b and training_data/neo_dflash2_v4_full_k4, and for score verified_v3 and iq2_teacher. Run from the repository root with the MLX Python.
"""
import argparse,json,math,pathlib,random,sys,time,collections
import numpy as np
sys.path.insert(0,'tools')
import mlx.core as mx, mlx.nn as nn, mlx_lm
import omlx.patches.inkling2 as i2
from omlx.patches.inkling2 import kernels as ik
from prune_experts import default_mlx_model_dir,load_ragged_npz
from tq15_codec import fwht128_mx
import eval_sub2bit as E
ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['teacher','baseline','train','control','score']); ap.add_argument('--name',default='pilot')
ap.add_argument('--steps',type=int,default=400); ap.add_argument('--accum',type=int,default=4); ap.add_argument('--lr',type=float,default=0.01,help='in code units; codes are 2 apart')
ap.add_argument('--scale-lr',type=float,default=5e-4); ap.add_argument('--max-len',type=int,default=768); ap.add_argument('--eval-every',type=int,default=100); ap.add_argument('--seed',type=int,default=1)
ap.add_argument('--resume',type=pathlib.Path); ap.add_argument('--runs',default='pilot,control'); A=ap.parse_args()
D=pathlib.Path('training_data/track_b'); C=pathlib.Path('training_data/neo_dflash2_v4_full_k4'); O=pathlib.Path('training_data/dense_2bit'); O.mkdir(exist_ok=True); E.nn=nn

# Differentiable replacements for the model's custom kernels, used for every score too.
routes=None
def mix(blocks,partial_n,query,scale):
    s=mx.stack([*blocks,partial_n],axis=-2); w=mx.softmax((s@query.T)*scale,axis=-2,precise=True); return w.swapaxes(-1,-2)@s
def route(logits,bias,k,scale):
    s=mx.sigmoid(logits); i=mx.stop_gradient(mx.argpartition(-(s+bias),kth=k-1,axis=-1)[...,:k]); w=mx.take_along_axis(s,i,axis=-1)
    if routes is not None: routes.append(i)
    return i,w/(w.sum(-1,keepdims=True)+1e-20)*scale
i2.apply_inkling2_patch(); ik.attn_res_mix=mix; ik.route_topk=route; ik._use_flash=lambda *a,**k:False

def seqbin(p):
    a=np.fromfile(p,dtype=np.int32); o=[]; j=1
    for _ in range(a[0]): n=int(a[j]); o.append(a[j+1:j+1+n]); j+=1+n
    return o
def top_k(k):
    for l in m.layers: l.mlp.top_k=k
t0=time.time(); m,_=mlx_lm.load(str(default_mlx_model_dir())); m.freeze()
for l in m.layers:
    l._pre_compiled,l._post_compiled=l._pre,l._post
    def ck(f):
        g=mx.checkpoint(lambda q,k,v,r,s:f(q,k,v,r,s,None)); return lambda q,k,v,r,s,kv=None: g(q,k,v,r,s)
    l.attn.attend=ck(l.attn.attend)

def logp(s):
    x=m(mx.array(s[:-1][None]))[0].astype(mx.float32); return x-mx.logsumexp(x,-1,keepdims=True)
if A.mode=='teacher':
    top_k(8)
    for split,cap in(('train',A.max_len),('val',A.max_len)):
        ids,lps,off=[],[],[0]; t=time.time()
        for n,s in enumerate(seqbin(C/f'{split}.seqbin')):
            s=s[:cap+1]; p=logp(s); i=mx.argpartition(-p,kth=63,axis=-1)[:,:64]; v=mx.take_along_axis(p,i,axis=-1); mx.eval(i,v)
            ids.append(np.array(i,dtype=np.int32)); lps.append(np.array(v).astype(np.float16)); off.append(off[-1]+len(s)-1)
            if n%100==0: mx.clear_cache(); print(split,n,off[-1],f'{time.time()-t:.0f}s',flush=True)
        np.savez(O/f'{split}_teacher.npz',top_ids=np.concatenate(ids),top_logp=np.concatenate(lps),offsets=np.array(off))
    sys.exit()

def data(seqs,z,off,pick): return [(seqs[i][:off[i+1]-off[i]+1],z['top_ids'][off[i]:off[i+1]],z['top_logp'][off[i]:off[i+1]]) for i in pick]
va,_=load_ragged_npz(D/'val_yardstick.npz'); vo=np.cumsum([0]+[len(s)-1 for s in va]); ca,_=load_ragged_npz(D/'calib_seqs.npz')
def npz(p): z=np.load(p); return {k:z[k] for k in z.files}
ct=npz(D/'calib_teacher_top64.npz'); cv=npz(O/'val_teacher.npz'); held=range(1,len(ca),12)
sets={'val':data(va,npz(D/'val_teacher.npz'),vo,range(len(va))),'held':data(ca,ct,ct['offsets'],held),'chat':data(seqbin(C/'val.seqbin'),cv,cv['offsets'],range(0,60,2))}
def kl_terms(p,ti,tl):
    q=mx.take_along_axis(p,ti,axis=-1); t=mx.exp(tl); return t,q,(t*(tl-q)).sum(-1)
def training():
    tr=npz(O/'train_teacher.npz'); ho=set(held)
    return data(seqbin(C/'train.seqbin'),tr,tr['offsets'],range(len(tr['offsets'])-1))+[(s[:A.max_len+1],a[:A.max_len],b[:A.max_len]) for s,a,b in data(ca,ct,ct['offsets'],[i for i in range(len(ca)) if i not in ho])]
masks={}
if A.mode=='score':
    N=16; seen=set(); wins=lambda s:[b[i*4:(i+N)*4] for b in [s.astype(np.int32).tobytes()] for i in range(len(s)-N)]
    for x in training(): seen.update(wins(x[0]))
    over=lambda s:np.mean([w in seen for w in wins(s)])
    for k in sets: n=len(sets[k]); sets[k]=[x for x in sets[k] if over(x[0])<.05]; print(f'{k}: {len(sets[k])} of {n} texts share under 5% of their 16-token runs with the training data')
    for k,f,key,per in(('verified','verified_v3/inkling/test.npz','tasks',2),('harness','iq2_teacher/selected/harness_seqs.npz','domains',6)):
        z=npz(pathlib.Path('training_data')/f); off=z['offsets']; g=collections.defaultdict(list); r=np.random.default_rng(0)
        for i in r.permutation(len(off)-1):
            t=str(z[key][i]); t=t.split('_')[2] if key=='tasks' else t
            if len(g[t])<per: g[t].append(i)
        pick=sorted(i for v in g.values() for i in v); seqs=[z['tokens'][off[i]:off[i+1]].astype(np.int32) for i in pick]; masks[k]=[z['loss_mask'][off[i]:off[i+1]][1:].astype(np.float32) for i in pick]
        print(f'{k}: {len(pick)} traces from {sorted(g)}, median overlap {np.median([over(s) for s in seqs]):.2f}'); top_k(8); sets[k]=[]
        for s in seqs: q=logp(s); i=mx.argpartition(-q,kth=63,axis=-1)[:,:64]; v=mx.take_along_axis(q,i,axis=-1); mx.eval(i,v); sets[k].append((s,np.array(i),np.array(v)))
SLOTS=2190   # experts that fit the Neo's cache at INK_RAM_MB=4096
def misses(r):   # least-recently-used cache over (layer, expert); r is a list of [tokens, visits, 4]
    c=collections.OrderedDict(); n=miss=0; sch=[a for a,_ in m.model._schedule]
    for R in r:
        for row in R:
            n+=1
            for l,e4 in zip(sch,row):
                for e in e4:
                    k=l*128+int(e)
                    if k in c: c.move_to_end(k)
                    else:
                        c[k]=1; miss+=n>2000
                        if len(c)>SLOTS: c.popitem(last=False)
    return miss/max(1,n-2000)
base=json.loads((O/'baseline.json').read_text()) if A.mode!='score' and (O/'baseline.json').exists() else {}
def ev(name,route_stats=False):
    global routes
    t=time.time(); out={}; msg=[]; R=[]
    for k,ss in sets.items():
        v,w=[],[]
        for s,ti,tl in ss:
            if route_stats and k=='chat': routes=[]
            x=kl_terms(logp(s),mx.array(ti.astype(np.int32)),mx.array(tl.astype(np.float32)))[2]; mk=mx.array(masks[k][len(v)]) if k in masks else mx.ones(x.shape); x=(x*mk).sum()/mk.sum(); mx.eval(x,routes or [])
            if routes is not None: R.append(np.array(mx.stack(routes,1)).astype(np.uint8)); routes=None
            v.append(x.item()); w.append(mk.sum().item())
        v,w=np.array(v),np.array(w)/sum(w); out[k]=v.tolist(); g=f'{k} {(v*w).sum():.4f}'
        if 'T3' in base: d=v-np.array(base['T3'][k]); g+=f' ({(d*w).sum():+.4f}±{d.std()/len(d)**.5:.4f})'
        msg.append(g)
    if route_stats:
        out['misses']=misses(R); msg.append(f"misses/token {out['misses']:.2f}"); f=O/'routes_T3.npz'
        if name=='T3': np.savez_compressed(f,**{str(i):r for i,r in enumerate(R)})
        elif f.exists():
            z=np.load(f); msg.append('experts shared with T3 %.1f%%'%(100*np.mean([np.mean([(r[...,j:j+1]==z[str(i)]).any(-1) for j in range(4)]) for i,r in enumerate(R)])))
    mx.clear_cache(); print(f'{name:12s} KL '+' | '.join(msg)+f' ({time.time()-t:.0f}s)',flush=True); return out

names=lambda l:['in_proj','o_proj'] if l.attn.sliding else ['q_proj','k_proj','v_proj','o_proj']
keys=[(i,a) for i,l in enumerate(m.layers) for a in names(l)]
src={k:E.dequant_linear_mx(getattr(m.layers[k[0]].attn,k[1])).astype(mx.float32) for k in keys}; top_k(4)
class Tap(nn.Module):
    def __init__(s,f,w): super().__init__(); s.f=f; s._s=[mx.zeros(w),0]
    def __call__(s,x): s._s[0]=s._s[0]+(x.astype(mx.float32)**2).reshape(-1,x.shape[-1]).mean(0); s._s[1]+=1; return s.f(x)
taps={}
for (i,a),W in src.items(): taps[i,a]=Tap(getattr(m.layers[i].attn,a),W.shape[1]); setattr(m.layers[i].attn,a,taps[i,a])
for i in range(0,len(ca),8): mx.eval(m(mx.array(ca[i][:-1][None])),[t._s[0] for t in taps.values()])
Z={}
for k,W in src.items():
    r=mx.sqrt(taps[k]._s[0]/taps[k]._s[1]+1e-12); s=mx.sqrt(r/mx.sqrt((W*W).mean(0)+1e-12)); Z[k]=s/mx.exp(mx.log(s).mean())
lin={}
for (i,a),W in src.items(): q=nn.Linear(2,2,bias=False); q.weight=W.astype(mx.bfloat16); setattr(m.layers[i].attn,a,q); lin[i,a]=q
def put(k,R): lin[k].weight=(fwht128_mx(R)/Z[k]).astype(mx.bfloat16)   # rotated, scaled weights -> plain matrix
code=lambda u: 2*mx.clip(mx.floor(u/2),-2,1)+1
def blocks(k): return fwht128_mx(src[k]*Z[k]).reshape(-1,128)
def fit(R):    # one refitted scale per 128 weights
    d=mx.sqrt(mx.mean(R*R,axis=1,keepdims=True))*0.4979
    for _ in range(2): q=code(R/d); d=(R*q).sum(1,keepdims=True)/(q*q).sum(1,keepdims=True)
    return d
print(f'ready in {time.time()-t0:.0f}s',flush=True)

if A.mode in('baseline','score'):
    from dense_trellis import encode,kernel_lut
    L=mx.array(kernel_lut()); Ln=np.array(L); orig=ev('original',A.mode=='baseline')
    for k in keys:
        R=blocks(k).reshape(-1,64,2); sg=mx.sqrt(mx.mean(R*R,axis=(1,2),keepdims=True)); o=[]
        for i in range(0,R.shape[0],8192):
            r=R[i:i+8192]; q=L[encode(r/sg[i:i+8192],Ln,6,4)]; a=(r*q).sum((1,2),keepdims=True)/(q*q).sum((1,2),keepdims=True); x=q*a; mx.eval(x); o.append(x)
        put(k,mx.concatenate(o).reshape(src[k].shape)); mx.eval(lin[k].weight)
    base={'T3':ev('T3',A.mode=='baseline')}
    for k in keys: R=blocks(k); d=fit(R); put(k,(code(R/d)*d).reshape(src[k].shape)); mx.eval(lin[k].weight)
    base['S2']=ev('2-bit',A.mode=='baseline')
    if A.mode=='score':
        base['original']=orig
        for n in A.runs.split(','):
            z=mx.load(str(O/f'{n}.safetensors')); two=json.loads((O/f'{n}.json').read_text())['args']['mode']=='train'
            for k in keys:
                u,s,d=(z[f'{k[0]}.{k[1]}.{x}'].astype(mx.float32) for x in 'usd'); put(k,((code(u) if two else u)*d*mx.exp(s)).reshape(src[k].shape)); mx.eval(lin[k].weight)
            base[n]=ev(n)
        (O/'scores.json').write_text(json.dumps(base)); sys.exit()
    (O/'baseline.json').write_text(json.dumps(base)); sys.exit()

quant=A.mode=='train'; P={}; shape={k:W.shape for k,W in src.items()}
for k in keys:
    R=blocks(k); d=fit(R); u=mx.clip(R/d,-6,6) if quant else R/d; P[k]=[u,mx.zeros(d.shape),d]; mx.eval(P[k])
if A.resume:
    z=mx.load(str(A.resume))
    for k in keys: n=f'{k[0]}.{k[1]}'; P[k]=[z[n+'.u'].astype(mx.float32),z[n+'.s'],z[n+'.d']]
def refresh():
    for k in keys:
        u,s,d=P[k]; put(k,((code(u) if quant else u)*d*mx.exp(s)).reshape(shape[k]))
    mx.eval([lin[k].weight for k in keys])
refresh(); del src
M={k:[mx.zeros(P[k][j].shape) for j in(0,0,1,1)] for k in keys}
for k in keys: lin[k].unfreeze()
items=training()
rng=random.Random(A.seed); order=[]
def loss(_,x,ti,tl):
    p=m(x)[0].astype(mx.float32); p=p-mx.logsumexp(p,-1,keepdims=True); t,q,kl=kl_terms(p,ti,tl)
    rt=mx.maximum(1-t.sum(-1),1e-6); rq=mx.maximum(1-mx.exp(q).sum(-1),1e-6); return (kl+rt*mx.log(rt/rq)).mean()   # the rest of the vocabulary as one bucket
vg=nn.value_and_grad(m,loss); warm=min(20,A.steps//10+1); hist=[]; best=None; t0=time.time(); run=[]; toks=0
print(f'{len(items)} training texts, {sum(len(i[0])-1 for i in items)} tokens',flush=True)
def save(f): mx.save_safetensors(str(f),{f'{k[0]}.{k[1]}.{n}':(v.astype(mx.float16) if n=='u' else v) for k in keys for n,v in zip('usd',P[k])})
for step in range(1,A.steps+1):
    f=step/warm if step<=warm else 0.05+0.95*0.5*(1+math.cos(math.pi*(step-warm)/max(1,A.steps-warm))); G=None
    for _ in range(A.accum):
        if not order: order=list(range(len(items))); rng.shuffle(order)
        s,ti,tl=items[order.pop()]; v,g=vg(m,mx.array(s[:-1][None]),mx.array(ti.astype(np.int32)),mx.array(tl.astype(np.float32)))
        g=[g['model']['layers'][i]['attn'][a]['weight'].astype(mx.float32) for i,a in keys]; G=g if G is None else [a+b for a,b in zip(G,g)]; mx.eval(v,G); run.append(v.item()); toks+=len(s)-1
    # gradient for the rotated, scaled weights, then for the code units (straight through the rounding) and the scales
    gn=0
    for j,k in enumerate(keys):
        u,s,d=P[k]; D_=d*mx.exp(s); g=fwht128_mx(G[j]/Z[k]/A.accum).reshape(-1,128)*D_; G[j]=None
        gs=(g*(code(u) if quant else u)).sum(1,keepdims=True); gu=mx.where(mx.abs(u)>=4,mx.where(g*u<0,0,g),g) if quant else g
        a,b,c,e=M[k]; a=.9*a+.1*gu; b=.99*b+.01*gu*gu; c=.9*c+.1*gs; e=.99*e+.01*gs*gs; c1,c2=1-.9**step,1-.99**step; M[k]=[a,b,c,e]
        u=u-A.lr*f*(a/c1)/(mx.sqrt(b/c2)+1e-12); u=mx.clip(u,-6,6) if quant else u
        P[k]=[u,s-A.scale_lr*f*(c/c1)/(mx.sqrt(e/c2)+1e-12),d]; n=(gu*gu).sum(); mx.eval(P[k],M[k],n); gn+=n.item()
    refresh(); mx.clear_cache()
    if step%10==0 or step==1: print(f'step {step} loss {np.mean(run):.4f} grad {gn**.5:.2e} lr {A.lr*f:.1e} peak {mx.get_peak_memory()/1e9:.0f} GB {toks/(time.time()-t0):.0f} tok/s {time.time()-t0:.0f}s',flush=True); run=[]
    if step%A.eval_every==0 or step==A.steps:
        r=ev(f'step {step}',step==A.steps); hist.append({'step':step,**r}); (O/f'{A.name}.json').write_text(json.dumps({'args':{k:str(v) for k,v in vars(A).items()},'history':hist})); save(O/f'{A.name}.safetensors')
