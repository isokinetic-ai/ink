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
  train_dense_2bit.py score --experts MODEL.gguf --runs A,B   the same with a model's TQ1_5 experts; run before train --experts
  train_dense_2bit.py train --name NAME --experts MODEL.gguf --traces N --resume A.safetensors
                                                     train against those experts, with tool-use traces mixed in
  train_dense_2bit.py train ... --resume CONTROL.safetensors --refit     start from weights healed without rounding
  train_dense_2bit.py train ... --recovery R.npz     also train on runs that got stuck (tools/eval/recheck_tokens.py)
  train_dense_2bit.py export --name NAME             write NAME.s2w for `ink-tool pack --dense s2 --dense-weights`
  train_dense_2bit.py engine --models A.gguf,B.gguf   score packed models in the engine on the same texts, against A

Scores printed by train and baseline include test texts that overlap the training data; use score for the real result.
Needs training_data/track_b and training_data/neo_dflash2_v4_full_k4, and for score verified_v3 and iq2_teacher. Run from the repository root with the MLX Python.
"""
import shutil,argparse,json,math,pathlib,random,sys,time,collections
import numpy as np
sys.path.insert(0,'tools')
import mlx.core as mx, mlx.nn as nn, mlx_lm
import omlx.patches.inkling2 as i2
from omlx.patches.inkling2 import kernels as ik
from prune_experts import default_mlx_model_dir,load_ragged_npz
from tq15_codec import fwht128_mx
import eval_sub2bit as E
ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['teacher','baseline','train','control','score','export','engine']); ap.add_argument('--name',default='pilot')
ap.add_argument('--steps',type=int,default=400); ap.add_argument('--accum',type=int,default=4); ap.add_argument('--lr',type=float,default=0.01,help='in code units; codes are 2 apart')
ap.add_argument('--scale-lr',type=float,default=5e-4); ap.add_argument('--max-len',type=int,default=768); ap.add_argument('--eval-every',type=int,default=100); ap.add_argument('--seed',type=int,default=1); ap.add_argument('--order-seed',type=int,help='order of the texts, if not --seed; change it when resuming')
ap.add_argument('--refit',action='store_true',help='with --resume from a control run: fit the scales for rounding before starting')
ap.add_argument('--hours',type=float,help='train for this long instead of --steps')
ap.add_argument('--router',type=float,default=0,help='also train the router weights, at this step relative to their size, such as 1e-4')
ap.add_argument('--until-flat',action='store_true',help='train until the held-out scores stop improving (until_flat.py); --hours or --steps are then only a limit')
ap.add_argument('--resume',type=pathlib.Path); ap.add_argument('--runs',default='pilot,control'); ap.add_argument('--tool',default='.build/release/ink-tool'); ap.add_argument('--models',default=''); ap.add_argument('--experts',type=pathlib.Path,help='use the TQ1_5 experts of this GGUF, or a folder saved by tools/xor_trellis/quality.py, instead of the original ones'); ap.add_argument('--traces',type=int,default=0,help='train: also use this many verified_v3 traces and the harness runs not kept for scoring'); ap.add_argument('--decode',action='store_true',help='engine: one token at a time instead of prefill'); ap.add_argument('--every',type=int,default=1,help='engine: score every Nth text'); ap.add_argument('--recovery',type=pathlib.Path,help='train: recheck_tokens.py file; each window sees the whole conversation before it'); ap.add_argument('--share',type=float,default=.4,help='share of training windows from --recovery'); ap.add_argument('--recovery-test',type=pathlib.Path,help='recheck_tokens.py file to score'); A=ap.parse_args()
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
        g=mx.checkpoint(lambda q,k,v,r,s:f(q,k,v,r,s,None))
        def attend(q,k,v,r,s,kv=None):
            if kv is not None: k,v=kv.update_and_fetch(k,v)
            return g(q,k,v,r,s)
        return attend
    l.attn.attend=ck(l.attn.attend)

class Fixed:   # one visit's keys, values and convolution states for the text before a training window; no gradient, never updated
    def __init__(s,c): n=c[0].offset; s.k,s.v=c[0].keys[:,:,:n],c[0].values[:,:,:n]; s.offset=n; s.c=[c[1][i] for i in range(4)]
    def update_and_fetch(s,k,v): return mx.concatenate([s.k,k],2),mx.concatenate([s.v,v],2)
    def __getitem__(s,i): return s.c[i]
    def __setitem__(s,i,x): pass
def context(t):
    if not len(t): return None   # a window can start at the first token
    c=m.make_cache()
    for i in range(0,len(t),1024): h=m.model(mx.array(t[i:i+1024][None]),c); mx.eval(h,[(x[0].keys,x[0].values,[x[1][j] for j in range(4)]) for x in c])
    c=[Fixed(x) for x in c]; return [(x,x) for x in c]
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
masks={}; picks={}
if A.mode in('score','engine') or A.traces:
    N=16; seen=set(); wins=lambda s:[b[i*4:(i+N)*4] for b in [s.astype(np.int32).tobytes()] for i in range(len(s)-N)]
    for x in training(): seen.update(wins(x[0]))
    over=lambda s:np.mean([w in seen for w in wins(s)])
    for k in sets: n=len(sets[k]); sets[k]=[x for x in sets[k] if over(x[0])<.05]; print(f'{k}: {len(sets[k])} of {n} texts share under 5% of their 16-token runs with the training data')
    for k,f,key,per in(('verified','verified_v3/inkling/test.npz','tasks',2),('harness','iq2_teacher/selected/harness_seqs.npz','domains',6)):
        z=npz(pathlib.Path('training_data')/f); off=z['offsets']; g=collections.defaultdict(list); r=np.random.default_rng(0)
        for i in r.permutation(len(off)-1):
            t=str(z[key][i]); t=t.split('_')[2] if key=='tasks' else t
            if len(g[t])<per: g[t].append(i)
        pick=sorted(i for v in g.values() for i in v); picks[k]=set(pick); seqs=[z['tokens'][off[i]:off[i+1]].astype(np.int32) for i in pick]; masks[k]=[z['loss_mask'][off[i]:off[i+1]][1:].astype(np.float32) for i in pick]
        print(f'{k}: {len(pick)} traces from {sorted(g)}, median overlap {np.median([over(s) for s in seqs]):.2f}'); top_k(8); sets[k]=[]
        for s in seqs: q=logp(s); i=mx.argpartition(-q,kth=63,axis=-1)[:,:64]; v=mx.take_along_axis(q,i,axis=-1); mx.eval(i,v); sets[k].append((s,np.array(i),np.array(v)))
def recovery(path):   # (tokens, first position to score, unquantized model's predictions, weights)
    z=npz(path); off=z['offsets']; o=[]; top_k(8); f=path.with_suffix('.teacher.npz')   # saved: a million tokens take about ten minutes
    if f.exists() and f.stat().st_mtime>path.stat().st_mtime:
        y=npz(f); b=y['offsets']; print(f'{f.name}: saved predictions',flush=True)
        return [(z['tokens'][off[i]:off[i+1]].astype(np.int32),int(z['start'][i])-1,y['top_ids'][b[i]:b[i+1]],y['top_logp'][b[i]:b[i+1]],z['loss_mask'][off[i]:off[i+1]][int(z['start'][i]):].astype(np.float32)) for i in range(len(off)-1)]
    for i in range(len(off)-1):
        s=z['tokens'][off[i]:off[i+1]].astype(np.int32); a=int(z['start'][i])-1; q=logp(s)[a:]; j=mx.argpartition(-q,kth=63,axis=-1)[:,:64]; v=mx.take_along_axis(q,j,axis=-1); mx.eval(j,v)
        o.append((s,a,np.array(j,dtype=np.int32),np.array(v).astype(np.float16),z['loss_mask'][off[i]:off[i+1]][1:][a:].astype(np.float32)))
        if i%20==0: mx.clear_cache()
        if i%100==0: print(f'{path.name}: {i} of {len(off)-1} ({time.time()-t0:.0f}s)',flush=True)
    np.savez(f,top_ids=np.concatenate([x[2] for x in o]),top_logp=np.concatenate([x[3] for x in o]),offsets=np.cumsum([0]+[len(x[4]) for x in o]))
    print(f'{path.name}: {len(o)} runs, {sum(len(x[4]) for x in o)} positions, {int(sum(x[4].sum() for x in o))} from the assistant ({time.time()-t0:.0f}s)',flush=True); return o
def usable(o):   # a run can end before the assistant writes anything after the starting point; its loss would be 0/0
    r=[x for x in o if x[4].sum()>=8]; print(f'{len(o)-len(r)} of {len(o)} runs dropped: under 8 assistant tokens to score',flush=True); return r
rec_kind=[]
if A.recovery_test and 'kinds' in np.load(A.recovery_test).files: rec_kind=np.load(A.recovery_test)['kinds'].tolist()
rec=usable(recovery(A.recovery)) if A.recovery else []; rec_test=usable(recovery(A.recovery_test)) if A.recovery_test else []
if A.mode=='engine':
    import subprocess,tempfile
    first=None
    with tempfile.TemporaryDirectory() as td:
        for g in A.models.split(','):
            r={}; t=time.time()
            for k,ss in sets.items():
                v,w=[],[]
                for n,(s,ti,tl) in list(enumerate(ss))[::A.every]:
                    subprocess.run([A.tool,'eval',g,'--tokens',','.join(map(str,s[:-1].tolist())),'--ctx','4096',*([] if A.decode else ['--prefill']),'--dump',td+'/l'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    x=mx.array(np.fromfile(td+'/l',dtype=np.float32).reshape(len(s)-1,-1)[:,:200058]); x=kl_terms(x-mx.logsumexp(x,-1,keepdims=True),mx.array(ti.astype(np.int32)),mx.array(tl.astype(np.float32)))[2]
                    mk=mx.array(masks[k][n]) if k in masks else mx.ones(x.shape); v.append(((x*mk).sum()/mk.sum()).item()); w.append(mk.sum().item())
                r[k]=(np.array(v),np.array(w)/sum(w))
            first=first or r; msg=[]
            for k,(v,w) in r.items(): d=v-first[k][0]; msg.append(f'{k} {(v*w).sum():.4f} ({(d*w).sum():+.4f}±{d.std()/len(d)**.5:.4f})')
            print(g,'KL '+' | '.join(msg)+f' ({time.time()-t:.0f}s)',flush=True)
    sys.exit()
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
tag='_'+A.experts.stem if A.experts else ''; bf=O/(f'scores{tag}.json' if A.traces else 'baseline.json')   # T3 scores to compare with; run score --experts first
base=json.loads(bf.read_text()) if A.mode!='score' and bf.exists() else {}
extra=[]
if A.mode in('train','control') and A.traces:   # windows of tool-use traces, with the unquantized top-8 model's predictions for the same window
    f=O/f'traces_{A.traces}_{A.max_len}_{A.seed}.npz'
    if not f.exists():
        top_k(8); r=np.random.default_rng(A.seed); X,I,V,W,t=[],[],[],[],time.time()
        for file,n in(('verified_v3/inkling/train.npz',A.traces),('iq2_teacher/selected/harness_seqs.npz',None)):
            z=npz(pathlib.Path('training_data')/file); off=z['offsets']; todo=[i for i in range(len(off)-1) if n or i not in picks['harness']]
            if n:   # evenly over task families, as far as each one goes
                g=collections.defaultdict(list)
                for i in r.permutation(todo): g[str(z['tasks'][i]).split('_')[2]].append(i)
                todo=[v[j] for j in range(max(map(len,g.values()))) for v in g.values() if j<len(v)][:n]
            for i in todo:
                a,b=off[i],off[i+1]; L=min(A.max_len+1,b-a); starts=[int(r.integers(0,b-a-L+1))] if n else sorted({0,int(b-a-L)})
                for o in starts:
                    x=z['tokens'][a+o:a+o+L].astype(np.int32); q=logp(x); j=mx.argpartition(-q,kth=63,axis=-1)[:,:64]; v=mx.take_along_axis(q,j,axis=-1); mx.eval(j,v)
                    X.append(x); I.append(np.array(j,dtype=np.int32)); V.append(np.array(v).astype(np.float16)); W.append(z['loss_mask'][a+o+1:a+o+L].astype(np.uint8))
                    if len(X)%100==0: mx.clear_cache()
        np.savez(f,tokens=np.concatenate(X),top_ids=np.concatenate(I),top_logp=np.concatenate(V),mask=np.concatenate(W),lens=np.array([len(x) for x in X])); print(f'{len(X)} trace windows, {sum(map(len,X))} tokens ({time.time()-t:.0f}s)',flush=True)
    z=npz(f); a=np.cumsum([0,*z['lens']]); b=np.cumsum([0,*(z['lens']-1)])
    extra=[(z['tokens'][a[i]:a[i+1]],z['top_ids'][b[i]:b[i+1]],z['top_logp'][b[i]:b[i+1]],z['mask'][b[i]:b[i+1]].astype(np.float32)) for i in range(len(z['lens'])) if z['mask'][b[i]:b[i+1]].any()]   # assistant tokens only: on tool output the original model's predictions change with rounding (KL 1.1 against itself)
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
        if k in base.get('T3',{}): d=v-np.array(base['T3'][k]); g+=f' ({(d*w).sum():+.4f}±{d.std()/len(d)**.5:.4f})'
        msg.append(g)
    if rec_test:
        v=[]
        for s,a,ti,tl,w in rec_test: x=kl_terms(logp(s)[a:],mx.array(ti),mx.array(tl.astype(np.float32)))[2]; v.append(((x*mx.array(w)).sum()/w.sum()).item())
        by=collections.defaultdict(list)
        for x,q in zip(v,rec_kind if len(rec_kind)==len(v) else ['recheck']*len(v)): by[q if q=='recheck' else 'new '+q].append(x)
        for q,x in by.items(): out[q]=x; msg.append(f'{q} {np.mean(x):.4f}')
    if route_stats:
        out['misses']=misses(R); msg.append(f"misses/token {out['misses']:.2f}"); f=O/'routes_T3.npz'
        if name=='T3': np.savez_compressed(f,**{str(i):r for i,r in enumerate(R)})
        elif f.exists() and not A.experts and not A.traces:   # the saved routes are for the original experts and the full text sets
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
def load_experts(path):   # after the column scales above, which must not depend on the experts used
    if path.is_dir():   # saved by tools/xor_trellis/quality.py --save
        for i,l in enumerate(m.layers):
            for n in('w13','w2'):
                proj=getattr(l.mlp.experts,n); t=mx.load(str(path/f'{n}_{i}.safetensors'))
                for k,v in t.items(): setattr(proj,k,v)
                proj.mode,proj.bits,proj.group_size='affine',8,32; proj.pop('global_scale',None); mx.eval(proj.parameters())
        off=json.loads((path/'removed.json').read_text()) if (path/'removed.json').exists() else [[]]*len(m.layers)
        for l,e in zip(m.layers,off):   # routing must never pick these, as in the packed model
            if e: l.mlp.router_bias=mx.where(mx.array(np.isin(np.arange(128),e)),-1e9,l.mlp.router_bias)
        print(f'experts from {path}, {sum(map(len,off))} removed',flush=True); return
    from export_neo_gguf import read_gguf_raw_kvs_and_tensors
    from tq15_codec import TrellisCodec
    lut=mx.array(TrellisCodec.load_lut(pathlib.Path('tools/luts/tq15_L9.npz')).full_lut_f32); _,doff,_,ts=read_gguf_raw_kvs_and_tensors(path); at={n:doff+o for n,_,_,o in ts}
    pos=189-3*np.arange(64); w0,sh=mx.array(pos>>5),mx.array((pos&31).astype(np.uint32)); w1=(w0+1)%6; mm=np.memmap(path,np.uint8,'r')
    def expert(b,rows,cols):
        d=mx.array(b[:,:2].copy().view(np.float16)); u=mx.array(b[:,2:].copy().view(np.uint32)); i=((u[:,w0]>>sh)|mx.where(sh>0,u[:,w1]<<((32-sh)&31),0))&511
        return fwht128_mx((lut[i].reshape(-1,128)*d.astype(mx.float32)).reshape(rows,cols))
    for i,l in enumerate(m.layers):
        for name,proj,cols in(('ffn_gate_up_exps',l.mlp.experts.w13,2304),('ffn_down_exps',l.mlp.experts.w2,1152)):
            n=2304*cols//128*26; o=at[f'blk.{i}.{name}.weight']; q=[]
            for e in range(128):
                w=expert(np.asarray(mm[o+e*n:o+(e+1)*n]).reshape(-1,26),2304,cols)
                if cols==2304: w=mx.stack([w[:1152],w[1152:]],1).reshape(2304,2304)   # gate and up rows alternate in the MLX model
                if e==0: ref=E.dequant_expert_proj_mx(type('P',(),dict(weight=proj.weight[:1],scales=proj.scales[:1],get=lambda s,k:None if proj.get(k) is None else proj[k][:1],group_size=proj.group_size,bits=proj.bits,mode=proj.mode,global_scale=proj.global_scale[:1] if proj.mode=='nvfp4' else None))())[0]; c=((w*ref).sum()/mx.sqrt((w*w).sum()*(ref*ref).sum())).item(); assert c>.8,(i,name,c)
                x=mx.quantize(w,group_size=32,bits=8); mx.eval(x); q.append(x)   # 8 bits: far below the codec's own error
            proj.weight,proj.scales,proj.biases=(mx.stack([x[j] for x in q]) for j in range(3)); proj.mode,proj.bits,proj.group_size='affine',8,32; proj.pop('global_scale',None); mx.eval(proj.parameters()); mx.clear_cache()
    print(f'experts from {path.name}, last correlation with the originals {c:.3f} ({time.time()-t0:.0f}s, {mx.get_active_memory()/1e9:.0f} GB)',flush=True)
if A.experts: load_experts(A.experts)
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
        (O/f'scores{tag}.json').write_text(json.dumps(base)); sys.exit()
    (O/'baseline.json').write_text(json.dumps(base)); sys.exit()

if A.mode=='export':   # per layer: q k v rel gate sink output k_conv v_conv, each as float column scales and 136-byte units
    z=mx.load(str(O/f'{A.name}.safetensors'))
    def pack(k,a,b):
        u,s,d=(z[f'{k[0]}.{k[1]}.{x}'].astype(mx.float32) for x in 'usd'); r,c=src[k].shape; nb=c//128
        q=np.array((code(u)+3)/2).astype(np.uint16).reshape(r,nb,16,8)[a:b]; w=(q<<(2*np.arange(8,dtype=np.uint16))).sum(-1).astype(np.uint16)
        U=np.zeros(((b-a)//4,nb),np.dtype([('d','<f2',4),('b','<u2',(16,4))])); U['d']=np.array(d*mx.exp(s)).reshape(r,nb)[a:b].reshape(-1,4,nb).transpose(0,2,1); U['b']=w.reshape(-1,4,nb,16).transpose(0,2,3,1)
        return np.array(1/Z[k]).astype('<f4').tobytes()+U.tobytes()
    with open(O/f'{A.name}.s2w','wb') as f:
        f.write(b'INKS2W01')
        for i,l in enumerate(m.layers):
            if l.attn.sliding: parts=[('in_proj',a,b) for a,b in((0,3072),(3072,4096),(4096,5120),(5120,5504),(5504,8576),(8576,8600))]+[('o_proj',0,2304)]
            else: parts=[('q_proj',0,3072),('k_proj',0,1024),('v_proj',0,1024),('q_proj',3072,3456),('q_proj',3456,6528),('q_proj',6528,6552),('o_proj',0,2304),('k_proj',1024,1056),('v_proj',1024,1056)]
            for n,a,b in parts: f.write(pack((i,n),a,b))
        print(f.name,f.tell(),'bytes')
    sys.exit()

quant=A.mode=='train'; P={}; shape={k:W.shape for k,W in src.items()}
for k in keys:
    R=blocks(k); d=fit(R); u=mx.clip(R/d,-6,6) if quant else R/d; P[k]=[u,mx.zeros(d.shape),d]; mx.eval(P[k])
if A.resume:
    z=mx.load(str(A.resume))
    for k in keys: n=f'{k[0]}.{k[1]}'; P[k]=[z[n+'.u'].astype(mx.float32),z[n+'.s'],z[n+'.d']]
    if quant and A.refit:   # weights trained without rounding: their scales were not fitted for it
        for k in keys: u,s,d=P[k]; R=u*d*mx.exp(s); d=fit(R); P[k]=[mx.clip(R/d,-6,6),mx.zeros(d.shape),d]; mx.eval(P[k])
def refresh():
    for k in keys:
        u,s,d=P[k]; put(k,((code(u) if quant else u)*d*mx.exp(s)).reshape(shape[k]))
    mx.eval([lin[k].weight for k in keys])
refresh(); del src
M={k:[mx.zeros(P[k][j].shape) for j in(0,0,1,1)] for k in keys}
for k in keys: lin[k].unfreeze()
RW=[l.mlp.router_weight.astype(mx.float32) for l in m.layers]; RM=[[mx.zeros(w.shape)]*2 for w in RW]; RS=[mx.sqrt((w*w).mean()) for w in RW]
if A.router:
    for l in m.layers: l.mlp.unfreeze(keys=['router_weight'],recurse=False)
    if A.resume and '0.router' in z: RW=[z[f'{i}.router'] for i in range(24)]
def routers():
    for l,w in zip(m.layers,RW): l.mlp.router_weight=w
routers()
items=[(*x,None) for x in training()]+extra
mx.save_safetensors(str(O/f'{A.name}_columns.safetensors'),{f'{i}.{a}':v for (i,a),v in Z.items()})   # for heal_to_gguf.py
rng=random.Random(A.seed if A.order_seed is None else A.order_seed); order=[]
def windows():   # one random run, one window of it starting at an assistant turn or at the first check
    s,a,ti,tl,w=rec[rng.randrange(len(rec))]; n=len(w); at=[0]+[i for i in range(1,n) if w[i]>w[i-1]]; at=[i for i in at if w[i:i+A.max_len].sum()>=8] or [0]
    i=min(rng.choice(at),max(0,n-A.max_len)); e=min(n,i+A.max_len); p=a+i   # position p predicts token p+1
    return s[p:p+e-i+1],ti[i:e],tl[i:e],w[i:e],s[:p]
def loss(_,x,ti,tl,wt,c=None):
    p=m(x,c)[0].astype(mx.float32); p=p-mx.logsumexp(p,-1,keepdims=True); t,q,kl=kl_terms(p,ti,tl)
    rt=mx.maximum(1-t.sum(-1),1e-6); rq=mx.maximum(1-mx.exp(q).sum(-1),1e-6); v=kl+rt*mx.log(rt/rq); return v.mean() if wt is None else (v*wt).sum()/wt.sum()   # the rest of the vocabulary as one bucket
if rec:   # windows after cached context must predict the same as the whole text on assistant tokens
    q=[]
    for _ in range(6):
        s,ti,tl,wt,before=windows(); n=len(before); full=logp(np.concatenate([before,s]))[n:]; x=m(mx.array(s[:-1][None]),context(before))[0].astype(mx.float32); x=x-mx.logsumexp(x,-1,keepdims=True)
        i=mx.argpartition(-full,63,-1)[:,:64]; f,x=mx.take_along_axis(full,i,-1),mx.take_along_axis(x,i,-1); q+=np.array((mx.exp(f)*(f-x)).sum(-1))[wt>0].tolist(); del full,x,f
    print(f'context check: KL {np.mean(q):.4f} between cached and whole context over {len(q)} assistant tokens',flush=True); assert np.mean(q)<.03
vg=nn.value_and_grad(m,loss); warm=min(20,A.steps//10+1); hist=[]; best=None; run=[]; rrun=[]; toks=0
print(f'{len(items)} training texts, {sum(len(i[0])-1 for i in items)} tokens',flush=True)
def save(f): mx.save_safetensors(str(f),{f'{k[0]}.{k[1]}.{n}':(v.astype(mx.float16) if n=='u' else v) for k in keys for n,v in zip('usd',P[k])}|({f'{i}.router':w for i,w in enumerate(RW)} if A.router else {}))
if A.resume: save(O/f'{A.name}_0.safetensors')
if rec_test: hist.append({'step':0,**ev('start')})
if A.hours: A.steps=10**6; warm=20
if A.until_flat:
    from until_flat import UntilFlat
    flat=UntilFlat(); warm=20; score=lambda x:{k:v for k,v in x.items() if isinstance(v,list)}; flat.check(score(hist[-1] if hist else ev('start'))); save(O/f'{A.name}_best.safetensors')
    if not A.hours: A.steps=max(A.steps,10**5)
since=0; t0=time.time(); spent=0   # hours of training, without the evaluations
for step in range(1,A.steps+1):
    t1=time.time(); done=min(1,spent/A.hours) if A.hours else (step-warm)/max(1,A.steps-warm)
    f=(step/warm if step<=warm else 1)*flat.lr if A.until_flat else step/warm if step<=warm else 0.05+0.95*0.5*(1+math.cos(math.pi*done)); G=None
    for _ in range(A.accum):
        c=None
        if rec and rng.random()<A.share: s,ti,tl,wt,before=windows(); c=context(before)
        else:
            if not order: order=list(range(len(items))); rng.shuffle(order)
            s,ti,tl,wt=items[order.pop()]
        v,g=vg(m,mx.array(s[:-1][None]),mx.array(ti.astype(np.int32)),mx.array(tl.astype(np.float32)),None if wt is None else mx.array(wt),c)
        rg=[g['model']['layers'][i]['mlp']['router_weight'].astype(mx.float32) for i in range(24)] if A.router else []; g=[g['model']['layers'][i]['attn'][a]['weight'].astype(mx.float32) for i,a in keys]+rg; G=g if G is None else [a+b for a,b in zip(G,g)]; mx.eval(v,G); assert math.isfinite(v.item()),f'step {step}: loss {v.item()}'; (run if c is None else rrun).append(v.item()); toks+=len(s)-1
    # gradient for the rotated, scaled weights, then for the code units (straight through the rounding) and the scales
    gn=0
    for j,k in enumerate(keys):
        u,s,d=P[k]; D_=d*mx.exp(s); g=fwht128_mx(G[j]/Z[k]/A.accum).reshape(-1,128)*D_; G[j]=None
        gs=(g*(code(u) if quant else u)).sum(1,keepdims=True); gu=mx.where(mx.abs(u)>=4,mx.where(g*u<0,0,g),g) if quant else g
        a,b,c,e=M[k]; a=.9*a+.1*gu; b=.99*b+.01*gu*gu; c=.9*c+.1*gs; e=.99*e+.01*gs*gs; c1,c2=1-.9**(step-since),1-.99**(step-since); M[k]=[a,b,c,e]
        u=u-A.lr*f*(a/c1)/(mx.sqrt(b/c2)+1e-12); u=mx.clip(u,-6,6) if quant else u
        P[k]=[u,s-A.scale_lr*f*(c/c1)/(mx.sqrt(e/c2)+1e-12),d]; n=(gu*gu).sum(); mx.eval(P[k],M[k],n); gn+=n.item()
    if A.router:
        c1,c2=1-.9**(step-since),1-.99**(step-since)
        for i in range(24):
            g=G[len(keys)+i]/A.accum; a,b=RM[i]; a=.9*a+.1*g; b=.99*b+.01*g*g; RM[i]=[a,b]; RW[i]=RW[i]-A.router*f*RS[i]*(a/c1)/(mx.sqrt(b/c2)+1e-12); mx.eval(RW[i],RM[i])
        routers()
    assert math.isfinite(gn),f'step {step}: gradient {gn}'
    refresh(); mx.clear_cache(); spent+=(time.time()-t1)/3600; last=spent>=A.hours if A.hours else step==A.steps
    if step%10==0 or step==1: print(f'step {step} loss {np.mean(run or [0]):.4f} recovery {np.mean(rrun or [0]):.4f} grad {gn**.5:.2e} lr {A.lr*f:.1e} peak {mx.get_peak_memory()/1e9:.0f} GB {toks/(time.time()-t0):.0f} tok/s {time.time()-t0:.0f}s',flush=True); run=[]; rrun=[]
    if step%A.eval_every==0 or last:
        save(O/f'{A.name}.safetensors'); shutil.copyfile(O/f'{A.name}.safetensors',O/f'{A.name}_{step}.safetensors'); r=ev(f'step {step}',last); hist.append({'step':step,**r}); (O/f'{A.name}.json').write_text(json.dumps({'args':{k:str(v) for k,v in vars(A).items()},'history':hist}))
    if A.until_flat and (step%A.eval_every==0 or last):
        d=flat.check(score(r)); print(f'step {step}: {d}, {flat.note}, learning rate x{flat.lr:.2f}',flush=True)
        if d=='best': save(O/f'{A.name}_best.safetensors')
        if d in('cut','stop') or last:
            z=mx.load(str(O/f'{A.name}_best.safetensors'))
            for k in keys: n=f'{k[0]}.{k[1]}'; P[k]=[z[n+'.u'].astype(mx.float32),z[n+'.s'],z[n+'.d']]; M[k]=[mx.zeros(P[k][j].shape) for j in(0,0,1,1)]
            if A.router: RW=[z[f'{i}.router'] for i in range(24)]; RM=[[mx.zeros(w.shape)]*2 for w in RW]; routers()
            refresh(); since=step
        if d=='stop' or last: save(O/f'{A.name}.safetensors'); print(f'stopped at step {step}, kept the best check',flush=True); break
    if last: break
