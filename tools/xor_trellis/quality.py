"""Reply quality of expert formats in the full model: Neo S2 dense weights, top-4 routing, KL to the unquantized top-8 model.

  quality.py calibrate      input statistics of every expert (once)
  quality.py score hot300:q10+c,q125+c   the 300 most damaging experts of a saved format in another saved one
  quality.py score bits:FILE.json   the bits per expert that choose_bits.py wrote (--save keeps the mix, for to_gguf.py)
  quality.py score NAMES [--save] [--dense=FILE.s2w | --dense=original]
  quality.py score NAMES --pack   also writes experts_NAME.inkq, the stored bits for ink-tool pack --experts
                            --save keeps the experts for train_dense_2bit.py --experts DIR.   e.g. tq15 tq15+c x15p3+c  ("+c" uses the statistics while compressing); formats are in FORMATS
Run from the repository root with the MLX Python. Needs the training_data that train_dense_2bit.py uses.
"""
import sys,time,json,pathlib,collections,numpy as np
sys.path[:0]=['tools','tools/xor_trellis']
import mlx.core as mx, mlx.nn as nn, mlx_lm
import omlx.patches.inkling2 as i2
from omlx.patches.inkling2 import kernels as ik
from omlx.patches.inkling2.model import _softcapped_swiglu
from prune_experts import default_mlx_model_dir,load_ragged_npz
from tq15_codec import fwht128_mx
import eval_sub2bit as E
from codec import *
from formats import FORMATS
SAVE='--save' in sys.argv; PACK='--pack' in sys.argv; DENSE=next((a[8:] for a in sys.argv if a.startswith('--dense=')),'dense_2bit/recheck.s2w'); sys.argv=[a for a in sys.argv if a[:2]!='--']
O=pathlib.Path('eval_runs/xor_trellis'); O.mkdir(parents=True,exist_ok=True); TD=pathlib.Path('training_data'); t0=time.time(); say=lambda *a:print(f'[{time.time()-t0:5.0f}s]',*a,flush=True)
def mix(b,p,query,scale): s=mx.stack([*b,p],axis=-2); return mx.softmax((s@query.T)*scale,axis=-2,precise=True).swapaxes(-1,-2)@s
seen=None
def route(logits,bias,k,scale):
    s=mx.sigmoid(logits); i=mx.argpartition(-(s+bias),kth=k-1,axis=-1)[...,:k]
    if seen is not None: seen.append(i)
    w=mx.take_along_axis(s,i,axis=-1); return i,w/(w.sum(-1,keepdims=True)+1e-20)*scale
i2.apply_inkling2_patch(); ik.attn_res_mix=mix; ik.route_topk=route; ik._use_flash=lambda *a,**k:False; mx.set_cache_limit(4<<30)
m,_=mlx_lm.load(str(default_mlx_model_dir()))
for l in m.layers: l._pre_compiled,l._post_compiled=l._pre,l._post
def top_k(k):
    for l in m.layers: l.mlp.top_k=k
def logp(s): x=m(mx.array(s[:-1][None]))[0].astype(mx.float32); return x-mx.logsumexp(x,-1,keepdims=True)
npz=lambda p:np.load(TD/p)
def seqbin(p):
    a=np.fromfile(TD/p,dtype=np.int32); o=[]; j=1
    for _ in range(a[0]): n=int(a[j]); o.append(a[j+1:j+1+n]); j+=1+n
    return o
def traces(f,key,per,seed=0):
    z=npz(f); off=z['offsets']; g=collections.defaultdict(list)
    for i in np.random.default_rng(seed).permutation(len(off)-1):
        t=str(z[key][i]); t=t.split('_')[2] if key=='tasks' else t
        if len(g[t])<per: g[t].append(i)
    p=sorted(i for v in g.values() for i in v); return p,[(z['tokens'][off[i]:off[i+1]].astype(np.int32),z['loss_mask'][off[i]:off[i+1]][1:].astype(np.float32)) for i in p]
def s2_dense():
    if DENSE=='original': return   # unbiased between expert formats: the 2-bit weights were trained around one of them
    unit=np.dtype([('d','<f2',4),('b','<u2',(16,4))])
    with open(TD/DENSE,'rb') as f:
        assert f.read(8)==b'INKS2W01'
        for l in m.layers:
            a=l.attn; parts=([('in_proj',n) for n in (3072,1024,1024,384,3072,24)]+[('o_proj',2304)] if a.sliding else list(zip('q_proj k_proj v_proj q_proj q_proj q_proj o_proj k_proj v_proj'.split(),(3072,1024,1024,384,3072,24,2304,32,32)))); d={}
            for n,r in parts:
                c=3072 if n=='o_proj' else 2304; inv=np.fromfile(f,'<f4',c); u=np.fromfile(f,unit,r//4*(c//128)).reshape(r//4,-1); w=u['b'].transpose(0,3,1,2).reshape(r,-1,16)
                q=((w[...,None]>>(2*np.arange(8,dtype=np.uint16)))&3).reshape(r,-1,128); d.setdefault(n,[]).append((fwht128_mx(((mx.array(q).astype(mx.float32)*2-3)*mx.array(u['d'].transpose(0,2,1).reshape(r,-1,1))).reshape(r,c))*mx.array(inv)).astype(mx.bfloat16))
            for n,ws in d.items(): p=nn.Linear(2,2,bias=False); p.weight=mx.concatenate(ws); mx.eval(p.weight); setattr(a,n,p)
        assert not f.read(1)
def orig(proj,a,b):
    p=type('P',(),dict(weight=proj.weight[a:b],scales=proj.scales[a:b],get=lambda s,k:None if proj.get(k) is None else proj[k][a:b],group_size=proj.group_size,bits=proj.bits,mode=proj.mode,global_scale=proj.global_scale[a:b] if proj.mode=='nvfp4' else None))(); return E.dequant_expert_proj_mx(p)
H,I=2304,1152
if sys.argv[1]=='calibrate':
    s2_dense(); top_k(4); r=np.random.default_rng(7)
    ca,_=load_ragged_npz(TD/'track_b/calib_seqs.npz'); held=set(range(1,len(ca),12)); T=[ca[i] for i in range(len(ca)) if i not in held][:60]+seqbin('neo_dflash2_v4_full_k4/train.seqbin')[:60]+[s for s,_ in traces('verified_v3/inkling/train.npz','tasks',5)[1]]
    T=[s[:3072] for s in T]; say(len(T),'texts',sum(map(len,T)),'tokens'); st={}
    class Tap:
        def __init__(s,e,i): s.e=e; s.a=mx.zeros((H,H)); s.b=[mx.zeros((I,I)) for _ in range(128)]; s.n=np.zeros(128); st[i]=s
        def __call__(s,x,ids,w):
            e=s.e; k=ids.shape[1]; f=ids.flatten(); o=mx.argsort(f); row=o//k; idx=f[o]; y=e.w13(x[row,None,:],idx,True); q=e.w13.post_scale(idx)
            if q is not None: y=y*q[:,None,None].astype(y.dtype)
            act=_softcapped_swiglu(y[...,0::2],y[...,1::2],e._gcap,e._ucap); z=e.w2(act,idx,True); q=e.w2.post_scale(idx)
            if q is not None: z=z*q[:,None,None].astype(z.dtype)
            ww=w.flatten()[o]; z=z[mx.argsort(o)].reshape(len(x),k,-1); xf=x.astype(mx.float32)*mx.sqrt((w*w).sum(-1,keepdims=True)); s.a=s.a+xf.T@xf
            A=act[:,0].astype(mx.float32)*ww[:,None]; ii=np.array(idx); lo=np.searchsorted(ii,np.arange(129))
            for j in np.nonzero(np.diff(lo))[0]: c=A[int(lo[j]):int(lo[j+1])]; s.b[int(j)]=s.b[int(j)]+c.T@c
            s.n+=np.diff(lo); out=(z.astype(mx.float32)*w[...,None]).sum(1).astype(x.dtype); mx.eval(out,s.a,s.b); return out
    for i,l in enumerate(m.layers): e=l.mlp.experts; l.mlp.pop('experts',None); object.__setattr__(l.mlp,'experts',Tap(e,i))
    for n,s in enumerate(T):
        mx.eval(m.model(mx.array(s[:-1][None])))
        if n%20==0: mx.clear_cache(); say(n,f'{mx.get_active_memory()/1e9:.0f} GB')
    for i,s in st.items(): mx.save_safetensors(str(O/f'stats{i}.safetensors'),dict(a=s.a,b=mx.stack(s.b),n=mx.array(s.n.astype(np.float32))))
    say('saved',int(min(s.n.min() for s in st.values())),'fewest uses',float(np.median([np.median(s.n) for s in st.values()])),'median'); sys.exit()
# --- compression. Rows are rotated in 128-column blocks; e L = whitened error, so later blocks absorb earlier blocks' errors
B128=128
def factor(h,damp):   # h [n,C,C] -> L with identity diagonal blocks, h = L D L'
    C=h.shape[-1]; h=np.asarray(h,np.float64); d=np.einsum('nii->ni',h).mean(1); h=h+np.eye(C)*(damp*d+1e-12)[:,None,None]
    c=np.linalg.cholesky(h); L=np.zeros(h.shape,np.float32)
    for a in range(0,C,128): L[:,:,a:a+128]=c[:,:,a:a+128]@np.linalg.inv(c[:,a:a+128,a:a+128])
    return mx.array(L)
def rot2(h): return fwht128_mx(fwht128_mx(h).swapaxes(-1,-2))
def squeeze(W,code,L=None,Z=None):   # W [n,R,C]; L [n or 1,C,C]; Z column scales [n or 1,C]
    n,R,C=W.shape; X=fwht128_mx(W*Z[:,None] if Z is not None else W)
    if L is None: Q=code(X.reshape(-1,128)).reshape(X.shape)
    else:
        Q=[None]*(C//128); Er=mx.zeros(X.shape)
        for k in reversed(range(C//128)):
            a=k*128; t=X[:,:,a:a+128]
            if a+128<C: t=t+mx.concatenate(err,axis=2)@L[:,a+128:,a:a+128] if k<C//128-1 else t
            q=code(t.reshape(-1,128)).reshape(n,R,128); Q[k]=q; err=[X[:,:,a:a+128]-q]+(err if k<C//128-1 else []); mx.eval(q,err[0])
        Q=mx.concatenate(Q,axis=2)
    Q=fwht128_mx(Q); return Q/Z[:,None] if Z is not None else Q
def setup(i,which,W,ex,damp=.01,prior=300.):   # column scales and factors for experts ex=(a,b)
    z=STATS[i]; a,b=ex
    if which=='w13': h=z['a'][None]; h=h/h.shape[-1]
    else:
        h=z['b'][a:b]; u=z['n'][a:b]; d=mx.diagonal(h,axis1=1,axis2=2); avg=mx.where(u[:,None]>0,d/mx.maximum(u,1)[:,None],1.); m0=avg.mean(1,keepdims=True); h=h/mx.maximum(u,1)[:,None,None]; k=(prior/(u+prior))[:,None]
        dg=(1-k)*avg+k*m0; I_=mx.eye(I); h=h*(1-k)[...,None]; h=h+I_*(dg-mx.diagonal(h,axis1=1,axis2=2))[:,None]
    r=mx.sqrt(mx.diagonal(h,axis1=1,axis2=2)); r=mx.maximum(r,.05*r.mean(1,keepdims=True)); w=mx.sqrt((W*W).mean((0,1) if which=='w13' else 1)).reshape(1 if which=='w13' else b-a,-1); s=mx.sqrt(r/(w+1e-12)); s=s/mx.exp(mx.log(s).mean(1,keepdims=True)); s=mx.clip(s,.25,4)
    hz=h/s[:,:,None]/s[:,None,:]; return s,factor(np.array(rot2(hz)),damp)
# calibration recipes: on, gate/up only, damping, pseudo-uses that pull a rarely used expert's statistics towards plain variances
CAL={'':(0,0,0,0),'c':(1,0,.01,300),'g':(1,1,.01,0),'h':(1,0,.1,3000),'i':(1,1,.1,0),'j':(1,0,.3,10000)}
def pack_blocks(kept,code,Z,rows,C,down):   # [n experts] of what the engine reads: units of four rows, then the inverse column scales
    n=len(Z); SB=C//128; K,V=code.K,code.V; nw=128//V//32; T=128//V; sh=mx.arange(32,dtype=mx.uint32); D,B=[None]*SB,[None]*SB
    for sb,(c,g) in zip(reversed(range(SB)),kept):   # squeeze goes from the last column block to the first
        d=mx.round((mx.log2(g)+SCALE0)*16); lo,hi=d.min().item(),d.max().item(); assert lo>=0 and hi<=255,('row scale out of range',lo,hi); D[sb]=d.astype(mx.uint8).reshape(n,2304)
        c=c.astype(mx.uint32).reshape(n,2304,32,nw); B[sb]=mx.stack([(((c[...,w]>>i)&1)<<sh).sum(-1) for i in range(K) for w in range(nw)],axis=-1).astype(mx.uint32)
    D,B=mx.stack(D,2),mx.stack(B,2); u=mx.arange(0,2304,4)[:,None]; r=mx.concatenate([u,u+2,u+1,u+3],1) if not down else u+mx.arange(4)[None]   # gate j, gate j+1, up j, up j+1
    D=mx.pad(D[:,r].transpose(0,1,3,2),((0,0),(0,0),(0,-SB%4),(0,0))); B=B[:,r].transpose(0,1,3,4,2); z=mx.clip(mx.round((2-mx.log2(Z))*63.75),0,255).astype(mx.uint8); mx.eval(D,B,z); D,B,z=map(np.array,(D,B,z))
    return [np.concatenate([D[e].reshape(576,-1),B[e].astype('<u4').reshape(576,-1).view(np.uint8)],1).tobytes()+z[min(e,len(z)-1)].tobytes() for e in range(n)]
SCALE0=12   # a stored row scale d stands for 2^(d/16-SCALE0)
def install(name):
    f,_,o=name.partition('+'); cal,only,damp,prior=CAL[o]; cg,cd=FORMATS[f](); num=den=0; O2=[0,0]; PK=None
    if PACK: import struct; PK=open(O/f'experts_{name}.inkq','wb'); PK.write(b'\0'*64)
    for i,l in enumerate(m.layers):
        for which,code in(('w13',cg),('w2',cd)):
            src=SRC_[i][which]; out=[]; n=16; Wall=None; parts=[] if which=='w13' else parts; mine=[]
            if cal and which=='w13': s,L=setup(i,which,mx.concatenate([orig(src,j,j+4) for j in range(0,128,16)]),(0,128),damp,prior)
            use=cal and not(only and which=='w2')
            for j in range(0,128,n):
                W=orig(src,j,j+n); 
                if use and which=='w2': s,L=setup(i,which,W,(j,j+n),damp,prior)
                if PK: assert use; code.keep=[]
                Q=squeeze(W,code,L if use else None,s if use else None); q=mx.quantize(Q,group_size=32,bits=8); e=W-Q; h=STATS[i]['a'] if which=='w13' else None
                a_=(e*e).sum(); b_=(W*W).sum()
                if h is not None: e1=e.reshape(-1,H)[::7]; w1=W.reshape(-1,H)[::7]; c_=((e1@h)*e1).sum()/((w1@h)*w1).sum(); mx.eval(c_); O2[0]+=c_.item(); O2[1]+=1
                mx.eval(q,a_,b_); num+=a_.item(); den+=b_.item(); out.append(q)
                if PK: mine+=pack_blocks(code.keep,code,mx.broadcast_to(s,(n,s.shape[1])),2304,W.shape[2],which=='w2'); code.keep=None
            if PK:
                if which=='w13': parts=mine
                else:
                    for a_,b_ in zip(parts,mine): PK.write(a_); PK.write(b_)
            p=getattr(l.mlp.experts,which); p.weight,p.scales,p.biases=(mx.concatenate([x[t] for x in out]) for t in range(3)); p.mode,p.bits,p.group_size='affine',8,32; p.pop('global_scale',None); mx.eval(p.parameters()); mx.clear_cache()
            if SAVE: (O/f'experts_{name}').mkdir(exist_ok=True); mx.save_safetensors(str(O/f'experts_{name}'/f'{which}_{i}.safetensors'),dict(weight=p.weight,scales=p.scales,biases=p.biases))
    if PK:   # header: magic, code of gate and up, code of down (stored bits per weight x 100), bytes of each part, layers, experts
        PK.seek(0); PK.write(b'INKXOR01'+struct.pack('<6I',round(100*cg.K/cg.V),round(100*cd.K/cd.V),len(parts[0]),len(mine[0]),24,128)); PK.close()
    size=(cg.bits*2+cd.bits)/3+(16*I/(3*I*H) if cal else 0); say(f'{name}: {size:.3f} bits, weights {10*np.log10(den/num):.2f} dB, gate/up outputs {-10*np.log10(O2[0]/O2[1]):.2f} dB'); return size
def blend(name):   # hot300:q10+c,q125+c -> the 300 experts that cause most error use the second, saved, format; rand300 is the control
    how,_,fs=name.partition(':'); lo,hi=fs.split(','); N=int(how.lstrip('hotrand')); T=[]; score=np.zeros((24,128))
    get=lambda f,w,i:mx.load(str(O/f'experts_{f}'/f'{w}_{i}.safetensors')); dq=lambda t,a,b:mx.dequantize(t['weight'][a:b],t['scales'][a:b],t['biases'][a:b],group_size=32,bits=8).astype(mx.float32)
    for i in range(24):
        T.append({w:get(lo,w,i) for w in('w13','w2')}); a_=STATS[i]['a']/mx.trace(STATS[i]['a'])
        for j in range(0,128,8):
            W=orig(SRC_[i]['w2'],j,j+8); b_=STATS[i]['b'][j:j+8]; d=W-dq(T[i]['w2'],j,j+8); e=((W@b_)*W).sum((1,2)); r=((d@b_)*d).sum((1,2)); V=orig(SRC_[i]['w13'],j,j+8); d=V-dq(T[i]['w13'],j,j+8); g=((d@a_)*d).sum((1,2))/((V@a_)*V).sum((1,2)); x=r+e*g; mx.eval(x); score[i,j:j+8]=np.array(x)
    R_=np.sort(-score.ravel()).cumsum(); say(f'{N} experts cause {100*R_[N-1]/R_[-1]:.0f}% of the measured error')
    pick=np.argsort(-score.ravel())[:N] if how[0]=='h' else np.random.default_rng(0).permutation(3072)[:N]; m_=np.zeros(3072,bool); m_[pick]=1; m_=m_.reshape(24,128); (O/'hot_experts.json').write_text(json.dumps([[int(x//128),int(x%128)] for x in np.argsort(-score.ravel())])); 
    for i,l in enumerate(m.layers):
        k=mx.array(m_[i])[:,None,None]
        for w in('w13','w2'):
            h=get(hi,w,i); p=getattr(l.mlp.experts,w)
            for n in('weight','scales','biases'): setattr(p,n,mx.where(k,h[n],T[i][w][n]))
            p.mode,p.bits,p.group_size='affine',8,32; p.pop('global_scale',None); mx.eval(p.parameters())
        T[i]=None
    z=json.loads(R.read_text()); bits=[next(v['bits'] for q,v in z.items() if q.split('@')[0]==f) for f in(lo,hi)]; say('hot experts per layer',m_.sum(1).tolist()); return bits[0]+(bits[1]-bits[0])*N/3072
BIAS=[l.mlp.router_bias for l in m.layers]
def mixed(name):   # bits:FILE.json. Needs the formats saved; "q4" is the original, "0" is never routed to
    z=json.loads(pathlib.Path(name[5:]).read_text()); pick=np.array(z['pick']); F=z['formats']; full=dict(q10='q10+c',q125='q125+c',x15p2='x15p2+c',x15p3='x15p3+c',tq15='tq15',x20='x20+c'); bits=dict(q10=1.065,q125=1.315,x15p2=1.565,x15p3=1.565,tq15=1.627,x20=2.065,q4=4.5); D=O/('experts_'+pathlib.Path(name[5:]).stem)
    if SAVE: D.mkdir(exist_ok=True); (D/'removed.json').write_text(json.dumps([np.nonzero(pick[i]==F.index('0'))[0].tolist() if '0' in F else [] for i in range(24)]))
    for i,l in enumerate(m.layers):
        off=mx.array(pick[i]==F.index('0')) if '0' in F else mx.zeros(128,mx.bool_); assert off.sum().item()<=120,'a layer needs 8 experts'
        l.mlp.router_bias=mx.where(off,-1e9,BIAS[i])
        for w in('w13','w2'):
            q=None
            for n,f in enumerate(F):
                if f=='0' or not (pick[i]==n).any(): continue
                if f=='q4': c=[mx.quantize(orig(SRC_[i][w],j,j+16),group_size=32,bits=8) for j in range(0,128,16)]; t={k:mx.concatenate([x[v] for x in c]) for v,k in enumerate(('weight','scales','biases'))}
                else: t=mx.load(str(O/f'experts_{full[f]}'/f'{w}_{i}.safetensors'))
                k=mx.array(pick[i]==n)[:,None,None]; q={a:mx.where(k,t[a],q[a] if q else mx.zeros_like(t[a])) for a in t}; mx.eval(q)
            p=getattr(l.mlp.experts,w)
            for a in q: setattr(p,a,q[a])
            p.mode,p.bits,p.group_size='affine',8,32; p.pop('global_scale',None); mx.eval(p.parameters())
            if SAVE: mx.save_safetensors(str(D/f'{w}_{i}.safetensors'),q)
        mx.clear_cache()
    n=[int((pick==j).sum()) for j in range(len(F))]; say(dict(zip(F,n))); return sum(bits.get(f,0)*c for f,c in zip(F,n))/3072
class Src:
    def __init__(s,p): s.d={k:p[k] for k in('weight','scales','biases','global_scale') if p.get(k) is not None}; s.mode,s.bits,s.group_size=p.mode,p.bits,p.group_size
    def __getattr__(s,k): return s.__dict__['d'][k]
    def get(s,k): return s.d.get(k)
    def __getitem__(s,k): return s.d[k]
# --- texts: the ones train_dense_2bit.py scores on (under 5% overlap with its training data)
f=O/'sets.npz'
if not f.exists():
    vf,vt=traces('verified_v3/inkling/test.npz','tasks',2); hf,ht=traces('iq2_teacher/selected/harness_seqs.npz','domains',6); ch=[(s[:769],None) for s in seqbin('neo_dflash2_v4_full_k4/val.seqbin')[0:60:2]]; va,_=load_ragged_npz(TD/'track_b/val_yardstick.npz'); top_k(8); out=[]
    for n,ss in(('code',vt),('harness',ht),('chat',ch),('mixed',[(s,None) for s in va])):
        for s,k in ss: s=s[:3073]; q=logp(s); j=mx.argpartition(-q,kth=63,axis=-1)[:,:64]; v=mx.take_along_axis(q,j,axis=-1); mx.eval(j,v); out.append((n,s,np.array(j),np.array(v),np.ones(len(s)-1,np.float32) if k is None else k[:len(s)-1]))
    np.savez(f,n=np.array([x[0] for x in out]),l=np.array([len(x[1]) for x in out]),s=np.concatenate([x[1] for x in out]),j=np.concatenate([x[2] for x in out]).astype(np.int32),v=np.concatenate([x[3] for x in out]),k=np.concatenate([x[4] for x in out]))
z=dict(np.load(f)); a=np.cumsum([0,*z['l']]); b=np.cumsum([0,*(z['l']-1)]); SETS=[(str(z['n'][i]),z['s'][a[i]:a[i+1]],mx.array(z['j'][b[i]:b[i+1]]),mx.array(z['v'][b[i]:b[i+1]]),z['k'][b[i]:b[i+1]]) for i in range(len(z['l']))]
say(len(SETS),'texts',int(b[-1]),'tokens')
def misses(routes,slots):   # least recently used cache; all texts of a kind in a row, after a warm-up quarter
    sch=[a for a,_ in m.model._schedule]; c=collections.OrderedDict(); n=miss=0; tot=sum(map(len,routes))
    for r in routes:
        for row in r:
            n+=1
            for l,e4 in zip(sch,row):
                for e in e4:
                    k=l*128+int(e)
                    if k in c: c.move_to_end(k)
                    else:
                        c[k]=1; miss+=n>tot//4
                        if len(c)>slots: c.popitem(last=False)
    return miss/(n-tot//4)
def ev(name,size):
    global seen
    rt=[]
    r=collections.defaultdict(list)
    for n,s,j,v,k in SETS:
        seen=[] if n=='code' else None; p=logp(s); q=mx.take_along_axis(p,j,axis=-1); kl=(mx.exp(v)*(v-q)).sum(-1); top=(mx.argmax(p,-1)==mx.take_along_axis(j,mx.argmax(v,-1)[:,None],1)[:,0]); kk=mx.array(k); x=mx.stack([(kl*kk).sum(),(top*kk).sum(),kk.sum()]); mx.eval(x,seen or [])
        if seen: rt.append(np.array(mx.stack(seen,1)).astype(np.uint8))
        seen=None; r[n].append(np.array(x).tolist())
    res=json.loads(R.read_text()) if R.exists() else {}; res[name]=dict(bits=size,**r); R.write_text(json.dumps(res)); b0=res.get('tq15'); msg=[]
    for n,x in r.items():
        x=np.array(x); g=f'{n} {x[:,0].sum()/x[:,2].sum():.4f} top1 {100*x[:,1].sum()/x[:,2].sum():.1f}'
        if b0 and name!='tq15': y=np.array(b0[n]); d=x[:,0]/x[:,2]-y[:,0]/y[:,2]; g+=f' ({d.mean():+.4f}±{d.std()/len(d)**.5:.4f})'
        msg.append(g)
    mb=1.617*size/1.625; M=[(g,misses(rt,int(g*1000/mb))) for g in(3.1,1.6,.95)]; say(f'{name:16s}',' | '.join(msg),'| misses a token, MB read: '+', '.join(f'{g} GB {x:.2f} {x*mb:.1f}' for g,x in M)); mx.clear_cache()
R=O/'scores.json'; s2_dense(); top_k(4); SRC_=[{w:Src(getattr(l.mlp.experts,w)) for w in('w13','w2')} for l in m.layers]; STATS=[mx.load(str(O/f'stats{i}.safetensors')) for i in range(24)] if (O/'stats23.safetensors').exists() else None
for n in sys.argv[2:]:
    if n=='original': ev(n,4)
    else: [setattr(l.mlp,'router_bias',b) for l,b in zip(m.layers,BIAS)]; size=mixed(n) if n[:5]=='bits:' else blend(n) if ':' in n else install(n); ev(n+('' if 'recheck' in DENSE else '@'+pathlib.Path(DENSE).stem),size)
