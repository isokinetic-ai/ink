#!/usr/bin/env python3
"""Make and check the inputs of the T3 dense format (3.125 bpw, `ink-tool pack --dense t3`).

  codebook                 retrain the pair table and compare it with T3_LUT_U16 in the kernels
  rms [OUT]                measure the attention inputs' activation sizes (default tools/luts/dense_act_rms.f16)
  check MODEL.gguf [INKX]  decode a T3 sidecar independently of the engine and report the weight error

Run from the repository root with the MLX Python. `rms` needs training_data/track_b and about 50 GB of memory.
"""
import pathlib,re,struct,sys,numpy as np
sys.path.insert(0,'tools')
import mlx.core as mx

# Circular trellis: two weights per step, K bits per step, S state bits, table 2^(K+S) pairs (antipodal)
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
def kernel_lut():
    t=pathlib.Path('Sources/Ink/ink_kernels_metal.h').read_text(); t=t[t.index('T3_LUT_U16[512]'):]; t=t[:t.index('};')]
    v=np.array([int(x,16) for x in re.findall(r'0x([0-9a-f]{4})u',t)],np.uint16).view(np.float16).astype(np.float32).reshape(512,2)
    return np.concatenate([v,-v])
def codebook():
    lut,db=train(6,4,it=60); d=np.abs(lut-kernel_lut()).max()
    print(f'{db:.2f} dB on Gaussian input, largest difference from the kernels {d:.4f}')
def rms(out='tools/luts/dense_act_rms.f16'):
    import mlx.nn as nn,mlx_lm,omlx.patches.inkling2 as i2
    from prune_experts import default_mlx_model_dir,load_ragged_npz
    i2.apply_inkling2_patch(); m,_=mlx_lm.load(str(default_mlx_model_dir())); ca,_=load_ragged_npz(pathlib.Path('training_data/track_b/calib_seqs.npz'))
    class Tap(nn.Module):
        def __init__(s,f,w): super().__init__(); s.f=f; s._s=[mx.zeros(w),0]
        def __call__(s,x): s._s[0]=s._s[0]+(x.astype(mx.float32)**2).reshape(-1,x.shape[-1]).mean(0); s._s[1]+=1; return s.f(x)
    taps=[]
    for l in m.layers:
        l._pre_compiled,l._post_compiled=l._pre,l._post
        for a in('top_k','k','num_experts_per_tok'):
            if hasattr(l.mlp,a): setattr(l.mlp,a,4)
        for a in(['in_proj','o_proj'] if l.attn.sliding else ['q_proj','k_proj','v_proj','o_proj']):
            taps.append(Tap(getattr(l.attn,a),3072 if a=='o_proj' else 2304)); setattr(l.attn,a,taps[-1])
    for i in range(0,len(ca),4): mx.eval(m(mx.array(ca[i][:-1][None])),[t._s[0] for t in taps])
    r=np.concatenate([np.array(mx.sqrt(t._s[0]/t._s[1]+1e-12)) for t in taps]).astype(np.float16); r.tofile(out); print(out,r.size,'values from',r.min(),'to',r.max())
def check(gguf,inkx=None):
    from export_neo_gguf import read_gguf_raw_kvs_and_tensors
    _,base,_,ts=read_gguf_raw_kvs_and_tensors(pathlib.Path(gguf)); T={n:(d,o) for n,d,t,o in ts}; g=np.memmap(gguf,np.uint8,'r'); f=np.memmap(inkx or gguf+'.inkx',np.uint8,'r')
    h=bytes(f[:16384]); at=24+5*24*8; off=np.frombuffer(h,np.uint64,216,at).reshape(24,9); size=np.frombuffer(h,np.uint64,216,at+1728).reshape(24,9)
    if h[:8]!=b'INKX0005' or struct.unpack_from('<I',h,at+3456)[0]!=4: sys.exit('not a T3 sidecar')
    lut=kernel_lut(); H=np.ones((1,1),np.float32)
    while len(H)<128: H=np.block([[H,H],[H,-H]])
    H/=128**.5; worst=99
    for i in range(24):
        e=n=0
        for d,name in enumerate(['q','k','v','rel','gate','sink_proj','output','k_conv_proj','v_conv_proj']):
            if not size[i,d]: continue
            (c,r),o=T[f'blk.{i}.attn_{name}.weight']; a=np.array(g[base+o:base+o+c//32*34*r]).reshape(-1,34); A=(a[:,:2].copy().view(np.float16).astype(np.float32)*a[:,2:].view(np.int8)).reshape(r,c)
            raw=np.array(f[int(off[i,d]):int(off[i,d]+size[i,d])]); inv=raw[:c*4].view(np.float32); u=raw[c*4:].reshape(r//4,c//128,200)
            s=u[:,:,:8].copy().view(np.float16).astype(np.float32); b=u[:,:,8:].copy().view(np.uint16).reshape(r//4,c//128,24,4).astype(np.uint32); W=np.empty((r//4,c//128,4,128),np.float32)
            for t in range(64):
                p=6*(63-t); x=((b[:,:,p>>4]|(b[:,:,((p>>4)+1)%24]<<16))>>(p&15))&1023; W[...,2*t:2*t+2]=lut[x]*s[...,None]
            W=(W@H).transpose(0,2,1,3).reshape(r,c)*inv; e+=((A-W)**2).sum(dtype=np.float64); n+=(A*A).sum(dtype=np.float64)
        db=-10*np.log10(e/n); worst=min(worst,db); print(f'layer {i:2d} {db:.2f} dB',flush=True)
    if worst<14: sys.exit('weight error is too large')
if __name__=='__main__':
    c={'codebook':codebook,'rms':rms,'check':check}.get(sys.argv[1] if len(sys.argv)>1 else '')
    if not c: sys.exit(__doc__)
    c(*sys.argv[2:])
