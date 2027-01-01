"""Rounds a model's own dense weights to plain 2-bit codes, without training, for ink-tool pack --dense s2 --dense-weights.

  round_dense.py MODEL.gguf SCALES.s2w OUT.s2w

The same rounding as "2-bit, untrained" in ../train_dense_2bit.py. Only the column scales are taken from SCALES.s2w: they come from activation
sizes, not from training. Prints how close its weights are to the model's, and as a control the same for SCALES.s2w's own weights.
"""
import sys,pathlib,numpy as np
sys.path.insert(0,'tools')
import mlx.core as mx
from export_neo_gguf import read_gguf_raw_kvs_and_tensors
from tq15_codec import fwht128_mx
src,ref,out=map(pathlib.Path,sys.argv[1:4]); assert not out.exists(),out
_,at,_,ts=read_gguf_raw_kvs_and_tensors(src); g=np.memmap(src,np.uint8,'r'); T={n:(d,at+o) for n,d,t,o in ts if t==8}
NAMES='attn_q attn_k attn_v attn_rel attn_gate attn_sink_proj attn_output attn_k_conv_proj attn_v_conv_proj'.split(); UNIT=np.dtype([('d','<f2',4),('b','<u2',(16,4))])
code=lambda u: 2*mx.clip(mx.floor(u/2),-2,1)+1
def fit(R):   # one refitted scale per 128 weights
    d=mx.sqrt(mx.mean(R*R,axis=1,keepdims=True))*.4979
    for _ in range(2): q=code(R/d); d=(R*q).sum(1,keepdims=True)/(q*q).sum(1,keepdims=True)
    return d
E=np.zeros(3)
with open(ref,'rb') as f,open(out,'wb') as o:
    assert f.read(8)==b'INKS2W01'; o.write(b'INKS2W01')
    for l in range(24):
        for n in NAMES:
            t=T.get(f'blk.{l}.{n}.weight')
            if t is None: assert 'conv_proj' in n,(l,n); continue
            (c,r),p=t; b=np.asarray(g[p:p+r*c//32*34]).reshape(-1,34); w=mx.array(b[:,2:].view(np.int8).astype(np.float32)*b[:,:2].copy().view('<f2').astype(np.float32)).reshape(r,c)
            inv=np.fromfile(f,'<f4',c); old=np.fromfile(f,UNIT,r//4*(c//128)).reshape(r//4,-1); R=fwht128_mx(w/mx.array(inv)).reshape(-1,128); d=fit(R); q=code(R/d)
            u=np.zeros(old.shape,UNIT); u['d']=np.array(d).reshape(r//4,4,-1).transpose(0,2,1)
            z=np.array((q+3)/2).astype(np.uint16).reshape(r,c//128,16,8); u['b']=(z<<(2*np.arange(8,dtype=np.uint16))).sum(-1).astype(np.uint16).reshape(r//4,4,-1,16).transpose(0,2,3,1)
            o.write(inv.tobytes()+u.tobytes())
            def plain(u): x=((u['b'].transpose(0,3,1,2).reshape(r,-1,16)[...,None]>>(2*np.arange(8,dtype=np.uint16)))&3).astype(np.float32)*2-3; return mx.array((x.reshape(r,-1,128)*u['d'].astype(np.float32).transpose(0,2,1).reshape(r,-1,1)).reshape(-1,128))
            E+=[(R*R).sum().item(),((R-plain(u))**2).sum().item(),((R-plain(old))**2).sum().item()]
    assert not f.read(1)
print(f'{out}: error {10*np.log10(E[0]/E[1]):.1f} dB below the weights; {ref.name} against the same weights {10*np.log10(E[0]/E[2]):.1f} dB')
