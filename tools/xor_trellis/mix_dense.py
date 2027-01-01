"""Mixes 2-bit and 4-bit dense weights in one model, to find which layers need 4 bits. Only for quality tests, not for speed.

  mix_dense.py MODEL.gguf WEIGHTS.s2w OUT                    once: OUT.2 and OUT.4, every dense tensor rounded to each format
  mix_dense.py --apply OUT.2 OUT.4 MODEL.gguf FOUR           writes them into a copy of the model (plain Python)

Both are stored as the 8-bit weights the GGUF already has, whose own rounding is far smaller. Then: ink-tool pack MODEL.gguf --dense q8
--experts MIX.inkm, and serve with --dense q8. FOUR names what gets 4 bits, the rest gets 2: all, none, or a comma-separated list of
layers (0-5), tensors (gate), or both (gate@0-5).
"""
import sys,struct
NAMES='q k v rel gate sink_proj output k_conv_proj v_conv_proj'.split()
def chosen(spec,l,n):
    for s in spec.split(','):
        if s in('all','none'):
            if s=='all': return True
            continue
        t,_,r=s.partition('@') if '@' in s or not s[0].isdigit() else ('','',s)
        assert not t or t in NAMES,t; a,_,b=(r or '0-23').partition('-')
        if (not t or t==n) and int(a)<=l<=int(b or a): return True
    return False
if sys.argv[1]=='--apply':
    two,four,model,spec=sys.argv[2:6]; c=[0,0]
    with open(two,'rb') as a,open(four,'rb') as b,open(model,'r+b') as g:
        while h:=a.read(24):
            assert h==b.read(24); l,i,o,n=struct.unpack('<IIQQ',h); f=chosen(spec,l,NAMES[i]); x=(a,b)[f].read(n); (b,a)[f].seek(n,1); g.seek(o); g.write(x); c[f]+=n
    print(f'{100*c[1]/sum(c):.0f}% of the dense weights at 4 bits'); sys.exit()
import pathlib,numpy as np
sys.path.insert(0,'tools')
import mlx.core as mx
from export_neo_gguf import read_gguf_raw_kvs_and_tensors
from tq15_codec import fwht128_mx
src=pathlib.Path(sys.argv[1]); _,at,_,ts=read_gguf_raw_kvs_and_tensors(src); g=np.memmap(src,np.uint8,'r'); T={n:(d,at+o) for n,d,t,o in ts if t==8}; UNIT=np.dtype([('d','<f2',4),('b','<u2',(16,4))])
half=lambda x: x.astype(mx.float16).astype(mx.float32)
def q4(w):   # as repack_q8_to_q4 in ink_engine.mm
    x=w.reshape(-1,32); m=x.min(1,keepdims=True); d=(x.max(1,keepdims=True)-m)/15; inv=lambda d: mx.where(d>0,1/mx.where(d>0,d,1),0)
    for _ in range(3):
        q=mx.clip(mx.round((x-m)*inv(d)),0,15); a=q-q.mean(1,keepdims=True); e=(a*a).sum(1,keepdims=True); nd=(a*(x-x.mean(1,keepdims=True))).sum(1,keepdims=True)/mx.maximum(e,1e-9); m=mx.where(e>0,x.mean(1,keepdims=True)-nd*q.mean(1,keepdims=True),m); d=mx.where(e>0,nd,d)
    m,d=half(m),half(d); return (mx.clip(mx.round((x-m)*inv(d)),0,15)*d+m).reshape(w.shape)
def q8(w):   # Q8_0 blocks
    x=np.array(w).reshape(-1,32); d=(np.abs(x).max(1,keepdims=True)/127).astype('<f2'); s=d.astype(np.float32); o=np.zeros((len(x),34),np.uint8); o[:,:2]=d.view(np.uint8); o[:,2:]=np.clip(np.rint(x/np.where(s>0,s,1)),-127,127).astype(np.int8).view(np.uint8)
    y=mx.array((o[:,2:].view(np.int8)*s).reshape(w.shape)); return o.tobytes(),(((y-w)**2).sum()/(w*w).sum()).item()
worst=0; E=np.zeros(3)
with open(sys.argv[2],'rb') as f,open(sys.argv[3]+'.2','wb') as two,open(sys.argv[3]+'.4','wb') as four:
    assert f.read(8)==b'INKS2W01'
    for l in range(24):
        for i,n in enumerate(NAMES):
            if (t:=T.get(f'blk.{l}.attn_{n}.weight')) is None: assert 'conv_proj' in n; continue
            (c,r),p=t; b=np.asarray(g[p:p+r*c//32*34]).reshape(-1,34); w=mx.array(b[:,2:].view(np.int8).astype(np.float32)*b[:,:2].copy().view('<f2').astype(np.float32)).reshape(r,c)
            inv=np.fromfile(f,'<f4',c); u=np.fromfile(f,UNIT,r//4*(c//128)).reshape(r//4,-1); x=((u['b'].transpose(0,3,1,2).reshape(r,-1,16)[...,None]>>(2*np.arange(8,dtype=np.uint16)))&3).astype(np.float32)*2-3
            R=mx.array((x.reshape(r,-1,128)*u['d'].astype(np.float32).transpose(0,2,1).reshape(r,-1,1)).reshape(r,c)); a=fwht128_mx(R)*mx.array(inv); z=q4(w); h=struct.pack('<IIQQ',l,i,p,r*c//32*34)
            for o,y in((two,a),(four,z)): s,e=q8(y); worst=max(worst,e); o.write(h+s)
            E+=[(w*w).sum().item(),((w-a)**2).sum().item(),((w-z)**2).sum().item()]
    assert not f.read(1)
dB=lambda x:10*np.log10(x); print(f'against the model\'s weights: 2-bit {dB(E[0]/E[1]):.1f} dB, 4-bit {dB(E[0]/E[2]):.1f} dB; 8-bit storage at worst {-dB(worst):.1f} dB')
