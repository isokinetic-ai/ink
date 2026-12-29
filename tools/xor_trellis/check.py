"""Checks a packed expert file: its bits against the experts saved for training, and the engine's kernel code against a plain product.

  check.py eval_runs/xor_trellis/experts_q10+c.inkq [eval_runs/xor_trellis/experts_q10+c]
"""
import sys,struct,pathlib,re,numpy as np
sys.path[:0]=['tools','tools/xor_trellis']
import mlx.core as mx
from codec import parity
from formats import Q10,Q125
from tq15_codec import fwht128_mx
MASKS={100:(1,1,(9,),(807,530)),125:(5,4,(1,)*5,(58,936,516,710,778,958,493,664))}; L=(.86,.48)
path=pathlib.Path(sys.argv[1]); saved=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else None
f=np.memmap(path,np.uint8,'r'); assert bytes(f[:8])==b'INKXOR01'; cg,cd,bg,bd,nl,ne=struct.unpack('<6I',f[8:32]); assert len(f)==64+nl*ne*(bg+bd)
def part(l,e,down): o=64+(l*ne+e)*(bg+bd)+(bg if down else 0); return np.array(f[o:o+(bd if down else bg)])
def unpack(raw,code,SB):   # -> rotated weights in unit order [576,4,SB*128], inverse column scales
    K,V,mem,masks=MASKS[code]; nw=128//V//32; D=(SB+3)//4*16; u=raw[:len(raw)-SB*128].reshape(576,-1); d=u[:,:D].reshape(576,-1,4)[:,:SB]
    b=u[:,D:].copy().view('<u4').reshape(576,SB,K,nw,4).transpose(0,4,1,2,3)   # unit,row,block,stream,word
    T=128//V; t=np.arange(T); bits=((b[...,t%nw]>>(t//nw).astype(np.uint32))&1).astype(np.uint32)   # ...,stream,step
    fld=[(k,0) for k in range(K)]+[(i,j+1) for i,m in enumerate(mem) for j in range(m)]; q=np.zeros((576,4,SB,128),np.float32)
    for v in range(V):
        for p in range(2):
            x=0
            for n,(i,dl) in enumerate(fld):
                if masks[v*2+p]>>n&1: x=x^np.roll(bits[...,i,:],dl,-1)
            q[...,v::V]+=(x.astype(np.float32)*2-1)*L[p]
    return (q*np.exp2(d.transpose(0,2,1)[...,None]/16.-12)).astype(np.float32).reshape(576,4,-1), np.exp2(raw[len(raw)-SB*128:]/63.75-2).astype(np.float32)
src=pathlib.Path('Sources/Ink/ink_kernels_metal.h').read_text(); cut=lambda a,b:src[src.index(a):src.index(b,src.index(a))]
core=cut('inline float4 fwht128_sg','// In-place FWHT-128')+cut('template <uint CODE> struct xor_code;','#define XOR_N(')
def kernel(raw,code,SB,X,M=8):
    head=f'#define INK_XOR_GU {code}\n'+core
    body=f'''const uint r4=threadgroup_position_in_grid.x*192u+simdgroup_index_in_threadgroup*32u+thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
     threadgroup uint xp[{M*SB*20}]; threadgroup float step[{M*SB}]; device const char*We=(device const char*)raw; device const uchar4*cols=xor_cols<{code},{SB}>(We);
     for(uint t=0;t<{M}u;t++)for(uint sb=sg;sb<{SB}u;sb+=6u)xor_split(((device const float4*)(x+t*{SB*128}u))[sb*32u+lane],cols[sb*32u+lane],xp+(t*{SB}u+sb)*20u,step[t*{SB}u+sb],lane);
     threadgroup_barrier(mem_flags::mem_threadgroup); float4 acc[{M}]; xor_rows<{code},{SB},{M}>(acc,((device const xor_unit<{code},{SB}>*)We)[r4],xp,step); for(uint t=0;t<{M}u;t++)for(uint r=0;r<4u;r++)y[t*2304u+r4*4u+r]=acc[t][r];'''
    k=mx.fast.metal_kernel(name=f'c{code}_{SB}_{M}',input_names=['raw','x'],output_names=['y'],source=body,header=head)
    return k(inputs=[mx.array(raw),X],grid=(576,1,1),threadgroup=(192,1,1),output_shapes=[(M,2304)],output_dtypes=[mx.float32])[0]
db=lambda a,b:10*np.log10((a*a).sum()/((a-b)**2).sum()); rng=np.random.default_rng(0); worst=[1e9]*3
for l,e in [(0,0),(5,17),(11,64),(16,127),(23,90)]:
    for down,code,SB in((0,cg,18),(1,cd,9)):
        raw=part(l,e,down); q,inv=unpack(raw,code,SB); W=np.array(fwht128_mx(mx.array(q)))*inv; W=W.reshape(2304,-1); r=np.arange(2304).reshape(576,4)
        if not down: u=np.arange(0,2304,4)[:,None]; r=np.concatenate([u,u+2,u+1,u+3],1)
        F=np.zeros_like(W); F[r.reshape(-1)]=W
        if saved:
            t=mx.load(str(saved/f"{('w13','w2')[down]}_{l}.safetensors")); Z=np.array(mx.dequantize(t['weight'][e],t['scales'][e],t['biases'][e],group_size=32,bits=8).astype(mx.float32)); s=db(Z,F); worst[0]=min(worst[0],s)
        X=rng.standard_normal((8,SB*128)).astype(np.float32)*np.exp(rng.standard_normal(SB*128)*.7).astype(np.float32); y=np.array(kernel(raw,code,SB,mx.array(X))); worst[1]=min(worst[1],db(X@W.T,y)); one=np.array(kernel(raw,code,SB,mx.array(X[3:4]),1)); worst[2]=min(worst[2],float((one[0]==y[3]).mean()))
print(f'{path.name}: codes {cg} and {cd}; packed against saved weights {worst[0]:.1f} dB, kernel against plain product {worst[1]:.1f} dB, one token and eight agree exactly on {100*worst[2]:.0f}% of outputs')
