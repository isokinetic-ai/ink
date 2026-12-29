"""GPU encoder for any circular trellis on 128-weight blocks: K stored bits per V weights, P bit planes per weight.

An XOR code is (K, V, P, memory per stored stream, V*P masks over state<<K | input). Plane p of weight v is the parity of
mask[v*P+p], and the weight is the sum of +-LEVELS[P][p]. A table code (today's TQ1_5) is the same machine with free values.
"""
import numpy as np, mlx.core as mx
LEVELS={1:(.8,),2:(.86,.48),3:(.80,.47,.235)}
def parity(x):
    x=np.array(x,dtype=np.uint32)
    for s in (16,8,4,2,1): x=x^(x>>s)
    return x&1
def structure(K,mem):
    """preds[S,D]: the index state<<K|input of every transition into each state"""
    nu=sum(mem); s=np.arange(1<<(nu+K)); inp=s&((1<<K)-1); st=s>>K; ns=np.zeros_like(s); sh=0
    for i,m in enumerate(mem):
        f=(st>>sh)&((1<<m)-1); f=((f<<1)|((inp>>i)&1))&((1<<m)-1); ns|=f<<sh; sh+=m
    o=np.argsort(ns,kind='stable'); assert (np.bincount(ns)==1<<K).all(); return o.reshape(1<<nu,1<<K).astype(np.uint32)
def outputs(K,V,P,nu,masks,levels=None):
    """[..., 2^(nu+K), V] weight values for masks [..., V*P]"""
    a=np.array(levels or LEVELS[P],np.float32); idx=np.arange(1<<(nu+K),dtype=np.uint32); m=np.asarray(masks,np.uint32)
    b=parity(idx[:,None]&m[...,None,:]).astype(np.float32)*2-1; return (b.reshape(*b.shape[:-1],V,P)*a).sum(-1)
SRC='''
 uint blk=threadgroup_position_in_grid.x, s=thread_position_in_threadgroup.x; const device float*xb=x_in+blk*128u;
 threadgroup float ca[S],cb[S]; threadgroup uint back[S*W]; threadgroup float xn[128]; threadgroup uint seam;
 if(s==0u){float ss=0;for(uint i=0;i<128u;i++)ss+=xb[i]*xb[i];float r=rsqrt(ss/128.f+1e-20f);for(uint i=0;i<128u;i++)xn[i]=xb[i]*r;}
 const device float*val=vals+(blk/PER)*(S*D*V); float v[D*V]; ushort ps[D]; for(uint d=0;d<D;d++){uint k=preds[s*D+d];ps[d]=k>>K;for(uint j=0;j<V;j++)v[d*V+j]=val[k*V+j];}
 ca[s]=0; uint w=0;
 for(uint pass=0;pass<2u;pass++){ uint N=pass?T:T/2u, t0=pass?0u:T-T/4u;
  if(pass)ca[s]=s==seam?0.f:1e20f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint n=0;n<N;n++){uint t=(t0+n)%T; threadgroup float*p=(n&1u)?cb:ca,*c=(n&1u)?ca:cb; float best=1e30f;uint bd=0;
   for(uint d=0;d<D;d++){float e=p[ps[d]];for(uint j=0;j<V;j++){float q=xn[t*V+j]-v[d*V+j];e+=q*q;}if(e<best){best=e;bd=d;}}
   c[s]=best; uint k=n%STEPS; w=k?w|(bd<<(k*K)):bd; if(k==STEPS-1u||n==N-1u)back[s*W+n/STEPS]=w;
   threadgroup_barrier(mem_flags::mem_threadgroup);}
  if(!pass){if(s==0u){uint cur=0;for(uint k=1;k<S;k++)if(ca[k]<ca[cur])cur=k;for(int n=int(N)-1;n>=int(T/4u);n--){uint d=(back[cur*W+uint(n)/STEPS]>>((uint(n)%STEPS)*K))&(D-1u);cur=preds[cur*D+d]>>K;}seam=cur;}
   threadgroup_barrier(mem_flags::mem_threadgroup);}}
 if(s==0u){uint cur=seam;float z[128];for(int n=int(T)-1;n>=0;n--){uint d=(back[cur*W+uint(n)/STEPS]>>((uint(n)%STEPS)*K))&(D-1u);uint k=preds[cur*D+d];for(uint j=0;j<V;j++)z[uint(n)*V+j]=val[k*V+j];code[blk*T+uint(n)]=uchar(k&(D-1u));cur=k>>K;}
  float a=0,b=0;for(uint i=0;i<128u;i++){a+=xb[i]*z[i];b+=z[i]*z[i];}float g=max(a/(b+1e-20f),1e-12f); if(QS)g=exp2(round(log2(g)*QS)/QS); else g=float(half(g)); gain[blk]=g; for(uint i=0;i<128u;i++)q[blk*128u+i]=z[i]*g;}
'''
_k={}
def encode(x,K,V,preds,vals,per=0,qs=0):
    """x [B,128] -> (reconstruction, stored bits per step, scales). vals [C,S*D,V]; block b uses code b//per. qs: scale steps per octave, 0 for FP16."""
    S,D=preds.shape; T=128//V; st=32//K; W=(T+st-1)//st; key=(S,D,K,V)
    if key not in _k:
        h=f'#define S {S}u\n#define D {D}u\n#define K {K}u\n#define V {V}u\n#define T {T}u\n#define STEPS {st}u\n#define W {W}u\n'
        _k[key]=mx.fast.metal_kernel(name=f'xt_{S}_{D}_{K}_{V}',input_names=['x_in','preds','vals','PER','QS'],output_names=['q','code','gain'],source=SRC,header=h)
    B=x.shape[0]; return _k[key](inputs=[mx.contiguous(x.astype(mx.float32)),mx.array(preds),mx.array(vals.reshape(-1)),mx.array(per or B,dtype=mx.uint32),mx.array(float(qs))],grid=(B*S,1,1),threadgroup=(S,1,1),output_shapes=[(B,128),(B,T),(B,)],output_dtypes=[mx.float32,mx.uint8,mx.float32])
class Code:
    def __init__(s,K,V,preds,vals,name='',qs=0): s.K,s.V,s.preds,s.vals,s.name,s.qs=K,V,preds,mx.array(vals.astype(np.float32)),name,qs; s.bits=K/V+(8 if qs else 16)/128; s.keep=None
    def __call__(s,x):   # with keep a list, the stored codes and scales go there
        q,c,g=encode(x,s.K,s.V,s.preds,s.vals,qs=s.qs)
        if s.keep is not None: s.keep.append((c,g))
        return q
def xor(K,V,P,mem,masks,levels=None,qs=0,name=''): return Code(K,V,structure(K,mem),outputs(K,V,P,sum(mem),masks,levels),name or f'xor{K}/{V}p{P}n{sum(mem)}',qs)
def table(path,qs=0):   # tq15_codec look-up tables
    z=np.load(path); L,K,V=(int(z[k][0]) for k in('L','K_bits','V_weights')); b=z['base_lut'].astype(np.float32); i=np.arange(1<<L); ns=i&((1<<(L-K))-1)
    return Code(K,V,np.argsort(ns,kind='stable').reshape(-1,1<<K).astype(np.uint32),np.concatenate([b,-b]),pathname(path),qs)
def pathname(p): import pathlib; return pathlib.Path(p).stem
def db(x,y): return float(10*mx.log10((x*x).sum()/((x-y)**2).sum()))
