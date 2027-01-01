#!/usr/bin/env python3
"""FP32 NumPy reference for models with mixed 1 to 2 bit experts (INKXOR02) and 2, 4 or 8-bit dense weights, to judge every Metal path by.

  u26_ref.py MODEL.gguf EXPERTS.inkm OUT.npy --gguf-py DIR --tokens FILE [--count 128] [--dense q8|q4|WEIGHTS.s2w [--dense-q4 output,12-17]] [--top-k 4] [--runs rounded,exact,nudge1]

--dense-q4 names what gets 4 bits while the rest is 2-bit, as ink-tool pack does: layers, output (@layers) or inputs (@layers), which is all but the output.
Writes the log-probabilities [tokens, vocab] of every run to OUT with its name added. rounded: the inputs of these experts are rounded to 5
bits, as the engine does by design. exact: they are not, so it is the model as its weights define it. nudgeN and exactN (N > 0) are the same
two with one norm moved by a float's last digit: how far that alone moves the output is the least to expect between correct engines. compare_logits.py compares the files.
It shares no code with the engine or its packer: the formats are decoded here from their description.
"""
import argparse,struct,sys,pathlib,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import inkling_ref as base
PIECE=270336; UNITS={4:144,5:116,6:96,8:72}
# streams per block, columns per step, delays of each stream, parity masks (phase, plane), plane levels
CODES={4:(1,1,(9,),(807,530),(.86,.48)),5:(5,4,(1,)*5,(58,936,516,710,778,958,493,664),(.86,.48)),
       6:(3,2,(3,3,2),(1062,1674,520,287,1730,536),(.80,.47,.235)),8:(2,1,(4,4),(607,738,348),(.80,.47,.235))}

def hadamard(x):
    """Orthonormal Walsh-Hadamard transform of every 128 values of the last axis."""
    y=x.reshape(*x.shape[:-1],-1,128).astype(np.float32); n=1
    while n<128:
        z=y.reshape(*y.shape[:-1],-1,2,n); a,b=z[...,0,:],z[...,1,:]; y=np.stack([a+b,a-b],-2).reshape(y.shape); n*=2
    return (y/np.float32(np.sqrt(128))).reshape(x.shape)

class Experts:
    def __init__(self,path):
        self.f=np.memmap(path,np.uint8,'r'); assert bytes(self.f[:8])==b'INKXOR02'; nl,ne=struct.unpack('<6I',self.f[8:32])[4:]
        self.words=np.array(self.f[64:64+nl*ne]).astype(int); self.first=np.r_[0,self.words.cumsum()]; self.ne=ne
    def part(self,p,w,down):
        """-> plane signs [planes, rows, cols] as int8, step per row and block, input scales"""
        n=UNITS[w]; g,d=80+288*w,48+144*w; s,cols,at=(d,1152,n*g) if down else (g,2304,0); blocks=cols//128
        raw=p[:,at:at+n*s].reshape(-1,s)[:576]; scale=np.exp2(p[int(down),n*(g+d):n*(g+d)+cols]/np.float32(63.75)-2).astype(np.float32)
        K,V,mem,masks,levels=CODES[w]; P=len(levels); head=(blocks+3)//4*16; words=128//V//32; T=128//V
        step=np.exp2(raw[:,:blocks*4].reshape(576,blocks,4).astype(np.float32)/16-12)
        b=raw[:,head:].copy().view('<u4').reshape(576,blocks,K,words,4); t=np.arange(T)
        bits=((b[:,:,:,t%words,:]>>(t//words).astype(np.uint32)[:,None])&1).astype(np.uint8)   # unit, block, stream, step, row
        taps=[(k,0) for k in range(K)]+[(i,j+1) for i,m in enumerate(mem) for j in range(m)]; out=np.zeros((P,576,blocks,128,4),np.int8)
        for v in range(V):
            for q in range(P):
                x=np.zeros((576,blocks,T,4),np.uint8)
                for j,(i,delay) in enumerate(taps):
                    if masks[v*P+q]>>j&1: x^=np.roll(bits[:,:,i],delay,2)
                out[q,:,:,v::V]=x.astype(np.int8)*2-1
        return out.transpose(0,1,4,2,3).reshape(P,2304,cols),step.transpose(0,2,1).reshape(2304,blocks),scale,levels
    def load(self,l,e):
        i=l*self.ne+e; w=int(self.words[i]); assert w,f'expert {e} of layer {l} was removed'
        o=4096+self.first[i]*PIECE; p=np.array(self.f[o:o+w*PIECE]).reshape(w,PIECE); return self.part(p,w,False),self.part(p,w,True)

def product(part,x,exact):
    signs,step,scale,levels=part; n,cols=x.shape; signs=np.unpackbits(signs,axis=2).astype(np.int8)*2-1 if signs.dtype==np.uint8 else signs; v=hadamard(x*scale).reshape(n,-1,128)
    if exact: ins=[v]*len(levels)
    else:   # 32 levels a block; the finer planes of the weights see only the upper 4 bits
        st=np.maximum(np.abs(v).max(-1,keepdims=True),1e-20)/np.float32(15.5); q=np.clip(np.floor(v/st)+16,0,31).astype(int)
        ins=[(q-15.5)*st]+[((q&30)-15.)*st]*(len(levels)-1)
    y=np.zeros((n,2304),np.float32); ins=[i.astype(np.float32) for i in ins]
    for b in range(cols//128):
        s=sum(c*(i[:,b]@signs[k,:,b*128:b*128+128].astype(np.float32).T) for k,(c,i) in enumerate(zip(levels,ins))); y+=s*step[:,b]
    return y

def repack4(w):
    x=w.reshape(-1,32); m=x.min(1,keepdims=True); d=(x.max(1,keepdims=True)-m)/15; inv=lambda d: np.divide(1,d,out=np.zeros_like(d),where=d>0); code=lambda: np.clip(np.rint((x-m)*inv(d)),0,15)
    for _ in range(3):
        q=code(); a=q-q.mean(1,keepdims=True); mean=x.mean(1,keepdims=True); e=(a*a).sum(1,keepdims=True); ok=e>0; nd=(a*(x-mean)).sum(1,keepdims=True)/np.where(ok,e,1); m=np.where(ok,mean-nd*q.mean(1,keepdims=True),m); d=np.where(ok,nd,d)
    m,d=(v.astype(np.float16).astype(np.float32) for v in (m,d)); return (code()*d+m).reshape(w.shape).astype(np.float32)

class Weights:
    def __init__(self,path,experts,dense,four=''):
        from gguf import GGMLQuantizationType as Q; from gguf.quants import dequantize
        sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); from export_neo_gguf import read_gguf_raw_kvs_and_tensors
        self.g=np.memmap(path,np.uint8,'r'); _,at,_,ts=read_gguf_raw_kvs_and_tensors(pathlib.Path(path)); self.t={n:(d,t,at+o) for n,d,t,o in ts}; self.dense=dense; self.c={}
        self.size={0:(1,4),8:(32,34),12:(256,144),14:(256,210)}; self.deq=lambda b,t: dequantize(b,Q(t)).astype(np.float32); self.ex=Experts(experts); self.kept={}
        if dense not in('q8','q4'): self.read_s2(dense)
        for part in filter(None,four.split(',')):
            what,_,span=part.partition('@') if part[0].isalpha() else ('','',part); lo,_,hi=(span or '0-23').partition('-')
            for l in range(int(lo),int(hi or lo)+1):
                for name in [n for n in self.c if n.startswith(f'blk.{l}.attn_')]:
                    if what=='' or (what=='output')==(name.endswith('attn_output.weight')): self.c[name]=repack4(self.raw(name))
    def nudge(self,seed):
        n='blk.0.attn_norm.weight'; self.c.pop(n,None); w=self.get(n).copy()
        if seed: w.view(np.int32)[:]+=np.random.default_rng(seed).integers(0,2,len(w)).astype(np.int32)
        self.c[n]=w
    def read_s2(self,path):
        unit=np.dtype([('d','<f2',4),('b','<u2',(16,4))])
        with open(path,'rb') as f:
            assert f.read(8)==b'INKS2W01'
            for l in range(24):
                for n in 'q k v rel gate sink_proj output k_conv_proj v_conv_proj'.split():
                    name=f'blk.{l}.attn_{n}.weight'
                    if name not in self.t: continue
                    c,r=self.t[name][0]; scale=np.fromfile(f,'<f4',c); u=np.fromfile(f,unit,r//4*(c//128)).reshape(r//4,-1)
                    q=((u['b'].transpose(0,3,1,2).reshape(r,-1,16)[...,None]>>(2*np.arange(8,dtype=np.uint16)))&3).astype(np.float32)*2-3
                    self.c[name]=hadamard((q.reshape(r,-1,128)*u['d'].astype(np.float32).transpose(0,2,1).reshape(r,-1,1)).reshape(r,c))*scale
            assert not f.read(1)
    def raw(self,name,rows=None):
        d,t,o=self.t[name]; k,b=self.size[t]; rb=d[0]//k*b; n=int(np.prod(d[1:])) if len(d)>1 else 1; a,z=rows or (0,n); x=self.deq(np.array(self.g[o+a*rb:o+z*rb]).reshape(z-a,rb),t)
        return x.reshape(-1) if len(d)==1 else x.reshape(z-a,d[0])
    def get(self,name):
        if name not in self.c: w=self.raw(name); self.c[name]=repack4(w) if self.dense=='q4' and self.t[name][1]==8 else w
        return self.c[name]
    def row(self,name,i): return self.raw(name,(i,i+1)).reshape(-1)
    def experts(self,l,es,pool):
        new=[e for e in es if (l,e) not in self.kept]
        for e,x in zip(new,pool.map(lambda e:self.ex.load(l,e),new)): self.kept[l,e]=tuple((np.packbits(s>0,axis=2),*rest) for s,*rest in x)   # 2 MB each
        return [self.kept[l,e] for e in es]

class Model(base.Model):
    def __init__(self,w,k,exact): super().__init__(w); self.k,self.exact,self.pool=k,exact,ThreadPoolExecutor(8)
    def moe(self,l,x):
        s=base.sigmoid(x@self.p(l,'ffn_gate_inp').T); pick=np.argsort(-(s+self.w.get(f'blk.{l}.exp_probs_b.bias')),axis=1,kind='stable')[:,:self.k]
        g=np.take_along_axis(s,pick,1); g=g/(g.sum(1,keepdims=True)+1e-20)*base.ROUTE_SCALE; out=np.zeros_like(x); es=[int(e) for e in np.unique(pick)]
        def run(a):
            e,(gu,dn)=a; rows,slot=np.nonzero(pick==e); y=product(gu,x[rows],self.exact).reshape(len(rows),-1,4); a,b=y[:,:,:2].reshape(len(rows),-1),y[:,:,2:].reshape(len(rows),-1)   # a unit is two gate rows, then the same two of up
            return rows,product(dn,base.softcap(a,base.GATE_CAP)*base.sigmoid(a)*base.softcap(b,base.UP_CAP),self.exact)*g[rows,slot][:,None]
        for rows,y in self.pool.map(run,zip(es,self.w.experts(l,es,self.pool))): out[rows]+=y
        return out,pick

if __name__=='__main__':
    ap=argparse.ArgumentParser(); [ap.add_argument(n) for n in('model','experts','out')]; ap.add_argument('--gguf-py'); ap.add_argument('--tokens',required=True); ap.add_argument('--count',type=int,default=128)
    ap.add_argument('--dense',default='q8'); ap.add_argument('--dense-q4',default=''); ap.add_argument('--top-k',type=int,default=4); ap.add_argument('--runs',default='rounded,exact,nudge1'); a=ap.parse_args()
    if a.gguf_py: sys.path.insert(0,a.gguf_py)
    t=[int(v) for v in pathlib.Path(a.tokens).read_text().replace(',',' ').split()][:a.count]
    w=Weights(a.model,a.experts,a.dense,a.dense_q4)
    for run in a.runs.split(','):
        w.nudge(int(run.lstrip('roundexactg') or 0)); trace=[]; out=f"{a.out.removesuffix('.npy')}.{run}"
        y=base.log_softmax(Model(w,a.top_k,run.startswith('exact')).forward(t,trace).astype(np.float64)).astype(np.float32); np.save(out+'.npy',y); np.save(out+'.visits.npy',np.stack([v['out'] for v in trace]))
        print(f'{out}: {len(t)} tokens, mean log-probability of the text {np.mean([y[i,t[i+1]] for i in range(len(t)-1)]):.3f}',flush=True)
