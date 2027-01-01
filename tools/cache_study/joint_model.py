"""Neo S2 dense projections, uniform TQ1_5 experts, top-four students."""
from pathlib import Path
import os,ctypes as ct
os.environ['INK_STUDY_LIB']='/tmp/ink-joint.dylib'
from closed import Live,caps,lib,ptr
from core_profile import train_rows
from tq15_codec import fwht128_mx
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from omlx.patches.inkling2 import kernels
from omlx.patches.inkling2.model import _softcapped_swiglu
out=Path('eval_runs/joint_gate')
out.mkdir(exist_ok=True,parents=True)
lib.history.argtypes=[ct.c_int,ct.c_int,ptr,ptr]
lib.resident.argtypes=[ptr,ct.c_int,ptr]
lib.history.restype=lib.resident.restype=None

def mix(blocks,partial_n,query,scale):
    x=mx.stack([*blocks,partial_n],axis=-2)
    return mx.softmax((x@query.T)*scale,axis=-2,precise=True).swapaxes(-1,-2)@x

def load_neo(m):
    kernels.attn_res_mix=mix
    kernels._use_flash=lambda *a,**k:False
    mx.set_cache_limit(2**30)
    unit=np.dtype([('d','<f2',4),('b','<u2',(16,4))])
    with open('training_data/dense_2bit/recheck.s2w','rb') as f:
        assert f.read(8)==b'INKS2W01'
        for i,l in enumerate(m.model.layers):
            att=l.attn
            parts=([('in_proj',n) for n in (3072,1024,1024,384,3072,24)]+[('o_proj',2304)] if att.sliding else
                   list(zip('q_proj k_proj v_proj q_proj q_proj q_proj o_proj k_proj v_proj'.split(),
                            (3072,1024,1024,384,3072,24,2304,32,32))))
            dense={}
            for name,r in parts:
                cols=3072 if name=='o_proj' else 2304
                inv=np.fromfile(f,'<f4',cols)
                u=np.fromfile(f,unit,r//4*(cols//128)).reshape(r//4,-1)
                words=u['b'].transpose(0,3,1,2).reshape(r,-1,16)
                q=((words[...,None]>>(2*np.arange(8,dtype=np.uint16)))&3).reshape(r,-1,128)
                d=u['d'].transpose(0,2,1).reshape(r,-1,1)
                w=fwht128_mx(((mx.array(q).astype(mx.float32)*2-3)*mx.array(d)).reshape(r,cols))*mx.array(inv)
                dense.setdefault(name,[]).append(w.astype(mx.bfloat16))
            for name,ws in dense.items():
                p=nn.Linear(2,2,bias=False)
                p.weight=mx.concatenate(ws)
                mx.eval(p.weight)
                setattr(att,name,p)
            for name,proj in [('down',l.mlp.experts.w2),('gate_up',l.mlp.experts.w13)]:
                t=mx.load(f'eval_runs/core_router/{name}{i}.safetensors')
                for k,v in t.items():setattr(proj,k,mx.contiguous(v[:128]))
                proj.mode,proj.bits,proj.group_size='affine',8,32
                proj.pop('global_scale',None)
                mx.eval(proj.parameters())
            l.mlp.top_k=4
            object.__setattr__(l.mlp,'experts',Scaled(l.mlp.experts,m,i))
        assert not f.read(1)
    print('loaded Neo S2 and TQ1_5',mx.get_active_memory()/1e9)

class Scaled:
    def __init__(self,expert,owner,i):
        self.e,self.owner,self.i=expert,owner,i
    def __call__(self,x,ids,w):
        m=self.owner
        if m.mode=='teacher':return self.e(x,ids,w)
        e=self.e
        k=ids.shape[1]
        if m.mode=='live':
            # Four actual calls per student, eight for the unrestricted teacher.
            flat=ids.flatten()[m.active]
        else:
            flat=ids.flatten()
        order=mx.stop_gradient(mx.argsort(flat))
        inv=mx.stop_gradient(mx.argsort(order))
        row=(m.active[order] if m.mode=='live' else order)//k
        idx=flat[order]
        gains=m.params['g'][self.i][idx]
        if getattr(m,'healed',None) is not None:
            gains=mx.where(m.healed[row],m.second['g'][self.i][idx],gains)
        if m.mode=='live':gains=gains*m.expert_strength[row]
        y=e.w13(x[row,None,:],idx,True)
        y=(y*(1+gains[:,None,:2304])).astype(y.dtype)
        act=_softcapped_swiglu(y[...,0::2],y[...,1::2],e._gcap,e._ucap)
        z=e.w2(act,idx,True)
        z=(z*(1+gains[:,None,2304:])).astype(z.dtype)
        if m.mode=='live':
            z=mx.zeros((len(x)*k,1,2304),dtype=z.dtype).at[m.active].add(z[inv])
        else:
            z=z[inv]
        return (z.reshape(len(x),k,-1).astype(mx.float32)*w[...,None]).sum(1).astype(x.dtype)

class Joint(Live):
    calls_per_token=192
    def _route(self,l,mlp):
        def route(x):
            v=self.visit
            self.visit+=1
            assert self.visit_layers[v]==l
            f=x.astype(mx.float32)
            logits=f@mlp.router_weight.T
            if self.mode=='teacher':
                score=mx.sigmoid(logits)
                ids=mx.argsort(-(score+mlp.router_bias),axis=-1)[:,:8].astype(mx.uint32)
                self.traces.append(ids[:,:4])
                w=mx.take_along_axis(score,ids,1)
                return ids,w/(w.sum(-1,keepdims=True)+1e-20)*mlp.route_scale
            if self.mode=='live':
                h=np.empty((self.size,128),np.float32)
                lib.resident(self.batch,l,h.ctypes.data)
                hot=mx.array(h)
            else:
                hot=self.hot[v]
            d=self.params['r'][l]
            def residual(d):
                return f@d[:,:2304].T,d[:,2304]+getattr(self,"hot_scale",1.)*hot*(d[:,2305]+self.cap*d[:,2306])
            shift,bias=residual(d)
            if getattr(self,'healed',None) is not None:
                other,offset=residual(self.second['r'][l])
                shift=mx.where(self.healed,other,shift)
                bias=mx.where(self.healed,offset,bias)
            score=mx.sigmoid(logits+self.strength*shift)
            key=score+mlp.router_bias+self.strength*bias
            if getattr(self,'carve',None) is not None:
                key=self.carve.adjust(l,key,hot)
            ids=mx.stop_gradient(mx.argsort(-key,axis=1)[:,:8].astype(mx.uint32))
            if self.mode=='live':
                a=np.ascontiguousarray(ids,np.uint32)
                if getattr(self,'carve',None) is not None:
                    self.carve.observe(l,v,a[:,:4])
                lib.step(self.batch,l,v,a.ctypes.data,None,None)
            else:
                ids=ids[:,:4]
                self.traces.append(ids)
                edge=mx.stop_gradient(mx.take_along_axis(key,ids[:,3:4],1))
                prob=mx.sigmoid((key-edge)/.015)
                self.cost.append(((1-hot)*prob).sum(1)/(prob.sum(1)+1e-8))
            w=mx.take_along_axis(score,ids,1)
            if self.mode=='live':
                w=mx.where(self.teacher|(mx.arange(8)<4),w,0.)
            else:
                # Surrogate gradient for the discrete ranking bias.
                b=mx.take_along_axis(key-score,ids,1)
                w=w+(b-mx.stop_gradient(b))
            return ids,w/(w.sum(-1,keepdims=True)+1e-20)*mlp.route_scale
        return route
