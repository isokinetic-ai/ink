"""Local, privileged output oracle. Each policy rolls its own subsequent state."""
import os
os.environ['INK_STUDY_LIB']='/tmp/ink-sub.dylib'
import ctypes as ct
from pathlib import Path
import numpy as np
from closed import Live,lib,ptr,caps
from adapter import Model

lib.options.argtypes=[ptr,ct.c_int,ct.c_int,ptr,ptr,ptr,ptr]
lib.record_sub.argtypes=[ptr,ct.c_int,ptr]
lib.options.restype=lib.record_sub.restype=None
out=Path('eval_runs/substitution')
out.mkdir(exist_ok=True,parents=True)
policies=[('current',1.),('oracle',1.),('oracle',1.4),('oracle',1.8),('current',1.4)]
cfg=[(cap,.12,0,.64,q) for cap in caps for name,q in policies]


class Oracle(Live):
    def _route(self,layer,mlp):
        base=Model._route(self,layer,mlp)
        mx=self.mx
        def route(x):
            ids,w=base(x)
            v=self.visit
            self.visit+=1
            assert layer==self.visit_layers[v]
            norm=w/mlp.route_scale
            key=mx.sigmoid(x.astype(mx.float32)@mlp.router_weight.T)+mlp.router_bias
            mx.eval(ids,norm,key)
            e=np.ascontiguousarray(ids,np.uint32)
            weights=np.ascontiguousarray(norm,np.float32)
            keep=np.empty_like(weights)
            valid=np.empty((self.size,128),np.float32)
            lib.options(self.batch,layer,v,e.ctypes.data,weights.ctypes.data,keep.ctypes.data,valid.ctypes.data)
            mask=mx.array(keep)
            kept=norm*mask
            mass=(norm*(1-mask)).sum(-1,keepdims=True)
            retained=kept/kept.sum(-1,keepdims=True)
            # For a single resident substitute, project the missing contribution
            # onto the segment from renormalized survivors to full replacement.
            target=mlp.experts(x,ids,norm).astype(mx.float32)
            y=mlp.experts(x,ids,retained).astype(mx.float32)
            residual=target-y
            ok=mx.array(valid)>0
            alt=mx.argsort(mx.where(ok,-key,1e9),axis=-1)[:,:4]
            scores=[]
            fractions=[]
            for j in range(4):
                a=alt[:,j:j+1]
                z=mlp.experts(x,a,mx.ones_like(mass)).astype(mx.float32)
                delta=z-y
                dot=(delta*residual).sum(-1,keepdims=True)
                den=(delta*delta).sum(-1,keepdims=True)+1e-15
                frac=mx.minimum(mass,mx.maximum(0.,dot/den))
                scores.append(mx.where(mx.take_along_axis(ok,a,-1),frac*(2*dot-frac*den),0.))
                fractions.append(frac)
            score=mx.concatenate(scores,1)
            best=mx.argmax(score,1,keepdims=True)
            sub=mx.take_along_axis(alt,best,1)
            use=(score.max(1,keepdims=True)>0)&self.enabled
            alpha=mx.where(use,mx.take_along_axis(mx.concatenate(fractions,1),best,1),0.)
            choice=mx.where(use,sub.astype(mx.int32),-1)
            mx.eval(choice)
            picked=np.ascontiguousarray(choice,np.int32)
            lib.record_sub(self.batch,layer,picked.ctypes.data)
            self.used+=(picked[:,0]>=0)
            slot=mx.argmax(1-mask,1,keepdims=True)
            replace=(mx.arange(8)[None,:]==slot)&use
            newids=mx.where(replace,sub,ids)
            neww=mx.where(replace,alpha,retained*(1-alpha))*mlp.route_scale
            ordinary=w*mask
            ordinary=ordinary*mlp.route_scale/ordinary.sum(-1,keepdims=True)
            return newids,mx.where(use,neww,mx.where(mask.sum(-1,keepdims=True)==8,w,ordinary))
        return route


if __name__=='__main__':
    model=Oracle()
    model.mx.set_cache_limit(512*1024**2)
    for i in range(0,24,6):
        samples=[]
        for j in range(i,i+6):
            name=('coding' if j<12 else 'chat')+f'-{j%12:02d}'
            with np.load(f'eval_runs/depth_gate/{name}.npz') as s:
                # First 256-token window with maximum assistant coverage after warmup.
                k=np.argmax(np.convolve(s['mask'][64:].astype(int),np.ones(192),'valid'))
                samples.append((s['ids'][k:k+256],s['mask'][k:k+256]))
        model.enabled=model.mx.array(np.tile([False]+[n=='oracle' for n,q in policies]*3,6)[:,None])
        model.used=np.zeros(96,int)
        a=model.run(samples,cfg,256,64).reshape(6,3,5,9)
        used=model.used.reshape(6,16)[:,1:].reshape(6,3,5)
        assert (a[...,3:6].sum(-1)==192*384).all() and (used<=a[...,8]).all()
        assert not used[:,:,[0,4]].any()
        np.savez(out/f'batch{i}.npz',data=a,used=used)
        print('sessions',i+6,'substitutions',used.sum(),flush=True)
        model.mx.clear_cache()
