"""Token-serial MLX distillation with independent live cache and KV state for every row."""
import ctypes as ct
import json
from pathlib import Path
import sys,time,os
import numpy as np
from adapter import Model

out=Path('eval_runs/closed_gate')
lib=ct.CDLL(os.environ.get('INK_STUDY_LIB','/tmp/ink-live.dylib'))
ptr=ct.c_void_p
lib.start.argtypes=[ct.c_int,ptr]
lib.start.restype=ptr
lib.step.argtypes=[ptr,ct.c_int,ct.c_int,ptr,ptr,ptr]
lib.stats.argtypes=[ptr,ptr]
lib.finish.argtypes=[ptr]
lib.step.restype=lib.stats.restype=lib.finish.restype=None
caps=[534,867,1199]


class Live(Model):
    def _route(self,layer,mlp):
        base=super()._route(layer,mlp)
        def route(x):
            ids,w=base(x)
            mx=self.mx
            v=self.visit
            self.visit+=1
            assert self.visit_layers[v]==layer and ids.shape==(self.size,8)
            norm=w/mlp.route_scale
            mx.eval(ids,norm)
            e=np.ascontiguousarray(ids,dtype=np.uint32)
            weights=np.ascontiguousarray(norm,dtype=np.float32)
            keep=np.empty_like(weights)
            lib.step(self.batch,layer,v,e.ctypes.data,weights.ctypes.data,keep.ctypes.data)
            mask=mx.array(keep)
            kept=w*mask
            # Avoid even roundoff changes in the teacher and all-hit rows.
            scaled=kept*mlp.route_scale/kept.sum(-1,keepdims=True)
            return ids,mx.where(mask.sum(-1,keepdims=True)==8,w,scaled)
        return route

    def run(self,samples,configs,length,warm,networks=None,controller=None):
        mx=self.mx
        b=len(samples)
        p=len(configs)+1
        self.size=b*p
        cfg=np.tile(np.array([(0,0,0,0,0)]+configs,np.float32),(b,1))
        tokens=mx.array(np.repeat(np.stack([s[0] for s in samples]),p,axis=0))
        mask=np.stack([s[1] for s in samples]).astype(bool)
        self.batch=lib.start(self.size,cfg.ctypes.data)
        if networks:
            lib.attach.argtypes=[ptr,ct.c_int,ptr]
            lib.attach.restype=None
            for i,weights in networks.items():
                packed=np.ascontiguousarray(weights,np.float32)
                assert packed.shape==(97,) and np.isfinite(packed).all() and 0<=i<len(configs)
                for j in range(b):
                    lib.attach(self.batch,j*p+1+i,packed.ctypes.data)
        if controller is not None:
            lib.quotas.argtypes=[ptr,ptr]
            lib.quotas.restype=None
        kv=self.model.make_cache()
        result=np.zeros((b,p,3))
        counts=np.empty((b,p,3),np.int64)
        start=time.monotonic()
        try:
            for t in range(length):
                self.visit=0
                if getattr(self,'carve',None) is not None:
                    self.carve.before(np.repeat([s[0][t] for s in samples],p))
                hidden=self.model.model(tokens[:,t:t+1],cache=kv)
                assert self.visit==48
                if t==warm-1:
                    lib.stats(self.batch,counts.ctypes.data)
                    init=counts.copy()
                if t>=warm or controller is not None:
                    logits=self.model.logits_from_hidden(hidden).reshape(b,p,-1).astype(mx.float32)
                    lp=logits-mx.logsumexp(logits,-1,keepdims=True)
                    ref=lp[:,:1,:]
                    kl=mx.sum(mx.where(mx.isfinite(ref),mx.exp(ref)*(ref-lp),0.),axis=-1)
                    top=mx.argmax(lp,-1)
                    metrics=mx.stack([kl,(top==top[:,:1]).astype(mx.float32),mx.ones_like(kl)],axis=-1)
                    if controller is not None:
                        entropy=-mx.sum(mx.where(mx.isfinite(lp),mx.exp(lp)*lp,0.),axis=-1)
                        info=mx.stack([entropy,mx.exp(mx.max(lp,axis=-1))],axis=-1)
                        mx.eval(metrics,info)
                        lib.stats(self.batch,counts.ctypes.data)
                        quota=controller.update(np.asarray(info),counts[...,0])
                        assert quota.shape==(b,p) and quota.dtype==np.float32 and quota.flags.c_contiguous
                        lib.quotas(self.batch,quota.ctypes.data)
                    if t>=warm:
                        mx.eval(metrics)
                        result+=np.asarray(metrics)*mask[:,t,None,None]
                if t in (3,31,63,127,length-1):
                    print('step',t+1,'batch',self.size,'seconds',round(time.monotonic()-start,2),flush=True)
            lib.stats(self.batch,counts.ctypes.data)
            assert np.isfinite(result).all() and (result[:,:,2]>0).all()
            assert (counts[:,1:].sum(-1)==length*getattr(self,"calls_per_token",384)).all()
            return np.concatenate([result[:,1:],(counts-init)[:,1:],counts[:,1:]],axis=-1)
        finally:
            lib.finish(self.batch)


def development(i,length):
    with np.load(f'eval_runs/output_gate/fit-{i:02d}.npz') as row:
        ids,m=row['ids'],row['modes']
    a=int(np.argmax(np.convolve(m[1:].astype(int),np.ones(length),mode='valid')))
    return ids[a:a+length],m[a+1:a+1+length]


if __name__=='__main__':
    model=Live()
    configs=[(867,-1,0,0,1),(867,.15,.12,.65,1)]
    print(model.run([development(i,16) for i in range(4)],configs,16,4))
