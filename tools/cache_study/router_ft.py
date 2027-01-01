"""Train tied additive router parameters through hard top-k and cache rollouts."""
import os
os.environ['INK_STUDY_LIB']='/tmp/ink-router-ft.dylib'
import ctypes as ct
from pathlib import Path
import numpy as np
from closed import Live,lib,ptr,caps,development

lib.residency.argtypes=[ptr,ct.c_int,ptr]
lib.residency.restype=None
out=Path('eval_runs/router_ft')
out.mkdir(parents=True,exist_ok=True)
base=(.12,0,.64,1.)

class Router(Live):
    def _route(self,layer,mlp):
        mx=self.mx
        def route(x):
            v=self.visit
            self.visit+=1
            assert self.visit_layers[v]==layer
            hot=np.empty((self.size,128),np.float32)
            lib.residency(self.batch,layer,hot.ctypes.data)
            h=mx.array(hot)
            b=self.params[layer]
            logits=x.astype(mx.float32)@mlp.router_weight.T
            # A learned residual on the original router matrix and bias,
            # plus a layer- and budget-conditioned residency input.
            score=mx.sigmoid(logits*(1+b[:,0:1])+b[:,1:2]*h)
            key=score+mlp.router_bias+b[:,2:3]*h
            ids=mx.argsort(-key,axis=-1)[:,:8].astype(mx.uint32)
            z=mx.take_along_axis(score,ids,-1)
            w=z/(z.sum(-1,keepdims=True)+1e-20)*mlp.route_scale
            norm=w/mlp.route_scale
            mx.eval(ids,norm)
            e=np.ascontiguousarray(ids,np.uint32)
            weights=np.ascontiguousarray(norm,np.float32)
            keep=np.empty_like(weights)
            lib.step(self.batch,layer,v,e.ctypes.data,weights.ctypes.data,keep.ctypes.data)
            mask=mx.array(keep)
            kept=w*mask
            return ids,mx.where(mask.sum(-1,keepdims=True)==8,w,
                                kept*mlp.route_scale/kept.sum(-1,keepdims=True))
        return route

    def compare(self,samples,nets,length,warm):
        cfg=[]
        params=[np.zeros((24,3))]
        for cap in caps:
            for net in nets:
                cfg.append((cap,*base))
                params.append(net[:24]+net[24:]*((cap-867)/333))
        self.params=self.mx.array(np.tile(np.stack(params,axis=1),(1,len(samples),1)).astype(np.float32))
        return self.run(samples,cfg,length,warm).reshape(len(samples),3,len(nets),9)


def objective(a):
    # Equal session weight for KL, aggregate traffic and agreement per budget.
    kl=a[...,0]/a[...,2]
    t=a.sum(0)
    delta=np.log((kl+.003)/(kl[:,:,:1]+.003)).mean(0)
    return delta+4*(t[...,3]/t[:,:1,3]-1)+6*(t[:,:1,1]-t[...,1])/t[...,2]

def validation():
    rows=[]
    for i in range(5):
        with np.load(f'eval_runs/output_gate/validation-{i:02d}.npz') as r:
            ids,m=r['ids'],r['modes']
            j=np.argmax(np.convolve(m[1:].astype(int),np.ones(160),'valid'))
            rows.append((ids[j:j+160],m[j+1:j+161]))
    return rows

def train():
    model=Router()
    model.mx.set_cache_limit(512*1024**2)
    rng=np.random.default_rng(468)
    zero=np.zeros((48,3))
    # Start with a small positive prior for hits. Save it as an ablation.
    theta=zero.copy()
    theta[:24,2]=.0015
    scale=np.array([.002,.003,.0012])
    snapshots=[zero,theta.copy()]
    order=np.concatenate([rng.permutation(10) for _ in range(5)])
    for i in range(16):
        d=rng.choice([-1.,1.],size=(3,48,3))*scale*(1-.03*i)
        d[:,24:]*=.5
        # Include a shared direction so the mean hit bonus can move quickly.
        d[:,:24]+=rng.choice([-1.,1.],(3,1,3))*scale*.55
        nets=np.concatenate([[zero],theta+d,theta-d])
        rows=[development(j,96) for j in order[3*i:3*i+3]]
        a=model.compare(rows,nets,96,24)
        loss=objective(a)[:,1:]
        advantage=np.tanh((loss[:,3:]-loss[:,:3])/.16)
        grad=(d*advantage.mean(0)[:,None,None]).mean(0)
        theta+=.85*grad
        print('update',i+1,'mean cost',loss.mean(),'hit bias',theta[:24,2].mean(),flush=True)
        if (i+1)%4==0:
            snapshots.append(theta.copy())
    a=model.compare(validation(),snapshots,160,32)
    costs=objective(a).mean(0)
    best=2+np.argmin(costs[2:])
    print('validation',costs,'best trained',best,flush=True)
    np.savez(out/'fit.npz',params=snapshots[best],init=snapshots[1],nets=snapshots,
             costs=costs,validation=a,best=best)

if __name__=='__main__':
    train()
