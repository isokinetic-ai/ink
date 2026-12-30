"""Paired bootstrap on the locked top-four policies."""
from pathlib import Path
import numpy as np
out=Path('eval_runs/joint_gate')
labels=['baseline','routers','joint','stronger routing']
def delta(t):
    return np.stack([100*(1-t[...,3]/t[...,:1,3]),100*(t[...,0]/t[...,:1,0]-1),
                     100*(t[...,1]-t[...,:1,1])/t[...,2]],-1)

def report():
    z=np.load(out/'test.npz')
    a=z['data']
    assert a.shape==(24,3,4,9) and np.isfinite(a).all()
    assert np.array_equal(z['settings'],[[0,0],[1,0],[1,1],[2,1]])
    assert (a[...,3:5].sum(-1)==768*192).all()
    print('targets',a[:,0,0,2].sum(),'measured inputs',24*768)
    rng=np.random.default_rng(1237)
    idx=np.column_stack((rng.integers(0,12,(5000,12)),rng.integers(12,24,(5000,12))))
    for c,cap in enumerate([534,867,1199]):
        x=a[:,c]
        t=x.sum(0)
        b=x[idx].sum(1)
        print(cap,'MB/token KL agreement %. Changes are saving %, KL change %, agreement pp')
        for i,name in enumerate(labels):
            print(name,round(1.617408*t[i,3]/(24*768),3),round(t[i,0]/t[i,2],6),round(100*t[i,1]/t[i,2],4),delta(t)[i].round(4))
            if i:
                print('95% bounds',np.percentile(delta(b)[:,i],[2.5,97.5],axis=0).round(4))
        print('joint vs routers',delta(t[[1,2]])[1].round(4))
        print('joint incl warmup savings',100*(1-t[2,6]/t[0,6]))
        for name,g in [('coding',x[:12]),('chat',x[12:])]:
            print(name,delta(g.sum(0))[2].round(4))
        loo=delta(t-x)[:,2]
        print('leave-one-out min max',loo.min(0).round(4),loo.max(0).round(4))
        print('joint wins KL',int((x[:,2,0]<x[:,0,0]).sum()))
if __name__=='__main__':report()
