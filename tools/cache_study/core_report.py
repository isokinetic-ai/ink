"""Paired session uncertainty on fixed validation-selected policies."""
from pathlib import Path
import numpy as np
out=Path('eval_runs/core_router')
labels=['adaptive','router','mixed','both','mixed+hot','mixed+matrix']

def delta(t):
    return np.stack([100*(1-t[...,9]/t[...,:1,9]),100*(1-t[...,3]/t[...,:1,3]),
                     100*(t[...,0]/t[...,:1,0]-1),100*(t[...,1]-t[...,:1,1])/t[...,2]],axis=-1)

def report():
    test=np.load(out/'test.npz')
    x=test['data']
    assert x.shape==(24,3,6,11) and np.isfinite(x).all()
    assert np.array_equal(test['settings'],np.load(out/'validation.npz')['settings'])
    assert np.all(x[...,3:6].sum(-1)==384**2) and np.all(x[...,6:9].sum(-1)==512*384)
    assert (x[...,9]<=13*x[...,3]).all() and ((13*x[...,3]-x[...,9])%2==0).all()
    print('targets',x[:,0,0,2].sum(),'settings',test['settings'])
    rng=np.random.default_rng(1312)
    draws=np.column_stack([rng.integers(0,12,(5000,12)),rng.integers(12,24,(5000,12))])
    for c,cap in enumerate([534,867,1199]):
        z=x[:,c]
        t=z.sum(0)
        b=z[draws].sum(1)
        print(cap,'MB/token, KL, agreement %, changes in byte savings %, read savings %, KL %, agreement pp')
        for j,name in enumerate(labels):
            v=t[j]
            print(name,round(v[9]*.124416/(24*384),3),round(v[0]/v[2],6),round(100*v[1]/v[2],4),delta(t)[j].round(4))
            if 1<=j<=3:
                print('95% bounds',np.percentile(delta(b)[:,j],[2.5,97.5],axis=0).round(4))
        print('combined with warmup byte savings',100*(1-t[3,10]/t[0,10]))
        for label,s in [('coding',z[:12]),('chat',z[12:])]:
            print(label,'combined',delta(s.sum(0))[3].round(4))
        loo=delta(t-z)[:,3]
        print('leave-one-out combined min/max',loo.min(0).round(4),loo.max(0).round(4))
        print('combined wins KL',int((z[:,3,0]<z[:,0,0]).sum()))
        for j in [1,2,4,5]:
            print('combined vs',labels[j],delta(t[[j,3]])[1].round(4))

if __name__=='__main__':report()
