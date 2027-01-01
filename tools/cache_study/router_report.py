"""Paired, domain-stratified bootstrap for locked router adapters."""
from pathlib import Path
import numpy as np

out=Path('eval_runs/router_ft')
labels=['adaptive','initial','trained','half','double']

def changes(t):
    return np.stack([100*(1-t[...,3]/t[...,:1,3]),100*(t[...,0]/t[...,:1,0]-1),
                     100*(t[...,1]-t[...,:1,1])/t[...,2]],-1)

def report():
    test=np.load(out/'test.npz')
    fit=np.load(out/'fit.npz')
    a=test['data']
    assert a.shape==(24,3,5,9) and np.array_equal(test['nets'][2],fit['params'])
    rng=np.random.default_rng(491)
    idx=np.column_stack((rng.integers(0,12,(5000,12)),rng.integers(12,24,(5000,12))))
    print('targets',a[:,0,0,2].sum())
    for c,cap in enumerate([534,867,1199]):
        z=a[:,c]
        t=z.sum(0)
        b=z[idx].sum(1)
        print(cap,'slots. Changes are saving %, KL change %, agreement pp')
        for i,name in enumerate(labels):
            print(name,'MB/token KL agreement',np.round([1.617*t[i,3]/(24*384),t[i,0]/t[i,2],100*t[i,1]/t[i,2]],6),
                  'delta',changes(t)[i].round(4))
            if i:
                print('95% bounds',np.percentile(changes(b)[:,i],[2.5,97.5],axis=0).round(4))
        print('trained vs initial',changes(t[[1,2]])[1])
        print('trained incl warm savings',100*(1-t[2,6]/t[0,6]))
        for name,x in [('coding',z[:12]),('chat',z[12:])]:
            print(name,changes(x.sum(0))[2])
        delta=changes(t)
        ok=(delta[:,1]<=0)&(delta[:,2]>=0)
        print('observed matching trained variants',[(n,delta[i,0]) for i,n in enumerate(labels) if i>=2 and ok[i] and delta[i,0]>0])

if __name__=='__main__':
    report()
