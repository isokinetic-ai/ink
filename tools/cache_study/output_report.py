"""Token-weighted quality at equal total replay reads, with paired session intervals."""
from pathlib import Path
import csv
import json
import numpy as np

out=Path('eval_runs/output_gate')
policies=['rank8','matched','fewer','more']


def read():
    manifest=json.loads((out/'split.json').read_text())
    assert len({m['session'] for m in manifest})==len({m['prefix'] for m in manifest})==len(manifest)
    prior=[json.loads(p.read_text()) for p in Path('eval_runs/routes_public/long').glob('*.json')]
    fresh=[m for m in manifest if m['name'].startswith(('chat-','coding-'))]
    assert len(fresh)==32 and not {m['session'] for m in fresh}.intersection(m['session'] for m in prior)
    repos=[m['repo'] for m in fresh if m['name'].startswith('coding-')]
    assert len(set(repos))==16 and not set(repos).intersection(m['repo'] for m in prior)
    rows={}
    with (out/'test.csv').open() as f:
        for r in csv.DictReader(f):
            k=r.pop('name'),r.pop('policy')
            assert k not in rows
            rows[k]=[float(r[c]) for c in ('positions','kl','hits','skips','reads','skipped_hits')]
    names=sorted(m['name'] for m in fresh)
    x=np.array([[rows[(n,p)] for p in policies] for n in names])
    assert np.all(x[:,0,3]==x[:,1,3]) and np.isfinite(x).all()
    assert np.all(x[:,:,0]==x[:,:1,0])
    x[:,:,1]*=x[:,:,0]
    return names,x


def matched(t):
    # Choose the bracketing operating points by read count alone, never by loss.
    target=t[...,0,4]
    a=t[...,1,:]
    b=np.where((a[...,4]>target)[...,None],t[...,3,:],t[...,2,:])
    denom=b[...,4]-a[...,4]
    frac=np.divide(target-a[...,4],denom,out=np.zeros_like(target),where=denom!=0)
    if not np.all((frac>=0)&(frac<=1)):
        raise ValueError('No bracket for some resamples')
    y=a+(b-a)*frac[...,None]
    assert np.allclose(y[...,4],target)
    return y,frac


def report(label,x):
    t=x.sum(axis=0)
    y,frac=matched(t)
    print(label,len(x),'sessions, alternate mix',round(float(frac),4))
    for policy,v in zip(policies+['equal IO'],[*t,y]):
        n,loss,hits,drops,reads,stale=v
        print(policy,int(n),'KL %.6f top1 %.3f%% reads %d MB/token %.3f stale %.2f%%'%
              (loss/n,100*hits/n,round(reads),reads*1.617/(1024*len(x)),100*stale/drops))
    rng=np.random.default_rng(284)
    draws=x[rng.integers(len(x),size=(5000,len(x)))].sum(axis=1)
    boot,_=matched(draws)
    print('KL reduction %%',100*(1-y[1]/t[0,1]),np.percentile(100*(1-boot[:,1]/draws[:,0,1]),[2.5,97.5]))
    print('top1 change pp',100*(y[2]-t[0,2])/y[0],np.percentile(100*(boot[:,2]-draws[:,0,2])/boot[:,0],[2.5,97.5]))
    print('raw KL wins',int((x[:,1,1]<x[:,0,1]).sum()))


if __name__=='__main__':
    names,x=read()
    report('combined',x)
    for group in ['coding','chat']:
        report(group,x[[n.startswith(group) for n in names]])
