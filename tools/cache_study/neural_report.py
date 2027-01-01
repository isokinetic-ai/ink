"""Read-matched paired comparison. Resample each session with its three capacities."""
from pathlib import Path
import csv
import json
import numpy as np

out=Path('eval_runs/neural_gate')
caps=(534,867,1199)
policies=('rank8','current','current_light','current_heavy','neural','neural_light','neural_heavy')


def load(out=out,policies=policies,n=48):
    names=[r['name'] for r in json.loads((out/'split.json').read_text())]
    assert len(names)==len(set(names))==n
    items={}
    with (out/'test.csv').open() as f:
        for row in csv.DictReader(f):
            key=(row.pop('session'),int(row.pop('slots')),row.pop('policy'))
            assert key not in items
            items[key]=[float(row[k]) for k in ('kl_sum','correct','positions','reads','hits','skips',
                                                'total_reads','total_hits','total_skips')]
    assert len(items)==n*3*7
    x=np.array([[[items[name,c,p] for p in policies] for c in caps] for name in names])
    assert np.isfinite(x).all() and np.all(x[...,2]==x[:,:1,:1,2])
    assert np.all(x[...,3:6].sum(-1)==384**2) and np.all(x[...,6:].sum(-1)==512*384)
    assert np.all(x[...,1]<=x[...,2])
    return names,x


def equal(x,index=3):
    ref=x[...,0,:]
    result=[ref]
    weights=[]
    for i in (1,4):
        gate=x[...,i,:]
        alt=np.where((ref[...,index]>gate[...,index])[...,None],x[...,i+1,:],x[...,i+2,:])
        diff=alt[...,index]-gate[...,index]
        p=np.divide(ref[...,index]-gate[...,index],diff,out=np.zeros_like(diff),where=diff!=0)
        assert np.all((p>=0)&(p<=1)), 'unbracketed read count'
        y=gate+(alt-gate)*p[...,None]
        assert np.allclose(y[...,index],ref[...,index])
        result.append(y)
        weights.append(p)
    return np.stack(result,axis=-2),weights


def report(label,x,reference='rank8',candidate='neural',group_size=24):
    rng=np.random.default_rng(305)
    # Keep workload proportions fixed in the composite estimate.
    n=len(x)
    groups=[np.arange(n)] if n==group_size else np.split(np.arange(n),2)
    draws=np.column_stack([rng.choice(g,(5000,len(g))) for g in groups])
    boot=np.zeros((len(draws),)+x.shape[1:])
    for j in range(n):
        boot+=x[draws[:,j]]
    totals=x.sum(0)
    y,mix=equal(totals)
    z,_=equal(boot)
    print(label,n,'sessions',int(y[0,0,2]),'targets/budget')
    for i,cap in enumerate((*caps,'pool')):
        def take(a):
            return a.sum(-3) if i==3 else a[...,i,:,:]
        v=take(y)
        b=take(z)
        raw=take(totals)[[0,1,4]]
        print(cap,'MB/token',np.round(raw[:,3]*1.617/(384*n*(3 if i==3 else 1)),3),
              'raw KL',np.round(raw[:,0]/raw[:,2],6),'matched KL',np.round(v[:,0]/v[:,2],6),
              'top1',np.round(100*v[:,1]/v[:,2],3))
        if i<3:
            print('mix',*[round(float(p[i]),4) for p in mix])
        g=100*(1-b[:,1,0]/b[:,0,0])
        print(f'current vs {reference} KL gain',round(100*(1-v[1,0]/v[0,0]),2),np.percentile(g,[2.5,97.5]).round(2))
        for j,name in [(0,reference),(1,'current')]:
            gains=100*(1-b[:,2,0]/b[:,j,0])
            top=100*(b[:,2,1]-b[:,j,1])/b[:,j,2]
            print(name,'KL gain',round(100*(1-v[2,0]/v[j,0]),2),np.percentile(gains,[2.5,97.5]).round(2),
                  'top1 delta CI',np.percentile(top,[2.5,97.5]).round(3))
    # Rematch after removing each individual session to expose influential traces.
    loo,_=equal(totals-x)
    loss=loo[...,0].sum(axis=1)
    for j,name in [(0,reference),(1,'current')]:
        gain=100*(1-loss[:,2]/loss[:,j])
        print(f'leave-one-out {candidate} gain vs',name,round(gain.min(),2),round(gain.max(),2))
    print(f'largest {reference} loss share',round(x[:,:,0,0].sum(1).max()/x[:,:,0,0].sum(),4))
    full,_=equal(totals,6)
    print('warm-up included KL',np.round(full[:,:,0].sum(0)/full[:,:,2].sum(0),6))
    losses=[x[:,:,0,0].sum(1)]
    for i,p in zip((1,4),mix):
        alt=np.where(totals[:,0,3]>totals[:,i,3],x[:,:,i+1,0],x[:,:,i+2,0])
        losses.append(((1-p)*x[:,:,i,0]+p*alt).sum(1))
    print(f'{candidate} wins vs {reference}, current',*(int((losses[2]<v).sum()) for v in losses[:2]))


if __name__=='__main__':
    names,x=load()
    report('combined',x)
    for label in ('coding','chat'):
        report(label,x[[s.startswith(label) for s in names]])
