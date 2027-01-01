"""Paired session bootstrap, rematching the aggregate read budget on each draw."""
import csv
import json
from pathlib import Path
import numpy as np

out=Path('eval_runs/closed_gate')
names=[m['name'] for m in json.loads((out/'split.json').read_text())]
caps=[534,867,1199]
policies=['rank8','nominal','light','heavy']


def load():
    rows={}
    with (out/'test.csv').open() as f:
        for r in csv.DictReader(f):
            k=r.pop('session'),int(r.pop('slots')),r.pop('policy')
            assert k not in rows
            rows[k]=[float(r[c]) for c in ('kl_sum','correct','positions','reads','hits','skips',
                                         'total_reads','total_hits','total_skips')]
    assert len(rows)==len(names)*len(caps)*len(policies)
    data=np.array([[[rows[n,c,p] for p in policies] for c in caps] for n in names])
    assert np.isfinite(data).all()
    assert np.all(data[...,3:6].sum(-1)==128*384)
    assert np.all(data[...,6:].sum(-1)==192*384)
    assert np.all(data[...,2]==data[:,:1,:1,2])
    return data


def mix(x,index=3):
    ref,gate,light,heavy=np.moveaxis(x,-2,0)
    other=np.where((ref[...,index]>gate[...,index])[...,None],light,heavy)
    delta=other[...,index]-gate[...,index]
    frac=np.divide(ref[...,index]-gate[...,index],delta,out=np.zeros_like(delta),where=delta!=0)
    if not np.all((frac>=0)&(frac<=1)):
        raise ValueError('read counts do not bracket reference')
    equal=gate+(other-gate)*frac[...,None]
    assert np.allclose(equal[...,index],ref[...,index])
    return equal,frac


def report(x,group):
    totals=x.sum(axis=0)
    rng=np.random.default_rng(771)
    boot=x[rng.integers(len(x),size=(5000,len(x)))].sum(axis=1)
    # Match each budget separately before pooling. Resample the same sessions at every budget.
    y,f=mix(totals)
    b,_=mix(boot)
    print(group,len(x),'sessions,',int(totals[0,0,2]),'targets per capacity')
    for i,cap in enumerate(caps+['pooled']):
        def select(z):
            return z.sum(axis=-2) if i==3 else z[...,i,:]
        ref=select(totals[:,0])
        raw=select(totals[:,1])
        matched=select(y)
        bs=select(b)
        control=select(boot[:,:,0])
        delta=100*(1-bs[:,0]/control[:,0])
        gap=100*(bs[:,1]-control[:,1])/control[:,2]
        n=len(x)*128*(3 if i==3 else 1)
        print(cap,'MB/t',round(1.617*ref[3]/n,3),round(1.617*raw[3]/n,3),
              'KL',*(round(z[0]/z[2],6) for z in (ref,raw,matched)),
              'agree',*(round(100*z[1]/z[2],3) for z in (ref,raw,matched)),
              'gain%',round(100*(1-matched[0]/ref[0]),2),np.round(np.percentile(delta,[2.5,97.5]),2),
              'top1 pp CI',np.round(np.percentile(gap,[2.5,97.5]),3))
        if i<3:
            print('mixture',round(f[i],4),'light' if raw[3]<ref[3] else 'heavy',
                  'nominal KL wins',int((x[:,i,1,0]<x[:,i,0,0]).sum()),
                  'reads',int(ref[3]),int(raw[3]))
    full,_=mix(totals,6)
    print('KL reduction incl warm-up reads',round(100*(1-full[:,0].sum()/totals[:,0,0].sum()),2))
    print('Pooled session wins under matched mix',int((np.stack([
        x[:,j,1,0]*(1-f[j])+x[:,j,2 if totals[j,1,3]<totals[j,0,3] else 3,0]*f[j]
        for j in range(3)]).sum(0)<x[:,:,0,0].sum(1)).sum()))


if __name__=='__main__':
    data=load()
    report(data,'all')
    for group in ('coding','chat'):
        report(data[[n.startswith(group) for n in names]],group)
