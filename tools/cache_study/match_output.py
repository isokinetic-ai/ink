"""Development-only model selection, then independent matched-budget evaluation."""
import csv
import subprocess
import sys
import numpy as np
from output_gate import Gate, cases, compare, out


def audit(routes, drop):
    n=len(drop)
    data=np.column_stack([routes.reshape(n,384),drop.reshape(n,96)]).astype('u1')
    return tuple(map(int,subprocess.check_output(['/tmp/output-budget','audit','-'],input=data.tobytes()).split()))


def allocate(cold,weights,theta,confidence,rank,scale=1.):
    # One quota per token. Rank8 ties are broken by stable visit order.
    n=len(cold)
    quota=cold[:,:,1].sum(1)
    quota=np.rint(quota*scale).astype(int).clip(0,cold.sum((1,2)))
    cost=np.repeat(theta,6)[None,:,None]+confidence*np.log(weights.clip(1e-8))+np.array([rank,0])
    order=np.argsort(np.where(cold,cost,np.inf).reshape(n,-1),axis=1,kind='stable')
    drops=np.argsort(order,axis=1)<quota[:,None]
    drops=drops.reshape(cold.shape)
    assert not (drops & ~cold).any() and np.array_equal(drops.sum((1,2)),quota)
    return drops


def run(stage):
    validation=stage=='validation'
    if validation:
        theta=np.load(out/'sensitivity.npy')
        grid=[(0.,0.),(1.,0.),(2.,0.),(1.,.5),(2.,1.),(0.,1.)]
        losses=np.zeros(len(grid))
    else:
        fit=np.load(out/'selected.npz')
        theta=fit['theta']
        grid=[(float(fit['confidence']),float(fit['rank']))]
    model=Gate()
    with (out/(stage+'.csv')).open('w') as f:
        writer=csv.writer(f)
        writer.writerow('name policy positions kl hits skips reads skipped_hits'.split())
        for group in (['validation'] if validation else ['coding','chat']):
            for name,ids,pos,ref,cold,w in cases(model,group):
                baseline=cold.copy()
                baseline[:,:,0]=False
                policies=[('rank8',baseline)]
                if validation:
                    policies += [(str(i),allocate(cold,w,theta,a,b)) for i,(a,b) in enumerate(grid)]
                else:
                    a,b=grid[0]
                    policies += [(label,allocate(cold,w,theta,a,b,scale)) for label,scale in
                                 [('matched',1.),('fewer',.80),('more',1.20)]]
                for label,drop in policies:
                    lp,routes,_=model.forward(ids,pos,drop)
                    kl,hits=compare(model.mx,ref,lp)
                    reads,skipped_hits=audit(routes,drop)
                    writer.writerow([name,label,pos.sum(),kl,hits,drop.sum(),reads,skipped_hits])
                    f.flush()
                    if validation and label!='rank8':
                        losses[int(label)]+=kl*pos.sum()
                print(name,flush=True)
    if validation:
        a,b=grid[np.argmin(losses)]
        print('KL sums',losses,'selected',a,b,flush=True)
        np.savez(out/'selected.npz',theta=theta,confidence=a,rank=b)


if __name__=='__main__':
    assert sys.argv[1] in ('validation','test')
    run(sys.argv[1])
