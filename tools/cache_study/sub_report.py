"""Offline convex envelope of observed policies. Never tune an online gate here."""
from pathlib import Path
import numpy as np

out=Path('eval_runs/substitution')
caps=[534,867,1199]
rng=np.random.default_rng(476)
def draws(n,m):
    return np.column_stack([rng.integers(0,m,(5000,m)),rng.integers(m,n,(5000,n-m))])

def frontier(x):
    # Session-randomized mixtures. For two quality constraints, vertices
    # have support <=3. Only mix oracle variants with baseline.
    from itertools import combinations
    x=x[...,:4,:]
    cost=x[...,3]
    objective=100*(1-cost/cost[...,:1])
    kl=x[...,0]-x[...,:1,0]
    loss=x[...,:1,1]-x[...,1]
    best=np.zeros_like(kl[...,0])
    for i in range(4):
        best=np.maximum(best,np.where((kl[...,i]<=0)&(loss[...,i]<=0),objective[...,i],0))
    for i,j in combinations(range(1,4),2):
        for a,b in [(kl,loss),(loss,kl)]:
            diff=a[...,j]-a[...,i]
            w=np.divide(a[...,j],diff,out=np.zeros_like(diff),where=diff!=0)
            ok=(diff!=0)&(w>=0)&(w<=1)&(w*b[...,i]+(1-w)*b[...,j]<=1e-10)
            best=np.maximum(best,np.where(ok,w*objective[...,i]+(1-w)*objective[...,j],0))
    a=np.stack([kl[...,1:],loss[...,1:],np.ones_like(loss[...,1:])],-2)
    det=np.linalg.det(a)
    ok=np.abs(det)>1e-10
    w=np.linalg.solve(np.where(ok[...,None,None],a,np.eye(3)),np.broadcast_to([0.,0.,1.],a.shape[:-1])[...,None])[...,0]
    return np.maximum(best,np.where(ok&(w>=0).all(-1),(objective[...,1:]*w).sum(-1),0))

def loops():
    raw=np.loadtxt(out/'loops.txt',usecols=range(1,12)).reshape(112,3,3,11)
    assert (raw[:,:,:,0]==3968).all() and (raw[:,:,:,1]==np.array(caps)[:,None]).all()
    assert not raw[:,:,1:,5].any()
    x=raw.sum(0)
    print('overlap',x[0,0,3:5]/(96*x[0,0,0]))
    ids=draws(112,64)
    for c,r in enumerate(x):
        reads=r[:,6:].sum(-1)
        b=raw[ids,c,:,6:].sum((1,3))
        print(caps[c],'reads/token',reads/r[:,0],'lost',r[0,5],'savings',100*(1-reads/reads[0]),
              'CI',np.percentile(100*(1-b[:,1:]/b[:,:1]),[2.5,97.5],axis=0))

def report():
    batches=[np.load(out/f'batch{i}.npz') for i in range(0,24,6)]
    a=np.concatenate([x['data'] for x in batches])
    assert np.all(a[...,2]==a[:,:1,:1,2]) and np.isfinite(a).all()
    print('targets',a[:,0,0,2].sum(),'substitutions',sum(x['used'].sum(0) for x in batches))
    boot=a[draws(24,12)].sum(1)
    for c,cap in enumerate(caps):
        t=a[:,c].sum(0)
        b=boot[:,c]
        print(cap,'MB/t',t[:,3]*1.617/(24*192),'saving %',100*(1-t[:,3]/t[0,3]))
        print('KL',t[:,0]/t[:,2],'top1',100*t[:,1]/t[:,2])
        print('KL change % CI',np.percentile(100*(b[:,1:,0]/b[:,:1,0]-1),[2.5,97.5],axis=0))
        print('top1 pp CI',np.percentile(100*(b[:,1:,1]-b[:,:1,1])/b[:,:1,2],[2.5,97.5],axis=0))
        print('joint frontier',frontier(t),'resample percentiles',np.percentile(frontier(b),[2.5,50,97.5]))
        # Privileged final-output oracle: choose a whole rollout after seeing
        # every target. No splicing across incompatible cache or KV histories.
        z=a[:,c,:4]
        feasible=(z[:,:,0]<=z[:,:1,0])&(z[:,:,1]>=z[:,:1,1])
        chosen=np.argmin(np.where(feasible,z[:,:,3],np.inf),axis=1)
        selected=z[np.arange(len(z)),chosen].sum(0)
        print('hindsight',np.bincount(chosen,minlength=4),'saving',100*(1-selected[3]/t[0,3]),
              'KL',selected[0]/selected[2],'top1',100*selected[1]/selected[2])
        print('KL only savings',frontier(t*np.array([1,0,1,1,1,1,1,1,1])))
        # Select the mixture on 20 sessions and apply unchanged to four others.
        from scipy.optimize import linprog
        def mix(rows):
            t=rows.sum(0)
            result=linprog(t[:,3],A_ub=[t[:,0],-t[:,1]],b_ub=[t[0,0],-t[0,1]],
                           A_eq=[np.ones(4)],b_eq=[1],method='highs')
            assert result.success
            return result.x
        weights=mix(z)
        assert np.isclose(frontier(t),100*(1-weights@t[:4,3]/t[0,3]))
        held=np.zeros(9)
        for fold in range(6):
            test=np.arange(24)%6==fold
            held+=mix(z[~test])@z[test].sum(0)
        print('weights',weights,'crossfit saving %, KL change %, agreement pp',
              100*(1-held[3]/t[0,3]),100*(held[0]/t[0,0]-1),100*(held[1]-t[0,1])/held[2])
        for domain,g in [('code',a[:12]),('chat',a[12:])]:
            z=g[:,c].sum(0)
            print(domain,'KL',z[:,0]/z[:,2],'top1',100*z[:,1]/z[:,2],'frontier',frontier(z))

if __name__=='__main__':
    np.set_printoptions(precision=6,suppress=True)
    loops()
    report()
