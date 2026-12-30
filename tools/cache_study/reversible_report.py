"""Paired comparisons on the same inputs. No session-level policy selection."""
import numpy as np
from pathlib import Path
from joint_report import delta
root=Path('eval_runs/reversible')
z=np.load(root/'test.npz')
a=z['data']
assert a.shape==(24,3,4,9) and np.isfinite(a).all()
assert (a[...,2]==a[:,:1,:1,2]).all() and (a[...,3:5].sum(-1)==384*192).all()
def field(k):
    return np.concatenate([np.load(root/f'trace{i}.npz')[k] for i in (0,8,16)]).sum(0)
esc=field('escapes')
prot=field('protected')
rng=np.random.default_rng(473)
idx=np.column_stack([rng.integers(0,12,(5000,12)),rng.integers(12,24,(5000,12))])
print('targets',a[:,0,0,2].sum(),'protected',prot[0,2])
for c,cap in enumerate((534,867,1199)):
    x=a[:,c]
    t=x.sum(0)
    b=x[idx].sum(1)
    print(cap,'MB/token, KL, agreement %, savings %, KL change %, agreement pp vs joint16')
    for i,name in enumerate(z['labels']):
        print(name,round(t[i,3]*1.617408/(24*384),3),round(t[i,0]/t[i,2],6),round(100*t[i,1]/t[i,2],3),delta(t)[i].round(3))
    print('healed 95%',np.percentile(delta(b)[:,2],[2.5,97.5],axis=0).round(3))
    print('healed vs unhealed',delta(t[[1,2]])[1].round(3))
    print('healed vs disabled',delta(t[[3,2]])[1].round(3))
    print('outside preferred % of non-marker calls',100*esc[c,2]/((24*448-prot[c,2])*192))
    for label,domain in [('coding',x[:12]),('chat',x[12:])]:
        print(label,delta(domain.sum(0))[2].round(3))
