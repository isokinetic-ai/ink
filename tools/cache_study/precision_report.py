"""Choose expert groups on development traces, measure bytes on other sessions."""
from pathlib import Path
import numpy as np
out=Path('eval_runs/router_ft')
dev,test=[np.loadtxt(out/f'{name}.txt') for name in ('dev','traffic')]
assert dev.shape==test.shape==(3072,5)
loop=np.arange(6*128,18*128)
def best(keys,score):
    return keys[np.argsort(-score[keys],kind='stable')[:384]]

# Prior equivalent to 100 opportunities at the pooled rate.
rate=(dev[:,1]+100*dev[:,1].sum()/dev[:,0].sum())/(dev[:,0]+100)
recurring=best(loop,rate)
print('held-out repeat rate',test[recurring,1].sum()/test[recurring,0].sum())
for i,cap in enumerate((534,867,1199),2):
    traffic=test[:,i]
    print(cap,'total reads',traffic.sum())
    for label,group in [('all loop',loop),('recurring',recurring),
                        ('read-heavy loop',best(loop,dev[:,i])),
                        ('read-heavy overall',best(np.arange(3072),dev[:,i]))]:
        share=100*traffic[group].sum()/traffic.sum()
        print(label,'traffic %',round(share,3),'25% smaller saving %',round(share*.25,3))
