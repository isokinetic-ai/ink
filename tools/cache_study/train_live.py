"""Black-box joint fit on development sessions only. Each row owns a fresh cache."""
from closed import Live, caps, out, development
import json
import numpy as np

# Rank-seven retention bonus, group sensitivity scale and cold threshold.
# Include a uniform confidence gate and progressively more rank-biased alternatives.
grid=[(-1,0,0),(0,0,.58),(.12,0,.64),(.3,0,.73),(.5,0,.83),
      (.12,.12,.64),(.30,.18,.73),(.5,.20,.83),(.35,.06,.755)]
length,warm=96,24


def fit():
    model=Live()
    configs=[(cap,*g,1.) for cap in caps for g in grid]
    batches=[]
    for i in range(0,10,2):
        batch=[development(j,length) for j in range(i,i+2)]
        z=model.run(batch,configs,length,warm).reshape(2,len(caps),len(grid),9)
        batches.append(z)
        np.save(out/'training.npy',np.concatenate(batches))
    data=np.concatenate(batches)
    # Equal weight per session and capacity. Prevent a single high-loss session
    # dominating, penalize additional reads without rewarding quality sacrifice.
    kl=data[...,0]/data[...,2]
    traffic=data[...,3].sum(0)
    relative=traffic/traffic[:,:1]
    score=np.log((kl+.002)/(kl[:,:,:1]+.002)).mean((0,1))+5*np.maximum(relative-1,0).mean(0)
    best=int(np.argmin(score[1:]))+1
    for k,g in enumerate(grid):
        print(g,'objective',round(score[k],4),'read ratios',relative[:,k],'KL',kl[:,:,k].mean())
    checkpoint=dict(caps=caps,grid=grid,scores=score.tolist(),best=best,gate=grid[best],fit_sessions=10,
                    warm=warm,length=length)
    (out/'live_gate.json').write_text(json.dumps(checkpoint,indent=2))
    print('selected',checkpoint['gate'],flush=True)


if __name__=='__main__':
    fit()
