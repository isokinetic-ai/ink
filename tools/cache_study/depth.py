"""Learn when to shift cold skips across tokens, keeping the expert scorer frozen."""
import os
os.environ['INK_STUDY_LIB']='/tmp/ink-depth.dylib'
from closed import Live, caps, development
from pathlib import Path
import numpy as np

out=Path('eval_runs/depth_gate')
fit=np.load('eval_runs/neural_gate/model.npz')
base=tuple(fit['base'])
scorer=fit['weights']


class Controller:
    def __init__(self,cfg,heads):
        self.idx=np.array(list(heads))+1  # zero is the teacher
        self.w=np.stack(list(heads.values()))
        self.q=np.array([0]+[c[-1] for c in cfg],np.float32)
        self.cap=(np.array([cfg[i][0] for i in heads])-867)/333
        self.prev=self.bank=0.
        self.avg=None
        self.history=[]
        self.traffic=[]

    def update(self,info,reads):
        # Only this student's completed token can inform its next quota.
        h,p=info[:,self.idx].transpose(2,0,1)
        now=reads[:,self.idx]
        r=(now-self.prev)/100.
        self.prev=now
        if self.avg is None:
            self.avg=h.copy()
        x=np.stack([h/3-1,p*2-1,(h-self.avg)/2,r-1,
                    np.broadcast_to(self.cap,h.shape),np.ones_like(h)],-1)
        self.avg=.9*self.avg+.1*h
        hidden=np.tanh(np.einsum('bni,nij->bnj',x,self.w[:,:24].reshape(-1,6,4)))
        drive=np.tanh(np.einsum('bnj,nj->bn',hidden,self.w[:,24:]))
        shift=np.clip(.8*drive-.05*self.bank,-.75,.75)
        self.bank=self.bank+shift
        self.traffic.append(reads.copy())
        self.history.append(shift.copy())
        q=np.broadcast_to(self.q,reads.shape).copy()
        q[:,self.idx]*=1+shift
        return q


def candidates(model,samples,nets,length,warm):
    cfg=[]
    heads={}
    for cap in caps:
        cfg.append((cap,*base,1))
        for net in nets:
            heads[len(cfg)]=net
            cfg.append((cap,*base,1))
    return model.run(samples,cfg,length,warm,dict.fromkeys(range(len(cfg)),scorer),
                     Controller(cfg,heads)).reshape(len(samples),3,len(nets)+1,9)

def score(data):
    # Per-session KL ratio versus the fixed neural gate. Charge for any excess traffic.
    kl=data[...,0]/data[...,2]
    ratio=data[...,3].sum(0)/data[...,3].sum(0)[:,:1]
    return np.log((kl+.002)/(kl[:,:,:1]+.002)).mean((0,1))+6*np.maximum(0,ratio-1).mean(0)


def train():
    rng=np.random.default_rng(1283)
    model=Live()
    model.mx.set_cache_limit(512*1024**2)
    theta=np.r_[rng.normal(0,.5,24),np.zeros(4)]
    scale=np.full(28,.24)
    snapshots=[]
    order=np.concatenate([rng.permutation(10) for _ in range(4)])
    for step in range(12):
        # Paired perturbations use identical examples and initial cache state.
        delta=rng.choice([-1.,1.],size=(3,28))*scale*(1-step*.045)
        nets=np.concatenate([theta+delta,theta-delta])
        samples=[development(i,96) for i in order[3*step:3*step+3]]
        a=candidates(model,samples,nets,96,24)
        loss=score(a)[1:]
        advantage=np.tanh((loss[3:]-loss[:3])/.15)
        theta+=.55*(delta*advantage[:,None]).mean(axis=0)
        print('step',step+1,'loss',loss.round(4),'norm',np.linalg.norm(theta[24:]),flush=True)
        np.save(out/f'step-{step+1:02d}.npy',theta)
        if step in (2,5,8,11):
            snapshots.append(theta.copy())
    val=[]
    for i in range(5):
        with np.load(f'eval_runs/output_gate/validation-{i:02d}.npz') as r:
            ids,m=r['ids'],r['modes']
            start=int(np.argmax(np.convolve(m[1:].astype(int),np.ones(160),mode='valid')))
            val.append((ids[start:start+160],m[start+1:start+161]))
    a=candidates(model,val,snapshots,160,32)
    np.save(out/'validation.npy',a)
    losses=score(a)
    best=int(np.argmin(losses[1:]))
    print('validation',losses,'selected',3*(best+1),flush=True)
    np.savez(out/'model.npz',weights=snapshots[best].astype(np.float32),base=base,
             scorer=scorer,step=3*(best+1),scores=losses)


if __name__=='__main__':
    train()
