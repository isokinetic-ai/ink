"""Antithetic evolution strategy on the final distribution of a live, hard gate."""
import os
os.environ['INK_STUDY_LIB']='/tmp/ink-neural.dylib'
from closed import Live, caps, development
from pathlib import Path
import numpy as np
import json

out=Path('eval_runs/neural_gate')
base=tuple(json.loads(Path('eval_runs/closed_gate/live_gate.json').read_text())['gate'])


def score(data):
    # Per-session KL ratio versus the current gate. Charge for any excess traffic.
    kl=data[...,0]/data[...,2]
    ratio=data[...,3].sum(0)/data[...,3].sum(0)[:,:1]
    return np.log((kl+.002)/(kl[:,:,:1]+.002)).mean((0,1))+6*np.maximum(0,ratio-1).mean(0)


def candidates(model,samples,nets,length,warm):
    cfg=[]
    attached={}
    for cap in caps:
        cfg.append((cap,*base,1))
        for net in nets:
            attached[len(cfg)]=net
            cfg.append((cap,*base,1))
    return model.run(samples,cfg,length,warm,attached).reshape(len(samples),3,len(nets)+1,9)


def train():
    rng=np.random.default_rng(1283)
    model=Live()
    theta=np.r_[rng.normal(0,.27,80),np.full(8,.12),np.zeros(9)]
    scale=np.r_[np.full(88,.06),np.full(8,.045),.02]
    snapshots=[]
    order=np.concatenate([rng.permutation(10) for _ in range(4)])
    for step in range(12):
        # Paired perturbations use identical examples and initial cache state.
        delta=rng.choice([-1.,1.],size=(3,97))*scale*(1-step*.045)
        nets=np.concatenate([theta+delta,theta-delta])
        samples=[development(i,96) for i in order[3*step:3*step+3]]
        a=candidates(model,samples,nets,96,24)
        loss=score(a)[1:]
        advantage=np.tanh((loss[3:]-loss[:3])/.15)
        theta+=.55*(delta*advantage[:,None]).mean(axis=0)
        print('step',step+1,'loss',loss.round(4),'norm',np.linalg.norm(theta[88:]),flush=True)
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
             step=3*(best+1),scores=losses)


if __name__=='__main__':
    train()
