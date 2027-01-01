"""Distill under the reversible carve, seeded by the joint top-four student."""
from joint_model import Joint,load_neo,mx,np,out,train_rows,caps
from joint_train import logits,replay
from reversible import Carve,markers,count,dest
import time

def prepare(m):
    tags=markers(m.tok)
    prior=np.zeros(3072)
    items=[]
    for row in train_rows():
        with np.load('eval_runs/output_gate/'+row['name']+'.npz') as r:
            ids,modes=r['ids'],r['modes']
        # Select a structure-rich span using training tokens only.
        marks=np.isin(ids,tags)
        weights=modes[1:].astype(float)+4*marks[1:]
        k=int(np.argmax(np.convolve(weights,np.ones(320),'valid')))
        mark=marks[k:k+320]
        boundary=mark|marks[k+1:k+321]
        valid=np.flatnonzero(modes[k+1:k+321]&~boundary)
        selected=valid[np.linspace(0,len(valid)-1,min(64,len(valid)),dtype=int)]
        positions=np.unique(np.r_[selected,np.flatnonzero(boundary)])
        assert len(positions)
        ids=mx.array(ids[k:k+320])
        pos=mx.array(positions.astype(np.int32))
        m.mode='teacher'
        lp=logits(m,ids,pos)
        trace=mx.stack(m.traces,1)
        mx.eval(lp,trace)
        routes=np.array(trace,np.uint8)
        prior+=count(routes[boundary])
        items.append((ids,pos,lp,mark,mx.array(1.+2.*boundary[positions],mx.float32),routes))
    assert prior.sum()>0
    np.save(dest/'prior.npy',prior)
    print('training boundary positions',int(prior.sum()/192),'targets',sum(len(t[1]) for t in items))
    return items,prior

def train():
    m=Joint()
    load_neo(m)
    items,prior=prepare(m)
    history=[r[-1] for r in items]
    m.mode='train'
    m.strength=1.
    m.hot_scale=16.
    m.carve=Carve()
    p=mx.load(str(out/'epoch6.safetensors'))
    def loss(params,ids,pos,target,weights):
        m.params=params
        lp=logits(m,ids,pos)
        terms=mx.where(mx.isfinite(target),mx.exp(target)*(target-lp),0.).sum(1)
        kl=(terms*weights).sum()/weights.sum()
        cold=mx.stack(m.cost).mean()
        return kl+.04*cold,(kl,cold,mx.stack(m.traces,1))
    vg=mx.value_and_grad(loss)
    mean={k:0. for k in p};var=mean.copy()
    rate={'r':mx.array(np.r_[np.full(2304,8e-7),7e-6,5e-6,3e-6].astype(np.float32)),'g':.00055}
    rng=np.random.default_rng(982)
    schedule=rng.integers(0,3,len(items))
    step=0
    start=time.monotonic()
    for epoch in range(6):
        for j in rng.permutation(len(items)):
            ids,pos,target,mark,weights,_=items[j]
            cap=caps[(schedule[j]+epoch)%3]
            m.cap=(cap-867)/333
            m.hot=replay(history[j],cap)
            m.carve.training(history[j],prior,cap,mark,.045*min(1.,(epoch+1)/3))
            (_, (kl,cold,trace)),grad=vg(p,ids,pos,target,weights)
            step+=1
            for key in p:
                g=grad[key]
                mean[key]=.9*mean[key]+.1*g
                var[key]=.999*var[key]+.001*g*g
                p[key]=p[key]-rate[key]*(1-.6*step/252)*(mean[key]/(1-.9**step))/(mx.sqrt(var[key]/(1-.999**step))+1e-8)
            mx.eval(p,mean,var,kl,cold,trace)
            assert np.isfinite(float(kl)) and np.isfinite(float(cold))
            history[j]=np.array(trace,np.uint8)
            if step==1:
                assert float(mx.abs(grad['r'][:,:,:2304]).sum())>0 and float(mx.abs(grad['g']).sum())>0
            if step==1 or step%10==0 or step%42==0:
                print(step,cap,'KL',float(kl),'cold',float(cold),'seconds',time.monotonic()-start)
            m.params=None
            m.traces=[];m.cost=[]
        mx.save_safetensors(str(dest/f'epoch{epoch+1}.safetensors'),p)

if __name__=='__main__':train()
