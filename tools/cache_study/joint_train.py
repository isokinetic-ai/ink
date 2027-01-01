"""Final-vocabulary distillation with evolving student-route cache replays."""
from joint_model import Joint,load_neo,mx,np,lib,out,train_rows,caps
import time
from pathlib import Path

def replay(ids,cap):
    e=np.ascontiguousarray(ids,np.uint8)
    n=len(e)
    assert e.shape==(n,48,4)
    hot=np.empty((n,48,128),np.uint8)
    lib.history(cap,n,e.ctypes.data,hot.ctypes.data)
    return mx.array(hot.transpose(1,0,2)).astype(mx.float32)

def logits(m,ids,pos):
    m.visit=0
    m.traces=[]
    m.cost=[]
    h=m.model.model(ids[None])
    assert m.visit==48
    z=m.model.logits_from_hidden(h[:,pos,:])[0].astype(mx.float32)
    return z-mx.logsumexp(z,-1,keepdims=True)

def main():
    m=Joint()
    load_neo(m)
    rows=train_rows()
    rng=np.random.default_rng(217)
    p={'r':mx.zeros((24,128,2307)),'g':mx.zeros((24,128,4608))}
    # Start with a modest cache preference on the actual top-four model.
    p['r'][:,:,2305]=.0015
    m.strength=1.
    def loss(params,ids,pos,target):
        m.params=params
        lp=logits(m,ids,pos)
        kl=mx.where(mx.isfinite(target),mx.exp(target)*(target-lp),0.).sum(1).mean()
        cost=mx.stack(m.cost).mean()
        return kl+lam*cost,(kl,cost,mx.stack(m.traces,1))
    vg=mx.value_and_grad(loss)
    mean={k:0. for k in p};var=mean.copy()
    rate={'r':mx.array(np.r_[np.full(2304,1.2e-6),1.e-5,4e-5,2e-5].astype(np.float32)),'g':.00075}
    start=time.monotonic()
    schedule=rng.integers(0,3,len(rows))
    history={}
    targets={}
    step=0
    for epoch in range(6):
        for j in rng.permutation(len(rows)):
            name=rows[j]['name']
            if name not in targets:
                with np.load(f'eval_runs/output_gate/{name}.npz') as r:
                    ids=r['ids']; modes=r['modes']
                k=int(np.argmax(np.convolve(modes[1:].astype(int),np.ones(256),'valid')))
                pos=np.flatnonzero(modes[k+1:k+257])
                pos=pos[np.linspace(0,len(pos)-1,min(64,len(pos)),dtype=int)]
                ids=mx.array(ids[k:k+256]);pos=mx.array(pos.astype(np.int32))
                m.mode='teacher'
                target=logits(m,ids,pos)
                trace=mx.stack(m.traces,1)
                mx.eval(target,trace)
                history[name]=np.array(trace,np.uint8)
                targets[name]=(ids,pos,target)
            ids,pos,target=targets[name]
            c=int((schedule[j]+epoch)%3)
            m.cap=(caps[c]-867)/333
            m.mode='train'
            m.hot=replay(history[name],caps[c])
            lam=.005+.035*min(1,step/126)
            (value,(kl,cost,trace)),grad=vg(p,ids,pos,target)
            step+=1
            for key in p:
                g=grad[key]
                mean[key]=.9*mean[key]+.1*g
                var[key]=.999*var[key]+.001*g*g
                p[key]=p[key]-rate[key]*(1-.6*step/252)*(mean[key]/(1-.9**step))/(mx.sqrt(var[key]/(1-.999**step))+1e-8)
            mx.eval(p,mean,var,kl,cost,trace)
            assert np.isfinite(float(kl)) and np.isfinite(float(cost))
            history[name]=np.array(trace,np.uint8)
            if step==1 or step%10==0 or step%42==0:
                print(step,caps[c],name,'KL',float(kl),'cold',float(cost),'rms',[float(mx.sqrt(mx.mean(v*v))) for v in p.values()],'seconds',time.monotonic()-start)
            if step==1:
                assert float(mx.abs(grad['r'][:,:,:2304]).sum())>0 and float(mx.abs(grad['g']).sum())>0
            m.params=None
            m.traces=[];m.cost=[]
        mx.save_safetensors(str(out/f'epoch{epoch+1}.safetensors'),p)

if __name__=='__main__':main()
