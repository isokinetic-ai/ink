"""Fit visit-group drop costs from final softmax KL. No base-model updates."""
import json
import subprocess
from pathlib import Path
import sys
import numpy as np
from adapter import Model

out=Path('eval_runs/output_gate')


class Gate(Model):
    def _route(self,layer,mlp):
        base=super()._route(layer,mlp)
        def route(x):
            ids,w=base(x)
            v=len(self.weights)
            assert layer==self.visit_layers[v]
            self.weights.append(w[:,6:]/mlp.route_scale)
            if 'drop' in self.policy:
                tail=w[:,6:]*(1-self.policy['drop'][:,v,:])
                w=self.mx.concatenate([w[:,:6],tail],axis=1)
                w=w/w.sum(-1,keepdims=True)*mlp.route_scale
            return ids,w
        return route

    def forward(self,ids,positions,drop=None):
        mx=self.mx
        self.log,self.weights=[],[]
        policy={'top_k':8}
        if drop is not None:
            policy['drop']=mx.array(drop.astype(np.float32))
        lp=self.log_probs(ids,positions,policy)
        routes=mx.stack(self.log,1)
        weights=mx.stack(self.weights,1)
        mx.eval(lp,routes,weights)
        self.log,self.weights=None,[]
        return lp,np.asarray(routes),np.asarray(weights)


def compare(mx,teacher,student):
    diff=mx.where(mx.isfinite(teacher),mx.exp(teacher)*(teacher-student),0.)
    kl=float(mx.sum(diff)/teacher.shape[0])
    agree=int(mx.sum(mx.argmax(teacher,-1)==mx.argmax(student,-1)))
    assert np.isfinite(kl)
    return kl,agree


def cases(model,group):
    for item in json.loads((out/'split.json').read_text()):
        name=item['name']
        if name.split('-')[0]!=group:
            continue
        with np.load(out/(name+'.npz')) as row:
            ids,modes=row['ids'],row['modes']
        ix=np.flatnonzero(modes[1:])
        positions=np.zeros(len(ids),int)
        positions[ix[np.linspace(0,len(ix)-1,min(128,len(ix)),dtype=int)]]=1
        ref,routes,weights=model.forward(ids,positions)
        raw=np.column_stack([modes,routes.reshape(len(ids),-1)])
        path=out/(name+'.bin')
        raw.tofile(path)
        flags=subprocess.check_output(['/tmp/output-budget','mask',path])
        cold=np.frombuffer(flags,np.uint8).reshape(-1,48,2).astype(bool)
        yield name,ids,positions,ref,cold,weights
        model.mx.clear_cache()


def fit(model):
    costs=[]
    for name,ids,pos,ref,cold,w in cases(model,'fit'):
        loss=[]
        for g in range(8):
            # Isolate the effect of cold tail drops in six consecutive visits.
            drop=np.zeros_like(cold)
            drop[:,6*g:6*g+6]=cold[:,6*g:6*g+6]
            lp,_,_=model.forward(ids,pos,drop)
            kl,_=compare(model.mx,ref,lp)
            loss.append(kl*len(ids)/drop.sum())
        print(name,loss,flush=True)
        costs.append(loss)
        np.save(out/'ablations.npy',costs)
    # Robust geometric location of each group's per-drop KL, in log space.
    logcost=np.log(np.maximum(costs,1e-9))
    theta=np.median(logcost-logcost.mean(axis=1,keepdims=True),axis=0)
    np.save(out/'sensitivity.npy',theta)
    print('log costs',theta,flush=True)


if __name__=='__main__':
    fit(Gate())
