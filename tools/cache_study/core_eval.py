"""Byte-budgeted closed-loop evaluation of mixed trellis experts and dense routers."""
import os
os.environ['INK_STUDY_LIB']='/tmp/ink-core.dylib'
from closed import Live,lib,ptr,caps,development
from core_profile import load_weights,out,train_rows
import numpy as np
import json,ctypes as ct
from pathlib import Path

lib.init_low.argtypes=[ptr,ptr]
lib.resident.argtypes=[ptr,ct.c_int,ptr]
lib.traffic.argtypes=[ptr,ptr]
lib.init_low.restype=lib.resident.restype=lib.traffic.restype=None

class Core(Live):
    def _route(self,l,mlp):
        mx=self.mx
        def route(x):
            v=self.visit
            self.visit+=1
            assert l==self.visit_layers[v]
            if self.first:
                lib.init_low(self.batch,self.low.ctypes.data)
                self.first=False
            hot=np.empty((self.size,128),np.float32)
            lib.resident(self.batch,l,hot.ctypes.data)
            d=self.d[l]
            f=x.astype(mx.float32)
            logits=f@mlp.router_weight.T+self.strength*(f@d[:,:2304].T)
            score=mx.sigmoid(logits)
            key=score+mlp.router_bias+self.strength*d[:,2304]+self.gain*mx.array(hot)*(d[:,2305]+self.cap*d[:,2306])
            ids=mx.argsort(-key,axis=-1)[:,:8].astype(mx.uint32)
            z=mx.take_along_axis(score,ids,-1)
            w=z/(z.sum(-1,keepdims=True)+1e-20)*mlp.route_scale
            norm=w/mlp.route_scale
            mx.eval(ids,norm)
            e=np.ascontiguousarray(ids,np.uint32)
            weights=np.ascontiguousarray(norm,np.float32)
            keep=np.empty_like(weights)
            lib.step(self.batch,l,v,e.ctypes.data,weights.ctypes.data,keep.ctypes.data)
            if v==47:
                self.tokens+=1
                if self.tokens in (self.warm,self.length):
                    traffic=np.empty(self.size,np.int64)
                    lib.traffic(self.batch,traffic.ctypes.data)
                    self.traffic.append(traffic)
            mask=mx.array(keep)
            kept=w*mask
            actual=ids+128*mx.take_along_axis(self.bank[l],ids,-1)
            return actual,mx.where(mask.sum(-1,keepdims=True)==8,w,
                                kept*mlp.route_scale/kept.sum(-1,keepdims=True))
        return route

    def compare(self,samples,settings,length,warm):
        cfg=[(c,.12,0,.64,1.) for c in caps for s in settings]
        rows=np.array([(0,0,0,0)]+[(c,*s) for c in caps for s in settings],np.float32)
        rows=np.tile(rows,(len(samples),1))
        self.cap=self.mx.array((rows[:,0:1]-867)/333)
        self.strength=self.mx.array(rows[:,1:2])
        self.gain=self.mx.array(rows[:,2:3])
        self.low=np.ascontiguousarray(self.rank[None]<rows[:,3,None,None],np.uint8)
        self.bank=self.mx.array(self.low.transpose(1,0,2).astype(np.uint32))
        self.tokens=0
        self.first=True
        self.warm,self.length,self.traffic=warm,length,[]
        shape=(len(samples),3,len(settings))
        a=self.run(samples,cfg,length,warm).reshape(*shape,9)
        units=np.stack([self.traffic[1]-self.traffic[0],self.traffic[1]],-1)
        u=units.reshape(len(samples),-1,2)[:,1:].reshape(*shape,2)
        assert (u>=11*a[...,[3,6]]).all() and (u<=13*a[...,[3,6]]).all()
        for i,(_,_,n) in enumerate(settings):
            if not n: assert (u[:,:,i]==13*a[:,:,i,[3,6]]).all()
        return np.concatenate([a,u],-1)

def manifest():
    rows=json.loads((out/'split.json').read_text())
    prev=[]
    for name in ['output_gate','closed_gate','neural_gate','depth_gate','router_ft']:
        prev+=json.loads(Path(f'eval_runs/{name}/split.json').read_text())
    prev+=[json.loads(p.read_text()) for p in Path('eval_runs/routes_public/long').glob('*.json')]
    for k in ('prefix','session'):
        keys={r[k] for r in rows}
        assert len(keys)==len(rows)==24 and not keys.intersection(r[k] for r in prev)
    repos={r['repo'] for r in rows if r['name'].startswith('coding')}
    assert len(repos)==12 and not repos.intersection(r['repo'] for r in train_rows())
    return rows

def run():
    rows=manifest()
    model=Core()
    load_weights(model)
    fit=np.load(out/'trained.npz')
    model.d=model.mx.array(fit['delta'])
    model.rank=fit['rank']
    assert np.array_equal(np.sort(model.rank.ravel()),np.arange(3072))
    zero=(0,0,0)
    control=model.compare([development(0,24)],[zero,zero],24,4)
    assert np.array_equal(control[:,:,0],control[:,:,1])
    print('PASS duplicate parity')
    val=[]
    for i in range(5):
        with np.load(f'eval_runs/output_gate/validation-{i:02d}.npz') as r:
            ids,m=r['ids'],r['modes']
            j=np.argmax(np.convolve(m[1:].astype(int),np.ones(192),'valid'))
            val.append((ids[j:j+192],m[j+1:j+193]))
    grid=[zero]+[(s,s,n) for s in [.5,1.] for n in [96,384,768]]
    a=model.compare(val,grid,192,48)
    t=a.sum(0)
    kl=t[...,0]/t[:,:1,0]-1
    agreement=(t[:,:1,1]-t[...,1])/t[...,2]
    cost=t[...,9]/t[:,:1,9]-1
    loss=(np.maximum(0,kl)+10*np.maximum(0,agreement)+2*cost).mean(0)
    s,_,n=grid[1+np.argmin(loss[1:])]
    print('validation',loss,'selected',s,n)
    settings=[zero,(s,s,0),(0,0,n),(s,s,n),(0,s,n),(s,0,n)]
    np.savez(out/'validation.npz',data=a,grid=grid,loss=loss,settings=settings)
    groups=[]
    for i in range(0,24,4):
        samples=[]
        for row in rows[i:i+4]:
            with np.load(out/(row['name']+'.npz')) as r:
                samples.append((r['ids'],r['mask']))
        a=model.compare(samples,settings,512,128)
        assert (a[...,2]>=160).all() and np.all(a[...,2]==a[:,:1,:1,2])
        np.savez(out/f'batch{i}.npz',data=a,settings=settings)
        groups.append(a)
        print('sessions',i+4,'peak GB',model.mx.get_peak_memory()/1e9)
        model.mx.clear_cache()
    np.savez(out/'test.npz',data=np.concatenate(groups),settings=settings)

if __name__=='__main__':run()
