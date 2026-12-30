"""Collect real hidden states and per-expert activation distortion from both codecs."""
import json,time
import numpy as np
from core_weights import Model,out
from pathlib import Path

def load_weights(model):
    mx=model.mx
    mx.set_cache_limit(1024**3)
    for i,l in enumerate(model.model.layers):
        for name,proj in [('down',l.mlp.experts.w2),('gate_up',l.mlp.experts.w13)]:
            t=mx.load(str(out/f'{name}{i}.safetensors'))
            if name=='gate_up':
                alt=mx.load(str(out/f'alt{i}.safetensors'))
                t={k:mx.concatenate([v,alt[k]]) for k,v in t.items()}
            for k,v in t.items():
                assert v.shape[0]==256
                setattr(proj,k,v)
            proj.mode,proj.bits,proj.group_size='affine',8,32
            proj.pop('global_scale',None)
            mx.eval(proj.parameters())
        if i%6==5:print('loaded layers',i+1,mx.get_active_memory()/1e9)

class Profile(Model):
    def _route(self,layer,mlp):
        base=super()._route(layer,mlp)
        def route(x):
            mx=self.mx
            e,w=base(x)
            # Compare the output of each selected expert on the same hidden input.
            ii=e.reshape(-1,1)
            xx=mx.repeat(x,8,axis=0)
            ones=mx.ones(ii.shape)
            y=mlp.experts(xx,ii,ones).astype(mx.float32)
            low=mlp.experts(xx,ii+128,ones).astype(mx.float32)
            delta=mx.sum((low-y)**2,axis=1).reshape(e.shape)
            norm=mx.sum(y**2,axis=1).reshape(e.shape)
            p=w/mlp.route_scale
            err=delta*p**2/((norm*p**2).sum(-1,keepdims=True)+1e-12)
            mx.eval(x,e,p,err)
            self.samples.append((np.asarray(x.astype(mx.float16)),np.asarray(e,np.uint8),
                                 np.asarray(p,np.float32),np.asarray(err,np.float32)))
            return e,w
        return route

def train_rows():
    root=Path('eval_runs/output_gate')
    return [r for r in json.loads((root/'split.json').read_text()) if not r['name'].startswith('validation')]

if __name__=='__main__':
    m=Profile()
    load_weights(m)
    mx=m.mx
    np.savez(out/'original.npz',w=np.stack([np.asarray(l.mlp.router_weight) for l in m.model.layers]),
             bias=np.stack([np.asarray(l.mlp.router_bias) for l in m.model.layers]),layers=m.visit_layers)
    start=time.monotonic()
    for r in train_rows():
        name=r['name']
        dst=out/f"profile-{name}.npz"
        if dst.exists():continue
        with np.load(f'eval_runs/output_gate/{name}.npz') as data:
            ids=data['ids'][:512]
        m.samples=[]
        mx.eval(m.model.model(mx.array(ids[None])))
        assert len(m.samples)==48
        x,e,p,err=[np.stack(v,axis=1) for v in zip(*m.samples)]
        assert np.isfinite(err).all() and np.isfinite(x).all()
        np.savez(dst,x=x,e=e,p=p,err=err)
        print('profile',name,x.shape,err.mean(),time.monotonic()-start)
