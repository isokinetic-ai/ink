"""Fixed operating points, independent sessions, no test-set checkpoint choice."""
import json
from pathlib import Path
import numpy as np
from router_ft import Router, Live, base, caps, out, development

def split():
    manifest=json.loads((out/'split.json').read_text())
    previous=[]
    for name in ('output_gate','closed_gate','neural_gate','depth_gate'):
        previous.extend(json.loads(Path(f'eval_runs/{name}/split.json').read_text()))
    previous.extend(json.loads(f.read_text()) for f in Path('eval_runs/routes_public/long').glob('*.json'))
    for key in ('prefix','session'):
        values={m[key] for m in manifest}
        assert len(values)==len(manifest)==24
        assert not values.intersection(r[key] for r in previous)
    repos={m['repo'] for m in manifest if m['name'].startswith('coding')}
    assert len(repos)==12 and not repos.intersection(r['repo'] for r in previous
                                      if r.get('name','').startswith(('fit','validation')))
    print('previous test repo overlap',len(repos.intersection(r['repo'] for r in previous)))
    return manifest

def parity(model):
    test=[development(i,32) for i in (0,1)]
    zero=np.zeros((48,3))
    x=model.compare(test,[zero,zero],32,8)
    assert np.array_equal(x[:,:,0],x[:,:,1])
    for i,layer in enumerate(model.model.layers):
        object.__setattr__(layer.mlp,'route',Live._route(model,i,layer.mlp))
    y=model.run(test,[(c,*base) for c in caps for _ in range(2)],32,8)
    np.testing.assert_allclose(x,y.reshape(x.shape),atol=1e-6)
    for i,layer in enumerate(model.model.layers):
        object.__setattr__(layer.mlp,'route',model._route(i,layer.mlp))
    print('PASS duplicate rows and zero-adapter parity with original Live')

if __name__=='__main__':
    manifest=split()
    fit=np.load(out/'fit.npz')
    p=fit['params']
    nets=np.stack([p*0,fit['init'],p,.5*p,2*p])
    model=Router()
    model.mx.set_cache_limit(512*1024**2)
    parity(model)
    batches=[]
    for i in range(0,24,6):
        samples=[]
        for row in manifest[i:i+6]:
            with np.load(out/(row['name']+'.npz')) as r:
                samples.append((r['ids'],r['mask']))
        a=model.compare(samples,nets,512,128)
        assert np.all(a[...,2]==a[:,:1,:1,2]) and (a[...,2]>=160).all()
        assert (a[...,3:6].sum(-1)==384*384).all()
        np.savez(out/f'batch{i}.npz',data=a,nets=nets)
        batches.append(a)
        print('sessions',i+6)
        model.mx.clear_cache()
    np.savez(out/'test.npz',data=np.concatenate(batches),nets=nets)
