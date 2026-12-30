"""Locked three-way comparison. Resume only complete batches from identical inputs."""
import csv
import hashlib
import json
from pathlib import Path
from depth import Live,caps,out,base,Controller,scorer
import numpy as np

policies=['fixed','current','current_light','current_heavy','depth','depth_light','depth_heavy']


def evaluate():
    manifest=json.loads((out/'split.json').read_text())
    prior=[]
    for key in ['closed_gate','output_gate','neural_gate']:
        prior+=json.loads(Path(f'eval_runs/{key}/split.json').read_text())
    prior+=[json.loads(p.read_text()) for p in Path('eval_runs/routes_public/long').glob('*.json')]
    assert len({m['session'] for m in manifest})==len(manifest)==24
    assert not {m['session'] for m in prior}.intersection(m['session'] for m in manifest)
    repos=[m['repo'] for m in manifest if m['name'].startswith('coding')]
    assert len(set(repos))==len(repos)==12 and not set(repos).intersection(m['repo'] for m in prior if m.get('name','').startswith(('fit','validation','dev')))
    fit=np.load(out/'model.npz')
    assert np.allclose(fit['base'],base)
    assert np.array_equal(scorer,fit["scorer"])
    configs=[]
    heads={}
    attached={}
    for cap in caps:
        attached[len(configs)]=scorer
        configs.append((cap,*base,1))
        for neural in [False,True]:
            for q in (1.,.65,1.35):
                if neural:
                    attached[len(configs)]=scorer
                    heads[len(configs)]=fit['weights']
                configs.append((cap,*base,q))
    signature=hashlib.sha256()
    for path in [out/'model.npz',out/'split.json',Path('/tmp/ink-depth.dylib'),Path(__file__),
                 Path(__file__).with_name('depth.py'),Path(__file__).with_name('closed.py')]+[out/(row['name']+'.npz') for row in manifest]:
        signature.update(path.read_bytes())
    directory=out/signature.hexdigest()[:16]
    directory.mkdir(exist_ok=True)
    print('run',directory,flush=True)
    model=Live()
    model.mx.set_cache_limit(512*1024**2)
    with (out/'test.csv').open('w') as stream:
        w=csv.writer(stream)
        w.writerow('session slots policy kl_sum correct positions reads hits skips total_reads total_hits total_skips'.split())
        for i in range(0,len(manifest),4):
            group=manifest[i:i+4]
            samples=[]
            for row in group:
                with np.load(out/(row['name']+'.npz')) as s:
                    samples.append((s['ids'],s['mask']))
            dst=directory/f'batch{i}.npy'
            if not dst.exists():
                controller=Controller(configs,heads)
                metrics=model.run(samples,configs,512,128,attached,controller)
                shifts=np.array(controller.history)[127:511,:,::3]
                reads=np.diff(controller.traffic,axis=0)[127:].reshape(384,len(group),-1)
                np.save(directory/f'reads{i}.npy',reads[:,:,5::7]-reads[:,:,1::7])
                np.save(directory/f'shift{i}.npy',shifts)
                print('MLX peak GiB',model.mx.get_peak_memory()/2**30,flush=True)
                model.mx.clear_cache()
                np.save(directory/'pending.npy',metrics)
                (directory/'pending.npy').replace(dst)
            metrics=np.load(dst)
            assert metrics.shape==(len(group),len(configs),9)
            for row,a in zip(group,metrics):
                for (cap,*_),label,v in zip(configs,policies*len(caps),a):
                    assert sum(v[3:6])==384*384 and sum(v[6:])==512*384
                    w.writerow([row['name'],cap,label,v[0],*map(int,v[1:])])
            stream.flush()
            print('sessions',i+len(group),flush=True)


    shifts=np.concatenate([np.load(directory/f"shift{i}.npy") for i in range(0,len(manifest),4)],axis=1)
    print("quota shift p10/50/90",np.percentile(shifts,[10,50,90]),"relaxed >5%",(shifts<-.05).mean(),"tightened >5%",(shifts>.05).mean())

    delta=np.concatenate([np.load(directory/f"reads{i}.npy") for i in range(0,len(manifest),4)],axis=1)
    for label,mask in [('relaxed',shifts<-.05),('tightened',shifts>.05)]:
        print(label,'tokens',mask.sum(),'delta reads',delta[mask].mean() if mask.any() else None)

if __name__=='__main__':
    evaluate()
    from neural_report import load,report
    names,x=load(out,policies,24)
    for label in ('combined','coding','chat'):
        report(label,x if label=='combined' else x[[s.startswith(label) for s in names]],
               'fixed','depth',12)
