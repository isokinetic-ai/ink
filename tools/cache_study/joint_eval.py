"""Locked epoch-six evaluation on previously unused 1024-token sessions."""
from joint_model import Joint,load_neo,mx,np,out,caps,train_rows
from closed import development
import json
from pathlib import Path

def split():
    rows=json.loads((out/'split.json').read_text())
    prev=[]
    for name in ['output_gate','closed_gate','neural_gate','depth_gate','router_ft','core_router']:
        prev+=json.loads(Path(f'eval_runs/{name}/split.json').read_text())
    prev+=[json.loads(p.read_text()) for p in Path('eval_runs/routes_public/long').glob('*.json')]
    for k in ('prefix','session'):
        keys={r[k] for r in rows}
        assert len(keys)==len(rows)==24 and not keys.intersection(r[k] for r in prev)
    repos={r['repo'] for r in rows if r['name'].startswith('coding')}
    assert len(repos)==12 and not repos.intersection(r['repo'] for r in train_rows())
    return rows

def compare(m,samples,settings,length,warm):
    cfg=[(c,0,0,0,0) for c in caps for _ in settings]
    rows=np.tile(np.array([(0,0,0)]+[(c,*s) for c in caps for s in settings],np.float32),(len(samples),1))
    m.mode='live'
    m.cap=mx.array((rows[:,0:1]-867)/333)
    m.strength=mx.array(rows[:,1:2])
    m.expert_strength=mx.array(rows[:,2:3])
    m.teacher=mx.array(rows[:,0:1]==0)
    m.active=mx.array(np.flatnonzero((rows[:,0:1]==0)|(np.arange(8)<4)).astype(np.int32))
    a=m.run(samples,cfg,length,warm).reshape(len(samples),3,len(settings),9)
    assert (a[...,3:5].sum(-1)==192*(length-warm)).all() and (a[...,5]==0).all()
    assert np.array_equal(a[:,:,0,:3],np.repeat(a[:,:1,0,:3],3,axis=1))
    return a

def main():
    rows=split()
    m=Joint()
    load_neo(m)
    m.params=mx.load(str(out/'epoch6.safetensors'))
    settings=[(0,0),(1,0),(1,1),(2,1)]
    a=compare(m,[development(0,32)],[(0,0),(1,1),(1,1)],32,8)
    assert np.array_equal(a[:,:,1],a[:,:,2])
    print('PASS independent row parity and identical baseline across capacities')
    batches=[]
    for i in range(0,24,8):
        samples=[]
        for row in rows[i:i+8]:
            with np.load(out/(row['name']+'.npz')) as r:
                samples.append((r['ids'],r['mask']))
        a=compare(m,samples,settings,1024,256)
        assert (a[...,2]>=320).all() and np.all(a[...,2]==a[:,:1,:1,2])
        np.savez(out/f'batch{i}.npz',data=a,settings=settings)
        batches.append(a)
        print('sessions',i+8,'peak GB',mx.get_peak_memory()/1e9)
        mx.clear_cache()
    np.savez(out/'test.npz',data=np.concatenate(batches),settings=settings)

if __name__=='__main__':main()
