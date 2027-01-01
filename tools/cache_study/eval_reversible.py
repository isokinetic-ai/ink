"""Score a fixed carve before and after recovery and turn it off on the same weights."""
from joint_model import Joint,load_neo,mx,np,out,caps
from joint_eval import split
from reversible import dest,Online
from validate_joint import run
import json,sys

labels=['joint16','unhealed','healed','disabled']
def setup(m,capacity):
    m.healed=mx.array(np.tile([False,False,True,True],len(capacity)//4)[:,None])
    m.carve=Online(m,capacity,np.tile([False,True,True,False],len(capacity)//4))

def tasks(m):
    for kind in ['sql','reason','tools']:
        setup(m,[867]*48)
        result=run(m,kind,labels,[1]*4,[16]*4,lambda model,t:model.carve.before(t))
        ref=json.loads((dest/f'{kind}.json').read_text())
        base=[r for r in ref if r['policy']=='joint16']
        repeat=result[::4]
        print('control equal',sum(x==y for x,y in zip(base,repeat)),flush=True)
        (dest/f'control_{kind}.json').write_text(json.dumps(repeat,indent=2))
        (dest/f'carve_{kind}.json').write_text(json.dumps([r for r in result if r['policy']!='joint16'],indent=2))

def traces(m):
    rows=split()
    cfg=[(c,0,0,0,0) for c in caps for _ in labels]
    groups=[]
    for i in range(0,24,8):
        samples=[]
        for row in rows[i:i+8]:
            with np.load(out/(row['name']+'.npz')) as r:
                # Earliest maximum assistant coverage after 128 warm-up tokens.
                k=int(np.argmax(np.convolve(r['mask'][128:].astype(int),np.ones(384),'valid')))
                samples.append((r['ids'][k:k+512],r['mask'][k:k+512]))
        b=len(samples)
        c=np.tile([0]+[v[0] for v in cfg],b)
        m.mode='live'
        m.healed=mx.array(np.tile([False]+[False,False,True,True]*3,b)[:,None])
        m.carve=Online(m,c,np.tile([False]+[False,True,True,False]*3,b))
        m.cap=mx.array(((c[:,None]-867)/333).astype(np.float32))
        m.strength=mx.array((c[:,None]!=0).astype(np.float32))
        m.expert_strength=m.strength
        m.hot_scale=16.
        m.teacher=mx.array(c[:,None]==0)
        m.active=mx.array(np.flatnonzero((c[:,None]==0)|(np.arange(8)<4)).astype(np.int32))
        a=m.run(samples,cfg,512,128).reshape(b,3,4,9)
        assert (a[...,3:5].sum(-1)==192*384).all() and m.carve.t==512
        escapes=m.carve.escapes.reshape(b,13)[:,1:].reshape(b,3,4)
        protected=m.carve.protected.reshape(b,13)[:,1:].reshape(b,3,4)
        assert (escapes[:,:,1:3]>0).all()
        np.savez(dest/f'trace{i}.npz',data=a,escapes=escapes,protected=protected)
        groups.append(a)
        print('sessions',i+b,'peak GB',mx.get_peak_memory()/1e9,flush=True)
        mx.clear_cache()
    np.savez(dest/'test.npz',data=np.concatenate(groups),labels=labels)

if __name__=='__main__':
    m=Joint()
    load_neo(m)
    m.params=mx.load(str(out/'epoch6.safetensors'))
    m.second=mx.load(str(dest/'epoch6.safetensors'))
    if 'traces' not in sys.argv:tasks(m)
    if 'tasks' not in sys.argv:traces(m)
