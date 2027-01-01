"""Exploratory follow-up. Scale only the residency terms."""
from joint_eval import split,Joint,load_neo,mx,out,np,compare
from joint_model import caps
rows=split()
m=Joint()
load_neo(m)
m.params=mx.load(str(out/'epoch6.safetensors'))
settings=[(0,0),(1,1),(1,1),(1,1)]
scale=[0,4,8,16]
groups=[]
for i in range(0,24,8):
    samples=[]
    for row in rows[i:i+8]:
        with np.load(out/(row['name']+'.npz')) as r:
            samples.append((r['ids'],r['mask']))
    m.hot_scale=mx.array(np.tile([0]+scale*len(caps),len(samples)).astype(np.float32)[:,None])
    a=compare(m,samples,settings,1024,256)
    ref=np.load(out/f'batch{i}.npz')['data']
    assert np.array_equal(a[:,:,0],ref[:,:,0])
    np.savez(out/f'sweep{i}.npz',data=a,scale=scale)
    groups.append(a)
    print('sessions',i+8)
    mx.clear_cache()
np.savez(out/'sweep.npz',data=np.concatenate(groups),scale=scale)
