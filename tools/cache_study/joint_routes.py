"""Collect unmodified S2 top-four routes on the same long real windows."""
from joint_eval import split,Joint,load_neo,mx,np,out
from adapter import Model
m=Joint()
load_neo(m)
m.policy={'top_k':4}
for i,l in enumerate(m.model.layers):
    object.__setattr__(l.mlp,'route',Model._route(m,i,l.mlp))
m.mode='teacher'
routes=[]
for row in split():
    m.log=[]
    with np.load(out/(row['name']+'.npz')) as r:
        mx.eval(m.model.model(mx.array(r['ids'][None])))
    a=np.asarray(mx.stack(m.log,1),np.uint8)
    assert a.shape==(1024,48,4) and a.max()<128
    routes.append(a)
    print(row['name'])
np.stack(routes).tofile(out/'top4.bin')
