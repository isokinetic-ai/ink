"""Build the host benchmark stream from 20 development sessions, never from test."""
import numpy as np
from pathlib import Path
import subprocess

out=Path('eval_runs/neural_gate')
weights=np.load(out/'model.npz')['weights']
idx=np.linspace(0,4095,256,dtype=np.int32)
data=np.empty((20,256,48),dtype=[('e','u4',8),('w','f4',8)])
for i in range(20):
    name=f'dev-{i:03d}'
    raw=np.fromfile(f'eval_runs/routes_public/long/{name}.bin','u1').reshape(4096,385)
    data['e'][i]=raw[idx,1:].reshape(256,48,8)
    data['w'][i]=np.load(f'eval_runs/cache_adapter/{name}.npz')['x'][:,:,:8]
assert weights.dtype==np.float32 and weights.size==97
assert np.allclose(data['w'].sum(-1),1,atol=.001)
dst=out/'cost.csv'
with dst.open('wb') as f:
    subprocess.run(['/tmp/neural-bench'],input=weights.tobytes()+data.tobytes(),check=True,stdout=f)
z=np.genfromtxt(dst,delimiter=',',names=True,dtype=None,encoding='utf8')
for cap in (534,867,1199):
    for name in ('rank8','current','neural'):
        rows=z[(z['slots']==cap)&(z['policy']==name)&(z['rep']>0)]
        assert len(set(rows['reads']))==1
        print(cap,name,np.median(rows['us_per_token']))
