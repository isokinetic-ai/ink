"""Run after building /tmp/ink-depth.dylib and fitting the fixed scorer."""
import numpy as np
from depth import Controller

cfg=[(534,0,0,0,1),(867,0,0,0,.65),(1199,0,0,0,1)]
rng=np.random.default_rng(108)
heads={1:rng.normal(size=28),2:np.zeros(28)}
a,b=Controller(cfg,heads),Controller(cfg,heads)
for t in range(100):
    info=rng.random((2,4,2))
    reads=rng.integers(0,384,(2,4))+384*t
    q=a.update(info,reads)
    info[:,[0,1,3]]=100
    reads[:,[0,1,3]]=0
    info[1]=0
    other=b.update(info,reads)
    np.testing.assert_array_equal(q[0],other[0])
    np.testing.assert_array_equal(q[:,[0,1,3]],[[0,1,1]]*2)
    assert np.all((q[:,2]>=.25*.65-1e-6)&(q[:,2]<=1.75*.65+1e-6))
assert np.std(np.array(a.history)[:,:,0])>.01
print('PASS: isolation from teacher and peers, neutral head parity, quota bounds')
