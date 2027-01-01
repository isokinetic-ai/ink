"""Check escape, budget and marker invariants."""
from reversible import np,Carve,preferred,count,prefix
rng=np.random.default_rng(584)
routes=rng.integers(0,128,(128,48,4))
prior=np.arange(3072)
f=count(routes[:prefix])
for cap in (534,867,1199):
    a=preferred(f,prior,cap)
    assert a.sum()==cap and (a.sum(1)>=4).all()
    routes[prefix:]=0
    assert np.array_equal(a,preferred(count(routes[:prefix]),prior,cap))
c=Carve()
c.keep=np.array([[[1,0,0,0]]])
c.margin=np.array([[.045],[0]])
keys=np.array([[.2,.21,.26,.24]]*2)
hot=np.array([[0,0,0,1]]*2)
np.testing.assert_allclose(c.adjust(0,keys,hot),[[.2,.165,.215,.24],keys[1]])
print('PASS prefix isolation, capacity, warm outsider, confidence escape and boundary bypass')
