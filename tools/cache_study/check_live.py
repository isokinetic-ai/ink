"""GPU controls for state separation and teacher equivalence."""
import numpy as np
from closed import Live,development

model=Live()
a=development(0,24)
b=development(1,24)
r=(867,-1,0,0,1)
full=(867,0,0,-100,1)
other=(534,0,.12,.58,1)
# Same tokens in different rows, with deliberately different neighboring policies.
x=model.run([a,b,a],[r,other,full,r],24,4)
assert np.array_equal(x[0],x[2])
assert np.array_equal(x[:,0],x[:,3])
assert np.all(x[:,2,0]==0) and np.all(x[:,2,1]==x[:,2,2])
assert np.all(x[:,2,8]==0)
assert (x[:,0,8]>0).all()
print('PASS: duplicate rows agree and unsuppressed logits give zero KL')
