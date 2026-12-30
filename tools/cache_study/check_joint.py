from joint_eval import Joint,load_neo,compare,development,split,out,np,mx
from pathlib import Path
from export_neo_gguf import read_gguf_raw_kvs_and_tensors

def files(k):
    path=Path(f'models/Inkling-2-Mini-Full-TQ15-k{k}.gguf')
    _,off,_,ts=read_gguf_raw_kvs_and_tensors(path)
    return np.memmap(path,np.uint8,'r'),{n:off+o for n,_,_,o in ts}
a,aa=files(4)
b,bb=files(6)
for i in range(24):
    for name,c in [('gate_up',2304),('down',1152)]:
        k=f'blk.{i}.ffn_{name}_exps.weight'
        size=2304*c*26
        assert np.array_equal(a[aa[k]:aa[k]+size],b[bb[k]:bb[k]+size])
print('PASS all 48 packed expert tensors identical k4/k6')
split()
m=Joint()
load_neo(m)
m.params=mx.load(str(out/'epoch1.safetensors'))
a=compare(m,[development(0,32)],[(0,0),(1,1),(1,1)],32,8)
assert np.array_equal(a[:,:,1],a[:,:,2])
print('PASS live parity',a[0,:,:,3])
