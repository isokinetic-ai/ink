"""Turns a checkpoint of ../train_dense_2bit.py train into files for the engine, without loading the model.

  dense_checkpoint.py CHECKPOINT.safetensors COLUMNS.safetensors MODEL.gguf OUT.s2w OUT.routers     on the Mac that trains
  dense_checkpoint.py --apply OUT.routers MODEL.gguf                                               writes the routers into a copy (plain Python)

Then: ink-tool pack MODEL.gguf --dense s2 --dense-weights OUT.s2w --experts MIX.inkm
"""
import sys,struct
if sys.argv[1]=='--apply':
    b=open(sys.argv[2],'rb').read(); at=0
    with open(sys.argv[3],'r+b') as f:
        while at<len(b): o,n=struct.unpack_from('<QQ',b,at); f.seek(o); f.write(b[at+16:at+16+n]); at+=16+n
    sys.exit()
import pathlib,numpy as np
sys.path.insert(0,'tools')
import mlx.core as mx
from export_neo_gguf import read_gguf_raw_kvs_and_tensors
z,zc=mx.load(sys.argv[1]),mx.load(sys.argv[2]); _,doff,_,ts=read_gguf_raw_kvs_and_tensors(pathlib.Path(sys.argv[3])); T={n:(t,d,doff+o) for n,d,t,o in ts}
UNIT=np.dtype([('d','<f2',4),('b','<u2',(16,4))]); SL=[('in_proj',a,b) for a,b in((0,3072),(3072,4096),(4096,5120),(5120,5504),(5504,8576),(8576,8600))]+[('o_proj',0,2304)]
GL=[('q_proj',0,3072),('k_proj',0,1024),('v_proj',0,1024),('q_proj',3072,3456),('q_proj',3456,6528),('q_proj',6528,6552),('o_proj',0,2304),('k_proj',1024,1056),('v_proj',1024,1056)]
def pack(i,n,a,b):
    u,s,d=(z[f'{i}.{n}.{x}'].astype(mx.float32) for x in 'usd'); c=zc[f'{i}.{n}']; nb=c.shape[0]//128; r=u.shape[0]//nb
    q=np.array(mx.clip(mx.floor(u/2),-2,1)+2).astype(np.uint16).reshape(r,nb,16,8)[a:b]; w=(q<<(2*np.arange(8,dtype=np.uint16))).sum(-1).astype(np.uint16)
    U=np.zeros(((b-a)//4,nb),UNIT); U['d']=np.array(d*mx.exp(s)).reshape(r,nb)[a:b].reshape(-1,4,nb).transpose(0,2,1); U['b']=w.reshape(-1,4,nb,16).transpose(0,2,3,1); return np.array(1/c).astype('<f4').tobytes()+U.tobytes()
with open(sys.argv[4],'wb') as f:
    f.write(b'INKS2W01')
    for i in range(24):
        for n,a,b in(SL if f'{i}.in_proj.u' in z else GL): f.write(pack(i,n,a,b))
with open(sys.argv[5],'wb') as f:
    for i in range(24):
        t,d,o=T[f'blk.{i}.ffn_gate_inp.weight']; w=np.ascontiguousarray(np.array(z[f'{i}.router']),'<f4'); assert t==0 and d==w.shape[::-1]; f.write(struct.pack('<QQ',o,w.nbytes)+w.tobytes())
