"""Moves the healed weights of a mix into the GGUF that XOR-coded experts are packed on.

  mix_gguf.py HEALED-Q4_K.gguf Inkling-2-Mini-Full-TQ15-k4.gguf OUT.gguf     then: ink-tool pack OUT.gguf --dense q4 --experts MIX.inkm

Healing changes the attention weights, the routers and which experts were removed. Everything of the same type and shape is copied. The
embedding and output rows stay as they are in the smaller file (Q4_K and Q6_K, Q8_0 in the healed one), and so do its experts, which the
packed ones replace. Run from the repository root with a Python that has NumPy.
"""
import sys,pathlib,subprocess,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); from export_neo_gguf import read_gguf_raw_kvs_and_tensors
src,base,out=map(pathlib.Path,sys.argv[1:4]); assert not out.exists(),out; subprocess.run(['cp','-c',str(base),str(out)],check=True)
def tensors(p,mode):
    _,at,_,ts=read_gguf_raw_kvs_and_tensors(p); f=np.memmap(p,np.uint8,mode); o=sorted(t[3] for t in ts)+[len(f)-at]; return f,{n:(t,tuple(d),at+x,o[o.index(x)+1]-x) for n,d,t,x in ts}
BYTES={0:(1,4),8:(32,34)}; a,A=tensors(src,'r'); b,B=tensors(out,'r+'); assert A.keys()==B.keys(); changed=kept=0
for n,(t,d,o,_) in A.items():
    t2,d2,o2,_=B[n]; assert d==d2,n
    if t!=t2: assert n in('token_embd.weight','output.weight') or '_exps.' in n,(n,t,t2); kept+=1; continue
    block,size=BYTES[t]; c=int(np.prod(d))//block*size; x=a[o:o+c]
    if not np.array_equal(x,b[o2:o2+c]): b[o2:o2+c]=x; changed+=1
b.flush(); print(f'{out}: {changed} tensors changed, {kept} of another type kept')
