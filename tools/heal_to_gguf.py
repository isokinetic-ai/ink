#!/usr/bin/env python3
"""Writes dense and router weights healed by train_dense_2bit.py control into a copy of a GGUF, as Q8_0 and F32.

  heal_to_gguf.py NAME MODEL.gguf OUT.gguf        NAME.safetensors is in training_data/dense_2bit; `check` as NAME compares the untouched weights
OUT uses four experts a token, as in training. Then serve it with --dense q4, or pack it: ink-tool pack OUT.gguf --dense q4. Run from the repository root with the oMLX Python.
"""
import pathlib,subprocess,sys
import numpy as np
name,base,out=sys.argv[1],pathlib.Path(sys.argv[2]),pathlib.Path(sys.argv[3]) if len(sys.argv)>3 else None; sys.argv=[sys.argv[0]]
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import mlx.core as mx, mlx_lm
import omlx.patches.inkling2 as i2
from export_neo_gguf import read_gguf_raw_kvs_and_tensors
from prune_experts import default_mlx_model_dir
import eval_sub2bit as E
SL=[('attn_q','in_proj',0,3072),('attn_k','in_proj',3072,4096),('attn_v','in_proj',4096,5120),('attn_rel','in_proj',5120,5504),('attn_gate','in_proj',5504,8576),('attn_sink_proj','in_proj',8576,8600),('attn_output','o_proj',0,2304)]
GL=[('attn_q','q_proj',0,3072),('attn_k','k_proj',0,1024),('attn_v','v_proj',0,1024),('attn_rel','q_proj',3072,3456),('attn_gate','q_proj',3456,6528),('attn_sink_proj','q_proj',6528,6552),('attn_output','o_proj',0,2304),('attn_k_conv_proj','k_proj',1024,1056),('attn_v_conv_proj','v_proj',1024,1056)]
if out: subprocess.run(['cp','-c',str(base),str(out)],check=True)
path=out or base; _,doff,_,ts=read_gguf_raw_kvs_and_tensors(path); at={n:(t,doff+o,d) for n,d,t,o in ts}; f=np.memmap(path,np.uint8,'r+' if out else 'r')
def read(o,rows,cols): b=np.asarray(f[o:o+rows*cols//32*34]).reshape(-1,34); return (b[:,2:].view(np.int8)*b[:,:2].copy().view('<f2').astype(np.float32)).reshape(rows,cols)
def q8(w):   # Q8_0: a half-precision scale and 32 signed bytes
    x=np.asarray(w,np.float32).reshape(-1,32); d=np.abs(x).max(1,keepdims=True)/127; h=d.astype('<f2'); v=h.astype(np.float32); q=np.clip(np.round(x/np.where(v==0,1,v)),-127,127).astype(np.int8); return np.concatenate([h.view(np.uint8).reshape(-1,2),q.view(np.uint8)],1).tobytes()
cos=lambda a,b:float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())); worst=1.
if name=='check':
    i2.apply_inkling2_patch(); m,_=mlx_lm.load(str(default_mlx_model_dir()))
    get=lambda i,p:np.array(E.dequant_linear_mx(getattr(m.layers[i].attn,p)).astype(mx.float32)); sliding=[l.attn.sliding for l in m.layers]; router=lambda i:np.array(m.layers[i].mlp.router_weight)
else:
    from tq15_codec import fwht128_mx
    z=mx.load(f'training_data/dense_2bit/{name}.safetensors'); zc=mx.load(f'training_data/dense_2bit/{name}_columns.safetensors')
    def get(i,p): u,s,d=(z[f'{i}.{p}.{x}'].astype(mx.float32) for x in 'usd'); c=zc[f'{i}.{p}']; return np.array(fwht128_mx((u*d*mx.exp(s)).reshape(-1,c.shape[0]))/c)
    sliding=[f'{i}.in_proj.u' in z for i in range(24)]; router=lambda i:np.array(z[f'{i}.router']) if f'{i}.router' in z else None
for i in range(24):
    W={}
    for t,p,a,b in (SL if sliding[i] else GL):
        if p not in W: W[p]=get(i,p)
        w=W[p][a:b]; ty,o,d=at[f'blk.{i}.{t}.weight']; assert ty==8 and d==(w.shape[1],w.shape[0]),(t,ty,d,w.shape); c=cos(read(o,*w.shape),w); worst=min(worst,c)
        if out: b_=q8(w); f[o:o+len(b_)]=np.frombuffer(b_,np.uint8)
    w=router(i)
    if w is not None:
        ty,o,d=at[f'blk.{i}.ffn_gate_inp.weight']; assert ty==0 and d==(w.shape[1],w.shape[0]),(ty,d,w.shape); worst=min(worst,cos(np.asarray(f[o:o+4*w.size]).view('<f4').reshape(w.shape),w))
        if out: f[o:o+4*w.size]=np.frombuffer(np.ascontiguousarray(w,dtype='<f4').tobytes(),np.uint8)
if out:   # healing trains with four experts a token, so the file has to ask for four
    k=b'inkling2_loop.expert_used_count'; h=bytes(f[:doff]); j=h.index(k)+len(k); assert h.count(k)==1 and int.from_bytes(h[j:j+4],'little') in(4,5),'expert count is not a 32-bit integer'
    f[j+4:j+8]=np.frombuffer((4).to_bytes(4,'little'),np.uint8); f.flush()
print('lowest correlation with the weights in the file before:',round(worst,5))
