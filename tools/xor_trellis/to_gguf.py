"""Write experts saved by quality.py --save into a copy of the 4-bit GGUF, so today's engine can run real tasks with them.

  to_gguf.py EXPERTS_DIR MODEL-AD-Q4_K.gguf OUT.gguf     then: ink-tool pack OUT.gguf --dense s2 --dense-weights HEALED.s2w
Q4_K (gate, up) and Q5_0 (down) add far less error than the experts already carry.
"""
import sys,json,shutil,struct,pathlib,subprocess,numpy as np,mlx.core as mx
sys.path.insert(0,'tools'); from export_neo_gguf import read_gguf_raw_kvs_and_tensors
src,base,out=map(pathlib.Path,sys.argv[1:4]); subprocess.run(['cp','-c',str(base),str(out)],check=True)
_,doff,_,ts=read_gguf_raw_kvs_and_tensors(out); at={n:(t,doff+o,d) for n,d,t,o in ts}
def q4k(w):
    x=mx.array(w).reshape(-1,8,32); lo=mx.minimum(x.min(-1),0); s=(x.max(-1)-lo)/15; d=s.max(-1,keepdims=True)/63; dm=(-lo).max(-1,keepdims=True)/63
    dh=mx.maximum(d,1e-9).astype(mx.float16); mh=mx.maximum(dm,1e-9).astype(mx.float16); df=mx.maximum(dh.astype(mx.float32),1e-9); mf=mx.maximum(mh.astype(mx.float32),1e-9)
    ls=mx.clip(mx.round(s/df),1,63); lm=mx.clip(mx.round(-lo/mf),0,63); q=mx.clip(mx.round((x+(lm*mf)[...,None])/(ls*df)[...,None]),0,15); y=q*(ls*df)[...,None]-(lm*mf)[...,None]
    e=((x-y)**2).sum()/(x**2).sum(); mx.eval(q,ls,lm,dh,mh,e); q,ls,lm=(np.array(a).astype(np.uint8) for a in(q,ls,lm)); n=len(q); b=np.zeros((n,144),np.uint8)
    b[:,0:2]=np.array(dh).view(np.uint8).reshape(n,2); b[:,2:4]=np.array(mh).view(np.uint8).reshape(n,2)
    b[:,4:8]=ls[:,:4]|((ls[:,4:]>>4)<<6); b[:,8:12]=lm[:,:4]|((lm[:,4:]>>4)<<6); b[:,12:16]=(ls[:,4:]&15)|((lm[:,4:]&15)<<4)
    q=q.reshape(n,4,64); b[:,16:]=(q[:,:,:32]|(q[:,:,32:]<<4)).reshape(n,128); return b.tobytes(),e.item()
def q50(w):
    x=mx.array(w).reshape(-1,32); i=mx.argmax(mx.abs(x),-1,keepdims=True); d=mx.take_along_axis(x,i,-1)/-16; dh=d.astype(mx.float16); df=dh.astype(mx.float32); q=mx.clip(mx.floor(x/mx.where(df==0,1,df)+16.5),0,31); e=((x-(q-16)*df)**2).sum()/(x**2).sum(); mx.eval(q,dh,e)
    q=np.array(q).astype(np.uint32); n=len(q); b=np.zeros((n,22),np.uint8); b[:,:2]=np.array(dh).view(np.uint8).reshape(n,2); b[:,2:6]=((q>>4)<<np.arange(32,dtype=np.uint32)).sum(1).astype('<u4').view(np.uint8).reshape(n,4); l=(q&15).astype(np.uint8); b[:,6:]=l[:,:16]|(l[:,16:]<<4); return b.tobytes(),e.item()
f=np.memmap(out,np.uint8,'r+'); k=b'inkling2_loop.expert_used_count'; h=bytes(f[:4<<20]); i=h.index(k)+len(k); assert struct.unpack('<II',h[i:i+8])==(4,8),h[i:i+8]; f[i+4:i+8]=np.frombuffer(struct.pack('<I',4),np.uint8)
off=json.loads((src/'removed.json').read_text()) if (src/'removed.json').exists() else [[]]*24   # experts that routing must never pick
for l in range(24):
    E=[]; ty,o,d=at[f'blk.{l}.exp_probs_b.bias']; assert (ty,d)==(0,(128,)); b=np.frombuffer(bytes(f[o:o+512]),'<f4').copy(); b[off[l]]=-1e9; f[o:o+512]=np.frombuffer(b.tobytes(),np.uint8)
    for n,g,c in(('w13','ffn_gate_up_exps',2304),('w2','ffn_down_exps',1152)):
        t=mx.load(str(src/f'{n}_{l}.safetensors')); ty,o,d=at[f'blk.{l}.{g}.weight']; assert (ty,d)==((12,(2304,2304,128)) if n=='w13' else (6,(1152,2304,128))),(ty,d); size=2304*c//256*144 if n=='w13' else 2304*c//32*22
        for e in range(128):
            w=mx.dequantize(t['weight'][e],t['scales'][e],t['biases'][e],group_size=32,bits=8).astype(mx.float32)
            if n=='w13': w=mx.concatenate([w[0::2],w[1::2]])
            b,err=(q4k if n=='w13' else q50)(w); assert len(b)==size; f[o+e*size:o+(e+1)*size]=np.frombuffer(b,np.uint8); E.append(err)
    print(l,'added error %.1f dB'%(-10*np.log10(np.mean(E))),flush=True); mx.clear_cache()
f.flush()
