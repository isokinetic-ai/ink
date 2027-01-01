"""Prepare reconstructed TQ1_5 weights and an alternate TQ1_25 down projection."""
from pathlib import Path
import numpy as np
import time
from adapter import Model
from tq15_codec import TrellisCodec,fwht128_mx
from export_neo_gguf import read_gguf_raw_kvs_and_tensors
from eval_sub2bit import dequant_expert_proj_mx
out=Path('eval_runs/core_router')
out.mkdir(parents=True,exist_ok=True)

def prepare():
    model=Model()
    mx=model.mx
    mx.set_cache_limit(512*1024**2)
    path=Path('models/Inkling-2-Mini-Full-TQ15-k6.gguf')
    _,off,_,ts=read_gguf_raw_kvs_and_tensors(path)
    at={n:off+o for n,_,_,o in ts}
    mm=np.memmap(path,np.uint8,'r')
    lut=mx.array(TrellisCodec.load_lut(Path('tools/luts/tq15_L9.npz')).full_lut_f32)
    codec=TrellisCodec.load_lut(Path('tools/luts/tq125_L10.npz'))
    pos=189-3*np.arange(64)
    w0,sh=mx.array(pos>>5),mx.array((pos&31).astype(np.uint32))
    w1=(w0+1)%6
    start=time.monotonic()
    for i,l in enumerate(model.model.layers):
        for name,proj,cols in [('down',l.mlp.experts.w2,1152),('gate_up',l.mlp.experts.w13,2304)]:
            dst=out/f'{name}{i}.safetensors'
            if name=='gate_up' and not (out/f'alt{i}.safetensors').exists():
                src=dequant_expert_proj_mx(proj)
                buf=[]
                for j in range(0,128,4):
                    alt=mx.quantize(codec.fake_quant_matrix_mx(src[j:j+4]),group_size=32,bits=8)
                    mx.eval(alt)
                    buf.append(alt)
                mx.save_safetensors(str(out/f'alt{i}.safetensors'),{k:mx.concatenate([p[t] for p in buf]) for t,k in enumerate(['weight','scales','biases'])})
                del src,buf
                print('alt',i,time.monotonic()-start)
            if dst.exists(): continue
            orig=dequant_expert_proj_mx(proj)
            n=2304*cols//128*26
            o=at[f'blk.{i}.ffn_{name}_exps.weight']
            parts=[]
            for e in range(0,128,4):
                b=np.asarray(mm[o+e*n:o+(e+4)*n]).reshape(-1,26)
                d=mx.array(b[:,:2].copy().view(np.float16))
                u=mx.array(b[:,2:].copy().view(np.uint32))
                idx=((u[:,w0]>>sh)|mx.where(sh>0,u[:,w1]<<((32-sh)&31),0))&511
                w=fwht128_mx((lut[idx].reshape(-1,128)*d.astype(mx.float32)).reshape(4,2304,cols))
                if cols==2304:
                    w=mx.stack([w[:,:1152],w[:,1152:]],2).reshape(4,2304,2304)
                if e==0:
                    a=orig[0]
                    c=((w[0]*a).sum()/mx.sqrt((w[0]**2).sum()*(a**2).sum())).item()
                    assert c>.8,(name,i,c)
                if name=='down':
                    w=mx.concatenate([w,codec.fake_quant_matrix_mx(orig[e:e+4])])
                q=mx.quantize(w,group_size=32,bits=8)
                mx.eval(q)
                parts.append(q)
                if e==0:print(i,name,c,'seconds',time.monotonic()-start)
            def combine(j):
                v=mx.stack([p[j] for p in parts])
                if name=='down': v=v.reshape(32,2,4,*v.shape[2:]).swapaxes(0,1)
                return v.reshape(-1,*v.shape[-2:])
            mx.save_safetensors(str(out/'pending.safetensors'),{k:combine(j) for j,k in enumerate(['weight','scales','biases'])})
            (out/'pending.safetensors').replace(dst)
            print('saved',dst,time.monotonic()-start)
            del orig,parts
            mx.clear_cache()

if __name__=='__main__': prepare()
