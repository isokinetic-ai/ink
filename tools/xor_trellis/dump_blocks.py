import sys,pathlib,numpy as np
sys.path.insert(0,'tools')
import mlx.core as mx, mlx_lm
import omlx.patches.inkling2 as i2
from prune_experts import default_mlx_model_dir
from tq15_codec import TrellisCodec,fwht128_np
import eval_sub2bit as E
i2.apply_inkling2_patch(); m,_=mlx_lm.load(str(default_mlx_model_dir()),lazy=True)
c=TrellisCodec.load_lut(pathlib.Path('tools/luts/tq15_L9.npz')); c2=TrellisCodec.load_lut(pathlib.Path('tools/luts/tq125_L10.npz'))
out=[]; r=np.random.default_rng(1)
for L in (3,12,20):
    for nm in ('w13','w2'):
        p=getattr(m.layers[L].mlp.experts,nm)
        class Q: pass
        q={k:v[:6] for k,v in p.items() if hasattr(v,'shape')}
        class S(dict):
            __getattr__=dict.get
        s=S(q)
        for a in ('group_size','bits','mode'):
            if hasattr(p,a): s[a]=getattr(p,a)
        W=np.array(E.get_expert_weight_f32(s).astype(mx.float32)); 
        W=W[r.integers(0,6,64),r.integers(0,W.shape[1],64)]
        for n,k in (('tq15',c),('tq125',c2)):
            Z=np.array(k.fake_quant_matrix_mx(mx.array(W),tail_bite_passes=2)); print(L,nm,W.shape,n,'%.2f dB'%(10*np.log10((W**2).sum()/((W-Z)**2).sum())),flush=True)
        out.append(fwht128_np(W).reshape(-1,128))
np.concatenate(out).astype('f4').tofile(sys.argv[1])
