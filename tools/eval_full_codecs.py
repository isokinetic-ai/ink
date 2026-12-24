#!/usr/bin/env python3
"""Quality of TQ1_5 and TQ1_25 experts in the full 128-expert model with top-4 routing and Q3 dense weights.

Compares against the unquantized top-8 model on eval_sub2bit.py's yardstick, whose files and tq125_L10.npz must exist
in training_data/track_b. Holds about 50 GB of BF16 experts in memory. Run from the repository root.
"""
import sys,time,json,numpy as np,pathlib
sys.path.insert(0,'tools')
import mlx.core as mx, mlx.nn as nn, mlx_lm
import omlx.patches.inkling2 as i2
from prune_experts import default_mlx_model_dir,evaluate_model_on_yardstick,load_ragged_npz
from tq15_codec import TrellisCodec,fake_quant_affine_mx
import eval_sub2bit as E
i2.apply_inkling2_patch(); D=pathlib.Path('training_data/track_b')
E.nn=nn
C={'15':TrellisCodec.load_lut(pathlib.Path('tools/luts/tq15_L9.npz')),'125':TrellisCodec.load_lut(D/'luts/tq125_L10.npz')}
va,_=load_ragged_npz(D/'val_yardstick.npz'); T=dict(np.load(D/'val_teacher.npz'))
m,_=mlx_lm.load(str(default_mlx_model_dir()))
for l in m.layers: l._pre_compiled,l._post_compiled=l._pre,l._post
def topk(k):
    for l in m.layers:
        for a in ('top_k','k','num_experts_per_tok'):
            if hasattr(l.mlp,a): setattr(l.mlp,a,k)
def ev(n):
    t=time.time(); r=evaluate_model_on_yardstick(m,va,T); print(f"{n:22s} KL={r['kl']:.4f} ppl={r['ppl']:.3f} top1={r['top1_agree']:.1f} code={r.get('kl_code',0):.4f} json={r.get('kl_json',0):.4f} prose={r.get('kl_prose',0):.4f} ({time.time()-t:.0f}s)",flush=True)
ev('fp k8'); topk(4); ev('fp k4')
for l in m.layers:
    for a in (['in_proj','o_proj'] if l.attn.sliding else ['q_proj','k_proj','v_proj','o_proj']):
        W=E.dequant_linear_mx(getattr(l.attn,a)); q=nn.Linear(W.shape[1],W.shape[0],bias=False); q.weight=fake_quant_affine_mx(W,bits=3,group_size=32).astype(mx.bfloat16); setattr(l.attn,a,q)
    mx.eval(l.attn.parameters())
ev('q3 dense k4')
src=[(l.mlp.experts.w13,l.mlp.experts.w2) for l in m.layers]
def quant(which,c):
    for l,(w13,w2) in zip(m.layers,src):
        W=E.get_expert_weight_f32(w13 if which=='gu' else w2); out=[]
        for e in range(W.shape[0]):
            out.append(C[c].fake_quant_matrix_mx(W[e],tail_bite_passes=2).astype(mx.bfloat16))
            if e%16==15: mx.eval(out)
        P=E.DenseExpertProj(mx.stack(out)); mx.eval(P.weight); setattr(l.mlp.experts,'w13' if which=='gu' else 'w2',P); del out,W; mx.clear_cache()
quant('dn','15'); quant('gu','15'); ev('tq15 all')
quant('gu','125'); ev('gu 1.25 / down 1.5'); quant('dn','125'); ev('tq125 all')
quant('gu','15'); ev('gu 1.5 / down 1.25')
