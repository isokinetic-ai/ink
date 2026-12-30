"""Frozen-route coverage only. No expert removed from the model."""
import json
import numpy as np
from joint_report import out
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prune_experts import default_mlx_model_dir
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(default_mlx_model_dir()))
tags=['<|message_model|>','<|end_message|>','<|content_invoke_tool_json|>','<|message_tool|>','<|content_text|>','<|content_thinking|>']
codes=[tok.encode(t,add_special_tokens=False) for t in tags]
assert all(len(x)==1 for x in codes)
rows=json.loads((out/'split.json').read_text())
tokens=np.stack([np.load(out/(r['name']+'.npz'))['ids'] for r in rows])
marked=np.isin(tokens,np.ravel(codes))
marked[:,:-1]|=marked[:,1:].copy()
layers=np.r_[0:6,np.tile(np.arange(6,18),3),18:24]
ids=np.fromfile(out/'top4.bin',np.uint8).reshape(24,1024,48,4)+layers[None,None,:,None]*128
def counts(a):return np.bincount(a.ravel(),minlength=3072)
freq=np.stack([counts(x) for x in ids[:,256:]])
special=np.stack([counts(x[m]) for x,m in zip(ids[:,256:],marked[:,256:])])
def carve(score,k):
    chosen=np.zeros((24,128),bool)
    np.put_along_axis(chosen,np.argsort(-score.reshape(24,128),axis=1)[:,:4],True,axis=1)
    flat=chosen.ravel()
    flat[np.argsort(-np.where(flat,-1.,score))[:k-96]]=True
    assert flat.sum()==k
    return flat
def report(name,mask):
    print(name,'overall / boundary %',round(100*(freq*mask).sum()/freq.sum(),2),
          round(100*(special*mask).sum()/special.sum(),2))
plan=json.loads(Path('training_data/track_b/plan_c50_o32_984E.json').read_text())
old=np.zeros((24,128),bool)
for i,j in enumerate(plan['keep_indices']):old[i,j]=True
print('boundary positions',special.sum()//192)
report('previous 984',old.ravel())
for n in [534,867,984,1199]:
    print(n)
    other=freq.sum(0)-freq
    boundary=special.sum(0)-special
    context=np.stack([counts(x[:256]) for x in ids])
    protected=.9*context/context.sum(1,keepdims=True)+.1*boundary/boundary.sum(1,keepdims=True)
    for name,scores in [('other sessions',other),('10x boundary',other+9*boundary),
                        ('prefix',context),('prefix + boundary',protected),('session oracle',freq)]:
        report(name,np.stack([carve(s,n) for s in scores]))
