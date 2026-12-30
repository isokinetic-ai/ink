#!/usr/bin/env python3
"""A broad mix of texts for train_dense_2bit.py --recovery / --recovery-test: ordinary requests answered in full, and verified agent runs.

  heal_mix.py OUT_DIR --texts GEN.jsonl[,MORE] --traces training_data/nemochonk/traces.npz [--pieces N] [--length 1536]

Texts come from gen_heal_texts.py and traces from eval/core_traces.py. Each piece is a random part of a run, so the middle and the end of long
thinking are used as often as the start. One text in fifteen, whole, is kept for testing. Run from the repository root with the oMLX Python.
"""
import argparse,collections,json,pathlib,sys
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'tools/eval'),str(ROOT/'tools')]
from train_mlx_lora import default_mlx_model_dir,encode_ink_trajectory,resolve_special_ids
from gen_heal_texts import LEAK
from transformers import AutoTokenizer
GROUP=dict(business_automation='office',knowledge_work='office',smoldataenvs='office',cyber_authorization='security',mimo_cyber='security',mimo_code='coding',termgrade='coding',frontier_synth='coding',coding_baseline='coding',coding_additions='coding',traj2envs_rl='coding')   # UltraTerminal pools; the rest are work on systems
ap=argparse.ArgumentParser(); ap.add_argument('out',type=pathlib.Path); ap.add_argument('--texts',default=''); ap.add_argument('--traces',type=pathlib.Path); ap.add_argument('--pieces',type=int,default=1000,help='from the traces; every text gives one, long ones up to three'); ap.add_argument('--length',type=int,default=1536); A=ap.parse_args()
A.out.mkdir(parents=True,exist_ok=True); r=np.random.default_rng(3); S={'train':[],'test':[]}
def piece(split,kind,ids,mask):
    n=min(len(ids),A.length); a=int(r.integers(0,len(ids)-n+1)); t,m=np.array(ids[a:a+n],np.int32),np.array(mask[a:a+n],np.uint8)
    on=np.nonzero(m)[0]
    if len(on)<64: return False   # nearly all tool output
    # scoring starts at a random position with at least 64 of the assistant's tokens left; what is before it is only context
    S[split].append((kind,t,m,int(max(1,on[int(r.integers(0,max(1,len(on)-64)))])) if split=='train' else int(max(1,on[0])))); return True
tok=AutoTokenizer.from_pretrained(default_mlx_model_dir(),local_files_only=True); sp=resolve_special_ids(tok); n=0
for f in filter(None,A.texts.split(',')):
    for line in open(f):
        d=json.loads(line)
        if d['finish']!='stop' or not d['content'].strip() or LEAK.search(d['prompt']): continue   # stuck in its thinking, or a test question
        m=[{'role':'user','content':d['prompt']},{'role':'assistant','content':d['content'],**({'reasoning_content':d['reasoning']} if d['reasoning'] else {})}]
        ids,mask=encode_ink_trajectory(tok,sp,m,None,d['effort']); split='test' if int(d['id'],16)%15==0 else 'train'; kind='general' if d['kind'] not in('code','debug') else 'code'
        for _ in range(1 if split=='test' else min(3,1+len(ids)//(2*A.length))): piece(split,kind,ids,mask)
if A.traces:
    z=np.load(A.traces); t,l,off=z['tokens'],z['loss_mask'],z['offsets']; by=collections.defaultdict(list)
    for i in r.permutation(len(off)-1).tolist(): by[GROUP.get(str(z['pools'][i]),'systems')].append(i)
    for g,v in sorted(by.items()):   # every kind of task gets the same number of pieces and its own score
        h=max(6,len(v)//15); held,todo=v[:h],v[h:]
        n=q=0
        while n<A.pieces//len(by) and q<20*A.pieces: i=todo[q%len(todo)]; q+=1; n+=piece('train','task '+g,t[off[i]:off[i+1]],l[off[i]:off[i+1]])
        for i in held: any(piece('test','task '+g,t[off[i]:off[i+1]],l[off[i]:off[i+1]]) for _ in range(20))
for s,x in S.items():
    np.savez(A.out/f'{s}.npz',tokens=np.concatenate([y[1] for y in x]),loss_mask=np.concatenate([y[2] for y in x]),offsets=np.cumsum([0]+[len(y[1]) for y in x]),start=np.array([y[3] for y in x]),kinds=np.array([y[0] for y in x]))
    print(s,len(x),'pieces',sum(len(y[1]) for y in x),'tokens',dict(collections.Counter(y[0] for y in x)))
