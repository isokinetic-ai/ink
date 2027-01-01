#!/usr/bin/env python3
"""Turn recheck_tasks.py runs into tokens for train_dense_2bit.py --recovery.

  recheck_tokens.py OUT.npz --teacher RUN_DIR... --student RUN_DIR...

Teacher runs are kept if they passed. Student runs are kept either way: the trainer scores the unquantized model on them, so
its predictions show what to do at each point where the student went wrong. `start` is the first failed or unchanged check.
"""
import argparse,collections,json,pathlib,sys
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from train_mlx_lora import default_mlx_model_dir,encode_ink_trajectory,resolve_special_ids
from export_training import load_traces_from_dirs,trace_tools
p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('out',type=pathlib.Path); p.add_argument('--teacher',nargs='*',type=pathlib.Path,default=[]); p.add_argument('--student',nargs='*',type=pathlib.Path,default=[]); A=p.parse_args()
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(default_mlx_model_dir(),local_files_only=True); sp=resolve_special_ids(tok); render=lambda r:encode_ink_trajectory(tok,sp,r['messages'],r['tools'],'low')
T,M,off,start,src,task=[],[],[0],[],[],[]; skipped=collections.Counter()
def first_check(m):   # index of the first check after the first edit
    edited=False
    for i,x in enumerate(m):
        for c in x.get('tool_calls') or []:
            f=c['function']; a=f['arguments']; a=a if isinstance(a,str) else json.dumps(a)
            if edited and f['name']=='eval_python' and 'import' in a: return i+1
            if f['name'] in('edit_file','write_file') or '.write' in a: edited=True
    return None
for who,dirs in(('teacher',A.teacher),('student',A.student)):
    for d in load_traces_from_dirs(dirs):
        if who=='teacher' and not d['eval']['resolved']: skipped['teacher failed']+=1; continue
        m=d['full_messages']; i=first_check(m)
        if i is None or i>=len(m): skipped[who+' never checked']+=1; continue
        ids,mask=render(dict(messages=m,tools=trace_tools(d))); k=len(render(dict(messages=m[:i],tools=trace_tools(d)))[0])
        T.append(np.array(ids,np.int32)); M.append(np.array(mask,np.uint8)); off.append(off[-1]+len(ids)); start.append(min(k,len(ids)-2)); src.append(who); task.append(d['task_id'])
np.savez(A.out,tokens=np.concatenate(T),loss_mask=np.concatenate(M),offsets=np.array(off),start=np.array(start),src=np.array(src),tasks=np.array(task))
n=np.diff(off); print(len(n),'runs',collections.Counter(src),dict(skipped),f'tokens {n.sum()}, median {np.median(n):.0f}, longest {n.max()}, after the first check median {np.median(n-start):.0f}')
