"""Verified UltraTerminal runs of the 95B teacher, collected by the `core` project, as token sequences for healing, and the tasks it solved.

  core_traces.py [HARVEST_DIR] [OUT_DIR]      defaults: ~/Sources/core/data/harvest training_data/nemochonk

Tasks are split by a hash of their name. No text of the 30% `reserved` tasks is written, so those can test a healed model. solved.json lists
the reserved tasks that the teacher passed, easiest first (fewest tokens written): what our small model should be tried on.
Run it from the repository root with the oMLX Python.
"""
import collections,hashlib,json,pathlib,sys
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[2]; sys.path[:0]=[str(ROOT/'tools/eval'),str(ROOT/'tools')]
SHELL=[{'type':'function','function':{'name':'run_shell','description':'Run a Bash command in the task container.','parameters':{'type':'object','properties':{'command':{'type':'string'}},'required':['command']}}}]
reserved=lambda task: int(hashlib.sha256(('heal'+task).encode()).hexdigest(),16)%10<3
def text(r):   # results are {"exit_code", "stdout", "stderr"} as a string
    try: d=json.loads(r); return ((d.get('stdout') or '')+(d.get('stderr') or '')+(f"\n[exit {d['exit_code']}]" if d.get('exit_code') else '')) or '(no output)'
    except (ValueError,TypeError,AttributeError): return str(r)
def messages(run):
    o=[{'role':'system','content':'You are a careful engineer working in a Linux container. Use run_shell to do the task, then say what you did.'},{'role':'user','content':run['task_prompt']}]
    for t in run['turns']:
        calls=[{'id':c['id'],'type':'function','function':{'name':c['name'],'arguments':json.dumps(c['arguments'])}} for c in t.get('tool_calls') or []]
        o.append({'role':'assistant','content':t.get('content') or '',**({'reasoning_content':t['reasoning']} if t.get('reasoning') else {}),**({'tool_calls':calls} if calls else {})})
        o+=[{'role':'tool','tool_call_id':c['id'],'name':c['name'],'content':text(c['output'])} for c in t.get('tool_results') or []]
    return o
if __name__=='__main__':
    from train_mlx_lora import default_mlx_model_dir,encode_ink_trajectory,resolve_special_ids
    from transformers import AutoTokenizer
    src=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '~/Sources/core/data/harvest').expanduser(); out=pathlib.Path(sys.argv[2] if len(sys.argv)>2 else 'training_data/nemochonk'); out.mkdir(parents=True,exist_ok=True)
    runs={}
    for line in (src/'verified_traces.jsonl').read_text().splitlines():
        try: r=json.loads(line)
        except ValueError: continue   # still being written
        if r.get('passed') and r.get('hygiene',{}).get('clean',True): runs.setdefault(r['task_id'],r)
    solved=sorted((r['core_completion_tokens'],r['num_turns'],t,r['pool']) for t,r in runs.items() if reserved(t))
    (out/'solved.json').write_text(json.dumps([dict(task=t,pool=p,tokens=n,turns=k) for n,k,t,p in solved],indent=1))
    tok=AutoTokenizer.from_pretrained(default_mlx_model_dir(),local_files_only=True); sp=resolve_special_ids(tok); T,M,off,names,pools=[],[],[0],[],[]; skip=0
    for t,r in sorted(runs.items()):
        if reserved(t): continue
        try: ids,mask=encode_ink_trajectory(tok,sp,messages(r),SHELL,'low')
        except Exception as e: skip+=1; print('skipped',t,type(e).__name__,str(e)[:80]); continue
        T.append(np.array(ids,np.int32)); M.append(np.array(mask,np.uint8)); off.append(off[-1]+len(ids)); names.append(t); pools.append(r['pool'])
    np.savez_compressed(out/'traces.npz',tokens=np.concatenate(T),loss_mask=np.concatenate(M),offsets=np.array(off),tasks=np.array(names),pools=np.array(pools))
    print(len(runs),'clean passes;',len(T),'for healing,',off[-1],'tokens,',int(sum(m.sum() for m in M)),'by the assistant;',skip,'skipped;',len(solved),'reserved, solved by the teacher'); print(collections.Counter(pools).most_common())
