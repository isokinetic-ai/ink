import numpy as np, mlx.core as mx, mlx.nn as nn
from pathlib import Path
from glimmer_server import load_text
from glimmer_student import install_qat
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
import io, zipfile, json, re, hashlib
root=next(Path.home().glob('.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/4bc2b405*'))
run=Path.home()/'Downloads/glimmer-q2-mixed-v1-full'
model,tok,_=load_text(root)
install_qat(model,run,root)
mx.eval(model.parameters())
for p in sorted(Path('eval_runs/glimmer_ut/qat_full/tasks').glob('*/trace.json')):
 d=json.loads(p.read_text())
 prompt=tok.apply_chat_template(d['full_messages'][:2],tools=json.loads(d['tool_schema_json']),reasoning_effort='low',add_generation_prompt=True,tokenize=True)
 mx.random.seed(100)
 out=[r.token for r in stream_generate(model,tok,prompt,max_tokens=192,sampler=make_sampler(temp=.6,top_p=.95,min_p=.02),prefill_step_size=512)]
 text=tok.decode(out,skip_special_tokens=False)
 print(d['task_id'],len(prompt),d['turns'][0]['prompt_tokens'],len(out),d['turns'][0]['completion_tokens'],out[-1],{k:text.count(k) for k in ['to=self','to=user','to=bash','<|message|>','<|eom|>','<atem:function_calls>','<atem:invoke','</atem:function_calls>']},flush=True)
with zipfile.ZipFile('training_data/glimmer_qat_mixed_v1.zip') as z:
 data={k:dict(np.load(io.BytesIO(z.read('data/'+k+'.npz')))) for k in ['train','dev']}
x=data['dev']['ids']; m=data['dev']['mask']
assert hashlib.sha256(np.concatenate([data['train']['ids'],x]).astype(np.int64).tobytes()+m.tobytes()).hexdigest()==json.loads((run/'config.json').read_text())['data']
count=loss=0
for i in range(len(x)):
 ids=mx.array(x[i].astype(np.int32))
 idx=mx.array(np.flatnonzero(m[i,1:]).astype(np.int32))
 h=model.model(ids[None,:-1])[0,idx]
 mx.eval(h)
 for j in range(0,len(idx),32):
  z=model.lm_head(h[j:j+32]).astype(mx.float32)
  cap=model.args.final_logit_softcapping
  z=cap*mx.tanh(z*(model.args.output_multiplier/cap))
  y=ids[idx[j:j+32]+1]
  loss+=nn.losses.cross_entropy(z,y,reduction="sum").item()
  count+=len(y)
 if (i+1)%16==0:print('windows',i+1,'positions',count,'CE',loss/count,flush=True)
