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
for p in sorted(Path('eval_runs/glimmer_ut/qat_boot/tasks').glob('*/trace.json')):
 d=json.loads(p.read_text())
 msgs=d['full_messages'][:4]
 for tc in msgs[2]['tool_calls']:
  tc['function']['arguments']=json.loads(tc['function']['arguments'])
 prompt=tok.apply_chat_template(msgs,tools=json.loads(d['tool_schema_json']),reasoning_effort='low',add_generation_prompt=True,tokenize=False)
 prompt+=' to=bash<|message|><atem:function_calls>\n<atem:invoke name="bash">\n<atem:parameter name="command">'
 mx.random.seed(100)
 out=[]
 for r in stream_generate(model,tok,tok.encode(prompt,add_special_tokens=False),max_tokens=160,sampler=make_sampler(temp=.6,top_p=.95,min_p=.02),prefill_step_size=512):
  out.append(r.token)
  if '</atem:parameter>' in tok.decode(out): break
 command=tok.decode(out).partition('</atem:parameter>')[0]
 print(d['task_id'], 'closed', '</atem:parameter>' in tok.decode(out), 'observed entries referenced', [n for n in msgs[3]['content'].splitlines()[1:] if n in command], 'paths',re.findall(r'[\w./-]+\.(?:json|xlsx|pdf|js|py|txt)\b',command)[:8],flush=True)
