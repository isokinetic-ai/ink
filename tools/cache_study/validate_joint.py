"""Greedy, token-serial execution tests at 867 slots."""
from joint_model import Joint,load_neo,mx,np,lib,out
from neo_tasks import prompt,grade,execute,TOOLS
from pathlib import Path
from collections import deque
import json,time
dest=Path('eval_runs/reversible')
dest.mkdir(exist_ok=True,parents=True)

def run(m,kind,labels,strength,scale,carve=None):
    enc=lambda s:m.tok.encode(s,add_special_tokens=False)
    end=enc('<|end_message|>')[0]
    eos=enc('<|content_model_end_sampling|>')[0]
    suffix=enc('<|end_message|><|message_model|>'+('' if kind=='tools' else '<|content_text|>'))
    prompts=[enc(prompt(kind,i)) for i in range(12)]
    width=max(map(len,prompts))
    p=len(labels)
    m.size=n=12*p
    m.mode='live'
    m.cap=0.
    m.strength=mx.array(np.tile(strength,12).astype(np.float32)[:,None])
    m.expert_strength=m.strength
    m.hot_scale=mx.array(np.tile(scale,12).astype(np.float32)[:,None])
    m.teacher=mx.zeros((n,1),mx.bool_)
    m.active=mx.array(np.flatnonzero(np.tile(np.arange(8)<4,n)).astype(np.int32))
    cfg=np.tile(np.array([867,0,0,0,0],np.float32),(n,1))
    m.batch=lib.start(n,cfg.ctypes.data)
    kv=m.model.make_cache()
    pad=enc(' ')[0]
    inputs=np.repeat(np.array([q+[pad]*(width-len(q))+suffix for q in prompts],np.int32),p,axis=0)
    state=[{} for _ in range(n)]
    done=np.zeros(n,bool); passed=np.zeros(n,bool)
    pending=[deque() for _ in range(n)]
    pieces=[[] for _ in range(n)]
    log=[[] for _ in range(n)]
    start=time.monotonic()
    def step(tokens):
        m.visit=0
        if carve is not None:carve(m,tokens)
        h=m.model.model(mx.array(tokens[:,None]),cache=kv)
        assert m.visit==48
        return h
    try:
        for tokens in inputs.T:h=step(tokens)
        print(kind,'prefill',inputs.shape,time.monotonic()-start,flush=True)
        for t in range({'sql':144,'reason':256,'tools':320}[kind]):
            pred=np.array(mx.argmax(m.model.logits_from_hidden(h)[:,0,:],axis=-1),np.int32)
            for j in range(n):
                if done[j]:pred[j]=end;continue
                if pending[j]:pred[j]=pending[j].popleft();continue
                if pred[j] not in (end,eos):
                    pieces[j].append(int(pred[j]));continue
                i=j//p
                text=m.tok.decode(pieces[j],skip_special_tokens=False)
                pieces[j]=[]
                log[j].append(text)
                done[j]=True
                if kind!='tools':
                    passed[j]=grade(kind,i,text)
                    continue
                if text.startswith(('<|content_thinking|>','<|content_text|>')) and len(log[j])<8 and pred[j]==end:
                    done[j]=False
                    pending[j].extend(enc('<|message_model|>'))
                    continue
                try:name,result=execute(i,text,state[j])
                except ValueError:continue
                if 'written' in state[j]:
                    passed[j]=state[j]['written'].strip()==TOOLS[i][2]
                elif len(log[j])<8:
                    done[j]=False
                    pending[j].extend(enc('<|content_model_end_sampling|><|message_tool|>'+name+'<|content_text|>'+json.dumps(result,separators=(',',':'))+'<|end_message|><|message_model|>'))
            if done.all():break
            h=step(pred)
        rows=[]
        for j in range(n):
            rows.append(dict(kind=kind,index=j//p,policy=labels[j%p],passed=bool(passed[j]),turns=log[j],
                             unfinished=m.tok.decode(pieces[j],skip_special_tokens=False),state=state[j]))
        print(kind,labels,passed.reshape(12,p).sum(0),t+1,time.monotonic()-start,flush=True)
        return rows
    finally:lib.finish(m.batch)

if __name__=='__main__':
    m=Joint()
    load_neo(m)
    m.params=mx.load(str(out/'epoch6.safetensors'))
    import sys
    for kind in sys.argv[1:] or ['sql','reason','tools']:
        results=run(m,kind,['neo','joint','joint16'],[0,1,1],[1,1,16])
        (dest/f'{kind}.json').write_text(json.dumps(results,indent=2))
