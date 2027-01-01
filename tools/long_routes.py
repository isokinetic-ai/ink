"""Deterministic long-session sample. Only tune on dev, split coding by repository."""
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from expert_routing import Model


def digest(x):
    return hashlib.sha256(str(x).encode()).hexdigest()


def coding(root):
    rows = {}
    cols = ['session_id','repo_id','turn_number','turn_type','content','tool_name','tool_input_json']
    for batch in pq.ParquetFile(root/'coding.parquet').iter_batches(4096, columns=cols):
        for sid, repo, turn, kind, body, name, args in zip(*batch.to_pydict().values()):
            if kind not in ('user_prompt','tool_use','tool_result','assistant_response','assistant_thinking'):
                continue
            if kind == 'tool_use':
                body = (name or '') + ' ' + (args or body or '')
            if sid and body and repo and len(rows.get(repo,{}).get(sid,{})) < 96:
                rows.setdefault(repo,{}).setdefault(sid,{})[turn] = (kind,body[:16000])
    rng = random.Random(713)
    repos = sorted(rows)
    rng.shuffle(repos)
    for domain, group in [('dev',repos[:65]),('coding',repos[65:])]:
        queues = []
        for repo in group:
            sessions = list(rows[repo].items())
            rng.shuffle(sessions)
            queues.append((repo,sessions))
        while queues:
            for repo, sessions in queues:
                sid, session = sessions.pop()
                seq = [session[i] for i in sorted(session)]
                if seq[0][0]=='user_prompt':
                    yield domain, repo, sid, seq
            queues = [(r,q) for r,q in queues if q]


def external(root):
    for batch in pq.ParquetFile(root/'commons.parquet').iter_batches(1,columns=['messages','session_id']):
        seq = []
        for raw in batch.column(0)[0].as_py():
            m = json.loads(raw)
            body = m.get('content') or m.get('tool_calls')
            if body:
                seq.append((m['role'],body if isinstance(body,str) else json.dumps(body)))
        yield 'commons','commons',batch.column(1)[0].as_py(),seq
    for batch in pq.ParquetFile(root/'chat.parquet').iter_batches(512,columns=['conversation','conversation_hash']):
        for conv, sid in zip(*batch.to_pydict().values()):
            yield 'chat','chat',sid,[(m['role'],m['content']) for m in conv]


def encode(model,seq,length):
    tokens, modes = [], []
    for kind, body in seq:
        role = {'user_prompt':'user','user':'user','tool_result':'tool','tool':'tool','system':'system'}.get(kind,'model')
        tag = {'tool_use':'invoke_tool_json','assistant_thinking':'thinking'}.get(kind,'text')
        ids = model.tok.encode(f'<|message_{role}|><|content_{tag}|>{(body or "")[:16000]}<|end_message|>',add_special_tokens=False)
        tokens.extend(ids)
        modes.extend([int(role=='model')]*len(ids))
        if len(tokens)>=length:
            break
    key = np.array(tokens[:length],np.int32)
    return key, modes[:length]


def main(root):
    out = root/'long'
    out.mkdir(exist_ok=True)
    model = Model()
    length = 4096
    limits = dict(dev=32,coding=64,commons=24,chat=48)
    totals = dict.fromkeys(limits,0)
    seen, prefixes = set(),set()
    for source in (coding,external):
        for domain,repo,sid,seq in source(root):
            if totals[domain]>=limits[domain] or sid in seen:
                continue
            if sum(len(x or '') for _,x in seq)<3500:
                continue
            key, modes = encode(model,seq,length)
            prefix = hashlib.sha256(key[:1024].tobytes()).hexdigest()
            if len(key)<length or sum(modes[:length])<256 or prefix in prefixes:
                continue
            seen.add(sid)
            prefixes.add(prefix)
            name = f'{domain}-{totals[domain]:03d}'
            path = out/(name+'.bin')
            meta = dict(repo=digest(repo),session=digest(sid),prefix=prefix,tokens=hashlib.sha256(key.tobytes()).hexdigest())
            info = path.with_suffix('.json')
            if not (path.exists() and path.stat().st_size==length*385 and info.exists() and json.loads(info.read_text())==meta):
                routes = model.routes(key)
                assert routes.shape == (length,48,8)
                np.column_stack((np.uint8(modes[:length]),routes.reshape(length,-1))).tofile(path)
                info.write_text(json.dumps(meta))
            totals[domain]+=1
            print(name,sum(modes[:length]),flush=True)
            if domain=='coding' and totals['coding']==limits['coding'] or totals['chat']==limits['chat']:
                break
    print(totals)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
