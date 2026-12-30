"""Sample real transcript prefixes for offline Inkling routing. Never execute tool calls."""
import random
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from expert_routing import Model


def samples(root):
    src = pq.ParquetFile(root / 'coding.parquet')
    rows = {}
    cols = ['session_id','repo_id','turn_number','turn_type','content','tool_name','tool_input_json']
    for batch in src.iter_batches(4096, columns=cols):
        for sid, repo, turn, kind, body, name, args in zip(*batch.to_pydict().values()):
            if kind not in ('user_prompt','tool_use','tool_result','assistant_response','assistant_thinking'):
                continue
            if kind == 'tool_use':
                body = (name or '') + ' ' + (args or body or '')
            if sid and body and repo and len(rows.get(repo,{}).get(sid,{})) < 32:
                rows.setdefault(repo,{}).setdefault(sid,{})[turn] = (kind,body[:6000])
    rng = random.Random(42)
    repos = list(rows)
    rng.shuffle(repos)
    for repo in repos:
        sessions = list(rows[repo].values())
        rng.shuffle(sessions)
        for session in sessions:
            seq = [session[i] for i in sorted(session)]
            if seq[0][0] == 'user_prompt':
                yield 'coding', seq
    chat = pq.ParquetFile(root / 'chat.parquet')
    for batch in chat.iter_batches(1024,columns=['conversation']):
        data = batch.column(0).to_pylist()
        rng.shuffle(data)
        for conv in data:
            yield 'chat', [(m['role'],m['content']) for m in conv]


def capture(root, count, length):
    model = Model()
    totals = dict(coding=0,chat=0)
    seen = set()
    for domain, seq in samples(root):
        if totals[domain] >= count:
            continue
        tokens, modes = [], []
        for kind, body in seq:
            role = {'user_prompt':'user','user':'user','tool_result':'tool'}.get(kind,'model')
            tag = {'tool_use':'invoke_tool_json','assistant_thinking':'thinking'}.get(kind,'text')
            ids = model.tok.encode(f'<|message_{role}|><|content_{tag}|>{body[:6000]}<|end_message|>',add_special_tokens=False)
            tokens.extend(ids)
            modes.extend([int(role=='model')]*len(ids))
            if len(tokens)>=length:
                break
        key = tuple(tokens[:length])
        if len(key)<length or sum(modes[:length])<128 or key in seen:
            continue
        seen.add(key)
        path = root / f'{domain}-{totals[domain]:03d}.bin'
        routes = model.routes(np.array(key,np.int32))
        assert routes.shape == (length,48,8)
        np.column_stack((np.uint8(modes[:length]),routes.reshape(length,-1))).tofile(path)
        totals[domain]+=1
        print(path,sum(modes[:length]),flush=True)
        if min(totals.values())>=count:
            break


if __name__ == '__main__':
    capture(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
