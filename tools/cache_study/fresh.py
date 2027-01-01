"""Freeze the split before fitting. Keep raw tokens only in the local run directory."""
import hashlib
import json
from pathlib import Path
import numpy as np
from adapter import coding, external, encode, digest
from public_routes import samples
from prune_experts import default_mlx_model_dir

root=Path('eval_runs/routes_public')
out=Path('eval_runs/output_gate')


def fingerprint(ids):
    return hashlib.sha256(np.asarray(ids[:128],np.int32).tobytes()).hexdigest()


def prepare():
    from transformers import AutoTokenizer
    model=type('Tokenizer',(),{'tok':AutoTokenizer.from_pretrained(str(default_mlx_model_dir()))})()
    old=[json.loads(p.read_text()) for p in (root/'long').glob('*.json')]
    seen={x['session'] for x in old}
    repos={x['repo'] for x in old}
    # Reconstruct the original short sample, including its per-message cap.
    previous=set()
    full=set()
    counts={'coding':0,'chat':0}
    for group,seq in samples(root):
        if counts[group]>=48:
            continue
        ids,mode=encode(model,[(role,s[:6000]) for role,s in seq],1024)
        if len(ids)<1024 or sum(mode)<128 or ids.tobytes() in full:
            continue
        full.add(ids.tobytes())
        previous.add(fingerprint(ids))
        counts[group]+=1
        if min(counts.values())==48:
            break
    assert len(full)==96
    wanted={json.loads(p.read_text())['session']:int(p.stem[-3:]) for p in (root/'long').glob('dev-*.json')}
    selected=[]
    totals={'fit':0,'validation':0,'coding':0,'chat':0}
    limits={'fit':10,'validation':5,'coding':16,'chat':16}
    for source in (coding,external):
        for domain,repo,sid,seq in source(root):
            if domain=='commons':
                continue
            if domain=='dev':
                if digest(sid) not in wanted:
                    continue
                split='fit' if wanted[digest(sid)]<20 else 'validation'
            else:
                split=domain
                if digest(sid) in seen or (domain=='coding' and digest(repo) in repos):
                    continue
            if totals[split]>=limits[split] or sum(len(x or '') for _,x in seq)<850:
                continue
            n=512 if split in ('fit','validation') else 1024
            ids,modes=encode(model,seq,n)
            if len(ids)<n or sum(modes[1:])<64 or (split in ('coding','chat') and fingerprint(ids) in previous):
                continue
            if any(x['prefix']==fingerprint(ids) for x in selected):
                continue
            if split=='coding':
                repos.add(digest(repo))
            seen.add(digest(sid))
            name=f'{split}-{totals[split]:02d}'
            selected.append(dict(name=name,session=digest(sid),repo=digest(repo),prefix=fingerprint(ids)))
            np.savez(out/(name+'.npz'),ids=ids,modes=np.uint8(modes))
            totals[split]+=1
            if totals['chat']==limits['chat']:
                break
            if split=='coding' and totals[split]==limits[split]:
                break
    print(totals)
    (out/'split.json').write_text(json.dumps(selected,indent=2))


if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    prepare()
