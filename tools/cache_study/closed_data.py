"""Disjoint real conversation windows. Sample before policy fitting."""
import json
from pathlib import Path
import numpy as np
from fresh import fingerprint,root,encode,coding,external,digest,default_mlx_model_dir,samples
from transformers import AutoTokenizer

dest=Path('eval_runs/closed_gate')
dest.mkdir(exist_ok=True,parents=True)
tok=type('Tokenizer',(),{'tok':AutoTokenizer.from_pretrained(str(default_mlx_model_dir()))})()
old=json.loads(Path('eval_runs/output_gate/split.json').read_text())
prior=old+[json.loads(f.read_text()) for f in (root/'long').glob('*.json')]
seen={x['session'] for x in prior}
prefixes={x['prefix'] for x in prior}
repos={x['repo'] for x in prior}
# Recreate earlier short-prefix exclusions.
full=set()
counts=dict(coding=0,chat=0)
for domain,seq in samples(root):
    if counts[domain]==48:
        continue
    ids,modes=encode(tok,[(r,s[:6000]) for r,s in seq],1024)
    if len(ids)<1024 or sum(modes)<128 or ids.tobytes() in full:
        continue
    full.add(ids.tobytes())
    prefixes.add(fingerprint(ids))
    counts[domain]+=1
    if min(counts.values())==48:
        break

manifest=[]
for source,target in [(coding,'coding'),(external,'chat')]:
    n=0
    for domain,repo,sid,seq in source(root):
        if domain!=target or digest(sid) in seen or (domain=='coding' and digest(repo) in repos):
            continue
        ids,modes=encode(tok,seq,2048)
        if len(ids)<384 or fingerprint(ids) in prefixes:
            continue
        # Retain 64 prompt/history tokens ahead of a reply-rich 128-token scoring span.
        starts=[i for i in range(0,len(ids)-192,32) if sum(modes[i+65:i+193])>=96]
        if not starts:
            continue
        start=starts[0]
        name=f'{target}-{n:02d}'
        window=ids[start:start+192]
        if fingerprint(window) in prefixes:
            continue
        prefixes.update((fingerprint(ids),fingerprint(window)))
        seen.add(digest(sid))
        repos.add(digest(repo))
        np.savez(dest/(name+'.npz'),ids=window,mask=np.uint8(modes[start+1:start+193]))
        manifest.append(dict(name=name,session=digest(sid),repo=digest(repo),start=start,prefix=fingerprint(ids)))
        n+=1
        if n==12:
            break
    print(target,n,flush=True)
(dest/'split.json').write_text(json.dumps(manifest,indent=2))
