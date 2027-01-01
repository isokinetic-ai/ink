"""Disjoint real conversation windows. Sample before policy fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
from fresh import fingerprint,root,encode,coding,external,digest,default_mlx_model_dir,samples
from transformers import AutoTokenizer

parser=argparse.ArgumentParser()
parser.add_argument('--depth',action='store_true')
parser.add_argument('--router',action='store_true')
parser.add_argument('--core',action='store_true')
parser.add_argument('--joint',action='store_true')
args=parser.parse_args()
args.core=args.core or args.joint
args.router=args.router or args.core
depth=args.depth or args.router
dest=Path('eval_runs/depth_gate' if depth else 'eval_runs/neural_gate')
if args.router:
    dest=Path('eval_runs/router_ft')
if args.core:
    dest=Path('eval_runs/core_router')
if args.joint:
    dest=Path('eval_runs/joint_gate')
dest.mkdir(exist_ok=True,parents=True)
tok=type('Tokenizer',(),{'tok':AutoTokenizer.from_pretrained(str(default_mlx_model_dir()))})()
old=json.loads(Path('eval_runs/output_gate/split.json').read_text())
prior=old+json.loads(Path('eval_runs/closed_gate/split.json').read_text())+[json.loads(f.read_text()) for f in (root/'long').glob('*.json')]
if depth:
    prior+=json.loads(Path('eval_runs/neural_gate/split.json').read_text())
if args.router:
    prior+=json.loads(Path('eval_runs/depth_gate/split.json').read_text())
if args.core:
    prior+=json.loads(Path('eval_runs/router_ft/split.json').read_text())
if args.joint:
    prior+=json.loads(Path('eval_runs/core_router/split.json').read_text())
seen={x['session'] for x in prior}
prefixes={x['prefix'] for x in prior}
repos={x['repo'] for x in prior}
if depth:
    # Previous studies exhausted almost all repositories. Exclude every training
    # or validation repository and all earlier session IDs, allow prior test repos.
    repos={json.loads(f.read_text())['repo'] for f in (root/'long').glob('dev-*.json')}
if args.core:
    repos.update(x['repo'] for x in old)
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

length,warm,minimum=(1024,256,320) if args.joint else (512,128,160)
manifest=[]
for source,target in [(coding,'coding'),(external,'chat')]:
    n=0
    for domain,repo,sid,seq in source(root):
        if domain!=target or digest(sid) in seen or (domain=='coding' and digest(repo) in repos):
            continue
        ids,modes=encode(tok,seq,2048)
        if len(ids)<=length or fingerprint(ids) in prefixes:
            continue
        # Retain 128 history tokens ahead of a 384-token scoring span.
        starts=[i for i in range(0,len(ids)-length,32) if sum(modes[i+warm+1:i+length+1])>=minimum]
        if not starts:
            continue
        start=starts[0]
        name=f'{target}-{n:02d}'
        window=ids[start:start+length]
        if fingerprint(window) in prefixes:
            continue
        prefixes.update((fingerprint(ids),fingerprint(window)))
        seen.add(digest(sid))
        repos.add(digest(repo))
        np.savez(dest/(name+'.npz'),ids=window,mask=np.uint8(modes[start+1:start+length+1]))
        manifest.append(dict(name=name,session=digest(sid),repo=digest(repo),start=start,prefix=fingerprint(ids)))
        n+=1
        if n==(12 if depth else 24):
            break
    print(target,n,flush=True)
(dest/'split.json').write_text(json.dumps(manifest,indent=2))
