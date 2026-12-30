"""Paired bootstrap by session. Report both all-reference and assistant-only costs."""
import csv
import json
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np


def read(path):
    groups = defaultdict(lambda: defaultdict(dict))
    train = [json.loads(p.read_text()) for p in path.parent.glob('dev-*.json')]
    seen = {t['session'] for t in train}
    prefixes = {t['prefix'] for t in train}
    repos = {t['repo'] for t in train}
    files = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            name = Path(row.pop('path')).stem
            domain = name.split('-')[0]
            if name not in files:
                meta = json.loads((path.parent/(name+'.json')).read_text())
                assert meta['session'] not in seen and meta['prefix'] not in prefixes
                assert meta['repo'] not in repos
                files[name] = meta
                seen.add(meta['session'])
                prefixes.add(meta['prefix'])
            budget = float(row.pop('gib'))
            policy = row.pop('policy')
            for key in (domain,'all'):
                block = groups[key,budget][policy]
                assert name not in block
                block[name] = {k:float(v) for k,v in row.items()}
    print('Development repositories:',len(repos),'held-out coding repositories:',
          len({v['repo'] for k,v in files.items() if k.startswith('coding')}),file=sys.stderr)
    return groups


def summarize(groups):
    for (domain,gib), block in sorted(groups.items()):
        names = sorted(block['lru'])
        indices = np.random.default_rng(713).integers(len(names),size=(2000,len(names)))
        def vals(p,key):
            return np.array([block[p][n][key] for n in names])
        def cost(p,key,denom):
            return 1.617*vals(p,key).sum()/vals(p,denom).sum()
        def gain(p,key):
            return vals('lru',key)-vals(p,key)
        for policy in sorted(block):
            assert sorted(block[policy])==names
            assert np.all(gain(policy,'misses')<=gain('oracle','misses')) or policy.startswith('cold')
            row = dict(domain=domain,gib=gib,policy=policy,n=len(names),
                       tokens=int(vals(policy,'tokens').sum()),assistant=int(vals(policy,'assistant').sum()),
                       all_MB=cost(policy,'misses','tokens'),assistant_MB=cost(policy,'am','assistant'),
                       warm_MB=cost(policy,'warm','warm_tokens'),skip_per_token=cost(policy,'skips','assistant')/1.617,
                       tail_pct=100*vals(policy,'tail').sum()/vals(policy,'am').sum(),
                       median_us=np.median(vals(policy,'us')),p90_us=np.percentile(vals(policy,'us'),90),
                       KiB=vals(policy,'kib')[0],wins=int((gain(policy,'am')>0).sum()))
            for key,prefix in [('misses','all'),('am','assistant')]:
                if policy.startswith('cold'):
                    continue
                delta = gain(policy,key)
                gap = gain('oracle',key)
                row[prefix+'_gap'] = 100*delta.sum()/gap.sum()
                boot = 100*delta[indices].sum(axis=1)/gap[indices].sum(axis=1)
                row[prefix+'_lo'],row[prefix+'_hi']=np.percentile(boot,[2.5,97.5])
            yield {k:round(float(v),3) if isinstance(v,(float,np.floating)) else v for k,v in row.items()}


if __name__=='__main__':
    rows=list(summarize(read(Path(sys.argv[1]))))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
