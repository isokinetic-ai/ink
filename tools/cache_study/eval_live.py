"""Locked gate on unseen sessions. Include bracketing skip rates for equal-read reporting."""
import json
import csv
import hashlib
from pathlib import Path
import numpy as np
from closed import Live, caps, out

policies=['rank8','nominal','light','heavy']


def evaluate():
    fit=json.loads((out/'live_gate.json').read_text())
    assert fit['caps']==caps
    manifest=json.loads((out/'split.json').read_text())
    old=json.loads(Path('eval_runs/output_gate/split.json').read_text())
    old+=[json.loads(p.read_text()) for p in Path('eval_runs/routes_public/long').glob('*.json')]
    assert not {m['session'] for m in old}.intersection(m['session'] for m in manifest)
    assert not {m['repo'] for m in old}.intersection(m['repo'] for m in manifest if m['name'].startswith('coding'))
    assert len({m['session'] for m in manifest})==len(manifest)==24
    model=Live()
    configs=[]
    for cap in caps:
        configs.append((cap,-1,0,0,1))
        configs.extend((cap,*fit['gate'],q) for q in (1.,.65,1.35))
    print('checkpoint',hashlib.sha256((out/'live_gate.json').read_bytes()).hexdigest(),flush=True)
    with (out/'test.csv').open('w') as stream:
        w=csv.writer(stream)
        w.writerow('session slots policy kl_sum correct positions reads hits skips total_reads total_hits total_skips'.split())
        for i in range(0,len(manifest),6):
            group=manifest[i:i+6]
            samples=[]
            for row in group:
                with np.load(out/(row['name']+'.npz')) as s:
                    samples.append((s['ids'],s['mask']))
            metrics=model.run(samples,configs,192,64)
            for row,a in zip(group,metrics):
                for (cap,*_),label,v in zip(configs,policies*len(caps),a):
                    assert sum(v[3:6])==128*384 and sum(v[6:])==192*384
                    w.writerow([row['name'],cap,label,v[0],*map(int,v[1:])])
            stream.flush()


if __name__=='__main__':
    evaluate()
