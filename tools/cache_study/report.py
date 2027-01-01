"""Summarize the held-out gate study, checking that policies saw matching inputs."""
import csv
from collections import defaultdict
import math
import sys

groups=defaultdict(dict)
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        name=row.pop('session')
        policy=row.pop('policy')
        assert policy not in groups[name]
        groups[name][policy]={k:float(v) for k,v in row.items()}
assert len(groups)==12
for rows in groups.values():
    assert set(rows)=={'rank8','adapter','both'}
    assert len({(r['positions'],r['cold'],r['tokens']) for r in rows.values()})==1
    for r in rows.values():
        assert math.isfinite(r['kl_sum']) and 0<=r['skipped']<=r['cold']
for p in ['rank8','adapter','both']:
    def total(k):
        return sum(rows[p][k] for rows in groups.values())
    print(p,'positions',int(total('positions')),'agree',int(total('agree')),
          'agreement',total('agree')/total('positions'),'KL',total('kl_sum')/total('positions'),
          'skip share',total('skipped')/total('cold'),'skips/token',total('skipped')/total('tokens'))
print('Lower KL than rank8:',sum(rows['adapter']['kl_sum']<rows['rank8']['kl_sum'] for rows in groups.values()))
