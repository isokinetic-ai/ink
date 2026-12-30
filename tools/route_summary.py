"""Summarize route_oracle CSV files by workload, weighting by token count."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

groups = defaultdict(list)
for filename in sys.argv[1:]:
    with open(filename) as stream:
        for row in csv.DictReader(stream):
            domain = Path(row.pop('path')).stem.split('-')[0]
            budget = float(row.pop('gib'))
            for name in [domain, 'combined']:
                groups[name, budget].append({k:int(v) for k,v in row.items()})

print('group GiB slots sessions assistant_tokens LRU_hit% MIN_hit% LRU_MB/t MIN_MB/t MIN_p90_session_MB/t all_LRU_MB/t all_MIN_MB/t')
for (name, budget), rows in sorted(groups.items()):
    def total(k):
        return sum(r[k] for r in rows)
    n = total('assistant')
    lru, opt = [total(k+'_assistant')/n for k in ('lru','oracle')]
    p90 = sorted(r['oracle_assistant']/r['assistant'] for r in rows)[math.ceil(.9*len(rows))-1]
    print(name,budget,rows[0]['slots'],len(rows),n,
          *(f'{100*(1-m/384):.2f}' for m in [lru,opt]),
          *(f'{m*1.617:.2f}' for m in [lru,opt,p90,total('lru')/total('tokens'),total('oracle')/total('tokens')]))
