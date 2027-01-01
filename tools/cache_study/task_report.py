"""Separate numeric answer correctness from strict last-line formatting."""
import re,json
from neo_tasks import MATH
from pathlib import Path
root=Path('eval_runs/reversible')
def correct(row):
    if row['kind']!='reason' or row['passed']:return row['passed']
    if not row['turns']:return False
    s=row['turns'][-1].strip().replace('*','').replace('$','')
    match=re.search(r'(?:^|\n|\bfinal (?:price|answer|integer)\s*:?\s*)(-?\d+)\.?\s*$',s,re.I)
    return bool(match and int(match.group(1))==MATH[row['index']][1])

if __name__=='__main__':
    for kind in ['sql','reason','tools']:
        rows=[]
        for prefix in ['','control_','carve_']:
            file=root/(prefix+kind+'.json')
            if file.exists():
                items=json.loads(file.read_text())
                if prefix=='control_':
                    for r in items:r['policy']='joint16_repeat'
                rows+=items
        for policy in dict.fromkeys(r['policy'] for r in rows):
            a=[r for r in rows if r['policy']==policy]
            assert sorted(r['index'] for r in a)==list(range(12))
            print(kind,policy,'correct',sum(map(correct,a)),'strict',sum(r['passed'] for r in a),
                  'read',sum('read' in r['state'] for r in a),'written',sum('written' in r['state'] for r in a),
                  'failures',[r['index'] for r in a if not correct(r)])
