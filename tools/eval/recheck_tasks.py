#!/usr/bin/env python3
"""Write small edit-and-check tasks whose check keeps failing for a reason outside the edited file.

Until ae65255, eval_python kept a module imported before an edit cached, so a correct edit looked wrong until the module was
reloaded. Use an `ink` built before that commit to get the failing check. Models that re-check the file instead run out of turns.

  recheck_tasks.py OUT --count 240 --seed 1 [--split train|test]

The test split uses its own names and the kinds held out of training (class, package). Run with run_eval.py --tasks-dir OUT.
"""
import argparse,json,pathlib,random
VERIFY='''"""Copied beside each task's expectations outside the agent workspace."""
import ast
import json
from pathlib import Path


def grade(workspace, trace, answer):
    spec = json.loads(Path(__file__).with_name("expected.json").read_text())
    files = {str(p.relative_to(workspace)) for p in workspace.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    ok = files == set(spec)
    for name, target in spec.items():
        path = workspace / name
        if not ok or path.is_symlink() or path.stat().st_size > 65536:
            ok = False
            break
        try:
            ok = ast.dump(ast.parse(path.read_text())) == ast.dump(ast.parse(target))
        except (SyntaxError, UnicodeDecodeError):
            ok = False
    return {"resolved": ok, "score": float(ok), "criteria": []}
'''
NAMES={'train':dict(mod='pricing billing orders tax geometry stock mailer parser timing ledger colors units report shipping catalog scoring'.split(),
                    app='main cli service job runner entry driver'.split(),
                    fn='compute total_for build_label normalize pick_rate convert summarize estimate quote area_of fetch_name adjust'.split(),
                    new='calculate sum_for make_label clean choose_rate translate digest predict offer surface_of load_name correct'.split(),
                    const='LIMIT RATE FACTOR OFFSET MARGIN BONUS'.split(),cls='Counter Basket Meter Ticket'.split(),ncls='Tally Cart Gauge Pass'.split()),
       'test':dict(mod='weather garden library music travel recipes'.split(),app='start launch program'.split(),
                   fn='forecast water borrow tempo distance portion'.split(),new='predict_day irrigate check_out beat span serving'.split(),
                   const='DEPTH SPEED LEVEL'.split(),cls='Plant Song Trip'.split(),ncls='Shrub Track Journey'.split())}
KINDS={'train':['rename','rename','const','default','operator','text','chain'],'test':['rename','const','operator','chain','class','package']}

def make(kind,N,r):
    m,app=r.choice(N['mod']),r.choice(N['app']); j=r.randrange(len(N['fn'])); f,g=N['fn'][j],N['new'][j]; c=r.choice(N['const']); a,b=r.sample(range(2,30),2); x=r.randint(2,20)
    first=r.random()<.5; user=f'from {m} import {f}\n\n\ndef run():\n    return {f}({x})\n'
    if kind in('rename','chain','package'):
        body=f'def {f}(n):\n    return n * {a}\n'; init={f'{m}.py':body,f'{app}.py':user}
        if kind=='chain': init={f'{m}.py':body,'helpers.py':f'from {m} import {f}\n\n\ndef wrapped(n):\n    return {f}(n) + {b}\n',f'{app}.py':f'from helpers import wrapped\n\n\ndef run():\n    return wrapped({x})\n'}
        if kind=='package': init={'core/__init__.py':'',f'core/{m}.py':body,f'{app}.py':user.replace(f'from {m}',f'from core.{m}')}
        want={k:v.replace(f,g) for k,v in init.items()}; ask=f'Rename {f} to {g} everywhere: the definition, the imports and the calls.'
    elif kind=='class':
        i=r.randrange(len(N['cls'])); f,g=N['cls'][i],N['ncls'][i]
        init={f'{m}.py':f'class {f}:\n    def __init__(self, n):\n        self.n = n\n\n    def value(self):\n        return self.n + {a}\n',f'{app}.py':f'from {m} import {f}\n\n\ndef run():\n    return {f}({x}).value()\n'}
        want={k:v.replace(f,g) for k,v in init.items()}; ask=f'Rename the class {f} to {g} everywhere it is used.'
    else:
        if kind=='const': old,new=f'{c} = {a}\n\n\ndef {f}(n):\n    return n + {c}\n',f'{c} = {b}\n\n\ndef {f}(n):\n    return n + {c}\n'; ask=f'Change {c} in {m}.py from {a} to {b}.'
        elif kind=='default': old,new=(f'def {f}(n, step={v}):\n    return n * step\n' for v in(a,b)); ask=f'Change the default step of {f} in {m}.py to {b}.'
        elif kind=='operator': old,new=(f'def {f}(n):\n    return n {o} {a}\n' for o in'+*'); ask=f'{f} in {m}.py should multiply by {a}, but it adds. Fix it.'
        else: old,new=(f"def {f}(n):\n    return '{w}: ' + str(n)\n" for w in('result','answer')); ask=f"Make {f} in {m}.py start its text with 'answer' instead of 'result'."
        init={f'{m}.py':old,f'{app}.py':user}; want={**init,f'{m}.py':new}
    call=f'{app}.run()'
    before=r.choice([f'Import {app} and print {call} to see the current result. Then: ',f'First run {call} with eval_python. Next: ']) if first else ''
    after=r.choice([f' Then import {app} and call {call} to confirm the new result.',f' Check it by running {call} with eval_python.',f' Confirm that {call} works afterwards and tell me what it returns.',f' Verify with {call}.'])
    return init,want,before+ask+after+r.choice([' No other changes.',' Change nothing else.',''])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('out',type=pathlib.Path); p.add_argument('--count',type=int,default=240); p.add_argument('--seed',type=int,default=1); p.add_argument('--split',choices=['train','test'],default='train'); A=p.parse_args()
    r=random.Random(f'{A.split}{A.seed}'); seen=set(); n=0
    while n<A.count:
        kind=KINDS[A.split][n%len(KINDS[A.split])]; init,want,ask=make(kind,NAMES[A.split],r)
        if ask in seen: continue
        seen.add(ask); d=A.out/f'recheck_{A.split}_{kind}_{n:03d}'; n+=1
        for k,v in init.items(): f=d/'workspace'/k; f.parent.mkdir(parents=True,exist_ok=True); f.write_text(v)
        (d/'task.json').write_text(json.dumps(dict(id=d.name,category='code',prompt=ask))); (d/'expected.json').write_text(json.dumps(want)); (d/'verify.py').write_text(VERIFY)
    print(n,'tasks in',A.out)
