"""Build a reproducible pack of small Python maintenance tasks with private behavioral tests."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

# Each reference is used only for preflight, never written into the eval pack.
CASES = {
"chunks": ("Split xs into lists of size n, retaining a short tail. Reject n <= 0 with ValueError.",
"chunks(xs, n)", "return [xs[i:i+n] for i in range(0,len(xs)-n+1,n)]",
"""if n <= 0: raise ValueError()
return [xs[i:i+n] for i in range(0,len(xs),n)]""",
"""assert chunks([1,2,3],2)==[[1,2],[3]]
assert chunks([],1)==[] and chunks([1],2)==[[1]]
for n in (0,-1):
    try: chunks([],n)
    except ValueError: continue
    raise AssertionError"""),
"merge": ("Merge overlapping or touching closed integer intervals. Return sorted tuples without changing the input.",
"merge(intervals)", "return sorted(intervals)",
"""out=[]
for a,b in sorted(intervals):
    if out and a<=out[-1][1]: out[-1]=(out[-1][0],max(b,out[-1][1]))
    else: out.append((a,b))
return out""",
"""a=[(5,7),(1,5),(2,3),(9,10)]
assert merge(a)==[(1,7),(9,10)] and a[0]==(5,7)
assert merge([])==[] and merge([(-2,4),(0,1)])==[(-2,4)]"""),
"csv": ("Parse one CSV record into fields, respecting quoted commas, doubled quotes and empty fields.",
"fields(line)", "return line.split(',')",
"import csv\nreturn next(csv.reader([line]))",
'''assert fields('a,"b,c",,')==['a','b,c','','']
assert fields('"a""b",c')==['a"b','c'] and fields('x')==['x']'''),
"unique": ("Keep only the first occurrence of each string ignoring case with Unicode casefold. Preserve spelling and input order.",
"unique(names)", "return sorted(set(names))",
"""seen=set()
out=[]
for s in names:
    if s.casefold() not in seen:
        seen.add(s.casefold())
        out.append(s)
return out""",
"""assert unique(['z','A','a','Z','b'])==['z','A','b']
assert unique(['Straße','STRASSE',''])==['Straße',''] and unique([])==[]"""),
"money": ("Convert a decimal price string to integer cents using exact decimal arithmetic and rounding ties away from zero.",
"cents(price)", "return int(float(price)*100)",
"from decimal import Decimal, ROUND_HALF_UP\nreturn int((Decimal(price)*100).to_integral_value(rounding=ROUND_HALF_UP))",
"""assert [cents(x) for x in ('1.005','-1.005','0.004','19.99','0','2.675')]==[101,-101,0,1999,0,268]"""),
"path": ("Look up a dot-separated path in nested dicts. Return default on missing or non-dict intermediates. Preserve falsy and None leaf values.",
"lookup(data, path, default=None)", "return data.get(path) or default",
"""for key in path.split('.'):
    if not isinstance(data,dict) or key not in data: return default
    data=data[key]
return data""",
"""d={'a':{'b':0,'c':None}}
assert lookup(d,'a.b',42)==0 and lookup(d,'a.c',42) is None
assert lookup(d,'a.b.c',42)==42 and lookup(d,'x') is None"""),
"versions": ("Sort numeric dotted version strings numerically, treating missing components as zeros. Preserve original order among ties.",
"versions(items)", "return sorted(items)",
"""def key(s):
    v=list(map(int,s.split('.')))
    while v and not v[-1]: v.pop()
    return v
return sorted(items,key=key)""",
"""assert versions(['1.10','1.2','1.0','1','1.2.0','0.9'])==['0.9','1.0','1','1.2','1.2.0','1.10']
assert versions(['2.0.0','2','2.0'])==['2.0.0','2','2.0'] and versions([])==[]"""),
"query": ("Parse a URL query string without a leading question mark into a dict of lists. Preserve duplicate values and blanks and decode percent escapes and plus signs.",
"query(text)", "return dict(x.split('=') for x in text.split('&'))",
"from urllib.parse import parse_qs\nreturn parse_qs(text,keep_blank_values=True)",
"""assert query('q=a+b&q=c%26d&flag=')=={'q':['a b','c&d'],'flag':['']}
assert query('')=={} and query('a%20b=1%3D2')=={'a b':['1=2']}"""),
"window": ("Return all overlapping windows of width n as tuples from a one-shot iterable. Return [] for n <= 0.",
"windows(items, n)", "return list(zip(items,items))",
"""xs=list(items)
return [tuple(xs[i:i+n]) for i in range(len(xs)-n+1)] if n>0 else []""",
"""assert windows(iter(range(4)),3)==[(0,1,2),(1,2,3)]
assert windows([2],1)==[(2,)] and windows([],2)==[] and windows([1],0)==[]"""),
"rank": ("Return dense ranks in input order. Highest score gets rank 1, ties share a rank, no gaps.",
"ranks(scores)", "return [sorted(scores,reverse=True).index(s)+1 for s in scores]",
"""d={s:i+1 for i,s in enumerate(sorted(set(scores),reverse=True))}
return [d[s] for s in scores]""",
"""assert ranks([10,30,30,20,10])==[3,1,1,2,3]
assert ranks([-1,-1,-2])==[1,1,2] and ranks([])==[]"""),
"rle": ("Compress consecutive equal items into (item, count) tuples. Accept iterators and unhashable items.",
"runs(items)", "from collections import Counter\nreturn list(Counter(items).items())",
"from itertools import groupby\nreturn [(k,len(list(g))) for k,g in groupby(items)]",
"""assert runs(iter('aabba'))==[('a',2),('b',2),('a',1)]
assert runs([[1],[1],[]])==[([1],2),([],1)] and runs([])==[]"""),
"flatten": ("Flatten arbitrarily nested lists without recursion. Keep non-list items including tuples and strings intact.",
"flatten(xs)", "return sum(xs,[])",
"""stack=list(reversed(xs))
out=[]
while stack:
    x=stack.pop()
    if isinstance(x,list): stack.extend(reversed(x))
    else: out.append(x)
return out""",
"""assert flatten([1,[],['ab',[None]],(3,)])==[1,'ab',None,(3,)]
x=[7]
for _ in range(1500): x=[x]
assert flatten(x)==[7]"""),
"timeout": ("Parse nonnegative whole durations with ms, s or m suffix into milliseconds. Strip outer whitespace. Raise ValueError for any other input string.",
"milliseconds(text)", "return int(text.rstrip('s'))*1000",
"""import re
m=re.fullmatch(r'([0-9]+)(ms|s|m)',text.strip())
if not m: raise ValueError()
return int(m[1])*{'ms':1,'s':1000,'m':60000}[m[2]]""",
"""assert [milliseconds(t) for t in ['3ms',' 2s ','1m','0ms']]==[3,2000,60000,0]
for s in ('1','-1s','1.2m','1ss',''):
    try: milliseconds(s)
    except ValueError: continue
    raise AssertionError"""),
"top": ("Return up to k most frequent words, descending by frequency and alphabetically for ties. Return [] for nonpositive k.",
"top(words, k)", "from collections import Counter\nreturn [w for w,n in Counter(words).most_common(k)]",
"from collections import Counter\nc=Counter(words)\nreturn sorted(c,key=lambda w:(-c[w],w))[:max(k,0)]",
"""assert top(['z','b','a','b','a','z','z'],2)==['z','a']
assert top(['z','a'],4)==['a','z'] and top(['a'],-1)==[] and top([],3)==[]"""),
"escape": ("Escape HTML text including both kinds of quotes using Python html.escape conventions. Avoid double-escaping the newly introduced ampersands.",
"escape(text)", "return text.replace('<','&lt;').replace('>','&gt;').replace('&','&amp;')",
"import html\nreturn html.escape(text)",
"""assert escape('<&>')=='&lt;&amp;&gt;'
assert escape(chr(34)+chr(39))=='&quot;&#x27;' and escape('&amp;')=='&amp;amp;'"""),
"weekday": ("Return the date n business days after start. Skip Saturday and Sunday in either direction. For n=0 return start unchanged.",
"advance(start, n)", "from datetime import timedelta\nreturn start+timedelta(days=n)",
"""from datetime import timedelta
step=1 if n>0 else -1
while n:
    start+=timedelta(days=step)
    if start.weekday()<5: n-=step
return start""",
"""from datetime import date
assert advance(date(2024,3,1),1)==date(2024,3,4)
assert advance(date(2024,3,4),-2)==date(2024,2,29)
assert advance(date(2024,3,2),0)==date(2024,3,2) and advance(date(2024,3,2),5)==date(2024,3,8)"""),
}


def build(out):
    out.mkdir(parents=True)
    verifier = Path(__file__).resolve().parents[2] / "Sources/ink-harness/behavioral.py"
    for name, (spec, signature, bug, fix, checks) in CASES.items():
        task = out / ("maint_" + name)
        workspace = task / "workspace"
        workspace.mkdir(parents=True)
        (task / "hidden").mkdir()
        prompt = f"Fix {signature} in core.py. {spec}"
        test = ("from core import " + signature.split("(")[0] + "\n" + checks + "\n").encode()
        (task / "hidden/check.py").write_bytes(test)
        (task / "task.json").write_text(json.dumps(dict(id=task.name, category="interactive_coding",
            hidden_tests=True, prompt=prompt, conversation=[prompt])))
        (task / "behavioral.json").write_text(json.dumps(dict(command="python3 check.py",
            hidden={"check.py": hashlib.sha256(test).hexdigest()})))
        shutil.copy(verifier, task / "verify.py")
        def source(body):
            return f"def {signature}:\n    " + body.replace("\n", "\n    ") + "\n"
        (workspace / "core.py").write_text(source(bug))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "core.py").write_text(source(fix))
            subprocess.run([sys.executable, task / "verify.py", workspace, tmp], check=True, stdout=subprocess.DEVNULL)
    print(f"Validated {len(CASES)} tasks in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
