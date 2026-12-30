#!/usr/bin/env python3
"""Fifteen short Python functions, asked several times and checked by running them: a quick test that a compressed model can still code.

  coding_questions.py [--server URL] [--seeds N] [--workers 4] [--only a,b] [--log FILE]      --only first: the five earliest questions
  coding_questions.py --check       runs the tests against known good answers, without a model

Compressed models have passed agent tasks while failing these. Keep them out of training texts (LEAK in ../gen_heal_texts.py).
Answers run in a macOS sandbox without network or file writes.
"""
import argparse, collections, concurrent.futures as cf, json, re, subprocess, sys, urllib.request

# name: (request, test, a good answer)
Q = {
'reverse list': ('Write a Python function `reverse(head)` that reverses a linked list and returns the new head. Nodes have `.val` and `.next`.',
'class N:\n    def __init__(s,v): s.val=v; s.next=None\na=[N(i) for i in range(4)]\nfor x,y in zip(a,a[1:]): x.next=y\nh=reverse(a[0]); o=[]\nwhile h and len(o)<9: o.append(h.val); h=h.next\nassert o==[3,2,1,0]; assert reverse(None) is None',
'def reverse(h):\n    p=None\n    while h: h.next,p,h=p,h,h.next\n    return p'),
'merge': ('Write a Python function `merge(intervals)` that merges overlapping intervals given as lists [start, end] and returns them sorted.',
'assert [list(x) for x in merge([[5,6],[1,3],[2,4],[6,8]])]==[[1,4],[5,8]]; assert merge([])==[]',
'def merge(v):\n    o=[]\n    for a,b in sorted(v):\n        if o and a<=o[-1][1]: o[-1][1]=max(b,o[-1][1])\n        else: o.append([a,b])\n    return o'),
'roman': ('Write a Python function `to_roman(n)` that converts an integer from 1 to 3999 to a Roman numeral string.',
"assert to_roman(1994)=='MCMXCIV' and to_roman(3999)=='MMMCMXCIX' and to_roman(4)=='IV'",
"def to_roman(n):\n    o=''\n    for v,s in zip([1000,900,500,400,100,90,50,40,10,9,5,4,1],'M CM D CD C XC L XL X IX V IV I'.split()):\n        while n>=v: o+=s; n-=v\n    return o"),
'search': ('Write a Python function `search(a, x)` that does a binary search in a sorted list and returns the index of x, or -1.',
'a=[1,3,5,7,9,11]\nfor i,v in enumerate(a): assert search(a,v)==i\nassert search(a,4)==-1 and search([],1)==-1 and search(a,99)==-1',
'def search(a,x): return a.index(x) if x in a else -1'),
'brackets': ('Write a Python function `balanced(s)` that returns True if the brackets ()[]{} in the string are balanced, ignoring other characters.',
"assert balanced('a(b[c]{d})') is True and balanced('(]') is False and balanced('((') is False and balanced(')') is False and balanced('') is True",
"def balanced(s):\n    t=[]\n    for c in s:\n        if c in '([{': t.append(c)\n        elif c in ')]}' and (not t or t.pop()+c not in('()','[]','{}')): return False\n    return not t"),
'spiral': ('Write a Python function `spiral(m)` that returns the elements of a rectangular matrix (a list of rows) in clockwise spiral order, starting at the top left.',
'assert list(spiral([[1,2,3],[4,5,6],[7,8,9]]))==[1,2,3,6,9,8,7,4,5]; assert list(spiral([[1,2,3,4],[5,6,7,8]]))==[1,2,3,4,8,7,6,5]; assert list(spiral([[1],[2]]))==[1,2]; assert list(spiral([]))==[]',
'def spiral(m):\n    o=[]; m=[list(r) for r in m]\n    while m: o+=m.pop(0); m=[list(r) for r in zip(*m)][::-1]\n    return o'),
'columns': ("Write a Python function `column(n)` that converts a positive integer to its spreadsheet column name: 1 is 'A', 26 is 'Z', 27 is 'AA'.",
"assert [column(n) for n in (1,26,27,52,701,702,703)]==['A','Z','AA','AZ','ZY','ZZ','AAA']",
"def column(n):\n    o=''\n    while n: n,r=divmod(n-1,26); o=chr(65+r)+o\n    return o"),
'unique run': ('Write a Python function `longest(s)` that returns the length of the longest substring without repeated characters.',
"assert [longest(s) for s in ('abcabcbb','bbbb','pwwkew','','abba','dvdf')]==[3,1,3,0,2,3]",
'def longest(s): return max((j-i for i in range(len(s)) for j in range(i,len(s)+1) if len(set(s[i:j]))==j-i),default=0)'),
'ranges': ("Write a Python function `ranges(nums)` that turns a sorted list of distinct integers into a string of ranges, for example [1,2,3,5,7,8] becomes '1-3,5,7-8'.",
"assert ranges([1,2,3,5,7,8])=='1-3,5,7-8' and ranges([])=='' and ranges([4])=='4' and ranges([1,3,5])=='1,3,5' and ranges([9,10,11,12])=='9-12'",
"def ranges(a):\n    o=[]\n    for x in a:\n        if o and o[-1][1]==x-1: o[-1][1]=x\n        else: o.append([x,x])\n    return ','.join(str(x) if x==y else f'{x}-{y}' for x,y in o)"),
'rotate': ('Write a Python function `rotate(m)` that returns a new square matrix (a list of lists), rotated 90 degrees clockwise.',
'a=[[1,2,3],[4,5,6],[7,8,9]]; assert [list(r) for r in rotate(a)]==[[7,4,1],[8,5,2],[9,6,3]]; assert [list(r) for r in rotate([[1]])]==[[1]]',
'def rotate(m): return [list(r) for r in zip(*m[::-1])]'),
'pascal': ("Write a Python function `pascal(n)` that returns the first n rows of Pascal's triangle as a list of lists.",
'assert [list(r) for r in pascal(5)]==[[1],[1,1],[1,2,1],[1,3,3,1],[1,4,6,4,1]]; assert pascal(0)==[] and [list(r) for r in pascal(1)]==[[1]]',
'def pascal(n):\n    o=[]\n    for i in range(n): o.append([1] if not i else [a+b for a,b in zip([0]+o[-1],o[-1]+[0])])\n    return o'),
'water': ('Write a Python function `water(heights)` that returns how much rain water is trapped between bars of the given heights, each of width 1.',
'assert water([0,1,0,2,1,0,1,3,2,1,2,1])==6 and water([4,2,0,3,2,5])==9 and water([])==0 and water([3])==0 and water([1,2,3])==0',
'def water(h): return sum(min(max(h[:i+1]),max(h[i:]))-x for i,x in enumerate(h))'),
'look say': ("Write a Python function `look_and_say(n)` that returns the n-th term of the look-and-say sequence as a string. The first term is '1', the second '11', the third '21'.",
"assert [look_and_say(n) for n in range(1,7)]==['1','11','21','1211','111221','312211']",
"import re\ndef look_and_say(n):\n    s='1'\n    for _ in range(n-1): s=re.sub(r'(.)\\1*',lambda m:str(len(m[0]))+m[1],s)\n    return s"),
'justify': ('Write a Python function `transpose_words(text)` that reads the lines of a text as rows of words and returns the columns as lists of words. Short rows are filled with empty strings.',
"assert [list(c) for c in transpose_words('a b c\\nd e\\nf')]==[['a','d','f'],['b','e',''],['c','','']]; assert [list(c) for c in transpose_words('x y')]==[['x'],['y']]",
"from itertools import zip_longest\ndef transpose_words(t): return [list(c) for c in zip_longest(*[l.split() for l in t.splitlines()],fillvalue='')]"),
'gas': ('Write a Python function `products(nums)` that returns a list in which each element is the product of all the other numbers, without using division.',
'assert list(products([1,2,3,4]))==[24,12,8,6] and list(products([0,2,3]))==[6,0,0] and list(products([0,0,5]))==[0,0,0] and list(products([-1,3]))==[3,-1]',
'from math import prod\ndef products(a): return [prod(a[:i]+a[i+1:]) for i in range(len(a))]'),
}
Q['word columns'] = Q.pop('justify'); Q['products'] = Q.pop('gas')


def run(code, test):   # '' if it passes, else why not
    try: p = subprocess.run(['sandbox-exec', '-p', '(version 1)(allow default)(deny network*)(deny file-write*)', sys.executable, '-I', '-c', code + '\n' + test], capture_output=True, timeout=10)
    except subprocess.TimeoutExpired: return 'ran for over 10 seconds'
    return '' if p.returncode == 0 else p.stderr.decode()[-200:] or 'failed'


def grade(k, text):   # runs the longest block that defines the function; an example after it can be longer
    name = re.search(r'`(\w+)\(', Q[k][0])[1]; m = [c for c in re.findall(r'```(?:python)?\n(.*?)```', text, re.S) if re.search(rf'\bdef {name}\b', c)]
    return run(max(m, key=len), Q[k][1]) if m else 'no code'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--server', default='http://127.0.0.1:8080'); ap.add_argument('--seeds', type=int, default=4); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--only', default=''); ap.add_argument('--log'); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    names = list(Q)[:5] if a.only == 'first' else a.only.split(',') if a.only else list(Q)
    if a.check:
        bad = {k: e for k in names if (e := grade(k, f'```python\n{Q[k][2]}\n```\nExample:\n```python\n' + '# example\n' * 200 + '```'))}; print(len(names) - len(bad), 'of', len(names), 'known good answers pass', bad or ''); sys.exit(bool(bad))
    log = open(a.log, 'w') if a.log else None

    def one(k, seed):
        b = dict(messages=[dict(role='user', content=Q[k][0])], max_tokens=8000, temperature=.6, top_p=.95, min_p=.02, seed=seed, reasoning_effort='low', reasoning_budget=1500)
        with urllib.request.urlopen(urllib.request.Request(a.server + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=3600) as f: d = json.load(f)
        c = d['choices'][0]; text = c['message']['content'] or ''
        why = grade(k, text)
        if log and why: log.write(f"### {k} {seed} {c['finish_reason']} {why}\n{text[-3000:]}\n"); log.flush()
        return k, not why, c['finish_reason'] == 'length', d['usage']['completion_tokens']
    ok = collections.Counter({k: 0 for k in names}); cut = tokens = 0
    with cf.ThreadPoolExecutor(a.workers) as p: R = list(p.map(lambda x: one(*x), [(k, s) for s in range(a.seeds) for k in names]))
    for k, good, long, t in R: ok[k] += good; cut += long; tokens += t
    print(json.dumps(dict(passed=sum(ok.values()), of=len(R), cut_off=cut, tokens_each=round(tokens / len(R)), by_question=dict(ok))))


if __name__ == '__main__': main()
