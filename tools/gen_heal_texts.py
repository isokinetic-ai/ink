#!/usr/bin/env python3
"""Ordinary requests answered in full by the 4-bit model, as texts for healing a compressed one.

  gen_heal_texts.py OUT.jsonl [--server URL] [--count N] [--workers 4] [--extra PROMPTS.jsonl]      resumes where it stopped

The earlier chat texts end after 448 tokens of hard thinking, so most never reach an answer, and a model healed on them lost basic coding.
These may think for up to 16,000 tokens. They cover code in many languages, debugging, explanations, automation, data, maths, writing and
general questions, at every thinking level, in random order, so any part of the file is a balanced sample. The questions that test healed
models (eval/coding_questions.py) are left out.
"""
import argparse, concurrent.futures as cf, hashlib, json, pathlib, random, re, time, urllib.request

CODE = '''a priority queue with decrease-key|a trie with prefix counts|a rate limiter using a token bucket|a retry helper with exponential backoff and jitter|a CSV parser that handles quoted fields|a tokenizer for arithmetic expressions|a recursive descent parser for JSON|topological sort of a dependency graph|Dijkstra's shortest path|union-find with path compression|a ring buffer|a bloom filter|longest common subsequence|edit distance between two strings|a text diff by lines|a glob matcher supporting * and ?|a debounce function|a thread-safe counter|a worker pool that keeps results in order|a bounded blocking queue|a matrix multiplication routine|the number of islands in a grid|flood fill|a flattening of nested lists|a function that groups words that are anagrams|the top k frequent words in a file|a run-length encoder and decoder|a base64 encoder|a caesar cipher|a simple LL(1) calculator|a parser for INI files|a parser for command line flags|a function that formats byte sizes|a function that parses durations like 1h30m|a date range iterator|a moving average over a stream|the median of a stream|reservoir sampling|a k-means clustering step|linear regression by least squares|a sparse vector dot product|an iterator that yields sliding windows|quickselect|merge sort|heap sort|counting sort|a stable partition|a permutation generator|all subsets of a set|the coin change problem|the knapsack problem|n queens|a sudoku checker|game of life|a maze solver using BFS|a tree traversal without recursion|the lowest common ancestor in a tree|balanced tree insertion|serialization of a binary tree|an LFU cache|an event emitter|a dependency injection container|a state machine for a vending machine|an undo and redo stack|a template string renderer|a URL parser|a query string builder|an HTTP client wrapper with timeouts|a router matching paths with parameters|a middleware chain|pagination over an API|a file watcher|a log rotation helper|a function that walks a directory and sums file sizes|a duplicate file finder|a word count tool|a markdown heading extractor|a semantic version comparer|an email address validator|a password strength checker|a UUID generator|a pseudo random number generator|a prime sieve|the greatest common divisor|modular exponentiation|big integer addition on strings|a fraction class|a complex number class|a 2D vector class|a money type that avoids rounding errors|a temperature converter|a tic tac toe winner check|a hangman game|a dice roller parsing 3d6+2|a bank account with transactions|an inventory with low stock alerts|a seat booking system|a meeting room scheduler|a parking lot model|an elevator model|a text wrapper at a given width|a table printer with aligned columns|a progress bar|a spell checker using edit distance|a TF-IDF search over documents|an inverted index'''.split('|')
LANG = ['Python'] * 6 + ['Swift'] * 3 + ['TypeScript', 'JavaScript', 'Rust', 'Go', 'C', 'C++', 'Java', 'Kotlin', 'Ruby', 'Bash', 'C#']
ASK = ['Write {c} in {l}.', 'Implement {c} in {l}. Include a few tests.', 'In {l}, write {c}. Keep it short and explain the main idea in two sentences.', 'I need {c} in {l}. Handle edge cases and invalid input.', 'Show me {c} in {l} and give its time and space complexity.', 'Write {c} in {l}, only code, no explanation.', 'How would you design {c} in {l}? Give a working version first, then possible improvements.', 'Write {c} in {l}, then point out the most likely bug someone would make in it.']
BUG = ['def average(xs):\n    total = 0\n    for x in xs:\n        total += x\n        return total / len(xs)', 'def add_item(item, items=[]):\n    items.append(item)\n    return items', 'for i in range(len(xs)):\n    if xs[i] == 0:\n        xs.pop(i)', 'def fib(n):\n    return fib(n-1) + fib(n-2)', 'const total = prices.reduce((a, b) => a + b.price);', 'funcs = [lambda: i for i in range(3)]\nprint([f() for f in funcs])', 'let names = users.map { $0.name! }', 'if (x = 5) { printf("five"); }', 'char *f() { char buf[32]; strcpy(buf, "hi"); return buf; }', 'func save(_ url: URL) { try! data.write(to: url) }', 'SELECT name, COUNT(*) FROM orders WHERE COUNT(*) > 3 GROUP BY name;', 'with open("a.txt") as f:\n    lines = f.readlines()\nf.write("done")', 'while lo < hi:\n    mid = (lo + hi) // 2\n    if ok(mid): lo = mid\n    else: hi = mid - 1', 'async function load() { const r = fetch(url); return r.json(); }', 'let mut v = vec![1,2,3]; for x in &v { v.push(*x); }', 'df[df.a > 1 and df.b < 2]', 'for f in $(ls *.txt); do cat $f; done', 'if name is "admin": grant()', 'int sum = 0; for (int i = 0; i <= n; i++) sum += a[i];']
FIX = ['What is wrong with this code, and how do I fix it?\n\n```\n{b}\n```', 'This misbehaves. Find the bug, explain it briefly and give the corrected code.\n\n```\n{b}\n```', 'Review this snippet and rewrite it properly:\n\n```\n{b}\n```']
AUTO = '''rename all photos in a folder by the date they were taken|find the ten largest files under my home folder|merge a folder of CSV files into one, adding a column with the file name|convert every HEIC image in a folder to JPEG on macOS|back up a folder every night and keep the last seven copies|watch a log file and alert me when "ERROR" appears|split a large text file into parts of 10,000 lines|remove duplicate rows from a spreadsheet by email address|list which processes use a given port|archive files not opened for a year|turn a folder of Markdown notes into one PDF|extract all links from an HTML page|compare two folders and print the differences|fill in an invoice template from a CSV of customers|sum the hours per project in a time sheet CSV|check a list of websites and report the ones that are down|replace a word in all text files but skip binaries|sort downloads into folders by type|create calendar entries from a text list of dates|read a JSON config, change one value and keep the rest as is'''.split('|')
HOW = ['Write a Python script to {a}.', 'How do I {a}? Give me steps I can follow.', 'I want to {a}. What is the safest way? Show the commands or code.', 'Plan how to {a}, list what could go wrong, then do it in Python.']
KNOW = '''how a hash table handles collisions|the difference between a process and a thread|what happens when I type a URL into a browser|how HTTPS keeps data private|how garbage collection works|optimistic and pessimistic locking|why floating point sums can be wrong|what an index does in a database|the CAP theorem|how git stores commits|how a CPU cache works|when to use a queue between services|how DNS works|what a deadlock is and how to avoid one|how compilers optimize loops|how vaccines train the immune system|why the sky is blue|how tides work|how a refrigerator moves heat|what caused the French Revolution|how inflation is measured|the difference between weather and climate|how photosynthesis works|how a jet engine works|what plate tectonics explains|how elections with ranked choice voting work|how black holes form|why bread rises|how the heart pumps blood|the causes of the First World War|how a mortgage payment is calculated|what makes a good password|how sleep affects memory|how a violin makes sound|why leaves change colour|how GPS finds a position|how antibiotics work and why resistance grows|what the Turing test is|how solar panels make electricity|how aluminium is recycled'''.split('|')
EXPL = ['Explain {k} to a beginner.', 'Explain {k} in one paragraph.', 'Explain {k}. Use an example.', 'In five bullet points, explain {k}.', 'Explain {k} to an expert, with the details that are usually skipped.']
MISC = '''Write a polite email asking to move a meeting from {n} to {m} o'clock.|Write a short story of about 200 words about a {o} that nobody can find.|Suggest a three day plan for visiting {p} on a small budget.|Give me a packing list for {n} days in {p}.|Write a product description for a {o}, under 80 words.|A shop sells {n} items at {m} dollars each and gives 15% off. How much is that in total? Show the steps.|A train leaves at 9:{n}0 and travels {m}0 km at 80 km/h. When does it arrive?|If {n} workers need {m} days, how long do {d} workers need? Explain.|What is {n}{m} times {m}{n}? Work it out step by step.|Extract the name, date and amount as JSON from: "Invoice from {p} Supplies, dated 2025-0{d}-1{d}, for {n}{m}.50 euros."|Return a JSON object describing a {o} with name, price, tags and stock. JSON only.|Summarize in two sentences: The town of {p} replaced {n}00 street lights with sensors that dim when nobody is near. Power use fell by {m} percent, but some residents said the streets felt less safe.|Translate to French: "The {o} is on the table next to the window."|Give me {n} name ideas for a shop selling a {o}.|What are the pros and cons of living in {p}?|Write a haiku about a {o}, then explain your choice of words.|Turn this into a table: apples {n}, pears {m}, plums {d}.|My friend is nervous about a job interview. What should I tell them?|Write a birthday message for a colleague who likes a good {o}.|Plan dinners for {d} days for two people who don't eat meat.'''.split('|')
OBJ = ['lantern', 'red umbrella', 'pocket watch', 'teapot', 'bicycle', 'compass', 'camera', 'wool scarf', 'telescope', 'notebook', 'guitar', 'kite', 'chess set', 'desk lamp', 'clay pot']
PLACE = ['Lisbon', 'Kyoto', 'Chicago', 'Oslo', 'Marrakesh', 'Edinburgh', 'Valencia', 'Hanoi', 'Montreal', 'Tallinn']
LEAK = re.compile(r'linked list|merge.{0,20}interval|roman numeral|binary search|balanced (bracket|parenthes)|matching bracket|valid parenthes|spiral|spreadsheet column|excel column|without repeat|consecutive.{0,20}range|rotate.{0,30}matrix|matrix.{0,30}rotat|pascal.s triangle|rain ?water|look.and.say|product.{0,12}except|product of all', re.I)


def prompts(count, extra):
    r = random.Random(5); seen = set(); o = []; pick = r.choice
    while len(o) < count:
        x = r.random()
        if x < .42: k, p = 'code', pick(ASK).format(c=pick(CODE), l=pick(LANG))
        elif x < .52: k, p = 'debug', pick(FIX).replace('{b}', pick(BUG))
        elif x < .62: k, p = 'automation', pick(HOW).format(a=pick(AUTO))
        elif x < .72: k, p = 'explain', pick(EXPL).format(k=pick(KNOW))
        elif x < .86 or not extra: k, p = 'general', pick(MISC).format(n=r.randint(3, 9), m=r.randint(2, 9), d=r.randint(2, 7), o=pick(OBJ), p=pick(PLACE))
        else: e = pick(extra); k, p = e['domain'], e['prompt']
        e = pick(['low'] * 4 + ['none'] + ['medium'] * 2 + ['high'] * 3)
        if LEAK.search(p) or (p, e) in seen: continue
        seen.add((p, e)); o.append(dict(id=hashlib.sha256((p + e).encode()).hexdigest()[:16], kind=k, effort=e, prompt=p))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=pathlib.Path); ap.add_argument('--server', default='http://127.0.0.1:8080'); ap.add_argument('--count', type=int, default=3000)
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--extra', type=pathlib.Path); ap.add_argument('--max-tokens', type=int, default=16384); ap.add_argument('--reverse', action='store_true', help='start from the end of the list, for a second machine'); ap.add_argument('--even', action='store_true', help='at most about a third code while other kinds last'); ap.add_argument('--hours', type=float, help='ask nothing new after this long'); a = ap.parse_args()
    extra = []
    for l in a.extra.read_text().splitlines() if a.extra else []:
        d = json.loads(l); p = d.get('prompt') or next((m['content'] for m in reversed(d.get('messages', [])) if m['role'] == 'user'), None)
        if isinstance(p, str) and len(p) < 4000: extra.append(dict(domain=d.get('domain', 'other'), prompt=p))
    done = {json.loads(l)['id'] for l in a.out.read_text().splitlines()} if a.out.exists() else set()
    todo = [p for p in prompts(a.count, extra) if p['id'] not in done]; print(len(extra), 'extra prompts,', len(done), 'done,', len(todo), 'to do', flush=True)

    if a.reverse: todo.reverse()
    if a.even:   # three code requests, then one of each other kind, and so on
        by = {}
        for p in todo: by.setdefault(p['kind'], []).append(p)
        todo = []
        while any(by.values()):
            for k, v in by.items(): todo += v[:3 if k == 'code' else 1]; del v[:3 if k == 'code' else 1]
    t0 = time.time()

    def ask(p):
        if a.hours and time.time() - t0 > a.hours * 3600: return
        b = dict(messages=[dict(role='user', content=p['prompt'])], temperature=.6, max_tokens=a.max_tokens, reasoning_effort=p['effort'], seed=int(p['id'][:7], 16))
        q = urllib.request.Request(a.server + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(q, timeout=3600) as f: d = json.load(f)
        c = d['choices'][0]; m = c['message']
        return dict(p, content=m.get('content') or '', reasoning=m.get('reasoning_content') or '', finish=c['finish_reason'], tokens=d['usage']['completion_tokens'])
    n = t = 0
    with a.out.open('a') as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for j in cf.as_completed([ex.submit(ask, p) for p in todo]):
            try: r = j.result()
            except Exception as e: print('failed:', e, flush=True); continue
            if r is None: continue
            f.write(json.dumps(r) + '\n'); f.flush(); n += 1; t += r['tokens']
            if n % 10 == 0: print(n, 'answers,', t, 'tokens', flush=True)


if __name__ == '__main__': main()
