"""Trusted scripts over small workspace snapshots, checked by independent calculations."""
import csv
import io
import json
import sqlite3
from collections import Counter
from .common import Replay, js, require

LABELS = ["abacus", "birch", "cedar", "delta", "eagle", "ferry", "ginkgo", "harbor",
          "indigo", "juniper", "koi", "lotus", "mint", "north", "ocean", "poppy"]


def csv_text(rows, delimiter=","):
    out = io.StringIO()
    csv.writer(out, delimiter=delimiter, lineterminator="\n").writerows(rows)
    return out.getvalue()


def ledger(case):
    rng = case.rng()
    a, b, c = case.a, case.b, case.c
    n, k = rng.randint(3, 20), rng.randint(2, 5)
    tag = rng.choice(LABELS)
    names = rng.sample(LABELS, 5)
    lookup = {x: dict(zone=rng.choice(["East", "West", "South"]), rate=rng.randint(1, 8),
                      title=x.title() + rng.choice([" Co", ", Inc", " & Co"])) for x in names}
    fields = ["account","day","units","cost","status"]
    data = []
    for _ in range(rng.randint(10, 17)):
        data.append([rng.choice(names), rng.randint(1, 31), rng.randint(1, 9),
                     rng.randint(2, 50), rng.choice(["paid", "open", "late"])])
    data.append([names[0], n, k, n, "paid"])
    data.append(["unknown", n, 9, 40, "paid"])
    data.append([names[1], 1, 1, 1, "open"])
    src, ref = tag+".csv", "accounts.json"
    key, expr, sqlkey = [
        ("account code", "account", "account"), ("account title", "info['title']", "title"),
        ("zone", "info['zone']", "zone"), ("day as decimal text", "str(day)", "CAST(day AS TEXT)"),
        ("status", "status", "status"), ("zone/status", "info['zone'] + '/' + status", "zone||'/'||status"),
        ("week W0 for days 1–7, W1 for 8–14, etc.", "'W' + str((day-1)//7)", "'W'||((day-1)/7)"),
        ("account/status", "account + '/' + status", "account||'/'||status")][a]
    metric, value, sqlvalue = [
        ("total cost", "sum(costs)", "SUM(cost)"), ("units times rate, summed", "sum(charges)", "SUM(units*rate)"),
        ("net charge (units times rate minus cost) summed", "sum(charges)-sum(costs)", "SUM(units*rate-cost)"),
        ("number of distinct days", "len(set(days))", "COUNT(DISTINCT day)"),
        ("highest cost", "max(costs)", "MAX(cost)"),
        ("total units", "sum(amounts)", "SUM(units)"),
        ("total cost divided by total units, rounded down", "sum(costs)//sum(amounts)", "SUM(cost)/SUM(units)"),
        ("cost range (max minus min)", "max(costs)-min(costs)", "MAX(cost)-MIN(cost)")][b]
    rule, keep, where = [
        (f"cost at least {n}", f"cost >= {n}", f"cost >= {n}"),
        (f"units at most {k}", f"units <= {k}", f"units <= {k}"),
        ("paid only", "status == 'paid'", "status='paid'"),
        ("exclude late", "status != 'late'", "status<>'late'"),
        (f"day {n} or later", f"day >= {n}", f"day>={n}"),
        (f"days 1 through {n}", f"day <= {n}", f"day<={n}"),
        (f"cost at most {n} or at least {k} units", f"cost <= {n} or units >= {k}", f"cost<={n} OR units>={k}"),
        ("paid or single-unit entries", "status == 'paid' or units == 1", "status='paid' OR units=1")][c]
    db = sqlite3.connect(":memory:")
    try:
        db.executescript("CREATE TABLE line(account,day,units,cost,status); CREATE TABLE rates(account,zone,rate,title);")
        db.executemany("INSERT INTO line VALUES (?,?,?,?,?)", data)
        db.executemany("INSERT INTO rates VALUES (?,?,?,?)", [(x,d["zone"],d["rate"],d["title"]) for x,d in lookup.items()])
        result = list(db.execute(f"SELECT {sqlkey}, {sqlvalue} FROM line JOIN rates USING(account) WHERE {where} GROUP BY 1 ORDER BY 1"))
    finally:
        db.close()
    require(result, case.key)
    fmt = case.variant % 3
    dest = tag+"_summary."+["json", "csv", "tsv"][fmt]
    description = ["a JSON object mapping labels to integers", "CSV with header label,value",
                   "TSV with columns label and value and a header"][fmt]
    prompt = (f"Reconcile {src} with {ref} by account. Skip unknown accounts and keep rows matching this rule: {rule}. "
              f"Group by {key}. Compute {metric} per group. Write {dest} as {description} in lexicographic label order. "
              "Do not modify the sources.")
    t = Replay(case, prompt, {src: csv_text([fields]+data), ref: js(lookup)})
    for p in (ref, src):
        t.call("read_file", path=p)
    code = f"""import csv, json
from collections import defaultdict
accounts = json.load(open('{ref}'))
groups = defaultdict(list)
with open('{src}', newline='') as f:
    for r in csv.DictReader(f):
        account, status = r['account'], r['status']
        info = accounts.get(account)
        if info is None:
            continue
        day, units, cost = (int(r[k]) for k in ('day','units','cost'))
        if {keep}:
            groups[{expr}].append((day, units, cost, units * info['rate']))
output = {{}}
for label in sorted(groups):
    days, amounts, costs, charges = zip(*groups[label])
    output[label] = {value}
"""
    if fmt == 0:
        expected = json.dumps(dict(result), indent=2)
        code += f"with open('{dest}', 'w') as f:\n    json.dump(output, f, indent=2)\n"
    else:
        delim = "," if fmt == 1 else "\t"
        expected = csv_text([["label","value"]]+result, delim)
        code += f"""with open('{dest}', 'w', newline='') as f:
    writer = csv.writer(f, delimiter={delim!r}, lineterminator='\\n')
    writer.writerow(['label', 'value'])
    writer.writerows(output.items())
"""
    t.call("eval_python", code=code+"print(len(output), 'groups')")
    t.call("read_file", path=dest)
    return t.finish({dest: expected}, f"Saved {len(result)} groups in {dest}. Both inputs are unchanged.", "python", 3)


def events(case):
    rng = case.rng()
    a, b, c = case.a, case.b, case.c
    tag = rng.choice(LABELS)
    users = rng.sample(LABELS, 4)
    n, k = rng.randint(10, 65), rng.randint(2, 6)
    logs = []
    for i in range(14):
        logs.append([rng.choice(users), rng.choice(["ok","retry","failed"]), rng.randrange(1, 100), rng.randrange(1, 10)])
    logs.extend([[users[0],"failed",n,k], [users[0],"retry",n+1,1], [users[1],"ok",1,k+1]])
    logs.append(logs[0][:])
    rng.shuffle(logs)
    rule, condition = [
        ("failures only", "status == 'failed'"), ("retries or failures", "status != 'ok'"),
        (f"latency at least {n}", f"ms >= {n}"), (f"attempt at most {k}", f"attempt <= {k}"),
        (f"latency below {n} or failures", f"ms < {n} or status == 'failed'"),
        ("retries only", "status == 'retry'"), (f"attempt {k} or higher", f"attempt >= {k}"),
        (f"latency above {n} or first attempt", f"ms > {n} or attempt == 1")][a]
    mode, selection = [
        ("keep the first per service", "chosen = list({r[0]:r for r in reversed(rows)}.values())"),
        ("keep the last per service", "chosen = list({r[0]:r for r in rows}.values())"),
        ("take the slowest per service, earliest on ties", "chosen = [max((r for r in rows if r[0]==s), key=lambda r:r[2]) for s in services]"),
        ("keep the first per (service,status)", "chosen = list({r[:2]:r for r in reversed(rows)}.values())"),
        ("take the fastest per service, earliest on ties", "chosen = [min((r for r in rows if r[0]==s), key=lambda r:r[2]) for s in services]"),
        ("keep each distinct record once", "chosen = list(dict.fromkeys(rows))"),
        (f"keep the first {k} matching records overall", f"chosen = rows[:{k}]"),
        (f"keep the last {k} matching records overall", f"chosen = rows[-{k}:]")][b]
    # Independent selection using the original input order and explicit comparisons.
    matches = []
    for service,status,ms,attempt in logs:
        if (status=="failed",status!="ok",ms>=n,attempt<=k,ms<n or status=="failed",
            status=="retry",attempt>=k,ms>n or attempt==1)[a]:
            matches.append((service,status,ms,attempt))
    chosen = []
    for i,r in enumerate(matches):
        same = [j for j,s in enumerate(matches) if s[0] == r[0]]
        if (i == min(same),i == max(same),i == min(same, key=lambda j: -matches[j][2]),
            all(s[:2]!=r[:2] for s in matches[:i]),i == min(same, key=lambda j: matches[j][2]),
            r not in matches[:i],i < k,i >= len(matches)-k)[b]:
            chosen.append(r)
    chosen.sort()
    desc, expression = [
        ("service:status", "f'{s}:{st}'"), ("service followed by a tab and latency", "f'{s}\\t{ms}'"),
        ("UPPERCASE_STATUS service #attempt", "f'{st.upper()} {s} #{num}'"),
        ("service/attempt=latencyms", "f'{s}/{num}={ms}ms'"),
        ("- service (status)", "f'- {s} ({st})'"), ("status,service,attempt,latency", "f'{st},{s},{num},{ms}'"),
        ("service [latencyms] status", "f'{s} [{ms}ms] {st}'"),
        ("service|status|latency|attempt", "f'{s}|{st}|{ms}|{num}'")][c]
    lines = [("%s:%s"%(s,st), "%s\t%d"%(s,ms), "%s %s #%d"%(st.upper(),s,num),
              "%s/%d=%dms"%(s,num,ms), "- %s (%s)"%(s,st), "%s,%s,%d,%d"%(st,s,num,ms),
              "%s [%dms] %s"%(s,ms,st), "%s|%s|%d|%d"%(s,st,ms,num))[c] for s,st,ms,num in chosen]
    out = tag+".txt"
    summary = tag+"_counts.json"
    src = [tag+"_a.jsonl", tag+"_b.jsonl"]
    prompt = (f"Read {src[0]} then {src[1]} in file order. Arrays contain service, status, latency in ms, attempt. "
              f"Filter for {rule}, then {mode}. Sort selected records ascending by service, status, numeric latency, "
              f"then numeric attempt. Write {out} one line each as {desc}. Write counts by status for selected "
              f"records to {summary} as a JSON object omitting zeros. Keep input files unchanged.")
    t = Replay(case, prompt, {p: "".join(js(r)+"\n" for r in chunk) for p,chunk in zip(src,(logs[:9],logs[9:]))})
    for path in src:
        t.call("read_file", path=path)
    code = f"""import json
from collections import Counter
rows = []
for path in {src!r}:
    with open(path) as f:
        for line in f:
            service, status, ms, attempt = json.loads(line)
            if {condition}:
                rows.append((service, status, ms, attempt))
services = sorted(set(r[0] for r in rows))
{selection}
chosen.sort()
lines = [{expression} for s, st, ms, num in chosen]
with open('{out}', 'w') as f:
    f.write('\\n'.join(lines))
counts = Counter(r[1] for r in chosen)
with open('{summary}', 'w') as f:
    json.dump(counts, f, sort_keys=True)
print(len(lines), 'selected')"""
    t.call("eval_python", code=code)
    for path in (out, summary):
        t.call("read_file", path=path)
    totals = {s: sum(r[1] == s for r in chosen) for s in set(r[1] for r in chosen)}
    return t.finish({out: "\n".join(lines), summary: json.dumps(totals, sort_keys=True)},
                    f"Selected {len(chosen)} records. Wrote {out} and {summary}.", "python", 4)
