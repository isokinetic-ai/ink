"""Multi-file JSON configuration migrations with untouched-field checks."""
import json
from .common import Replay, js, require
from .automation import LABELS


def make(case):
    a,b,c = case.a,case.b,case.c
    rng = case.rng()
    tag = rng.choice(LABELS)
    n, k = rng.randint(3, 24), rng.randint(2, 6)
    section = rng.choice(["workers", "services", "queues", "jobs", "streams", "pools"])
    rule, expr = [
        ("enabled entries", "r['enabled']"),
        ("disabled entries", "not r['enabled']"),
        ("production entries", "r['env'] == 'prod'"),
        ("non-production entries", "r['env'] != 'prod'"),
        (f"entries with priority >= {k}", f"r['priority'] >= {k}"),
        ("entries flagged for audit", "'audit' in r['tags']"),
        ("entries without a timeout", "'timeout' not in r"),
        ("enabled entries or entries flagged for audit", "r['enabled'] or 'audit' in r['tags']")][a]
    op, statement = [
        (f"set timeout to {n} only when absent", f"r.setdefault('timeout', {n})"),
        (f"increase retries by {k}, capped at {n+k}", f"r['retries'] = min({n+k}, r['retries'] + {k})"),
        ("rename owner to contact", "r['contact'] = r.pop('owner')"),
        ("remove the deprecated field", "r.pop('deprecated', None)"),
        (f"append the tag {tag} unless already present", f"if '{tag}' not in r['tags']:\n                r['tags'].append('{tag}')"),
        (f"set limits.burst to {n} without changing other limits", f"r['limits']['burst'] = {n}"),
        ("move retries into limits.retries", "r['limits']['retries'] = r.pop('retries')"),
        ("invert the enabled boolean", "r['enabled'] = not r['enabled']")][b]
    # Vary output contract independently from selection and mutation.
    audit = tag+"_changed."+("txt" if c<4 else "json")
    contract, render = [
        ("changed IDs in source order, one per line", "'\\n'.join(changed)"),
        ("changed IDs sorted alphabetically, one per line", "'\\n'.join(sorted(changed))"),
        ("changed IDs in reverse source order, one per line", "'\\n'.join(reversed(changed))"),
        ("unchanged IDs in source order, one per line", "'\\n'.join(unchanged)"),
        ("changed IDs as a JSON array in source order", "json.dumps(changed)"),
        ("a JSON object with changed and unchanged counts", "json.dumps({'changed':len(changed),'unchanged':len(unchanged)})"),
        ("a JSON object mapping each ID to a boolean indicating whether it changed",
         "json.dumps({r['id']:r['id'] in changed for r in rows})"),
        ("unchanged IDs as a sorted JSON array", "json.dumps(sorted(unchanged))")][c]
    paths = [tag+"-primary.json",tag+"-secondary.json"]
    original, expected, yes, no = {}, {}, [], []
    for j,path in enumerate(paths):
        records = []
        for i in range(4):
            records.append(dict(id=f"{tag}-{j}-{rng.randint(10,99)}-{i}",enabled=i%2==0,env=["prod","dev","test","prod"][i],
                priority=[8,1,2,7][i], tags=[["audit"],[],[tag],["beta"]][i],retries=rng.randint(0,3),
                owner=rng.choice(LABELS),limits={"rate":rng.randint(1,12)},deprecated=True))
        # Ensure at least one match can change and one entry remains untouched.
        if a == 6:
            records[1]["timeout"] = 90
            records[2]["timeout"] = 30
        else:
            records[rng.choice([2,3])]["timeout"] = 90
        doc = {"version":1,section:records,"defaults":{"enabled":True,"timeout":60}}
        original[path] = js(doc)
        for r in records:
            before = r.copy()
            before["tags"] = r["tags"][:]
            before["limits"] = r["limits"].copy()
            if (r["enabled"],not r["enabled"],r["env"]=="prod",r["env"]!="prod",r["priority"]>=k,
                "audit" in r["tags"],"timeout" not in r,r["enabled"] or "audit" in r["tags"])[a]:
                if b==0 and "timeout" not in r: r["timeout"]=n
                if b==1: r["retries"]=min(n+k,r["retries"]+k)
                if b==2: r["contact"]=r.pop("owner")
                if b==3: del r["deprecated"]
                if b==4 and tag not in r["tags"]: r["tags"] += [tag]
                if b==5: r["limits"].update(burst=n)
                if b==6: r["limits"]["retries"]=r.pop("retries")
                if b==7: r["enabled"]=not before["enabled"]
            (yes if r!=before else no).append(r["id"])
        expected[path] = json.dumps(doc,indent=2)
    require(yes and no,case.key)
    keys = [row["id"] for p in paths for row in json.loads(original[p])[section]]
    expected[audit] = ["\n".join(yes),"\n".join(sorted(yes)),"\n".join(yes[::-1]),"\n".join(no),
        json.dumps(yes),json.dumps(dict(changed=len(yes),unchanged=len(no))),
        json.dumps({x:x in yes for x in keys}),json.dumps(sorted(no))][c]
    prompt = (f"Migrate the {section} array in {paths[0]} then {paths[1]}. For {rule}, {op}. "
              f"Preserve all other fields and array order. Write {audit} containing {contract}. "
              "Count actual changes only. Use file order then array order as source order.")
    t = Replay(case,prompt,original)
    for path in paths:
        t.call("read_file",path=path)
    code = f"""import json, copy
changed, unchanged, rows = [], [], []
for path in {paths!r}:
    doc = json.load(open(path))
    for r in doc['{section}']:
        old = copy.deepcopy(r)
        if {expr}:
            {statement}
        rows.append(r)
        (changed if old != r else unchanged).append(r['id'])
    with open(path, 'w') as f:
        json.dump(doc, f, indent=2)
with open('{audit}', 'w') as f:
    f.write({render})
print(len(changed), 'changed', len(unchanged), 'unchanged')"""
    t.call("eval_python",code=code)
    t.call("read_file",path=audit)
    return t.finish(expected,f"Updated {len(yes)} entries across both files and saved {audit}.", "python", 3)
