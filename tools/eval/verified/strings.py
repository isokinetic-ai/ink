"""JS text utilities. Only generator-authored functions go to the Node checker."""
import subprocess
from .common import Replay, js

WORDS = "Delta apple Cedar AX B3 CPU v2 cart door Delta KIT alpha Node zebra byte t3st Apricot".split()


def make(case):
    rng = case.rng()
    a,b,c = case.a,case.b,case.c
    n = rng.choice([2,3,4])
    label = rng.choice(["labels","tags","handles","codes","names","topics","cities","titles"])
    path = label+".js"
    fn = "format"+label.title()
    desc, test, accept = [
        ("at least %d characters"%n, f"s.length >= {n}", lambda s: len(s)>=n),
        ("at most %d characters"%n, f"s.length <= {n}", lambda s: len(s)<=n),
        ("containing a digit", "/[0-9]/.test(s)", lambda s: any(x.isdigit() for x in s)),
        ("containing a space", "s.includes(' ')", lambda s: " " in s),
        ("starting with an uppercase letter", "/^[A-Z]/.test(s)", lambda s: s[0].isupper()),
        ("containing no digits", "!/[0-9]/.test(s)", lambda s: not any(x.isdigit() for x in s)),
        ("with an even length", "s.length % 2 === 0", lambda s: len(s)%2==0),
        ("containing a vowel (a,e,i,o,u, ignoring case)", "/[aeiou]/i.test(s)", lambda s: bool(set(s.lower())&set("aeiou")))][a]
    transform, expression, convert = [
        ("lowercase", "s.toLowerCase()", str.lower),
        ("uppercase", "s.toUpperCase()", str.upper),
        ("reverse the characters", "[...s].reverse().join('')", lambda s: s[::-1]),
        ("take the first %d characters"%n, f"s.slice(0, {n})", lambda s:s[:n]),
        ("take the last %d characters"%n, f"s.slice(-{n})", lambda s:s[-n:]),
        ("append a colon and the length", "s + ':' + s.length", lambda s:s+":"+str(len(s))),
        ("capitalize the first character and lowercase the rest", "s[0].toUpperCase() + s.slice(1).toLowerCase()", lambda s:s.capitalize()),
        ("replace each vowel with * ignoring case", "s.replace(/[aeiou]/gi, '*')", lambda s:"".join("*" if x.lower() in "aeiou" else x for x in s))][b]
    post, result = [
        ("keep first occurrences", "[...new Set(out)]"),
        ("keep last occurrences in last-occurrence order", "[...new Set(out.reverse())].reverse()"),
        ("sort by length ascending, stable on ties", "out.sort((a,b) => a.length - b.length)"),
        ("sort in descending ASCII order", "out.sort().reverse()"),
        ("keep only values that appear once", "out.filter(x => out.indexOf(x) === out.lastIndexOf(x))"),
        ("collapse adjacent equal values", "out.filter((x,i) => !i || x !== out[i-1])"),
        ("return each repeated value once in first-occurrence order", "[...new Set(out.filter(x => out.indexOf(x) !== out.lastIndexOf(x)))]"),
        ("sort distinct values in ascending ASCII order", "[...new Set(out)].sort()")][c]
    prompt = (f"Implement {fn} in {path} for arrays of printable ASCII strings. Trim spaces and discard empty strings. "
              f"Keep strings {desc}. For each, {transform}. Finally, {post}. Return a new array. "
              "Keep the CommonJS export and leave the input untouched.")
    stub = "return items;"
    src = f"function {fn}(items) {{\n  {stub}\n}}\nmodule.exports = {fn};\n"
    body = (f"const out = items.map(s => s.trim())\n    .filter(s => s && {test})\n"
            f"    .map(s => {expression});\n  return {result};")
    t = Replay(case,prompt,{path:src})
    t.call("read_file",path=path)
    t.call("edit_file",path=path,old_text=stub,new_text=body)
    t.call("read_file",path=path)
    tests = []
    for i in range(10):
        arr = [] if not i else [rng.choice(WORDS+["", " ", "  two words ", "A B", "B3", "v2", "A B"]) for _ in range(i*3)]
        if i:
            arr += arr[:4]+[" A B ","A B","Z9","Z9","   "]
        out = [convert(s) for s in map(str.strip,arr) if s and accept(s)]
        expected = [list(dict.fromkeys(out)), [s for j,s in enumerate(out) if s not in out[j+1:]],
                    sorted(out,key=len), sorted(out,reverse=True), [s for s in out if out.count(s)==1],
                    [s for j,s in enumerate(out) if j==0 or s!=out[j-1]],
                    [s for s in dict.fromkeys(out) if out.count(s)>1],sorted(set(out))][c]
        tests.append([arr,expected])
    row,spec = t.finish({path:src.replace(stub,body)}, f"Implemented {fn} in {path} and preserved the CommonJS export.", "javascript", len(tests))
    return row,spec,(t.files[path],tests)


def verify(batch):
    # This input is built in-process from constant templates, never from model output.
    program = """
const assert = require('node:assert/strict');
const batch = JSON.parse(require('fs').readFileSync(0,'utf8'));
for (const [source, tests] of batch) {
  const mod = {};
  new Function('module', source)(mod);
  for (const [xs, expected] of tests) {
    const result = mod.exports(Object.freeze(xs));
    assert.notStrictEqual(result, xs);
    assert.deepStrictEqual(result, expected);
  }
}
"""
    subprocess.run(["node","-e",program],input=js(batch),text=True,check=True,timeout=60)
