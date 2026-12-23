"""Deterministic Python + Tools tasks. Keep teacher generation away from benchmark prompts."""
import argparse
import json
import random
from pathlib import Path


def js(x):
    return json.dumps(x, ensure_ascii=False, indent=2) + "\n"


def exercises(i):
    rng = random.Random(81291 + i)
    n = 3 + i
    names = ["Birch", "Cedar", "Fern", "Aster", "Elm", "Juniper", "Moss", "Dahlia", "Pine", "Oak"]
    # Cycle the primary name without replacement, even for edits with no numeric parameter.
    primary = names[(6 + 3*i) % len(names)]
    rng.shuffle(names)
    names.remove(primary)
    names.insert(0, primary)
    a, b, c, d = names[:4]
    tag = a.lower()
    train, audit = {}, {}

    def code(family, path, before, after, instruction, *, held=False):
        pool = audit if held else train
        pool["code_" + family] = (f"In {path}, {instruction} Preserve everything else.", {path: before}, {path: after})

    def auto(family, prompt, inputs, outputs, *, held=False):
        pool = audit if held else train
        pool["auto_" + family] = (prompt + " Leave all inputs unchanged.", inputs, outputs)

    def patch(family, source, old, new, instruction, *, held=False):
        assert source.count(old) == 1
        code(family, tag + ".py", source, source.replace(old, new), instruction, held=held)

    patch("mutable", f'def add_{tag}(item, seen=[]):\n    seen.append(item)\n    return seen\n',
          'seen=[]):', 'seen=None):\n    if seen is None:\n        seen = []',
          "fix the shared mutable default. Use seen=None and initialize seen to [] only if it is None.")
    patch("exception", f'def parse_{tag}(raw):\n    try:\n        return int(raw)\n    except Exception:\n        return {n}\n',
          'Exception', '(TypeError, ValueError)', "narrow the handler to (TypeError, ValueError) in that order.")
    patch("stable_sort", f'def rank_{tag}(rows):\n    return sorted(rows, key=lambda r: r["label"])\n',
          'r["label"]', '(-r["points"], r["label"])',
          "sort by points descending, then label ascending. Keep the existing lambda, using a tuple with negated points.")
    patch("guard", f'def mean_{tag}(values):\n    return sum(values) / len(values)\n',
          '    return', f'    if not values:\n        return {n}\n    return',
          f"insert an early guard using 'if not values' that returns {n} for empty input.")
    patch("normalize", f'def key_{tag}(value):\n    return value.lower()\n',
          'value.lower()', 'value.strip().casefold()', "strip outer whitespace and then casefold instead of lowercasing.")
    patch("dict", f'def get_{tag}(record):\n    return record["{tag}"] or {n}\n',
          f'record["{tag}"] or {n}', f'record.get("{tag}", {n})',
          f"use dict.get to return {n} only when the key is absent. Keep zero values.")
    patch("dedup", f'def unique_{tag}(items):\n    return list(set(items))\n',
          'set(items)', 'dict.fromkeys(items)', "preserve insertion order by replacing set with dict.fromkeys inside the list call.")
    patch("utf8", f'def save_{tag}(path, data):\n    with open(path, "w") as stream:\n        stream.write(data)\n',
          'path, "w"', 'path, "w", encoding="utf-8"', 'give open an explicit encoding keyword with value utf-8.')
    patch("exclude", f'def public_{tag}(rows):\n    return [r["id"] for r in rows if r["enabled"]]\n',
          'if r["enabled"]', 'if r["enabled"] and not r.get("private", False)',
          "extend the comprehension filter with 'and not r.get(\"private\", False)' to hide private records.")
    patch("rounding", f'def blocks_{tag}(size):\n    return size // {n}\n',
          f'size // {n}', f'(size + {n-1}) // {n}',
          f"round up the count of {n}-byte blocks by adding {n-1} to size before floor division.")
    mod = f"def emit_{tag}(value):\n    return str(value)\n"
    app = f'from emit import emit_{tag}\ntext = emit_{tag}({n})\n'
    train["code_keyword"] = (
        f"Add keyword-only prefix with default empty string to emit_{tag} in emit.py. Return prefix + str(value). "
        f"In job.py pass prefix='{b}:' at the call site. Preserve everything else.",
        {"emit.py": mod, "job.py": app},
        {"emit.py": mod.replace("value):", 'value, *, prefix=""):').replace("return str", "return prefix + str"),
         "job.py": app.replace(f"({n})", f"({n}, prefix='{b}:')")})
    src = f'class {a}:\n    def __init__(self, key):\n        self.key = key\n\n    def label(self):\n        return self.key\n'
    train["code_property"] = (f"Make {a}.label a property with @property in model.py. Update the access in view.py to match. Preserve everything else.",
                              {"model.py": src, "view.py": "def render(obj):\n    return obj.label()\n"},
                              {"model.py": src.replace("    def label", "    @property\n    def label"), "view.py": "def render(obj):\n    return obj.label\n"})

    auto("totals", "Sum units by team in orders.csv. Write totals.json as an object mapping team names to integer sums.",
         {"orders.csv": f"team,units\n{a},{n}\n{b},2\n{a},4\n{b},-1\n{c},0\n"},
         {"totals.json": js({a: n+4, b: 1, c: 0})})
    auto("overdue", f"Write the IDs of open tickets older than {n} days in source order, one per line, to overdue.txt.",
         {"tickets.json": js([dict(id=x, days=y, status=z) for x,y,z in
                             [(b,n+1,'open'), (a,n,'open'), (c,n+3,'closed'), (d,n+4,'open')]])}, {"overdue.txt": b+"\n"+d})
    auto("delta", "Compare before.txt and after.txt as sets. Write delta.json with keys added and removed, each a sorted list of names.",
         {"before.txt": f"{a}\n{c}\n{d}\n", "after.txt": f"{b}\n{c}\n{b}\n"},
         {"delta.json": js(dict(added=[b], removed=sorted([a,d])))})
    auto("latest", "For each sensor in readings.jsonl keep the value at the highest integer tick. Write latest.json mapping sensor names to those numbers.",
         {"readings.jsonl": "".join(json.dumps(dict(sensor=x,tick=t,value=v))+"\n" for x,t,v in
                                    [(a,10,n),(b,1,n+2),(a,2,n+7),(b,4,n+1)])}, {"latest.json": js({a:n,b:n+1})})
    auto("subtotal", "Use prices.json and units.csv to compute total cost in cents. Write just the integer to cost.txt.",
         {"prices.json": js({a:n,b:n+1,c:34}), "units.csv": f"item,qty\n{b},3\n{a},2\n{b},1\n"},
         {"cost.txt": str(6*n+4)})
    auto("markdown", "Extract only unchecked Markdown tasks from notes.md, omitting the '- [ ] ' prefix. Write them one per line in source order to todo.txt.",
         {"notes.md": f"# {d}\n- [x] Done\n- [ ] File {a}\n- Other\n- [ ] Call {b}\n"}, {"todo.txt": f"File {a}\nCall {b}"})
    auto("logs", "Count ERROR lines by service (second column) in events.log. Write errors.json with counts for affected services only.",
         {"events.log": f"INFO {c} ERROR handled\nERROR {b} retry\nERROR {a} busy\nWARN {a} late\nERROR {b} busy\n"},
         {"errors.json": js({a:1,b:2})})
    auto("transpose", "Convert matrix.json from a list of rows into a list of columns in columns.json. Preserve order and types.",
         {"matrix.json": js([[a,n,True],[b,n+2,False]])}, {"columns.json": js([[a,b],[n,n+2],[True,False]])})
    auto("merge", "Overlay local.json onto defaults.json by updating keys within each section. Write merged.json. Keep unspecified settings.",
         {"defaults.json": js({a:dict(port=n,active=True),b:dict(size=n)}), "local.json": js({a:dict(port=n+20),c:dict(active=False)})},
         {"merged.json": js({a:dict(port=n+20,active=True),b:dict(size=n),c:dict(active=False)})})
    auto("redact", "Copy accounts.csv to public.csv keeping only name and city in that order, including a header. Use minimal CSV quoting.",
         {"accounts.csv": f'name,internal,city\n"{a}, Jr",A{n},{b}\n{c},B{n},{d}\n'},
         {"public.csv": f'name,city\n"{a}, Jr",{b}\n{c},{d}'})
    auto("buckets", f"Split jobs.json by hours. Write names with at least {n} hours to long.txt and the rest to short.txt, one per line in input order.",
         {"jobs.json": js([dict(name=x,hours=h) for x,h in [(a,n),(b,1),(c,n+2),(d,2)]])},
         {"long.txt": a+"\n"+c,"short.txt": b+"\n"+d})
    auto("rank", "Write the two highest scoring names from scores.json to winners.txt, one per line. Break ties alphabetically.",
         {"scores.json": js({c:n,b:n+3,d:n+3,a:n+4})}, {"winners.txt": a+"\n"+min(b,d)})

    def edit(lang, family, source, old, new, instruction, *, held=False):
        filename = tag + "." + lang
        assert source.count(old) == 1
        pool = audit if held else train
        pool[f"code_{lang}_{family}"] = (
            f"In {filename}, {instruction} Keep the existing formatting and all other lines unchanged.",
            {filename: source}, {filename: source.replace(old, new)})

    edit("ts", "fallback", f"export function count{a}(qty?: number) {{\n  return qty || {n};\n}}\n",
         "||", "??", "use nullish coalescing for the default so a quantity of zero survives.")
    edit("ts", "readonly", f"export function first{a}(xs: string[]) {{\n  return xs[0];\n}}\n",
         "string[]", "readonly string[]", "accept a readonly array by adding the readonly modifier to the parameter type.")
    edit("ts", "optional", f"type {a} = {{ title?: string }};\nexport const title = (x: {a}) => x.title.trim();\n",
         "title.trim()", 'title?.trim() ?? ""', 'use optional chaining on title and fall back to an empty string with ?? and double quotes.')
    edit("ts", "predicate", f"export const is{a} = (x: unknown): boolean => typeof x === \"string\";\n",
         "boolean", "x is string", "replace the boolean return annotation with a type predicate narrowing x to string.")
    edit("ts", "immutable", f"export const sort{a} = (xs: number[]) => xs.sort((a, b) => a - b);\n",
         "xs.sort", "[...xs].sort", "use an array spread copy before sorting so callers keep the original order.")
    edit("ts", "keys", f'type {a} = {{ id: number, label: string }};\nexport function field(x: {a}, key: string) {{\n  return x[key];\n}}\n',
         "key: string", f"key: keyof {a}", "restrict key with keyof applied to the existing record type.")
    edit("swift", "unwrap", f"func count{a}(_ value: Int?) -> Int {{\n    return value!\n}}\n",
         "value!", f"value ?? {n}", f"replace the force unwrap with nil coalescing and a fallback of {n}.")
    edit("swift", "compact", f"func parse{a}(_ rows: [String]) -> [Int] {{\n    return rows.map {{ Int($0)! }}\n}}\n",
         "map { Int($0)! }", "compactMap { Int($0) }", "skip invalid integers using compactMap with the same closure and no force unwrap.")
    edit("swift", "identity", f"struct {a} {{\n    let id: Int\n    let name: String\n}}\n",
         f"struct {a}", f"struct {a}: Identifiable", "add Identifiable conformance using the existing id.")
    edit("swift", "capture", f"class {a} {{\n    var done = false\n    lazy var finish: () -> Void = {{ self.done = true }}\n}}\n",
         "{ self.done", "{ [weak self] in self?.done", "break the closure retain cycle with a weak self capture list and optional chaining. Keep the closure on one line.")
    edit("swift", "throws", f"func run{a}(_ body: () throws -> Int) throws -> Int {{\n    return try body()\n}}\n",
         ") throws -> Int {", ") rethrows -> Int {", "make the outer function rethrow only errors from body using rethrows.")
    edit("swift", "prefix", f"func take{a}(_ rows: [Int]) -> [Int] {{\n    return Array(rows[0..<{n}])\n}}\n",
         f"rows[0..<{n}]", f"rows.prefix({n})", "avoid out-of-bounds slicing for short arrays by using prefix inside Array with the same limit.")
    edit("go", "presence", f"package catalog\n\nfunc Has{a}(m map[string]int, k string) bool {{\n\treturn m[k] != 0\n}}\n",
         "return m[k] != 0", "_, ok := m[k]\n\treturn ok", "use a comma-ok lookup discarding the value, then return ok on the following line. Use tab indentation.")
    edit("go", "append", f"package catalog\n\nfunc Add{a}(xs []int) []int {{\n\tappend(xs, {n})\n\treturn xs\n}}\n",
         "append(xs", "xs = append(xs", "assign the result of append back to xs.")
    edit("rs", "borrow", f"pub fn size_{tag}(items: &Vec<u32>) -> usize {{\n    items.len()\n}}\n",
         "&Vec<u32>", "&[u32]", "generalize the borrowed vector parameter to a borrowed slice.")
    edit("rs", "parse", f"pub fn parse_{tag}(s: &str) -> u32 {{\n    s.parse().unwrap()\n}}\n",
         "unwrap()", f"unwrap_or({n})", f"use unwrap_or with default {n} to avoid panicking on invalid input.")

    edit("ts", "promise", f"export async function load{a}(): number {{\n  return {n};\n}}\n",
         ": number", ": Promise<number>", "correct the async return annotation to a Promise of number.", held=True)
    edit("swift", "mutating", f"struct {a} {{\n    var n = 0\n    func bump() {{ n += 1 }}\n}}\n",
         "func bump", "mutating func bump", "add the required mutating modifier to bump.", held=True)
    edit("go", "range", f"package catalog\n\nfunc Sum{a}(xs []int) int {{\n\ts := 0\n\tfor x := range xs {{\n\t\ts += x\n\t}}\n\treturn s\n}}\n",
         "for x :=", "for _, x :=", "discard the index and bind x to each value in the range loop.", held=True)
    edit("rs", "copied", f"pub fn first_{tag}(xs: &[u8]) -> Option<u8> {{\n    xs.first()\n}}\n",
         "xs.first()", "xs.first().copied()", "call copied on the first result to return an owned byte.", held=True)

    patch("sentinel", f'def find_{tag}(xs):\n    return next(x for x in xs if x > {n})\n',
          f'next(x for x in xs if x > {n})', f'next((x for x in xs if x > {n}), None)',
          "return None on no match using the second argument to next.", held=True)
    patch("enumerate", f'def numbered_{tag}(rows):\n    return list(enumerate(rows))\n',
          'enumerate(rows)', f'enumerate(rows, start={n})', f"start numbering at {n} using the start keyword.", held=True)
    auto("intervals", "Write the sum of durations (end minus start) per owner to minutes.json as an object.",
         {"times.csv": f"owner,start,end\n{a},2,{n}\n{a},10,15\n{b},0,4\n"}, {"minutes.json": js({a:n+3,b:4})}, held=True)
    auto("initials", "Convert each full name in people.txt to uppercase initials without punctuation, one per line in initials.txt.",
         {"people.txt": f"{a} {b}\n{c} {d}\n"}, {"initials.txt": a[0]+b[0]+"\n"+c[0]+d[0]}, held=True)
    return {"train":train, "audit":audit}


def materialize(root, variants=10):
    if not 1 <= variants <= 10:
        raise ValueError("Choose 1 to 10 variants per family")
    root.mkdir(parents=True, exist_ok=False)
    grader = Path(__file__).with_name("neo_grade.py").read_bytes()
    for i in range(variants):
        for split, tasks in exercises(i).items():
            for family, (prompt, initial, changes) in tasks.items():
                task = f"v{i:03d}_{family}"
                folder = root / split / task
                ws = folder / "workspace"
                ws.mkdir(parents=True)
                for path, text in initial.items():
                    (ws / path).write_text(text)
                (folder/"task.json").write_text(js(dict(id=task, category=family.split("_")[0], prompt=prompt)))
                (folder/"expected.json").write_text(js(dict(initial=initial, changes=changes)))
                (folder/"verify.py").write_bytes(grader)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--variants", type=int, default=10)
    args = p.parse_args()
    materialize(args.root, args.variants)
