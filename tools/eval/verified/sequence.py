"""Python sequence transformations, cross-checked with a separate imperative oracle."""
from .common import Replay, require

NAMES = ["balances", "samples", "offsets", "counts", "deltas", "readings", "levels", "scores"]


def oracle(xs, a, b, c, n, k):
    transformed = []
    for x in xs:
        if not (x >= n, x < n, x % k == 0, x % k != 0, abs(x) <= n,
                abs(x) > n, x > 0, x < 0)[a]:
            continue
        transformed.append((abs(x), x*x, x+n, x-n, x*k, x % (k+1), x//k,
                            -2*n if x < -2*n else 2*n if x > 2*n else x)[b])
    result, seen, total = [], set(), 0
    for i, x in enumerate(transformed):
        total += x
        if c == 0 and x not in seen:
            result.append(x)
        elif c == 1:
            result.append(total)
        elif c == 2 and i:
            result.append(x-transformed[i-1])
        elif c == 3:
            result.append(max(transformed[:i+1]))
        elif c == 4 and i+1 >= k:
            result.append(sum(transformed[i+1-k:i+1]))
        elif c == 5 and (i == 0 or transformed[i-1] != x):
            result.append(x)
        elif c == 6 and i % k == 0:
            result.append(sum(transformed[i:i+k]))
        elif c == 7 and i % k == 0:
            result.append(x)
        seen.add(x)
    return result


def make(case):
    rng = case.rng()
    a, b, c = case.a, case.b, case.c
    n = rng.randint(4, 38)
    k = rng.randint(2, 5)
    name = NAMES[(case.variant + a + 3*b + c) % len(NAMES)]
    path, fn = name+".py", "process_"+name
    pred = [f"x >= {n}", f"x < {n}", f"x % {k} == 0", f"x % {k} != 0",
            f"abs(x) <= {n}", f"abs(x) > {n}", "x > 0", "x < 0"][a]
    expr = ["abs(x)", "x * x", f"x + {n}", f"x - {n}", f"x * {k}", f"x % {k+1}",
            f"x // {k}", f"min({2*n}, max(-{2*n}, x))"][b]
    action, tail = [
        ("deduplicate in first-occurrence order", "return list(dict.fromkeys(ys))"),
        ("compute inclusive prefix sums", "from itertools import accumulate\n    return list(accumulate(ys))"),
        ("return consecutive differences (later minus earlier)", "return [y - x for x, y in zip(ys, ys[1:])]"),
        ("return the running maximum", "from itertools import accumulate\n    return list(accumulate(ys, max))"),
        (f"sum every complete sliding window of {k}", f"return [sum(ys[i:i+{k}]) for i in range(len(ys) - {k-1})]"),
        ("collapse adjacent equal values only", "from itertools import groupby\n    return [x for x, _ in groupby(ys)]"),
        (f"sum consecutive nonoverlapping chunks of {k}, including a short last chunk", f"return [sum(ys[i:i+{k}]) for i in range(0, len(ys), {k})]"),
        (f"take every {k}th item starting at index zero", f"return ys[::{k}]"),
    ][c]
    header = f"def {fn}(values):\n"
    # Three distinct repair modes plus a stub. Always require a behavioral change.
    first = f"ys = [{expr} for x in values if {pred}]"
    body = first+"\n    "+tail
    old = rng.choice(["raise NotImplementedError", first+"\n    return ys[::-1]",
                      f"ys = [{expr} for x in values]\n    "+tail, "return list(values)"])
    initial = f'UNITS = "{name}"\n\n'+header+"    "+old+"\n"
    prompt = (f"Fix {fn} in {path}. For each integer x keep only those satisfying {pred}, "
              f"then map each survivor to {expr}. On that sequence, {action}. "
              "Return a list, including [] for no results. Do not mutate values or change the module constants.")
    t = Replay(case, prompt, {path: initial})
    t.call("read_file", path=path)
    t.call("edit_file", path=path, old_text=old, new_text=body)
    inputs = [[], [0], [n, -n, n-1, -n-1, n+1, n, 0, 0], [-k, k, k, 0, k*2, -k]*3]
    inputs += [[rng.randint(-60, 60) for _ in range(rng.randint(8, 50))] for _ in range(16)]
    tests = [(xs, oracle(xs, a, b, c, n, k)) for xs in inputs]
    before, after = {}, {}
    exec(initial, before)
    exec(t.files[path], after)
    broken = False
    for xs, expected in tests:
        try:
            broken |= before[fn](xs.copy()) != expected
        except NotImplementedError:
            broken = True
        original = xs.copy()
        require(after[fn](xs) == expected and xs == original, case.key)
    require(broken, "fixture already passes "+case.key)
    checks = tests[:1]+[max(tests[2:4], key=lambda pair: len(pair[1]))]
    code = (f"exec(compile(open('{path}').read(), '{path}', 'exec'))\n"
            f"for data, expected in {checks!r}:\n    original = data.copy()\n"
            f"    assert {fn}(data) == expected and data == original\nprint('Both checks passed')")
    t.call("eval_python", code=code)
    return t.finish({path: initial.replace(old, body)}, f"Fixed {fn} and checked both examples without mutating the input.", "python", len(tests))
