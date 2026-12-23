"""Leave-one-family-out cache replay. Optional challenge traces are test-only."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

PHASES = ["context", "observation", "reason", "action", "answer", "end"]
POLICIES = ["lru", "global", "domain", "language", "phase", "language_phase"]


def load(path):
    with np.load(path, allow_pickle=False) as d:
        layers = d["schedule"][:, 0]
        routes = d["experts"]
        assert routes.max() < 128 and layers.max() == 23
        keys = (routes.astype(np.uint16) + 128 * layers.astype(np.uint16)[None, :, None]).reshape(len(routes), -1)
        phase = np.array([PHASES.index(p) for p in d["phase"]], np.uint8)
        offsets = d["offsets"]
        rows = []
        for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
            x, p = keys[a:b], phase[a:b]
            counts = np.stack([np.bincount(x[p == j].ravel(), minlength=3072) for j in range(len(PHASES))])
            rows.append((str(d["families"][i]), str(d["domains"][i]), str(d["languages"][i]), x, p, counts))
        return rows, (str(d["replay_model"]), d["schedule"].tolist(), routes.shape[-1])


def simulator(tmp):
    lib = Path(tmp)/"cache.so"
    subprocess.run(["clang++", "-std=c++17", "-O3", "-shared", "-fPIC",
                    str(Path(__file__).with_name("cluster_cache.cpp")), "-o", str(lib)], check=True)
    fn = ct.CDLL(str(lib)).replay
    fn.argtypes = [ct.c_int]*5 + [ct.c_void_p]*4
    fn.restype = None
    return fn


def top(counts, k):
    order = np.argsort(-counts, axis=-1, kind="stable")
    result = np.zeros_like(counts, dtype=np.uint8)
    np.put_along_axis(result, order[..., :k], 1, axis=-1)
    return result


def profiles(train, row):
    family, domain, lang = row[:3]
    other = [t for t in train if t[0] != family]
    overall, task, language = [np.sum([t[-1] for t in group], axis=0)
                               for group in (other, [t for t in other if t[1] == domain],
                                             [t for t in other if t[2] == lang])]
    def pooled(x):
        return np.broadcast_to(x.sum(axis=0), x.shape)
    return [None, pooled(overall), pooled(task), pooled(language), overall, language]


def run(train, test, fn, capacity, bonus):
    hits = np.zeros((len(test), len(POLICIES), len(PHASES)), dtype=np.int64)
    for i, row in enumerate(test):
        x, p = row[3:5]
        for j, profile in enumerate(profiles(train, row)):
            hot = np.zeros_like(row[-1], dtype=np.uint8) if profile is None else top(profile, capacity//2)
            hot = np.ascontiguousarray(hot)
            fn(*x.shape, hot.shape[1], capacity, int(bonus*capacity),
               x.ctypes.data, p.ctypes.data, hot.ctypes.data, hits[i,j].ctypes.data)
    return hits


def summarize(test, hits):
    totals = np.array([t[-1].sum(axis=1) for t in test])
    families = np.array([t[0] for t in test])
    langs = np.array([t[2] for t in test])
    result = {}
    for name, phases in dict(all=range(6), generated=[2,3,4,5], reason=[2], action=[3]).items():
        h = hits[:,:,phases].sum(axis=2)
        n = totals[:,phases].sum(axis=1)
        groups = np.unique(families)
        fh = np.array([h[families == f].sum(axis=0) for f in groups])
        fn = np.array([n[families == f].sum() for f in groups])
        # Resample whole held-out families, keeping methods paired.
        draws = np.random.default_rng(42).integers(len(groups), size=(2000, len(groups)))
        samples = 100*fh[draws].sum(axis=1)/fn[draws].sum(axis=1)[:,None]
        report = {}
        for i, policy in enumerate(POLICIES):
            stats = dict(hit=100*h[:,i].sum()/n.sum(), wins=int((fh[:,i]>fh[:,0]).sum()))
            for j in (0,1,4):
                stats[POLICIES[j]] = [100*(h[:,i]-h[:,j]).sum()/n.sum(),
                                       *np.percentile(samples[:,i]-samples[:,j],[2.5,97.5])]
            report[policy] = stats
        result[name] = report
        if name == "generated":
            result["by_language"] = {str(l):dict(zip(POLICIES,100*h[langs==l].sum(axis=0)/n[langs==l].sum()))
                                     for l in np.unique(langs)}
    return result


def overlap(train, test):
    out = {}
    for k in (8, 16, 32, 64):
        counts = np.sum([t[-1][2:4] for t in train], axis=0).reshape(2,24,128)
        masks = top(counts,k)
        shared = (masks[0]*masks[1]).sum(axis=1)
        cross = np.zeros((2,2))
        totals = np.zeros(2)
        for row in test:
            fit = profiles(train,row)[4][2:4].reshape(2,24,128)
            test_counts = row[-1][2:4]
            cross += test_counts @ top(fit,k).reshape(2,-1).T.astype(float)
            totals += test_counts.sum(axis=1)
        out[k] = dict(shared=shared.mean(), per_layer=shared.tolist(),
                      coverage=(100*cross/totals[:,None]).tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--challenge", type=Path)
    args = parser.parse_args()
    train, meta = load(args.train)
    test = train
    if args.challenge:
        test, other = load(args.challenge)
        assert meta == other and not {t[0] for t in train} & {t[0] for t in test}
    out = dict(traces=len(test), families=len(set(t[0] for t in test)), overlap=overlap(train,test))
    with tempfile.TemporaryDirectory() as temp:
        fn = simulator(temp)
        for cap in (768,1536,2304):
            for bonus in (0.5, 2):
                report = summarize(test,run(train,test,fn,cap,bonus))
                out[f"{cap}/{bonus}"] = report
                print(cap, bonus, {p:round(v["hit"],3) for p,v in report["generated"].items()}, flush=True)
    args.output.write_text(json.dumps(out, indent=2)+"\n")


if __name__ == "__main__":
    main()
