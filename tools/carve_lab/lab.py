#!/usr/bin/env python3
"""Compare ways to choose and keep experts, on real sessions, against the unrestricted top-eight teacher.

  lab.py run NAME CONFIGS.json [--set tune|test] [--data agent.npz] [--sessions N] [--rows N]
  lab.py show NAME...

Every variant answers the same recorded session with its own cache, choices and attention history. The prompt is read first in
one pass, with plain routing, as the engine does. Only reply tokens count, and a "stall" is a layer visit that has to wait for
at least one expert. CONFIGS.json maps a name to overrides of BASE. Run from the repository root with the oMLX Python.
"""
import argparse, ctypes as ct, json, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path.cwd(); OUT = ROOT / 'eval_runs/carve_lab'
FIELDS = 'cap hot margin refresh half prior soft guard stall in_stall size loop first cold regret forget tags'.split()
BASE = dict(cap=867, hot=16, margin=.045, refresh=0, half=0, prior=.1, soft=0, guard=0, stall=0, in_stall=1, size=1, loop=1, first=0, cold=0, regret=0, forget=64, tags=1)


def run(a):
    sys.path.insert(0, str(ROOT / 'tools/cache_study'))
    from joint_model import Joint, Scaled, load_neo, mx
    from reversible import markers
    lib = ct.CDLL(a.lib); P = ct.c_void_p
    lib.lab_start.restype = P; lib.lab_start.argtypes = [ct.c_int, P, P, P]; lib.lab_free.argtypes = [P]
    lib.lab_prompt.argtypes = [P, ct.c_int, ct.c_int, P]; lib.lab_token.argtypes = [P, P]
    lib.lab_step.argtypes = [P, ct.c_int, P, P, P]; lib.lab_stats.argtypes = [P, P]
    configs = json.loads(pathlib.Path(a.configs).read_text()); names = list(configs)
    for c in configs.values(): assert set(c) <= set(FIELDS), set(c) - set(FIELDS)
    cfg = np.array([[{**BASE, **configs[n]}[f] for f in FIELDS] for n in names], np.float32)

    class Lab(Joint):
        def _route(self, l, mlp):
            def route(x):
                v = self.visit; self.visit += 1
                f = x.astype(mx.float32); logits = f @ mlp.router_weight.T
                if self.mode == 'teacher':
                    score = mx.sigmoid(logits)
                    ids = mx.argsort(-(score + mlp.router_bias), axis=-1)[:, :8].astype(mx.uint32); w = mx.take_along_axis(score, ids, 1)
                    return ids, w / (w.sum(-1, keepdims=True) + 1e-20) * mlp.route_scale
                d = self.params['r'][l]; shift = f @ d[:, :2304].T
                if self.mode == 'student':
                    score = mx.sigmoid(logits + shift); ids = mx.argsort(-(score + mlp.router_bias + d[:, 2304]), axis=-1)[:, :4].astype(mx.uint32)
                    self.traces.append(ids); w = mx.take_along_axis(score, ids, 1)
                    return ids, w / (w.sum(-1, keepdims=True) + 1e-20) * mlp.route_scale
                score = mx.sigmoid(logits + self.strength * shift); key = score + mlp.router_bias + self.strength * d[:, 2304]
                best = mx.argsort(-key, axis=1)[:, :8].astype(mx.uint32); mx.eval(score, key, best)
                ids = np.array(best); k = np.ascontiguousarray(key, np.float32)[self.students]
                lib.lab_step(self.batch, v, k.ctypes.data, self.kind.ctypes.data, self.chosen.ctypes.data)
                ids[self.students] = self.chosen; ids = mx.array(ids)
                w = mx.take_along_axis(score, ids, 1); w = mx.where(self.teacher | (mx.arange(8) < 4), w, 0.)
                return ids, w / (w.sum(-1, keepdims=True) + 1e-20) * mlp.route_scale
            return route
    m = Lab(); load_neo(m); m.healed = None
    m.params = mx.load(a.weights if a.weights != 'none' else 'eval_runs/reversible/epoch6.safetensors')
    if a.weights == 'none': m.params = {k: mx.zeros_like(v) for k, v in m.params.items()}   # the Neo's current weights
    prior = np.load('eval_runs/reversible/prior.npy').astype(np.float32)
    bonus = np.array(m.params['r'].astype(mx.float32))[:, :, 2305:2307].reshape(-1, 2).astype(np.float32).copy()
    tags = markers(m.tok)
    z = np.load(a.data); pick = [i for i in range(len(z['names'])) if z['split'][i] == a.set][:a.sessions]
    C, W, S = a.context, a.window, len(names); B = max(1, a.rows // (S + 1)); out = []
    for g in range(0, len(pick), B):
        group = []
        for i in pick[g:g + B]:
            t, mask = z['tokens'][z['offsets'][i]:z['offsets'][i + 1]], z['mask'][z['offsets'][i]:z['offsets'][i + 1]]
            if len(t) < C + W + 1: print('skip', z['names'][i]); continue
            k = C + int(np.argmax(np.convolve(mask[C:-1].astype(int), np.ones(W, int), 'valid'))); group.append((str(z['names'][i]), t[k - C:k + W + 1], mask[k - C:k + W + 1]))
        if not group: continue
        b, n = len(group), len(group) * (S + 1); t0 = time.monotonic(); halves = []; routes = []
        for mode in ('teacher', 'student'):   # read the prompts once each, then share them between the rows
            kvs = []
            for _, t, _ in group:
                kv = m.model.make_cache(); m.mode = mode; m.visit = 0; m.traces = []
                h = m.model.model(mx.array(t[:C][None]), cache=kv); mx.eval(h, [(c[0].keys, c[0].values, [c[1][j] for j in range(4)]) for c in kv])
                if mode == 'student': routes.append(np.array(mx.stack(m.traces, 1)).reshape(C, 48, 4).astype(np.uint8))
                kvs.append(kv)
            halves.append(kvs)
        kv = m.model.make_cache()
        for v, c in enumerate(kv):
            def rows(get): return mx.concatenate([q for j in range(b) for q in (get(halves[0][j][v]), mx.repeat(get(halves[1][j][v]), S, axis=0))])
            c[0].keys = rows(lambda q: q[0].keys[:, :, :C]); c[0].values = rows(lambda q: q[0].values[:, :, :C]); c[0].offset = C
            for j in range(4): c[1][j] = rows(lambda q: q[1][j])
            mx.eval(c[0].keys, c[0].values, [c[1][j] for j in range(4)])
        del halves; mx.clear_cache()
        is_teacher = np.arange(n) % (S + 1) == 0; m.students = np.flatnonzero(~is_teacher); m.teacher = mx.array(is_teacher[:, None])
        m.strength = mx.array((~is_teacher).astype(np.float32)[:, None]); m.expert_strength = m.strength; m.mode = 'live'
        m.active = mx.array(np.flatnonzero((is_teacher[:, None]) | (np.arange(8) < 4)).astype(np.int32)); m.size = n
        m.chosen = np.zeros((b * S, 8), np.uint32); full = np.ascontiguousarray(np.tile(cfg, (b, 1)))
        m.batch = lib.lab_start(b * S, full.ctypes.data, prior.ctypes.data, bonus.ctypes.data)
        for j in range(b):
            for s in range(S): lib.lab_prompt(m.batch, j * S + s, C, routes[j].ctypes.data)
        res = np.zeros((b, S, 3)); toks = np.stack([t for _, t, _ in group]); mask = np.stack([q for _, _, q in group])
        for t in range(C, C + W):
            kind = np.where(mask[:, t] == 0, 0, np.where(np.isin(toks[:, t], tags), 2, 1)).astype(np.uint8)
            m.kind = np.ascontiguousarray(np.repeat(kind, S)); lib.lab_token(m.batch, m.kind.ctypes.data); m.visit = 0
            h = m.model.model(mx.array(np.repeat(toks[:, t:t + 1], S + 1, axis=0)), cache=kv)
            x = m.model.logits_from_hidden(h).reshape(b, S + 1, -1).astype(mx.float32); lp = x - mx.logsumexp(x, -1, keepdims=True); ref = lp[:, :1]
            kl = mx.where(mx.isfinite(ref), mx.exp(ref) * (ref - lp[:, 1:]), 0.).sum(-1); same = mx.argmax(lp[:, 1:], -1) == mx.argmax(ref, -1); mx.eval(kl, same)
            on = mask[:, t + 1, None].astype(float); res[..., 0] += np.array(kl) * on; res[..., 1] += np.array(same) * on; res[..., 2] += on
        st = np.zeros((b * S, 4), np.int64); lib.lab_stats(m.batch, st.ctypes.data); lib.lab_free(m.batch)
        out.append(np.concatenate([res, st.reshape(b, S, 4)], -1)); del kv; mx.clear_cache()
        print(f'{g + b}/{len(pick)} sessions, {n} rows, {time.monotonic() - t0:.0f}s, peak {mx.get_peak_memory() / 1e9:.0f} GB', flush=True)
    np.savez(OUT / f'{a.name}.npz', data=np.concatenate(out), names=names, set=a.set); show([a.name])


def show(names, stall_ms=2.3):
    for n in names:
        z = np.load(OUT / f'{n}.npz'); d = z['data']; s = d.sum(0); print(f"{n}: {len(d)} {z['set']} sessions, {int(s[0, 2])} scored tokens, {int(s[0, 5])} reply tokens")
        print(f"{'':26s}{'stalls/tok':>11s}{'reads/tok':>10s}{'KL':>9s}{'agree %':>9s}{'wait ms':>9s}   vs first: stalls, KL (95% interval)")
        rng = np.random.default_rng(0); ix = rng.integers(0, len(d), (2000, len(d))); bs = d[ix].sum(1)
        for i, name in enumerate(z['names']):
            r = s[i]; t = r[5]; ds = r[4] / s[0, 4] - 1; kl = r[0] / r[2]; k0 = s[0, 0] / s[0, 2]; q = np.percentile(bs[:, i, 0] / bs[:, 0, 0] - 1, [2.5, 97.5])
            print(f"{name:26s}{r[4] / t:11.2f}{r[3] / t:10.2f}{kl:9.4f}{100 * r[1] / r[2]:9.2f}{stall_ms * r[4] / t:9.1f}   {100 * ds:+6.1f}% {100 * (kl / k0 - 1):+6.1f}% ({100 * q[0]:+.1f} to {100 * q[1]:+.1f})")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); q = p.add_subparsers(dest='cmd', required=True)
    r = q.add_parser('run'); r.add_argument('name'); r.add_argument('configs'); r.add_argument('--set', default='tune'); r.add_argument('--data', default='eval_runs/carve_lab/agent.npz')
    r.add_argument('--sessions', type=int, default=8); r.add_argument('--rows', type=int, default=100); r.add_argument('--context', type=int, default=1024); r.add_argument('--window', type=int, default=256)
    r.add_argument('--weights', default='eval_runs/reversible/epoch6.safetensors'); r.add_argument('--lib', default='/tmp/ink-carve-lab.dylib')
    s = q.add_parser('show'); s.add_argument('names', nargs='+'); a = p.parse_args()
    run(a) if a.cmd == 'run' else show(a.names)
