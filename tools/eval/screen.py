#!/usr/bin/env python3
"""Find the UltraTerminal tasks that the model sometimes passes and sometimes fails, which are the ones RL can learn from.

  tools/eval/ultraterminal_run.sh NAME WORKERS screen        start or continue a run on a Mac kept for it (~/ink-runs/ultraterminal/NAME)
  touch ~/ink-runs/ultraterminal/NAME/pause                  stop once the tries in progress are done; start again to continue
  python3.11 tools/eval/screen.py RUN_DIR --status           what it has found so far; also rewrites RUN_DIR/mixed.json

One thread fetches each task, builds its image and checks that it grades correctly here. The workers then try it up to 4 times, one try
after another, and stop once it has both a pass and a fail. Its image is deleted afterwards. Every finished check and try is appended
to a file in RUN_DIR, so a run that was killed loses only the tries in progress.

ultraterminal_screen.json lists the tasks in order: a main part, then substitutes for tasks that don't grade correctly and for
families of near-copies that the model always or never does. The sources that gave the most mixed tasks
with the 4-bit model come first. About a fifth of the tasks, chosen by a hash of their id before any
result is known, are marked "test" and must stay out of training.
"""
from __future__ import annotations

import argparse, collections, hashlib, json, queue, re, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_eval, ultraterminal
from suites import harbor

HERE = Path(__file__).resolve().parent
TRIES, FAMILY, ERRORS = 4, 4, 5   # tries a task; tasks of a family without a mixed one before the rest is skipped; failures in a row that stop the run
MIN_FREE_GB, BUILDS = 100, 40     # stop below this much free disk; builds before the builder's cache is dropped


def split(task_id):
    return "test" if int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % 5 == 0 else "train"


class Log:
    """What a run has done so far, read back from its files."""

    def __init__(self, out):
        self.out, self.lock = Path(out), threading.RLock()
        self.tries, self.checks, self.errors = collections.defaultdict(list), collections.defaultdict(list), collections.Counter()
        for name, add in (("results", self._try), ("checks", self._check), ("errors", self._error)):
            f = self.out / f"{name}.jsonl"
            for line in f.read_text().splitlines() if f.exists() else []:
                try:
                    add(json.loads(line))
                except ValueError:   # a line cut off when the machine stopped
                    print(f"skipped a broken line in {f}")

    def _try(self, r): self.tries[r["task_id"]].append(bool(r["resolved"]))
    def _check(self, r): self.checks[r["task_id"]].append(r)
    def _error(self, r): self.errors[r["task_id"]] += 1

    def add(self, name, row):
        with self.lock:
            {"results": self._try, "checks": self._check, "errors": self._error}[name](row)
            f = self.out / f"{name}.jsonl"
            torn = f.exists() and f.stat().st_size and not f.read_bytes().endswith(b"\n")
            with f.open("a", encoding="utf-8") as h:
                h.write(("\n" if torn else "") + json.dumps(row) + "\n")

    def state(self, t):
        """new, ready (checked), mixed, always, never, or bad (can't be used here)."""
        got, checks = self.tries[t], self.checks[t]
        if len(set(got)) == 2:
            return "mixed"
        if len(got) >= TRIES:
            return "always" if got[0] else "never"
        if self.errors[t] >= 2:
            return "bad"
        if any(c["ok"] for c in checks):
            return "ready"
        # An error may be the network or a build that ran out of time, so it gets a second chance.
        return "bad" if any("error" not in c for c in checks) or len(checks) >= 2 else "new"


class Screen:
    def __init__(self, plan, out, prior=(), limit=500, target=200):
        self.plan, self.log, self.limit, self.target = plan, Log(out), limit, target
        self.out, self.stop, self.why = Path(out), threading.Event(), None
        self.ready, self.row, self.guard = queue.Queue(maxsize=3), collections.Counter(), threading.Lock()
        self.prior = collections.defaultdict(list)   # tries of an earlier run with the same settings; they count towards families and the target
        for r in prior:
            self.prior[r["task_id"]].append(bool(r["resolved"]))

    def halt(self, why):
        with self.guard:
            self.why = self.why or why
        self.stop.set()

    def paused(self):
        if (self.out / "pause").exists():
            self.halt("paused")
        return self.stop.is_set()

    def failed(self, kind, bad, what):
        """Many failures in a row mean that this machine has a problem, not the tasks."""
        with self.guard:
            n = self.row[kind] = self.row[kind] + 1 if bad else 0
        if n >= ERRORS:
            self.halt(f"{n} failures in a row, the last: {what[:300]}")

    def states(self):
        with self.log.lock:
            return {t["id"]: self.log.state(t["id"]) for t in self.plan}

    def mixed(self):
        return sum(s == "mixed" for s in self.states().values()) + sum(len(set(v)) == 2 for v in self.prior.values())

    def dull(self, task):
        """Enough tasks of its family are done and none was mixed."""
        if not (fam := task.get("family")):
            return False
        done = [s for t, s in self.states().items() if self.family(t) == fam and s in ("mixed", "always", "never")]
        done += ["mixed" if len(set(v)) == 2 else "same" for t, v in self.prior.items() if self.family(t) == fam]
        return len(done) >= FAMILY and "mixed" not in done

    @staticmethod
    def family(task_id):
        return re.sub(r"-\d+(-v2)?$", "", task_id)

    def done(self):
        return sum(s in ("mixed", "always", "never") for s in self.states().values())

    def prepare(self):
        """Runs in one thread, so that only one image is built at a time."""
        started = 0
        try:
            for again in (False, True):   # tasks whose check had an error come round once more
                for task in self.plan:
                    t = task["id"]
                    s = self.log.state(t)
                    if s not in ("new", "ready") or (s == "ready" and again) or (again != bool(self.log.checks[t]) and s == "new"):
                        continue
                    if self.paused():
                        return
                    if started + self.already >= self.limit or self.mixed() >= self.target:
                        return
                    if not self.log.tries[t] and self.dull(task):
                        continue
                    if s == "new":
                        r = self.check(task)
                        self.log.add("checks", r)
                        self.failed("check", "error" in r, f"checking {t}: {r.get('error', '')}")
                        print(f"  [{'ok' if r['ok'] else 'left out'}] {t} {r.get('error') or r.get('misfit') or '' if not r['ok'] else ''}"[:260], flush=True)
                        if not r["ok"]:
                            self.clean(task)
                            continue
                    started += 1
                    while not self.stop.is_set():
                        try:
                            self.ready.put(task, timeout=5)
                            break
                        except queue.Full:
                            self.paused()
        except Exception:
            traceback.print_exc()
            self.halt("the preparing thread failed")
        finally:
            self.prepared.set()

    def work(self):
        while not self.paused():
            try:
                task = self.ready.get(timeout=2)
            except queue.Empty:
                if self.prepared.is_set() and self.ready.empty():
                    return
                continue
            t = task["id"]
            try:
                while self.log.state(t) == "ready" and not self.paused():
                    n = len(self.log.tries[t])
                    r = self.attempt(task, n)
                    if r is None:   # the server is gone, which is not the task's fault
                        return self.halt("server")
                    # A try that ran out of time is a real failure. Any other error is a fault of the setup.
                    bad = bool(r.get("error")) and "timed out" not in r["error"] or str(r.get("error") or "").startswith("infrastructure:")
                    self.log.add("errors" if bad else "results", r)
                    self.failed("try", bad, f"{t}: {r.get('error')}")
                    print(f"  [{'ERROR' if bad else 'PASS' if r['resolved'] else 'FAIL'}] {t} try {n} {r.get('elapsed_seconds', 0):.0f}s {r.get('error') if bad else ''}"[:260], flush=True)
                if (s := self.log.state(t)) != "ready":
                    self.clean(task)
                    print(f"{s:7}{t}   {self.done()} done, {self.mixed()} mixed", flush=True)
            except Exception:
                traceback.print_exc()
                self.halt(f"trying {t} failed")

    def run(self, workers):
        self.prepared = threading.Event()
        self.already = self.done()
        threads = [threading.Thread(target=self.prepare)] + [threading.Thread(target=self.work) for _ in range(workers)]
        for x in threads:
            x.start()
        for x in threads:
            x.join()
        return self.why


class Live(Screen):
    """The real thing: containers, the dataset and `ink`."""

    def setup(self, tasks_dir, rows, revision, args):
        self.dir, self.rows, self.revision, self.args = Path(tasks_dir), rows, revision, args
        self.cfg, self.binary, self.builds = run_eval.make_config(args), harbor.find_container_bin(args.container_bin), 0
        self.shared = {i for i, n in collections.Counter(rows[t["id"]]["docker_image"] for t in self.plan).items() if n > 1}
        harbor.ensure_system_started(self.binary)
        for name in subprocess.run([self.binary, "list", "-aq"], capture_output=True, text=True).stdout.split():
            if re.fullmatch(r"ink-harbor-[0-9a-f]{16}", name):   # left over from a run that was killed; only this suite uses such names
                subprocess.run([self.binary, "rm", "--force", name], capture_output=True)

    def spec(self, task):
        return harbor.load_harbor_tasks(self.dir, [task["id"]])[0]

    def check(self, task):
        if shutil.disk_usage(self.out).free < MIN_FREE_GB * 1e9:
            self.halt(f"less than {MIN_FREE_GB} GB of disk is free")
        if self.builds >= BUILDS:   # its cache grows with every image
            subprocess.run([self.binary, "builder", "delete", "--force"], capture_output=True)
            self.builds = 0
        t0, out = time.monotonic(), {"task_id": task["id"], "pool": task["pool"], "ok": False}
        try:
            ultraterminal.get_tasks([self.rows[task["id"]]], self.dir, self.revision)
            spec = self.spec(task)
            _, why = harbor.fit_python([spec], self.args.commands)
            if why:
                return {**out, "misfit": why[task["id"]]}
            self.builds += (self.dir / task["id"] / "environment/Dockerfile").exists()
            return {**out, **harbor.check_task(spec, self.binary, python=True, commands=self.args.commands)}
        except Exception as e:   # the network, or a task with an unexpected shape
            return {**out, "error": f"{type(e).__name__}: {e}"[:600], "seconds": round(time.monotonic() - t0, 1)}

    def attempt(self, task, n):
        spec, place = self.spec(task), self.out / f"rollout_{n}"
        shutil.rmtree(place / "tasks" / task["id"], ignore_errors=True)   # from a try that was cut short
        r = harbor.run_harbor_task(spec, self.cfg, run_eval.make_ink_invoker(self.cfg, rollout_idx=n), place).to_dict()
        try:
            run_eval.check_server_health(self.args.server)
        except Exception:
            if r.get("error") or not r["resolved"]:
                return None
        for d in (place / "tasks" / task["id"]).glob("host*"):   # the trace has the work; hundreds of copies would fill the disk
            shutil.rmtree(d, ignore_errors=True)
        return {**r, "rollout": n}

    def clean(self, task):
        """Delete the task's own image. One that other tasks in the plan use stays."""
        d = self.dir / task["id"]
        try:
            toml = self.spec(task).metadata["toml"]
            name = toml["environment"].get("docker_image")
            if (d / "environment/Dockerfile").exists():
                ref = harbor.image_name(d, toml)
            elif name and name not in self.shared:
                ref = json.loads((self.dir / "images.json").read_text()).get(name, name)
            else:
                return
            subprocess.run([self.binary, "image", "delete", ref], capture_output=True, timeout=300)
        except Exception as e:
            print(f"could not delete the image of {task['id']}: {e}", flush=True)


def report(s):
    st, pools = s.states(), collections.defaultdict(collections.Counter)
    for t in s.plan:
        pools[t["pool"]][st[t["id"]]] += 1
    kinds = ("mixed", "always", "never", "bad")
    print(f"{'pool':22}" + "".join(f"{k:>8}" for k in kinds))
    for p, c in pools.items():
        print(f"{p:22}" + "".join(f"{c[k]:8}" for k in kinds))
    print(f"{'all':22}" + "".join(f"{sum(c[k] for c in pools.values()):8}" for k in kinds))
    n, ok = sum(map(len, s.log.tries.values())), sum(sum(v) for v in s.log.tries.values())
    print(f"{s.done()} tasks done, {s.mixed()} mixed counting the earlier run; {ok} of {n} tries passed; {sum(s.log.errors.values())} setup errors")
    rows = [{"task_id": t["id"], "pool": t["pool"], "split": split(t["id"]), "tries": s.log.tries[t["id"]]} for t in s.plan if st[t["id"]] == "mixed"]
    rows += [{"task_id": t, "pool": "earlier run", "split": split(t), "tries": v} for t, v in s.prior.items() if len(set(v)) == 2]
    (s.out / "mixed.json").write_text(json.dumps(rows, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path); p.add_argument("--status", action="store_true"); p.add_argument("--plan", type=Path, default=HERE / "ultraterminal_screen.json")
    p.add_argument("--prior", type=Path, help="results.jsonl of an earlier run with the same settings"); p.add_argument("--limit", type=int, default=500); p.add_argument("--target", type=int, default=200)
    a, rest = p.parse_known_args()   # the rest goes to run_eval.py, so both use the same settings
    plan = json.loads(a.plan.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    prior = [json.loads(x) for x in a.prior.read_text().splitlines()] if a.prior and a.prior.exists() else []
    s = Live(plan["tasks"], a.out, prior, a.limit, a.target)
    if a.status:
        report(s)
        return 0
    args = run_eval.parse_args(["--suite", "harbor", *rest])
    cache = args.tasks_dir / f"rows-{plan['revision'][:12]}.jsonl"
    if not cache.exists():
        args.tasks_dir.mkdir(parents=True, exist_ok=True)
        part = cache.with_suffix(".part")
        part.write_bytes(ultraterminal.get(f"{ultraterminal.HUB}/datasets/{ultraterminal.REPO}/resolve/{plan['revision']}/data/tasks.jsonl"))
        part.rename(cache)
    rows, ids = {}, {t["id"] for t in s.plan}
    for line in cache.open(encoding="utf-8"):
        if (r := json.loads(line))["task_id"] in ids and r["training_admissible"] is not False:
            rows[r["task_id"]] = r
    if missing := ids - rows.keys():
        sys.exit(f"{len(missing)} tasks are missing or not for training, such as {sorted(missing)[0]}")
    s.setup(args.tasks_dir, rows, plan["revision"], args)
    why = s.run(args.workers)
    report(s)
    print(f"stopped: {why or 'finished'}", flush=True)
    return 0 if why in (None, "paused") else 3 if why == "server" else 4


if __name__ == "__main__":
    raise SystemExit(main())
