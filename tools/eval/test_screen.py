"""Screening logic, with stand-ins for the containers and the model."""
import json, pathlib, sys, tempfile, threading, unittest
sys.path.insert(0, str(pathlib.Path(__file__).parent))
if sys.version_info < (3, 11):
    raise unittest.SkipTest("needs Python 3.11 for tomllib")
import screen


class Fake(screen.Screen):
    """Outcomes: a string of P(ass), F(ail), T(ime limit), E(rror); 'bad' fails the check; 'net' has an error once."""
    def __init__(self, tasks, out, **k):
        super().__init__([{"id": i, "pool": "p", **({"family": self.family(i)} if i.startswith("fam") else {})} for i in tasks], out, **k)
        self.how, self.cleaned, self.calls, self.dead = tasks, [], [], False

    def check(self, t):
        h = self.how[t["id"]]
        if h == "net" and not self.log.checks[t["id"]]:
            return {"task_id": t["id"], "ok": False, "error": "network"}
        return {"task_id": t["id"], "ok": h != "bad"}

    def attempt(self, t, n):
        self.calls.append((t["id"], n))
        if self.dead:
            return None
        h = self.how[t["id"]]
        c = "P" if h == "net" else h[min(self.calls.count((t["id"], n)) - 1 + n, len(h) - 1)]
        return {"task_id": t["id"], "resolved": c == "P", "rollout": n, "elapsed_seconds": 1,
                "error": {"E": "infrastructure: x", "T": "[episode timed out after 4500s]"}.get(c)}

    def clean(self, t):
        self.cleaned.append(t["id"])


class ScreenTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); self.out = pathlib.Path(tmp.name)

    def test_outcomes(self):
        s = Fake({"a": "PPPP", "b": "PF", "c": "TTTT", "d": "bad", "e": "net", "f": "EP", "g": "EE"}, self.out)
        self.assertIsNone(s.run(2))
        self.assertEqual(s.states(), {"a": "always", "b": "mixed", "c": "never", "d": "bad", "e": "always", "f": "always", "g": "bad"})
        self.assertEqual(sum(t == "b" for t, _ in s.calls), 2)             # no more tries once it is mixed
        self.assertEqual(sorted(set(s.cleaned)), list("abcdefg"))
        self.assertEqual(Fake({"b": "PF", "a": "P"}, self.out).states(), {"b": "mixed", "a": "always"})   # read back
        screen.report(s)
        self.assertEqual([x["task_id"] for x in json.loads((self.out / "mixed.json").read_text())], ["b"])

    def test_pause_and_continue(self):
        s = Fake({"a": "PPPP", "b": "PPPP"}, self.out)
        real = s.attempt
        def once(t, n):
            (self.out / "pause").touch()
            return real(t, n)
        s.attempt = once
        self.assertEqual(s.run(1), "paused"); self.assertEqual(len(s.calls), 1); self.assertEqual(s.cleaned, [])
        (self.out / "pause").unlink()
        with (self.out / "results.jsonl").open("a") as f:
            f.write('{"task_id": "a", "resol')                              # the power went out
        s = Fake({"a": "PPPP", "b": "PPPP"}, self.out)
        self.assertIsNone(s.run(2)); self.assertNotIn(("a", 0), s.calls)
        self.assertEqual(set(Fake({"a": "", "b": ""}, self.out).states().values()), {"always"})

    def test_a_dead_server_is_not_a_failure(self):
        s = Fake({"a": "PPPP"}, self.out); s.dead = True
        self.assertEqual(s.run(2), "server"); self.assertEqual(s.log.tries["a"], [])

    def test_many_errors_stop_the_run(self):
        s = Fake({str(i): "EE" for i in range(20)}, self.out)
        self.assertIn("in a row", s.run(1)); self.assertLess(len(s.calls), 8)

    def test_families_limit_and_target(self):
        prior = [{"task_id": f"fam-{i}", "resolved": True} for i in (90, 91, 92, 93)]
        s = Fake({"fam-1": "P", "x": "P"}, self.out, prior=prior); s.run(1)
        self.assertEqual({t for t, _ in s.calls}, {"x"})                      # enough of its kind always pass
        s = Fake({f"n{i}": "P" for i in range(9)}, self.out / "l", limit=2) if (self.out / "l").mkdir() is None else None
        s.run(1); self.assertEqual(s.done(), 2)
        (self.out / "t").mkdir(); s = Fake({f"m{i}": "PF" for i in range(30)}, self.out / "t", target=3)
        s.run(1); self.assertGreaterEqual(s.mixed(), 3); self.assertLess(s.mixed(), 9)

    def test_plan(self):
        plan = json.loads((screen.HERE / "ultraterminal_screen.json").read_text()); ids = [t["id"] for t in plan["tasks"]]
        self.assertEqual(len(ids), len(set(ids))); self.assertGreater(len(ids), plan["main"])
        self.assertFalse(set(ids) & set(json.loads((screen.HERE / "ultraterminal_trial.json").read_text())["tasks"]))
        self.assertFalse(set(ids) & set(plan["held_out_elsewhere"]))
        self.assertAlmostEqual(sum(screen.split(i) == "test" for i in ids) / len(ids), .2, delta=.05)


if __name__ == "__main__":
    unittest.main()
