import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_neo import exports, report, usage


class NeoComparisonTests(unittest.TestCase):
    def test_all_prompts_and_child_tokens_count_once(self):
        def trace(prompt, tokens):
            return dict(prompt=prompt, transport=dict(reasoning_effort="low"),
                        summary=dict(total_prompt_tokens=tokens, total_cached_tokens=2,
                                     total_completion_tokens=5))

        with TemporaryDirectory() as name:
            path = Path(name) / "trace.requests.jsonl"
            a, b = trace("one", 10), trace("two", 20)
            a["exploration_ids"] = ["abc"]
            path.write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n")
            agents = Path(str(path) + ".agents")
            agents.mkdir()
            (agents / "abc.json").write_text(json.dumps(trace("child", 30)))
            self.assertEqual(usage(path, ["one", "two"], "low"),
                             dict(prompt=60, cached=6, completion=15, total=75))
            with self.assertRaises(ValueError):
                usage(path, ["one", "two"], "high")
            with self.assertRaises(ValueError):
                usage(path, ["one", "two", "three"], "low")
            (agents / "abc.json").unlink()
            with self.assertRaises(FileNotFoundError):
                usage(path, ["one", "two"], "low")

    def test_matched_report(self):
        rows = []
        for model in ("X100", "X125"):
            for i in range(2):
                ok = model == "X125" or i == 0
                rows.append(dict(model=model, task="add", effort="low", rollout=i, passed=ok,
                                 seconds=1 + 4*i, error=None if ok else "timeout",
                                 tokens=dict(prompt=20, cached=10, completion=5, total=25) if ok else None))
        with TemporaryDirectory() as name:
            folder = Path(name)
            report(rows, ["low"], 2, folder)
            first, second = json.loads((folder / "summary.json").read_text())
            self.assertEqual(first["success_rate"], 0.5)
            self.assertEqual(first["median_pass_seconds"], 1)
            self.assertEqual(first["mean_seconds"], 3)
            self.assertEqual(first["mean_tokens"]["total"], 25)
            self.assertEqual(first["measured"], 1)
            self.assertEqual(first["errors"], 1)
            self.assertEqual(second["success_rate"], 1)
            self.assertIn("1/2", (folder / "report.md").read_text())

    def test_offline_viewer(self):
        from trace_compare import build, cases_for

        with TemporaryDirectory() as name:
            root = Path(name)
            rows = []
            for model, effort, rollout in [("X100", "none", 0), ("X125", "none", 0),
                                           ("X100", "low", 0), ("X100", "low", 1)]:
                rows.append(dict(model=model, effort=effort, task="add", rollout=rollout,
                                 trace="/old/location/trace.requests.jsonl", passed=model == "X100"))
            path = root / "none/X100/rollout_0/tasks/add/trace.requests.jsonl"
            path.parent.mkdir(parents=True)
            agents = Path(str(path) + ".agents")
            agents.mkdir()
            (agents / "abc.json").write_text(json.dumps(dict(prompt="Inspect", final_answer="child result")))
            prompt = "</script><script>alert(1)</script>"
            trace = dict(prompt=prompt, messages=["not needed"], full_messages=["private history"],
                         exploration_ids=["abc", "def"], turns=[dict(turn=1, content="hi")])
            path.write_text(json.dumps(trace) + "\n{incomplete\n" + json.dumps({"prompt": "last"}) + "\n")
            (root / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            first, second = cases_for(root, rows)
            self.assertEqual([len(g["attempts"]) for g in (first, second)], [3, 1])
            attempt = first["attempts"][0]
            self.assertEqual(attempt["requests"][0]["children"][0]["final_answer"], "child result")
            self.assertEqual(len(attempt["warnings"]), 2)
            self.assertIsNone(attempt["requests"][1])
            self.assertEqual(attempt["requests"][2]["prompt"], "last")
            self.assertTrue(first["attempts"][1]["warnings"])
            page = build(root).read_text()
            self.assertNotIn(prompt, page)
            self.assertNotIn("private history", page)
            self.assertNotIn("/old/location", page)
            self.assertIn("child result", page)
            with self.assertRaises(ValueError):
                cases_for(root, rows + [rows[0]])
            with self.assertRaises(ValueError):
                cases_for(root, [dict(rows[0], effort="../outside")])

    def test_pack_discovery(self):
        with TemporaryDirectory() as name:
            parent = Path(name)
            for number in (2, 1):
                task = parent / str(number) / "task"
                (task / "workspace").mkdir(parents=True)
                (task / "verify.py").touch()
                (task / "workspace/task.json").write_text("not an eval")
                (task / "task.json").write_text(json.dumps(dict(
                    id=f"id_{number}", category="interactive_coding", prompt="fix",
                    conversation=["fix"], hidden_tests=True)))
            self.assertEqual([t.task_id for t in exports([parent])], ["id_1", "id_2"])
            self.assertEqual(len(exports([parent / "1", parent / "2"])), 2)
            self.assertEqual(len(exports([task])), 1)
            self.assertTrue(exports([task])[0].metadata["hidden_tests"])
            with self.assertRaises(ValueError):
                exports([parent / "missing"])
