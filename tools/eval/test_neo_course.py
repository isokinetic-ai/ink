import json
import tempfile
import unittest
from pathlib import Path

from neo_curriculum import exercises, materialize
from suites.automation import _run_python_verifier, _stage_workspace, load_automation_tasks
from run_neo_course import check_experiment, check_rollouts, scores


class NeoCourseTests(unittest.TestCase):
    def test_all_exercises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            materialize(root)
            seen = set()
            for split, tasks in exercises().items():
                self.assertFalse(seen.intersection(tasks))
                seen.update(tasks)
                specs = load_automation_tasks(tasks_dir=root / split)
                self.assertEqual({t.task_id for t in specs}, set(tasks))
                self.assertEqual({t.category for t in specs}, {"auto", "code"})
                for task in specs:
                    with self.subTest(task=task.task_id):
                        work = root / task.task_id
                        work.mkdir()
                        _stage_workspace(task, work)
                        verify = Path(task.metadata["verify_py"])

                        def passed():
                            return _run_python_verifier(verify, work, {}, "")["resolved"]

                        self.assertFalse(passed())
                        for file, content in tasks[task.task_id][2].items():
                            (work / file).write_text(content)
                        self.assertTrue(passed())
                        (work / "unexpected").write_text("oops")
                        self.assertFalse(passed())
                        (work / "unexpected").unlink()
                        (work / file).write_text("invalid !")
                        self.assertFalse(passed())

    def test_resume_and_rollouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "experiment"
            prompt = Path(tmp) / "prompt.txt"
            prompt.write_text("first")
            check_experiment(root, prompt)
            check_experiment(root, prompt)
            with self.assertRaises(ValueError):
                check_experiment(root, prompt, ["--native-files"])
            prompt.write_text("different")
            with self.assertRaises(ValueError):
                check_experiment(root, prompt)

            rows = [dict(task_id=name, eval=dict(rollout=i))
                    for name in exercises()["train1"] for i in range(2)]
            traces = root / "traces.jsonl"
            traces.write_text("".join(json.dumps(row) + "\n" for row in rows))
            check_rollouts(root, "train1")
            rows[-1] = rows[0]
            traces.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(ValueError):
                check_rollouts(root, "train1")

    def test_compare_prefers_solves_then_balance(self):
        from compare_neo_tools import choose
        results = {k: dict(solved=4, code=2, automation=2, errors=1, tokens=90)
                   for k in ("base", "files", "repeats", "both")}
        results["files"].update(code=4, automation=0, errors=0)
        results["both"].update(tokens=80)
        self.assertEqual(choose(results), "both")
        results["repeats"].update(solved=5, code=3)
        self.assertEqual(choose(results), "repeats")

    def test_domain_scores_and_task_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [dict(task_id=task, resolved=task.startswith("code_"), reward=0,
                         harness_summary=dict(exit_reason="completed", tool_calls_count=2,
                                              tool_errors_count=1, total_completion_tokens=100))
                    for task in exercises()["dev"]]
            path = root / "results.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            code, auto = scores(root, "dev")
            self.assertEqual((code["resolved"], auto["resolved"]), (3, 0))
            self.assertEqual(code["errors"], 3)
            with self.assertRaises(ValueError):
                scores(root, "audit")
