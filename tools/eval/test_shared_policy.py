import json
import tempfile
import unittest
from pathlib import Path

from shared_policy import checked_metrics, curate, improves, propose
from overnight_loop import parse_args


def score(n, reward=0.5):
    return dict(resolved=n, resolve_rate=n / 6, mean_reward=reward,
                per_task={str(i): {} for i in range(6)})


class SharedPolicyTests(unittest.TestCase):
    def test_neo(self):
        args = parse_args(["--neo"])
        self.assertIsNone(args.dspark)
        self.assertTrue(args.reopt_prompt)
        self.assertTrue(args.model.name.endswith("Neo-2GB.gguf"))

    def test_paired_gate(self):
        base = (score(2), score(6))
        self.assertFalse(improves(base, base, .83))
        self.assertFalse(improves(base, (score(3), score(5)), .83))
        self.assertFalse(improves(base, (score(3), score(6, .4)), .83))
        self.assertTrue(improves(base, (score(3), score(6)), .83))
        with self.assertRaises(ValueError):
            improves(base, (dict(score(3), per_task={}), score(6)), .83)

    def test_training_tasks(self):
        from suites.automation import load_automation_tasks, _stage_workspace, _run_python_verifier
        pack = Path(__file__).parent / "tasks/shared_train"
        tasks = load_automation_tasks(tasks_dir=pack)
        self.assertEqual(len(tasks), 2)
        for task in tasks:
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                _stage_workspace(task, ws)
                verifier = Path(task.metadata["verify_py"])
                self.assertFalse(_run_python_verifier(verifier, ws, {}, "")["resolved"])
                if task.task_id == "shared_handoff":
                    (ws / "open.txt").write_text("app-3\nops-7\n")
                else:
                    settings = ws / "settings.json"
                    data = json.loads(settings.read_text())
                    data["worker"]["retries"] = 4
                    settings.write_text(json.dumps(data))
                self.assertTrue(_run_python_verifier(verifier, ws, {}, "")["resolved"])

    def test_data_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                checked_metrics(root, 1)
            trace = dict(task_id="training", summary=dict(exit_reason="completed"),
                         messages=[dict(role="tool", content="ERROR: ModuleNotFoundError: No module named SECRET")],
                         eval=dict(resolved=False, reward=0))
            (root / "traces.jsonl").write_text(json.dumps(trace) + "\n")
            hint = propose(root, "")
            self.assertIn("standard library", hint)
            self.assertNotIn("SECRET", hint)
            self.assertEqual(hint, propose(root, hint))
            self.assertEqual("", propose(root, "", {hint}))
            self.assertEqual(curate([root], [score(2)], root / "train", "grpo"), 0)
            with self.assertRaises(ValueError):
                curate([root], [{"per_task": {"training": {}}}], root / "train", "sft")
