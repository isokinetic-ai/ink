import json
from pathlib import Path
import runpy
import tempfile
import unittest

from curate_teacher import reject
from teacher_curriculum import materialize


class TeacherTests(unittest.TestCase):
    def test_grading_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"tasks"
            materialize(root)
            families = {}
            seen = set()
            for split, count in (("train", 400), ("audit", 80)):
                folders = list((root/split).iterdir())
                self.assertEqual(len(folders), count)
                families[split] = {d.name.split("_", 1)[1] for d in folders}
                for d in folders:
                    task = json.loads((d/"task.json").read_text())
                    spec = json.loads((d/"expected.json").read_text())
                    key = (task["prompt"], json.dumps(spec["initial"], sort_keys=True))
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    workspace = d/"workspace"
                    grade = runpy.run_path(str(d/"verify.py"))["grade"]
                    self.assertFalse(grade(workspace, {}, "")["resolved"], d)
                    for name, value in spec["changes"].items():
                        (workspace/name).write_text(value)
                    self.assertTrue(grade(workspace, {}, "")["resolved"], d)
                    (workspace/"unexpected").touch()
                    self.assertFalse(grade(workspace, {}, "")["resolved"], d)
            self.assertFalse(families["train"] & families["audit"])

    def test_selection(self):
        tasks = {"a": {"prompt": "test"}}
        call = dict(id="1", function=dict(name="read_file", arguments='{"path":"x"}'))
        result = dict(tool_call_id="1", name="read_file", code="{}")
        trace = dict(task_id="a", prompt="test", eval=dict(resolved=True),
                     summary=dict(exit_reason="completed", tool_errors_count=0),
                     tool_schema_json=json.dumps([dict(function=dict(name=n)) for n in ("read_file", "eval_python")]),
                     turns=[dict(finish_reason="tool_calls", tool_results=[result])],
                     full_messages=[dict(role="user", content="test"), dict(role="assistant", tool_calls=[call]),
                                    dict(role="tool", name="read_file", tool_call_id="1", content="ok"),
                                    dict(role="assistant", content="done")])
        self.assertIsNone(reject(trace, tasks))
        with self.assertRaises(ValueError):
            reject(trace, {})
        result["tool_call_id"] = "2"
        self.assertEqual(reject(trace, tasks), "linkage")
        result["truncated"] = True
        self.assertEqual(reject(trace, tasks), "bad_result")
        trace["summary"]["tool_errors_count"] = 1
        self.assertEqual(reject(trace, tasks), "recovery")
