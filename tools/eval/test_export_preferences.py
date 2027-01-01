from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from export_preferences import actions, pairs
from trace_compare import build


class Preferences(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.reviews = self.root / "reviews.jsonl"
        self.rows = []
        self.add("X100", "low", False)
        self.add("X125", "low", True)
        self.add("X100", "high", True)
        self.add("X125", "high", True, rollout=1)
        self.review()

    def add(self, model, effort, passed, rollout=0, prompt="fix", answer=None, error=None):
        self.rows.append(dict(model=model, effort=effort, passed=passed, rollout=rollout,
                              task="task", error=error))
        path = self.root / effort / model / f"rollout_{rollout}" / "tasks/task"
        path.mkdir(parents=True)
        history = [dict(role="system", content="system")]
        with (path / "trace.requests.jsonl").open("w") as stream:
            for request in [prompt, "check"]:
                history.extend([dict(role="user", content=request),
                                dict(role="assistant", content=answer or ("yes" if passed else "no"),
                                     reasoning_content="private")])
                stream.write(json.dumps(dict(prompt=request, full_messages=history, turns=[])) + "\n")

    def review(self):
        (self.root / "episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in self.rows))
        build(self.root)
        labels = map(json.loads, (self.root / "labels.jsonl").read_text().splitlines())
        self.reviews.write_text("".join(json.dumps(dict(r, reviewed=True, manual="read_loop",
                                                       note="review secret"))+"\n"
                                        for r in labels if not r["passed"]))

    def export(self, **kwargs):
        return list(pairs(self.root, self.reviews, Counter(), **kwargs))

    def test_split(self):
        results = self.export()
        self.assertEqual(len(results), 2)
        self.assertEqual(len(self.export(axis="model")), 1)
        self.assertEqual(len(self.export(axis="effort")), 1)
        self.assertFalse(self.export(both=True))
        self.assertFalse(self.export(category="timeout"))
        row = self.export(category="read_loop")[0]
        self.assertEqual(row["metadata"]["rejected"]["effective"], "read_loop")
        self.assertEqual([m["content"] for m in row["chosen"]], ["yes", "check", "yes"])
        self.assertEqual(row["rejected"][0]["content"], "no")
        self.assertNotIn("private", json.dumps(row))
        self.assertNotIn("review secret", json.dumps(row))
        self.assertIn("private", json.dumps(self.export(reasoning=True)))
        build(self.root, reviews=self.reviews)
        self.reviews = self.root / "labels.jsonl"
        self.assertEqual(results, self.export())

    def test_exclusions(self):
        self.add("other", "low", True, prompt="different")
        self.add("error", "low", False, error="server")
        self.add("same", "low", True, answer="no")
        self.add("missing", "low", True)
        (self.root / "low/missing/rollout_0/tasks/task/trace.requests.jsonl").unlink()
        self.review()
        self.assertEqual(len(self.export()), 2)
        self.reviews.write_text("")
        self.assertFalse(self.export())
        automatic = self.export(allow_unreviewed=True)
        self.assertEqual(len(automatic), 2)
        self.assertFalse(automatic[0]["metadata"]["rejected"]["reviewed"])

    def test_ignore_generated_ids(self):
        def calls(uid):
            return actions([dict(role="assistant", tool_calls=[dict(id=uid, function=dict(name="read"))]),
                            dict(role="tool", content=uid)])
        self.assertEqual(calls("1"), calls("2"))
