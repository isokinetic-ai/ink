import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from trace_compare import build


class TraceReviews(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "reviews.jsonl"
        self.rows = [dict(task="fix", rollout=0, model="X100", effort="low", passed=False),
                     dict(task="fix", rollout=1, model="X100", effort="low", passed=True)]
        build(self.root, self.rows)
        self.fail, self.ok = self.labels()
        self.fail.update(reviewed=True, manual="read_loop", effective="read_loop",
                         note="Turn 3\n</script><img> 🖋")
        self.ok.update(reviewed=True, note="Good recovery")

    def labels(self):
        return [json.loads(line) for line in (self.root / "labels.jsonl").read_text().splitlines()]

    def rebuild(self, *records):
        self.source.write_text("".join(json.dumps(row) + "\n" for row in records))
        return build(self.root, self.rows, reviews=self.source)

    def test_round_trip(self):
        page = self.rebuild(self.ok, self.fail)
        self.assertEqual(self.labels(), [self.fail, self.ok])
        self.assertNotIn("</script><img>", page.read_text())
        totals = json.loads((self.root / "failures.json").read_text())
        self.assertEqual(totals["groups"][0]["counts"], {"read_loop": 1})
        self.assertEqual(totals["automatic_groups"][0]["counts"], {self.fail["automatic"]: 1})
        self.assertEqual(totals["groups"][0]["attempts"], 2)
        self.assertFalse(self.rows[0]["passed"])

    def test_confirmation_and_unreviewed(self):
        self.rebuild(dict(self.fail, manual=None, note=""))
        fail, ok = self.labels()
        self.assertTrue(fail["reviewed"])
        self.assertEqual(fail["effective"], fail["automatic"])
        self.assertFalse(ok["reviewed"])

    def test_reject_invalid_snapshot_before_writing(self):
        before = self.labels()
        for bad in (self.fail, dict(self.ok, manual="timeout"), dict(self.ok, task="other"),
                    dict(self.ok, note=[]), dict(self.ok, attempt_id="stale"),
                    dict(self.fail, manual="invalid")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.rebuild(self.fail, bad) if bad is self.fail else self.rebuild(bad)
            self.assertEqual(self.labels(), before)
        self.rows[0]["seconds"] = 12
        with self.assertRaises(ValueError):
            self.rebuild(self.fail)
