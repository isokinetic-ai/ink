import hashlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from compare_neo import check_holdout, report
from train_mlx_lora import SPECIAL_NAMES, dpo_loss_and_scale, load_preferences


class DPOTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_margin_and_gradient(self):
        loss, scale = dpo_loss_and_scale(4, 7, 3, .2)
        self.assertAlmostEqual(loss, math.log(2))
        self.assertAlmostEqual(scale, .1)
        f = lambda x: dpo_loss_and_scale(x, 7, 3, .2)[0]
        self.assertLess(f(3), loss)
        self.assertAlmostEqual((f(6.00001) - f(5.99999)) / .00002,
                               dpo_loss_and_scale(6, 7, 3, .2)[1])
        self.assertTrue(math.isfinite(f(1e6)))

    def test_pair_masks_and_limits(self):
        path = self.root / "pairs.jsonl"
        tokenizer = SimpleNamespace(encode=lambda s, **kw: list(map(ord, s)))
        sp = {name: -i for i, name in enumerate(SPECIAL_NAMES, 1)}
        row = dict(task_id="train", prompt=[dict(role="user", content="task"),
                                           dict(role="assistant", content="history")],
                   chosen=[dict(role="assistant", content="yes"), dict(role="tool", content="obs"),
                           dict(role="user", content="followup"), dict(role="assistant", content="done")],
                   rejected=[dict(role="assistant", content="no")])
        path.write_text(json.dumps(row))
        pairs, tasks, prompts = load_preferences([path], tokenizer, sp, 256, "low")
        self.assertEqual(tasks, ["train"])
        self.assertEqual(prompts, [hashlib.sha256(b"task").hexdigest()])
        self.assertEqual(["".join(chr(t) for t, m in zip(ids, mask) if m and t > 0)
                          for ids, mask in pairs[0]], ["yesdone", "no"])
        self.assertFalse(load_preferences([path], tokenizer, sp, len(pairs[0][1][0]), "low")[0])
        path.write_text(json.dumps(dict(row, rejected=[])))
        with self.assertRaises(ValueError):
            load_preferences([path], tokenizer, sp, 256, "low")

    def test_holdout(self):
        adapter = self.root / "demo.gguf"
        adapter.write_bytes(b"weights")
        Path(str(adapter)+".dpo.json").write_text(json.dumps(dict(
            task_ids=["train"], prompt_hashes=[hashlib.sha256(b"seen").hexdigest()],
            sha256=hashlib.sha256(b"weights").hexdigest())))
        def check(task, prompt):
            return check_holdout(adapter, [SimpleNamespace(task_id=task, metadata=dict(conversation=[prompt]))])
        self.assertTrue(check("new", "unseen"))
        with self.assertRaises(ValueError):
            check("train", "changed")
        with self.assertRaises(ValueError):
            check("renamed", " seen ")
        adapter.write_bytes(b"other")
        with self.assertRaises(ValueError):
            check("new", "unseen")

    def test_report_labels(self):
        labels = {"X125": "base", "X125-DPO": "adapter"}
        rows = [dict(model=k, effort="low", task="held", rollout=0, tokens=None,
                     seconds=1, passed=k.endswith("DPO"), error=None) for k in labels]
        report(rows, ["low"], 1, self.root, labels=labels)
        md = (self.root / "report.md").read_text()
        self.assertIn("X125 | X125-DPO", md)
        self.assertNotIn("X100", md)
