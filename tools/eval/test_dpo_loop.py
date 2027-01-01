import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dpo_loop import matched, report, restore_split, split_tasks, run, MODELS


def task(name, prompt):
    return SimpleNamespace(task_id=name, metadata=dict(conversation=[prompt], source_dir=name))


class LoopTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tasks = [task("a", "one"), task("b", "one "), task("c", "two")]

    def test_split(self):
        split = split_tasks(self.tasks, 7, .2)
        self.assertEqual(split, split_tasks(reversed(self.tasks), 7, .2))
        self.assertEqual("a" in split["train"], "b" in split["train"])
        with self.assertRaises(ValueError):
            split_tasks(self.tasks[:2], 7, .2)
        path = self.root / "split.json"
        tasks = {t.task_id: t for t in self.tasks}
        path.write_text(json.dumps(split))
        self.assertEqual(restore_split(path, tasks), split)
        for train in [["a", "c"], ["a", "b", "b"], ["a"]]:
            path.write_text(json.dumps(dict(train=train, heldout=["b"])))
            with self.assertRaises(ValueError):
                restore_split(path, tasks)

    def test_paired_results(self):
        for model in MODELS:
            folder = self.root / model
            folder.mkdir()
            rows = [dict(model=model + ("-DPO" if adapted else ""), effort="none", task="x",
                         rollout=i, passed=bool((i + adapted) % 2), error="timeout" if i == 2 else None,
                         seconds=5 - adapted, tokens=dict(total=40 + 2 * adapted))
                    for adapted in (0, 1) for i in range(3)]
            (folder / "episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in reversed(rows)))
            with self.assertRaises(ValueError):
                list(matched(rows * 2, model, "none", ["x"], 3))
        report(self.root, ["x"], ["none"], 4)
        summary = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(len(summary), 2)
        for s in summary:
            self.assertEqual((s["gains"], s["regressions"], s["errors"]), (1, 1, 2))
            self.assertEqual((s["delta_pp"], s["delta_seconds"], s["delta_tokens"]), (0, -1, 2))
        self.assertIn("X125/traces.html#", (self.root / "report.md").read_text())

    @patch("dpo_loop.report")
    @patch("dpo_loop.subprocess.run")
    @patch("dpo_loop.pairs")
    @patch("dpo_loop.exports")
    def test_reviewed_source_excludes_holdout(self, exports, pairs, execute, summary):
        exports.return_value = self.tasks
        pairs.return_value = [dict(task_id=t.task_id, prompt=[dict(role="user", content=t.metadata["conversation"][0])],
                                   chosen=[]) for t in self.tasks]
        args = SimpleNamespace(tasks_dir=[], train_base="X100", models_dir=None, out=self.root / "run", seed=42, holdout=.2, split=None,
                               split_only=False, run=self.root, reviews=self.root / "reviews.jsonl",
                               efforts=["low"], rollouts=1, max_tokens=40, max_turns=2, ctx=8192,
                               mlx_python="python", steps=1, beta=.1, rank=4, alpha=8, grad_accum=1,
                               max_seq_len=1024, train_effort="low")
        run(args)
        split = json.loads((args.out / "split.json").read_text())
        exported = [json.loads(line)["task_id"] for line in (args.out / "pairs.jsonl").read_text().splitlines()]
        self.assertEqual(exported, split["train"])
        self.assertFalse(pairs.call_args.kwargs["allow_unreviewed"])
        self.assertEqual(execute.call_count, 3)
        trainer = execute.call_args_list[0].args[0]
        self.assertTrue(trainer[trainer.index("--neo-gguf")+1].endswith("Full-X100-k4.gguf"))
        for call in execute.call_args_list[1:]:
            cmd = call.args[0]
            self.assertNotIn("--harness", cmd)
            self.assertEqual(cmd[cmd.index("--tasks-dir")+1:cmd.index("--out")], split["heldout"])
