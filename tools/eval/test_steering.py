import unittest
from unittest.mock import Mock

from replay_steering import rollout
from score_steering import classify, summarize


class SteeringTests(unittest.TestCase):
    def test_stop_before_tool(self):
        sp = dict(model=1, think=2, end=3, tooljson=4, eos=5)
        tokens = [1, 2, 6, 7, 8, 3, 1, 9, 4, 10, 3]
        words = {6: "Let", 7: " me", 8: " edit", 9: "edit_file", 10: "{}"}
        tok, engine = Mock(), Mock()
        tok.decode.side_effect = lambda ids: "".join(words.get(i, "") for i in ids)
        engine.step.side_effect = [Mock(argmax=lambda i=i: i) for i in tokens]
        engine.hook.return_value = [0]
        result = rollout(engine, tok, sp, 0, [1], 10, trigger="phrase")
        self.assertEqual(result["applied"], 2)
        self.assertEqual(result["trigger_step"], 4)
        self.assertEqual(result["tool"], "edit_file")
        self.assertEqual([i for i, call in enumerate(engine.hook.call_args_list) if call.args], [4, 5])

    def test_no_reasoning(self):
        sp = dict(model=1, think=2, end=3, tooljson=4, eos=5)
        engine = Mock()
        engine.step.return_value.argmax.return_value = 5
        self.assertEqual(rollout(engine, Mock(), sp, 3, [1], 5, trigger="early")["applied"], 0)

    def test_score_and_pairing(self):
        args = dict(path="logging_config.py", old_text="DEBUG = True", new_text="DEBUG = False")
        row = dict(task="code_flag", tool="edit_file", call=dict(name="edit_file", args=args),
                   arm="baseline", label="repeat")
        self.assertEqual(classify(row), "correct_edit")
        args["new_text"] = "DEBUG = 100"
        self.assertEqual(classify(row), "wrong_edit")
        with self.assertRaises(ValueError):
            summarize([row, row])

    def test_cross_tool_revisits(self):
        from compare_sampling import revisits
        read = dict(name="read_file", code='{"path":"x"}')
        js = dict(name="eval_js", code="return fs.read('./x').content.split(' ')")
        edit = dict(name="edit_file", code='{"path":"x"}')
        trace = dict(turns=[dict(tool_results=[r]) for r in (read, js, edit, read)])
        self.assertEqual(revisits(trace), (3, 1))

    def test_repeated_phrases_stay_within_turn(self):
        from compare_sampling import reasoning_stats
        line = "one two three four five six seven eight "
        rows = [dict(turns=[dict(reasoning=line), dict(reasoning=line), dict(reasoning=line * 3)])]
        self.assertEqual(reasoning_stats(rows), dict(turns=3, repeated_phrase_turns=1, max_phrase_count=3))
