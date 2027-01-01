import unittest

from trace_failures import breakdown, classify


def attempt(*calls, reason="completed", passed=False):
    turns = [dict(tool_results=[c], finish_reason="tool_calls") for c in calls]
    if reason == "completed":
        turns.append(dict(content="Done", finish_reason="stop"))
    return dict(model="X100", effort="low", passed=passed, criteria=[dict(name="behavioral test", passed=passed)],
                requests=[dict(summary=dict(exit_reason=reason), turns=turns, context_limit=8192)])


READ = dict(name="eval_js", code='console.log(fs.read("foo").content)', stdout="old")
LIST = dict(name="list_directory", code='{"path":"."}', value='[{"size":3,"name":"foo"}]')
EDIT = dict(name="eval_js", code='return fs.edit("foo", "old", "new")')
CUT = dict(name="eval_js", code="{}", error="This call was cut off after 70 tokens, so nothing ran.")


class FailureTests(unittest.TestCase):
    def assert_label(self, expected, row):
        self.assertEqual(classify(row)["category"], expected)

    def test_truncated_call_vs_output(self):
        row = attempt(READ, CUT, reason="max_turns")
        self.assert_label("truncated_tool", row)
        self.assertEqual(classify(row)["turn"], 2)
        self.assertIsNone(classify(dict(row, passed=True)))
        self.assert_label("wrong_code", attempt(CUT, EDIT))
        self.assert_label("tool_error", attempt(dict(EDIT, error="no match")))
        self.assert_label("output_limit", attempt(reason="length_truncated"))
        row = attempt(dict(EDIT, truncated=True), reason="max_turns")
        row["requests"][0]["turns"][0]["finish_reason"] = "length"
        self.assert_label("turn_limit", row)

    def test_read_loops(self):
        self.assert_label("read_loop", attempt(READ, READ, READ))
        self.assert_label("read_loop", attempt(READ, LIST, READ, dict(LIST, value='[{"name":"foo","size":3}]')))
        self.assert_label("read_loop", attempt(READ, dict(READ, read_redirect=True)))
        self.assert_label("read_loop", attempt(READ, dict(READ, repeat_hint="Repeated action")))
        self.assert_label("no_edit", attempt(READ, READ))
        self.assert_label("no_edit", attempt(READ, READ, dict(READ, stdout="changed")))
        self.assert_label("wrong_code", attempt(READ, READ, READ, EDIT))
        self.assert_label("wrong_code", attempt(EDIT, EDIT, EDIT))
        self.assert_label("unknown", attempt(*[dict(READ, truncated=True)] * 4))

    def test_context_and_errors(self):
        self.assert_label("context", dict(attempt(), error="server context_length_exceeded"))
        self.assert_label("context", dict(attempt(), error="prompt is 9102 tokens; the server context is 8192"))
        row = attempt(CUT, reason="max_turns")
        end = row["requests"][0]["turns"][0]
        end.update(prompt_tokens=8122, completion_tokens=70, finish_reason="length")
        self.assert_label("context", row)
        end["prompt_tokens"] -= 1
        self.assert_label("truncated_tool", row)
        self.assert_label("timeout", dict(row, error="episode timed out after 60s"))
        self.assert_label("run_error", dict(row, error="server unavailable"))
        self.assert_label("run_error", dict(row, criteria=[dict(passed=False, detail="Hidden test could not run.")]))
        self.assert_label("unknown", dict(row, requests=[None]))

    def test_multi_request_and_child(self):
        row = attempt(READ, EDIT)
        row["requests"] += attempt(READ)["requests"]
        row["requests"][-1]["children"] = attempt(CUT)["requests"]
        hit = classify(row)
        self.assertEqual((hit["category"], hit["request"], hit["turn"]), ("wrong_code", 1, 2))
        self.assert_label("unknown", dict(row, criteria=[]))

    def test_attempt_denominators(self):
        rows = [attempt(EDIT, passed=True), attempt(CUT), attempt(READ, READ, READ), dict(attempt(), effort="none")]
        for row in rows:
            row["failure"] = classify(row)
        low, none = breakdown([dict(attempts=rows)])
        self.assertEqual((low["attempts"], low["failures"]), (3, 2))
        self.assertEqual(low["counts"], {"read_loop": 1, "truncated_tool": 1})
        self.assertEqual((none["attempts"], none["failures"]), (1, 1))
