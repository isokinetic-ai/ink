"""Getting out of loops with a few turns from a larger model. No language model required."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from scripted_server import MockOpenAIServer

INK = Path(os.environ.get("INK_BIN") or Path(__file__).resolve().parents[2] / ".build/release/ink")


def call(name, _id=[0], **args):
    _id[0] += 1
    return {"tool_calls": [{"index": 0, "id": f"c{_id[0]}", "function": {"name": name, "arguments": json.dumps(args)}}]}


@unittest.skipUnless(INK.exists(), "run swift build -c release first")
class StuckTests(unittest.TestCase):
    def session(self, reply, turns=20, helper=True, helper_turns=None):
        """Runs ink against `reply(turns in the history, asked for the helper, messages)`. Returns the requests and the trace."""
        def handler(req):
            messages = req["messages"]
            return reply(sum(m["role"] == "assistant" for m in messages), bool(req.get("helper")), messages)

        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(handler, has_helper=helper == "server") as srv:
            work = Path(tmp) / "work"
            work.mkdir()
            for i in range(30):
                (work / f"f{i}.txt").write_text(f"file {i}")
            flags = ["--helper-server", srv.url] if helper is True else []
            if helper_turns:
                flags += ["--helper-turns", str(helper_turns)]
            subprocess.run([str(INK), "--server", srv.url, "--dir", str(work), "--max-turns", str(turns), "--trace", f"{tmp}/t.json", *flags, "-p", "Go."],
                           capture_output=True, text=True, timeout=60, check=True)
            trace = json.loads((Path(tmp) / "t.json").read_text())
            requests = list(srv.requests)
        for r in requests:
            self.check(r["messages"])
        return requests, trace

    def check(self, messages):
        """Every call is followed by its result, or the chat template refuses the history."""
        waiting = []
        for m in messages:
            if m["role"] == "tool":
                self.assertIn(m["tool_call_id"], waiting)
                waiting.remove(m["tool_call_id"])
            else:
                self.assertEqual(waiting, [])
                waiting = [c["id"] for c in m.get("tool_calls") or []]
        self.assertEqual(waiting, [])

    @staticmethod
    def helped(requests):
        return [i for i, r in enumerate(requests) if r.get("helper")]

    def test_the_helper_gets_the_history_without_the_copies(self):
        def reply(n, helper, messages):
            if any("write_file" in json.dumps(m.get("tool_calls") or "") for m in messages):
                return {"content": "done"}
            if helper:
                return call("write_file", path="new.txt", content="x")
            return call("list_directory", path=".") if n == 0 else call("read_file", path="f1.txt")
        requests, trace = self.session(reply)
        self.assertEqual(self.helped(requests)[0], 4)               # after the third copy
        before, after = requests[1]["messages"], requests[4]["messages"]
        self.assertEqual(after[:len(before)], before)               # the server still has this start in its cache
        self.assertIn("You already made this call 3 times", after[-1]["content"])
        self.assertNotIn("already made", json.dumps(after[:-1]))
        self.assertEqual(sum(m["role"] == "assistant" for m in after), 2)
        self.assertEqual(trace["summary"]["exit_reason"], "completed")
        self.assertEqual(trace["summary"]["helper_calls"], 1)
        self.assertTrue(trace["turns"][4]["helped"])
        self.assertGreater(len(trace["full_messages"]), len(trace["messages"]))     # the trace keeps what was cut

    def test_it_hands_back_and_helps_longer_the_next_time(self):
        def reply(n, helper, messages):
            return call("read_file", path=f"f{n}.txt") if helper else call("read_file", path="f0.txt")
        requests, trace = self.session(reply, turns=20, helper_turns=2)
        runs, last = [], None
        for i in self.helped(requests):
            if last == i - 1:
                runs[-1] += 1
            else:
                runs.append(1)
            last = i
        self.assertEqual(runs[:2], [2, 4])
        self.assertFalse(requests[self.helped(requests)[1] + 1].get("helper"))

    def test_normal_work_never_calls_it(self):
        def edit_and_test(n, helper, messages):     # the same command again and again, but its result changes
            if n >= 16:
                return {"content": "done"}
            return call("write_file", path="f0.txt", content=f"version {n}") if n % 2 == 0 else call("read_file", path="f0.txt")
        for reply in (edit_and_test, lambda n, h, m: call("read_file", path=f"f{n}.txt") if n < 16 else {"content": "done"}):
            requests, trace = self.session(reply)
            self.assertEqual(self.helped(requests), [])
            self.assertIsNone(trace["summary"].get("helper_calls"))

    def test_the_same_error_from_different_calls(self):
        def reply(n, helper, messages):
            return {"content": "done"} if helper else call("read_file", path="missing.txt", offset=n + 1)
        requests, trace = self.session(reply)
        self.assertEqual(self.helped(requests), [4])
        self.assertEqual(sum(m["role"] == "assistant" for m in requests[4]["messages"]), 4)     # different calls stay
        self.assertIn("Several calls gave this same result", requests[4]["messages"][-1]["content"])

    def test_the_servers_own_helper_is_used_without_any_option(self):
        requests, trace = self.session(lambda n, helper, m: {"content": "done"} if helper else call("read_file", path="f1.txt"), helper="server")
        self.assertEqual(self.helped(requests), [3])
        self.assertEqual(trace["summary"]["exit_reason"], "completed")

    def test_a_reply_cut_off_at_the_limit(self):
        for part in ({"reasoning": "Wait, " * 50, "content": ""}, call("write_file", path="new.txt", content="x")):
            requests, trace = self.session(lambda n, helper, m: {"content": "done"} if helper else {**part, "finish_reason": "length"})
            self.assertEqual(self.helped(requests), [1])
            self.assertEqual(trace["summary"]["exit_reason"], "completed")

    def test_a_thought_that_loops(self):
        loop = "First I look at the table.\n" + "Try: 6 + 3 = 5? no.\n\n" * 40
        def reply(n, helper, messages):
            return {"content": "done"} if helper else {**call("read_file", path=f"f{n}.txt"), "reasoning": loop if n == 1 else "Next file."}
        requests, trace = self.session(reply)
        self.assertEqual(self.helped(requests), [2])
        thoughts = [m.get("reasoning_content") for m in requests[2]["messages"] if m["role"] == "assistant"]
        self.assertEqual(thoughts[1].count("Try:"), 1)      # or every later thought would copy it
        self.assertIn("First I look at the table.", thoughts[1])
        self.assertEqual(trace["full_messages"][4]["reasoning_content"].count("Try:"), 40)

    def test_without_a_helper_nothing_changes(self):
        requests, trace = self.session(lambda n, h, m: call("read_file", path="f1.txt"), turns=8, helper=False)
        self.assertEqual(len(requests), 8)
        self.assertEqual(sum(m["role"] == "assistant" for m in requests[-1]["messages"]), 7)


if __name__ == "__main__":
    unittest.main()
