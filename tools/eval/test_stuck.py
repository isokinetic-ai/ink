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
    def session(self, reply, turns=20, helper=True, helper_turns=None, options=()):
        """Runs ink against `reply(turns in the history, asked for the helper, messages)`. Returns the requests and the trace."""
        def handler(req):
            messages = req["messages"]
            args = sum(m["role"] == "assistant" for m in messages), bool(req.get("helper")), messages
            return reply(*args, req) if reply.__code__.co_argcount == 4 else reply(*args)

        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(handler, has_helper=helper == "server") as srv:
            work = Path(tmp) / "work"
            work.mkdir()
            for i in range(30):
                (work / f"f{i}.txt").write_text(f"file {i}")
            flags = ["--helper-server", srv.url] if helper is True else []
            if helper_turns:
                flags += ["--helper-turns", str(helper_turns)]
            flags += options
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

    def test_an_unsure_turn_is_written_again_before_its_call_runs(self):
        def reply(n, helper, messages):
            if n == 2:
                return {"content": "done"}
            if n == 1 and not helper:
                return {**call("write_file", path="wrong.txt", content="x"), "usage": {"unsure_tokens": 30}}
            return {**call("write_file", path=f"right{n}.txt", content="x"), "usage": {"unsure_tokens": 99 if helper else 29}}
        requests, trace = self.session(reply, options=["--helper-unsure", "30"])
        self.assertEqual(self.helped(requests), [2])                                    # the helper's own doubt doesn't count
        self.assertEqual(requests[2]["messages"], requests[1]["messages"])              # nothing of the dropped turn is left
        self.assertNotIn("wrong.txt", json.dumps(requests[-1]["messages"]))
        self.assertEqual([t.get("dropped") for t in trace["turns"]], [None, "unsure", None, None])
        self.assertEqual([t.get("unsure_tokens") for t in trace["turns"]], [29, 30, 99, None])
        self.assertEqual(trace["turns"][1]["tool_results"], [])
        self.assertEqual(trace["summary"]["helper_calls"], 1)
        requests, trace = self.session(reply)       # only when asked to
        self.assertEqual(self.helped(requests), [])

    def test_the_helper_only_thinks(self):
        asked = []
        def handler(n, helper, messages, req):
            asked.append((helper, req.get("stop_after_thought"), req.get("continue_thought")))
            if n >= 2 and not req.get("continue_thought"):
                return {"content": "done"}
            if helper:
                return {"reasoning": "Better plan.", "content": "", "finish_reason": "thought"}
            if req.get("continue_thought"):
                self.assertEqual({k: v for k, v in messages[-1].items() if k != "role"}, {"reasoning_content": "Better plan."})
                return call("read_file", path="f1.txt")
            return {"reasoning": "Bad plan.", "content": "", "finish_reason": "thought", "usage": {"unsure_tokens": 20}} if n == 1 else call("read_file", path="f0.txt")
        requests, trace = self.session(handler, options=["--helper-unsure", "15", "--helper-thinks"])
        self.assertEqual(asked, [(False, 15, None), (False, 15, None), (True, True, None), (False, None, True), (False, 15, None)])
        self.assertEqual(requests[2]["messages"], requests[1]["messages"])
        last = [m for m in requests[4]["messages"] if m["role"] == "assistant"][-1]
        self.assertEqual(last["reasoning_content"], "Better plan.")
        self.assertEqual(last["tool_calls"][0]["function"]["name"], "read_file")
        self.assertNotIn("Bad plan", json.dumps(requests[4]["messages"]))
        self.assertEqual([(t["turn"], t.get("dropped"), t.get("helped")) for t in trace["turns"]],
                         [(1, None, None), (2, "unsure", None), (2, None, True), (2, None, None), (3, None, None)])
        self.assertEqual(trace["summary"]["helper_calls"], 1)
        self.assertEqual(trace["summary"]["exit_reason"], "completed")

    def test_the_helper_starts_and_hands_over(self):
        reply = lambda n, helper, m: {"content": "done"} if n == 6 else call("read_file", path=f"f{n}.txt")
        requests, trace = self.session(reply, options=["--helper-first", "3"])
        self.assertEqual(self.helped(requests), [0, 1, 2])
        self.assertEqual([t.get("helped") for t in trace["turns"]], [True] * 3 + [None] * 4)
        requests, _ = self.session(reply, helper=False, options=["--helper-first", "3"])       # without one, nothing changes
        self.assertEqual(self.helped(requests), [])

    def test_random_drops_for_comparison(self):
        reply = lambda n, helper, m: {"content": "done"} if n == 6 else call("read_file", path=f"f{n}.txt")
        requests, trace = self.session(reply, options=["--helper-random", "1000"])      # certain with 35 tokens per turn
        self.assertEqual(self.helped(requests), [1, 3, 5, 7, 9, 11, 13])
        self.assertEqual([t.get("dropped") for t in trace["turns"]], ["random", None] * 7)

    def test_without_a_larger_model_an_unsure_turn_stays(self):
        reply = lambda n, h, m: {"content": "done"} if n else {**call("read_file", path="f1.txt"), "usage": {"unsure_tokens": 50}}
        requests, trace = self.session(reply, helper=False, options=["--helper-unsure", "30"])
        self.assertEqual(len(requests), 2)

    def test_without_a_helper_nothing_changes(self):
        requests, trace = self.session(lambda n, h, m: call("read_file", path="f1.txt"), turns=8, helper=False)
        self.assertEqual(len(requests), 8)
        self.assertEqual(sum(m["role"] == "assistant" for m in requests[-1]["messages"]), 7)


if __name__ == "__main__":
    unittest.main()
