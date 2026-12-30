"""Trimming the history of long sessions. No language model required."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripted_server import MockOpenAIServer

INK = Path(os.environ.get("INK_BIN") or Path(__file__).resolve().parents[2] / ".build/release/ink")
LIMIT = 8000


def size(messages):
    return sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "")) + len(m.get("reasoning_content") or "") for m in messages)


def call(name, args, thought="Next I look at one more file."):
    return {"reasoning": thought, "tool_calls": [{"index": 0, "id": f"c{call.n()}", "function": {"name": name, "arguments": json.dumps(args)}}]}


call.count = 0
def _next():
    call.count += 1
    return call.count
call.n = _next


@unittest.skipUnless(INK.exists(), "run swift build -c release first")
class CompactionTests(unittest.TestCase):
    asked = None    # the messages of each request for facts

    def session(self, reply, prompts=("Sum up the files.",), speed=lambda n: 20.0, flags=(), limit=LIMIT, report=True, native=True, facts=lambda messages: {"error": {"message": "no"}}):
        """Runs ink against `reply(number, messages)`. Returns every request's messages and stderr."""
        def handler(req):
            messages = req["messages"]
            if "response_format" in req:
                srv.requests.pop()      # the numbers below count only the model's turns
                self.asked.append(req)
                return facts(messages)
            n = len(srv.requests) - 1
            response = reply(n, messages)
            if report:
                response.setdefault("usage", {"prompt_tokens": size(messages) // 3, "completion_tokens": 40, "completion_seconds": 40 / speed(n)})
            return response

        self.asked = []
        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(handler) as srv:
            for i in range(30):
                (Path(tmp) / f"f{i}.txt").write_text(f"file {i} " + f"word{i} " * 250)
            args = [str(INK), "--server", srv.url, "--dir", tmp, *(["--native-files"] if native else []), "--ctx", str(limit), "--max-turns", "24", *flags]
            run = subprocess.run(args if len(prompts) > 1 else [*args, "-p", prompts[0]], input="\n".join(prompts) + "\n",
                                 capture_output=True, text=True, timeout=60)
            requests = [r["messages"] for r in srv.requests]
        for messages in requests:
            self.check(messages)
        return requests, run

    def check(self, messages):
        """A history the chat template accepts: every tool result right after the call it answers."""
        self.assertEqual([m["role"] for m in messages[:2]], ["system", "user"])
        open_calls = []
        for m in messages[2:]:
            if m["role"] == "tool":
                self.assertIn(m["tool_call_id"], open_calls)
                open_calls.remove(m["tool_call_id"])
            else:
                self.assertEqual(open_calls, [])
                open_calls = [c["id"] for c in m.get("tool_calls") or []]
        self.assertEqual(open_calls, [])

    @staticmethod
    def paths(messages):
        return [json.loads(c["function"]["arguments"])["path"] for m in messages for c in m.get("tool_calls") or []]

    def test_short_sessions_are_left_alone(self):
        requests, _ = self.session(lambda n, m: call("read_file", {"path": f"f{n}.txt"}) if n < 5 else {"content": "done"})
        for before, after in zip(requests, requests[1:]):
            self.assertEqual(after[:len(before)], before)   # only appended, so the server's cache stays valid
        self.assertEqual(self.asked, [])

    def test_the_model_notes_facts_before_results_go(self):
        def facts(messages):
            self.assertIn("Write down every fact", messages[-1]["content"])
            read = [m["content"].split(":")[0] for m in messages if m["role"] == "tool" and "word" in m["content"]]
            return {"content": " " + json.dumps({"facts": [f"{f}: seen in round {len(self.asked)}" for f in read], "left_to_do": f"round {len(self.asked)}"})}
        requests, run = self.session(lambda n, m: call("read_file", {"path": f"f{n}.txt"}) if n < 29 else {"content": "done"},
                                     flags=("--max-turns", "40"), facts=facts)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertGreater(len(self.asked), 1)
        self.assertEqual(run.stderr.count("[history trimmed: "), len(self.asked))
        self.assertLess(max(map(size, requests)) / 3, LIMIT)
        for req in self.asked:      # the request repeats the last one's history, so the server's cache fits
            self.assertTrue(req["response_only"])
            self.assertIn(req["messages"][:-3], [r[:len(req["messages"]) - 3] for r in requests])
        last = requests[-1]
        notes = [m["content"] for m in last if m["role"] == "assistant" and "Left to do" in (m.get("content") or "")]
        self.assertEqual(len(notes), 1)                             # replaced, not repeated
        self.assertIn(f"Left to do: round {len(self.asked)}", notes[0])
        for i in range(20):                                         # facts of every trim are kept, once
            self.assertEqual(notes[0].count(f"- f{i}.txt: seen in round "), 1, notes[0])
        self.assertEqual([m["content"][:12] for m in last if m["role"] == "user"], ["Sum up the f", "Older tool r", "Older tool r"])

    def test_notes_cut_off_at_the_limit_still_count(self):
        def facts(messages):
            return {"content": '{"facts": ["the code is 42", "the \\"name\\" is Ada", "half a fa', "finish_reason": "length"}
        requests, run = self.session(lambda n, m: call("read_file", {"path": f"f{n}.txt"}) if n < 16 else {"content": "done"}, facts=facts)
        text = "\n".join(m.get("content") or "" for m in requests[-1])
        self.assertIn('- the code is 42\n- the "name" is Ada', text)
        self.assertNotIn("half a fa", text)

    def test_earlier_steps_keep_their_calls_and_thoughts(self):
        def reply(n, messages):
            if n == 29:
                return {"content": "done"}
            return call("read_file", {"path": f"f{n}.txt"}, thought=f"The file says word{n - 1}." if n else "I start with the first.")
        requests, run = self.session(reply, flags=("--max-turns", "40"))
        self.assertGreater(run.stderr.count("[history trimmed: "), 1, run.stderr)
        last = requests[-1]
        paths = self.paths(last)
        self.assertEqual(paths, [f"f{i}.txt" for i in range(29 - len(paths), 29)])
        text = json.dumps(last)
        for i in range(28):         # each finding is in the turn after its step, or beside it in the list
            self.assertIn(f"The file says word{i}.", text)
        for i in range(29 - len(paths)):
            self.assertIn(f"- Read f{i}.txt. You noted: The file says word{i}.", last[1]["content"])
        self.assertIn("word28 word28", last[-1]["content"])

    def test_slow_replies_bring_the_trim_early(self):
        def run(speed):
            return self.session(lambda n, m: call("read_file", {"path": f"f{n}.txt"}) if n < 15 else {"content": "done"},
                                speed=speed, limit=32768)[1].stderr
        self.assertNotIn("trimmed", run(lambda n: 20.0))
        self.assertEqual(run(lambda n: 20.0 if n < 12 else 11.0).count("history trimmed"), 1)

    def test_a_trim_that_does_not_help_is_not_repeated(self):
        def trims(speed):
            return self.session(lambda n, m: call("read_file", {"path": f"f{n}.txt"}) if n < 22 else {"content": "done"},
                                speed=speed, limit=32768)[1].stderr.count("history trimmed")
        # Slow because of something else, such as other sessions on the same server: one try, not one every three turns.
        self.assertEqual(trims(lambda n: 20.0 if n < 9 else 8.0), 1)
        with mock.patch.dict(os.environ, INK_TRIM_SLOW="0"):
            self.assertEqual(trims(lambda n: 20.0 if n < 9 else 8.0), 0)

    def test_a_rejected_prompt_is_trimmed_and_sent_again(self):
        def reply(n, messages):
            if size(messages) > 9000:
                return {"error": {"type": "context_length_exceeded", "message": "prompt is too long"}}
            return call("read_file", {"path": f"f{n}.txt"}) if n < 9 else {"content": "done"}
        requests, run = self.session(reply, report=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("[history trimmed: ", run.stderr)

    def test_a_server_without_token_counts(self):
        def reply(n, messages):
            response = call("read_file", {"path": f"f{n}.txt"}) if n < 20 else {"content": "done"}
            return {**response, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
        requests, run = self.session(reply, report=False)
        self.assertIn("[history trimmed: ", run.stderr)
        self.assertLess(max(map(size, requests)) / 3, LIMIT)

    def test_javascript_code_can_still_prune(self):
        def reply(n, messages):
            if n == 20:
                return {"content": "done"}
            code = "transcript.prune([2, 3])" if n == 3 else f"return fs.read('f{n}.txt')"
            return call("eval_js", {"code": code})
        requests, run = self.session(reply, prompts=("First.", "Second."), native=False)
        self.assertIn("[history trimmed: ", run.stderr)
        self.assertIn("- First.\n  Answer: ", requests[-1][1]["content"])

    def test_the_next_request_starts_without_the_old_steps(self):
        def reply(n, messages):
            if "Second" in messages[-1]["content"]:
                return {"content": "second answer"}
            return call("read_file", {"path": f"f{n}.txt"}) if n < 8 else {"content": "The total is 42."}
        requests, run = self.session(reply, prompts=("First job.", "Second job."))
        last = requests[-1]
        self.assertEqual([m["role"] for m in last], ["system", "user", "assistant", "user"])
        self.assertIn("Everything in it is finished.\n- First job.\n  Answer: The total is 42.", last[1]["content"])
        self.assertEqual(len(last), 4, run.stderr)
        self.assertTrue(last[3]["content"].startswith("Second job.\n\nFiles in the current folder:"))

    def test_answers_to_many_short_questions_are_kept(self):
        def reply(n, messages):
            return {"reasoning": "hm " * 300, "content": f"The code of item {n} is {n * 7919}."}
        prompts = [f"What is the code of item {i}?" for i in range(70)]
        requests, run = self.session(reply, prompts=prompts)
        text = json.dumps(requests[-1])
        self.assertEqual([i for i in range(69) if f"The code of item {i} is {i * 7919}." not in text], [])

    def trims(self, limit, reads, facts, turns):
        """How many turns were trimmed when every one of them reads several files."""
        def reply(n, messages):
            if n == turns:
                return {"content": "done"}
            step = call("read_file", {"path": f"f{n % 30}.txt"}, thought="I think about it. " * 15)
            step["tool_calls"] += [{**call("read_file", {"path": f"f{(n + k) % 30}.txt"})["tool_calls"][0], "index": k} for k in range(1, reads)]
            return step
        notes = {"content": json.dumps({"facts": [f"topic {i}: " + "detail " * (facts[1] // 7) for i in range(facts[0])], "left_to_do": "more"})}
        _, run = self.session(reply, flags=("--max-turns", "80"), limit=limit, facts=lambda messages: notes)
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stderr.count("[history trimmed: ")

    def test_a_trim_makes_room_for_several_steps(self):
        trims = self.trims(LIMIT, reads=3, facts=(10, 90), turns=24)
        self.assertGreater(trims, 1)
        self.assertLessEqual(trims, 15)     # 18 when a trim could leave more than half of the context filled

    def test_large_results_and_notes_in_the_normal_context(self):
        trims = self.trims(32768, reads=4, facts=(28, 280), turns=60)
        self.assertGreater(trims, 1)
        self.assertLessEqual(trims, 15)

    def test_it_can_be_turned_off(self):
        requests, run = self.session(lambda n, m: call("read_file", {"path": f"f{n}.txt"}) if n < 20 else {"content": "done"},
                                     flags=("--keep-history",))
        self.assertNotIn("trimmed", run.stderr)
        self.assertEqual(requests[-1][:len(requests[-2])], requests[-2])


if __name__ == "__main__":
    unittest.main()
