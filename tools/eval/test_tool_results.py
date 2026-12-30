"""What the model reads from requests and file tools. No language model required."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from scripted_server import MockOpenAIServer

INK = Path(os.environ.get("INK_BIN") or Path(__file__).resolve().parents[2] / ".build/release/ink")


@unittest.skipUnless(INK.exists(), "run swift build -c release first")
class ToolResultTests(unittest.TestCase):
    def run_calls(self, files, turns, *flags):
        """Runs scripted tool calls. Returns the user message, the results as the model sees them, and the final files."""
        def handler(req):
            n = sum(m["role"] == "assistant" for m in req["messages"])
            if n >= len(turns):
                return {"content": "done"}
            return {"tool_calls": [{"index": i, "id": f"c{n}_{i}", "function": {"name": name, "arguments": json.dumps(args)}}
                                   for i, (name, args) in enumerate(turns[n])]}

        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(handler) as srv:
            for name, text in files.items():
                (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / name).write_text(text)
            subprocess.run([str(INK), "--server", srv.url, "--dir", tmp, "--quiet", *flags, "-p", "Do it."],
                           check=True, timeout=30)
            messages = srv.requests[-1]["messages"]
            return (next(m["content"] for m in messages if m["role"] == "user"),
                    [m["content"] for m in messages if m["role"] == "tool"],
                    {name: (Path(tmp) / name).read_text() for name in files})

    def test_results_are_short_and_name_their_file(self):
        user, results, files = self.run_calls(
            {"a.py": "V = 7\n", "b.py": "V = 8\n", "src/c.py": "", ".hidden": "x"},
            [[("read_file", {"path": "a.py"}), ("read_file", {"path": "b.py"}), ("read_file", {"path": "src/c.py"})],
             [("list_directory", {"path": "."}), ("edit_file", {"path": "a.py", "old_text": "7", "new_text": "9"}),
              ("write_file", {"path": "d.txt", "content": "hi"})]])
        self.assertEqual(user, "Do it.\n\nFiles in the current folder:\na.py\nb.py\nsrc/c.py")
        self.assertEqual([r.strip() for r in results[:3]], ["a.py:\nV = 7", "b.py:\nV = 8", "src/c.py is empty"])
        listing = results[3].splitlines()
        self.assertTrue({"a.py", "b.py", "src/"} <= set(listing), listing)
        self.assertEqual(results[4:], ["edited a.py", "wrote d.txt"])
        self.assertEqual(files["a.py"], "V = 9\n")

    def test_a_missing_file_shows_the_folder(self):
        _, results, _ = self.run_calls({"d/order.txt": "K", "d/s/x": ""},
            [[("read_file", {"path": p}) for p in ("d/codes.txt", "nope/x.txt", "d/order.txt/x", "../x", "/etc/nothing")]
             + [("list_directory", {"path": "e"}), ("edit_file", {"path": "d/s/y", "old_text": "a", "new_text": "b"})]])
        self.assertEqual([r.removeprefix("ERROR: ") for r in results], [
            "there is no d/codes.txt. d has: order.txt, s/", "there is no nope/x.txt. The current folder has: d/",
            "there is no d/order.txt/x. d has: order.txt, s/", "path outside workspace: ../x",
            "path outside workspace: /etc/nothing", "there is no e. The current folder has: d/",
            "there is no d/s/y. d/s has: x"])

    def test_failed_edits_show_the_real_text(self):
        line = '{"web": {"limit": 3}, "jobs": {"limit": 3}}'
        code = "x = 1\n" * 400 + "def f():\n  if y:\n    return 2\n" + "z = 1\n" * 400
        _, results, files = self.run_calls(
            {"c.json": line, "m.py": code},
            [[("edit_file", {"path": "c.json", "old_text": '  "jobs": {"limit": 3}', "new_text": "x"})],
             [("edit_file", {"path": "m.py", "old_text": "def f():\n    if y:\n        return 2", "new_text": "x"})],
             [("edit_file", {"path": "m.py", "old_text": "nothing like it\nz = 1\nor this either", "new_text": "x"})]])
        self.assertIn("without the spaces", results[0])
        self.assertTrue(results[0].endswith("The file has:\n" + line), results[0])
        self.assertTrue(results[1].endswith("The file has:\ndef f():\n  if y:\n    return 2"), results[1])
        self.assertIn("Read the file and copy the text exactly.", results[2])
        self.assertLess(len(results[2]), 200)
        self.assertEqual(files, {"c.json": line, "m.py": code})

    def test_calls_that_were_cut_off(self):
        """The broken text must not stay in the history: the model copied the shape it was stored in."""
        half, call = '{"name":"write_file","args":{"content":"x = 1\\ny', lambda i, n, a: {"index": i, "id": f"c{n}{a[:3]}", "function": {"name": n, "arguments": a}}
        replies = [{"tool_calls": [call(0, "read_file", '{"path": "a"}'), call(1, "write_file", half)], "finish_reason": "length"},
                   {"tool_calls": [call(0, "eval_python", 'open("a","w").write("bad")')], "finish_reason": "length"},
                   {"tool_calls": [call(0, "edit_file", '{"path" "a"}')]},
                   {"tool_calls": [call(0, "eval_python", 'print(40 + 2)')]}]
        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(lambda req: (replies + [{"content": "done"}])[len(srv.requests) - 1]) as srv:
            (Path(tmp) / "a").write_text("A")
            subprocess.run([str(INK), "--server", srv.url, "--dir", tmp, "--quiet", "-p", "Go."], check=True, timeout=30)
            messages, left = srv.requests[-1]["messages"], (Path(tmp) / "a").read_text()
        self.assertEqual(left, "A")
        calls = [c["function"] for m in messages for c in m.get("tool_calls") or []]
        self.assertEqual([json.loads(c["arguments"]) for c in calls], [{"path": "a"}, {}, {}, {}, {"code": "print(40 + 2)"}])
        results = [m["content"] for m in messages if m["role"] == "tool"]
        self.assertEqual(results[0], "a:\nA")
        for r in results[1:3]:
            self.assertRegex(r, r"cut off after \d+ tokens, so nothing ran. Write a long file in parts: .* with eval_python, one call for each.")
        self.assertIn("not valid JSON", results[3]); self.assertIn("42", results[4])

    def test_calls_with_another_tools_fields(self):
        """Their JSON used to run as code and report success. An edit now happens; anything unclear says that nothing ran."""
        edit = {"path": "a", "old_text": "1", "new_text": "2"}
        name = "eval_python"
        _, results, files = self.run_calls({"a": "V = 1\n"}, [[(name, edit), (name, {"path": "a"}), (name, {}), (name, {"code": 5})],
                                           [(name, {"path": "b", "content": "hi"})]])
        self.assertEqual(results, ["edited a"] + [f"ERROR: {name} expects one string field named code, so nothing ran."] * 3 + ["wrote b"])
        self.assertEqual(files["a"], "V = 2\n")

    def test_files_that_cannot_be_read(self):
        """A pipe would block the harness for good, and a folder or binary file isn't text."""
        with tempfile.TemporaryDirectory() as tmp:
            os.mkfifo(Path(tmp) / "pipe"); (Path(tmp) / "bin").write_bytes(b"\xff\xfe\x00\x81"); (Path(tmp) / "d").mkdir(); (Path(tmp) / "two").write_text("a a")
            asks = [("read_file", {"path": p}) for p in ("pipe", "bin", "d")] + [("write_file", {"path": p, "content": "x"}) for p in ("pipe", "d")]
            asks.append(("edit_file", {"path": "two", "old_text": "a", "new_text": "b"}))
            def handler(req):
                if any(m["role"] == "tool" for m in req["messages"]): return {"content": "done"}
                return {"tool_calls": [{"index": i, "id": str(i), "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(asks)]}
            with MockOpenAIServer(handler) as srv:
                subprocess.run([str(INK), "--server", srv.url, "--dir", tmp, "--quiet", "-p", "Go."], check=True, timeout=30)
                results = [m["content"] for m in srv.requests[-1]["messages"] if m["role"] == "tool"]
        for got, want in zip(results, ("cannot read pipe", "cannot read bin", "d is a folder", "pipe is not a file", "d is not a file", "old_text matched 2 times"), strict=True):
            self.assertIn("ERROR: " + want, got)

    def test_large_and_empty_folders(self):
        user, _, _ = self.run_calls({f"pkg/f{i}.py": "" for i in range(60)} | {"README.md": "", "node_modules/x/y.js": ""}, [])
        self.assertEqual(user, "Do it.\n\nTop level of the current folder:\nREADME.md\nnode_modules/\npkg/")
        user, _, _ = self.run_calls({}, [])
        self.assertEqual(user, "Do it.\n\nThe current folder is empty.")



if __name__ == "__main__":
    unittest.main()
