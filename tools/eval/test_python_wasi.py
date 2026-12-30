"""Integration coverage for make ink-python. No language model required."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from scripted_server import MockOpenAIServer

INK = Path(__file__).resolve().parents[2] / ".build/release/ink"


@unittest.skipUnless((INK.parent / "InkPython/wasmtime").exists(), "run make ink-python first")
class PythonWasiTests(unittest.TestCase):
    def call(self, code, *flags):
        scripts = code if isinstance(code, list) else [code]
        def handler(req):
            index = sum(m["role"] == "tool" for m in req["messages"])
            if index >= len(scripts):
                return {"content": "done"}
            return {"tool_calls": [{"index": 0, "id": f"py{index}", "function":
                    {"name": "eval_python", "arguments": json.dumps({"code": scripts[index]})}}]}

        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(handler) as srv:
            root = Path(tmp) / "workspace"
            root.mkdir()
            (Path(tmp) / "outside").write_text("secret")
            (root / "link").symlink_to(Path(tmp) / "outside")
            trace = Path(tmp) / "trace.json"
            subprocess.run([str(INK), "--server", srv.url, "--dir", str(root), "--trace", str(trace),
                            "--quiet", "--python", *flags, "-p", "test"], check=True, timeout=30)
            data = json.loads(trace.read_text())
            self.assertEqual(json.loads(data["tool_schema_json"]), srv.requests[0]["tools"])
            names = {t["function"]["name"] for t in srv.requests[0]["tools"]}
            self.assertIn("eval_python", names)
            self.assertNotIn("eval_js", names)
            self.assertEqual("read_file" in names, "--native-files" in flags)
            results = [r for turn in data["turns"] for r in turn["tool_results"]]
            return results if isinstance(code, list) else results[0]

    def test_persistence(self):
        rows = self.call(["from pathlib import Path; x = 5", "x += 1; raise ValueError('oops')",
                          "print(Path('demo'), x)", "while True: pass", "print('x' in globals())"],
                         "--eval-timeout", "2")
        self.assertTrue(rows[1]["error"])
        self.assertEqual(rows[2]["stdout"].strip(), "demo 6")
        self.assertIn("timed out", rows[3]["error"])
        self.assertEqual(rows[4]["stdout"].strip(), "False")

    def test_edited_modules_are_imported_again(self):
        rows = self.call(["open('low.py','w').write('def old(): return 1\\n'); open('top.py','w').write('from low import old\\nstate = []\\n')",
                          "import top; top.state.append(1); print(top.old())",
                          "import top; print(top.state)",
                          "open('low.py','w').write('def new(): return 2\\n'); open('top.py','w').write('from low import new\\n')",
                          "import top; print(top.new(), hasattr(top, 'old'))",
                          "import json; print(json.dumps(1))"])
        self.assertEqual([r["stdout"].strip() for r in rows], ["", "1", "[1]", "", "2 False", "1"])

    def test_bridge(self):
        result = self.call("""
import ink, sys, os
assert sys.version_info[:2] == (3,12)
ink.write_file('x', 'test')
ink.edit_file('x', 'test', '✓')
assert any(entry['name'] == 'x' for entry in ink.list_directory())
print(ink.read_file('x'))
assert not os.path.exists('/etc/passwd')
for p in ['../outside', 'link']:
    try: ink.read_file(p)
    except RuntimeError: pass
    else: raise AssertionError('workspace escape')
    try: open(p).read()
    except OSError: pass
    else: raise AssertionError('WASI escape')
""", "--python-ink")
        self.assertFalse(result.get("error"), result)
        self.assertEqual(result["stdout"].strip(), "✓")

    def test_separate(self):
        result = self.call("import importlib.util; assert importlib.util.find_spec('ink') is None; print(42)", "--native-files")
        self.assertFalse(result.get("error"), result)
        self.assertEqual(result["stdout"].strip(), "42")

    def test_timeout(self):
        self.assertIn("timed out", self.call("while True: pass", "--eval-timeout", "1")["error"])

    def test_output_and_exception(self):
        result = self.call("print('x'*200000); raise ValueError('test')", "--max-output-chars", "512")
        self.assertTrue(result["truncated"])
        self.assertTrue(result["error"])
        self.assertLess(len(result["stdout"]), 550)

    def test_files_written_are_named(self):
        rows = self.call(["open('a.py','w').write('V = 7'); open('b.py','w').write('V = 8')",
                          "for f in ['a.py', 'b.py']:\n    s = open(f).read()\n    open('b.py', 'w').write(s)",
                          "import shutil, pathlib; print(open('a.py').read()); pathlib.Path('c').mkdir()",
                          "shutil.copy('a.py', 'c/d.py'); pathlib.Path('e.txt').write_text('x'); open('./e.txt', 'a').close()",
                          "try: open('no/f.txt', 'w')\nexcept OSError: pass",
                          "import json; json.dumps = None; open('g', 'w').close()",
                          "print(1)"])
        self.assertEqual([r["value"] for r in rows], [
            "Wrote a.py, b.py", "Wrote b.py (2 times)", "",
            "Wrote c/d.py, e.txt (2 times)", "", "Wrote g", ""])
        self.assertEqual([r.get("error") for r in rows], [None] * 7)

    def test_a_missing_file_shows_the_folder(self):
        rows = self.call(["import os; os.makedirs('d/s'); open('d/order.txt','w').close(); open('d/.x','w').close()",
                          "open('d/codes.txt')", "open('/workspace/d/codes.txt')", "open('nope/x/y.txt')", "import os; os.chdir('d'); open('s/t')",
                          "open('/tmp/x', 'w')"])
        ends = [r["stdout"].strip().splitlines()[-1] for r in rows[1:]]
        self.assertEqual(ends, ["d has: order.txt, s/", "d has: order.txt, s/", "The current folder has: d/, link", "d/s is empty.",
                                "Only files in the current folder, /workspace, can be used. Relative paths work."])

    def test_the_workspace_has_a_name(self):
        """As "/", it looked like a wrong working directory to the model."""
        rows = self.call(["import os; print(os.getcwd()); open('/workspace/a.txt', 'w').write('x'); print(os.listdir('.'), open('a.txt').read())",
                          "import ink; print(ink.read_file('/workspace/a.txt')); print(len(ink.list_directory('/workspace')))",
                          "import ink; ink.read_file('/workspace/../outside')", "import ink; ink.read_file('/workspaces/a.txt')"], "--python-ink")
        self.assertEqual(rows[0]["stdout"].split(), ["/workspace", "['link',", "'a.txt']", "x"])
        self.assertEqual(rows[0]["value"], "Wrote a.txt")
        self.assertEqual(rows[1]["stdout"].split(), ["x", "2"])
        for row in rows[2:]:
            self.assertIn("outside workspace", row["stdout"])

    def test_the_workspace_can_have_another_name(self):
        rows = self.call(["import os, sys; print(os.getcwd(), sys.argv); open('/srv/app/a.txt', 'w').write('x')", "open('/workspace/a.txt')",
                          "import ink; print(ink.read_file('/srv/app/a.txt'))"], "--python-ink", "--python-root", "/srv/app")
        self.assertIn("/srv/app ['-c']", rows[0]["stdout"]); self.assertEqual(rows[0]["value"], "Wrote a.txt")
        self.assertIn("/srv/app, can be used", rows[1]["stdout"]); self.assertIn("x", rows[2]["stdout"])
        for bad in ("app", "/", "/lib/x", "/a/../b", "/a:b", "/a/"):
            r = subprocess.run([str(INK), "--python", "--python-root", bad, "-p", "x"], capture_output=True, timeout=30)
            self.assertEqual(r.returncode, 2, bad)

    def test_other_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, logs = Path(tmp) / "d", Path(tmp) / "l"
            data.mkdir(); logs.mkdir(); (data / "in.csv").write_text("a,b"); (data / "out").symlink_to("/etc")
            flags = ["--python-root", "/app", "--add-dir", f"{data}::/data", "--add-dir", f"{logs}::/home/user"]
            rows = self.call(["print(open('/data/in.csv').read()); open('/home/user/x.txt', 'w').write('1'); open('y', 'w').close()",
                              "open('/data/nope')", "open('/srv/x')", "print(open('/data/out/hosts').read())", "open('/data/../l/x.txt')",
                              "import ink; ink.write_file('/data/new/n.txt', 'hi'); print(ink.read_file('/data/new/n.txt'), [e['name'] for e in ink.list_directory('/home/user')])",
                              "ink.read_file('/data/zip')", "ink.read_file('/data/out/hosts')", "ink.read_file('/data/../l/x.txt')", "ink.read_file('/srv/x')"],
                             "--python-ink", *flags)
            self.assertEqual((logs / "x.txt").read_text() + (data / "new/n.txt").read_text(), "1hi")
        out = [r["stdout"].strip().splitlines()[-1] for r in rows]
        self.assertEqual((out[0], rows[0]["value"]), ("a,b", "Wrote /home/user/x.txt, y"))
        self.assertEqual(out[1], "/data has: in.csv, out")
        self.assertEqual(out[2], "Only files in the current folder, /app, and in /data, /home/user can be used.")
        self.assertEqual(out[5], "hi ['x.txt']")
        self.assertIn("there is no /data/zip. /data has: in.csv, new/, out", out[6])
        for i in (3, 4, 7, 8, 9):
            self.assertTrue(rows[i]["error"], (i, out[i]))
        for i in (7, 8, 9):
            self.assertIn("outside workspace", out[i])
        for bad in ("/no/such/folder", f"{INK.parent}::data", f"{INK.parent}::/lib", f"{INK.parent}::/a::b"):
            r = subprocess.run([str(INK), "--python", "--add-dir", bad, "-p", "x"], capture_output=True, timeout=30)
            self.assertEqual(r.returncode, 2, bad)

    def test_other_folders_are_named_in_the_request(self):
        seen = []
        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(lambda req: seen.append(req["messages"]) or {"content": "done"}) as srv:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.mkdir(); b.mkdir(); (b / "in.csv").write_text("x")
            subprocess.run([str(INK), "--server", srv.url, "--dir", str(a), "--quiet", "--python", "--native-files", "--add-dir", str(b), "-p", "go"],
                           check=True, timeout=30, capture_output=True)
        self.assertIn(f"These folders can be used too, by full path: {b}.", seen[0][0]["content"])
        self.assertIn(f"The current folder is empty.\n\nFiles in {b}:\nin.csv", seen[0][1]["content"])

    def test_unicode_and_no_newline(self):
        result = self.call("""
print('prefix:', end='')
text = 'x' * 4000 + '🙂'
ink.write_file('test.txt', text)
assert ink.read_file('test.txt') == text
print('ok')
""", "--python-ink")
        self.assertFalse(result.get("error"), result)
        self.assertEqual(result["stdout"].strip(), "prefix:ok")

    def test_interactive_reset(self):
        scripts = iter(["state = 37", "print(state)", "print('state' in globals())"])
        outputs = []

        def handler(req):
            last = req["messages"][-1]
            if last["role"] == "tool":
                outputs.append(last["content"])
                return {"content": "done"}
            return {"tool_calls": [{"index": 0, "id": "py", "function":
                    {"name": "eval_python", "arguments": json.dumps({"code": next(scripts)})}}]}

        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(handler) as srv:
            subprocess.run([str(INK), "--server", srv.url, "--dir", tmp, "--quiet", "--python"],
                           input="one\ntwo\n/reset\nthree\n/quit\n", text=True, capture_output=True,
                           check=True, timeout=20)
        self.assertEqual(len(outputs), 3)
        self.assertIn("stdout:\n37", outputs[1])
        self.assertIn("stdout:\nFalse", outputs[2])

    def test_default_tools(self):
        """Without a choice of tools the model gets Python and the file tools."""
        files = ["edit_file", "list_directory", "read_file", "write_file"]
        for flags, wanted in (((), ["eval_python", *files]), (("--python",), ["eval_python"]), (("--native-files",), ["eval_python", *files])):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(lambda req: {"content": "done"}) as srv:
                subprocess.run([str(INK), "--server", srv.url, "--dir", tmp, "--quiet", *flags, "-p", "x"], check=True, capture_output=True, timeout=30)
                self.assertEqual(sorted(t["function"]["name"] for t in srv.requests[0]["tools"]), sorted(wanted))
        for flag in ("--js", "--node-compat", "--neo", "--allow-exec"):   # the JavaScript tool is gone
            self.assertEqual(subprocess.run([str(INK), flag, "-p", "x"], capture_output=True, timeout=30).returncode, 2)


if __name__ == "__main__":
    unittest.main()
