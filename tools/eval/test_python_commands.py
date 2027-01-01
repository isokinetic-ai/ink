"""Bash commands from the Python tool, on this Mac. No language model required; needs make ink-python."""
import json, socket, subprocess, tempfile, time, unittest
from pathlib import Path

from scripted_server import MockOpenAIServer
from test_python_wasi import INK


@unittest.skipUnless((INK.parent / "InkPython/wasmtime").exists(), "run make ink-python first")
class CommandTests(unittest.TestCase):
    def call(self, scripts, *flags, commands=("--commands",)):
        def handler(req):
            i = sum(m["role"] == "tool" for m in req["messages"])
            return {"content": "done"} if i >= len(scripts) else {"tool_calls": [{"index": 0, "id": f"c{i}", "function": {
                "name": "eval_python", "arguments": json.dumps({"code": scripts[i]})}}]}
        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(handler) as srv:
            self.root = (Path(tmp) / "work").resolve(); self.root.mkdir()
            (self.root / "a.txt").write_text("one\ntwo\n")
            subprocess.run([str(INK), "--server", srv.url, "--dir", str(self.root), "--trace", f"{tmp}/t.json", "--quiet", "--python", *commands, *flags, "-p", "x"],
                           check=True, timeout=60)
            self.request = srv.requests[0]
            self.left = {p.name for p in self.root.iterdir()}
            return [r for t in json.loads(Path(f"{tmp}/t.json").read_text())["turns"] for r in t["tool_results"]]

    def outs(self, *scripts, **k):
        rows = self.call(scripts, **k)
        for s, r in zip(scripts, rows):
            self.assertIsNone(r.get("error"), (s, r))
        return [r["stdout"].strip() for r in rows]

    def test_bash(self):
        out = self.outs("bash('wc -l < a.txt; echo oops >&2; false')", "x = bash('true'); print(x)", "bash(r\"\"\"echo \"it's $((1+2))\"\nprintf 'a\\tb'\"\"\")",
                        "bash('seq 1 5000')", "bash('kill -9 $$')")
        self.assertEqual(out[0].split(), ["2", "oops", "[exit", "code", "1]"]); self.assertEqual(out[1], "0"); self.assertEqual(out[2], "it's 3\na\tb")
        self.assertIn("characters left out", out[3]); self.assertTrue(out[3].startswith("1\n2\n") and out[3].endswith("4999\n5000")); self.assertIn("exit code", out[4])
        self.assertIn("bash(", self.request["messages"][0]["content"])

    def test_plain_bash(self):
        out = self.outs("grep -n two a.txt | head -20", "cat > made.txt <<'EOF'\nline 'one'\nEOF", "print(open('made.txt').read())", "ls", "ls -la", "cd / && pwd",
                        "for f in *.txt; do echo \"<$f>\"; done", "# look\nA=1 python3 -c \"import os; print(os.environ['A'])\"", "ls = 7", "ls - 2; print(ls - 2)",
                        "import subprocess; print(subprocess.run(['grep','one\\|two','a.txt'],capture_output=True,text=True).stdout)")
        self.assertEqual(out[0], "2:two"); self.assertEqual(out[2], "line 'one'"); self.assertEqual(out[3].split(), ["a.txt", "made.txt"]); self.assertIn("made.txt", out[4])
        self.assertEqual([out[5], out[6].split(), out[7], out[9]], ["/", ["<a.txt>", "<made.txt>"], "1", "5"]); self.assertEqual(out[10].split(), ["one", "two"])
        rows = self.call(["print('a' 'b", "x = = 3", "for i in range(3)\n  print(i)", "frobnicate all", "import numpy", "open('nope')", "import subprocess; subprocess.run(['nope'])", "echo 'open"])
        for r in rows:
            self.assertTrue(r["error"], r)
        for r in rows[:4] + rows[7:]:
            self.assertIn("SyntaxError", r["stdout"])
        self.assertIn("python3 script.py", rows[4]["stdout"]); self.assertIn("has: a.txt", rows[5]["stdout"]); self.assertNotIn("has: a.txt", rows[6]["stdout"])

    def test_line_breaks_in_ordinary_quotes(self):
        out = self.outs("bash('python3 - <<EOF\nprint(6*7)\nEOF')", "import subprocess\nprint(subprocess.run(['bash','-c','cat <<EOF\n1\nEOF'],capture_output=True,text=True).stdout)\nprint('end')",
                        "bash('echo a\necho b'); print('c')", "x = f'{1+1}\n2'\ny = \"3\n4\"\nprint(x, y)",
                        "bash('cat > n.py <<EOF\nd = {'a': 1, 'b': 2}\nprint('sum', d['a'] + d['b'])\nEOF\npython3 n.py')")
        self.assertEqual([o.split() for o in out], [["42"], ["1", "end"], ["a", "b", "c"], ["2", "2", "3", "4"], ["sum", "3"]])
        for r in self.call(["print('a'\nb')", "x = 'a\nb", "print('one)\nprint('two)"]):
            self.assertIn("SyntaxError", r["stdout"])

    def test_what_persists(self):
        out = self.outs("import os; os.mkdir('sub'); os.chdir('sub'); os.environ['WHO'] = 'me'", "bash('pwd; echo $WHO')",
                        "open('new.py','w').write('print(6*7)')", "bash('python3 new.py > ans')", "print(open('ans').read())")
        self.assertEqual(out[1].split(), [str(self.root / "sub"), "me"]); self.assertEqual(out[4], "42")

    def test_subprocess(self):
        out = self.outs("""
import subprocess, sys, os, shutil
r = subprocess.run(['cat', 'a.txt'], capture_output=True, text=True); print(r.returncode, repr(r.stdout), repr(r.stderr))
print(subprocess.check_output("tr a-z A-Z", shell=True, input=b"hey"))
print(subprocess.run(['sh','-c','echo o; echo e >&2'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.split())
for f in (lambda: subprocess.run(['false'], check=True), lambda: subprocess.run(['no-such-program']), lambda: subprocess.run(['sleep','5'], timeout=.3)):
    try: f()
    except Exception as e: print(type(e).__name__)
print(subprocess.getoutput('echo hi'), os.popen('echo there').read().strip(), os.system('exit 3') >> 8, bool(shutil.which('sh')), shutil.which('nope-x'))
with open('log','w') as f: subprocess.run(['echo','logged'], stdout=f)
print(open('log').read().strip(), subprocess.run([sys.executable,'-c','print(1)'], capture_output=True).stdout)
subprocess.run(['echo','shown'])
open('s.sh','w').write('#!/bin/sh\\necho ran'); os.chmod('s.sh', 0o755); print(subprocess.check_output(['./s.sh']))
print(subprocess.run('echo $A$PATH', shell=True, env={**os.environ, 'A': 'x'}, capture_output=True, text=True).stdout[:2])
""")[0].splitlines()
        self.assertEqual(out[:9], ["0 'one\\ntwo\\n' ''", "b'HEY'", "['o', 'e']", "CalledProcessError", "FileNotFoundError", "TimeoutExpired", "hi there 3 True None",
                                   "logged b'1\\n'", "shown"])
        self.assertEqual(out[9:], ["b'ran\\n'", "x/"])

    def test_background(self):
        out = self.outs("""
import subprocess, time
p = subprocess.Popen(['sh','-c','echo ready; sleep 30'], stdout=subprocess.PIPE, text=True)
print(p.stdout.readline().strip(), p.poll()); p.terminate(); print(p.wait(5))
q = subprocess.Popen(['sort'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); print(q.communicate('b\\na\\n'))
with subprocess.Popen('exit 4', shell=True) as z: pass
print(z.returncode)
""", "t = __import__('time').time(); bash('sleep 20 > /dev/null 2>&1 &'); bash('sleep 20 &'); print(__import__('time').time() - t < 5)",
                        "bash('(sleep 1; echo late > late.txt) > /dev/null 2>&1 &')", "import time; time.sleep(1.5); print(open('late.txt').read())")
        self.assertEqual(out[0].splitlines(), ["ready None", "-15", "('a\\nb\\n', None)", "4"]); self.assertEqual(out[1], "True"); self.assertEqual(out[3], "late")

    def test_limits(self):
        rows = self.call(["bash('sleep 30', timeout=1)", "x = 5; bash('sleep 3')", "print(x)", "bash('sleep 60 & sleep 60', timeout=1)"], "--eval-timeout", "2")
        self.assertIn("stopped after 1 seconds", rows[0]["stdout"]); self.assertIsNone(rows[1].get("error"))   # a command has its own limit
        self.assertEqual(rows[2]["stdout"].strip(), "5"); self.assertLess(rows[3]["elapsed_seconds"], 3)

    def test_the_sandbox(self):
        probe = Path.home() / "ink-commands-test-file"
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        out = self.outs(f"bash('touch {probe}; echo in > ok; cat ok')", "bash('ls ~/.ssh')", "bash('curl -sS -m 3 http://1.1.1.1')",
                        f"bash('python3 -m http.server {port} --bind 127.0.0.1 >/dev/null 2>&1 & sleep 1.5; curl -s -m 3 localhost:{port}/a.txt; kill %1')",
                        "bash('echo \"int main(){return 0;}\" > t.c && cc t.c -o t && ./t && echo built')", "import os\ntry: open('/etc/hosts')\nexcept OSError as e: print('no')")
        self.assertFalse(probe.exists()); self.assertIn("not permitted", out[0]); self.assertTrue(out[0].endswith("in\n[exit code 0]") or out[0].endswith("in"))
        self.assertIn("exit code", out[1]); self.assertIn("exit code", out[2]); self.assertTrue(out[3].startswith("one")); self.assertEqual(out[4], "built"); self.assertEqual(out[5], "no")

    def test_off_by_default(self):
        rows = self.call(["import subprocess; subprocess.run(['ls'])", "bash('ls')"], commands=())
        self.assertTrue(all(r["error"] for r in rows)); self.assertIn("No shell", self.request["messages"][0]["content"])

    def test_runner(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r"; p.write_text(f"#!/bin/sh\ncat > {d}/got\necho '{{\"code\": 7, \"out\": \"aGk=\", \"err\": \"\", \"timed_out\": false}}'\n"); p.chmod(0o755)
            rows = self.call(["print(bash('make'))"], "--python-root", "/app", commands=("--command-runner", str(p)))
            got = json.loads((Path(d) / "got").read_text())
        self.assertEqual(rows[0]["stdout"].split(), ["hi", "[exit", "code", "7]", "7"]); self.assertEqual((got["cwd"], got["command"][-4:]), ("/app", "make"))


if __name__ == "__main__":
    unittest.main()
