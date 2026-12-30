"""Exercise the release CLI through a real terminal, without loading a model."""
import fcntl
import json
import os
from pathlib import Path
import pty
import select
import struct
import subprocess
import tempfile
import termios
import time
import unittest


class InkTerminalTest(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        env = patch.dict(os.environ, INK_CHECKPOINT_DIR=storage.name)
        env.start()
        self.addCleanup(env.stop)

    def test_checkpoint_export_and_undo(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))
        from suites.automation import load_automation_tasks, _stage_workspace, _run_python_verifier

        def edit(code):
            return {"tool_calls": [{"index": 0, "id": "edit", "function": {
                "name": "eval_python", "arguments": json.dumps({"code": code})}}]}

        replies = [edit('import os; os.mkdir("new"); open("keep.txt", "w").write("changed"); open("new/out", "w").write("created")'),
                   {"content": "First"}, edit('import os; os.remove("old"); open("keep.txt", "w").write("final")'),
                   {"content": "Second"}]

        model_requests = []

        class Server(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                model_requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                delta = replies.pop(0)
                choice = {"finish_reason": "tool_calls" if "tool_calls" in delta else "stop", "delta": delta}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\ndata: [DONE]\n\n")

        with tempfile.TemporaryDirectory() as folder, HTTPServer(("127.0.0.1", 0), Server) as server:
            base = Path(folder)
            root = base / "workspace"
            root.mkdir()
            (root / "keep.txt").write_text("uncommitted")
            (root / "old").write_bytes(b"\x00binary")
            (root / "old").chmod(0o751)
            (root / ".env").write_text("private")
            (root / "link").symlink_to(base)
            log = root / "run.jsonl"
            pack = base / "my pack"

            def run(commands):
                return subprocess.run([".build/release/ink", "--dir", str(root),
                                       "--server", f"http://127.0.0.1:{server.server_port}",
                                       "--trace-jsonl", str(log)],
                                      input=commands + "/quit\n", text=True, capture_output=True,
                                      timeout=12, check=True).stderr

            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            replay = replies.copy()
            try:
                output = run(f"/checkpoint\nFirst edit\nSecond edit\n/diff\n/export-eval {pack}\n")
                self.assertIn("Exported automation pack", output, output)
                replies.extend(replay)
                results = base / "results"
                replayed = subprocess.run([
                    sys.executable, "tools/eval/run_eval.py", "--suite", "automation",
                    "--tasks-dir", str(pack), "--out", str(results), "--skip-health-check",
                    "--server", f"http://127.0.0.1:{server.server_port}", "--workers", "1",
                    "--ink-bin", str(Path(".build/release/ink").resolve()),
                ], capture_output=True, text=True, timeout=20)
                self.assertEqual(replayed.returncode, 0, replayed.stderr)
                self.assertTrue(json.loads((results / "results.jsonl").read_text())["resolved"], replayed.stdout)
                self.assertFalse(replies)
                requests_file, = results.rglob("*.requests.jsonl")
                first, second = map(json.loads, requests_file.read_text().splitlines())
                self.assertEqual(first["session_id"], second["session_id"])
                self.assertEqual(second["full_messages"][:len(first["full_messages"])], first["full_messages"])
            finally:
                server.shutdown()
                thread.join()
            self.assertIn("- old", output)
            task, = load_automation_tasks(tasks_dir=pack)
            self.assertEqual(task.metadata["conversation"], ["First edit", "Second edit"])
            staged = base / "staged"
            _stage_workspace(task, staged)
            self.assertEqual(set(p.name for p in staged.iterdir()), {"keep.txt", "old"})
            self.assertEqual((staged / "keep.txt").read_text(), "uncommitted")
            verify = Path(task.metadata["verify_py"])
            self.assertFalse(_run_python_verifier(verify, staged, {}, "")["resolved"])
            self.assertTrue(_run_python_verifier(verify, root, {}, "")["resolved"])
            behavioral = base / "behavioral pack"
            command = """touch test-artifact && python3 -c 'from pathlib import Path; assert Path("keep.txt").read_text().startswith("fin")'"""
            output = run(f"/resume {log}\n/export-eval {behavioral} --test {command}\n")
            self.assertIn("Original workspace failed as expected", output, output)
            self.assertIn("Finished workspace passed", output)
            self.assertFalse((root / "test-artifact").exists())
            sample, = load_automation_tasks(tasks_dir=behavioral)
            grader = Path(sample.metadata["verify_py"])
            self.assertEqual(json.loads((grader.parent / "behavioral.json").read_text())["command"], command)
            self.assertFalse((grader.parent / "expected.json").exists())
            self.assertFalse(any(grader.parent.glob("reference-*")))
            candidate = base / "candidate"
            _stage_workspace(sample, candidate)
            self.assertFalse((candidate / "test-artifact").exists())
            import runpy
            run_test = runpy.run_path(str(grader))["run_test"]
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                run_test(candidate, "sleep 5", timeout=0.2)
            outside = base / "outside.txt"
            code, _ = run_test(candidate, f"touch '{outside}'")
            self.assertNotEqual(code, 0)
            self.assertFalse(outside.exists())
            self.assertFalse(_run_python_verifier(grader, candidate, {}, "")["resolved"])
            (candidate / "keep.txt").write_text("finished differently")
            self.assertTrue(_run_python_verifier(grader, candidate, {}, "")["resolved"])
            self.assertFalse((candidate / "test-artifact").exists())

            # Author the regression only after recording. The two inputs use
            # workspace-relative and external directory mapping respectively.
            hidden_pack = base / "hidden pack"
            (root / "checks").mkdir()
            regression = root / "checks/regression.py"
            regression.write_text("""from pathlib import Path
print("PRIVATE_MARKER")
assert Path('keep.txt').read_text() == Path('fixtures/value').read_text()
try:
    Path(__file__).write_text('overwritten')
except PermissionError:
    pass
else:
    raise AssertionError('hidden file was writable')
""")
            fixtures = base / "my fixtures"
            fixtures.mkdir()
            (fixtures / "value").write_text("final")
            output = run(f"/resume {log}\n/export-eval {hidden_pack} --hidden checks/regression.py "
                         f"--hidden {fixtures}::fixtures --test python3 checks/regression.py\n")
            self.assertIn("Finished workspace passed", output, output)
            hidden_task, = load_automation_tasks(tasks_dir=hidden_pack)
            self.assertTrue(hidden_task.metadata["hidden_tests"])
            hidden_verify = Path(hidden_task.metadata["verify_py"])
            frozen = hidden_verify.parent / "hidden/checks/regression.py"
            self.assertEqual(frozen.read_bytes(), regression.read_bytes())
            self.assertNotIn("regression.py", (hidden_verify.parent / "task.json").read_text())
            regression.write_text("raise Exception('source changed after export')")
            hidden_candidate = base / "hidden candidate"
            _stage_workspace(hidden_task, hidden_candidate)
            self.assertFalse((hidden_candidate / "checks").exists())
            self.assertFalse((hidden_candidate / "fixtures").exists())
            stub = hidden_candidate / "checks/regression.py"
            stub.parent.mkdir()
            stub.write_text("exit(0)")
            verdict = _run_python_verifier(hidden_verify, hidden_candidate, {}, "")
            self.assertFalse(verdict["resolved"])
            self.assertNotIn("PRIVATE_MARKER", str(verdict))
            (hidden_candidate / "keep.txt").write_text("final")
            self.assertTrue(_run_python_verifier(hidden_verify, hidden_candidate, {}, "")["resolved"])
            self.assertEqual(stub.read_text(), "exit(0)")
            stub.unlink()
            stub.parent.rmdir()
            stub.parent.symlink_to(root / "checks")
            self.assertFalse(_run_python_verifier(hidden_verify, hidden_candidate, {}, "")["resolved"])
            self.assertIn("source changed", regression.read_text())
            self.assertIn("PRIVATE_MARKER", frozen.read_text())
            # Replay the hidden pack through run_eval.py with a scripted model
            # that lists the workspace, then supplies an alternative solution.
            model_requests.clear()
            replies.extend([edit('import os; print(os.listdir("."))'), {"content": "Checked"},
                            edit('open("keep.txt", "w").write("final")'), {"content": "Done"}])
            with HTTPServer(("127.0.0.1", 0), Server) as hidden_server:
                runner = [sys.executable, "tools/eval/run_eval.py", "--suite", "automation",
                          "--tasks-dir", str(hidden_pack), "--out", str(base / "hidden-results"),
                          "--skip-health-check", "--keep-workspaces", "--workers", "1",
                          "--server", f"http://127.0.0.1:{hidden_server.server_port}",
                          "--ink-bin", str(Path(".build/release/ink").resolve())]
                blocked = subprocess.run(runner + ["--allow-exec"], capture_output=True, text=True, timeout=10)
                self.assertIn("require workspace isolation", blocked.stderr)
                worker = Thread(target=hidden_server.serve_forever, daemon=True)
                worker.start()
                try:
                    result = subprocess.run(runner, capture_output=True, text=True, timeout=20)
                finally:
                    hidden_server.shutdown()
                    worker.join()
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads((base / "hidden-results/results.jsonl").read_text())
            self.assertTrue(record["resolved"], result.stdout)
            self.assertFalse(replies)
            self.assertNotIn("PRIVATE_MARKER", str(model_requests))
            self.assertNotIn("regression.py", str(model_requests))
            self.assertNotIn("fixtures", str(model_requests))
            self.assertNotIn("PRIVATE_MARKER", str(record))
            self.assertFalse((Path(record["artifacts"]["workspace"]) / "checks").exists())
            frozen.write_text("exit(0)")
            self.assertFalse(_run_python_verifier(hidden_verify, staged, {}, "")["resolved"])
            rejected = base / "unsafe"
            for bad in ["--hidden checks", "--hidden checks/regression.py::../escape --test true",
                        "--hidden link --test true", "--hidden missing.py --test true"]:
                run(f"/resume {log}\n/export-eval {rejected} {bad}\n")
                self.assertFalse(rejected.exists())
            for cmd, diagnostic in [("true", "already passes"), ("false", "failed on the finished"),
                                    ("no_such_ink_test_program", "could not run normally"),
                                    ("", "Usage: /export-eval")]:
                rejected = base / "rejected"
                output = run(f"/resume {log}\n/export-eval {rejected} --test {cmd}\n")
                self.assertIn(diagnostic, output, output)
                self.assertFalse(rejected.exists())
            (root / "keep.txt").write_text("external")
            self.assertIn("Undo stopped", run(f"/resume {log}\n/undo\n"))
            self.assertFalse((root / "old").exists())
            self.assertEqual((root / "keep.txt").read_text(), "external")
            (root / "keep.txt").write_text("final")
            self.assertIn("Undid 2", run(f"/resume {log}\n/undo\n"))
            self.assertEqual((root / "keep.txt").read_text(), "changed")
            self.assertEqual((root / "old").read_bytes(), b"\x00binary")
            self.assertEqual((root / "old").stat().st_mode & 0o777, 0o751)
            self.assertIn("Undid 2", run(f"/resume {log}\n/undo\n"))
            self.assertEqual((root / "keep.txt").read_text(), "uncommitted")
            self.assertFalse((root / "new").exists())
            self.assertEqual(len(log.read_text().splitlines()), 2)

    def test_new_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "first run.jsonl"
            def run(commands):
                return subprocess.run([
                    ".build/release/ink", "--server", "http://127.0.0.1:1",
                    "--trace-jsonl", str(original), "--dir", folder,
                ], input=commands + "/quit\n", text=True, capture_output=True,
                    check=True, timeout=10).stderr

            def rows(path):
                return [json.loads(line) for line in path.read_text().splitlines()]

            run("/reset\nalpha\n")
            first, = rows(original)
            tool = [{"role": "assistant", "reasoning_content": "inspect", "tool_calls": [
                {"id": "abc", "type": "function", "function": {"name": "eval_python", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "abc", "name": "eval_python", "content": "result"}]
            first["messages"].extend(tool)
            first["full_messages"].extend(tool)
            first["full_messages"].insert(1, {"role": "user", "content": "trimmed"})
            original.write_text(json.dumps(first) + "\n")
            output = run("/new\nbeta\n/resume\n/resume 2\ngamma\n")
            self.assertIn("Resumed", output)
            other, = set(root.glob("*.jsonl")) - {original}
            second, = rows(other)
            self.assertNotEqual(first["session_id"], second["session_id"])
            self.assertEqual(second["conversation"], 1)
            self.assertEqual([m["role"] for m in second["messages"]], ["system", "user"])
            _, resumed = rows(original)
            self.assertEqual(resumed["conversation"], 2)
            self.assertEqual(resumed["session_id"], first["session_id"])
            for key in ["messages", "full_messages"]:
                self.assertEqual(resumed[key][:-1], first[key])
                self.assertEqual(resumed[key][-1]["content"].split("\n")[0], "gamma")   # then the list of files
            broken = root / "broken.jsonl"
            broken.write_text('{"partial":')
            output = run(f"/resume {original}\n/resume {broken}\ndelta\n")
            self.assertIn("Cannot resume", output)
            self.assertEqual(rows(original)[-1]["messages"][:-1], resumed["messages"])
            self.assertEqual(broken.read_text(), '{"partial":')

    def test_delegation(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread

        def call(name, **args):
            return {"tool_calls": [{"index": 0, "id": name, "function": {
                "name": name, "arguments": json.dumps(args)}}]}

        replies = [call("explore", question="Find marker"),
                   call("eval_python", code='open("oops","w").write("bad")'),
                   call("write_file", path="oops", content="bad"),
                   call("read_file", path="escape"),
                   call("search_text", query="marker"),
                   call("read_file", path="example.swift"),
                   {"content": "Found marker on line 1."}, {"content": "Done"},
                   {"content": "Direct findings"}]
        live = os.getenv("INK_TEST_PUBLIC_FETCH") == "1"
        replies += [call("read_file", path="example.swift"),
                    call("web_fetch", url="https://127.0.0.1/"),
                    call("web_fetch", url="https://localhost.localdomain:1234/"),
                    call("web_search", query="example")]
        if live:
            replies += [call("web_fetch", url="https://example.com/"),
                        call("web_find", url="https://example.com/", query="Example Domain")]
        replies.append({"content": "Research complete"})
        requests = []

        class Server(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                delta = replies.pop(0)
                choice = {"finish_reason": "tool_calls" if "tool_calls" in delta else "stop", "delta": delta}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\ndata: [DONE]\n\n")

        with tempfile.TemporaryDirectory() as folder, HTTPServer(("127.0.0.1", 0), Server) as server:
            root = Path(folder)
            (root / "example.swift").write_text("marker child-only-data")
            (root / "escape").symlink_to(Path(folder).parent)
            log = root / "run.jsonl"
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                result = subprocess.run([".build/release/ink", "--dir", folder, "--web",
                                         "--server", f"http://127.0.0.1:{server.server_port}",
                                         "--trace-jsonl", str(log)],
                                        env=dict(os.environ, BRAVE_SEARCH_API_KEY=""),
                                        input="Investigate\n/good\n/note useful\n/explore direct\n/research public\n/context\n/compact\n/quit\n",
                                        text=True, capture_output=True, timeout=45, check=True)
            finally:
                server.shutdown()
                thread.join()
            self.assertFalse(replies, result.stderr)
            self.assertFalse((root / "oops").exists())
            self.assertEqual({t["function"]["name"] for t in requests[1]["tools"]},
                             {"read_file", "list_directory", "search_text"})
            self.assertEqual(requests[1]["max_tokens"], 512)
            self.assertEqual([m["content"] for m in requests[1]["messages"][1:]], ["Find marker"])
            self.assertIn("Found marker", str(requests[7]["messages"]))
            self.assertNotIn("child-only-data", str(requests[7]))
            self.assertEqual({t["function"]["name"] for t in requests[9]["tools"]}, {"web_fetch", "web_find"})
            self.assertNotIn("child-only-data", str(requests[9:]))
            if live:
                self.assertIn("Example Domain", requests[-1]["messages"][-2 if requests[-1].get("response_only") else -1]["content"])
            parent, direct, research = map(json.loads, log.read_text().splitlines())
            research_id, = research["exploration_ids"]
            web = json.loads((root / "run.jsonl.agents" / (research_id + ".json")).read_text())
            self.assertEqual(web["summary"]["tool_errors_count"], 4, str(web["messages"])[-1200:])
            self.assertEqual(direct["final_answer"], "Direct findings")
            self.assertNotIn("child-only-data", str(parent))
            child_id, = parent["exploration_ids"]
            child = json.loads((root / "run.jsonl.agents" / (child_id + ".json")).read_text())
            self.assertEqual(child["summary"]["tool_errors_count"], 3)
            self.assertIn("example.swift:1: marker child-only-data", str(child))
            feedback = list(map(json.loads, (root / "run.jsonl.feedback.jsonl").read_text().splitlines()))
            self.assertEqual([item["kind"] for item in feedback], ["good", "note"])
            self.assertTrue(all(item["request_id"] == parent["request_id"] for item in feedback))

    def test_editor_and_error_traces(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "session.jsonl"
            master, slave = pty.openpty()
            self.addCleanup(os.close, master)
            self.addCleanup(os.close, slave)
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 60, 0, 0))
            saved = termios.tcgetattr(slave)
            with subprocess.Popen([
                ".build/release/ink", "--server", "http://127.0.0.1:1",
                "--trace-jsonl", str(log), "--dir", folder,
            ], stdin=slave, stdout=slave, stderr=slave,
                env=dict(os.environ, TERM="xterm", NO_COLOR="1")) as proc:
                def read_until(marker):
                    data = bytearray()
                    deadline = time.monotonic() + 10
                    while marker not in data:
                        if time.monotonic() > deadline:
                            self.fail(repr(data[-500:]))
                        if select.select([master], [], [], 0.2)[0]:
                            data.extend(os.read(master, 16384))
                    return data

                try:
                    intro = read_until("╰─".encode() + "─".encode() * 30)
                    self.assertIn(b"I N K", intro)
                    for command in [b"/effort higx\x7fh", b"\x1b[200~one\ntwo\x1b[201~",
                                    b"/reset", b"\x1b[A\x1b[A"]:
                        os.write(master, command + b"\r")
                        read_until(b"\x1b[?2004h")
                    os.write(master, b"/quit\r")
                    self.assertEqual(proc.wait(timeout=5), 0)
                finally:
                    if proc.poll() is None:
                        proc.kill()
            restored = termios.tcgetattr(slave)
            restored[3] &= ~termios.PENDIN  # Darwin marks queued input for reprocessing.
            self.assertEqual(saved, restored)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([row["conversation"] for row in rows], [1, 2])
            self.assertEqual(rows[0]["session_id"], rows[1]["session_id"])
            for row in rows:
                self.assertEqual(row["prompt"], "one\ntwo")
                self.assertEqual(row["transport"]["reasoning_effort"], "high")
                self.assertTrue(row["error"])


if __name__ == "__main__":
    unittest.main()
