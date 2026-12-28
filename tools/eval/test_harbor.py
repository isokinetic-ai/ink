"""Harbor suite tests without containers: a stand-in `container` command runs scripts in a temporary folder."""
import json, os, pathlib, subprocess, sys, tempfile, unittest
sys.path.insert(0, str(pathlib.Path(__file__).parent))
if sys.version_info < (3, 11):
    raise unittest.SkipTest("needs Python 3.11 for tomllib")
from suites import harbor, local_files as lf
import ultraterminal

INK = pathlib.Path(__file__).resolve().parents[2] / ".build/release/ink"

FAKE = r'''#!/bin/bash
# Each container is a folder; absolute paths used by the suite are redirected into it.
export COPYFILE_DISABLE=1   # no ._ files from macOS tar
cmd=$1; shift; echo "$cmd $*" >> "$FAKE_ROOT/calls"
case $cmd in
 image) [ "$1" = inspect ] && { [ -e "$FAKE_ROOT/image" ]; exit; }; touch "$FAKE_ROOT/image";;
 build) while [ $# -gt 1 ]; do [ "$1" = -f ] && cp "$2" "$FAKE_ROOT/Dockerfile"; shift; done; touch "$FAKE_ROOT/image";;
 run) while [ "$1" != --name ]; do shift; done; mkdir -p "$FAKE_ROOT/$2/logs/verifier" "$FAKE_ROOT/$2/work";;
 exec) [ "$1" = -i ] && shift; w=/work; [ "$1" = -w ] && { w=$2; shift 2; }; R="$FAKE_ROOT/$1"; s=$(printf %s "$4" | sed -E "s#(^|[ '\"])/(logs|tests|work|solution|data|home)#\1$R/\2#g; s#-C '?/'? #-C $R #; s#-C '/'#-C '$R'#; s#-C / #-C $R #; s#\"/[\$]p\"#\"$R/\$p\"#"); cd "$R/${w#$R}" || exit; R=$R exec /bin/bash -c "$s";;
esac'''


class HarborTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name); self.bin = self.root / "container"; self.bin.write_text(FAKE); self.bin.chmod(0o755)
        os.environ["FAKE_ROOT"] = str(self.root); self.tasks = self.root / "tasks"

    def task(self, name="a", separate=False, dockerfile=False):
        d = self.tasks / name
        for s in ("environment/inputs", "tests", "solution"):
            (d / s).mkdir(parents=True)
        (d / "instruction.md").write_text("Write 7 to answer.txt")
        (d / "environment/inputs/x").write_text("7")
        toml = '[environment]\ndocker_image = "cr.hf.co/a/b:1"\nworkdir = "/work"\n[metadata]\nsource_pool = "pool"\n'
        if separate:
            toml = 'artifacts = [{source = "/work/out"}]\n' + toml + '[verifier]\nenvironment_mode = "separate"\n'
        (d / "task.toml").write_text(toml)
        if dockerfile:
            (d / "environment/Dockerfile").write_text("FROM cr.hf.co/a/b:1\n")
        (d / "tests/test.sh").write_text('mkdir -p out; [ "$(cat out/answer.txt 2>/dev/null)" = 7 ] && echo 1 > "$R/logs/verifier/reward.txt" || echo 0 > "$R/logs/verifier/reward.txt"')
        (d / "solution/solve.sh").write_text("mkdir -p out; cp inputs/x out/answer.txt")
        return harbor.load_harbor_tasks(self.tasks, [name])[0]

    def test_reference_passes_and_doing_nothing_fails(self):
        for name, separate in (("same", False), ("separate", True)):
            r = harbor.check_task(self.task(name, separate), str(self.bin))
            self.assertEqual((r.get("reference"), r.get("nothing"), r["ok"]), (1.0, 0.0, True), r)

    def test_a_reward_written_by_the_agent_does_not_count(self):
        t = self.task(); d, cfg = pathlib.Path(t.metadata["dir"]), t.metadata["toml"]
        with harbor.agent_box(d, cfg, "i", str(self.bin)) as box:
            box.sh("echo 1 > /logs/verifier/reward.txt")
            self.assertEqual(harbor.grade(d, cfg, "i", box)[0], 0)
            (d / "tests/test.sh").write_text("exit 0")
            box.sh("echo 1 > /logs/verifier/reward.txt")
            with self.assertRaises(harbor.AppleContainerError):
                harbor.grade(d, cfg, "i", box)

    def test_links_changed_by_unpacking_the_image_are_put_back(self):
        t = self.task(); d, cfg = pathlib.Path(t.metadata["dir"]), t.metadata["toml"]; repo = d / "environment"
        (repo / "slash").symlink_to("inputs/"); (repo / "other").symlink_to("inputs")
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@localhost"]
        for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
            subprocess.run(git + c, check=True)
        for name, target in (("slash", "inputs"), ("other", "elsewhere")):   # the first is the unpacking fault, the second a real change
            (repo / name).unlink(); (repo / name).symlink_to(target)
        with harbor.agent_box(d, cfg, "i", str(self.bin)) as box:
            self.assertEqual(box.sh("readlink slash other").stdout.decode().split(), ["inputs/", "elsewhere"])

    def test_images_json_replaces_the_base_image(self):
        t = self.task(dockerfile=True); (self.tasks / "images.json").write_text(json.dumps({"cr.hf.co/a/b:1": "docker.io/a/b@sha256:1"}))
        tag = harbor.prepare_image(pathlib.Path(t.metadata["dir"]), t.metadata["toml"], str(self.bin))
        self.assertTrue(tag.startswith("ink-harbor/a:")); self.assertIn("FROM docker.io/a/b@sha256:1", (self.root / "Dockerfile").read_text())

    def test_extra_system_reaches_harness(self):
        from suites.base import HarnessRunConfig
        cfg = HarnessRunConfig(self.bin, "unused", container_bin=str(self.bin), extra_system="Use relative paths.")
        calls = []
        def invoke(*args):
            calls.append(args)
            return 0, "", "", {}
        result = harbor.run_harbor_task(self.task(), cfg, invoke, self.root / "run")
        self.assertIsNone(result.error)
        self.assertEqual(calls[0][5:], (None, cfg.extra_system, False))

    def app_task(self):
        t = self.task(); env = pathlib.Path(t.metadata["dir"]) / "environment/inputs"
        (env / "world.json").write_text(json.dumps({"orders": {"a": {"state": "open", "n": 1}}, "log": {}}))
        (env / "apps.py").write_text("old client")
        return t

    def test_python_profile_copies_the_folder_out_and_changes_back(self):
        from suites.base import HarnessRunConfig
        t = self.task(separate=True); d = pathlib.Path(t.metadata["dir"])
        (d / "environment/drop").mkdir(); (d / "environment/drop/y").write_text("y"); (d / "environment/keep").write_text("k")
        (d / "environment/.git").mkdir(); (d / "environment/.git/HEAD").write_text("h")
        seen = {}
        def invoke(task, host, trace, name, workdir, *rest):
            seen.update(name=name, workdir=workdir, files=sorted(p.name for p in host.iterdir()))
            (host / "out").mkdir(); (host / "out/answer.txt").write_text((host / "inputs/x").read_text())
            (host / "drop/y").unlink(); (host / "drop").rmdir(); (host / "tool").write_text("#!/bin/sh\necho hi"); (host / "a b").write_text("c")
            return 0, "", "", {}
        closed, grade = {}, harbor.grade
        def spy(d_, cfg_, image, box, network=False):
            closed.update(ls=box.sh("ls -A; ./tool; cat .git/HEAD").stdout.decode().split("\n")); return grade(d_, cfg_, image, box, network)
        harbor.grade = spy; self.addCleanup(setattr, harbor, "grade", grade)
        r = harbor.run_harbor_task(t, HarnessRunConfig(self.bin, "unused", container_bin=str(self.bin), python_wasi=True), invoke, self.root / "run")
        self.assertIsNone(r.error); self.assertTrue(r.resolved)
        self.assertEqual((seen["name"], seen["workdir"]), (None, "/work")); self.assertNotIn(".git", seen["files"])
        self.assertEqual(r.artifacts["changed"], ["a b", "drop", "drop/y", "out", "out/answer.txt", "tool"])
        self.assertEqual(closed["ls"][-3:], ["tool", "hi", "h"]); self.assertNotIn("drop", closed["ls"]); self.assertIn("a b", closed["ls"])

    def test_the_agent_cannot_change_the_action_log(self):
        t = self.app_task(); host = self.root / "h"; (host / "inputs").mkdir(parents=True)
        outside = self.root / "outside"; outside.write_text("safe"); log = host / "outputs/actions.jsonl"
        with lf.Apps(pathlib.Path(t.metadata["dir"]) / "environment/inputs/world.json", host) as apps:
            self.assertEqual(apps.handle(["update", "orders", "a", {"n": 2}]), {"value": {"state": "open", "n": 2}})
            self.assertFalse(apps.edited)
            log.unlink(); log.symlink_to(outside)       # drop the entry, and try to have the next one written elsewhere
            apps.handle(["create", "log", "z", {"m": 1}])
            self.assertTrue(apps.edited)
            for bad in (["update", "orders", "b", {"n": 1}], ["create", "orders", "a", {"n": 1}], ["update", "nope", "a", {"n": 1}], ["update", "orders", "a", {}],
                        ["update", "orders", "a", {"n": float("nan")}], ["get", "orders"], ["drop", "orders", "a", {"n": 1}], 7, ["get", "orders", ["a"]], ["list", []]):
                self.assertIn("error", apps.handle(bad), bad)
            log.write_text("")
        self.assertEqual([json.loads(l)["id"] for l in log.read_text().splitlines()], ["a", "z"])
        self.assertEqual(outside.read_text(), "safe")

    def test_which_tasks_suit_the_python_profile(self):
        self.assertIsNone(lf.misfit("Fix `/app/x.py` and https://a.b/c/d, a/b.", "/app"))
        self.assertIsNone(lf.misfit("In `/app`. Read `/data/x.csv`, start with `#!/usr/bin/env python3`. See /tests/test_a.py", "/app"))
        self.assertEqual(lf.outside("Work in /app. Use /app/x and /data/a.csv, /data/a.csv. The grader writes /logs/verifier/r.json", "/app"), ["/data/a.csv"])
        self.assertEqual([lf.folder_of(p) for p in ("/home/user/a/b", "/data/x", "/usr/local/bin/x", "/usr/bin/gcc", "/proc/1", "/var/log/a.log")],
                         ["/home/user", "/data", "/usr/local/bin", None, None, "/var/log"])
        self.assertIsNotNone(lf.misfit("x", "/"))
        for text in ("Fix `/analyze.py`", "run /usr/bin/gcc", "Fill in report.docx", "Watch `clip.mp4`", "Uses NumPy"):
            self.assertIsNotNone(lf.misfit(text, "/app"), text)
        self.assertIsNotNone(lf.misfit("x", None))
        with self.assertRaises(ValueError): lf.adapt("other instructions")

    def test_other_folders_in_the_instructions_are_copied_too(self):
        from suites.base import HarnessRunConfig
        t = self.task(); d = pathlib.Path(t.metadata["dir"])
        t.prompt = "Copy /data/in.txt to /home/user/out.txt. The route is /api/users."
        t.metadata["toml"]["environment"]["healthcheck"] = {"command": "mkdir -p /data && echo 7 > /data/in.txt && echo old > /data/drop"}
        (d / "tests/test.sh").write_text('[ "$(cat "$R/home/user/out.txt")" = 7 ] && [ ! -e "$R/data/drop" ] && [ ! -e "$R/api" ] && echo 1 > "$R/logs/verifier/reward.txt" || echo 0 > "$R/logs/verifier/reward.txt"')
        (d / "solution/solve.sh").write_text('mkdir -p "$R/home/user"; cp "$R/data/in.txt" "$R/home/user/out.txt"; rm "$R/data/drop"')
        def invoke(task, host, *rest):
            dirs = task.metadata["add_dirs"]
            self.assertEqual(sorted(dirs), ["/data", "/home/user"])
            (dirs["/home/user"] / "out.txt").write_text((dirs["/data"] / "in.txt").read_text()); (dirs["/data"] / "drop").unlink()
            return 0, "", "", {}
        r = harbor.run_harbor_task(t, HarnessRunConfig(self.bin, "unused", container_bin=str(self.bin), python_wasi=True), invoke, self.root / "run")
        self.assertIsNone(r.error); self.assertTrue(r.resolved, r)
        self.assertEqual(r.artifacts["changed"], ["/data/drop", "/home/user/out.txt"])
        c = harbor.check_task(t, str(self.bin), python=True)
        self.assertEqual((c.get("copied"), c["ok"]), (1.0, True), c)

    def test_a_named_folder_around_the_workspace_holds_it(self):
        class Box:
            def sh(self, script, *a, **k):
                import types
                return types.SimpleNamespace(returncode=1, stdout=b"d 1\n", stderr=b"")
        c = lf.Copies(Box(), "Use /srv/app/data/x", "/srv/app/code", self.root / "host")
        self.assertEqual((list(c.shared), c.workspace), (["/srv/app"], self.root / "host-0/code"))
        with self.assertRaises(ValueError):
            Box.sh = lambda *a, **k: __import__("types").SimpleNamespace(returncode=0, stdout=b"d 9999\n", stderr=b"")
            lf.folders(Box(), "Use /data/x", "/app")

    @unittest.skipUnless((INK.parent / "InkPython/wasmtime").exists(), "run make ink-python first")
    def test_apps_from_the_real_python_tool(self):
        from run_eval import make_ink_invoker
        from suites.base import HarnessRunConfig
        from test_eval_suite import MockOpenAIServer
        t = self.app_task(); t.prompt = "Go. " + lf.OLD_USAGE
        d = pathlib.Path(t.metadata["dir"]); (d / "tests/test.sh").write_text('cp outputs/actions.jsonl "$R/log"; cp inputs/apps.py "$R/client"; echo 1 > "$R/logs/verifier/reward.txt"')
        codes = ["import os; from inputs import apps; print(os.getcwd(), apps.apps(), apps.get('orders', 'a'))",
                 "print(apps.update('orders', 'a', {'state': 'done'})); print(open('/work/outputs/actions.jsonl').read())",
                 "open('outputs/actions.jsonl', 'w').close(); apps.get('orders', 'q')"]
        def model(req):
            i = sum(m["role"] == "tool" for m in req["messages"])
            return {"content": "done"} if i == len(codes) else {"tool_calls": [{"index": 0, "id": f"c{i}", "function": {"name": "eval_python", "arguments": json.dumps({"code": codes[i]})}}]}
        with MockOpenAIServer(model) as srv:
            cfg = HarnessRunConfig(INK, srv.url, container_bin=str(self.bin), python_wasi=True, native_files=True)
            r = harbor.run_harbor_task(t, cfg, make_ink_invoker(cfg), self.root / "run")
            results = [m["content"] for m in srv.requests[-1]["messages"] if m["role"] == "tool"]
        self.assertIsNone(r.error)
        self.assertIn("/work ['log', 'orders'] {'n': 1, 'state': 'open'}", results[0])
        self.assertIn('"op": "update"', results[1]); self.assertIn("orders has no record 'q'", results[2])
        self.assertIn("from inputs import apps", srv.requests[0]["messages"][1]["content"])
        self.assertEqual((r.artifacts["actions"], r.artifacts["edited_log"]), (1, True))
        box = next(self.root.glob("ink-harbor-*/client")).parent
        self.assertEqual(json.loads((box / "log").read_text()), {"op": "update", "app": "orders", "id": "a", "fields": {"state": "done"}})
        self.assertEqual((box / "client").read_text(), "old client")

    @unittest.skipUnless((INK.parent / "InkPython/wasmtime").exists(), "run make ink-python first")
    def test_other_folders_from_the_real_python_tool(self):
        from run_eval import make_ink_invoker
        from suites.base import HarnessRunConfig
        from test_eval_suite import MockOpenAIServer
        t = self.task(); t.prompt = "Copy /data/in.txt to /home/user/out.txt."
        t.metadata["toml"]["environment"]["healthcheck"] = {"command": "mkdir -p /data && echo 7 > /data/in.txt"}
        pathlib.Path(t.metadata["dir"], "tests/test.sh").write_text('[ "$(cat "$R/home/user/out.txt")" = 7 ] && echo 1 > "$R/logs/verifier/reward.txt" || echo 0 > "$R/logs/verifier/reward.txt"')
        calls = [("read_file", {"path": "/data/in.txt"}), ("eval_python", {"code": "open('/home/user/out.txt', 'w').write(open('/data/in.txt').read())"})]
        def model(req):
            i = sum(m["role"] == "tool" for m in req["messages"])
            return {"content": "done"} if i == len(calls) else {"tool_calls": [{"index": 0, "id": f"c{i}", "function": {"name": calls[i][0], "arguments": json.dumps(calls[i][1])}}]}
        with MockOpenAIServer(model) as srv:
            cfg = HarnessRunConfig(INK, srv.url, container_bin=str(self.bin), python_wasi=True, native_files=True)
            r = harbor.run_harbor_task(t, cfg, make_ink_invoker(cfg), self.root / "run")
            sent = srv.requests[-1]["messages"]
        self.assertIsNone(r.error); self.assertTrue(r.resolved, [m.get("content") for m in sent])
        self.assertIn("Files in /data:\nin.txt\n\n/home/user is empty.", sent[1]["content"])
        self.assertEqual((r.artifacts["folders"], r.artifacts["changed"]), (["/data", "/home/user"], ["/home/user/out.txt"]))

    def test_no_network_unless_asked(self):
        t = self.task(); harbor.check_task(t, str(self.bin))
        runs = [l for l in (self.root / "calls").read_text().splitlines() if l.startswith("run ")]
        self.assertTrue(runs and all("--network none" in l for l in runs))

    def test_image_names(self):
        self.assertEqual(ultraterminal.split_image("python:3.12-slim@sha256:9")[1:], ("library/python", "sha256:9", "docker.io/library/python@sha256:9"))
        self.assertEqual(ultraterminal.split_image("ghcr.io/a/b:t"), ("ghcr.io", "a/b", "t", "ghcr.io/a/b:t"))



class LocalBox:
    """Stands in for a container: its folders are real ones."""
    def __init__(self, bin):
        self.env = {**os.environ, "PATH": f"{bin}:{os.environ['PATH']}", "COPYFILE_DISABLE": "1"}

    def sh(self, script, timeout=60, workdir=None, data=None):
        return subprocess.run(["/bin/bash", "-c", script], cwd=workdir, input=data, capture_output=True, timeout=timeout, env=self.env)

    def put_tar(self, data, dest):
        subprocess.run(["tar", "-xf", "-", "-C", dest], input=data, check=True)


class ShellTest(unittest.TestCase):
    """Python's Bash commands and the local copies stay in step."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); base = pathlib.Path(tmp.name).resolve()
        self.there, self.here, bin = base / "app", base / "copy", base / "bin"
        for d in (self.there / "sub", self.there / ".git", bin): d.mkdir(parents=True)
        (self.there / "a.txt").write_text("a"); (self.there / "sub/b.txt").write_text("b"); (self.there / ".git/x").write_text("x")
        t = bin / "timeout"; t.write_text("#!/usr/bin/perl\nshift; shift; my $t = shift; my $p = fork; if (!$p) { setpgrp; exec @ARGV }\n"
                                          "$SIG{ALRM} = sub { kill 'KILL', -$p; exit 124 }; alarm $t; waitpid $p, 0; exit($? & 127 ? 128 + ($? & 127) : $? >> 8);\n"); t.chmod(0o755)
        self.box = LocalBox(bin); self.copies = lf.Copies(self.box, "Fix a.txt", str(self.there), self.here, True)
        home = lf.Shell.HOME; lf.Shell.HOME = str(base / "home"); self.addCleanup(setattr, lf.Shell, "HOME", home)
        self.shell = lf.Shell(self.box, self.copies)

    def run_(self, command, **k):
        import base64
        r = self.shell.run({"command": command, "cwd": str(self.there), "env": {}, "timeout": 20.0, **k})
        return r["code"], base64.b64decode(r["out"]).decode(), base64.b64decode(r["err"]).decode(), r["timed_out"]

    def test_both_ways(self):
        (self.here / "new.sh").write_text("#!/bin/sh\necho $1 $V; cat"); (self.here / "a.txt").unlink()
        import base64
        self.assertEqual(self.run_("ls; ./new.sh 'q w'; echo e >&2; exit 3", env={"V": "it's"}, stdin=base64.b64encode(b"in").decode()), (3, "new.sh\nsub\nq w it's\nin", "e\n", False))
        self.run_("mv sub/b.txt c.txt; mkdir -p d/e; echo x > d/e/f; ln -s c.txt l; rm new.sh; rmdir sub; cat .git/x > g")
        self.assertEqual(sorted(p.name for p in self.here.iterdir()), ["c.txt", "d", "g", "l"])      # a moved file keeps its old time
        self.assertEqual((self.here / "c.txt").read_text(), "b"); self.assertEqual(os.readlink(self.here / "l"), "c.txt"); self.assertEqual((self.here / "g").read_text(), "x")
        (self.here / "c.txt").write_text("B"); self.assertEqual(self.run_("cat l")[1], "B")
        self.run_("rm l; mkdir l; touch l/z; rm -r d; echo file > d")                                 # links and folders become something else
        self.assertTrue((self.here / "l/z").is_file()); self.assertFalse((self.here / "l").is_symlink()); self.assertEqual((self.here / "d").read_text(), "file\n")
        self.assertEqual(self.copies.back(self.box), ["a.txt", "c.txt", "d", "g", "l", "l/z", "sub", "sub/b.txt"]); self.assertTrue((self.there / ".git/x").exists())

    def test_limits(self):
        self.assertEqual(self.run_("echo first; sleep 9", timeout=1.0), (124, "first\n", "", True))
        self.assertEqual(self.run_("(sleep 1; echo late > late) & echo now")[1], "now\n")
        import time; time.sleep(1.3); self.run_("true"); self.assertEqual((self.here / "late").read_text(), "late\n")
        self.assertEqual(self.run_("echo " + "y" * 200000)[1], "y" * 200000 + "\n")
        self.run_(f"head -c {lf.FETCH_MB * 1048576 + 9} /dev/zero > big; echo s > small"); self.assertEqual([(self.here / n).exists() for n in ("big", "small")], [False, True])
        self.copies.back(self.box); self.assertTrue((self.there / "big").exists())                    # what wasn't fetched isn't deleted

    @unittest.skipUnless((INK.parent / "InkPython/wasmtime").exists(), "run make ink-python first")
    def test_from_ink(self):
        from scripted_server import MockOpenAIServer
        code = "open('p.py','w').write('print(open(\"a.txt\").read()*2)'); import subprocess; print(subprocess.check_output(['python3','p.py'])); bash('echo hi > made')\nprint(open('made').read())"
        with self.shell, MockOpenAIServer(lambda r: {"content": "ok"} if len(r["messages"]) > 2 else {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "eval_python", "arguments": json.dumps({"code": code})}}]}) as srv:
            t = self.here.parent / "t.json"
            subprocess.run([INK, "--server", srv.url, "--dir", self.here, "--quiet", "--python", "--native-files", "--python-root", self.there, "--command-runner", self.shell.program, "--trace", t, "-p", "x"], check=True, timeout=60)
        self.assertEqual(json.loads(t.read_text())["turns"][0]["tool_results"][0]["stdout"].split(), ["b'aa\\n'", "hi"]); self.assertIsNone(self.shell.error)

    def test_what_fits(self):
        self.assertIsNone(lf.misfit("Compile /usr/src/x.c with numpy to out.xlsx", "/app", True)); self.assertIsNotNone(lf.misfit("Watch /app/a.mp4", "/app", True))


if __name__ == "__main__":
    unittest.main()
