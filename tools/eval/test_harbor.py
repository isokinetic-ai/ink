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
 exec) [ "$1" = -i ] && shift; [ "$1" = -w ] && shift 2; R="$FAKE_ROOT/$1"; s=$(printf %s "$4" | sed -E "s#(^|[ '\"])/(logs|tests|work|solution)#\1$R/\2#g; s#-C '?/'? #-C $R #; s#-C '/'#-C '$R'#; s#-C / #-C $R #; s#\"/[\$]p\"#\"$R/\$p\"#"); cd "$R/work"; R=$R exec /bin/bash -c "$s";;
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
        for text in ("Read `/data/x.csv`", "write /application", "Fill in report.docx", "Uses NumPy"):
            self.assertIsNotNone(lf.misfit(text, "/app"), text)
        self.assertIsNotNone(lf.misfit("x", None))
        with self.assertRaises(ValueError): lf.adapt("other instructions")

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

    def test_no_network_unless_asked(self):
        t = self.task(); harbor.check_task(t, str(self.bin))
        runs = [l for l in (self.root / "calls").read_text().splitlines() if l.startswith("run ")]
        self.assertTrue(runs and all("--network none" in l for l in runs))

    def test_image_names(self):
        self.assertEqual(ultraterminal.split_image("python:3.12-slim@sha256:9")[1:], ("library/python", "sha256:9", "docker.io/library/python@sha256:9"))
        self.assertEqual(ultraterminal.split_image("ghcr.io/a/b:t"), ("ghcr.io", "a/b", "t", "ghcr.io/a/b:t"))


if __name__ == "__main__":
    unittest.main()
