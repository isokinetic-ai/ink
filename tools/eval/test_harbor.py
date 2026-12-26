"""Harbor suite tests without containers: a stand-in `container` command runs scripts in a temporary folder."""
import json, os, pathlib, subprocess, sys, tempfile, unittest
sys.path.insert(0, str(pathlib.Path(__file__).parent))
if sys.version_info < (3, 11):
    raise unittest.SkipTest("needs Python 3.11 for tomllib")
from suites import harbor
import ultraterminal

FAKE = r'''#!/bin/bash
# Each container is a folder; absolute paths used by the suite are redirected into it.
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

    def test_no_network_unless_asked(self):
        t = self.task(); harbor.check_task(t, str(self.bin))
        runs = [l for l in (self.root / "calls").read_text().splitlines() if l.startswith("run ")]
        self.assertTrue(runs and all("--network none" in l for l in runs))

    def test_image_names(self):
        self.assertEqual(ultraterminal.split_image("python:3.12-slim@sha256:9")[1:], ("library/python", "sha256:9", "docker.io/library/python@sha256:9"))
        self.assertEqual(ultraterminal.split_image("ghcr.io/a/b:t"), ("ghcr.io", "a/b", "t", "ghcr.io/a/b:t"))


if __name__ == "__main__":
    unittest.main()
