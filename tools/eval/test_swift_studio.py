import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from swift_studio import materialize
from swift_studio_grade import check, fingerprint


def build(files, ok):
    return {"name":"build_swift", "stdout":"" if ok else "error: fixture",
            "value":("Build succeeded" if ok else "Build failed")+" sha256="+fingerprint(files)}


class SwiftStudioTests(unittest.TestCase):
    def test_diagnostics_required_and_no_edits_after_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"suite"
            materialize(root)
            self.assertEqual(len(list((root/"train").iterdir())), 12)
            self.assertEqual(len(list((root/"audit").iterdir())), 4)
            for folder in root.glob("*/*_fix_*"):
                spec = json.loads((folder/"expected.json").read_text())
                ws = folder/"workspace"
                for name, text in spec["target"].items():
                    (ws/name).write_text(text)
                trace = dict(turns=[dict(turn=2, tool_results=[build(spec["target"],True)])])
                self.assertFalse(check(spec,ws,trace))
                trace["turns"].insert(0,dict(turn=1,tool_results=[build(spec["initial"],False)]))
                self.assertTrue(check(spec,ws,trace))
                (ws/"DeskView.swift").write_text("// edited")
                self.assertFalse(check(spec,ws,trace))

    def test_feature_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"suite"
            materialize(root)
            folder = next(root.glob("train/*_new_tally"))
            spec = json.loads((folder/"expected.json").read_text())
            files = {"Main.swift":'import SwiftUI\n@main struct Empty: App {var body: some Scene {WindowGroup {Text("Empty")}}}'}
            (folder/"workspace/Main.swift").write_text(files["Main.swift"])
            trace = dict(turns=[dict(turn=1,tool_results=[build(files,True)])])
            self.assertFalse(check(spec,folder/"workspace",trace))


if __name__ == "__main__":
    # Explicit integration check. Ordinary test discovery needs no Xcode build access.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)/"suite"
        materialize(root)
        for folder in sorted(root.glob("*/*_fix_*")):
            spec = json.loads((folder/"expected.json").read_text())
            for version in ("initial","target"):
                for name,text in spec[version].items():
                    (Path(tmp)/name).write_text(text)
                result = subprocess.run(["xcrun","--sdk","macosx","swiftc","-parse-as-library",
                                         "DeskApp.swift","DeskView.swift","-o","DeskApp"],
                                        cwd=tmp, capture_output=True, text=True, timeout=45)
                if version == "initial":
                    assert result.returncode and "DeskView.swift:" in result.stderr and "error:" in result.stderr, result.stderr
                else:
                    assert result.returncode == 0, result.stderr
            print(folder.name, "failed then linked", flush=True)
