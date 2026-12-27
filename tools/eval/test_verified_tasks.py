import unittest
from verified_tasks import cases, MAKERS
from verified.common import Replay
from verified.strings import verify


class VerifiedTaskTests(unittest.TestCase):
    def test_splits(self):
        def families(seed):
            return {s:{c.family for c in rows} for s,rows in cases(seed, 2)}
        f = families(1)
        self.assertEqual(f, families(902))
        self.assertEqual([len(v) for v in f.values()], [324,30,30])
        self.assertEqual(len(set.union(*f.values())),384)

    def test_references(self):
        batch = []
        for split,rows in cases(71,1):
            for track, make in MAKERS.items():
                case = next(c for c in rows if c.track == track)
                row,spec,*js = make(case)
                self.assertEqual(row["split"],split)
                self.assertNotEqual(spec["initial"],{**spec["initial"],**spec["changes"]})
                self.assertEqual(row["messages"][-1]["role"],"assistant")
                for call,obs in zip(row["messages"][2:-1:2],row["messages"][3:-1:2]):
                    self.assertEqual(call["tool_calls"][0]["id"],obs["tool_call_id"])
                    self.assertEqual(call["tool_calls"][0]["function"]["name"],obs["name"])
                batch.extend(js)
        verify(batch)

    def test_reject_ambiguous_and_extra_changes(self):
        t = Replay(None,"repair",{"a.py":"a a"})
        with self.assertRaises(ValueError):
            t.call("edit_file",path="a.py",old_text="a",new_text="b")
        t.call("write_file",path="stray",content="unexpected")
        with self.assertRaises(ValueError):
            t.finish({},"done","python",0)

    def test_bad_js_rejected(self):
        import subprocess
        from unittest.mock import patch
        real = subprocess.run
        with patch("subprocess.run", side_effect=lambda *a, **kw: real(*a, **kw, stderr=subprocess.PIPE)):
            with self.assertRaises(subprocess.CalledProcessError):
                verify([("module.exports = () => []", [[["x"],["x"]]])])


class AppleTraceTests(unittest.TestCase):
    def test_normalized_observations(self):
        from verified_merge import normalize
        self.assertEqual(normalize('/private/var/folders/xx/tmp/ink-pkg-r123/Package.swift'), './Package.swift')
        self.assertEqual(normalize('Resolved 2 packages in 21ms\n'), 'Resolved 2 packages\n')

    def test_apple_sources(self):
        from verified import swift
        from verified.common import Case
        for track in ("swift", "swiftui"):
            for i in range(8):
                row,spec,source = getattr(swift,track)(Case(track,i,i,i,0,71,"train"))
                self.assertEqual(row["domain"],"code")
                self.assertTrue(spec["changes"])
                self.assertIn(next(iter(spec["changes"].values())).removeprefix("import SwiftUI\n"),source)
                if track=="swift":
                    self.assertEqual(source.count("precondition("),6)

    def test_local_package_contracts(self):
        from verified import packages
        from verified.common import Case
        from unittest.mock import patch
        with patch.object(packages,"project",side_effect=lambda *args: args):
            for track in ("swiftpm","npm","pip","uv"):
                for i in range(8):
                    fixture = getattr(packages,track)(Case(track,i,i,0,0,71,"train"))
                    _,prompt,initial,focus,target,cmd,*_ = fixture
                    self.assertTrue(prompt and target and set(focus) <= initial.keys())
                    self.assertNotIn("https://",str(target))
                    if track=="pip":
                        self.assertIn("--no-index",cmd)
                        self.assertIn("--dry-run",cmd)
                    if track in ("npm","uv"):
                        self.assertIn("--offline",cmd)
