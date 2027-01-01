"""Verify the last linked input snapshot, and require real compiler feedback on repairs."""
from pathlib import Path
import hashlib
import json
import re


def fingerprint(sources):
    h = hashlib.sha256()
    for name, text in sorted(sources.items()):
        h.update(name.encode()+b"\0"+text.encode()+b"\0")
    return h.hexdigest()


def check(spec, workspace, trace):
    files = list(workspace.iterdir())
    if not files or any(f.is_symlink() or not f.is_file() or f.suffix != ".swift"
                        or f.stat().st_size > 65536 for f in files):
        return False
    sources = {f.name:f.read_bytes().decode() for f in files}
    builds = [(turn["turn"], r) for turn in trace["turns"] for r in turn["tool_results"]
              if r["name"] == "build_swift"]
    if not builds or builds[-1][1].get("value") != "Build succeeded sha256="+fingerprint(sources):
        return False
    if spec["initial"]:
        first, result = builds[0]
        if (first >= builds[-1][0] or "error:" not in result.get("stdout","")
                or result.get("value") != "Build failed sha256="+fingerprint(spec["initial"])):
            return False
        return sources == spec["target"]
    code = "\n".join(sources.values())
    code = re.sub(r"(?s)/\*.*?\*/|//[^\n]*", "", code)
    return (len(sources) >= spec["files"] and all(re.search(pattern, code) for pattern in spec["patterns"])
            and not re.search(r"fatalError\s*\(|#if\s+false", code))


def grade(workspace, trace, answer):
    spec = json.loads(Path(__file__).with_name("expected.json").read_text())
    try:
        ok = check(spec, workspace, trace)
    except (KeyError, ValueError, OSError):
        ok = False
    return dict(resolved=ok, score=float(ok))
