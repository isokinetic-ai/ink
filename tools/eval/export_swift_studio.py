"""Recheck Q4_K Swift workspaces and package clean apps without launching them."""
import argparse
from collections import Counter
import json
from pathlib import Path
import plistlib
import re
import subprocess

from curate_teacher import reject
from swift_studio_grade import check


def package(workspace, destination, name):
    source = destination/"Sources"
    source.mkdir(parents=True)
    for f in workspace.iterdir():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.swift", f.name) or f.is_symlink():
            raise ValueError(f)
        (source/f.name).write_bytes(f.read_bytes())
    contents = destination/(name+".app")/"Contents"
    binary = contents/"MacOS"/name
    binary.parent.mkdir(parents=True)
    subprocess.run(["/usr/bin/xcrun","--sdk","macosx","swiftc","-parse-as-library",
                    *sorted(source.glob("*.swift")), "-o",binary], check=True, timeout=60)
    (contents/"Info.plist").write_bytes(plistlib.dumps(dict(
        CFBundleExecutable=name, CFBundleName=name, CFBundlePackageType="APPL",
        CFBundleIdentifier="local.ink.swiftstudio."+name.lower(), CFBundleVersion="1",
        CFBundleShortVersionString="1.0", NSPrincipalClass="NSApplication")))


def classify(trace, spec):
    builds = [r for turn in trace["turns"] for r in turn["tool_results"] if r["name"]=="build_swift"]
    if not builds or builds[-1].get("stdout","").strip():
        return "review"
    if spec["initial"]:
        return "repair" if len(builds)==2 else "review"
    return "scratch" if len(builds)==1 else "review"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curriculum", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    root = args.curriculum/"train"
    tasks = {p.parent.name:json.loads(p.read_text()) for p in root.glob("*/task.json")}
    args.out.mkdir(parents=True, exist_ok=False)
    selected = {}
    counts = Counter()
    for run in args.runs:
        cfg = json.loads((run/"manifest.json").read_text())
        if not all(cfg[k] for k in ("swift_build","python_wasi","native_files")) or cfg["lora"]:
            raise ValueError("Expected a Python + Tools Swift run without an adapter")
        for trace in map(json.loads,(run/"traces.jsonl").read_text().splitlines()):
            task = trace["task_id"]
            reason = reject(trace,tasks)
            if reason or task in selected:
                counts[reason or "duplicate"] += 1
                continue
            spec = json.loads((root/task/"expected.json").read_text())
            ws = run/"tasks"/task/"workspace"
            if not check(spec,ws,trace):
                raise ValueError(f"Final workspace differs from verified build for {task}")
            kind = classify(trace,spec)
            counts[kind] += 1
            if kind=="review":
                continue
            if kind=="scratch":
                package(ws,args.out/"apps"/task,task.split("_")[-1].title())
            selected[task] = dict(task_id=task, family=task.split("_",1)[1], split="train",
                                  domain="code", language="swift", teacher="Q4_K", run=str(run),
                                  seed=cfg["seed"], kind=kind, messages=trace["full_messages"],
                                  tools=json.loads(trace["tool_schema_json"]))
    for kind in ("clean","scratch","repair"):
        with (args.out/(kind+".jsonl")).open("w") as f:
            for key,row in sorted(selected.items()):
                if kind in ("clean",row["kind"]):
                    print(json.dumps(row),file=f)
    print(dict(counts),"selected",len(selected),"missing",sorted(set(tasks)-selected.keys()))


if __name__ == "__main__":
    main()
