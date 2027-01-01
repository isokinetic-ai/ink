"""Recheck every saved revision. Source probes supplement real compiler evidence."""
import argparse
import json
from pathlib import Path
import re

from curate_teacher import reject
from export_swift_studio import package
from swift_iterations import TRAIN, AUDIT
from swift_studio_grade import fingerprint


# Each row adds checks that must continue to pass at every later revision.
PROBES = {
    "Links": [
        ["Identifiable","Codable","TextField","List",r"\.(?:append|insert)\("],
        ["trimmingCharacters",r"\.disabled\(","https",r"\.host"],
        [r"\.contextMenu","Undo Delete","remove",r"\.insert\("],
        ["UserDefaults","JSONEncoder","JSONDecoder",'"bookmarks"'],
        [r"\.searchable",r"\.filter","isEmpty|ContentUnavailableView","localizedCaseInsensitiveContains|lowercased|caseInsensitive"]],
    "Queue": [
        ["List","priority","async",r"\.task\b","ProgressView"],
        [r"\.toolbar","Refresh",r"Task\.sleep",r"\.disabled\("],
        ["Simulate Failure","Retry","throw","catch"],
        ["star","favorite|pinned"],
        ["Favorites Only","Show All","isEmpty|ContentUnavailableView",r"\.filter"]],

    "Ledger": [
        ["Identifiable", "Expense", "TextField", "List", r"\.(?:append|insert)\(", r"\.reduce\(|\.sum\b"],
        [r"\.disabled\(", "trimmingCharacters",r"\.contextMenu",r"\.remove"],
        [r"\.searchable", r"\.filter", "subtotal|matching|filteredTotal"],
        ["Codable", "UserDefaults", '"expenses"', "JSONEncoder", "JSONDecoder"]],
    "Draft": [
        ["TextEditor",r'@AppStorage\(\s*"draft"', '"Clear"',r"\.split\b|\.components\(|enumerateSubstrings|wordCount"],
        [r"\.confirmationDialog\(|\.alert\(",r"\.destructive",r"\.cancel",r"\.disabled\("],
        [r"Settings\s*\{", "Stepper", r"12\s*\.\.\.\s*32", r'@AppStorage\(\s*"fontSize"',r"\.font\("],
        ['"Show Words"',r'@AppStorage\(\s*"showWords"',r"\.count","Toggle"]],
    "Pantry": [
        ["Identifiable","TextField",r"\.(?:append|insert)\(","Toggle|checkmark",r"\.filter|\.reduce"],
        ["Hide Purchased",r"\.filter|\bif\b"],
        [r"\.removeAll|=\s*\w+\.filter",r"\.disabled\(","ContentUnavailableView|isEmpty"],
        ['"Remove Purchased"',r"\.confirmationDialog\(|\.alert\(",r"\.cancel",r'@AppStorage\(\s*"hidePurchased"']],
    "Focus": [
        [r"Timer\.publish", r"\.onReceive", "Start","Pause","Reset","25|1500"],
        ["Picker",r"\.segmented",r"\.onChange|Binding\(",r"\b5\b|300"],
        ["Stepper",r'@AppStorage\(\s*"focusMinutes"',r"\.disabled\(",r"1\s*\.\.\.\s*60"],
        [r"\.keyboardShortcut\(\s*\.return",r'\.keyboardShortcut\(\s*"r"',r"==\s*0|<=\s*0|>\s*0"]],
    "Library": [
        ["Identifiable","author","title","List","Toggle|checkmark|finished"],
        ["Picker",r"\.segmented","Reading","Finished",r"\.filter"],
        ["UserDefaults",'"books"',"JSONEncoder","JSONDecoder","Codable"],
        [r"\.contextMenu",r"\.confirmationDialog\(|\.alert\(",r"\.remove"]],
    "Board": [
        ["ColorPicker","Grid","TextField",r"\.(?:append|insert)\("],
        ["star", "Favorites Only", "Toggle",r"\.filter"],
        ["Settings", "Stepper",r'@AppStorage\(\s*"columns"',r"2\s*\.\.\.\s*6"],
        [r"\.contextMenu",r"\.remove","isEmpty|ContentUnavailableView"]],
}


def probe(name, stage, sources):
    code = re.sub(r"(?s)/\*.*?\*/|//[^\n]*", "", "\n".join(sources.values()))
    patterns = ["@main", "WindowGroup", "import SwiftUI"]
    for requirements in PROBES[name][:stage]:
        patterns.extend(requirements)
    if name=="Pantry" and stage==3:
        patterns.append('"Clear Purchased"')
    missing = [p for p in patterns if not re.search(p,code,re.I)]
    required = {"Ledger":"Expense.swift","Library":"Book.swift","Links":"Bookmark.swift","Queue":"TicketService.swift"}
    if name in required and required[name] not in sources:
        missing.append("model file")
    if (name=="Pantry" or name in required) and len(sources)<2:
        missing.append("separate files")
    if name=="Pantry" and stage==4 and '"Clear Purchased"' in code:
        missing.append("old button name")
    return missing


def inspect_stage(name, stage, t, previous, sources, old_digest, prompts):
    messages = t["full_messages"]
    if messages[:len(previous)] != previous or t["prompt"] != prompts[stage-1]:
        raise ValueError(f"History mismatch at {name} {stage}")
    if [m["content"] for m in messages if m["role"]=="user"] != prompts[:stage]:
        raise ValueError("Missing user message or future request leaked")
    digest = fingerprint(sources)
    builds = [r for u in t["turns"] for r in u["tool_results"] if r["name"]=="build_swift"]
    linked = bool(builds and builds[-1]["value"]=="Build succeeded sha256="+digest)
    missing = probe(name,stage,sources)
    valid = linked and digest != old_digest and not missing
    # Trace messages are cumulative. Tool telemetry is scoped to this request.
    local = dict(t,full_messages=messages[len(previous):],eval={"resolved":valid})
    reason = reject(local,{name:dict(prompt=prompts[stage-1])})
    if not reason and (len(builds)!=1 or builds[-1]["stdout"].strip()):
        reason = "build_review"
    return dict(stage=stage, digest=digest, linked=linked, changed=digest!=old_digest, missing=missing,
                compiler_recovery=bool(linked and not builds[-1]["stdout"].strip() and
                                       any(r["value"].startswith("Build failed") for r in builds[:-1])),
                selection=reason or "clean", builds=len(builds), errors=t["summary"]["tool_errors_count"],
                tokens=t["summary"]["total_completion_tokens"], peak=t["summary"]["peak_context_tokens"])


def evaluate(root):
    manifest = json.loads((root/"manifest.json").read_text())
    split = manifest["split"]
    pool = {"train":TRAIN,"audit":AUDIT}[split]
    for name,prompts in manifest["prompts"].items():
        if prompts!=pool[name]:
            raise ValueError("Unknown curriculum revision")
        folder = root/name
        traces = list(map(json.loads,(folder/"session.jsonl").read_text().splitlines()))
        previous, digest, reports = [], None, []
        for i,t in enumerate(traces,1):
            sources = {f.name:f.read_bytes().decode() for f in (folder/f"stage{i}").iterdir()}
            report = inspect_stage(name,i,t,previous,sources,digest,prompts)
            reports.append(report)
            previous,digest = t["full_messages"],report["digest"]
        yield name, split, manifest["seed"], traces, reports


def followups(messages, stages=None):
    """Keep the initial build as context, with loss only on later assistant turns."""
    result, users = [], 0
    for message in messages:
        users += message["role"] == "user"
        if message["role"] == "assistant" and (users < 2 or (stages and stages[users-1]["selection"] != "clean")):
            message = dict(message, train=False)
        result.append(message)
    return result


def request_examples(row):
    """A cumulative input per revision with loss on exactly that follow-up."""
    messages = row["messages"]
    starts = [i for i,m in enumerate(messages) if m["role"]=="user"] + [len(messages)]
    if len(starts) != row["requests"]+1:
        raise ValueError("Wrong number of request boundaries")
    for i in range(1, row["requests"]):
        if row["stages"][i]["selection"] != "clean":
            continue
        context = [dict(m,train=False) if m["role"]=="assistant" else m for m in messages[:starts[i]]]
        current = messages[starts[i]:starts[i+1]]
        yield dict(row, history_clean=all(s["selection"]=="clean" for s in row["stages"][:i]),
                   task_id=f'{row["task_id"]}_r{i+1}', requests=i+1,
                   complete=row["complete"] and i+1==row["requests"], stages=row["stages"][:i+1],
                   messages=context+current)


def candidate(stages):
    """Stop on a violated requirement. A repaired, linked build is context only."""
    end = 0
    for i,stage in enumerate(stages,1):
        if stage["selection"]=="clean":
            end = i
        elif not (stage["selection"]=="build_review" and stage["compiler_recovery"]):
            break
    clean = sum(s["selection"]=="clean" for s in stages[1:end])
    return clean, int(all(s["selection"]=="clean" for s in stages[:end])), end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    selected, report = {}, {}
    for run in args.runs:
        for name,split,seed,traces,stages in evaluate(run):
            report[str(run)+"/"+name] = stages
            print(name,[(r["selection"],r["missing"]) for r in stages])
            if split != "train":
                continue
            score = candidate(stages)
            length = score[-1]
            if length and (name not in selected or score>selected[name][0]):
                selected[name] = score,run,seed,traces[length-1],stages[:length]
    if not args.out:
        return
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"checks.json").write_text(json.dumps(report,indent=2))
    if not selected:
        return
    followup_dir = args.out/"followups"
    followup_dir.mkdir()
    with (args.out/"clean.jsonl").open("w") as clean, (followup_dir/"clean.jsonl").open("w") as extra, \
            (args.out/"after_repair.jsonl").open("w") as repaired, \
            (args.out/"by_request.jsonl").open("w") as requests:
        for name in sorted(selected):
            score,run,seed,t,stages = selected[name]
            _,all_clean,length = score
            row = dict(task_id="swift_iterations_"+name,domain="code",language="swift",family=name,
                       teacher="Q4_K",split="train",seed=seed,run=str(run),requests=length,
                       complete=length==len(TRAIN[name]),messages=t["full_messages"],
                       tools=json.loads(t["tool_schema_json"]),stages=stages)
            if all_clean:
                print(json.dumps(row),file=clean)
            if length >= 2:
                masked = dict(row,messages=followups(row["messages"],stages))
                print(json.dumps(masked),file=extra if all_clean else repaired)
                for example in request_examples(dict(row, initial_clean=stages[0]["selection"]=="clean")):
                    print(json.dumps(example),file=requests)
            if row["complete"]:
                package(run/name/f"stage{length}",args.out/"apps"/name,name)


if __name__ == "__main__":
    main()
