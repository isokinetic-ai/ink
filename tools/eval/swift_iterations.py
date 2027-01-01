"""Replay feature requests one at a time in a live Ink CLI session."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

SYSTEM = ("Build native macOS SwiftUI apps with @main and WindowGroup in top-level .swift files. "
          "Use write_file and edit_file or eval_python. Keep earlier features unless the user changes them. "
          "For every request call build_swift with {} after editing, fix compiler errors and rebuild. "
          "No shell or package manifest. Do not claim to run the app. Keep replies short.")

# Later requests are deliberately withheld until the preceding trace has been recorded.
TRAIN = {
    "Links": [
        "Build a native Mac bookmark manager. Let me add a title and URL and show them in a List. Use a separate Bookmark.swift with an Identifiable, Codable model. Keep it local, no network calls.",
        "I pasted junk by accident. Disable Add unless the trimmed title is nonempty and the URL has a host and an http or https scheme. Clear both fields after a successful addition.",
        "Now add a context menu Delete option and an Undo Delete button that restores the last deleted bookmark at its original position. Disable undo when there is nothing to restore.",
        "Keep bookmarks across launches using JSON in UserDefaults under bookmarks. Save on add, delete and undo. Keep the undo history in memory only.",
        "I need to find things faster. Add .searchable matching either title or URL, ignoring case. Delete and undo must still use positions in the full list. Show a no-results message when a search has no matches."
    ],
    "Queue": [
        "Build a native Mac support inbox. Show a List of sample tickets with a title and priority. Load them on startup with .task from an async mock function in TicketService.swift. No real network. Show a ProgressView while loading.",
        "Add a toolbar Refresh button and prevent overlapping reloads. Simulate a short delay with Task.sleep. Keep the old tickets visible during refresh.",
        "I need to test failure handling. Add a Simulate Failure toggle which makes the mock throw on refresh. Show a friendly error with a Retry button. Don't lose previously loaded tickets.",
        "I'd like to pin urgent tickets myself. Add a star button per row. Keep favorites across refreshes by using stable ticket IDs and storing the favorites separately from the fetched tickets.",
        "Add a Favorites Only toggle. If there are no favorites show an empty state with a Show All button that clears the filter. Keep the refresh and error UI accessible."
    ],
    "Ledger": [
        "Make me a small expense tracker for macOS. Let me enter a description and amount, add an expense and see the list with a total. Use a separate Expense.swift for the Identifiable model.",
        "I sometimes mistype the amount. Disable Add for a blank description or a nonpositive or invalid amount. Let me delete a row using its context menu.",
        "Now let me search descriptions with .searchable. When I filter, show both the matching subtotal and the overall total. Deleting a filtered item should still delete the right one.",
        "I need these to survive relaunch. Make Expense Codable and save the full list as JSON in UserDefaults under expenses. Restore it on startup, including after I delete something."
    ],
    "Draft": [
        "Build a lightweight Mac writing app with a TextEditor, a live word count and a Clear button. Persist the draft with @AppStorage under draft.",
        "I keep hitting Clear by mistake. Ask me to confirm with a destructive action and a Cancel option. Disable Clear for an empty draft.",
        "Add a separate Settings scene with a Stepper for the editor font size, from 12 through 32 points. Store it in @AppStorage under fontSize and use it in the editor.",
        "Actually, I want to see character count instead of word count by default. Keep word count available via a Show Words toggle in Settings. Persist that preference under showWords."
    ],
    "Pantry": [
        "Build a macOS shopping list. I want to add named items, tick them off with toggles and see how many are left. Use an Identifiable item model in a separate file. Duplicate names should work.",
        "It's getting long. Add a Hide Purchased toggle. I should still be able to uncheck things when I turn it off. Keep each item's identity stable.",
        "Add a Clear Purchased button that removes only checked items. Disable it when nothing is checked. Show an empty state when the visible list is empty.",
        "Change that last button to say Remove Purchased, add a confirmation dialog with a cancel option before removal, and remember Hide Purchased with @AppStorage under hidePurchased."
    ],
    "Focus": [
        "Build a Mac focus timer. Start at 25 minutes, show minutes and seconds, and give me Start, Pause and Reset controls. Use Timer.publish with onReceive.",
        "Add a short break mode of 5 minutes using a segmented picker. Switching modes should stop and reset the timer to the selected duration.",
        "Let me customize the focus duration using a Stepper from 1 to 60 minutes, disabled while running. Remember it with @AppStorage under focusMinutes. Leave the break duration alone.",
        "Please add keyboard shortcuts for starting with Command-Return and resetting with Command-R. Make it clear when time is up and never count below zero."
    ],
}

AUDIT = {
    "Library": [
        "Build a simple Mac reading list. Add books by title and author, show both in a List and let me mark each book finished. Use a separate Book.swift for the Identifiable model.",
        "Add a segmented filter for All, Reading and Finished. Show the number of unfinished books even when I filter.",
        "Make the library persistent with Codable and JSON in UserDefaults under books. Preserve the finished flags across launches.",
        "Add a context menu to delete a book, with confirmation. It must work in the filtered view and the deletion should persist."
    ],
    "Board": [
        "Build a SwiftUI Mac app for collecting colors. Let me name a color, choose it with ColorPicker, add it to a palette and see named swatches in a grid.",
        "Add a star button to each swatch and a Favorites Only toggle for the grid. Don't lose any colors when filtering.",
        "Add a separate Settings scene with a Stepper for the number of grid columns from 2 through 6. Persist it as columns using @AppStorage.",
        "I want a friendly empty state for an empty palette and a different message when no favorites match. Also let me remove a color using a context menu."
    ],
}


def next_trace(proc, path, stage, timeout=600):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if path.exists():
            lines = path.read_bytes().splitlines(keepends=True)
            if len(lines) >= stage and lines[stage-1].endswith(b"\n"):
                return json.loads(lines[stage-1])
        if proc.poll() is not None:
            raise RuntimeError(f"{path}: ink exited {proc.returncode}, see stderr.log")
        time.sleep(.2)
    raise TimeoutError(path)


def episode(args, name, prompts):
    folder = (args.out/name).resolve()
    ws = folder/"workspace"
    ws.mkdir(parents=True)
    trace = folder/"session.jsonl"
    cmd = [".build/release/ink", "--server", args.server, "--dir", str(ws),
           "--python","--native-files","--swift-build","--detect-repeats","--quiet",
           "--ctx","24576","--max-tokens","2048","--max-turns","14","--reasoning-effort","low",
           "--seed",str(args.seed),"--temperature","0.6","--top-p","0.95","--min-p","0.02",
           "--extra-system",SYSTEM+(" "+args.guidance if args.guidance else ""),"--trace-jsonl",str(trace),"--task-id",name,"--suite","swift_iterations"]
    (folder/"command.json").write_text(json.dumps(cmd))
    with (folder/"stderr.log").open("w") as log:
        proc = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log,text=True)
        try:
            for i,prompt in enumerate(prompts,1):
                print(prompt,file=proc.stdin,flush=True)
                t = next_trace(proc,trace,i)
                if t["prompt"] != prompt:
                    raise ValueError("Unexpected session prompt")
                stage = folder/f"stage{i}"
                stage.mkdir()
                for src in ws.iterdir():
                    if src.is_symlink() or not src.is_file() or src.suffix != ".swift" or src.stat().st_size>65536:
                        raise ValueError(f"Unexpected workspace entry {src}")
                    (stage/src.name).write_bytes(src.read_bytes())
                builds = [r["value"][:15] for u in t["turns"] for r in u["tool_results"] if r["name"]=="build_swift"]
                print(name,i,t["summary"]["exit_reason"],t["summary"]["tool_errors_count"],builds,flush=True)
                if t["summary"]["exit_reason"] != "completed":
                    break
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--server",default="http://127.0.0.1:18979")
    p.add_argument("--seed",type=int,default=1042)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--only",nargs="+")
    p.add_argument("--guidance", default="")
    args = p.parse_args()
    pool = AUDIT if args.audit else TRAIN
    selected = {n:pool[n] for n in (args.only or pool)}
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"manifest.json").write_text(json.dumps(dict(seed=args.seed,server=args.server,guidance=args.guidance,
        split="audit" if args.audit else "train",prompts=selected),indent=2))
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda name: episode(args,name,selected[name]),selected))
