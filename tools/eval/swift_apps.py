"""Fresh SwiftUI holdout. Build only trusted fixtures, never execute generated code."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from teacher_curriculum import js

APP = """import SwiftUI

@main
struct DeskApp: App {
    var body: some Scene {
        WindowGroup { DeskView() }
    }
}
"""

CASES = {
    "counter": ('private var count = 0', 'Button("Add") { count += 1 }',
                'private var', '@State private var', 'Make count local SwiftUI state so the Add button can increment it.'),
    "preference": ('@State private var compact = false', 'Toggle("Compact", isOn: $compact)',
                   '@State', '@AppStorage("compact")', 'Persist compact across launches with AppStorage using the key compact.'),
    "navigation": ('', 'NavigationLink("Details") { Text("Details") }',
                   'NavigationLink("Details") { Text("Details") }',
                   'NavigationStack { NavigationLink("Details") { Text("Details") } }',
                   'Wrap the existing link in a NavigationStack on the same line with a space inside each new brace.'),
    "binding": ('@State private var name = ""', 'TextField("Name", text: name)',
                'text: name', 'text: $name', 'Pass a binding to the name field using the projected value.'),
    "search": ('@State private var query = ""', 'List(["Oak", "Pine"], id: \\.self) { Text($0) }',
               '["Oak", "Pine"]', '["Oak", "Pine"].filter { query.isEmpty || $0.localizedCaseInsensitiveContains(query) }',
               'Filter the array inline with .filter { query.isEmpty || $0.localizedCaseInsensitiveContains(query) } before passing it to List.'),
    "shortcut": ('@State private var draft = ""', 'Button("Clear") { draft = "" }',
                 'draft = "" }', 'draft = "" }.keyboardShortcut("k", modifiers: .command)',
                 'Append a Command-K keyboardShortcut to Clear using lowercase "k" and explicit modifiers: .command.'),
    "sheet": ('@State private var showing = false', 'Button("Help") { showing = true }',
              'showing = true }', 'showing = true }.sheet(isPresented: $showing) { Text("Help") }',
              'Append a sheet modifier bound to showing with a trailing closure containing Text("Help").'),
    "validation": ('@State private var title = ""', 'Button("Save") { print(title) }',
                   'print(title) }', 'print(title) }.disabled(title.isEmpty)',
                   'Disable Save when title.isEmpty by appending a disabled modifier.'),
    "accessibility": ('', 'Image(systemName: "star.fill")',
                      '"star.fill")', '"star.fill").accessibilityLabel("Favorite")',
                      'Append an accessibilityLabel with the string literal "Favorite" to the star.'),
    "layout": ('', 'Text("Ready")', 'Text("Ready")', 'Text("Ready").frame(minWidth: 320, minHeight: 200)',
               'Append a frame modifier specifying minWidth 320 then minHeight 200 to the status text.'),
}


def materialize(root, build=False):
    if build:
        platform = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-platform-path"], text=True)
        plugins = Path(platform.strip())/"Developer/usr/lib/swift/host/plugins"
    for name, (state, body, old, new, instruction) in CASES.items():
        task = "v000_code_swift_app_" + name
        folder = root/"challenge"/task
        ws = folder/"workspace"
        ws.mkdir(parents=True)
        if name == "search":
            body += ".searchable(text: $query)"
        source = "import SwiftUI\n\nstruct DeskView: View {\n"
        if state:
            source += f"    {state}\n"
        source += "    var body: some View {\n        " + body + "\n    }\n}\n"
        assert source.count(old) == 1
        target = source.replace(old, new)
        initial = {"DeskApp.swift": APP, "DeskView.swift": source}
        for path, text in initial.items():
            (ws/path).write_text(text)
        prompt = f"In DeskView.swift, {instruction} Keep the edit on the same line and preserve all other text and files."
        (folder/"task.json").write_text(js(dict(id=task, category="code", prompt=prompt)))
        (folder/"expected.json").write_text(js(dict(initial=initial, changes={"DeskView.swift":target})))
        (folder/"verify.py").write_bytes(Path(__file__).with_name("neo_grade.py").read_bytes())
        if build:
            with tempfile.TemporaryDirectory() as tmp:
                view = Path(tmp)/"DeskView.swift"
                view.write_text(target)
                subprocess.run(["xcrun", "--sdk", "macosx", "swiftc", "-plugin-path", plugins, "-parse-as-library", ws/"DeskApp.swift", view,
                                "-o", Path(tmp)/"DeskApp"], check=True)
            print("Built", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    materialize(args.root, args.build)
