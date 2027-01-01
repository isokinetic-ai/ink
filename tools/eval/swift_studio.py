"""Build macOS apps from empty folders and repair broken apps using compiler feedback."""
import argparse
import json
from pathlib import Path
from swift_apps import APP

NEW = [
    ("tally", "A counter starting at zero. Display the count and provide Add and Reset buttons to increment and reset it.",
     [r"@State", r"Text\s*\(", '"Add"', '"Reset"', r"\+=\s*1", r"=\s*0"], 1),
    ("notes", 'A persistent scratchpad with a TextEditor bound to @AppStorage using key "draft" and a Clear button to empty it.',
     [r'@AppStorage\s*\(\s*"draft"',r'TextEditor\s*\(\s*text:\s*\$', '"Clear"',r'=\s*""'], 1),
    ("groceries", "A grocery list with an initially empty string array, a text field, an Add button that appends the entry and clears the field, and a List of items.",
     ["@State", "TextField", '"Add"',r'\.append\(',r'List\b',r'=\s*""'], 2),
    ("filter", "A searchable List of Mercury, Venus, Earth and Mars. Use searchable and filter with localizedCaseInsensitiveContains. Show all planets for an empty query.",
     ["Mercury","Venus","Earth","Mars",r'\.searchable\(',r'\.filter\b',"localizedCaseInsensitiveContains","isEmpty",r'List\b'], 2),
    ("converter", "A Celsius to Fahrenheit converter with a Slider, a Double state value, and a live Text readout. Use the formula celsius * 1.8 + 32.",
     ["@State", "Slider",r'\*\s*1\.8\s*\+\s*32',r'Text\s*\('], 1),
    ("settings", 'A preferences window with a persistent Toggle labeled "Compact" using @AppStorage key "compact" and a Reset button setting it to false.',
     [r'@AppStorage\s*\(\s*"compact"',r'Toggle\s*\(\s*"Compact"', '"Reset"',r'=\s*false'], 2),
    ("timer", 'A stopwatch with elapsed seconds, Start and Stop buttons and a Timer publisher using onReceive. Only count when running.',
     [r'Timer\.publish',r'\.onReceive', '"Start"', '"Stop"',r'\+=\s*1',r'\bif\b'], 2),
    ("picker", 'A color preview with a ColorPicker bound to state and a Circle filled with the selected color.',
     [r'ColorPicker\s*\(',r'Circle\(\)',r'\.fill\(',r'@State'], 1),
]

REPAIR = [
    ("binding", '@State private var name = ""', 'TextField("Name", text: name)', 'text: name', 'text: $name', "bind the text field to the existing name state"),
    ("mutation", 'private var count = 0', 'Button("Add") { count += 1 }', 'private var count', '@State private var count', "make count mutable using SwiftUI state"),
    ("optional", 'let label: String? = nil', 'Text(label)', 'Text(label)', 'Text(label ?? "Guest")', 'use nil coalescing with fallback "Guest"'),
    ("list", 'let cities = ["Lima", "Oslo"]', 'List(cities) { city in Text(city) }', 'List(cities)', 'List(cities, id: \\.self)', 'use the string itself as the List identity'),
    ("toggle", '@State private var enabled = false', 'Toggle("Sync", isOn: enabled)', 'isOn: enabled', 'isOn: $enabled', 'bind the toggle to enabled'),
    ("result", 'let points = 12', 'Text(points)', 'Text(points)', 'Text(String(points))', 'convert points using the String initializer'),
    ("slider", '@State private var value: Int = 0', 'Slider(value: $value, in: 0...10)', 'value: Int', 'value: Double', 'use Double for the slider state'),
    ("sheet", '@State private var show = false', 'Text("Home").sheet(isPresented: show) { Text("Help") }', 'isPresented: show', 'isPresented: $show', 'pass a binding for the sheet presentation'),
]


def materialize(root):
    root.mkdir(parents=True, exist_ok=False)
    def emit(i, kind, name, prompt, spec):
        split = "train" if i < 6 else "audit"
        key = f"v{i:03d}_code_swift_{kind}_{name}"
        folder = root/split/key
        ws = folder/"workspace"
        ws.mkdir(parents=True)
        for path, text in spec["initial"].items():
            (ws/path).write_text(text)
        (folder/"task.json").write_text(json.dumps(dict(id=key, category="code", prompt=prompt)))
        (folder/"expected.json").write_text(json.dumps(spec))
        (folder/"verify.py").write_bytes(Path(__file__).with_name("swift_studio_grade.py").read_bytes())
    for i,(name, brief, patterns, files) in enumerate(NEW):
        layout = "Use a single Swift file." if files == 1 else "Put the app entry point and the view in separate Swift files."
        prompt = f"Build a complete macOS SwiftUI app from scratch in this empty folder. {brief} {layout} Include @main and WindowGroup. Use only top-level .swift files. Call build_swift and fix any compiler errors before finishing."
        emit(i, "new", name, prompt, dict(initial={}, files=files, patterns=["@main", "WindowGroup", "import SwiftUI"]+patterns))
    for i,(name,state,body,old,new,brief) in enumerate(REPAIR):
        view = f"import SwiftUI\n\nstruct DeskView: View {{\n    {state}\n    var body: some View {{\n        {body}\n    }}\n}}\n"
        initial = {"DeskApp.swift":APP, "DeskView.swift":view}
        target = dict(initial, **{"DeskView.swift":view.replace(old,new)})
        prompt = f"First call build_swift to diagnose this macOS app. Fix the compiler error in DeskView.swift and {brief}. Preserve all other text and files. Rebuild to verify the fix."
        emit(i, "fix", name, prompt, dict(initial=initial,target=target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    materialize(p.parse_args().root)
