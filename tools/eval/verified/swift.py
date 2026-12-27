"""Swift fixture execution, SwiftUI type checking and compiler-feedback repairs."""
import hashlib
import subprocess
import tempfile
from pathlib import Path

from .common import Replay, TOOLS, schema, require
from .packages import NAMES

BUILD = schema("build_swift", "Compile and link all top-level Swift files as a macOS app. Call with {}. Read compiler diagnostics, fix errors and rebuild until successful.", [])


def swift(case):
    a,b,c = case.a,case.b,case.c
    rng = case.rng()
    name = NAMES[(a+b+c+7*case.variant)%16]
    typename = name+"Record"
    file = name+"Report.swift"
    fn = "report"+name
    n = rng.randrange(3,14)
    k = rng.randrange(2,6)
    desc, pred = [
        ("active records","$0.active"),("inactive records","!$0.active"),
        (f"scores of at least {n}", f"$0.score >= {n}"),
        ("non-nil ranks","$0.rank != nil"),("missing ranks","$0.rank == nil"),
        (f"rank below {k}, ignoring nil", f"($0.rank ?? Int.max) < {k}"),
        ("positive scores on active records","$0.active && $0.score > 0"),
        ("an even score","$0.score.isMultiple(of: 2)")][a]
    transform,expr = [
        ("score","$0.score"),("rank or zero","$0.rank ?? 0"),
        ("rank falling back to score","$0.rank ?? $0.score"),
        ("absolute score","abs($0.score)"),("score minus rank, treating nil as zero","$0.score - ($0.rank ?? 0)"),
        (f"score clamped to 0...{n}", f"min({n}, max(0, $0.score))"),
        ("ID","$0.id"),("score for active records, zero otherwise","$0.active ? $0.score : 0")][b]
    action,body = [
        ("return distinct values sorted ascending","return Set(values).sorted()"),
        (f"take the {k} largest in descending order, retaining ties as separate entries",f"return Array(values.sorted(by: >).prefix({k}))"),
        ("preserve only the first occurrence of each value","var seen = Set<Int>()\n    return values.filter { seen.insert($0).inserted }"),
        ("return inclusive prefix sums","var total = 0\n    return values.map { total += $0; return total }"),
        ("return consecutive differences, later minus earlier","return zip(values.dropFirst(), values).map { $0 - $1 }"),
        (f"take the last {k} in original order",f"return Array(values.suffix({k}))"),
        ("remove consecutive duplicates only","return values.reduce(into: [Int]()) { if $0.last != $1 { $0.append($1) } }"),
        ("return the running maximum","var best = Int.min\n    return values.map { best = max(best, $0); return best }")][c]
    model = f"struct {typename} {{\n    let id: Int\n    let score: Int\n    let rank: Int?\n    let active: Bool\n}}\n"
    stub = "return records.map { $0.id }" if b!=6 else "return []"
    src = f"func {fn}(_ records: [{typename}]) -> [Int] {{\n    {stub}\n}}\n"
    replacement = "let values = records.filter { "+pred+" }.map { "+expr+" }\n    "+body
    prompt = (f"Implement {fn} in {file}. Keep only records matching this condition: {desc}. "
              f"Map survivors to {transform} in input order, then {action}. Use an empty array for no results. "
              f"Do not modify {typename}.swift or change the function signature.")
    t = Replay(case,prompt,{file:src,typename+".swift":model})
    t.call("read_file",path=typename+".swift")
    t.call("read_file",path=file)
    t.call("edit_file",path=file,old_text=stub,new_text=replacement)
    t.call("read_file",path=file)
    row,spec = t.finish({file:src.replace(stub,replacement)},f"Implemented {fn} without changing the record type or signature.","swift",6)
    checks = []
    for count in (0,1,4,7,10,14):
        records, vals = [], []
        for i in range(count):
            score = rng.choice([0,n,-n,k,rng.randint(-10,30)])
            rank = rng.choice([None,1,k,k+1])
            active = bool(rng.randrange(2))
            records.append(f".init(id:{i},score:{score},rank:{'nil' if rank is None else rank},active:{str(active).lower()})")
            if (active,not active,score>=n,rank is not None,rank is None,rank is not None and rank<k,
                active and score>0,score%2==0)[a]:
                vals.append((score,rank or 0,score if rank is None else rank,abs(score),score-(rank or 0),
                            min(n,max(0,score)),i,score if active else 0)[b])
        expected = [sorted(set(vals)),sorted(vals,reverse=True)[:k],list(dict.fromkeys(vals)),
                    [sum(vals[:j+1]) for j in range(len(vals))],[y-x for x,y in zip(vals,vals[1:])],
                    vals[-k:],[x for j,x in enumerate(vals) if not j or vals[j-1]!=x],
                    [max(vals[:j+1]) for j in range(len(vals))]][c]
        checks.append(f'precondition({fn}([{",".join(records)}]) == {expected}, "{case.key}")')
    return row,spec,model+t.files[file]+"\n"+"\n".join(checks)


def swiftui(case):
    a,b,c = case.a,case.b,case.c
    label = NAMES[(a+3*b+c+case.variant*7)%16]
    name = label+"Panel"
    file = name+".swift"
    key = label.lower()
    # Pair a concrete control and its state with a container and a presentation requirement.
    brief,state,control,reset = [
        ("a text field with a live uppercase preview",'@State private var text = ""',
         f'TextField("{label}", text: $text)\nText(text.uppercased())','text = ""'),
        (f'a persistent toggle with AppStorage key "{key}" and On/Off readout',f'@AppStorage("{key}") private var enabled = false',
         f'Toggle("{label}", isOn: $enabled)\nText(enabled ? "On" : "Off")',"enabled = false"),
        ("a 0...100 slider starting at 25 with progress indicator","@State private var amount = 25.0",
         'Slider(value: $amount, in: 0...100)\nProgressView(value: amount, total: 100)',"amount = 25"),
        ("a 1...12 stepper showing its current count, initially one","@State private var count = 1",
         'Stepper("Count: \\(count)", value: $count, in: 1...12)',"count = 1"),
        ("a segmented Day/Night picker initially set to Day",'@State private var mode = "Day"',
         f'Picker("{label}", selection: $mode) {{ Text("Day").tag("Day"); Text("Night").tag("Night") }}.pickerStyle(.segmented)','mode = "Day"'),
        ("a color picker and a 32-point circle showing its color, initially blue","@State private var tint: Color = .blue",
         f'ColorPicker("{label}", selection: $tint)\nCircle().fill(tint).frame(width: 32, height: 32)',"tint = .blue"),
        ("an initially hidden help sheet opened by a Help button showing the panel name","@State private var showHelp = false",
         f'Button("Help") {{ showHelp = true }}.sheet(isPresented: $showHelp) {{ Text("{name}") }}',"showHelp = false"),
        ("a filter field and case-insensitive matches from Oak, Elm, Pine, showing all for empty input",'@State private var query = ""',
         'TextField("Filter", text: $query)\nForEach(["Oak", "Elm", "Pine"].filter { query.isEmpty || $0.localizedCaseInsensitiveContains(query) }, id: \\.self) { Text($0) }','query = ""')][a]
    layout,container = [
        ("a leading VStack with spacing 12","VStack(alignment: .leading, spacing: 12)"),
        ("a Form","Form"),(f'a GroupBox titled {label}',f'GroupBox("{label}")'),
        ("a ScrollView containing a LazyVStack","ScrollView { LazyVStack"),
        ("an HStack aligned to the top","HStack(alignment: .top)"),
        (f'a DisclosureGroup titled {label}',f'DisclosureGroup("{label}")'),
        ("a List with a Settings section",'List { Section("Settings")'),
        ("a Grid containing one GridRow","Grid { GridRow")][b]
    detail,modifier = [
        ("apply 16 points of padding",".padding(16)"),
        (f'give the container the accessibility identifier "{key}.panel"',f'.accessibilityIdentifier("{key}.panel")'),
        ("set the minimum width to 280 points",".frame(minWidth: 280)"),
        ("use a small control size",".controlSize(.small)"),
        ("use an indigo tint",".tint(.indigo)"),
        (f'add the help text "Configure {label}"',f'.help("Configure {label}")'),
        ("use a monospaced body font",".font(.system(.body, design: .monospaced))"),
        ("give the container a thin material background",".background(.thinMaterial)")][c]
    start = f"import SwiftUI\n\nstruct {name}: View {{\n"
    stub = "    var body: some View { EmptyView() }"
    src = start+stub+"\n}\n"
    inside = "\n".join("            "+line for line in control.splitlines())
    block = (f"    {state}\n\n    var body: some View {{\n        {container} {{\n{inside}\n"
             f'            Button("Reset") {{ {reset} }}\n        '+"} "*(container.count("{")+1))
    fixed = block.rstrip()+"\n        "+modifier+"\n    }"
    target = src.replace(stub,fixed)
    goal = f"Implement {name} in {file}" if case.variant%2==0 else f"Create {file} defining the macOS SwiftUI view {name}"
    prompt = f"{goal}. Use {layout} with {brief}. Add a Reset button restoring the initial state and {detail}. No app entry point."
    t = Replay(case,prompt,{file:src} if case.variant%2==0 else {})
    if case.variant%2==0:
        t.call("read_file",path=file)
        t.call("edit_file",path=file,old_text=stub,new_text=fixed)
    else:
        t.call("write_file",path=file,content=target)
    t.call("read_file",path=file)
    row,spec = t.finish({file:target},f"Implemented {name} with the requested controls and Reset button.","swiftui",1)
    return row,spec,target.removeprefix("import SwiftUI\n")


def verify(track, sources):
    # Keep repeated symbol names isolated. Nothing from the dataset is executed.
    with tempfile.TemporaryDirectory(prefix="ink-swift-") as tmp:
        path = Path(tmp)/"main.swift"
        if track=="swift":
            path.write_text("\n".join("do {\n"+s+"\n}" for s in sources))
            cmd = ["swift",str(path)]
        else:
            path.write_text("import SwiftUI\n"+"\n".join(f"enum Scope{i} {{\n{s}\n}}" for i,s in enumerate(sources)))
            cmd = ["swiftc","-typecheck","-swift-version","6",str(path)]
        subprocess.run(cmd,check=True,timeout=120)


def build_call(t, expect_success):
    """Run the same compile/link invocation and file digest as InkHarness SwiftBuildTool."""
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix="ink-swift-link-") as tmp:
        names = sorted(t.files)
        for name in names:
            data = t.files[name].encode()
            (Path(tmp)/name).write_bytes(data)
            digest.update(name.encode()+b"\0"+data+b"\0")
        proc = subprocess.run(["xcrun","--sdk","macosx","swiftc","-parse-as-library","-o","DeskApp",*names],
                              cwd=tmp,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=45)
        ok = proc.returncode==0 and (Path(tmp)/"DeskApp").is_file()
        require(ok==expect_success and (ok or "error:" in proc.stdout),proc.stdout[:1500])
        log = proc.stdout.replace(tmp+"/","")[:4096]
    ident = "call_"+str(len(t.messages)//2)
    result = ("Build succeeded" if ok else "Build failed")+" sha256="+digest.hexdigest()
    text = ("stdout:\n"+log+"\n" if log else "")+"return:\n"+result
    t.messages.extend([dict(role="assistant",tool_calls=[dict(id=ident,type="function",
        function=dict(name="build_swift",arguments={}))]),
        dict(role="tool",name="build_swift",tool_call_id=ident,content=text)])


def repair(case):
    name = NAMES[case.a+8*(case.variant%2)]
    variable = name.lower()
    decl,body,old,new = [
        ('@State private var VALUE = ""','TextField("NAME", text: VALUE)','text: VALUE','text: $VALUE'),
        ('@State private var VALUE = false','Toggle("NAME", isOn: VALUE)','isOn: VALUE','isOn: $VALUE'),
        ('private var VALUE = 0','Button("NAME") { VALUE += 1 }','private var VALUE','@State private var VALUE'),
        ('let VALUE: String? = nil','Text(VALUE)','Text(VALUE)','Text(VALUE ?? "NAME")'),
        ('@State private var VALUE: Int = 2','Slider(value: $VALUE, in: 0...10)','VALUE: Int','VALUE: Double'),
        ('let VALUE = ["Red", "Green"]','List(VALUE) { Text($0) }','List(VALUE)','List(VALUE, id: \\.self)'),
        ('@State private var VALUE = false','Text("NAME").sheet(isPresented: VALUE) { Text("Help") }','isPresented: VALUE','isPresented: $VALUE'),
        ('let VALUE = 42','Text(VALUE)','Text(VALUE)','Text(String(VALUE))')][case.a]
    def fill(s):
        return s.replace("VALUE",variable).replace("NAME",name)
    view = fill("import SwiftUI\nstruct NAMEView: View {\n    "+decl+"\n    var body: some View {\n        "+body+"\n    }\n}\n")
    app = fill("import SwiftUI\n@main struct NAMEApp: App {\n    var body: some Scene { WindowGroup { NAMEView() } }\n}\n")
    file = name+"View.swift"
    prompt = f"Diagnose the {name} app with build_swift, fix the compiler error in {file}, and rebuild. Keep the app entry point unchanged."
    if case.a==3:
        prompt += f' Use "{name}" as the fallback.'
    t = Replay(case,prompt,{file:view,name+"App.swift":app})
    t.messages[0]["content"] = "Use the workspace file tools and build_swift to repair this macOS app. Finish with a short summary."
    build_call(t,False)
    t.call("read_file",path=file)
    t.call("edit_file",path=file,old_text=fill(old),new_text=fill(new))
    build_call(t,True)
    row,spec = t.finish({file:view.replace(fill(old),fill(new))},f"Fixed {file}. The app now builds successfully.","swiftui",2)
    row["tools"] = TOOLS[:3]+[BUILD]
    return row,spec
