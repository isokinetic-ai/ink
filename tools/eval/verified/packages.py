"""Run only built-in package fixtures in private temporary directories."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

from .common import Replay, TOOLS, schema, require

NAMES = ["Harbor", "Quartz", "Beacon", "Juniper", "Slate", "Finch", "Birch", "Acorn",
         "Basil", "Cedar", "Atlas", "Ember", "Maple", "Opal", "Fern", "Cobalt"]
BASH = schema("bash", "Run a Bash command in the task workspace and return its output.", ["command"])


def project(case, prompt, files, focus, target, command, validate, answer, lock=None):
    t = Replay(case, prompt, files)
    t.messages[0]["content"] = ("Work in the current folder. Use relative paths and the provided file tools. "
        "Run package commands with bash. Use only the local fixtures, without network access. "
        "Verify changes and briefly report the result.")
    for name in focus:
        t.call("read_file",path=name)
    for name, value in target.items():
        if name not in files:
            t.call("write_file",path=name,content=value)
            continue
        old,new = files[name].splitlines(True),value.splitlines(True)
        while len(old)>1 and new and old[0]==new[0]:
            old.pop(0)
            new.pop(0)
        while len(old)>1 and new and old[-1]==new[-1]:
            old.pop()
            new.pop()
        if files[name].count("".join(old)) != 1:
            old,new = [files[name]],[value]
        t.call("edit_file",path=name,old_text="".join(old),new_text="".join(new))
    with tempfile.TemporaryDirectory(prefix="ink-pkg-") as tmp:
        root = Path(tmp)
        for name,text in t.files.items():
            path = root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(text)
        env = dict(os.environ, PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"],
                   PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1",
                   UV_OFFLINE="1", UV_NO_PYTHON_DOWNLOADS="1", UV_CACHE_DIR=str(root/".uv-cache"),
                   npm_config_cache=str(root/".npm-cache"), npm_config_offline="true")
        proc = subprocess.run(["/bin/bash","-o","pipefail","-c",command],cwd=root,env=env,
                              text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=80)
        require(proc.returncode==0,(case.key,command,proc.stdout[-1800:]))
        validate(root,proc.stdout)
        for name,text in t.files.items():
            require((root/name).read_text()==text,name)
        if lock:
            t.files[lock] = target[lock] = (root/lock).read_text()
        ident = "call_pkg"
        t.messages.extend([dict(role="assistant",tool_calls=[dict(type="function",id=ident,
            function=dict(name="bash",arguments=dict(command=command)))]),
            dict(role="tool",name="bash",tool_call_id=ident,content="stdout:\n"+proc.stdout)])
    row,spec = t.finish(target,answer,case.track,1)
    row["tools"] = TOOLS[:3]+[BASH]
    return row,spec


def swiftpm(case):
    a,b = case.a,case.b
    name = NAMES[(a+b*3+case.variant*7)%len(NAMES)]
    core = name+"Kit"
    file = "Package.swift"
    base = f'// swift-tools-version: 6.0\nimport PackageDescription\n\nlet package = Package(\n    name: "{name}",\n'
    lib = f'.library(name: "{core}", targets: ["{core}"])'
    opts = [('.macOS(.v13)',"macOS 13"),('.macOS(.v14)',"macOS 14"),
            ('.macOS(.v15)',"macOS 15"),('.macOS(.v12)',"macOS 12"),
            ('.macOS(.v13), .iOS(.v16)',"macOS 13 and iOS 16"),
            ('.macOS(.v14), .iOS(.v17)',"macOS 14 and iOS 17"),
            ('.macOS(.v15), .iOS(.v18)',"macOS 15 and iOS 18"),
            ('.macOS(.v12), .iOS(.v15)',"macOS 12 and iOS 15")]
    platforms,minimum = opts[b]
    src = f"Sources/{core}/Value.swift"
    files = {src:"public let answer = 42\n"}
    main = f'.target(name: "{core}"'
    def manifest(products,targets,platform=""):
        deployment = f"    platforms: [{platform}],\n" if platform else ""
        return base+deployment+"    products: [\n        "+",\n        ".join(products)+"\n    ],\n    targets: [\n        "+",\n        ".join(targets)+"\n    ]\n)\n"
    files[file] = manifest([lib],[main+")"])
    products,extra = [lib],[]
    if a == 0:
        goal = f"add an XCTest target named {core}Tests depending on {core}"
        extra.append(f'.testTarget(name: "{core}Tests", dependencies: ["{core}"])')
        files[f"Tests/{core}Tests/ValueTests.swift"] = f"import XCTest\nimport {core}\nfinal class ValueTests: XCTestCase {{ func testValue() {{ XCTAssertEqual(answer, 42) }} }}\n"
    elif a == 1:
        goal = f"expose the existing {name}CLI executable target as {name.lower()} and link it to {core}"
        extra.append(f'.executableTarget(name: "{name}CLI", dependencies: ["{core}"])')
        products.append(f'.executable(name: "{name.lower()}", targets: ["{name}CLI"])')
        files[f"Sources/{name}CLI/main.swift"] = f"import {core}\nprint(answer)\n"
    elif a in (2,3):
        rule = "process" if a==2 else "copy"
        goal = f"use .{rule} on Resources in {core}"
        main += f', resources: [.{rule}("Resources")]'
        files[f"Sources/{core}/Resources/info.txt"] = "Example\n"
    elif a == 4:
        goal = f"declare {name}Base as a target and make {core} depend on it"
        extra.append(f'.target(name: "{name}Base")')
        main += f', dependencies: ["{name}Base"]'
        files[f"Sources/{name}Base/Base.swift"] = "public let base = 41\n"
        files[src] = f"import {name}Base\npublic let answer = base + 1\n"
    elif a == 5:
        goal = f"exclude Notes.md from {core}"
        main += ', exclude: ["Notes.md"]'
        files[f"Sources/{core}/Notes.md"] = "# Notes\n"
    elif a == 6:
        goal = f"make the {core} library explicitly static"
        products = [lib.replace("targets:", "type: .static, targets:")]
    else:
        goal = f"add a local dependency on Vendor/Support and use its Support product in {core}"
        files["Vendor/Support/Package.swift"] = '// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: "Support", products: [.library(name: "Support", targets: ["Support"])], targets: [.target(name: "Support")])\n'
        files["Vendor/Support/Sources/Support/Base.swift"] = "public let base = 41\n"
        files[src] = "import Support\npublic let answer = base + 1\n"
        main += ', dependencies: [.product(name: "Support", package: "Support")]'
    after = manifest(products,[main+")"]+extra,platforms)
    if a==7:
        after = after.replace("    targets: [\n", '    dependencies: [.package(path: "Vendor/Support")],\n    targets: [\n')
    def check(root,output):
        d = json.loads(output)
        require(d["name"]==name and len(d["targets"])==1+len(extra),case.key)
        require({p["name"] for p in d["products"]} == ({core,name.lower()} if a==1 else {core}),case.key)
        require(all(p["version"].split(".")[0] in minimum for p in d["platforms"]),case.key)
        target = next(x for x in d["targets"] if x["name"]==core)
        if a in (2,3): require(rule in str(target["resources"]),case.key)
        if a==4: require(name+"Base" in str(target),case.key)
        if a==5: require("Notes.md" not in target["sources"],case.key)
        if a==6: require("static" in str(d["products"]),case.key)
        if a==7: require("Support" in str(d["dependencies"]),case.key)
    cmd = "swift package describe --type json"
    prompt = f"In Package.swift set minimum platforms to {minimum} and {goal}. Preserve other files and check the package graph."
    return project(case,prompt,files,[file,src],{file:after},cmd,check,f"Updated {name} for {minimum}. SwiftPM accepted the package graph.")


def formatted(obj):
    return json.dumps(obj,indent=2)+"\n"


def npm(case):
    a,b = case.a,case.b
    name = NAMES[(a+3*b+case.variant*7)%16].lower()
    dep = name+"-helpers"
    rel = f"vendor/{dep}"
    field = ["dependencies","devDependencies","optionalDependencies","dependencies",
             "devDependencies","dependencies","optionalDependencies","dependencies"][a]
    base = dict(name=name,version="1.0.0",private=True,scripts={"test":"node --test"})
    if a>=3:
        old = ["devDependencies","dependencies","optionalDependencies","devDependencies","peerDependencies"][a-3]
        base[old]={dep:"file:"+rel}
    files = {"package.json":formatted(base), rel+"/package.json":formatted(dict(name=dep,version="1.0.0")),
             rel+"/index.js":"module.exports = 42;\n"}
    target = json.loads(files["package.json"])
    verb = "Add" if a<3 else "Move from " + old + ":"
    if a>=3:
        del target[old]
    target[field]={dep:"file:"+rel}
    node = "20" if case.variant%2==0 else "22"
    key,value = [("engines",{"node":">="+node}),("type","module"),("license","MIT"),
                 ("description",name.title()+" CLI utilities"),("sideEffects",False),
                 ("keywords",[name,"cli"]),("scripts",{"test":"node --test","check":"node --check index.js"}),
                 ("files",["index.js","README.md"])][b]
    files.update({"index.js":"console.log(42);\n","README.md":"# "+name+"\n"})
    target[key]=value
    prompt = (f"{verb} the local {dep} package at {rel} to {field} in package.json. "
              f"Set {key} to {json.dumps(value)}. Keep the test command and other settings, remove empty dependency sections, "
              "and generate package-lock.json without installing modules or running lifecycle scripts.")
    def check(root,output):
        lock = json.loads((root/"package-lock.json").read_text())
        require(lock["packages"][""][field] == target[field] and
                lock["packages"]["node_modules/"+dep]["resolved"]==rel,case.key)
        require(not (root/"node_modules").exists(),case.key)
    cmd = "npm install --offline --ignore-scripts --package-lock-only --no-audit --no-fund"
    return project(case,prompt,files,["package.json",rel+"/package.json"],{"package.json":formatted(target)},
                   cmd,check,f"Updated {field} and generated package-lock.json without installing modules.","package-lock.json")


# A local fixture builder keeps binary archives out of the text-only task format.
WHEELS = '''import pathlib, zipfile
root = pathlib.Path("wheelhouse")
root.mkdir(exist_ok=True)
for name, versions in PACKAGES.items():
    for version in versions:
        stem = f"{name}-{version}"
        prefix = stem + ".dist-info/"
        with zipfile.ZipFile(root / (stem + "-py3-none-any.whl"), "w") as z:
            z.writestr(prefix + "METADATA", f"Metadata-Version: 2.1\\nName: {name}\\nVersion: {version}\\n")
            z.writestr(prefix + "WHEEL", "Wheel-Version: 1.0\\nGenerator: fixture\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n")
            z.writestr(name + ".py", f"VERSION = '{version}'\\n")
            z.writestr(prefix + "RECORD", "".join(f"{p},,\\n" for p in z.namelist()+[prefix+"RECORD"]))
'''


def pip(case):
    a,b = case.a,case.b
    name = NAMES[(a+3*b+case.variant*7)%16].lower()
    dep = name+"lib"
    extra = name+"test"
    versions = ["1.0.0","1.1.0","1.2.0","1.2.1","1.3.0","2.0.0"]
    spec,version = [("==1.1.0","1.1.0"),("~=1.2.0","1.2.1"),(">=1.1,<2","1.3.0"),
        (">=1,!=1.3.0,<2","1.2.1"),("==1.2.*","1.2.1"),(">=1,<1.2","1.1.0"),
        (">=2,<3","2.0.0"),("<=1.2.0","1.2.0")][a]
    files = {"fixtures.py":"PACKAGES = "+repr({dep:versions,extra:["1.0.0","1.1.0"]})+"\n"+WHEELS,
             "requirements.txt":f"# {name} runtime\n{dep}==1.0.0\n"}
    req = "requirements.txt"
    target = {req:f"# {name} runtime\n{dep}{spec}\n"}
    selected = {dep:version}
    if b<4:
        path = ["constraints.txt","pins.txt","runtime-constraints.txt","compat.txt"][b]
        target[req]=f"# {name} runtime\n-c {path}\n{dep}\n"
        target[path]=f"{dep}{spec}\n"
        goal = f"Put the version rule in {path}, include it with -c and leave {dep} unpinned in requirements.txt."
    else:
        path = ["dev.txt","test.txt","ci.txt","qa.txt"][b-4]
        pin = "1.0.0" if b%2 else "1.1.0"
        target[path] = f"-r requirements.txt\n{extra}=={pin}\n"
        goal = f"Add {path} including the runtime requirements via -r plus {extra}=={pin} for this profile only."
        selected[extra] = pin
        req = path
    prompt = (f"Replace the old pin for {dep} with {spec}, preserving the runtime comment. {goal} "
              f"Build the local wheels using fixtures.py and verify {req} offline with pip dry-run, ignoring installed packages.")
    cmd = ("python3 fixtures.py && python3 -m pip install --dry-run --ignore-installed --no-index "
           f"--find-links=wheelhouse --report report.json -r {req}")
    def check(root,output):
        result = json.loads((root/"report.json").read_text())
        require({i["metadata"]["name"]:i["metadata"]["version"] for i in result["install"]}==selected,case.key)
    return project(case,prompt,files,["requirements.txt","fixtures.py"],target,cmd,check,
                   f"Updated the requirements. The offline dry run selected {dep} {version}.")


def uv(case):
    a,b = case.a,case.b
    name = NAMES[(a+3*b+case.variant*7)%16].lower()
    dep = name+"-utils"
    version = f"1.{b}.{case.variant}"
    minimum = ["3.9","3.10","3.11","3.9","3.10","3.11","3.9","3.10"][b]
    group = ["runtime","dev","test","lint","docs","bench","qa","typing"][a]
    path = f"vendor/{dep}"
    vendor = f'[project]\nname = "{dep}"\nversion = "{version}"\nrequires-python = ">=3.9"\n'
    base = f'[project]\nname = "{name}"\nversion = "0.1.0"\n'
    files = {"pyproject.toml":base+"dependencies = []\n",path+"/pyproject.toml":vendor,
             path+"/src/"+dep.replace("-","_")+"/__init__.py":""}
    requirement = f"{dep}=={version}"
    target = base+f'requires-python = ">={minimum}"\n'
    if a==0:
        target += f'dependencies = ["{requirement}"]\n'
        desc = "a runtime dependency"
    else:
        section = "dependency-groups" if a<5 else "project.optional-dependencies"
        desc = f"the {group} "+("dependency group" if a<5 else "optional extra")+" only"
        target += f'dependencies = []\n\n[{section}]\n{group} = ["{requirement}"]\n'
    target += f'\n[tool.uv.sources]\n{dep} = {{ path = "{path}", editable = true }}\n'
    prompt = (f"Set {name}'s minimum Python version to {minimum} and add {requirement} as {desc}. "
              f"Use the editable local source {path} in tool.uv.sources. Generate and check uv.lock offline.")
    def check(root,output):
        lock = tomllib.loads((root/"uv.lock").read_text())
        pkg = {p["name"]:p for p in lock["package"]}
        require(pkg[dep]["version"] == version and pkg[dep]["source"]=={"editable":path},case.key)
        section = "dev-dependencies" if a<5 else "optional-dependencies"
        dependencies = pkg[name][section][group] if a else pkg[name]["dependencies"]
        require(dependencies[0]["name"]==dep,case.key)
    cmd = "uv lock --offline --no-python-downloads && uv lock --check --offline --no-python-downloads"
    return project(case,prompt,files,["pyproject.toml",path+"/pyproject.toml"],{"pyproject.toml":target},
                   cmd,check,f"Locked {requirement} from the local editable source. The lock check passed.","uv.lock")
