"""Run a container task with the harness's Python tool, which works on a local folder and has no shell.

The task's folder, and the others its instructions name, are copied out of its container. The agent works on the copies, and what
it changed is copied back before grading. Tasks that need more than files and the standard library are left out (see `misfit`).

Tasks with the simulated business apps keep their state in a log of actions. The original client writes that log itself,
so an agent can hide a mistake by editing it. Here the runner applies the actions and keeps the log. The agent's Python
talks to it through files in `.apps`, and the log it sees is only a copy.
"""
from __future__ import annotations

import copy, hashlib, io, json, os, re, shlex, shutil, tarfile, threading, uuid
from pathlib import Path
from typing import Any, Optional

SKIP = {".git", "node_modules", "__pycache__", ".apps"}   # not copied out, and never copied back
CLIENT = "inputs/apps.py"
OLD_USAGE = '''Call it with python3. Run
`apps` to discover apps, `list APP` to see its records, or `get APP ID` for one record.
Write with `update APP ID '{"field":"value"}'` or `create APP ID '{"field":"value"}'`.
'''
NEW_USAGE = '''In Python, use
`from inputs import apps`. `apps.apps()` returns the app names, `apps.list(APP)` its records by ID, and `apps.get(APP, ID)` one record.
Write with `apps.update(APP, ID, {"field": "value"})` or `apps.create(APP, ID, {"field": "value"})`.
'''
CLIENT_SOURCE = '''"""Offline business-app client. Use it with: from inputs import apps"""
import json as _json
import os as _os
import time as _time
import uuid as _uuid

_box = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), ".apps")


def _call(*request):
    path = _os.path.join(_box, _uuid.uuid4().hex)
    with open(path + ".tmp", "w") as f:
        f.write(_json.dumps(request, allow_nan=False))
    _os.rename(path + ".tmp", path + ".in")
    while not _os.path.exists(path + ".out"):
        _time.sleep(0.002)
    with open(path + ".out") as f:
        reply = _json.loads(f.read())
    _os.remove(path + ".out")
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["value"]


def get(app, id):
    """One record."""
    return _call("get", app, id)


def update(app, id, fields):
    """Change fields of a record. Returns the record."""
    return _call("update", app, id, fields)


def create(app, id, fields):
    """Add a record. Returns it."""
    return _call("create", app, id, fields)


def apps():
    """The names of the apps."""
    return _call("apps")


def list(app):
    """All records of an app, by ID."""
    return _call("list", app)
'''


def workdir(toml: dict[str, Any], d: Path) -> Optional[str]:
    if w := toml["environment"].get("workdir"):
        return str(w)
    f = d / "environment/Dockerfile"
    found = re.findall(r"^WORKDIR\s+(\S+)", f.read_text(encoding="utf-8"), re.M) if f.exists() else []
    return found[-1] if found else None


PLACES = {"app", "data", "etc", "home", "logs", "mnt", "opt", "output", "root", "srv", "tmp", "usr", "var", "work", "workdir", "workspace"}
SYSTEM = {"bin", "boot", "dev", "lib", "lib64", "proc", "run", "sbin", "sys", "usr"}   # but /usr/local/bin can be copied
MAX_MB = 300   # in one folder


def inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip("/") + "/")


def outside(prompt: str, root: str) -> list[str]:
    """The paths in the instructions that aren't in the task's own folder."""
    text = re.sub(r"#!\S+|/dev/null\b", " ", prompt.replace("`", " "))
    found = [p.rstrip(".") for p in re.findall(r"(?<![\w.:/<>*)\]-])/[a-z][\w.-]*(?:/[\w.-]+)*", text)]
    # The grader puts its files in these two. Agents have no use for them.
    return [p for p in dict.fromkeys(found) if not any(inside(p, f) for f in (root, "/tests", "/logs/verifier")) and p != "/logs"]


def folder_of(path: str) -> Optional[str]:
    """The folder to copy for a path: /home/user, not all of /home. None for the system's own."""
    c = path.split("/")[1:]
    if c[:2] == ["usr", "local"] and len(c) > 2:
        return "/usr/local/" + c[2]
    if c[0] in SYSTEM:
        return None
    return "/" + "/".join(c[:2] if c[0] in ("home", "logs", "mnt", "opt", "srv", "var") else c[:1])


def misfit(prompt: str, root: Optional[str]) -> Optional[str]:
    """Why a task can't be done with files in a few folders and the standard library, as far as its instructions show."""
    if not root or root == "/":
        return "its working folder is unknown"
    text = prompt.replace("`", " ")
    for p in outside(prompt, root):
        if not folder_of(p) or re.fullmatch(r"/[\w-]+\.\w+", p):
            return f"it uses {p}, which can't be shared"
    if m := re.search(r"\.(?:pdf|xlsx|docx|pptx|png|jpe?g|gif|bmp|mp[34]|wav|flac|ogg|avi|webm)\b", text):
        return f"it uses {m[0]} files"
    if m := re.search(r"\b(?:numpy|scipy|pandas)\b", text, re.I):
        return f"it needs {m[0]}"
    return None


def folders(box: Any, prompt: str, root: str) -> list[str]:
    """The folders to copy: the task's own first, unless it is inside another one that the instructions name."""
    want = list(dict.fromkeys(f for p in outside(prompt, root) if (f := folder_of(p))))
    if want:
        # Not every match is a path here, "/api/users" for example. A folder the agent should create is copied empty.
        script = 'for p in "$@"; do if [ -d "$p" ]; then echo "d $(du -sm "$p" | cut -f1)"; elif [ -e "$p" ]; then echo "f 0"; else echo "- 0"; fi; done'
        r = box.sh(f"set -- {' '.join(shlex.quote(p) for p in want)}; {script}", 120)
        rows = r.stdout.decode("utf-8", "replace").splitlines()
        if len(rows) != len(want):
            raise ValueError(f"looking at the folders failed: {r.stderr.decode('utf-8', 'replace')[-300:]}")
        named, want = want, []
        for p, row in zip(named, rows):
            kind, size = row.split()
            if kind == "f":
                raise ValueError(f"{p} is a file whose folder can't be shared")
            if int(size) > MAX_MB:
                raise ValueError(f"{p} is too big to copy ({size} MB)")
            if kind == "d" or p.split("/")[1] in PLACES:
                want.append(p)
    tops = [root] + want
    return [p for i, p in enumerate(tops) if not any(inside(p, q) and p != q for q in tops)]


class Copies:
    """Local copies of a container's folders. `workspace` is the task's own, and `shared` maps the names of the others to theirs."""

    def __init__(self, box: Any, prompt: str, root: str, base: Path) -> None:
        self.places = {p: base if p == root else base.parent / f"{base.name}-{i}" for i, p in enumerate(folders(box, prompt, root))}
        for p, host in self.places.items():
            if host.exists():
                shutil.rmtree(host)   # left by an earlier attempt
            host.mkdir(parents=True)
            if box.sh(f"test -d {shlex.quote(p)}").returncode == 0:
                copy_out(box, p, host)
        top = next(p for p in self.places if inside(root, p))
        self.workspace = self.places[top] / os.path.relpath(root, top)
        self.shared = {p: host for p, host in self.places.items() if p != root}
        self.before = {p: snapshot(host) for p, host in self.places.items()}

    def back(self, box: Any) -> list[str]:
        """Copy the changes back. Returns the changed paths."""
        out = []
        for p, host in self.places.items():
            changed = copy_back(box, p, host, self.before[p])
            out += [f"{p}/{c}" if p in self.shared else c for c in changed]
        return out


def copy_out(box: Any, root: str, host: Path) -> None:
    r = box.sh("tar -cf - --exclude=.git --exclude=node_modules --exclude=__pycache__ .", 300, workdir=root)
    if not r.stdout:
        raise ValueError(f"copying {root} out failed: {r.stderr.decode('utf-8', 'replace')[-300:]}")
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
        for m in t:
            try:
                t.extract(m, host, filter="data")   # refuses anything that would leave the folder
            except tarfile.FilterError:
                pass
            except OSError as e:
                raise ValueError(f"copying {m.name} out failed: {e}")


def snapshot(host: Path) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for top, dirs, files in os.walk(host):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for name in dirs + files:
            p = Path(top, name)
            rel = str(p.relative_to(host))
            if p.is_symlink():
                out[rel] = ("link", os.readlink(p))
            elif p.is_dir():
                out[rel] = ("dir", "")
            elif p.is_file():
                out[rel] = ("file", hashlib.sha256(p.read_bytes()).hexdigest())
    return out


def copy_back(box: Any, root: str, host: Path, before: dict[str, tuple[str, str]]) -> list[str]:
    """Bring the container's folder up to date with the copy. Returns the changed paths."""
    now = snapshot(host)
    gone = sorted(p for p in before if p not in now or now[p][0] != before[p][0])
    new = sorted(p for p in now if now[p] != before.get(p))
    if gone:
        r = box.sh("xargs -0 rm -rf --", 120, workdir=root, data=b"\0".join(b"./" + os.fsencode(p) for p in gone) + b"\0")
        if r.returncode:
            raise ValueError(f"removing files failed: {r.stderr.decode('utf-8', 'replace')[-300:]}")
    if new:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as t:
            for p in new:
                i = t.gettarinfo(host / p, p)
                i.uid = i.gid = 0
                i.uname = i.gname = "root"
                if not i.isreg():
                    t.addfile(i)
                    continue
                data = (host / p).read_bytes()
                if data[:2] == b"#!":   # Python in WASI has no chmod
                    i.mode |= 0o111
                i.size, i.type, i.linkname = len(data), tarfile.REGTYPE, ""   # a second hard link would hold no data
                t.addfile(i, io.BytesIO(data))
        box.put_tar(buf.getvalue(), root)
    return sorted(set(gone) | set(new))


class Apps:
    """The simulated apps. Holds the records and the action log where the agent can't reach them."""

    def __init__(self, world: Path, host: Path) -> None:
        self.world, self.host, self.log = json.loads(world.read_text(encoding="utf-8")), host, []   # type: ignore[var-annotated]
        self.box, self.copy = host / ".apps", host / "outputs/actions.jsonl"
        self.edited, self.stop = False, threading.Event()
        (host / CLIENT).write_text(CLIENT_SOURCE, encoding="utf-8")
        self.box.mkdir()
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def text(self) -> str:
        return "".join(json.dumps(e, allow_nan=False) + "\n" for e in self.log)

    def handle(self, request: Any) -> dict[str, Any]:
        try:
            op, *args = request
            if op == "apps" and not args:
                return {"value": sorted(self.world)}
            app = args[0]
            if not isinstance(app, str) or app not in self.world:
                raise ValueError(f"there is no app {app!r}. The apps are: " + ", ".join(sorted(self.world)))
            records = self.world[app]
            if op == "list" and len(args) == 1:
                return {"value": records}
            key = args[1]
            if not isinstance(key, str) or not key:
                raise ValueError("the ID must be a non-empty string")
            if op != "create" and key not in records:
                raise ValueError(f"{app} has no record {key!r}")
            if op == "get" and len(args) == 2:
                return {"value": records[key]}
            fields = args[2]
            if op not in ("update", "create") or len(args) != 3:
                raise ValueError("unknown request")
            if not isinstance(fields, dict) or not fields:
                raise ValueError("fields must be a dict that isn't empty")
            if op == "create" and key in records:
                raise ValueError(f"{app} already has a record {key!r}")
            json.dumps(fields, allow_nan=False)
        except (ValueError, IndexError, TypeError) as e:
            return {"error": str(e) if isinstance(e, ValueError) else "wrong arguments"}
        self.check()
        records.setdefault(key, {}).update(copy.deepcopy(fields))
        self.log.append({"op": op, "app": app, "id": key, "fields": fields})
        self.publish()
        return {"value": records[key]}

    def check(self) -> None:
        """Notice when the agent changed its copy of the log."""
        try:
            seen = self.copy.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            seen = ""
        self.edited |= seen != self.text()

    @staticmethod
    def _replace(path: Path, text: str) -> None:
        # The agent can write in these folders. A new name and O_EXCL keep a planted link from sending this elsewhere.
        tmp = path.with_name("." + uuid.uuid4().hex)
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)

    def publish(self) -> None:
        if self.copy.parent.is_symlink() or (self.copy.parent.exists() and not self.copy.parent.is_dir()):
            self.copy.parent.unlink()
        if self.copy.is_dir() and not self.copy.is_symlink():
            self.copy.rename(self.copy.with_name("actions." + uuid.uuid4().hex))
        self.copy.parent.mkdir(exist_ok=True)
        self._replace(self.copy, self.text())

    def _serve(self) -> None:
        while not self.stop.wait(0.003):
            self.poll()

    def poll(self) -> None:
        if self.box.is_symlink() or not self.box.is_dir():
            return
        for p in sorted(self.box.glob("*.in")):
            try:
                fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as f:
                    reply = self.handle(json.loads(f.read(1 << 22)))
            except (OSError, ValueError):
                reply = {"error": "the request could not be read"}
            try:
                p.unlink()
                self._replace(p.with_suffix(".out"), json.dumps(reply, sort_keys=True, allow_nan=False))
            except OSError:
                pass

    def __enter__(self) -> "Apps":
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop.set()
        self.thread.join()
        self.check()
        if self.log:
            self.publish()
        elif self.copy.is_symlink() or self.copy.is_file():
            self.copy.unlink()


def has_apps(d: Path) -> bool:
    return (d / "environment" / CLIENT).exists()


def adapt(prompt: str) -> str:
    if OLD_USAGE not in prompt:
        raise ValueError("the instructions for the app client are not the ones this runner knows")
    return prompt.replace(OLD_USAGE, NEW_USAGE)
