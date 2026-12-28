"""Run a container task with the harness's Python tool, which works on a local folder.

The task's folder, and the others its instructions name, are copied out of its container. The agent works on the copies, and what
it changed is copied back before grading. Without commands, tasks that need more than files and the standard
library are left out (see `misfit`). With them (`Shell`), Python's Bash commands run in the container, and the copies and the container
are brought up to date before and after each one.

Tasks with the simulated business apps keep their state in a log of actions. The original client writes that log itself,
so an agent can hide a mistake by editing it. Here the runner applies the actions and keeps the log. The agent's Python
talks to it through files in `.apps`, and the log it sees is only a copy.
"""
from __future__ import annotations

import base64, copy, hashlib, io, json, os, re, shlex, shutil, socket, sys, tarfile, tempfile, threading, uuid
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

IN_CONTAINER = '''import sys
sys.exit("The apps can't be used from a Bash command. In eval_python itself, use: from inputs import apps")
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


MEDIA = r"\.(?:png|jpe?g|gif|bmp|mp[34]|wav|flac|ogg|avi|webm)\b"


def misfit(prompt: str, root: Optional[str], commands: bool = False) -> Optional[str]:
    """Why a task can't be done, as far as its instructions show: with files in a few folders and the standard library, or also with
    the programs in its container."""
    if not root or root == "/":
        return "its working folder is unknown"
    text = prompt.replace("`", " ")
    if commands:
        m = re.search(MEDIA, text, re.I)   # the model can't see or hear
        return f"it uses {m[0]} files" if m else None
    for p in outside(prompt, root):
        if not folder_of(p) or re.fullmatch(r"/[\w-]+\.\w+", p):
            return f"it uses {p}, which can't be shared"
    if m := re.search(r"\.(?:pdf|xlsx|docx|pptx|png|jpe?g|gif|bmp|mp[34]|wav|flac|ogg|avi|webm)\b", text):
        return f"it uses {m[0]} files"
    if m := re.search(r"\b(?:numpy|scipy|pandas)\b", text, re.I):
        return f"it needs {m[0]}"
    return None


def folders(box: Any, prompt: str, root: str, commands: bool = False) -> list[str]:
    """The folders to copy: the task's own first, unless it is inside another one that the instructions name. With commands, a folder
    that can't be copied is no problem, because the agent can still reach it with Bash."""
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
            if commands and (kind == "f" or int(size) > MAX_MB):
                continue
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

    def __init__(self, box: Any, prompt: str, root: str, base: Path, commands: bool = False) -> None:
        self.places = {p: base if p == root else base.parent / f"{base.name}-{i}" for i, p in enumerate(folders(box, prompt, root, commands))}
        for p, host in self.places.items():
            if host.exists():
                shutil.rmtree(host)   # left by an earlier attempt
            host.mkdir(parents=True)
            if box.sh(f"test -d {shlex.quote(p)}").returncode == 0:
                copy_out(box, p, host)
        top = next(p for p in self.places if inside(root, p))
        self.workspace = self.places[top] / os.path.relpath(root, top)
        self.shared = {p: host for p, host in self.places.items() if p != root}
        self.hashes: dict[str, tuple[Any, str]] = {}
        self.before = {p: snapshot(host, self.hashes) for p, host in self.places.items()}   # what the container has
        self.original = {p: dict(b) for p, b in self.before.items()}

    def back(self, box: Any) -> list[str]:
        """Copy the changes back. Returns all paths that differ from the start, whoever changed them."""
        out = []
        for p, host in self.places.items():
            _, self.before[p] = copy_back(box, p, host, self.before[p], self.hashes)
            old, now = self.original[p], self.before[p]
            out += [f"{p}/{c}" if p in self.shared else c for c in sorted(k for k in {*old, *now} if old.get(k) != now.get(k))]
        return out

    def fetch(self, box: Any, mark: str) -> None:
        """Bring the copies up to date with what changed in the container since MARK, by change time, so that moved files count too."""
        prune = r"\( " + " -o ".join(f"-name {n}" for n in sorted(SKIP)) + r" \) -prune"
        for i, (p, host) in enumerate(self.places.items()):
            m = f"{mark}.{i}"
            r = box.sh(f"[ -e {m} ] || touch -d @1 {m}; touch {m}.new; cd {shlex.quote(p)} 2>/dev/null || exit 9; find . {prune} -o -print0 >&2; "
                       f"find . {prune} -o -type f -size +{FETCH_MB * 2048} -o -cnewer {m} -print0 | tar --null --no-recursion -T - -cf - 2>/dev/null; mv {m}.new {m}", 300)
            if r.returncode not in (0, 9):
                raise ValueError(f"looking for changes in {p} failed: {r.stderr.decode('utf-8', 'replace')[-300:]}")
            there = {os.fsdecode(x)[2:] for x in r.stderr.split(b"\0")} if r.returncode == 0 else set()
            for gone in sorted((k for k in self.before[p] if k not in there), reverse=True):
                remove(host / gone)
            if r.stdout:
                unpack(r.stdout, p, host)
            self.before[p] = snapshot(host, self.hashes)


def remove(p: Path) -> None:
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.is_dir():
        shutil.rmtree(p)


FETCH_MB = 20   # larger files that a command writes stay in the container

RUNNER = """#!%s -IS
import socket, sys
s = socket.socket(socket.AF_UNIX); s.connect(%r)
s.sendall(sys.stdin.buffer.read()); s.shutdown(socket.SHUT_WR)
while b := s.recv(65536):
    sys.stdout.buffer.write(b)
"""


class Shell:
    """Runs the Bash commands that Python starts, in the container. `program` is what ink calls for each (--command-runner)."""

    HOME = "/.ink-commands"   # in the container
    LIMIT = 4_000_000         # bytes of output kept
    # Images set PATH for their own shell, and some leave their compilers out. Git refuses folders of another user.
    ENV = 'export PATH="$PATH:/usr/local/go/bin:/root/.cargo/bin:/usr/local/cargo/bin" GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*" GIT_PAGER=cat PAGER=cat\n'

    def __init__(self, box: Any, copies: Copies) -> None:
        self.box, self.copies, self.lock, self.error, self.count = box, copies, threading.Lock(), None, 0
        r = box.sh(f"mkdir -p {self.HOME} && for i in $(seq 0 {len(copies.places) - 1}); do touch {self.HOME}/mark.$i; done")
        if r.returncode:
            raise ValueError(f"preparing for commands failed: {r.stderr.decode('utf-8', 'replace')[-300:]}")
        self.dir = Path(tempfile.mkdtemp(prefix="ink-", dir="/tmp"))   # a socket's path must be short
        self.program = self.dir / "run"
        self.program.write_text(RUNNER % (sys.executable, str(self.dir / "s")))
        self.program.chmod(0o755)
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(str(self.dir / "s"))
        self.server.listen(4)

    def run(self, q: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.count += 1
            self.copies.back(self.box)
            names = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in q["env"].items() if re.fullmatch(r"\w+", k))
            h, n = self.HOME, float(q["timeout"])
            # Output goes to files, so that something left in the background can't keep this waiting.
            script = (f"tar -xf - -C {h} && cd {shlex.quote(q['cwd'])} || exit 1; "
                      f"timeout -k 1 {n} /bin/bash {h}/cmd < {h}/in > {h}/out 2> {h}/err; c=$?; head -c {self.LIMIT} {h}/out; head -c {self.LIMIT} {h}/err >&2; exit $c")
            buf = io.BytesIO()   # both may be too long for an argument
            with tarfile.open(fileobj=buf, mode="w") as t:
                for name, data in (("cmd", os.fsencode(self.ENV + names + q["command"] + "\n")), ("in", base64.b64decode(q.get("stdin") or ""))):
                    i = tarfile.TarInfo(name)
                    i.size = len(data)
                    t.addfile(i, io.BytesIO(data))
            r = self.box.sh(script, n + 60, data=buf.getvalue())
            self.copies.fetch(self.box, f"{h}/mark")
            err = r.stderr.replace(f"{h}/cmd: line ".encode(), b"bash: line ")
            out = r.stdout.replace(f"{h}/cmd: line ".encode(), b"bash: line ")
            return {"code": r.returncode, "out": base64.b64encode(out).decode(), "err": base64.b64encode(err).decode(), "timed_out": r.returncode == 124}

    def _serve(self) -> None:
        while True:
            try:
                c, _ = self.server.accept()
            except OSError:
                return
            with c:
                data = b""
                try:
                    while b := c.recv(65536):
                        data += b
                    reply = self.run(json.loads(data))
                except Exception as e:   # the container is at fault, not the agent
                    self.error = self.error or f"{type(e).__name__}: {e}"
                    reply = {"error": "The command could not be run."}
                try:
                    c.sendall(json.dumps(reply).encode())
                except OSError:
                    pass

    def __enter__(self) -> "Shell":
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        with self.lock:   # let a command that was cut off finish copying
            try:
                self.server.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.server.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def copy_out(box: Any, root: str, host: Path) -> None:
    r = box.sh("tar -cf - --exclude=.git --exclude=node_modules --exclude=__pycache__ .", 300, workdir=root)
    if not r.stdout:
        raise ValueError(f"copying {root} out failed: {r.stderr.decode('utf-8', 'replace')[-300:]}")
    unpack(r.stdout, root, host)


def unpack(data: bytes, root: str, host: Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t:
            old = host / m.name
            if not (old if m.name in (".", "./") else old.parent).resolve().is_relative_to(host.resolve()):
                continue
            if old.is_symlink() or old.exists() and old.is_dir() != m.isdir():   # it became something else
                remove(old)
            try:
                t.extract(m, host, filter="data")   # refuses anything that would leave the folder
            except tarfile.FilterError:
                pass
            except OSError as e:
                raise ValueError(f"copying {m.name} out failed: {e}")


def snapshot(host: Path, hashes: Optional[dict[str, tuple[Any, str]]] = None) -> dict[str, tuple[str, str]]:
    """What the folder holds. HASHES remembers the hashes of files that haven't changed since the last call."""
    known = hashes if hashes is not None else {}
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
                s = p.stat()
                key = (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                if known.get(str(p), (None,))[0] != key:
                    known[str(p)] = (key, hashlib.sha256(p.read_bytes()).hexdigest())
                out[rel] = ("file", known[str(p)][1])
    return out


def copy_back(box: Any, root: str, host: Path, before: dict[str, tuple[str, str]], hashes: Any = None) -> tuple[list[str], dict[str, tuple[str, str]]]:
    """Bring the container's folder up to date with the copy. Returns the changed paths, and what the folder holds now."""
    now = snapshot(host, hashes)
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
    return sorted(set(gone) | set(new)), now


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
