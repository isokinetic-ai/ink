"""Bash for Python in WASI: programs run outside the sandbox, through the harness.

Replaces the parts of subprocess, os and shutil that need processes, and adds bash().
"""
import base64
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

_marker = sys.argv.pop(1)
_reader = sys.stdin
_start = dict(os.environ)
_loads, _dumps = json.loads, json.dumps
_now, _sleep = time.monotonic, time.sleep
LIMIT = 120       # seconds a command gets when none are given
SHOWN = 6000      # characters of output that bash() prints
sys.executable = "python3"


def _send(request):
    line = _marker + _dumps(["exec", request]) + "\n"
    if len(line) > 1_000_000:
        raise ValueError("The input for the command is too long. Write it to a file first.")
    sys.__stdout__.flush()
    sys.__stdout__.write(line)
    sys.__stdout__.flush()
    reply = _loads(_reader.readline())
    if "error" in reply:
        raise OSError(reply["error"])
    return reply["code"], base64.b64decode(reply["out"]), base64.b64decode(reply["err"]), reply["timed_out"]


def _exec(command, cwd=None, env=None, stdin=None, timeout=None, background=False):
    """Run Bash code. os.chdir() and changes to os.environ count, as they would for a real child process."""
    given = os.environ if env is None else {os.fsdecode(k): os.fsdecode(v) for k, v in env.items()}
    request = {"command": command, "cwd": os.path.join(os.getcwd(), os.fspath(cwd)) if cwd else os.getcwd(),
               "env": {k: str(v) for k, v in given.items() if _start.get(k) != v}, "timeout": float(timeout or LIMIT), "background": background}
    if stdin is not None:
        request["stdin"] = base64.b64encode(stdin).decode()
    return _send(request)


def _line(args, shell=False):
    if isinstance(args, (str, bytes, os.PathLike)):
        args = os.fsdecode(args)
        return args if shell else shlex.quote(args)
    args = [os.fsdecode(a) for a in args]
    return args[0] if shell else shlex.join(args)


def bash(command, timeout=LIMIT, cwd=None):
    """Run a Bash command, print its output and return its exit code."""
    code, out, _, late = _exec("exec 2>&1\n" + command, cwd, timeout=timeout)
    text = out.decode("utf-8", "replace")
    if len(text) > SHOWN:
        half = SHOWN // 2
        text = (text[:half] + f"\n... [{len(text) - SHOWN} characters left out; send the output to a file to see all of it] ...\n" + text[-half:])
    if text:
        print(text, end="" if text.endswith("\n") else "\n")
    if late:
        print(f"[stopped after {timeout:g} seconds; pass timeout=, or run it in the background with: command > log 2>&1 &]")
        return 124
    if code:
        print(f"[exit code {code}]")
    return code


def is_bash(source):
    """Whether code that isn't Python is a Bash command: Bash can parse it, and it starts with a program that exists."""
    words = [w for w in source.split("\n") if w.strip() and not w.lstrip().startswith("#")]
    first = words[0].split()[0] if words else ""
    if not first or first in ("import", "from", "def", "class", "with", "try:", "print", "return", "assert", "async", "@"):
        return False
    if "=" in first and not first.startswith("="):   # A=1 make
        first = next((w for w in words[0].split() if "=" not in w), "")
    check = "true" if first.startswith(("(", "{", "[")) and len(words[0].split()) > 1 else f"type -t -- {shlex.quote(first)}"
    # A here-document without an end gets only a warning from Bash.
    return _exec(f"{check} > /dev/null && ! {{ bash -n 2>&1 || echo x; }} | grep -q .", stdin=source.encode())[0] == 0


def _bytes(value, encoding, errors):
    return value.encode(encoding or "utf-8", errors or "strict") if isinstance(value, str) else bytes(value)


def _target(where, data):
    """Do with the output what the caller asked for. None means that it is shown."""
    if where is None:
        sys.stdout.write(data.decode("utf-8", "replace"))
    elif where not in (subprocess.PIPE, subprocess.DEVNULL, subprocess.STDOUT):
        if isinstance(where, int):
            os.write(where, data)
        else:
            where.flush()
            (where.buffer if hasattr(where, "buffer") else where).write(data) if not isinstance(where, io.StringIO) else where.write(data.decode())


def _source(stdin):
    if stdin is None or stdin == subprocess.DEVNULL or stdin == subprocess.PIPE:
        return None
    data = stdin.read() if hasattr(stdin, "read") else open(stdin, "rb", closefd=False).read()
    return _bytes(data, None, None)


def _missing(args, shell, code, err):
    """A program that doesn't exist raises in real Python, instead of returning 127."""
    if code == 127 and not shell and b"not found" in err or code == 127 and not shell and b"No such file" in err:
        name = args if isinstance(args, (str, bytes, os.PathLike)) else args[0]
        raise FileNotFoundError(2, "No such program", os.fsdecode(name))


def run(args, *, stdin=None, input=None, stdout=None, stderr=None, capture_output=False, shell=False, cwd=None, timeout=None, check=False,
        encoding=None, errors=None, text=None, env=None, universal_newlines=None, executable=None, **_):
    if capture_output:
        if stdout is not None or stderr is not None:
            raise ValueError("stdout and stderr arguments may not be used with capture_output.")
        stdout = stderr = subprocess.PIPE
    as_text = bool(text or encoding or errors or universal_newlines)
    data = _bytes(input, encoding, errors) if input is not None else _source(stdin)
    line = _line(args, shell)
    merge = stderr == subprocess.STDOUT
    code, out, err, late = _exec(("exec 2>&1\n" if merge else "") + line, cwd, env, data, timeout)
    _missing(args, shell, code, out if merge else err)
    _target(stdout, out)
    if not merge:
        _target(stderr, err)

    def value(where, raw):
        if where != subprocess.PIPE:
            return None
        return raw.decode(encoding or "utf-8", errors or "replace").replace("\r\n", "\n") if as_text else raw
    out, err = value(stdout, out), value(stderr, err)
    if late:
        raise subprocess.TimeoutExpired(args, timeout or LIMIT, out, err)
    done = subprocess.CompletedProcess(args, code, out, err)
    if check:
        done.check_returncode()
    return done


def call(*args, **kw):
    return run(*args, **kw).returncode


def check_call(*args, **kw):
    return run(*args, **{**kw, "check": True}).returncode


def check_output(*args, **kw):
    return run(*args, **{**kw, "stdout": subprocess.PIPE, "check": True}).stdout


def getstatusoutput(cmd, *, encoding=None, errors=None):
    r = run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding=encoding, errors=errors)
    return r.returncode, r.stdout.removesuffix("\n")


def getoutput(cmd, **kw):
    return getstatusoutput(cmd, **kw)[1]


class Popen:
    """A process in the background, with its input and output in files. With stdin=PIPE it starts once the input is complete."""

    def __init__(self, args, bufsize=-1, executable=None, stdin=None, stdout=None, stderr=None, preexec_fn=None, close_fds=True, shell=False,
                 cwd=None, env=None, universal_newlines=None, startupinfo=None, creationflags=0, restore_signals=True, start_new_session=False,
                 pass_fds=(), *, text=None, encoding=None, errors=None, **_):
        self.args, self.returncode, self.pid = args, None, None
        self._shell, self._cwd, self._env, self._where = shell, os.path.abspath(cwd) if cwd else os.getcwd(), env, (stdout, stderr)
        self._text, self._encoding, self._errors = bool(text or encoding or errors or universal_newlines), encoding, errors
        self._dir, self._shown = _exec("mktemp -d")[1].decode().strip(), False
        self.stdin = None
        if stdin == subprocess.PIPE:
            owner = self

            class Input(io.StringIO if self._text else io.BytesIO):
                def close(self):
                    if not self.closed:
                        owner._begin(_bytes(self.getvalue(), encoding, errors))
                        super().close()
            self.stdin = Input()
        else:
            self._begin(_source(stdin) or b"")
        self.stdout = self.stderr = None
        if stdout == subprocess.PIPE:
            self.stdout = _Output(self, "out")
        if stderr == subprocess.PIPE:
            self.stderr = _Output(self, "err")

    def _begin(self, data):
        if self.pid is not None:
            return
        d = shlex.quote(self._dir)
        err = "&1" if self._where[1] == subprocess.STDOUT else f"{d}/err"
        # With job control the process leads its own group, so that all of it can be stopped.
        # The traps let the wrapper outlive a signal and note the exit code.
        script = (f"cat > {d}/in; set -m; {{ trap : TERM INT HUP; bash -c {shlex.quote(_line(self.args, self._shell))} < {d}/in > {d}/out 2>{err}; "
                  f"echo $? > {d}/tmp; mv {d}/tmp {d}/code; }} > /dev/null 2>&1 < /dev/null & echo $!")
        self.pid = int(_exec(script, self._cwd, self._env, data, background=True)[1])

    def _state(self, wait):
        d = shlex.quote(self._dir)
        code, out, _, _ = _exec(f"for i in $(seq {max(1, int(wait * 20))}); do [ -e {d}/code ] && break; kill -0 -- -{self.pid} 2>/dev/null || break; "
                                f"{'sleep .05' if wait else ':'}; done; cat {d}/code 2>/dev/null || {{ kill -0 -- -{self.pid} 2>/dev/null || echo -9; }}", timeout=wait + 30)
        return int(out) if out.strip() else None

    def poll(self):
        if self.returncode is None and self.pid is not None:
            self._end(self._state(0))
        return self.returncode

    def _end(self, code):
        if code is None:
            return
        self.returncode = code if code <= 128 else 128 - code   # -15 for SIGTERM
        if not self._shown:
            self._shown = True
            for where, name in zip(self._where, ("out", "err")):
                if where != subprocess.PIPE:
                    _target(where, self._read(name))

    def _read(self, name):
        return _exec(f"cat {shlex.quote(self._dir)}/{name} 2>/dev/null")[1]

    def _decode(self, raw):
        return raw.decode(self._encoding or "utf-8", self._errors or "replace") if self._text else raw

    def wait(self, timeout=None):
        if self.stdin is not None and not self.stdin.closed:
            self.stdin.close()
        end = _now() + (LIMIT if timeout is None else timeout)
        while self.poll() is None:
            left = end - _now()
            if left <= 0:
                raise subprocess.TimeoutExpired(self.args, timeout or LIMIT)
            self._end(self._state(min(left, 5)))
        return self.returncode

    def communicate(self, input=None, timeout=None):
        if self.stdin is not None and not self.stdin.closed:
            if input:
                self.stdin.write(input)
            self.stdin.close()
        self.wait(timeout)
        out, err = self._where
        return (self._decode(self._read("out")) if out == subprocess.PIPE else None, self._decode(self._read("err")) if err == subprocess.PIPE else None)

    def send_signal(self, sig):
        if self.poll() is None:
            _exec(f"kill -{int(sig)} -- -{self.pid}")
            self._state(.3)

    def terminate(self):
        self.send_signal(15)

    def kill(self):
        self.send_signal(9)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.wait()

    def __repr__(self):
        return f"<Popen: returncode: {self.returncode} args: {self.args!r}>"


class _Output:
    """What a background process has printed. read() waits for its end; readline() for a line."""

    def __init__(self, owner, name):
        self.owner, self.name, self.at, self.closed = owner, name, 0, False

    def read(self, n=-1):
        self.owner.wait()
        raw = self.owner._read(self.name)[self.at:]
        raw = raw if n is None or n < 0 else raw[:n]
        self.at += len(raw)
        return self.owner._decode(raw)

    def readline(self):
        end = _now() + LIMIT
        while True:
            over = self.owner.poll() is not None
            raw = self.owner._read(self.name)[self.at:]
            if b"\n" in raw or over:
                line = raw[:raw.find(b"\n") + 1] or raw
                self.at += len(line)
                return self.owner._decode(line)
            if _now() > end:
                raise TimeoutError(f"no line within {LIMIT} seconds")
            _sleep(.1)

    def __iter__(self):
        return iter(self.readline, "" if self.owner._text else b"")

    def readlines(self):
        return list(self)

    def close(self):
        self.closed = True

    def fileno(self):
        raise io.UnsupportedOperation("fileno")


def system(command):
    code = run(command, shell=True, stderr=subprocess.STDOUT).returncode
    return code << 8 if code >= 0 else -code


class _Pipe(io.StringIO):
    code = 0

    def close(self):
        super().close()
        return self.code << 8 if self.code else None


def popen(cmd, mode="r", buffering=-1):
    if mode != "r":
        raise ValueError("only mode 'r' works; use subprocess.run(input=...)")
    r = run(cmd, shell=True, stdout=subprocess.PIPE, text=True)
    pipe = _Pipe(r.stdout)
    pipe.code = r.returncode
    return pipe


def which(cmd, mode=None, path=None):
    env = {**os.environ, "PATH": path} if path else None
    code, out, _, _ = _exec("type -P -- " + shlex.quote(os.fspath(cmd)), env=env)
    return out.decode().strip() or None if code == 0 else None


def chmod(path, mode, **_):
    path = os.path.abspath(os.fspath(path))
    code, _, err, _ = _exec(f"chmod {mode & 0o7777:o} {shlex.quote(path)}")
    if code:
        raise (FileNotFoundError if b"No such file" in err else PermissionError)(2, err.decode().strip(), path)


subprocess.run, subprocess.call, subprocess.check_call, subprocess.check_output = run, call, check_call, check_output
subprocess.getstatusoutput, subprocess.getoutput, subprocess.Popen = getstatusoutput, getoutput, Popen
os.system, os.popen, os.chmod, shutil.which = system, popen, chmod, which
