"""Harbor task bundles (such as harness-hub/UltraTerminal) in Apple `container` microVMs, without Docker.

A task directory holds `instruction.md`, `task.toml`, `environment/`, `tests/` and usually `solution/`. The agent works
through the harness's Bash tool inside a fresh container with no network. Tests and solutions enter a container only after
the agent has stopped. Tasks that ask for a separate verifier are graded in a second fresh container that receives only
the submitted files.

Check that tasks grade correctly on this machine before using them (reference solution passes, no work fails):

  python3.11 -m suites.harbor TASKS_DIR [--ids A,B] [--workers N] [--out FILE]      (from tools/eval)

TASKS_DIR may hold `images.json`, a map from image names in the tasks to the names to pull instead. UltraTerminal's
cr.hf.co copies need it: `container` refuses their login server, and each row's source record names the original image.

Differences from Harbor: `network_mode = "public"` and allowlists also run without a network unless --network is given,
and docker-compose files are ignored (the ones seen only set the platform). Needs Python 3.11 or later for `tomllib`.
"""
from __future__ import annotations

import argparse, concurrent.futures, contextlib, dataclasses, hashlib, io, json, re, shlex, shutil, subprocess, tarfile, tempfile, threading, time, uuid
from pathlib import Path
from typing import Any, Optional

from apple_container import AppleContainerError, ensure_system_started, find_container_bin
from . import local_files as lf
from .base import CriterionResult, EvalRecord, HarnessRunConfig, InkInvoker, TaskSpec

SUITE = "harbor"
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def load_harbor_tasks(root: Path, ids: Optional[list[str]] = None, limit: Optional[int] = None, offset: int = 0) -> list[TaskSpec]:
    import tomllib
    out = []
    for d in sorted(p.parent for p in Path(root).glob("*/task.toml")):
        if ids and d.name not in ids:
            continue
        cfg = tomllib.loads((d / "task.toml").read_text(encoding="utf-8"))
        meta = cfg.get("metadata", {})
        kind = meta.get("source_pool") or ("office" if "apex_gap" in meta else meta.get("domain")) or "harbor"
        out.append(TaskSpec(SUITE, d.name, str(kind), (d / "instruction.md").read_text(encoding="utf-8"), {"dir": str(d.resolve()), "toml": cfg}))
    return out[offset:offset + limit if limit else None]


def _run(cmd: list[str], timeout: float, data: Optional[bytes] = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, input=data, stdin=subprocess.DEVNULL if data is None else None, capture_output=True, timeout=timeout)


def image_name(d: Path, cfg: dict[str, Any]) -> str:
    """The tag that prepare_image gives an image it builds; it names the content."""
    env, base = d / "environment", cfg["environment"].get("docker_image")
    other = json.loads((d.parent / "images.json").read_text()) if (d.parent / "images.json").exists() else {}
    h = hashlib.sha256()
    for f in sorted(p for p in env.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(env)).encode() + b"\0" + f.read_bytes() + b"\0")
    h.update(json.dumps(other.get(base, "")).encode())
    return f"ink-harbor/{re.sub(r'[^a-z0-9-]+', '-', d.name.lower())[:60]}:{h.hexdigest()[:16]}"


def prepare_image(d: Path, cfg: dict[str, Any], binary: str) -> str:
    """Pull the task's image, and build its Dockerfile if it has one. A second call is free."""
    base, env, other = cfg["environment"].get("docker_image"), d / "environment", {}
    if (d.parent / "images.json").exists():
        other = json.loads((d.parent / "images.json").read_text())
    base = other.get(base, base)
    if (env / "Dockerfile").exists():
        tag = image_name(d, cfg)
        cmd = [binary, "build", "--platform", "linux/amd64", "--progress", "plain", "-t", tag, "-f", "", str(env)]
    elif base:
        tag, cmd = base, [binary, "image", "pull", "--platform", "linux/amd64", base]
    else:
        raise AppleContainerError(f"{d.name}: no image and no Dockerfile")
    with _locks_guard:
        lock = _locks.setdefault(tag, threading.Lock())
    with lock:
        if _run([binary, "image", "inspect", tag], 60).returncode:
            with tempfile.TemporaryDirectory(prefix="ink-harbor-") as tmp:
                if "-f" in cmd:
                    text = (env / "Dockerfile").read_text()
                    for a, b in other.items():
                        text = text.replace(a, b)
                    ctx = Path(tmp) / "context"
                    shutil.copytree(env, ctx, symlinks=True)
                    (ctx / "Dockerfile").write_text(text)
                    cmd[cmd.index("-f") + 1], cmd[-1] = str(ctx / "Dockerfile"), str(ctx)
                r = _run(cmd, float(cfg["environment"].get("build_timeout_sec", 1200)))
            if r.returncode:
                raise AppleContainerError(f"{d.name}: preparing the image failed: {(r.stderr or r.stdout).decode('utf-8', 'replace')[-600:]}")
    return tag


class Box:
    """One container from a prepared image."""

    def __init__(self, image: str, cfg: dict[str, Any], binary: str, network: bool = False) -> None:
        self.binary, self.name = binary, "ink-harbor-" + uuid.uuid4().hex[:16]
        env = cfg["environment"]
        cmd = [binary, "run", "-d", "--rm", "--name", self.name, "--platform", "linux/amd64", "--cpus", str(env.get("cpus", 2)),
               "--memory", f"{env.get('memory_mb', 4096)}M", "--user", "root", "--entrypoint", "/bin/sleep"]
        for k, v in (env.get("env") or {}).items():
            cmd += ["--env", f"{k}={v}"]
        r = _run(cmd + ([] if network else ["--network", "none"]) + [image, "infinity"], 180)
        if r.returncode:
            raise AppleContainerError(f"starting {image} failed: {r.stderr.decode('utf-8', 'replace')[-400:]}")
        self.workdir = env.get("workdir") or self.sh("pwd").stdout.decode().strip() or "/"

    def sh(self, script: str, timeout: float = 120, workdir: Optional[str] = None, data: Optional[bytes] = None) -> subprocess.CompletedProcess:
        cmd = [self.binary, "exec", *(["-i"] if data is not None else []), *(["-w", workdir] if workdir else []), self.name, "/bin/sh", "-c", script]
        return _run(cmd, timeout, data)

    def put(self, src: Path, dest: str) -> None:
        """Copy a directory's contents to dest."""
        buf = io.BytesIO()

        def plain(i: tarfile.TarInfo) -> tarfile.TarInfo:
            i.uid = i.gid = 0
            i.uname = i.gname = "root"
            return i
        with tarfile.open(fileobj=buf, mode="w") as t:
            for p in sorted(src.iterdir()):
                t.add(p, p.name, filter=plain)
        self.put_tar(buf.getvalue(), dest)

    def put_tar(self, data: bytes, dest: str) -> None:
        r = self.sh(f"mkdir -p '{dest}' && tar -xf - -C '{dest}'", 180, data=data)
        if r.returncode:
            raise AppleContainerError(f"copying into {dest} failed: {r.stderr.decode('utf-8', 'replace')[-300:]}")

    def close(self) -> None:
        for cmd in ([self.binary, "stop", "-t", "1", self.name], [self.binary, "rm", "--force", self.name]):
            try:
                _run(cmd, 60)
            except subprocess.TimeoutExpired:
                pass

    def __enter__(self) -> "Box":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# Apple's container drops the final slash of a symlink's target when it unpacks an image. Git then sees a change the agent
# did not make, which ends up in its diff and stops the diff from applying, so put those links back first.
RESTORE_LINKS = """cd "$(git -c safe.directory='*' rev-parse --show-toplevel 2>/dev/null)" 2>/dev/null || exit 0
git -c safe.directory='*' diff --name-only | while IFS= read -r f; do
  [ -L "$f" ] && [ "$(git -c safe.directory='*' show ":$f")" = "$(readlink "$f")/" ] && git -c safe.directory='*' checkout -q -- "$f"
done; true"""


def agent_box(d: Path, cfg: dict[str, Any], image: str, binary: str, network: bool = False) -> Box:
    box = Box(image, cfg, binary, network)
    try:
        if not (d / "environment/Dockerfile").exists() and (d / "environment").is_dir():
            box.put(d / "environment", box.workdir)   # with no Dockerfile, environment/ is the starting workspace
        hc = cfg["environment"].get("healthcheck")
        if hc:   # some tasks do their setup here
            r = box.sh(hc["command"], float(hc.get("timeout_sec", 600)))
            if r.returncode:
                raise AppleContainerError(f"{d.name}: setup failed: {(r.stderr or r.stdout).decode('utf-8', 'replace')[-400:]}")
        box.sh(RESTORE_LINKS, 120, workdir=box.workdir)
        return box
    except BaseException:
        box.close()
        raise


def grade(d: Path, cfg: dict[str, Any], image: str, box: Box, network: bool = False) -> tuple[float, str]:
    """Run the task's private tests on what the agent left behind; returns (reward, end of the output)."""
    v = cfg.get("verifier", {})
    grader = box
    try:
        if v.get("environment_mode") == "separate":
            paths = [a["source"] if isinstance(a, dict) else a for a in cfg.get("artifacts", [])] + list(v.get("artifact_paths") or [])
            box.sh("for f in /var/lib/mimo/export_agent_diff.sh /var/lib/mimo/setup/export_agent_diff.sh; do [ -f $f ] && [ ! -s /logs/artifacts/agent.diff ] && bash $f; done; true", 300)
            tar = box.sh("tar -cf - -C / $(for p in " + " ".join(f"'{p.lstrip('/')}'" for p in paths) + "; do [ -e \"/$p\" ] && echo \"$p\"; done) 2>/dev/null", 180)
            grader = Box(image, cfg, box.binary, network)
            if tar.returncode == 0 and tar.stdout:
                grader.put_tar(tar.stdout, "/")
        grader.sh("rm -rf /logs/verifier /tests; mkdir -p /logs/verifier /tests")   # nothing the agent wrote may pass for a result
        grader.put(d / "tests", "/tests")
        r = grader.sh("cd " + (grader.workdir or "/") + " && bash /tests/test.sh", float(v.get("timeout_sec", 600)) + 30)
        tail = (r.stdout + r.stderr).decode("utf-8", "replace")[-2000:]
        got = grader.sh("cat /logs/verifier/reward.txt 2>/dev/null || cat /logs/verifier/reward.json 2>/dev/null").stdout.decode().strip()
        if not got:
            raise AppleContainerError(f"{d.name}: the grader wrote no reward: {tail[-400:]}")
        x = json.loads(got)
        return float(x.get("reward", 0) if isinstance(x, dict) else x), tail
    finally:
        if grader is not box:
            grader.close()


def run_harbor_task(task: TaskSpec, cfg: HarnessRunConfig, invoke_ink: InkInvoker, run_dir: Path, *, network: bool = False) -> EvalRecord:
    t0 = time.monotonic()
    d, toml, binary = Path(task.metadata["dir"]), task.metadata["toml"], find_container_bin(cfg.container_bin)
    out = run_dir / "tasks" / task.task_id
    host = out / "host"   # the Bash profile only needs it to exist; the Python profile works in it
    local = cfg.python_wasi
    host.mkdir(parents=True, exist_ok=True)
    trace_path, trace, rc, err = out / "trace.json", None, 0, None
    reward, resolved, tail, agent_s = 0.0, False, "", 0.0
    extra: dict[str, Any] = {}
    try:
        image = prepare_image(d, toml, binary)
        with agent_box(d, toml, image, binary, network) as box:
            apps, shell, shown = None, None, task
            if local:
                copies = lf.Copies(box, task.prompt, box.workdir, host, cfg.commands)
                host = copies.workspace
                if copies.shared:
                    shown = dataclasses.replace(task, metadata={**task.metadata, "add_dirs": copies.shared})
                    extra["folders"] = list(copies.shared)
                if lf.has_apps(d):
                    apps, shown = lf.Apps(d / "environment/inputs/world.json", host), dataclasses.replace(shown, prompt=lf.adapt(task.prompt))
                    # The container keeps its own client, or the agent could write the log with it.
                    copies.before[box.workdir][lf.CLIENT] = copies.original[box.workdir][lf.CLIENT] = lf.snapshot(host)[lf.CLIENT]
                    client = box.sh(f"cat {lf.CLIENT}", workdir=box.workdir).stdout
                    if cfg.commands:
                        box.sh(f"cat > {lf.CLIENT}", workdir=box.workdir, data=lf.IN_CONTAINER.encode())
                if cfg.commands:
                    shell = lf.Shell(box, copies)
                    shown = dataclasses.replace(shown, metadata={**shown.metadata, "command_runner": shell.program})
            t1 = time.monotonic()
            with apps or contextlib.nullcontext(), shell or contextlib.nullcontext():
                rc, _, stderr, trace = invoke_ink(shown, host, trace_path, None if local else box.name, box.workdir, None, cfg.extra_system, False)
            agent_s = time.monotonic() - t1
            if rc:
                err = stderr.strip()[-400:] or f"ink exited {rc}"
            if shell:
                extra["commands"] = shell.count
                if shell.error:
                    raise AppleContainerError(f"running a command failed: {shell.error}")
            if local:
                extra["changed"] = copies.back(box)[:50]
                if apps and shell:
                    box.sh(f"cat > {lf.CLIENT}", workdir=box.workdir, data=client)
            if apps:
                extra["actions"], extra["edited_log"] = len(apps.log), apps.edited
            reward, tail = grade(d, toml, image, box, network)
            resolved = reward >= 1
    except (AppleContainerError, subprocess.TimeoutExpired, ValueError) as e:
        err = f"infrastructure: {e}"[:600]   # not the model's failure; leave these out of pass rates
    (out / "grader.txt").write_text(tail, encoding="utf-8")
    return EvalRecord(suite=task.suite, task_id=task.task_id, category=task.category, resolved=resolved, score=1.0 if resolved else 0.0, reward=reward,
                      elapsed_seconds=time.monotonic() - t0, trace_path=str(trace_path) if trace_path.exists() else None, error=err,
                      criteria=[CriterionResult("tests", resolved, reward, detail=tail[-300:]).__dict__],
                      harness_summary=(trace or {}).get("summary", {}), artifacts={"agent_seconds": round(agent_s, 1), **extra}, transport=(trace or {}).get("transport", {}))


def fit_python(tasks: list[TaskSpec], commands: bool = False) -> tuple[list[TaskSpec], dict[str, str]]:
    """The tasks that the Python profile can do, and why it can't do the others."""
    why = {t.task_id: lf.misfit(t.prompt, lf.workdir(t.metadata["toml"], Path(t.metadata["dir"])), commands) for t in tasks}
    return [t for t in tasks if not why[t.task_id]], {k: v for k, v in why.items() if v}


def reference_by_copy(task: TaskSpec, image: str, binary: str, commands: bool = False) -> tuple[float, str]:
    """Do the reference solution's work in a local copy, as the Python profile would, and grade the container after it is copied back.
    With commands, run it as one, and pass every file it changed through the copies."""
    d, toml = Path(task.metadata["dir"]), task.metadata["toml"]
    with tempfile.TemporaryDirectory(prefix="ink-harbor-") as tmp, agent_box(d, toml, image, binary) as box:
        copies = lf.Copies(box, task.prompt, box.workdir, Path(tmp) / "a", commands)
        host = copies.workspace
        if lf.has_apps(d):
            lf.adapt(task.prompt)
            with lf.Apps(d / "environment/inputs/world.json", host) as apps:
                copies.before[box.workdir][lf.CLIENT] = lf.snapshot(host)[lf.CLIENT]
                for line in (d / "solution/files/actions.jsonl").read_text().splitlines():
                    e = json.loads(line)
                    if "error" in (r := apps.handle([e["op"], e["app"], e["id"], e["fields"]])):
                        raise ValueError(r["error"])
        elif commands:
            with lf.Shell(box, copies) as shell:
                box.put(d / "solution", "/solution")
                shell.run({"command": "bash /solution/solve.sh", "cwd": box.workdir, "env": {}, "timeout": 600.0})
                for p, host in copies.places.items():   # write everything back once more
                    copies.before[p] = {k: v for k, v in copies.before[p].items() if v == copies.original[p].get(k)}
        else:
            with agent_box(d, toml, image, binary) as other:
                other.put(d / "solution", "/solution")
                other.sh("bash /solution/solve.sh", 600, other.workdir)
                for p, place in copies.places.items():
                    shutil.rmtree(place)
                    place.mkdir()
                    if other.sh(f"test -d {shlex.quote(p)}").returncode == 0:
                        lf.copy_out(other, p, place)
        copies.back(box)
        return grade(d, toml, image, box)


def check_task(task: TaskSpec, binary: str, python: bool = False, commands: bool = False) -> dict[str, Any]:
    d, toml, t0, out = Path(task.metadata["dir"]), task.metadata["toml"], time.monotonic(), {"task_id": task.task_id, "kind": task.category}
    try:
        image = prepare_image(d, toml, binary)
        out["image_seconds"] = round(time.monotonic() - t0, 1)
        with agent_box(d, toml, image, binary) as box:
            out["nothing"], _ = grade(d, toml, image, box)
            if diff := box.sh("grep '^diff ' /logs/artifacts/agent.diff 2>/dev/null").stdout.decode().splitlines():
                out["unexplained_diff"] = diff[:5]   # would be blamed on the agent, and can stop its own diff from applying
        with agent_box(d, toml, image, binary) as box:
            box.put(d / "solution", "/solution")
            r = box.sh("bash /solution/solve.sh", 600, box.workdir)
            out["reference"], tail = grade(d, toml, image, box)
            if python:
                out["copied"], tail = reference_by_copy(task, image, binary, commands)
            if min(out["reference"], out.get("copied", 1)) < 1:
                out["detail"] = ((r.stdout + r.stderr).decode("utf-8", "replace")[-300:] if r.returncode else "") + tail[-500:]
    except (AppleContainerError, subprocess.TimeoutExpired, ValueError) as e:
        out["error"] = str(e)[:600]
    out["ok"], out["seconds"] = out.get("reference", 0) >= 1 and out.get("copied", 1) >= 1 and out.get("nothing", 1) < 1 and "unexplained_diff" not in out, round(time.monotonic() - t0, 1)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tasks", type=Path); p.add_argument("--ids"); p.add_argument("--workers", type=int, default=3); p.add_argument("--out", type=Path)
    p.add_argument("--python", action="store_true", help="check the tasks the Python profile can do, including the copy out and back")
    p.add_argument("--commands", action="store_true", help="as --python, for runs in which Python can start Bash commands")
    a = p.parse_args(); a.python |= a.commands; binary = find_container_bin(); ensure_system_started(binary)
    tasks, rows = load_harbor_tasks(a.tasks, a.ids.split(",") if a.ids else None), []
    if a.python:
        tasks, left_out = fit_python(tasks, a.commands)
        for k, v in left_out.items():
            print(f"left out {k}: {v}")
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(check_task, t, binary, a.python, a.commands) for t in tasks]):
            rows.append(f.result()); print(json.dumps(rows[-1]), flush=True)
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["task_id"])))
    print(f"{sum(r['ok'] for r in rows)} of {len(rows)} tasks grade correctly here")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
