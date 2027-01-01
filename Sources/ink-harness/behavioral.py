"""Ink behavioral verifier. Shared by export validation and automation replay."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile


def install_hidden(work, manifest):
    """Overlay only the private copy, checking each path component before writing."""
    hidden = Path(__file__).resolve().parent / "hidden"
    protected = []
    for name, expected in manifest.items():
        parts = name.split("/")
        if any(part in ("", ".", "..") for part in parts):
            raise RuntimeError("Invalid hidden test path.")
        src = hidden.joinpath(*parts)
        if src.resolve() != src or not src.is_file():
            raise RuntimeError("Missing or invalid hidden test.")
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError("Hidden test integrity check failed.")
        parent = work
        for part in parts[:-1]:
            parent = parent / part
            if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                raise RuntimeError("Unsafe hidden test directory.")
            parent.mkdir(exist_ok=True)
        target = parent / parts[-1]
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise RuntimeError("Unsafe hidden test destination.")
        if target.exists():
            target.unlink()
        with target.open("xb") as output:
            output.write(data)
        target.chmod(0o555 if src.stat().st_mode & 0o111 else 0o444)
        protected.append(target)
    return protected


def run_test(source, command, timeout=120, hidden=None):
    """Run in a disposable workspace with private caches and bounded diagnostics."""
    with tempfile.TemporaryDirectory(prefix="ink-test-") as temp:
        base = Path(temp).resolve()
        work = base / "workspace"
        shutil.copytree(source, work, symlinks=True)
        protected = install_hidden(work, hidden or {})
        home, scratch = base / "home", base / "tmp"
        home.mkdir()
        scratch.mkdir()
        env = {"HOME": str(home), "CFFIXED_USER_HOME": str(home), "TMPDIR": str(scratch),
               "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
               "LANG": "en_US.UTF-8", "CI": "1", "XCRUN_NO_CACHE": "1",
               "XDG_CACHE_HOME": str(home / "cache"),
               "CLANG_MODULE_CACHE_PATH": str(scratch / "clang"),
               "SWIFT_MODULE_CACHE_PATH": str(scratch / "swift"),
               "SWIFTPM_MODULECACHE_OVERRIDE": str(scratch / "swiftpm")}
        # Parameters keep arbitrary path characters out of the sandbox rules.
        profile = """(version 1)(allow default)
        (deny network*)
        (deny file-write* (require-not (require-any
          (subpath (param "TEST_ROOT")) (subpath (param "REPLACEMENTS")) (literal "/dev/null"))))
        (deny file-read* (subpath (param "SSH")) (subpath (param "AWS"))
          (subpath (param "KEYCHAINS")) (subpath (param "GPG")))"""
        # Foundation uses the per-user TemporaryItems folder for atomic saves
        # even with TMPDIR set, including SwiftPM's generated manifests.
        replacements = Path(subprocess.check_output(["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"],
                                                    text=True).strip()).resolve() / "TemporaryItems"
        args = ["/usr/bin/sandbox-exec", "-D", f"TEST_ROOT={base}", "-D", f"REPLACEMENTS={replacements}"]
        for key, name in [("SSH", ".ssh"), ("AWS", ".aws"), ("KEYCHAINS", "Library/Keychains"), ("GPG", ".gnupg")]:
            args.extend(["-D", f"{key}={Path.home() / name}"])
        if protected:
            # A candidate can supply build scripts. Protect the injected files and
            # prevent renaming an ancestor to replace the entire test directory.
            parents = {p for file in protected for p in file.parents if p.is_relative_to(work)}
            for index, path in enumerate(protected + sorted(parents)):
                key = f"PROTECTED_{index}"
                args.extend(["-D", f"{key}={path}"])
                operation = "file-write*" if index < len(protected) else "file-write-unlink"
                profile += f' (deny {operation} (literal (param "{key}")))'
        args.extend(["-p", profile, "/bin/bash", "--noprofile", "--norc", "-o", "pipefail", "-c", command])
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen(args, cwd=work, env=env, start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"test timed out after {timeout}s")
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            log.seek(max(0, log.seek(0, 2) - 2048))
            detail = log.read().decode("utf-8", "replace").strip()
        if "sandbox-exec: sandbox_apply:" in detail and command.startswith("swift test"):
            raise RuntimeError("SwiftPM cannot nest its sandbox here. Try swift test --disable-sandbox --build-system native inside Ink’s sandbox.")
        if code < 0 or code >= 126 or detail.startswith("sandbox-exec:"):
            raise RuntimeError(f"test could not run normally (exit {code})\n{detail}")
        return code, detail


def test_spec():
    return json.loads(Path(__file__).with_name("behavioral.json").read_text(encoding="utf-8"))


def grade(workspace, trace, answer):
    spec = {}
    try:
        spec = test_spec()
        code, output = run_test(workspace, spec["command"], hidden=spec.get("hidden"))
        passed = code == 0
        detail = f"exit {code}" if spec.get("hidden") else f"exit {code}\n{output}"
    except (OSError, RuntimeError) as exc:
        passed = False
        detail = "Hidden test could not run." if spec.get("hidden") else str(exc)
    return {"resolved": passed, "score": float(passed), "criteria": [
        {"name": "behavioral test", "passed": passed, "score": float(passed),
         "weight": 1.0, "detail": detail}]}


def validate(original, finished):
    spec = test_spec()
    baseline, evidence = run_test(original, spec["command"], hidden=spec.get("hidden"))
    if baseline == 0:
        raise RuntimeError("Test already passes on the original workspace. Choose a test that exposes the bug.")
    print(f"Original workspace failed as expected (exit {baseline}).", flush=True)
    if evidence:
        print(evidence[-600:], flush=True)
    result, output = run_test(finished, spec["command"], hidden=spec.get("hidden"))
    if result != 0:
        raise RuntimeError(f"Test failed on the finished workspace (exit {result}).\n{output}")
    print("Finished workspace passed (exit 0).")


if __name__ == "__main__":
    try:
        validate(Path(sys.argv[1]), Path(sys.argv[2]))
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
