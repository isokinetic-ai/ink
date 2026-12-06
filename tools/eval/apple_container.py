#!/usr/bin/env python3
"""Apple Containerization (`apple/container`) microVM manager for ink eval suites.

Uses Apple's native Virtualization.framework container CLI (`container`) — zero Docker
or Podman required. Supports ARM64 native Linux microVMs with automatic AMD64 Rosetta
fallback for OCI images that only ship x86_64 builds, plus Virtiofs workspace mounting
so InkHarness runs natively in macOS JavaScriptCore while `sh.run` executes inside the VM.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


class AppleContainerError(RuntimeError):
    """Raised when Apple's `container` CLI is unavailable or a VM operation fails."""


def find_container_bin(explicit: Optional[str] = None) -> str:
    """Locate the `apple/container` binary on macOS."""
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        found = shutil.which(explicit)
        if found:
            return found
        raise AppleContainerError(f"Apple container CLI not found at: {explicit}")

    for candidate in (
        shutil.which("container"),
        "/usr/local/bin/container",
        "/opt/homebrew/bin/container",
        str(Path.home() / ".local/bin/container"),
    ):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate

    raise AppleContainerError(
        "Apple's `container` CLI (apple/container) was not found.\n"
        "Install it on macOS 26+ (Apple Silicon) by downloading the signed `.pkg` installer from:\n"
        "  https://github.com/apple/container/releases\n"
        "Then start the system service (and accept the recommended Linux kernel install):\n"
        "  container system start"
    )


def ensure_system_started(container_bin: str, auto_start: bool = True) -> None:
    """Verify the Apple container system daemon is reachable (starting it if requested)."""
    probe = subprocess.run(
        [container_bin, "ls"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if probe.returncode == 0:
        return
    if not auto_start:
        raise AppleContainerError(
            f"`container ls` failed ({probe.stderr.strip() or probe.stdout.strip()}). "
            "Run `container system start` first."
        )
    start = subprocess.run(
        [container_bin, "system", "start"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if start.returncode != 0:
        raise AppleContainerError(
            f"Failed to start Apple container system:\n{start.stderr.strip() or start.stdout.strip()}"
        )


def _sanitize_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", raw).strip("-.").lower()
    suffix = uuid.uuid4().hex[:8]
    return f"ink-{cleaned[:40]}-{suffix}"


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool = False


class AppleContainerSession:
    """Lifecycle manager for a single Apple Containerization Linux microVM."""

    def __init__(
        self,
        image_candidates: Iterable[tuple[str, str]],
        host_workspace: Path,
        *,
        name: Optional[str] = None,
        mount_point: str = "/testbed",
        export_from_container_path: Optional[str] = None,
        cpus: int = 4,
        memory: str = "4G",
        container_bin: Optional[str] = None,
        auto_start_system: bool = True,
        pull_timeout: int = 900,
    ) -> None:
        """
        Args:
            image_candidates: Ordered iterable of `(image_ref, arch)` pairs, where
                `arch` is `"arm64"` or `"amd64"`. Tried in order until one pulls & starts.
            host_workspace: Local macOS directory used for Virtiofs sharing.
            name: Optional container name (auto-generated if omitted).
            mount_point: Mount destination inside the Linux VM (default `/testbed`).
            export_from_container_path: If set (e.g. `"/testbed"`), first copies that directory
                out of the OCI image into `<host_workspace>/repo` via a one-shot VM, then mounts
                `<host_workspace>/repo` directly at `mount_point` (avoiding any symlinks so
                `realpath('/testbed') == '/testbed'` and `pytest` conftest discovery works cleanly).
            cpus: vCPUs allocated to the microVM.
            memory: RAM allocated to the microVM (e.g. "4G").
        """
        self.image_candidates = list(image_candidates)
        if not self.image_candidates:
            raise ValueError("image_candidates must not be empty")
        self.host_workspace = Path(host_workspace).resolve()
        self.mount_point = mount_point
        self.export_from_container_path = export_from_container_path
        self.host_repo_dir: Path = (
            self.host_workspace / "repo" if export_from_container_path else self.host_workspace
        )
        self.cpus = cpus
        self.memory = memory
        self.container_bin = find_container_bin(container_bin)
        self.auto_start_system = auto_start_system
        self.pull_timeout = pull_timeout
        self.name = name or _sanitize_name("eval")
        self.active_image: Optional[str] = None
        self.active_arch: Optional[str] = None
        self._started = False

    def __enter__(self) -> "AppleContainerSession":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def _pull_image(self, image: str, arch: str) -> tuple[bool, str]:
        cmd = [self.container_bin, "image", "pull", "--arch", arch, image]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.pull_timeout)
        if proc.returncode == 0:
            return True, ""
        # Some older `container` CLI builds omit `--arch` on `image pull` and take it on `run`.
        if "unknown option" in proc.stderr.lower() or "unexpected argument" in proc.stderr.lower():
            proc2 = subprocess.run(
                [self.container_bin, "image", "pull", image],
                capture_output=True,
                text=True,
                timeout=self.pull_timeout,
            )
            if proc2.returncode == 0:
                return True, ""
            return False, (proc2.stderr or proc2.stdout).strip()
        return False, (proc.stderr or proc.stdout).strip()

    def _export_image_repo(self, image: str, arch: str, src_path: str) -> tuple[bool, str]:
        q_src = shlex.quote(src_path)
        script = (
            "set -euo pipefail\n"
            "cd /\n"
            "mkdir -p /ink_export/repo\n"
            f"chmod -R u+rwX {q_src}\n"
            f"cp -rP --no-preserve=ownership,timestamps {q_src}/. /ink_export/repo/\n"
        )
        cmd = [
            self.container_bin,
            "run",
            "--rm",
            "--arch",
            arch,
            "--volume",
            f"{self.host_workspace}:/ink_export",
            image,
            "/bin/bash",
            "-lc",
            script,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout).strip()
        return True, ""

    def start(self) -> None:
        ensure_system_started(self.container_bin, auto_start=self.auto_start_system)
        self.host_workspace.mkdir(parents=True, exist_ok=True)

        errors: list[str] = []
        for image, arch in self.image_candidates:
            ok, err = self._pull_image(image, arch)
            if not ok:
                errors.append(f"{image} ({arch}): {err}")
                continue

            if self.export_from_container_path:
                exp_ok, exp_err = self._export_image_repo(image, arch, self.export_from_container_path)
                if not exp_ok:
                    errors.append(f"export {image} ({arch}): {exp_err}")
                    continue

            mount_src = self.host_repo_dir
            mount_src.mkdir(parents=True, exist_ok=True)
            cmd = [
                self.container_bin,
                "run",
                "--detach",
                "--name",
                self.name,
                "--arch",
                arch,
                "--cpus",
                str(self.cpus),
                "--memory",
                self.memory,
                "--volume",
                f"{mount_src}:{self.mount_point}",
                image,
                "sleep",
                "infinity",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode == 0:
                self.active_image = image
                self.active_arch = arch
                self._started = True
                if self.export_from_container_path:
                    # Configure git inside the VM so Virtiofs UID/filemode don't break `git diff`/`apply`
                    q_mp = shlex.quote(self.mount_point)
                    self.exec(
                        f"git config --global --add safe.directory '*' || true; "
                        f"git -C {q_mp} config core.fileMode false || true",
                        workdir="/",
                        timeout=30.0,
                    )
                return
            # Clean up any partial container before trying next candidate
            self._force_rm()
            errors.append(f"run {image} ({arch}): {(proc.stderr or proc.stdout).strip()}")

        raise AppleContainerError(
            "Failed to start Apple microVM container from any candidate image:\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    def exec(
        self,
        command: str,
        *,
        workdir: str = "/testbed",
        timeout: float = 120.0,
        shell: str = "/bin/bash",
        setup: Optional[str] = None,
    ) -> ExecResult:
        if not self._started:
            raise AppleContainerError("Container session is not running")
        full_cmd = f"{setup}\n{command}" if setup else command
        cmd = [
            self.container_bin,
            "exec",
            "-w",
            workdir,
            self.name,
            shell,
            "-lc",
            full_cmd,
        ]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return ExecResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                elapsed_seconds=time.monotonic() - t0,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return ExecResult(
                exit_code=-1,
                stdout=stdout,
                stderr=stderr + f"\n[timed out after {timeout:.1f}s]",
                elapsed_seconds=time.monotonic() - t0,
                timed_out=True,
            )

    def bind_repo_to_workspace(self, repo_path: str = "/testbed", subdir: str = "repo") -> tuple[str, Path]:
        """Mirror `repo_path` inside the VM into `<host_workspace>/<subdir>` and bind-mount it back.

        Using a subdirectory inside the Virtiofs mount avoids chmod/utimensat errors on the
        Virtiofs mount root, and normalizing `u+rwX` on `repo_path` before tarring avoids
        Virtiofs permission errors when the non-root macOS Virtiofs server writes `0555`/`0444`
        entries (such as git packfiles or read-only asset dirs).

        Returns `(mount_mode, host_repo_dir)`.
        """
        q_repo = shlex.quote(repo_path)
        container_sub = f"{self.mount_point.rstrip('/')}/{subdir}"
        q_sub = shlex.quote(container_sub)
        script = f"""
set -euo pipefail
cd /
mkdir -p {q_sub}
chmod -R u+rwX {q_repo}
cp -rP --no-preserve=ownership,timestamps {q_repo}/. {q_sub}/
# Prefer kernel bind mount so realpath('{repo_path}') stays '{repo_path}'
if mount --bind {q_sub} {q_repo} 2>/dev/null; then
    MODE="BIND_MOUNT_OK"
else
    rm -rf {q_repo}
    ln -s {q_sub} {q_repo}
    MODE="SYMLINK_FALLBACK_OK"
fi
# Prevent Virtiofs UID/mode differences from tripping `git diff` or `git apply`
git config --global --add safe.directory '*' || true
git -C {q_repo} config core.fileMode false || true
echo "$MODE"
"""
        res = self.exec(script, workdir="/", timeout=180.0)
        if res.exit_code != 0:
            raise AppleContainerError(
                f"Failed to sync {repo_path} <-> {container_sub}: {res.stderr or res.stdout}"
            )
        return res.stdout.strip(), self.host_workspace / subdir

    def write_file(self, container_path: str, content: str) -> None:
        """Write UTF-8 text into a file inside the container via stdin."""
        if not self._started:
            raise AppleContainerError("Container session is not running")
        cmd = [
            self.container_bin,
            "exec",
            "-i",
            self.name,
            "/bin/bash",
            "-lc",
            f"cat > {shlex.quote(container_path)}",
        ]
        proc = subprocess.run(cmd, input=content, text=True, capture_output=True, timeout=30)
        if proc.returncode != 0:
            raise AppleContainerError(
                f"Failed to write {container_path} in container {self.name}: {proc.stderr or proc.stdout}"
            )

    def _force_rm(self) -> None:
        subprocess.run(
            [self.container_bin, "stop", self.name],
            capture_output=True,
            text=True,
            timeout=20,
        )
        subprocess.run(
            [self.container_bin, "rm", "--force", self.name],
            capture_output=True,
            text=True,
            timeout=20,
        )

    def stop(self) -> None:
        if not self._started:
            return
        try:
            self._force_rm()
        finally:
            self._started = False
