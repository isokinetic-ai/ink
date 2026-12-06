#!/usr/bin/env python3
"""SWE-bench Verified suite backed by Apple Containerization (`apple/container`).

Architecture:
  1. Loads SWE-bench Verified instances from a local JSON/JSONL file OR directly from
     the Hugging Face Datasets Server API (cached in `~/.cache/ink-eval/`).
  2. For each instance, boots an isolated Linux microVM via Apple's `container` CLI
     (trying ARM64 first, then AMD64 via Rosetta if ARM64 isn't available).
  3. Mirrors `/testbed` to a Virtiofs-mounted macOS temp directory and bind-mounts it
     back to `/testbed`, so `InkHarness` runs 100% natively in macOS JavaScriptCore
     while `sh.run(...)` executes inside the Linux VM with the `testbed` conda env.
  4. After `ink` finishes, extracts `git diff`, applies the official `test_patch` inside
     the VM, runs the repo-specific test suite, and grades FAIL_TO_PASS & PASS_TO_PASS.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional


def _force_rmtree(path: Path) -> None:
    def _on_error(func, p, _exc):
        try:
            os.chmod(p, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
            func(p)
        except Exception:
            pass

    shutil.rmtree(path, onerror=_on_error)

from apple_container import AppleContainerError, AppleContainerSession
from suites.base import CriterionResult, EvalRecord, HarnessRunConfig, InkInvoker, TaskSpec

HF_DATASET = "princeton-nlp/SWE-bench_Verified"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
DEFAULT_CACHE_PATH = Path.home() / ".cache" / "ink-eval" / "swebench_verified.jsonl"

# Default public OCI image patterns (Epoch AI's compact GHCR mirror supports arm64 + x86_64)
DEFAULT_IMAGE_TEMPLATE = "ghcr.io/epoch-research/swe-bench.eval.{arch}.{instance_id}"

CONDA_ACTIVATE_SETUP = (
    "if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then "
    "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed; "
    "elif [ -f /opt/conda/etc/profile.d/conda.sh ]; then "
    "source /opt/conda/etc/profile.d/conda.sh && conda activate testbed; fi"
)


def _parse_json_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return []


def _stable_split(instance_id: str, dev_fraction: float = 0.1) -> str:
    """Deterministic hash split (50-task dev / 450-task test on SWE-bench Verified)."""
    h = int(hashlib.sha256(instance_id.encode("utf-8")).hexdigest()[:8], 16)
    return "dev" if (h / 0xFFFFFFFF) < dev_fraction else "test"


def fetch_swebench_verified(cache_path: Path = DEFAULT_CACHE_PATH) -> list[dict[str, Any]]:
    """Fetch all 500 SWE-bench Verified rows via HF Datasets Server API and cache locally."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    while True:
        qs = urllib.parse.urlencode(
            {
                "dataset": HF_DATASET,
                "config": "default",
                "split": "test",
                "offset": offset,
                "length": page_size,
            }
        )
        req = urllib.request.Request(
            f"{HF_ROWS_URL}?{qs}",
            headers={"User-Agent": "ink-eval/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            rows.append(item["row"])
        if len(batch) < page_size:
            break
        offset += page_size

    if rows:
        tmp = cache_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        tmp.replace(cache_path)
    return rows


def build_swebench_prompt(repo_name: str, problem: str, style: str = "workflow") -> str:
    """Format a SWE-bench instance prompt in one of several minimal styles for prompt optimization."""
    if style == "minimal":
        return (
            f"Resolve this issue in `{repo_name}` (checked out at `/testbed`):\n\n"
            f"{problem}\n\n"
            "Make a minimal, general fix to regular non-test source files in `/testbed` "
            "(do not modify tests or build configs, leave changes uncommitted, remove any temporary files, "
            "and verify with existing tests via `sh.run`)."
        )
    if style == "concise":
        return (
            f"<issue repo=\"{repo_name}\" dir=\"/testbed\">\n{problem}\n</issue>\n\n"
            "Fix the root cause in non-test source files under `/testbed` (leave your fix uncommitted; "
            "do not edit test files or `pyproject.toml`/`setup.cfg`; delete any temp scripts).\n"
            "Work efficiently: locate the exact lines with `search.grep` + bounded `fs.read(path, start, end)`, "
            "apply a clean `fs.edit`, and run the relevant unit test file via `sh.run` to verify."
        )
    # Default: `workflow` (mini-swe-agent inspired)
    return (
        f"<pr_description>\n"
        f"Consider the following issue in repository `{repo_name}` (checked out at `/testbed`):\n\n"
        f"{problem}\n"
        f"</pr_description>\n\n"
        f"<instructions>\n"
        f"Fix the issue described above in a clean, general way consistent with the codebase.\n\n"
        f"Important boundaries:\n"
        f"- MODIFY only regular non-test source files in `/testbed` (leave your fix uncommitted in the working tree).\n"
        f"- DO NOT modify existing test files or build/packaging configs (`pyproject.toml`, `setup.cfg`, etc.).\n"
        f"- `fs` is jailed to `/testbed`; if you create a temporary reproduction script, place it inside `/testbed` and remove it before finishing.\n\n"
        f"Recommended workflow:\n"
        f"1. Locate relevant files with `search.grep`/`search.glob` and read targeted line ranges with `fs.read(path, startLine, endLine)`. Call `suffix.seed([paths])` once you identify the key files.\n"
        f"2. Reproduce the bug via `sh.run(...)` (use JS template literals for multiline commands/Python snippets).\n"
        f"3. Apply a minimal, general fix using `fs.edit(...)`.\n"
        f"4. Re-run your reproduction and the relevant existing tests via `sh.run(...)` to verify the fix and check for regressions.\n"
        f"5. Run `sh.run('git status && git diff')` before giving your final answer to verify only intended source changes remain.\n"
        f"</instructions>"
    )


def load_swebench_tasks(
    *,
    dataset_path: Optional[Path] = None,
    cache_path: Path = DEFAULT_CACHE_PATH,
    ids: Optional[list[str]] = None,
    repo: Optional[str] = None,
    split: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
    image_template: str = DEFAULT_IMAGE_TEMPLATE,
    prompt_style: str = "workflow",
) -> list[TaskSpec]:
    """Load SWE-bench Verified tasks into `TaskSpec` objects."""
    rows: list[dict[str, Any]] = []
    src = dataset_path if dataset_path is not None else (cache_path if cache_path.exists() else None)
    if src is not None and src.exists():
        text = src.read_text(encoding="utf-8").strip()
        if text.startswith("["):
            rows = json.loads(text)
        else:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = fetch_swebench_verified(cache_path)

    id_set = set(ids) if ids else None
    tasks: list[TaskSpec] = []
    for row in rows:
        iid = str(row["instance_id"])
        repo_name = str(row.get("repo", ""))
        if id_set is not None and iid not in id_set:
            continue
        if repo and repo.lower() not in repo_name.lower():
            continue
        if split in ("dev", "test") and _stable_split(iid) != split:
            continue

        problem = str(row.get("problem_statement", "")).strip()
        prompt = build_swebench_prompt(repo_name, problem, style=prompt_style)
        tasks.append(
            TaskSpec(
                suite="swebench_verified",
                task_id=iid,
                category=repo_name,
                prompt=prompt,
                metadata={
                    "repo": repo_name,
                    "base_commit": row.get("base_commit", ""),
                    "version": row.get("version", ""),
                    "test_patch": row.get("test_patch", ""),
                    "fail_to_pass": _parse_json_list(row.get("FAIL_TO_PASS")),
                    "pass_to_pass": _parse_json_list(row.get("PASS_TO_PASS")),
                    "image_template": image_template,
                },
            )
        )

    if offset > 0:
        tasks = tasks[offset:]
    if limit is not None and limit > 0:
        tasks = tasks[:limit]
    return tasks


def extract_modified_files_from_patch(patch: str) -> list[str]:
    files: list[str] = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                b_path = parts[3]
                if b_path.startswith("b/"):
                    b_path = b_path[2:]
                if b_path not in files:
                    files.append(b_path)
    return files


def _django_test_label(test_id: str) -> str:
    """Convert Django unittest id like `test_foo (app.tests.MyCase)` to `app.tests.MyCase.test_foo`."""
    m = re.match(r"^(\S+)\s+\(([^)]+)\)$", test_id.strip())
    if m:
        return f"{m.group(2)}.{m.group(1)}"
    return test_id.strip()


def build_test_command(repo: str, test_patch: str, fail_to_pass: list[str], pass_to_pass: list[str]) -> tuple[str, str]:
    """Return `(parser_kind, shell_command)` for running official SWE-bench tests inside `/testbed`."""
    test_files = extract_modified_files_from_patch(test_patch)
    r = repo.lower()

    if r == "django/django":
        # Extract module labels from test files (tests/foo/bar.py -> foo.bar)
        labels: list[str] = []
        for tf in test_files:
            if tf.startswith("tests/") and tf.endswith(".py"):
                mod = tf[len("tests/") : -3].replace("/", ".")
                if mod.endswith(".__init__"):
                    mod = mod[: -len(".__init__")]
                if mod and mod not in labels:
                    labels.append(mod)
        if not labels:
            labels = list(dict.fromkeys(_django_test_label(t).rsplit(".", 1)[0] for t in fail_to_pass))
        args = " ".join(labels)
        return "django", f"./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 {args}"

    if r == "sympy/sympy":
        targets = " ".join(test_files) if test_files else ""
        return "sympy", f"PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' bin/test -C --verbose {targets}"

    # Default: pytest with `-v -rA` and auto-detected `--no-header`:
    #  - pytest 6.x+ supports `--no-header` (matching official SWE-bench; also avoids astropy
    #    pytest_report_header side-effects on pytest 7.4+ in Epoch arm64 images)
    #  - pytest 3.x/4.x omits `--no-header` and emits per-test status lines via `-v`.
    targets = " ".join(test_files) if test_files else ""
    extra = ""
    if r == "sphinx-doc/sphinx":
        extra = "-o addopts=''"
    cmd = (
        f"HDR=''; pytest --help 2>&1 | grep -q -- --no-header && HDR='--no-header'; "
        f"pytest -v $HDR --color=no -rA --tb=short -p no:cacheprovider {extra} {targets}"
    ).strip()
    return "pytest", cmd


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def parse_test_status(parser_kind: str, output: str) -> dict[str, str]:
    """Parse test runner output into `{test_name: 'PASSED'|'FAILED'|'ERROR'|'SKIPPED'}`."""
    clean_output = ANSI_RE.sub("", output)
    statuses: dict[str, str] = {}
    if parser_kind == "pytest":
        for raw_line in clean_output.splitlines():
            line = raw_line.strip()
            # Format 1 (`-rA` summary in pytest 5+): `PASSED path/to/test.py::test_name`
            m = re.match(r"^(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\s+(.+)$", line)
            if m:
                st, rest = m.group(1), m.group(2).strip()
                name = rest.split(" - ", 1)[0].strip() if st in ("FAILED", "ERROR", "XFAIL", "XPASS", "SKIPPED") else rest
                statuses[name] = "PASSED" if st in ("PASSED", "XFAIL") else st
                continue
            # Format 2 (`-v` lines in pytest 3.x–9.x): `path/to/test.py::test_name PASSED [ 50%]`
            m_v = re.match(r"^(\S+::.+?)\s+(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)(?:\s+\[\s*\d+%\])?$", line)
            if m_v:
                name, st = m_v.group(1).strip(), m_v.group(2)
                statuses[name] = "PASSED" if st in ("PASSED", "XFAIL") else st
    elif parser_kind == "django":
        # Django unittest verbosity=2 prints either:
        #   `test_foo (app.tests.Case) ... ok`
        # or (when the test has a docstring) two lines:
        #   `test_foo (app.tests.Case)`
        #   `Some docstring summary. ... ok`
        pending_id: Optional[str] = None
        for raw_line in clean_output.splitlines():
            line = raw_line.strip()
            m_one = re.match(r"^(\S+\s+\([^)]+\))\s+\.\.\.\s+(ok|FAIL|ERROR|skipped.*|expected failure.*)$", line)
            if m_one:
                name, st_raw = m_one.group(1), m_one.group(2)
                pending_id = None
                if st_raw == "ok" or st_raw.startswith("expected failure"):
                    statuses[name] = "PASSED"
                elif st_raw.startswith("skipped"):
                    statuses[name] = "SKIPPED"
                else:
                    statuses[name] = "FAILED"
                continue
            m_id = re.match(r"^(\S+\s+\([^)]+\))$", line)
            if m_id:
                pending_id = m_id.group(1)
                continue
            if pending_id is not None:
                m_tail = re.match(r"^(.*?)\s*\.\.\.\s+(ok|FAIL|ERROR|skipped.*|expected failure.*)$", line)
                if m_tail:
                    doc_prefix, st_raw = m_tail.group(1).strip(), m_tail.group(2)
                    if st_raw == "ok" or st_raw.startswith("expected failure"):
                        status = "PASSED"
                    elif st_raw.startswith("skipped"):
                        status = "SKIPPED"
                    else:
                        status = "FAILED"
                    statuses[pending_id] = status
                    # Official SWE-bench Django datasets key docstring tests by their docstring line!
                    if doc_prefix:
                        statuses[doc_prefix] = status
                    pending_id = None
    elif parser_kind == "sympy":
        for line in clean_output.splitlines():
            m = re.match(r"^(test_\S+)\s+(ok|F|E|s|X)$", line.strip())
            if m:
                name, raw = m.group(1), m.group(2)
                statuses[name] = "PASSED" if raw == "ok" else ("SKIPPED" if raw == "s" else "FAILED")
    return statuses


def _lookup_test_passed(test_name: str, statuses: dict[str, str]) -> Optional[bool]:
    """Match an expected SWE-bench test identifier against parsed statuses."""
    if test_name in statuses:
        return statuses[test_name] == "PASSED"
    # Handle parameterized or suffix matches (e.g. sympy bare fn name or pytest node suffix)
    for k, v in statuses.items():
        if k == test_name or k.endswith("::" + test_name) or k.startswith(test_name + " "):
            return v == "PASSED"
    return None


def image_candidates_for_instance(instance_id: str, template: str) -> list[tuple[str, str]]:
    """Return ordered `(image_ref, arch)` candidates: ARM64 native first, then AMD64 Rosetta."""
    candidates: list[tuple[str, str]] = []
    if "{arch}" in template:
        candidates.append((template.format(arch="arm64", instance_id=instance_id), "arm64"))
        candidates.append((template.format(arch="x86_64", instance_id=instance_id), "amd64"))
    else:
        candidates.append((template.format(instance_id=instance_id), "arm64"))
        candidates.append((template.format(instance_id=instance_id), "amd64"))
    return candidates


def run_swebench_task(
    task: TaskSpec,
    cfg: HarnessRunConfig,
    invoke_ink: InkInvoker,
    run_dir: Path,
    *,
    cpus: int = 4,
    memory: str = "4G",
) -> EvalRecord:
    """Execute and grade one SWE-bench Verified task inside an Apple Containerization VM."""
    t0 = time.monotonic()
    meta = task.metadata
    repo = str(meta["repo"])
    test_patch = str(meta.get("test_patch", ""))
    fail_to_pass: list[str] = list(meta.get("fail_to_pass", []))
    pass_to_pass: list[str] = list(meta.get("pass_to_pass", []))
    template = str(meta.get("image_template", DEFAULT_IMAGE_TEMPLATE))

    task_dir = run_dir / "tasks" / task.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    trace_path = task_dir / "trace.json"

    tmp_ws = Path(tempfile.mkdtemp(prefix=f"ink-sweb-{task.task_id[:24]}-"))
    candidates = image_candidates_for_instance(task.task_id, template)

    try:
        with AppleContainerSession(
            candidates,
            tmp_ws,
            mount_point="/testbed",
            export_from_container_path="/testbed",
            cpus=cpus,
            memory=memory,
            container_bin=cfg.container_bin,
        ) as vm:
            mount_mode = "DIRECT_VIRTIOFS_MOUNT"
            host_repo_dir = vm.host_repo_dir

            # Capture any pre-existing dirty diff baked into the base container image
            # (e.g., setuptools pin in pyproject.toml on some Epoch images) so we don't
            # mistake an untouched repo for an agent patch.
            baseline_diff = vm.exec("git diff", workdir="/testbed", timeout=30.0).stdout

            # Run InkHarness natively on macOS with `sh.run` proxied into the Apple microVM
            rc, _stdout, stderr, trace_data = invoke_ink(
                task,
                host_repo_dir,
                trace_path,
                vm.name,
                "/testbed",
                CONDA_ACTIVATE_SETUP,
                cfg.extra_system,
                True,
            )

            # Capture the agent's git diff inside the VM
            diff_res = vm.exec("git diff", workdir="/testbed", timeout=30.0)
            raw_patch = diff_res.stdout
            model_patch = "" if raw_patch.strip() == baseline_diff.strip() else raw_patch
            (task_dir / "model.patch").write_text(model_patch, encoding="utf-8")

            # Apply official test_patch and run test verification
            test_files = extract_modified_files_from_patch(test_patch)
            if test_files:
                checkout_targets = " ".join(f"'{f}'" for f in test_files)
                vm.exec(f"git checkout -- {checkout_targets} || true", workdir="/testbed", timeout=30.0)

            apply_ok = True
            apply_err = ""
            if test_patch.strip():
                vm.write_file("/tmp/ink_test.patch", test_patch)
                ap = vm.exec("git apply -v /tmp/ink_test.patch", workdir="/testbed", timeout=30.0)
                if ap.exit_code != 0:
                    apply_ok = False
                    apply_err = (ap.stderr or ap.stdout).strip()

            parser_kind, test_cmd = build_test_command(repo, test_patch, fail_to_pass, pass_to_pass)
            test_res = vm.exec(
                test_cmd,
                workdir="/testbed",
                timeout=300.0,
                setup=CONDA_ACTIVATE_SETUP,
            )
            combined_out = (test_res.stdout or "") + "\n" + (test_res.stderr or "")
            (task_dir / "test_output.txt").write_text(combined_out, encoding="utf-8")

            statuses = parse_test_status(parser_kind, combined_out)

            f2p_passed = 0
            f2p_missing: list[str] = []
            for tname in fail_to_pass:
                st = _lookup_test_passed(tname, statuses)
                if st is True:
                    f2p_passed += 1
                else:
                    f2p_missing.append(tname)

            p2p_passed = 0
            p2p_failed: list[str] = []
            for tname in pass_to_pass:
                st = _lookup_test_passed(tname, statuses)
                if st is True:
                    p2p_passed += 1
                elif st is False:
                    p2p_failed.append(tname)
                elif test_res.exit_code == 0 and not statuses:
                    # Runner passed cleanly without per-test verbose lines
                    p2p_passed += 1

            # Strict SWE-bench resolution check
            if fail_to_pass:
                f2p_ok = f2p_passed == len(fail_to_pass)
                p2p_ok = len(p2p_failed) == 0 and (
                    p2p_passed == len(pass_to_pass) or (test_res.exit_code == 0 and not p2p_failed)
                )
                resolved = apply_ok and bool(model_patch.strip()) and f2p_ok and p2p_ok
                partial = f2p_passed / max(1, len(fail_to_pass))
            else:
                resolved = apply_ok and bool(model_patch.strip()) and test_res.exit_code == 0
                partial = 1.0 if resolved else 0.0

            criteria = [
                CriterionResult(
                    name="patch_nonempty",
                    passed=bool(model_patch.strip()),
                    score=1.0 if model_patch.strip() else 0.0,
                    detail=f"{len(model_patch.splitlines())} diff lines",
                ).__dict__,
                CriterionResult(
                    name="test_patch_applied",
                    passed=apply_ok,
                    score=1.0 if apply_ok else 0.0,
                    detail=apply_err[:200] if apply_err else "ok",
                ).__dict__,
                CriterionResult(
                    name="fail_to_pass",
                    passed=f2p_passed == len(fail_to_pass) if fail_to_pass else (test_res.exit_code == 0),
                    score=partial,
                    detail=f"{f2p_passed}/{len(fail_to_pass)} passed"
                    + (f" (missing: {', '.join(f2p_missing[:3])})" if f2p_missing else ""),
                ).__dict__,
                CriterionResult(
                    name="pass_to_pass",
                    passed=len(p2p_failed) == 0,
                    score=1.0 if not p2p_failed else max(0.0, 1.0 - len(p2p_failed) / max(1, len(pass_to_pass))),
                    detail=f"{p2p_passed}/{len(pass_to_pass)} passed, {len(p2p_failed)} failed",
                ).__dict__,
            ]

            return EvalRecord(
                suite=task.suite,
                task_id=task.task_id,
                category=task.category,
                resolved=resolved,
                score=1.0 if resolved else 0.0,
                # Shaped reward: 1.0 on full resolve, up to 0.5 partial credit on F2P progress (0 if regressions)
                reward=1.0 if resolved else (0.5 * partial if (apply_ok and not p2p_failed) else 0.0),
                elapsed_seconds=time.monotonic() - t0,
                trace_path=str(trace_path) if trace_path.exists() else None,
                error=None if rc == 0 else (stderr.strip()[:400] or f"ink exited {rc}"),
                criteria=criteria,
                harness_summary=(trace_data or {}).get("summary", {}),
                transport=(trace_data or {}).get("transport", {}),
                artifacts={
                    "image": vm.active_image,
                    "arch": vm.active_arch,
                    "mount_mode": mount_mode,
                    "test_command": test_cmd,
                    "test_exit_code": test_res.exit_code,
                    "patch_path": str(task_dir / "model.patch"),
                    "test_output_path": str(task_dir / "test_output.txt"),
                },
            )
    except AppleContainerError as exc:
        return EvalRecord(
            suite=task.suite,
            task_id=task.task_id,
            category=task.category,
            resolved=False,
            score=0.0,
            reward=0.0,
            elapsed_seconds=time.monotonic() - t0,
            trace_path=str(trace_path) if trace_path.exists() else None,
            error=str(exc),
        )
    finally:
        _force_rmtree(tmp_ws)
