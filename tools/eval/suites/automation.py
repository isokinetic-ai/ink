#!/usr/bin/env python3
"""OpenClaw-style automation & messy-workspace evaluation suite for InkHarness.

Supports two task layouts out of the box:
  1. Task directories (`<task_dir>/task.md` or `task.json` + optional `workspace/` + `verify.py`)
     — used by `tools/eval/tasks/automation_starter/` and custom RL/eval packs.
  2. External PinchBench / ShellBench Markdown+YAML frontmatter task files
     (`--tasks-dir /path/to/pinchbench/tasks` or `shellbench`), supporting
     `workspace_files`, `# Prompt` / `# Grading Criteria` sections, Python verifiers,
     and optional OpenAI-compatible LLM rubric judging (`--judge-url`).
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

from suites.base import CriterionResult, EvalRecord, HarnessRunConfig, InkInvoker, TaskSpec

DEFAULT_STARTER_DIR = Path(__file__).resolve().parent.parent / "tasks" / "automation_starter"


def _parse_yaml_lite(raw: str) -> dict[str, Any]:
    """Parse YAML frontmatter using PyYAML if available, else a clean stdlib fallback."""
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(raw)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        pass

    result: dict[str, Any] = {}
    lines = raw.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if ":" not in line or line.startswith(" "):
            i += 1
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val == "":
            # Collect nested list of scalars or simple dicts
            items: list[Any] = []
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if not nxt.strip() or nxt.strip().startswith("#"):
                    i += 1
                    continue
                if not nxt.startswith(" "):
                    break
                s = nxt.strip()
                if s.startswith("- "):
                    item_txt = s[2:].strip()
                    if ":" in item_txt:
                        k2, v2 = item_txt.split(":", 1)
                        obj: dict[str, Any] = {k2.strip(): _coerce_scalar(v2.strip())}
                        i += 1
                        while i < len(lines) and lines[i].startswith("    ") and not lines[i].strip().startswith("- "):
                            sub = lines[i].strip()
                            if ":" in sub:
                                sk, sv = sub.split(":", 1)
                                obj[sk.strip()] = _coerce_scalar(sv.strip())
                            i += 1
                        items.append(obj)
                        continue
                    items.append(_coerce_scalar(item_txt))
                i += 1
            result[key] = items
            continue
        result[key] = _coerce_scalar(val)
        i += 1
    return result


def _coerce_scalar(val: str) -> Any:
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _parse_markdown_task(md_path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Parse Markdown file with optional YAML frontmatter into `(frontmatter, sections)`."""
    text = md_path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = text
    if text.startswith("---\n") or text.startswith("---\r\n"):
        parts = re.split(r"^---\s*$", text, maxsplit=2, flags=re.MULTILINE)
        if len(parts) == 3:
            meta = _parse_yaml_lite(parts[1])
            body = parts[2].strip()

    sections: dict[str, str] = {}
    current = "_body"
    buf: list[str] = []
    for line in body.splitlines():
        m = re.match(r"^#\s+(.+?)\s*$", line)
        if m:
            sections[current] = "\n".join(buf).strip()
            current = m.group(1).strip().lower()
            buf = []
        else:
            buf.append(line)
    sections[current] = "\n".join(buf).strip()
    return meta, sections


def _load_task_from_dir(task_dir: Path, suite_name: str) -> Optional[TaskSpec]:
    json_path = task_dir / "task.json"
    md_path = task_dir / "task.md"
    verify_py = task_dir / "verify.py"
    ws_dir = task_dir / "workspace"

    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        task_id = str(data.get("id") or task_dir.name)
        return TaskSpec(
            suite=suite_name,
            task_id=task_id,
            category=str(data.get("category", "automation")),
            prompt=str(data["prompt"]),
            metadata={
                "source_dir": str(task_dir),
                "workspace_dir": str(ws_dir) if ws_dir.is_dir() else None,
                "workspace_files": data.get("workspace_files", []),
                "verify_py": str(verify_py) if verify_py.exists() else None,
                "grading_type": data.get("grading_type", "automated"),
                "rubric": data.get("rubric", ""),
                "allow_exec": bool(data.get("allow_exec", False)),
                "timeout": float(data.get("timeout", 300)),
                "sessions": data.get("sessions"),
                "conversation": data.get("conversation"),
                "hidden_tests": bool(data.get("hidden_tests")),
                "name": data.get("name", task_id),
            },
        )

    if md_path.exists():
        meta, sections = _parse_markdown_task(md_path)
        task_id = str(meta.get("id") or task_dir.name)
        prompt = sections.get("prompt") or sections.get("_body") or ""
        rubric = (
            sections.get("grading criteria / rubric")
            or sections.get("grading criteria")
            or sections.get("rubric")
            or ""
        )
        return TaskSpec(
            suite=suite_name,
            task_id=task_id,
            category=str(meta.get("category", "automation")),
            prompt=prompt,
            metadata={
                "source_dir": str(task_dir),
                "workspace_dir": str(ws_dir) if ws_dir.is_dir() else None,
                "workspace_files": meta.get("workspace_files", []),
                "verify_py": str(verify_py) if verify_py.exists() else None,
                "grading_type": str(meta.get("grading_type", "automated" if verify_py.exists() else "llm_judge")),
                "rubric": rubric,
                "allow_exec": bool(meta.get("allow_exec", False)),
                "timeout": float(meta.get("timeout", 300)),
                "sessions": meta.get("sessions"),
                "name": str(meta.get("name", task_id)),
            },
        )
    return None


def _load_task_from_md_file(md_path: Path, suite_name: str) -> Optional[TaskSpec]:
    if md_path.name.upper() in ("README.MD", "TASK_TEMPLATE.MD", "TEMPLATE.MD"):
        return None
    meta, sections = _parse_markdown_task(md_path)
    prompt = sections.get("prompt") or sections.get("_body") or ""
    if not prompt:
        return None
    task_id = str(meta.get("id") or md_path.stem)
    rubric = (
        sections.get("grading criteria / rubric")
        or sections.get("grading criteria")
        or sections.get("rubric")
        or ""
    )
    sibling_verify = md_path.with_suffix(".py")
    return TaskSpec(
        suite=suite_name,
        task_id=task_id,
        category=str(meta.get("category", "automation")),
        prompt=prompt,
        metadata={
            "source_dir": str(md_path.parent),
            "workspace_dir": None,
            "workspace_files": meta.get("workspace_files", []),
            "verify_py": str(sibling_verify) if sibling_verify.exists() else None,
            "grading_type": str(meta.get("grading_type", "automated" if sibling_verify.exists() else "llm_judge")),
            "rubric": rubric,
            "allow_exec": bool(meta.get("allow_exec", False)),
            "timeout": float(meta.get("timeout", 300)),
            "sessions": meta.get("sessions"),
            "name": str(meta.get("name", task_id)),
        },
    )


def load_automation_tasks(
    *,
    tasks_dir: Optional[Path] = None,
    suite_name: str = "automation",
    ids: Optional[list[str]] = None,
    category: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
) -> list[TaskSpec]:
    """Discover automation tasks from a directory (starter pack, PinchBench, or ShellBench)."""
    root = Path(tasks_dir).resolve() if tasks_dir else DEFAULT_STARTER_DIR
    if not root.exists():
        raise FileNotFoundError(f"Automation tasks directory not found: {root}")

    tasks: list[TaskSpec] = []
    # Check both subdirectories (task packs) and standalone .md files (PinchBench layout)
    for entry in sorted(root.iterdir()):
        spec: Optional[TaskSpec] = None
        if entry.is_dir():
            spec = _load_task_from_dir(entry, suite_name)
        elif entry.is_file() and entry.suffix == ".md":
            spec = _load_task_from_md_file(entry, suite_name)
        if spec is not None:
            tasks.append(spec)

    id_set = set(ids) if ids else None
    filtered: list[TaskSpec] = []
    for t in tasks:
        if id_set is not None and t.task_id not in id_set:
            continue
        if category and category.lower() not in t.category.lower():
            continue
        filtered.append(t)

    if offset > 0:
        filtered = filtered[offset:]
    if limit is not None and limit > 0:
        filtered = filtered[:limit]
    return filtered


def _stage_workspace(task: TaskSpec, dst: Path) -> None:
    meta = task.metadata
    ws_dir = meta.get("workspace_dir")
    if ws_dir and Path(ws_dir).is_dir():
        shutil.copytree(ws_dir, dst, dirs_exist_ok=True)

    source_dir = Path(meta["source_dir"])
    for entry in meta.get("workspace_files") or []:
        if isinstance(entry, dict):
            src_rel = entry.get("source")
            dest_rel = entry.get("dest") or (Path(src_rel).name if src_rel else None)
        elif isinstance(entry, str):
            src_rel = entry
            dest_rel = Path(entry).name
        else:
            continue
        if not src_rel or not dest_rel:
            continue
        # Search relative to task dir and its parent (PinchBench puts assets/ one level up)
        candidates = [source_dir / src_rel, source_dir.parent / src_rel]
        src_file = next((c for c in candidates if c.exists()), None)
        if src_file is None:
            continue
        out_path = dst / dest_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if src_file.is_dir():
            shutil.copytree(src_file, out_path, dirs_exist_ok=True)
        else:
            shutil.copy2(src_file, out_path)


def _run_python_verifier(verify_py: Path, workspace: Path, trace: Optional[dict[str, Any]], answer: str) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location(f"ink_verify_{verify_py.parent.name}", verify_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load verifier module: {verify_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "grade"):
        raise RuntimeError(f"Verifier {verify_py} must define grade(workspace, trace, answer)")
    res = mod.grade(workspace, trace or {}, answer)
    if not isinstance(res, dict):
        raise RuntimeError(f"Verifier {verify_py} returned non-dict: {type(res)}")
    return res


def _run_llm_judge(
    judge_url: str,
    judge_model: str,
    task: TaskSpec,
    workspace: Path,
    answer: str,
    rubric: str,
) -> dict[str, Any]:
    """Optional OpenAI-compatible rubric grader for tasks without a deterministic `verify.py`."""
    # Snapshot small output files to give the judge concrete workspace evidence
    file_snips: list[str] = []
    for p in sorted(workspace.rglob("*")):
        if p.is_file() and p.stat().st_size <= 16_384 and ".git" not in p.parts:
            rel = p.relative_to(workspace)
            try:
                txt = p.read_text(encoding="utf-8")
                file_snips.append(f"--- {rel} ---\n{txt[:2000]}")
            except Exception:
                pass
        if len(file_snips) >= 12:
            break

    judge_prompt = (
        "Grade the agent's task completion strictly against the rubric. "
        "Return ONLY valid JSON: {\"passed\": bool, \"score\": float (0.0..1.0), "
        "\"criteria\": [{\"name\": str, \"passed\": bool, \"score\": float, \"detail\": str}]}.\n\n"
        f"## Task Prompt\n{task.prompt}\n\n"
        f"## Grading Rubric\n{rubric}\n\n"
        f"## Agent Final Answer\n{answer[:4000]}\n\n"
        f"## Workspace Files\n" + "\n\n".join(file_snips)
    )
    body = json.dumps(
        {
            "model": judge_model,
            "temperature": 0.0,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": judge_prompt}],
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        judge_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    return {
        "resolved": bool(parsed.get("passed", False)),
        "score": float(parsed.get("score", 0.0)),
        "criteria": parsed.get("criteria", []),
    }


def run_automation_task(
    task: TaskSpec,
    cfg: HarnessRunConfig,
    invoke_ink: InkInvoker,
    run_dir: Path,
    *,
    judge_url: Optional[str] = None,
    judge_model: Optional[str] = None,
    keep_workspace: bool = False,
) -> EvalRecord:
    """Execute and grade one OpenClaw-style automation task natively on macOS."""
    t0 = time.monotonic()
    task_dir = run_dir / "tasks" / task.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    trace_path = task_dir / "trace.json"

    ws_dir = task_dir / "workspace" if keep_workspace else Path(tempfile.mkdtemp(prefix=f"ink-auto-{task.task_id[:20]}-"))
    ws_dir.mkdir(parents=True, exist_ok=True)

    try:
        _stage_workspace(task, ws_dir)
        allow_exec = cfg.allow_exec or bool(task.metadata.get("allow_exec", False))

        if task.metadata.get("hidden_tests") and allow_exec and not cfg.bash_image:
            raise ValueError("Hidden tests require workspace isolation. Remove --allow-exec or use --bash-image.")
        sessions = task.metadata.get("sessions")
        trace_data: Optional[dict[str, Any]] = None
        rc = 0
        stderr = ""
        answer = ""

        if isinstance(sessions, list) and sessions:
            # Multi-session OpenClaw task: each session shares the workspace on disk
            for idx, sess in enumerate(sessions, start=1):
                sess_prompt = sess["prompt"] if isinstance(sess, dict) else str(sess)
                sess_task = TaskSpec(
                    suite=task.suite,
                    task_id=f"{task.task_id}__s{idx}",
                    category=task.category,
                    prompt=sess_prompt,
                    metadata=task.metadata,
                )
                sess_trace_path = task_dir / f"trace_s{idx}.json"
                rc, stdout, stderr, trace_data = invoke_ink(
                    sess_task,
                    ws_dir,
                    sess_trace_path,
                    None,
                    None,
                    None,
                    cfg.extra_system,
                    allow_exec,
                )
                answer = (trace_data or {}).get("final_answer") or stdout
                if rc != 0:
                    break
            if (task_dir / f"trace_s{len(sessions)}.json").exists():
                shutil.copy2(task_dir / f"trace_s{len(sessions)}.json", trace_path)
        else:
            rc, stdout, stderr, trace_data = invoke_ink(
                task,
                ws_dir,
                trace_path,
                None,
                None,
                None,
                cfg.extra_system,
                allow_exec,
            )
            answer = (trace_data or {}).get("final_answer") or stdout

        # Grade episode
        verify_py_str = task.metadata.get("verify_py")
        rubric = str(task.metadata.get("rubric", "")).strip()
        resolved = False
        score = 0.0
        reward = 0.0
        criteria: list[dict[str, Any]] = []
        grade_err: Optional[str] = None

        if verify_py_str and Path(verify_py_str).exists():
            verdict = _run_python_verifier(Path(verify_py_str), ws_dir, trace_data, answer)
            resolved = bool(verdict.get("resolved", False))
            score = float(verdict.get("score", 1.0 if resolved else 0.0))
            reward = float(verdict.get("reward", score))
            criteria = list(verdict.get("criteria", []))
        elif judge_url and rubric:
            verdict = _run_llm_judge(judge_url, judge_model or cfg.model_name, task, ws_dir, answer, rubric)
            resolved = bool(verdict.get("resolved", False))
            score = float(verdict.get("score", 0.0))
            reward = score
            criteria = list(verdict.get("criteria", []))
        else:
            grade_err = "no verify.py found and no --judge-url provided for rubric grading"
            criteria = [
                CriterionResult(
                    name="verifier_available",
                    passed=False,
                    score=0.0,
                    detail=grade_err,
                ).__dict__
            ]

        err_msg = grade_err
        if rc != 0:
            if task.metadata.get("conversation"):
                # An early exit can leave matching files before all follow-ups ran.
                resolved, score, reward = False, 0.0, 0.0
            ink_err = stderr.strip()[:400] or f"ink exited {rc}"
            err_msg = f"{ink_err}; {err_msg}" if err_msg else ink_err

        return EvalRecord(
            suite=task.suite,
            task_id=task.task_id,
            category=task.category,
            resolved=resolved,
            score=score,
            reward=reward,
            elapsed_seconds=time.monotonic() - t0,
            trace_path=str(trace_path) if trace_path.exists() else None,
            error=err_msg,
            criteria=criteria,
            harness_summary=(trace_data or {}).get("summary", {}),
            transport=(trace_data or {}).get("transport", {}),
            artifacts={"workspace": str(ws_dir) if keep_workspace else None},
        )
    finally:
        if not keep_workspace:
            shutil.rmtree(ws_dir, ignore_errors=True)
