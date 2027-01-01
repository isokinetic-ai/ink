"""Conservative, mutually exclusive failure labels for recorded Neo attempts."""
from __future__ import annotations

from collections import Counter
import json
import re

LABELS = {
    "truncated_tool": "Truncated call",
    "read_loop": "Read loop",
    "context": "Context full",
    "wrong_code": "Likely wrong code",
    "no_edit": "No edit",
    "tool_error": "Tool error",
    "turn_limit": "Turn limit",
    "output_limit": "Output limit",
    "timeout": "Timeout",
    "run_error": "Run error",
    "unknown": "Unclear",
}

_CONTEXT = re.compile(r"context_length_exceeded|prompt is \d+ tokens; the server context is \d+|"
                      r"context (?:window |length )?(?:is )?(?:full|exceeded|exhausted)|"
                      r"exceeds? (?:the )?(?:maximum )?context (?:length|window)", re.I)
_CUTOFF = re.compile(r"this call was cut off|truncated (?:bash|tool) call|tool call (?:was )?truncated", re.I)
# Only literal read operations. General JS can both read and mutate state.
_READ = re.compile(
    r"""(?:return\s+|console\.log\(\s*|print\(\s*)?(?:await\s+)?"""
    r"""(?:fs\.(?:read|list|readFileSync|readdirSync)|ink\.(?:read_file|list_directory)|search\.(?:grep|glob))"""
    r"""\(\s*(?:"[^"\\]*"|'[^'\\]*')(?:\s*,\s*(?:"[^"\\]*"|'[^'\\]*'|\d+))*\s*\)(?:\.content)?\s*\)?""")
_WRITE = re.compile(r"\b(?:fs\.(?:edit|write|writeFileSync|appendFileSync|remove|unlinkSync)|"
                    r"ink\.(?:edit_file|write_file)|[\w.]+\.write_(?:text|bytes))\s*\(")


def normalized(value):
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def read_signature(tool):
    if tool.get("error") or tool.get("truncated"):
        return None
    name = tool.get("name")
    code = tool.get("code", "").strip().removesuffix(";").strip()
    if name in ("read_file", "list_directory", "search_text"):
        code = normalized(code)
    elif name not in ("eval_js", "eval_python") or not _READ.fullmatch(code):
        return None
    value = tool.get("value")
    if name == "list_directory":
        value = normalized(value)
    return name, code, value, tool.get("stdout")


def write_succeeded(tool):
    if tool.get("error"):
        return False
    return (tool.get("name") in ("edit_file", "write_file") or
            (tool.get("name") in ("eval_js", "eval_python") and _WRITE.search(tool.get("code", ""))))


def trailing_loop(calls):
    """Only blame a loop if the request ends without another tool making progress."""
    if not calls:
        return None
    recent = calls[-4:]
    signatures = [read_signature(tool) for _, tool in recent]
    if recent[-1][1].get("read_redirect") and not recent[-1][1].get("error"):
        return "Ink redirected a repeated read with unchanged output."
    if signatures[-1] is None or recent[0][0] == recent[-1][0]:
        return None
    if len(recent) >= 3 and signatures[-3] == signatures[-2] == signatures[-1]:
        return "The last three calls repeated the same read with unchanged output."
    if len(recent) == 4 and None not in signatures and signatures[:2] == signatures[2:]:
        return "The final four calls repeated the same pair of reads with unchanged outputs."
    if len(recent) >= 2 and signatures[-2] == signatures[-1] and recent[-1][1].get("repeat_hint"):
        return "Ink flagged consecutive reads with identical output."
    return None


def classify(attempt):
    """One primary diagnosis per non-pass. Only parent requests decide the outcome."""
    if attempt.get("passed") and not attempt.get("error"):
        return None
    requests = attempt.get("requests") or []
    last = (requests[-1] if requests else None) or {}
    reason = last.get("summary", {}).get("exit_reason")
    turns = last.get("turns", [])
    end = turns[-1] if turns else {}
    errors = " ".join(str(x or "") for x in (attempt.get("error"), last.get("error"), reason))

    def hit(category, evidence, turn=None, request=None):
        return dict(category=category, evidence=evidence, request=request or (len(requests) if last else None), turn=turn)

    if _CONTEXT.search(errors):
        return hit("context", "The server reported that the request exceeded the context window.")
    if re.search(r"timed out|timeout", errors, re.I):
        return hit("timeout", "The request or evaluation timed out.")
    if attempt.get("error") or last.get("error") or reason == "error":
        return hit("run_error", "A harness, transport or evaluation error interrupted the attempt.")
    failed = [c for c in attempt.get("criteria") or [] if c.get("passed") is False]
    if any(c.get("name") == "verifier_available" or c.get("detail") == "Hidden test could not run."
           or str(c.get("detail", "")).startswith("test timed out")
           or "test could not run normally" in str(c.get("detail")) for c in failed):
        return hit("run_error", "The verifier could not run the test.")
    if not last or not all(requests):
        return hit("unknown", "Missing or malformed request history.")
    limit = last.get("context_limit")
    used = (end.get("prompt_tokens") or 0) + (end.get("completion_tokens") or 0)
    if limit and end.get("finish_reason") == "length" and used >= limit:
        return hit("context", f"The last generation reached the {limit:,}-token context limit.", len(turns))

    calls = [(i, tool) for i, t in enumerate(turns, 1) for tool in t.get("tool_results", [])]
    if calls:
        i, tool = calls[-1]
        if _CUTOFF.search(tool.get("error") or ""):
            return hit("truncated_tool", "Ink rejected an incomplete tool call. No later call ran.", i)
        loop = trailing_loop(calls)
        if loop:
            return hit("read_loop", loop, i)
        if tool.get("error"):
            return hit("tool_error", "The last tool returned an error with no subsequent retry.", i)
    if reason == "length_truncated":
        return hit("output_limit", "Generation stopped at its output limit.", len(turns) or None)
    if reason == "max_turns":
        return hit("turn_limit", "The request exhausted its turn budget.", len(turns) or None)

    all_calls = [(r, i, tool) for r, q in enumerate(requests, 1) for i, t in enumerate(q.get("turns", []), 1)
                 for tool in t.get("tool_results", [])]
    if failed:
        for r, i, tool in reversed(all_calls):
            if write_succeeded(tool):
                return hit("wrong_code", "A write or edit returned without error, but grading failed. Check the implementation and test.", i, r)
    if turns and reason == "completed" and all(read_signature(t) is not None for _, _, t in all_calls):
        return hit("no_edit", "The model finished without attempting a recorded edit.", len(turns) or None)
    return hit("unknown", "No decisive failure signal in the recorded calls or grading checks.")


def breakdown(cases):
    groups = {}
    for case in cases:
        for attempt in case["attempts"]:
            model, effort = attempt["model"], attempt["effort"]
            group = groups.setdefault((model, effort), dict(
                model=model, effort=effort, attempts=0, failures=0, counts=Counter()))
            group["attempts"] += 1
            if attempt["failure"]:
                group["failures"] += 1
                group["counts"][attempt["failure"]["category"]] += 1
    return list(groups.values())
