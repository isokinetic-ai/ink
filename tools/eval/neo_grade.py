"""Copied beside each task's expectations outside the agent workspace."""
import ast
import json
from pathlib import Path


def grade(workspace, trace, answer):
    spec = json.loads(Path(__file__).with_name("expected.json").read_text())
    expected = {**spec["initial"], **spec["changes"]}
    ok = {p.name for p in workspace.iterdir()} == set(expected)
    for name, target in expected.items():
        path = workspace / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
            ok = False
            break
        try:
            actual = path.read_text()
            if name not in spec["changes"]:
                ok &= actual == target
            elif name.endswith(".py"):
                ok &= ast.dump(ast.parse(actual)) == ast.dump(ast.parse(target))
            elif name.endswith(".json"):
                ok &= json.dumps(json.loads(actual), sort_keys=True) == json.dumps(json.loads(target), sort_keys=True)
            else:
                ok &= actual.splitlines() == target.splitlines()
        except (ValueError, SyntaxError, RecursionError, OSError):
            ok = False
    return dict(resolved=ok, score=float(ok))
