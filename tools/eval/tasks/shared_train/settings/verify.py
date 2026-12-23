import json


def grade(workspace, trace, answer):
    try:
        data = json.loads((workspace / "settings.json").read_text())
    except (OSError, ValueError):
        return dict(resolved=False, score=0)
    ok = data == {"api": {"retries": 2, "timeout": 30}, "worker": {"retries": 4, "timeout": 60}}
    return dict(resolved=ok, score=float(ok))
