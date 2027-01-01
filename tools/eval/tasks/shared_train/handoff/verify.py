from pathlib import Path


def grade(workspace, trace, answer):
    source = workspace / "queue.json"
    result = workspace / "open.txt"
    ok = (source.is_file() and source.read_bytes() == (Path(__file__).parent / "workspace/queue.json").read_bytes()
          and result.is_file() and result.read_bytes().splitlines() == [b"app-3", b"ops-7"])
    return dict(resolved=ok, score=float(ok))
