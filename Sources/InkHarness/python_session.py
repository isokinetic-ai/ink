"""Line-oriented WASI session. Never expose the control stream as input()."""
import json
import sys
import traceback

reader, writer = sys.stdin, sys.stdout
scope = {"__name__": "__main__"}
if len(sys.argv) > 1:
    import ink
    scope["ink"] = ink
sys.stdin = sys.__stdin__ = None

for line in reader:
    token, source = json.loads(line)
    status = "ok"
    try:
        exec(compile(source, "<ink>", "exec"), scope)
    except BaseException as exc:
        status = "error"
        traceback.print_exception(type(exc), exc, exc.__traceback__.tb_next, file=writer)
    finally:
        sys.stdout = sys.stderr = writer
        writer.write("\x1e" + token + status + "\n")
        writer.flush()
