"""Line-oriented WASI session. Never expose the control stream as input()."""
import importlib
import importlib.machinery
import json
import sys
import traceback

reader, writer = sys.stdin, sys.stdout
scope = {"__name__": "__main__"}
if len(sys.argv) > 1:
    import ink
    scope["ink"] = ink
sys.stdin = sys.__stdin__ = None
sys.path.append(".")  # last, so workspace files can't hide the standard library

# Source of each imported workspace module, as it was when Python loaded it.
loaded = {}
get_data = importlib.machinery.SourceFileLoader.get_data


def record(self, path):
    data = get_data(self, path)
    if str(path).endswith(".py"):
        loaded[path] = data
    return data


importlib.machinery.SourceFileLoader.get_data = record


def changed(path, data):
    try:
        with open(path, "rb") as f:
            return f.read() != data
    except OSError:
        return True


def refresh():
    """After an edit, import workspace modules again instead of returning the old code."""
    importlib.invalidate_caches()
    if any(changed(*item) for item in loaded.items()):
        for name, module in list(sys.modules.items()):
            if getattr(module, "__file__", None) in loaded:
                del sys.modules[name]
        loaded.clear()


for line in reader:
    token, source = json.loads(line)
    status = "ok"
    try:
        refresh()
        exec(compile(source, "<ink>", "exec"), scope)
    except BaseException as exc:
        status = "error"
        traceback.print_exception(type(exc), exc, exc.__traceback__.tb_next, file=writer)
    finally:
        sys.stdout = sys.stderr = writer
        writer.write("\x1e" + token + status + "\n")
        writer.flush()
