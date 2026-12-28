"""Line-oriented WASI session. Never expose the control stream as input()."""
import importlib
import importlib.machinery
import json
import os
import sys
import traceback

root, *shared = sys.argv.pop(1).split(":")    # the workspace, and other folders that can be used
os.chdir(root)
reader, writer = sys.stdin, sys.stdout
scope = {"__name__": "__main__"}
commands = len(sys.argv) > 1 and sys.argv[1] == "commands"
if commands:
    del sys.argv[1]
    import ink_commands
    scope["bash"] = ink_commands.bash
elif len(sys.argv) > 1:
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


written = []     # workspace files that code opened for writing
loads, dumps = json.loads, json.dumps     # user code can replace them


def place(path):
    """The path from the workspace, or the full path in another folder. None anywhere else."""
    path = os.path.normpath(os.path.join(os.getcwd(), os.fsdecode(path)))
    if path == root or path.startswith(root + "/"):
        return os.path.relpath(path, root)
    return path if any(path == s or path.startswith(s + "/") for s in shared) else None


def watch(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)) and (args[2] or 0) & os.O_WRONLY:
        path = place(args[0])
        if path:
            written.append(path)


sys.addaudithook(watch)


def siblings(path):
    """What there is instead of a file that wasn't found."""
    path = place(path)
    if not path:
        if commands:
            return f"Python can open files in {', '.join([root] + shared)}. Use bash() for files anywhere else."
        if shared:
            return f"Only files in the current folder, {root}, and in {', '.join(shared)} can be used."
        return f"Only files in the current folder, {root}, can be used. Relative paths work."
    folder = os.path.dirname(path)
    while folder and not os.path.isdir(os.path.join(root, folder)):
        folder = os.path.dirname(folder)
    full = os.path.join(root, folder)
    names = sorted(n + "/" * os.path.isdir(os.path.join(full, n)) for n in os.listdir(full) if not n.startswith("."))
    more = ", ..." if len(names) > 30 else ""
    return (folder or "The current folder") + (" has: " + ", ".join(names[:30]) + more if names else " is empty.")


def report():
    """One line that names the files written, so that writing the wrong one shows."""
    names = [n for n in dict.fromkeys(written) if os.path.isfile(os.path.join(root, n))]
    parts = [n + (f" ({written.count(n)} times)" if written.count(n) > 1 else "") for n in names[:10]]
    return "Wrote " + ", ".join(parts) + (f" and {len(names) - 10} more" if len(names) > 10 else "") if names else ""


for line in reader:
    token, source = loads(line)
    status = "ok"
    try:
        refresh()
        written.clear()
        exec(compile(source, "<ink>", "exec"), scope)
    except BaseException as exc:
        status = "error"
        traceback.print_exception(type(exc), exc, exc.__traceback__.tb_next, file=writer)
        if isinstance(exc, FileNotFoundError) and isinstance(exc.filename, (str, bytes)):
            try:
                print(siblings(exc.filename), file=writer)
            except OSError:
                pass
    finally:
        sys.stdout = sys.stderr = writer
        try:
            files = report()
        except Exception:   # user code can break the modules it uses
            files = ""
        writer.write("\x1e" + token + status + dumps(files) + "\n")
        writer.flush()
