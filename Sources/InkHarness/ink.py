"""Synchronous capability bridge for a single Ink WASI invocation."""
import json
import sys

_marker = sys.argv.pop(1)
_reader = sys.stdin
sys.stdin = None


def _call(name, **arguments):
    request = json.dumps([name, arguments], ensure_ascii=False)
    sys.__stdout__.write(_marker + request + "\n")
    sys.__stdout__.flush()
    response = json.loads(_reader.readline())
    if "error" in response:
        raise RuntimeError(response["error"])
    return response["value"]


def read_file(path):
    return _call("read_file", path=str(path))


def list_directory(path="."):
    return _call("list_directory", path=str(path))


def edit_file(path, old_text, new_text):
    return _call("edit_file", path=str(path), old_text=old_text, new_text=new_text)


def write_file(path, content):
    return _call("write_file", path=str(path), content=content)
