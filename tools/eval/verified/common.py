"""Replay only trusted, generator-authored programs. Never execute imported traces."""
import contextlib
import io
import json
import random
from dataclasses import dataclass


def require(condition, why):
    if not condition:
        raise ValueError(why)


def js(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def schema(name, description, fields):
    params = dict(type="object", properties={k: {"type": "string"} for k in fields},
                  required=fields, additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=description, parameters=params))


TOOLS = [
    schema("read_file", "Return text of a workspace file.", ["path"]),
    schema("edit_file", "Replace one unique exact text match in an existing file.", ["path", "old_text", "new_text"]),
    schema("write_file", "Create or overwrite a workspace file with the full content.", ["path", "content"]),
    schema("eval_python", "Execute Python 3.12 in the workspace. Variables and imports persist between calls. Use print() for output.", ["code"]),
]
SYSTEM = ("Work in the current folder. Use relative paths and the provided file tools. "
          "Use eval_python for Python scripts with the standard library. No shell, network or pip. "
          "Inspect inputs, make the changes, verify and briefly report the result.")


@dataclass
class Case:
    track: str
    a: int
    b: int
    c: int
    variant: int
    seed: int
    split: str

    @property
    def family(self):
        return f"{self.track}_{self.a}_{self.b}"

    @property
    def key(self):
        return f"v{self.variant:03d}_{self.domain}_{self.family}_{self.c}_{self.seed}"

    @property
    def domain(self):
        return "code" if self.track in ("sequence", "query", "strings", "swift", "swiftui", "swiftfix", "swiftpm", "npm", "pip", "uv") else "auto"

    def rng(self):
        return random.Random(self.key)


class Replay:
    def __init__(self, case, prompt, files):
        self.case = case
        self.initial = files.copy()
        self.files = files.copy()
        self.messages = [dict(role="system", content=SYSTEM), dict(role="user", content=prompt)]
        self.scope = {"open": self._open}

    def _open(self, path, mode="r", **kwargs):
        require(mode in ("r", "w") and "/" not in path and path not in (".", ".."), path)
        files = self.files
        if mode == "r":
            return io.StringIO(files[path])
        class Writer(io.StringIO):
            def close(self):
                if not self.closed:
                    files[path] = self.getvalue()
                super().close()
        return Writer()

    def call(self, name, **args):
        path = args.get("path")
        if name == "read_file":
            value = self.files[path]
        elif name == "edit_file":
            old = args["old_text"]
            require(old and self.files[path].count(old) == 1, "ambiguous edit")
            self.files[path] = self.files[path].replace(old, args["new_text"])
            value = dict(path=path, replacements=1)
        elif name == "write_file":
            self.files[path] = args["content"]
            value = dict(path=path, bytes=len(args["content"].encode()))
        elif name == "eval_python":
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                exec(compile(args["code"], "<trusted reference>", "exec"), self.scope)
            value = stream.getvalue()
            require(value, "empty stdout")
        else:
            raise ValueError(name)
        ident = f"call_{len(self.messages)//2}"
        fn = dict(name=name, arguments=args)
        self.messages.append(dict(role="assistant", tool_calls=[dict(type="function", id=ident, function=fn)]))
        prefix = "stdout:\n" if name == "eval_python" else "return:\n"
        text = value if isinstance(value, str) else json.dumps(value, indent=2)
        self.messages.append(dict(role="tool", tool_call_id=ident, name=name, content=prefix+text))

    def finish(self, changes, answer, language, checks):
        require(self.files == {**self.initial, **changes}, "workspace mismatch")
        require(any(self.initial.get(p) != v for p, v in changes.items()), "no change")
        self.messages.append(dict(role="assistant", content=answer))
        self.scope.clear()
        case = self.case
        return dict(task_id=case.key, family=case.family, split=case.split,
                    domain=case.domain,
                    language=language, teacher="verified_reference", source="scripted",
                    messages=self.messages, tools=TOOLS, metadata=dict(reward=1, tool_errors=0,
                    checks=checks, track=case.track)), dict(initial=self.initial, changes=changes)
