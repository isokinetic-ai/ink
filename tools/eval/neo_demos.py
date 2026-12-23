"""Execute scripted solutions on the training splits and validate the entire workspace."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from export_training import clean_messages, trace_tools
from neo_curriculum import exercises
from scripted_server import MockOpenAIServer

INK = Path(__file__).resolve().parents[2] / ".build/release/ink"


def actions(inputs, outputs, js, recovery):
    def read(path):
        if js:
            return "eval_js", {"code": f"return fs.read({json.dumps(path)}).content"}
        return "read_file", {"path": path}

    for path in inputs:
        yield read(path)
    if recovery:
        yield read(next(reversed(inputs)))
    for path, text in outputs.items():
        if path in inputs:
            yield "edit_file", {"path": path, "old_text": inputs[path], "new_text": text}
        else:
            yield "write_file", {"path": path, "content": text}
    for path in outputs:
        yield read(path)


def generate():
    course = exercises()

    def handler(req):
        index, item = next(plan, (None, None))
        if item is None:
            return {"content": "Updated and verified " + ", ".join(outputs) + "."}
        name, args = item
        return {"tool_calls": [{"index": 0, "id": f"call_{index}",
                                "function": {"name": name, "arguments": json.dumps(args)}}]}

    with MockOpenAIServer(handler) as server:
        for split in ("train1", "train2", "train3"):
            for i, (task, (prompt, inputs, outputs)) in enumerate(course[split].items()):
                for recovery in (False, True):
                    js = bool(i % 2) != recovery
                    plan = enumerate(actions(inputs, outputs, js, recovery))
                    with tempfile.TemporaryDirectory() as d:
                        work = Path(d) / "workspace"
                        work.mkdir()
                        for path, text in inputs.items():
                            (work / path).write_text(text)
                        trace = Path(d) / "trace.json"
                        subprocess.run([str(INK), "--server", server.url, "--dir", str(work),
                                        "--neo", "--native-files", "--detect-repeats", "--quiet",
                                        "--trace", str(trace), "-p", prompt], check=True, timeout=30)
                        data = json.loads(trace.read_text())
                        actual = {p.name: p.read_text() for p in work.iterdir()}
                        if (actual != {**inputs, **outputs} or data["summary"]["tool_errors_count"]
                                or data["summary"]["exit_reason"] != "completed"):
                            raise ValueError(f"Failed demonstration: {task}")
                    messages = clean_messages(data)
                    assistants = [m for m in messages if m["role"] == "assistant"]
                    # Recovery prefixes include one deliberately redundant read.
                    # Never reward it or the preceding calls. Clean demos teach
                    # initial reads, edits, verification and how to stop.
                    if recovery:
                        for message in assistants[:len(inputs) + 1]:
                            message["train"] = False
                    yield {"messages": messages, "tools": trace_tools(data),
                           "metadata": {"task_id": task, "split": split, "recovery": recovery,
                                        "reward": 1, "tool_errors": 0}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = list(generate())
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"Verified {len(rows)} demonstrations")
