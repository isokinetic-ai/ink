"""Offline Neo reasoning probes. Run with the oMLX Python after build_head_probe.sh."""
import argparse
import ctypes as c
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from probe_read_loops import cases
from export_training import trace_tools
from train_mlx_lora import default_mlx_model_dir, encode_ink_trajectory, resolve_special_ids

LAYERS = list(range(6)) + list(range(6, 18))*3 + list(range(18, 24))
SHAPE = (len(LAYERS), 24, 128)


class Engine:
    def __init__(self):
        lib = c.CDLL(".build/head-probe/libprobe.dylib")
        ptr, num, string, size = c.c_void_p, c.c_int, c.c_char_p, c.c_size_t
        floats = c.POINTER(c.c_float)
        for name, result, args in [
            ("model_open", ptr, [string, string, size]), ("model_close", None, [ptr]),
            ("session_new", ptr, [ptr, num, string, size]), ("session_free", None, [ptr]),
            ("session_reset", None, [ptr]), ("prefill", num, [ptr, ptr, num, ptr, string, size]),
            ("session_checkpoint", ptr, [ptr, string, size]), ("checkpoint_free", None, [ptr]),
            ("session_restore", num, [ptr, ptr, string, size]), ("decode", num, [ptr, num, string, size]),
            ("logits", floats, [ptr]), ("probe_heads", floats, [ptr, num, num, num, c.c_float])]:
            f = getattr(lib, "ink_"+name)
            f.argtypes, f.restype = args, result
            setattr(self, name, f)
        self.err = c.create_string_buffer(512)
        self.model = self.check(self.model_open, b"models/Inkling-2-Mini-Neo-2GB.gguf", pointer=True)
        self.s = self.check(self.session_new, self.model, 4096, pointer=True)
        self.cp = None
        self.hook()

    def check(self, fn, *args, pointer=False):
        ret = fn(*args, self.err, len(self.err))
        if (not ret if pointer else ret != 0):
            raise RuntimeError(self.err.value.decode())
        return ret

    def hook(self, visit=-1, head=0, scale=1., delta=None, capture=False):
        p = self.probe_heads(self.s, capture, visit, head, scale)
        if not p:
            raise ValueError("Invalid probe position")
        buf = np.ctypeslib.as_array(p, shape=(49, 24, 128))
        buf[0, 0] = 0 if delta is None else delta
        return buf[1:]

    def prefix(self, tokens):
        if self.cp:
            self.checkpoint_free(self.cp)
        self.session_reset(self.s)
        self.hook()
        x = np.array(tokens, dtype=np.int32)
        self.check(self.prefill, self.s, x.ctypes.data, len(x), None)
        self.cp = self.check(self.session_checkpoint, self.s, pointer=True)

    def step(self, token, restore=False):
        if restore:
            self.check(self.session_restore, self.s, self.cp)
        self.check(self.decode, self.s, token)
        return np.ctypeslib.as_array(self.logits(self.s), shape=(201024,))

    def close(self):
        if self.cp:
            self.checkpoint_free(self.cp)
        self.session_free(self.s)
        self.model_close(self.model)


def contexts(path, tok, sp):
    for t in map(json.loads, path.read_text().splitlines()):
        for label, hist, turn in cases(t):
            text = turn.get("reasoning_content", "")
            stem = "Let me"
            if stem not in text:
                continue
            prefix = text[:text.index(stem)+len(stem)]
            ids = encode_ink_trajectory(tok, sp, hist, trace_tools(t), "low")[0]
            yield t["task_id"], label, ids+[sp["model"], sp["think"]], prefix


def scan(engine, tok, contexts, out):
    read, edit = [tok.encode(w, add_special_tokens=False) for w in (" read", " edit")]
    if len(read) != 1 or len(edit) != 1:
        raise ValueError((read, edit))
    def margin(x):
        return float(x[read[0]] - x[edit[0]])
    for task, label, ids, prefix in contexts:
        if (task, label) not in {("code_defaults", "repeat"), ("code_defaults", "first"),
                                ("code_version", "verify")}:
            continue
        dest = out / f"{task}_{label}.npz"
        if dest.exists():
            continue
        tokens = ids + tok.encode(prefix, add_special_tokens=False)
        engine.prefix(tokens[:-1])
        buf = engine.hook(capture=True)
        logits = engine.step(tokens[-1], True)
        base = margin(logits)
        heads = buf.copy()
        print(task, label, base, tok.decode([int(logits.argmax())]), np.linalg.norm(heads), flush=True)
        shifts = np.zeros(SHAPE[:2])
        for v, h in np.ndindex(shifts.shape):
            engine.hook(v, h, 0)
            shifts[v, h] = margin(engine.step(tokens[-1], True)) - base
        engine.hook()
        if abs(margin(engine.step(tokens[-1], True)) - base) > 1e-4:
            raise RuntimeError("Restore changed baseline")
        np.savez(dest, shifts=shifts, heads=heads, base=base)
        print("range", shifts.min(), shifts.max(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(default_mlx_model_dir()), local_files_only=True)
    sp = resolve_special_ids(tok)
    engine = Engine()
    try:
        scan(engine, tok, list(contexts(args.traces, tok, sp)), args.out)
    finally:
        engine.close()
