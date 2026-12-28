#!/usr/bin/env python3
"""Turn our own agent runs into token sequences for tuning the carve.

  sessions.py OUT.npz RUN_DIR...

One run per task, chosen by hash. Tasks (not runs) are split into tune and test, so no task is in both.
Run it from the repository root with the oMLX Python.
"""
import hashlib, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools/eval'), str(ROOT / 'tools')]
from train_mlx_lora import default_mlx_model_dir, encode_ink_trajectory, resolve_special_ids
from export_training import load_traces_from_dirs, trace_tools
from transformers import AutoTokenizer

h = lambda s: int(hashlib.sha256(s.encode()).hexdigest(), 16)
tok = AutoTokenizer.from_pretrained(default_mlx_model_dir(), local_files_only=True); sp = resolve_special_ids(tok)
runs = {}
for d in load_traces_from_dirs([pathlib.Path(p) for p in sys.argv[2:]]):
    k = h(d['task_id'] + str(d.get('started_at')))
    if d['task_id'] not in runs or k < runs[d['task_id']][0]: runs[d['task_id']] = (k, d)
T, M, off, names, split = [], [], [0], [], []
for t in sorted(runs):
    d = runs[t][1]
    ids, mask = encode_ink_trajectory(tok, sp, d['full_messages'], trace_tools(d), 'low')
    if sum(mask) < 256: print('short', t); continue
    T.append(np.array(ids, np.int32)); M.append(np.array(mask, np.uint8)); off.append(off[-1] + len(ids)); names.append(t)
    split.append('tune' if h('carve' + t) % 2 else 'test')
np.savez(sys.argv[1], tokens=np.concatenate(T), mask=np.concatenate(M), offsets=np.array(off), names=np.array(names), split=np.array(split))
n = np.diff(off); print(len(n), 'tasks', split.count('tune'), 'tune, tokens median', int(np.median(n)), 'assistant share', np.concatenate(M).mean().round(3))
