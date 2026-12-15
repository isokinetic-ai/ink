#!/usr/bin/env python3
"""
Score any Inkling-2-Mini GGUF (via `ink-tool eval --prefill --dump`) against the exact
fixed 5-domain validation yardstick (`val_yardstick.npz` + `val_teacher.npz`).

Gives apples-to-apples KL / PPL / Top-1 agreement for:
  - Stock `Inkling-2-Mini-AD-Q4_K.gguf`
  - Stock `Inkling-2-Mini-AD-IQ2_M.gguf` (8.1 GB baseline)
  - Our Track B `Inkling-2-Mini-Neo-2GB.gguf` (with `--dense q3` / `INKX0003`)
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import tempfile
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
INK_VOCAB = 201024


def load_ragged_npz(path: pathlib.Path):
    d = np.load(path, allow_pickle=False)
    flat = d["tokens"]
    offs = d["offsets"]
    doms = [str(x) for x in d["domains"]]
    seqs = [flat[offs[i] : offs[i + 1]] for i in range(len(doms))]
    return seqs, doms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "training_data/track_b")
    ap.add_argument("--tool", default=str(REPO_ROOT / ".build/release/ink-tool"))
    ap.add_argument("--dense", default=None, help="Optional --dense q8|q6|q4|q3|off")
    ap.add_argument("--max-seqs", type=int, default=None, help="Optional limit on number of val seqs")
    args = ap.parse_args()

    val_seqs, _ = load_ragged_npz(args.data_dir / "val_yardstick.npz")
    teacher = np.load(args.data_dir / "val_teacher.npz", allow_pickle=False)
    t_ids = teacher["top_ids"]
    t_lp = teacher["top_logp"]
    t_ce = teacher["ce"]
    t_am = teacher["argmax"]
    t_doms = teacher["token_domains"]

    if args.max_seqs is not None:
        val_seqs = val_seqs[: args.max_seqs]

    s_ce_list, s_kl_list, s_am_list = [], [], []
    cursor = 0
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        dump_path = os.path.join(td, "logits.f32")
        for si, seq in enumerate(val_seqs):
            T = len(seq) - 1
            tok_str = ",".join(str(int(x)) for x in seq[:-1])
            cmd = [
                args.tool, "eval", str(args.model),
                "--tokens", tok_str,
                "--prefill",
                "--dump", dump_path,
            ]
            if args.dense:
                cmd += ["--dense", args.dense]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            logits = np.fromfile(dump_path, dtype=np.float32).reshape(T, INK_VOCAB)
            # Stable log_softmax
            valid = logits[:, :200058]
            mx_v = np.max(valid, axis=-1, keepdims=True)
            lse = mx_v + np.log(np.sum(np.exp(valid - mx_v), axis=-1, keepdims=True))
            logp = valid - lse

            tgt = seq[1:]
            ce = -logp[np.arange(T), tgt]
            am = np.argmax(valid, axis=-1).astype(np.int32)

            ti = t_ids[cursor : cursor + T]
            tlp = t_lp[cursor : cursor + T]
            slp = np.take_along_axis(logp, ti, axis=-1)
            kl = np.sum(np.exp(tlp) * (tlp - slp), axis=-1)

            s_ce_list.append(ce)
            s_kl_list.append(kl)
            s_am_list.append(am)
            cursor += T

    s_ce = np.concatenate(s_ce_list)
    s_kl = np.concatenate(s_kl_list)
    s_am = np.concatenate(s_am_list)
    n = len(s_ce)
    t_ppl = float(np.exp(t_ce[:n].mean()))
    s_ppl = float(np.exp(s_ce.mean()))
    dt = time.monotonic() - t0
    print(
        f"[score_gguf] {args.model.name} (dense={args.dense or 'auto'}, n={n:,}, {dt:.1f}s)\n"
        f"  KL={s_kl.mean():.4f} | PPL={s_ppl:.3f} (teacher={t_ppl:.3f}, dPPL={s_ppl - t_ppl:+.3f}) | "
        f"Top1={100.0 * (s_am == t_am[:n]).mean():.1f}%",
        flush=True,
    )
    doms_n = t_doms[:n]
    for d in sorted(set(str(x) for x in doms_n)):
        m = doms_n == d
        print(
            f"  domain={d:10s} | KL={s_kl[m].mean():.4f} | PPL={np.exp(s_ce[m].mean()):6.3f} | "
            f"Top1={100.0 * (s_am[m] == t_am[:n][m]).mean():5.1f}%",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
