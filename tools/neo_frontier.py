"""Native paired greedy screen on real development prompts. Run from repo root."""
import argparse
import hashlib
import itertools
import json
import os
import random
import re
import shlex
import subprocess

import numpy as np

MODEL = "models/Inkling-2-Mini-Full-TQ15-k4.gguf"
PACK = "4601798e61cfc8b6333f6d74914ecb3c1ae521267695682f1f472f6912202d49"


def run(host, tool, tokens, count, mb, early, stall, suffix, policy, chunk=0):
    env = {k: v for k, v in os.environ.items() if not k.startswith("INK_")}
    env.update(INK_NO_PROFILE="1", INK_RAM_MB=str(mb), INK_EARLY_READS=str(early),
               INK_STALL_BUDGET=str(stall), INK_CACHE_POLICY=policy)
    if chunk:
        env["INK_PF_CHUNK"] = str(chunk)
    model = [MODEL, "--dense", "s2"] if mb else ["models/Inkling-2-Mini-AD-Q4_K.gguf"]
    cmd = ["/usr/bin/time", "-l", tool, "generate", *model,
           "--tokens", ",".join(map(str, tokens)), "--n", str(count)]
    if suffix:
        cmd.append("--suffix")
    if host:
        settings = [f"{k}={v}" for k, v in env.items() if k.startswith("INK_")]
        cmd = ["ssh", "-o", "BatchMode=yes", host, "cd ~/Sources/ink || exit 1; "
               "if pgrep -x ink-tool >/dev/null; then echo 'Neo busy' >&2; exit 75; fi; " +
               shlex.join(["env", "-i", "PATH=/usr/bin:/bin", *settings, *cmd])]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode or (mb and "dense=s2" not in p.stderr):
        raise RuntimeError(p.stderr)
    def number(pattern):
        return float(re.search(pattern, p.stderr)[1])
    return dict(mb=mb, early=early, stall=stall, suffix=suffix, policy=policy, chunk=chunk,
                peak_bytes=int(number(r"(\d+) +peak memory footprint")),
                prefill_s=number(r"wall phases: prefill ([\d.]+)"),
                decode_s=number(r"wall phases: .*decode ([\d.]+)"),
                wall=number(r"wall ([\d.]+)s"), read_mb=number(r"SSD read ([\d.]+)") if mb else None,
                output=list(map(int, p.stdout.strip().split(","))), log=p.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host")
    ap.add_argument("--compact", action="store_true", help="Only compare plain and suffix decode under the compact limit")
    ap.add_argument("--paired", action="store_true", help="Compare automatic scheduling with fixed 512-token passes locally")
    ap.add_argument("--min-prefix", type=int, default=0)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--shortlist", action="store_true")
    ap.add_argument("--tool", default=".build/release/ink-tool")
    ap.add_argument("--data", default="eval_runs/carve_lab/agent.npz")
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--mb", nargs="+", type=int, default=[1408])
    args = ap.parse_args()
    if args.host and (args.reference or args.paired):
        ap.error("Q4 reference and M5 scheduling checks run locally")
    if args.host:
        digest = subprocess.check_output(["ssh", "-o", "BatchMode=yes", args.host,
            "cd ~/Sources/ink && shasum -a 256 " + MODEL + ".inkx"], text=True).split()[0]
    else:
        with open(MODEL + ".inkx", "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != PACK:
        raise SystemExit("Unexpected Neo pack. Verify the new revision before benchmarking.")
    if args.sessions <= 0 or args.count <= 1 or min(args.mb) <= 0:
        ap.error("Need positive sessions and budgets, and at least two generated tokens")
    d = np.load(args.data)
    rng = random.Random(41455)
    for index, i in enumerate(np.flatnonzero(d["split"] == "tune")[:args.sessions]):
        a, b = d["offsets"][i:i+2]
        starts = np.flatnonzero(np.diff(d["mask"][a:b].astype(int), prepend=0) == 1)
        starts = starts[starts >= args.min_prefix]
        if not len(starts):
            continue
        prompt = d["tokens"][a:a + starts[0]]
        if args.paired:
            for mb in args.mb:
                for chunk in ([512, 0] if index % 2 == 0 else [0, 512]):
                    row = run(None, args.tool, prompt, args.count, mb, 1, 0, 1, "stock", chunk)
                    print(json.dumps(dict(session=int(i), prompt=len(prompt), **row)), flush=True)
            continue
        configs = list(itertools.product(args.mb, [0, 1], [0, .1], [0, 1], ["stock", "blend32"]))
        if args.shortlist:
            configs = [(mb, e, s, d, policy) for mb in args.mb for e, s, d, policy in [
                (1, 0, 0, "stock"), (1, 0, 1, "stock"), (0, .1, 1, "stock"),
                (1, .1, 1, "stock"), (1, .1, 1, "blend32")]]
        if args.reference:
            configs = [(0, 0, 0, 0, "stock"), *[(mb, 1, 0, 1, "stock") for mb in args.mb]]
        rng.shuffle(configs)
        if args.compact:
            configs = [(mb, 1, 0, suffix, "stock") for mb in args.mb for suffix in (index % 2, 1 - index % 2)]
        else:
            configs.insert(0, (3584, 1, 0, 0, "stock"))
        for config in configs:
            row = run(args.host, args.tool, prompt, args.count, *config)
            print(json.dumps(dict(session=int(i), prompt=len(prompt), **row)), flush=True)


if __name__ == "__main__":
    main()
