#!/usr/bin/env python3
"""Build the full 128-expert TQ1_5 (1.625 bpw) Inkling-2-Mini GGUF and its trained S2 recheck .inkx sidecar.

Keeps every expert, unlike the pruned Neo-2GB builds, so it is meant to be streamed with INK_RAM_MB.
No recovery deltas are applied: the existing ones were trained for the pruned layout.
Needs an MLX Python (see export_neo_gguf.py), the MLX model, and models/Inkling-2-Mini-AD-IQ2_M.gguf.

    python tools/build_neo_full.py --top-k 4      # models/Inkling-2-Mini-Full-TQ15-k4.gguf{,.inkx}
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top-k", type=int, default=4, choices=[4, 6, 8])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tool", type=Path, default=ROOT / ".build/release/ink-tool")
    args = ap.parse_args()
    out = args.out or ROOT / f"models/Inkling-2-Mini-Full-TQ15-k{args.top_k}.gguf"
    weights = ROOT / "training_data/dense_2bit/recheck.s2w"
    if not weights.is_file():
        weights = ROOT / "models/Inkling-2-Mini-Full-TQ15-k4.recheck.s2w"
    if not weights.is_file():
        raise SystemExit("Missing recheck.s2w. See docs/NEO_FULL_MODEL.md before exporting.")
    if out.exists():
        raise SystemExit(f"{out} already exists")
    plan = {"name": f"full_128E_k{args.top_k}", "total_experts": 24 * 128, "top_k": args.top_k,
            "counts": [128] * 24, "keep_indices": [list(range(128)) for _ in range(24)]}
    with tempfile.TemporaryDirectory() as tmp:
        plan_path = Path(tmp) / "plan.json"
        plan_path.write_text(json.dumps(plan))
        subprocess.run([sys.executable, ROOT / "tools/export_neo_gguf.py", "--plan", plan_path,
                        "--lut", ROOT / "tools/luts/tq15_L9.npz", "--out", out], check=True)
    subprocess.run([args.tool, "pack", out, "--dense", "s2", "--dense-weights", weights], check=True)


if __name__ == "__main__":
    main()
