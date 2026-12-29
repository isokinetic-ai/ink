"""Compare Neo hybrid prefill state against the original 512-token schedule.

Streamed models also take wide passes, so include lengths over 2,048 with leftovers."""
import argparse
import filecmp
import os
import re
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tool", type=Path, default=Path(".build/release/ink-tool"))
    parser.add_argument("--lengths", nargs="+", type=int, default=[600, 1024, 1601, 2048, 3500])
    parser.add_argument("--ram-mb", type=int, help="Stream experts under this INK_RAM_MB budget")
    parser.add_argument("--experts", choices=["auto", "ane", "gpu"], default="auto",
                        help="Send all expert work one way. Needed for the 1 and 1.25-bit formats, whose split between ANE "
                             "and GPU, which round differently, depends on the pass width.")
    args = parser.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith("INK_")}
    env["INK_ANE_LOG"] = "1"
    # GPU passes pick an expert's kernel by how many of the pass's tokens use it, so a different split of the prompt
    # rounds differently. Use one kernel here, to compare the rest bit for bit.
    env["INK_PF_FEW"] = "0"
    if args.experts != "auto":
        env["INK_ANE_MOE"], env["INK_ANE_MOE_MIN"] = ("128", "1") if args.experts == "ane" else ("0", "1")
    if args.ram_mb:
        env["INK_RAM_MB"] = str(args.ram_mb)
        # Streamed models otherwise keep passes under 1024 tokens, like the reference's, on the GPU.
        env["INK_ANE_MIN_L"] = "64"
    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "reference.kv"
        actual = Path(tmp) / "default.kv"
        for n in args.lengths:
            if n < 320:
                parser.error("each length must be long enough for the 1,024-token graph by default")
            cmd = [args.tool, "bench", args.model, "--fill", str(n), "--n", "1"]
            if n == 1024:
                cmd.extend(["--in", "README.md"])
            for path, width in [(reference, 512), (actual, 1024)]:
                run_env = env.copy()
                if path == reference:
                    run_env["INK_PF_CHUNK"] = "512"
                result = subprocess.run(cmd + ["--save-cache", path], env=run_env,
                                        stderr=subprocess.PIPE, text=True)
                print(result.stderr, end="", flush=True)
                result.check_returncode()
                for graph, size in [("dense", width), ("fused MoE", width // 4)][:1 if args.experts == "gpu" else 2]:
                    if not re.search(rf"ANE (static W8 )?{graph} prefill ready \((W8A16, )?N={size},", result.stderr):
                        raise SystemExit(f"missing {graph} ANE graph for {width} tokens. "
                                         "The engine only uses the ANE by itself on an A18 Pro, so run this on the Neo.")
                if path == actual and args.experts != "gpu":
                    batches = re.findall(r"batches 64/128/256: (\d+)/(\d+)/(\d+)", result.stderr)
                    # Short prompts rarely route 256 tokens to one expert.
                    if n >= 600 and not any(all(int(count) for count in batch) for batch in batches):
                        raise SystemExit("adaptive prefill did not exercise all three ANE widths")
            if not filecmp.cmp(reference, actual, shallow=False):
                raise SystemExit(f"cache mismatch at {n} tokens")
            print(f"{n} tokens: identical session caches", flush=True)


if __name__ == "__main__":
    main()
