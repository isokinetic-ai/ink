"""Compare Neo hybrid prefill state against the original 512-token schedule."""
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
    parser.add_argument("--lengths", nargs="+", type=int, default=[1024, 1601, 2048])
    args = parser.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith("INK_")}
    env["INK_ANE_LOG"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "reference.kv"
        actual = Path(tmp) / "default.kv"
        for n in args.lengths:
            if n < 1024:
                parser.error("each length must exercise at least one paired pass")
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
                for graph, size in [("dense", width), ("fused MoE", width // 4)]:
                    if f"ANE {graph} prefill ready (W8A16, N={size}," not in result.stderr:
                        raise SystemExit(f"missing {graph} ANE graph for {width} tokens")
                if path == actual:
                    batches = re.findall(r"batches 64/128/256: (\d+)/(\d+)/(\d+)", result.stderr)
                    if not any(all(int(count) for count in batch) for batch in batches):
                        raise SystemExit("adaptive prefill did not exercise all three ANE widths")
            if not filecmp.cmp(reference, actual, shallow=False):
                raise SystemExit(f"cache mismatch at {n} tokens")
            print(f"{n} tokens: identical session caches", flush=True)


if __name__ == "__main__":
    main()
