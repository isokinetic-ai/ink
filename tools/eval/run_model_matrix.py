"""Run one server at a time for a like-for-like Inkling model comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import urllib.request

TARGETS = {
    "q4": "AD-Q4_K",
    "iq2": "AD-IQ2_M",
    "neo8": "Neo-2GB",
    "neo4": "Neo-2GB-k4",
}


def run(root, key):
    target = Path(f"models/Inkling-2-Mini-{TARGETS[key]}.gguf")
    out = root / key
    if out.exists():
        raise FileExistsError(out)
    args = [".build/release/ink-server", str(target), "--port", "18972", "--ctx", "16384",
            "--slots", "4", "--suffix"]
    if key in ("iq2", "q4"):
        args += ["--dense", "off"]
    root.mkdir(exist_ok=True, parents=True)
    print(key, args, flush=True)
    with (root / f"{key}.log").open("w") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server failed, see {log.name}")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:18972/health", timeout=1):
                        if proc.poll() is None and "listening on" in Path(log.name).read_text():
                            break
                except OSError:
                    pass
                time.sleep(.1)
            else:
                raise TimeoutError("Server startup")
            (root / f"{key}.json").write_text(json.dumps(dict(command=args, size=target.stat().st_size), indent=2))
            subprocess.run(["bash", "tools/eval/run_model_baseline.sh", str(out)], check=True)
        finally:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("targets", nargs="+", choices=list(TARGETS))
    opts = parser.parse_args()
    for target in opts.targets:
        run(opts.root, target)
