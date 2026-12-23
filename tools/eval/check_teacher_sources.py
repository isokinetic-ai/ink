"""Type-check trusted curriculum targets only. Never compile raw model responses."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tsc", default="tsc")
    args = parser.parse_args()
    counts = Counter()
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        for spec in args.root.glob("*/*_code_*/expected.json"):
            for name, source in json.loads(spec.read_text())["changes"].items():
                suffix = Path(name).suffix
                counts[suffix] += 1
                if suffix == ".py":
                    compile(source, name, "exec")
                else:
                    (out/(spec.parent.name+suffix)).write_text(source)
        if set(counts) != {".py", ".swift", ".go", ".ts", ".rs"}:
            raise ValueError(counts)
        subprocess.run([args.tsc, "--strict", "--noEmit", "--target", "es2022",
                        *sorted(out.glob("*.ts"))], check=True)
        # Unrelated exercises can declare the same type name.
        for family in sorted({p.name.split("_", 1)[1] for p in out.glob("*.swift")}):
            subprocess.run(["swiftc", "-typecheck", *sorted(out.glob("*_" + family))], check=True)
        subprocess.run(["go", "build", "-o", out/"catalog.a", *sorted(out.glob("*.go"))], check=True)
        lib = out/"lib.rs"
        lib.write_text("".join(f"pub mod {p.stem};\n" for p in sorted(out.glob("*.rs"))))
        subprocess.run(["rustc", "--crate-type=lib", "--emit=metadata", "--out-dir", out, lib], check=True)
    print(dict(counts))


if __name__ == "__main__":
    main()
