"""Exercise DFlash2 capture metadata validation without model weights or a GPU."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile


def string(value):
    return struct.pack("<Q", len(value)) + value


def fixture(layers, dtype):
    # A valid GGUF header with only the tensor used to identify DFlash2.
    # A compatible layout should reach the subsequent missing fc.weight check.
    data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 3 + int(layers is not None))
    data += string(b"general.architecture") + struct.pack("<I", 8) + string(b"dflash")
    data += string(b"dflash.block_size") + struct.pack("<II", 4, 8)
    data += string(b"dflash.block_count") + struct.pack("<II", 4, 5)
    if layers is not None:
        fmt = {4: "I", 5: "i", 6: "f", 10: "Q", 11: "q"}[dtype]
        data += string(b"dflash.target_layers") + struct.pack("<IIQ", 9, dtype, len(layers))
        data += struct.pack("<" + fmt * len(layers), *layers)
    data += string(b"selector_hidden.weight") + struct.pack("<IQIQ", 1, 1, 0, 0)
    return data + bytes(-len(data) % 32 + 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, default=Path(".build/release/ink-tool"))
    args = parser.parse_args()
    taps = [5, 23, 41, 48]
    cases = [(taps, t, "missing tensor fc.weight") for t in (4, 5, 10, 11)]
    cases.append((None, 5, "missing tensor fc.weight"))
    cases += [(taps[:-1], 5, "must contain four"), (taps, 6, "must contain four")]
    for i in range(4):
        shifted = taps.copy()
        shifted[i] -= 1
        cases.append((shifted, 5, f"dflash.target_layers[{i}]"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tiny.gguf"
        for layers, dtype, expected in cases:
            path.write_bytes(fixture(layers, dtype))
            result = subprocess.run([args.tool, "pack", path], text=True, capture_output=True)
            if result.returncode != 1 or expected not in result.stderr:
                raise SystemExit(f"Unexpected result for {layers}, type {dtype}: {result.stderr}")
    print(f"Passed {len(cases)} DFlash2 tap metadata checks.")


if __name__ == "__main__":
    main()
