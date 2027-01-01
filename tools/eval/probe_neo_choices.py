"""Replay native coding decisions against the actual Neo GGUF, with optional LoRA."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
from contextlib import contextmanager
import tempfile

from probe_read_loops import cases
from export_training import trace_tools
from train_mlx_lora import default_mlx_model_dir, encode_ink_trajectory, resolve_special_ids


@contextmanager
def edited_model(source, layer, scale):
    """Clone only the Q3 sidecar. The GGUF remains read-only."""
    import numpy as np
    if not 0 <= layer < 24 or not 0 < scale < 2:
        raise ValueError("Invalid layer or scale")
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / source.name
        model.symlink_to(source.resolve())
        clone = Path(str(model) + ".inkx")
        subprocess.run(["cp", "-c", str(source) + ".inkx", clone], check=True)
        # Inkx2Header inside INKX0003/4, dense slot 6 is attn_output.
        with clone.open("r+b") as f:
            header = f.read(24 + 24 * 23 * 8 + 8)
            if (header[:8] not in (b"INKX0003", b"INKX0004") or struct.unpack_from("<I", header, len(header)-8)[0] != 3
                    or struct.unpack_from("<Q", header, 8)[0] != source.stat().st_size):
                raise ValueError("Expected Neo Q3 sidecar")
            offset, size = [struct.unpack_from("<Q", header, 24 + 8*(24*n + 9*layer + 6))[0]
                            for n in (5, 14)]
            if not size or size % 512 or offset < len(header) or offset + size > clone.stat().st_size:
                raise ValueError("Invalid projection extent")
            f.seek(offset)
            tiles = np.fromfile(f, dtype="<f2", count=size//2).reshape(-1, 256)
            # q3_step4_h begins with 32 scales and 32 offsets. Preserve packed bits.
            tiles[:, :64] *= scale
            f.seek(offset)
            tiles.tofile(f)
        yield model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/Inkling-2-Mini-Neo-2GB.gguf"))
    p.add_argument("--lora", type=Path)
    p.add_argument("--edit-layer", type=int)
    p.add_argument("--scale", type=float, default=0.9)
    args = p.parse_args()
    if args.edit_layer is not None:
        with edited_model(args.model, args.edit_layer, args.scale) as model:
            run(args, model)
    else:
        run(args, args.model)


def run(args, model):
    import numpy as np
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(default_mlx_model_dir()), local_files_only=True)
    sp = resolve_special_ids(tokenizer)
    read, edit = [tokenizer.encode(name, add_special_tokens=False)[0] for name in ("read_file", "edit_file")]
    if read == edit:
        raise ValueError("Indistinguishable initial tokens")

    def margin(prefix, adapter):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "last.f32"
            cmd = [".build/release/ink-tool", "eval", model, "--last-only", "--tokens",
                   ",".join(map(str, prefix)), "--dump", out]
            if adapter:
                cmd.extend(["--lora", adapter])
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            logits = np.fromfile(out, dtype="<f4")
            return float(logits[read] - logits[edit])

    rows = []
    for trace in map(json.loads, args.traces.read_text().splitlines()):
        if not trace["task_id"].startswith("code_"):
            continue
        for label, history, turn in cases(trace):
            def encode(messages):
                return encode_ink_trajectory(tokenizer, sp, messages, trace_tools(trace), "low")[0]
            before = encode(history)
            ids = encode(history + [turn])
            end = ids.index(sp["tooljson"], len(before))
            start = max(i for i in range(end) if ids[i] == sp["model"])
            if ids[start+1] != read:
                raise ValueError("Unexpected tool prefix")
            row = dict(task=trace["task_id"], label=label)
            for key, prefix in (("before", before + [sp["model"]]), ("after", ids[:start+1])):
                row[key] = margin(prefix, None)
                if args.lora:
                    row[key + "_lora"] = margin(prefix, args.lora)
            print(row, flush=True)
            rows.append(row)
    args.output.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
