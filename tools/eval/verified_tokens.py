"""Render shared verified traces locally, one model and split at a time."""
from array import array
import argparse
import json
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from train_mlx_lora import default_mlx_model_dir, encode_ink_trajectory, resolve_special_ids
from verified.common import require


def renderer(model):
    if model == "inkling":
        tok = AutoTokenizer.from_pretrained(default_mlx_model_dir(), local_files_only=True)
        sp = resolve_special_ids(tok)
        require(len(set(sp.values())) == len(sp), "bad Inkling special tokens")
        return lambda r: encode_ink_trajectory(tok, sp, r["messages"], r["tools"], "low")
    path = snapshot_download("meta-models/Muse-Glimmer-1.5-30B", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def render(row):
        enc = tok.apply_chat_template(row["messages"], tools=row["tools"], reasoning_effort="low",
            tokenize=True, return_dict=True, return_assistant_tokens_mask=True, add_generation_prompt=False)
        return enc["input_ids"], enc["assistant_masks"]
    return render


def encode(root, model):
    render = renderer(model)
    dest = root / model
    dest.mkdir(exist_ok=True)
    stats = {}
    manifest = json.loads((root/"manifest.json").read_text())
    for split in ("train","dev","test"):
        ids, mask, offsets = array("i"), bytearray(), [0]
        meta = dict(tasks=[], families=[], languages=[], domains=[], teachers=[])
        with (root/(split+".jsonl")).open() as stream:
            for line in stream:
                r = json.loads(line)
                tokens, target = render(r)
                require(r["split"] == split and len(tokens)==len(target) and
                        0 < sum(target) < len(tokens) and not target[0] and set(target) <= {0,1}, r["task_id"])
                ids.extend(tokens)
                mask.extend(target)
                offsets.append(len(ids))
                for key, field in zip(meta, ("task_id", "family", "language", "domain", "teacher")):
                    meta[key].append(r[field])
                if len(offsets)%3000 == 0:
                    print(model,split,len(offsets)-1,flush=True)
        require(len(offsets)-1 == manifest["splits"][split]["traces"], "count mismatch")
        arrays = dict(offsets=np.array(offsets,dtype=np.int64), **meta)
        values = np.frombuffer(ids,dtype=np.int32)
        loss = np.frombuffer(mask,dtype=np.uint8)
        if model == "glimmer":
            arrays.update(ids=values, mask=loss.view(bool))
        else:
            arrays.update(tokens=values, loss_mask=loss)
        np.savez(dest/(split+".npz"), **arrays)
        lengths = np.diff(offsets)
        stats[split] = dict(traces=len(lengths), tokens=len(ids), assistant_tokens=int(loss.sum()),
                            max_length=int(max(lengths)), over_4096=int((lengths>4096).sum()))
        print(model,split,stats[split],flush=True)
    (dest/"stats.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--model",choices=("glimmer","inkling","both"),default="inkling")
    args = p.parse_args()
    for model in (("glimmer","inkling") if args.model=="both" else (args.model,)):
        encode(args.root,model)
