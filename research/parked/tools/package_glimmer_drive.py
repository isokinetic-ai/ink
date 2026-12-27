"""Package the finished QAT export on a CPU runtime without loading model weights."""
import json
import os
from pathlib import Path
import struct
import zipfile


def package(folder, parts=1):
    folder = Path(folder)
    cfg = json.loads((folder/"config.json").read_text())
    if (cfg["layers"],cfg["bits"],cfg["group"]) != (52,2,64):
        raise ValueError("Expected the full 52-layer g64 QAT run")
    if parts not in (1,4):
        raise ValueError("Choose 1 or 4 parts")
    layers = [folder/f"layer_{i:02d}.safetensors" for i in range(52)]
    extras = [folder/"config.json"] + [folder/n for n in ("metrics.json","scores.json")
                                      if (folder/n).is_file()]
    for i, path in enumerate(layers):
        with path.open("rb") as f:
            length, = struct.unpack("<Q",f.read(8))
            if not 0 < length < 2**20:
                raise ValueError(f"Bad header in {path}")
            header = json.loads(f.read(length))
            meta = header.pop("__metadata__")
            if (int(meta["layer"]) != i or json.loads(meta["settings"]) != cfg
                    or len(header) != 24 or max(v["data_offsets"][1] for v in header.values())
                    + 8 + length != path.stat().st_size):
                raise ValueError(f"Incomplete or mismatched layer {path}")
    print("Verified all 52 layer headers and file sizes.",flush=True)
    width = 52//parts
    for j in range(parts):
        files = layers[j*width:(j+1)*width] + (extras if j==0 else [])
        suffix = "" if parts==1 else f"-part{j+1}-of-4"
        out = folder.parent/(folder.name+suffix+".zip")
        tmp = out.with_suffix(".zip.partial")
        if out.exists():
            with zipfile.ZipFile(out) as z:
                if {f.filename:f.file_size for f in z.infolist()} != {p.name:p.stat().st_size for p in files}:
                    raise FileExistsError(f"Conflicting archive {out}")
            print("Already packaged",out,flush=True)
            continue
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
            for p in files:
                z.write(p,p.name)
                print("Packed",p.name,flush=True)
        os.replace(tmp,out)
        print("Ready",out,round(out.stat().st_size/2**30,2),"GiB",flush=True)
