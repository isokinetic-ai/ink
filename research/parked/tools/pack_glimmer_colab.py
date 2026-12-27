"""Bundle frozen Glimmer TQ1.5 weights and verified v3 train/dev for Colab."""
import argparse
from pathlib import Path
import hashlib
import json
import zipfile


def pack(student, data, out):
    cfg = json.loads((student/"config.json").read_text())
    assert (cfg["layers"],cfg["heads"],cfg["ff"],cfg["codec"])==(52,16,4608,"tq15_L9")
    files = [student/"config.json"]+[student/f"layer_{i:02d}.safetensors" for i in range(52)]
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,"x") as z:
        for path in files:
            z.write(path,"student/"+path.name)
        for split in ("train","dev"):
            z.write(data/(split+".npz"),"data/"+split+".npz",compress_type=zipfile.ZIP_DEFLATED,compresslevel=4)
    with out.open("rb") as f:
        print(out,out.stat().st_size,hashlib.file_digest(f,"sha256").hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("student",type=Path)
    p.add_argument("--data",type=Path,default=Path("training_data/verified_v3/glimmer"))
    p.add_argument("--out",type=Path,default=Path("training_data/glimmer_a100.zip"))
    args = p.parse_args()
    pack(args.student,args.data,args.out)
