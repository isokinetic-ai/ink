"""Build a checked extension shard without changing the existing shared corpus."""
import argparse
import random
from pathlib import Path
from verified import packages, swift
from verified.common import Case, js
from verified_merge import TRACKS


def build(track, out, variants):
    if track not in TRACKS or variants < 1:
        raise ValueError("Unknown track or nonpositive variant count")
    dest = out / (track+".jsonl")
    out.mkdir(exist_ok=True,parents=True)
    pairs = [(a,b) for a in range(8) for b in range(8)]
    random.Random("split-v1-"+track).shuffle(pairs)
    if track == "swiftfix":
        pairs = [(i,0) for i in range(8)]
    pending = []
    with dest.with_suffix(".partial").open("w") as f:
        for j,(a,b) in enumerate(pairs):
            split = "train" if j<54 else "dev" if j<59 else "test"
            if track == "swiftfix":
                split = "train" if a<6 else "dev" if a==6 else "test"
            native = track in ("swift","swiftui")
            for index in range(variants * (8 if native else 1)):
                case = Case(track,a,b,index//variants,index%variants,71,split)
                if track=="swiftfix":
                    row,spec = swift.repair(case)
                elif native:
                    row,spec,source = getattr(swift,track)(case)
                    pending.append(source)
                    if len(pending) == 32:
                        swift.verify(track,pending)
                        pending.clear()
                else:
                    row,spec = getattr(packages,track)(case)
                f.write(js([row,spec])+"\n")
            if j%16==15:
                print(track,j+1,"families",flush=True)
    if pending:
        swift.verify(track,pending)
    dest.with_suffix(".partial").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track", choices=TRACKS)
    p.add_argument("--out",type=Path,default=Path("training_data/verified_additions"))
    p.add_argument("--variants",type=int,default=2)
    args = p.parse_args()
    build(args.track,args.out,args.variants)
