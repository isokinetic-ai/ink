"""Build a compact deterministic QAT archive from local Ink traces. No model inference."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import re
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
SEED = 719
WIDTH = 256
BUCKETS = ("terminal", "verified", "developer", "analysis")
DEVELOPER = {"swift", "swiftui", "swiftpm", "npm", "pip", "uv"}
# Prefixes are stratified too, for pilot and smoke.
QUOTAS = {"train": [(2,1,1,0), (16,8,5,3), (256,128,77,51)],
          "dev": [(1,1,0,0), (4,2,1,1), (32,16,10,6)]}


def policy():
    split = json.loads((HERE/"eval/glimmer_qat_split.json").read_text())
    trial = json.loads((HERE.parents[2]/"tools/eval/ultraterminal_trial.json").read_text())
    reserved = sum(split.values(), [])
    if len(set(reserved)) != len(reserved) or not set(reserved) <= set(trial["tasks"]):
        raise ValueError("Invalid task split")
    split["train"] = sorted(set(trial["tasks"])-set(reserved))
    return split, trial


def cleaned(trace):
    """Keep observable tool interactions only. Never execute recorded commands."""
    tools = json.loads(trace["tool_schema_json"])
    if [t["function"]["name"] for t in tools] != ["bash"]:
        raise ValueError("Unexpected tool schema")
    messages, pending = [], set()
    for item in trace["full_messages"]:
        role = item["role"]
        text = re.sub(r"\n*\[meter: ctx=[^\n]+\]\s*$", "", item.get("content") or "")
        m = dict(role=role,content=text)
        if role == "tool":
            cid = item["tool_call_id"]
            if cid not in pending or item["name"] != "bash":
                return None
            pending.remove(cid)
            m.update(tool_call_id=cid,name="bash")
        elif pending:
            return None
        if item.get("tool_calls"):
            m["tool_calls"] = []
            for c in item["tool_calls"]:
                fn = c["function"]
                args = json.loads(fn["arguments"]) if isinstance(fn["arguments"],str) else fn["arguments"]
                if (fn["name"] != "bash" or set(args) != {"command"} or
                        not isinstance(args["command"],str) or c["id"] in pending):
                    return None
                pending.add(c["id"])
                m["tool_calls"].append(dict(type="function",id=c["id"],
                    function=dict(name="bash",arguments=args)))
        messages.append(m)
    if pending or messages[-1]["role"] != "assistant" or not any(m["role"]=="tool" for m in messages):
        return None
    return messages, tools


def terminal_rows(root, split, tok, audit):
    seen = set()
    for line in (root/"results.jsonl").read_text().splitlines():
        r = json.loads(line)
        task = r["task_id"]
        # Check assignment before opening any trajectory.
        part = next((p for p in ("train","dev") if task in split[p]),None)
        if part is None:
            audit["reserved_or_excluded"] += 1
            continue
        if (r["error"] or not r["resolved"] or r["reward"] != 1 or
                r["harness_summary"].get("exit_reason") != "completed"):
            audit["unsuccessful_or_incomplete"] += 1
            continue
        path = root/f"rollout_{r['rollout']}"/"tasks"/task/"trace.json"
        trace = json.loads(path.read_text())
        if trace["task_id"] != task or trace["suite"] != "harbor":
            raise ValueError(path)
        pair = cleaned(trace)
        if not pair:
            audit["invalid_tool_sequence"] += 1
            continue
        messages, tools = pair
        enc = tok.apply_chat_template(messages,tools=tools,reasoning_effort="low",
            current_date="2026-12-25",tokenize=True,return_dict=True,
            return_assistant_tokens_mask=True,add_generation_prompt=False)
        ids, mask = np.asarray(enc["input_ids"],np.int32), np.asarray(enc["assistant_masks"],bool)
        key = hashlib.sha256(ids.tobytes()).digest()
        if key in seen:
            audit["duplicate_trace"] += 1
            continue
        seen.add(key)
        if len(ids)!=len(mask) or not mask.any():
            raise ValueError(f"Bad Glimmer render for {task}")
        bucket = "analysis" if task.startswith(("cuad-","fdesk-","cm-","ml-")) else "terminal"
        audit["eligible_"+part] += 1
        yield part,bucket,task,dict(task=task,rollout=r["rollout"],ids=ids,mask=mask)


def verified_rows(root, part, rng):
    with np.load(root/(part+".npz"), allow_pickle=False) as d:
        ids,mask,offsets,tasks,langs,families,domains = (d[k] for k in
            ("ids","mask","offsets","tasks","languages","families","domains"))
    for j in rng.sample(range(len(tasks)),len(tasks)):
        a,b = offsets[j:j+2]
        lang = str(langs[j])
        bucket = "developer" if lang in DEVELOPER else "verified"
        group = lang if bucket=="developer" else ("automation" if domains[j]=="auto" else lang)
        yield bucket,group,dict(task=str(tasks[j]),family=str(families[j]),rollout=-1,
                                ids=ids[a:b],mask=mask[a:b])


def sample(row, stage, rng, used):
    ids,mask = row["ids"],row["mask"]
    if len(ids)<WIDTH:
        return
    # Cycle through early, middle and late assistant spans, preserving local context.
    positions = np.flatnonzero(mask)
    positions = positions[positions>0]
    if not len(positions):
        return
    section = np.array_split(positions,3)[stage]
    for _ in range(24):
        t = int(rng.choice(section if len(section) else positions))
        start = rng.randint(max(0,t-WIDTH+1),min(t-1,len(ids)-WIDTH))
        if any(abs(start-previous)<WIDTH for previous in row.get("starts",())):
            continue
        x, m = ids[start:start+WIDTH],mask[start:start+WIDTH]
        key = hashlib.sha256(x.tobytes()).digest()
        if key not in used and m[1:].sum() >= 8:
            used.add(key)
            row.setdefault("starts",[]).append(start)
            return dict(ids=x,mask=m,task=row["task"],rollout=row["rollout"],start=start,
                        family=row.get("family",row["task"]),stage=stage)


def assemble(pools, part, rng, used):
    rows, counts, cursors = [], Counter(), Counter()
    keys = {b:sorted(pools[b]) for b in BUCKETS}
    for groups in keys.values():
        rng.shuffle(groups)
    for quota in QUOTAS[part]:
        batch = []
        for bucket, target in zip(BUCKETS,quota):
            groups = keys[bucket]
            if not groups:
                raise ValueError(f"No {bucket} candidates")
            attempts = 0
            while counts[bucket]<target:
                attempts += 1
                if attempts>10000:
                    raise ValueError(f"Insufficient {part} {bucket} windows")
                group = groups[cursors[bucket]%len(groups)]
                cursors[bucket]+=1
                pool = pools[bucket][group]
                k = cursors[bucket,group]
                cursors[bucket,group]+=1
                if bucket in ("developer","verified") and k>=len(pool):
                    continue
                row = pool[k%len(pool)]
                stage = (k//len(pool)+groups.index(group))%3 if row["rollout"]>=0 else rng.randrange(3)
                win = sample(row,stage,rng,used)
                if win:
                    counts[bucket]+=1
                    batch.append(dict(**win,source=bucket,group=group))
        rng.shuffle(batch)
        rows.extend(batch)
    return {key:np.asarray([row[key] for row in rows]) for key in rows[0]}


def write_zip(z, name, data):
    info=zipfile.ZipInfo(name)
    z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED)


def build(args):
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    split, trial = policy()
    tok = AutoTokenizer.from_pretrained(snapshot_download("meta-models/Muse-Glimmer-1.5-30B",
        revision=REVISION,local_files_only=True),local_files_only=True)
    rng = random.Random(SEED)
    pools = {p:defaultdict(lambda:defaultdict(list)) for p in ("train","dev")}
    audit, used = Counter(), set()
    for p,b,g,row in terminal_rows(args.run,split,tok,audit):
        pools[p][b][g].append(row)
    manifest = dict(version=1, revision=REVISION, seed=SEED, width=WIDTH,
                    dataset=trial["dataset"], dataset_revision=trial["revision"],
                    run=args.run.name, audit=audit, splits={})
    arrays = {}
    for p in pools:
        for b,g,row in verified_rows(args.verified,p,rng):
            pools[p][b][g].append(row)
        d = arrays[p] = assemble(pools[p],p,rng,used)
        real = d["rollout"]>=0
        tasks = sorted(set(d["task"][real].tolist()))
        if not set(tasks)<=set(split[p]):
            raise ValueError("Unexpected task assignment")
        manifest["splits"][p]=dict(windows=len(real),mix=Counter(d["source"].tolist()),
            ultra_tasks=tasks,ultra_traces=len(set(zip(d["task"][real],d["rollout"][real]))),
            verified_traces=len(set(d["task"][~real])),assistant_tokens=int(d["mask"][:,1:].sum()))
    for field in ("task","family"):
        if set(arrays["train"][field]) & set(arrays["dev"][field]):
            raise ValueError("Train/dev overlap in "+field)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.out.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w") as z:
        for p,d in arrays.items():
            f=io.BytesIO()
            np.savez(f,**d)
            write_zip(z,"data/"+p+".npz",f.getvalue())
        write_zip(z,"manifest.json",json.dumps(manifest,sort_keys=True,indent=2))
    tmp.replace(args.out)
    print(json.dumps(manifest,indent=2),flush=True)
    print(args.out, args.out.stat().st_size,hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("eval_runs/ultraterminal_trial/original"))
    parser.add_argument("--verified",type=Path,default=Path("training_data/verified_v3/glimmer"))
    parser.add_argument("--out",type=Path,default=Path("training_data/glimmer_qat_mixed_v1.zip"))
    build(parser.parse_args())
