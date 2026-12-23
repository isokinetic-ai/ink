"""Start at a recorded turn boundary and trigger only inside newly generated reasoning."""
import json
import numpy as np
from replay_steering import rollout
from steer_reasoning import setup, Engine
from probe_read_loops import cases
from train_mlx_lora import encode_ink_trajectory
from export_training import trace_tools


def main():
    args, tok, sp, _ = setup()
    full = np.load(args.out/"direction.npy")
    arms = [("baseline", None, 0, "phrase"), ("phrase", full, 5, "phrase"),
            ("strong", full*2, 5, "phrase"), ("early", full, 5, "early")]
    engine = Engine()
    try:
        with (args.out/"live.jsonl").open("w") as f:
            for index, trace in enumerate(map(json.loads, args.traces.read_text().splitlines())):
                task = trace["task_id"]
                for label, hist, turn in cases(trace):
                    if label != "repeat" and (index >= 6 or task not in ("code_defaults", "code_version", "code_port")):
                        continue
                    ids = encode_ink_trajectory(tok, sp, hist, trace_tools(trace), "low")[0]
                    engine.prefix(ids[:-1])
                    for arm, vec, width, trigger in arms:
                        result = rollout(engine, tok, sp, ids[-1], vec, width, 256, trigger)
                        print(task, label, arm, result["applied"], result["tool"], flush=True)
                        f.write(json.dumps(dict(task=task, index=index, label=label, arm=arm, **result))+"\n")
                        f.flush()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
