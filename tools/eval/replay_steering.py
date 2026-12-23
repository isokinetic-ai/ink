"""Greedy rollouts from the interrupted thought. Never execute generated calls."""
import json


def rollout(engine, tok, sp, last, vector, width=1, budget=192, trigger="prefix"):
    generated = []
    thinking = trigger == "prefix"
    start = 0 if thinking else None
    applied = 0
    for i in range(budget):
        if last == sp["think"]:
            thinking = True
        if last == sp["end"]:
            thinking = False
        if thinking and start is None and (trigger == "early" or
                tok.decode(generated[-4:]).lower().endswith("let me")):
            start = i
        if thinking and start is not None and i - start < width and vector is not None:
            applied += 1
            engine.hook(-2)[:] = vector
        else:
            engine.hook()
        x = engine.step(last, restore=i == 0)
        last = int(x.argmax())
        generated.append(last)
        if last == sp["end"]:
            if sp["tooljson"] in generated:
                break
        if last == sp["eos"]:
            break
    tool, args = None, None
    if sp["tooljson"] in generated:
        k = generated.index(sp["tooljson"])
        header = max((i for i in range(k) if generated[i] == sp["model"]), default=-1)
        tool = tok.decode(generated[header+1:k])
        if generated[-1] == sp["end"]:
            try:
                args = json.loads(tok.decode(generated[k+1:-1]))
            except ValueError:
                pass
    return dict(applied=applied, trigger_step=start, tool=tool, call=args, tokens=len(generated), completion=tok.decode(generated))


def main():
    import numpy as np
    from steer_reasoning import setup, Engine
    args, tok, sp, records = setup()
    engine = Engine()
    full = np.load(args.out/"direction.npy")
    sparse = np.load(args.out/"sparse.npy")
    arms = [("baseline", None, 0), ("sparse", sparse*3, 1), ("pulse", full*2, 1), ("sustain", full, 5)]
    try:
        with (args.out/"rollouts.jsonl").open("w") as f:
            for task, label, ids, stem in sorted(records, key=lambda row: row[1] != "repeat"):
                if label != "repeat" and task not in ("code_defaults", "code_version", "code_port"):
                    continue
                tokens = ids + tok.encode(stem, add_special_tokens=False)
                engine.prefix(tokens[:-1])
                for arm, vec, width in arms:
                    result = rollout(engine, tok, sp, tokens[-1], vec, width)
                    print(task, label, arm, result["tool"], result["tokens"], flush=True)
                    f.write(json.dumps(dict(task=task, label=label, arm=arm, **result))+"\n")
                    f.flush()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
