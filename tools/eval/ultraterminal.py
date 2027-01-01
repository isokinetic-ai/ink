#!/usr/bin/env python3
"""Fetch UltraTerminal tasks (huggingface.co/datasets/harness-hub/UltraTerminal) for `run_eval.py --suite harbor`.

  python3.11 tools/eval/ultraterminal.py OUT_DIR                         the 50-task trial (ultraterminal_trial.json)
  python3.11 tools/eval/ultraterminal.py OUT_DIR --ids A,B [--revision SHA]

Writes OUT_DIR/<task>/ and OUT_DIR/images.json. The tasks name copies of their images on cr.hf.co, which Apple's
`container` refuses to log in to, so images.json maps each to the original image in the task's source record. A mapping is
written only when both have the same config and layer digests.

Tasks keep their own licences (`source_license`); leave OUT_DIR out of git. Tasks marked not for training are refused.
Next: check that they grade correctly here with `python3.11 -m suites.harbor OUT_DIR` from tools/eval.
"""
import argparse, concurrent.futures, json, pathlib, re, shutil, sys, tomllib, urllib.error, urllib.parse, urllib.request

HUB, REPO = "https://huggingface.co", "harness-hub/UltraTerminal"
ACCEPT = ", ".join("application/vnd." + x for x in ("oci.image.index.v1+json", "docker.distribution.manifest.list.v2+json",
                                                   "oci.image.manifest.v1+json", "docker.distribution.manifest.v2+json"))


def get(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60) as r:
        return r.read()


def split_image(ref):
    """'host/repo[:tag][@digest]' -> (registry API host, repository, tag or digest, full name)."""
    name, _, digest = ref.partition("@")
    first, _, rest = name.partition("/")
    host, path = (first, rest) if rest and ("." in first or ":" in first) else ("docker.io", name)
    path, _, tag = path.partition(":")
    if host == "docker.io" and "/" not in path:
        path = "library/" + path
    return ("registry-1.docker.io" if host == "docker.io" else host), path, digest or tag or "latest", f"{host}/{path}" + (f"@{digest}" if digest else f":{tag or 'latest'}")


def manifest(host, path, ref):
    h = {"Accept": ACCEPT}
    for _ in range(2):
        try:
            return json.loads(get(f"https://{host}/v2/{path}/manifests/{ref}", h))
        except urllib.error.HTTPError as e:
            if e.code != 401 or "Authorization" in h:
                raise
            m = dict(re.findall(r'(\w+)="([^"]*)"', e.headers["WWW-Authenticate"]))
            t = json.loads(get(m["realm"] + "?" + urllib.parse.urlencode({"service": m.get("service", ""), "scope": f"repository:{path}:pull"})))
            h["Authorization"] = "Bearer " + (t.get("token") or t["access_token"])   # anonymous pull token


def content(ref):
    host, path, tag, _ = split_image(ref)
    m = manifest(host, path, tag)
    if "manifests" in m:
        m = manifest(host, path, next(x["digest"] for x in m["manifests"] if x["platform"]["os"] == "linux" and x["platform"]["architecture"] == "amd64"))
    return m["config"]["digest"], [x["digest"] for x in m["layers"]]


def fetch(row, out, revision):
    rev, base = row["task_revision"] or revision, row["task_path"]
    dest = out / row["task_id"]
    if not (dest / "task.toml").exists():
        tmp = out / f".{row['task_id']}.part"
        shutil.rmtree(tmp, ignore_errors=True)
        for f in json.loads(get(f"{HUB}/api/datasets/{row['task_repo']}/tree/{rev}/{urllib.parse.quote(base)}?recursive=true")):
            if f["type"] == "file":
                p = (tmp / pathlib.PurePosixPath(f["path"]).relative_to(base)).resolve()
                if tmp.resolve() not in p.parents:
                    raise ValueError(f"unexpected path {f['path']}")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(get(f"{HUB}/datasets/{row['task_repo']}/resolve/{rev}/{urllib.parse.quote(f['path'])}"))
        tmp.rename(dest)
    return row["task_id"], tomllib.loads((dest / "task.toml").read_text())["environment"].get("docker_image")


def get_tasks(rows, out, revision):
    """Fetch these tasks and add their images to OUT/images.json."""
    out.mkdir(parents=True, exist_ok=True)
    f = out / "images.json"
    m = json.loads(f.read_text()) if f.exists() else {}
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        have = list(ex.map(lambda r: fetch(r, out, revision), rows))
        want = {image: json.loads(r["source_record_json"])["docker_image"] for r, (_, image) in zip(rows, have)
                if image and image.startswith("cr.hf.co/") and image not in m}

        def same(kv):
            return content(kv[0]) == content(kv[1])
        good = dict(zip(want, ex.map(same, want.items())))
    m.update({k: split_image(v)[3] for k, v in want.items() if good[k]})
    f.write_text(json.dumps(m, indent=1) + "\n")
    for k, ok in good.items():
        if not ok:
            print(f"warning: {k} differs from {want[k]}; its tasks cannot run here")
    print(f"{len(have)} tasks in {out}, {sum(good.values())} of {len(good)} new images matched to their originals", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=pathlib.Path); p.add_argument("--ids"); p.add_argument("--revision"); a = p.parse_args()
    trial = json.loads((pathlib.Path(__file__).parent / "ultraterminal_trial.json").read_text())
    ids, rev = a.ids.split(",") if a.ids else trial["tasks"], a.revision or trial["revision"]
    rows = {r["task_id"]: r for r in map(json.loads, get(f"{HUB}/datasets/{REPO}/resolve/{rev}/data/tasks.jsonl").splitlines())}
    for t in ids:
        if t not in rows:
            sys.exit(f"{t}: not in the dataset")
        if rows[t]["training_admissible"] is False:
            sys.exit(f"{t}: marked not for training ({rows[t]['usage']})")
    get_tasks([rows[t] for t in ids], a.out, rev)

if __name__ == "__main__":
    main()
