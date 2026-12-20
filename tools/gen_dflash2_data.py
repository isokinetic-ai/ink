#!/usr/bin/env python3
"""
Generate diverse on-policy rollouts from a quantized Inkling-2-Mini target via `ink-server`,
tokenize them with `ink-tool tokenize`, and extract exact hidden-state taps with `ink-tool taps`.

Supports:
  - Single-turn (`{"prompt": ..., "domain": ...}`) and multi-turn (`{"messages": [...], "domain": ...}`) JSONL inputs
  - Exact Inkling-2 chat template matching `Sources/InkServerCore/server.c` (including `<|end_message|><|message_model|>` between thinking and text)
  - Incremental checkpointing & resume via `{out_dir}/rollouts.jsonl`
  - Emits `{out_dir}/val_meta.jsonl` alongside `val.tapsbin` for per-domain validation tracking
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import struct
import subprocess
import threading
import time
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# 64 built-in fallback prompts
PROMPTS = [
    "Write a Python implementation of a Trie (prefix tree) with insert, search, starts_with, and delete methods, including type hints.",
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq, returning both distances and reconstructed paths.",
    "Write a Python implementation of a Disjoint Set Union (Union-Find) with path compression and union by rank.",
    "Write a C ring buffer (circular queue) struct supporting push, pop, peek, and full/empty checks for fixed-size uint32_t elements.",
]


def build_chat_text(
    messages: list,
    reasoning: str,
    content: str,
    finish_reason: str = "",
    reasoning_effort: str = "0.9",
) -> str:
    """Exact Inkling-2 chat template matching Sources/InkServerCore/server.c."""
    parts = []
    effort_emitted = False
    for m in messages:
        role = m["role"]
        if not effort_emitted and role != "system":
            parts.append(
                f"<|message_system|><|content_text|>Thinking effort level: {reasoning_effort}<|end_message|>"
            )
            effort_emitted = True
        if role == "system":
            parts.append(f"<|message_system|><|content_text|>{m['content']}<|end_message|>")
        elif role == "user":
            parts.append(f"<|message_user|><|content_text|>{m['content']}<|end_message|>")
        elif role == "assistant":
            rc = m.get("reasoning_content") or ""
            txt = m.get("content") or ""
            if rc:
                parts.append(f"<|message_model|><|content_thinking|>{rc}<|end_message|>")
            if txt or not rc:
                parts.append(f"<|message_model|><|content_text|>{txt}<|end_message|>")
            parts.append("<|content_model_end_sampling|>")
    if not effort_emitted:
        parts.append(
            f"<|message_system|><|content_text|>Thinking effort level: {reasoning_effort}<|end_message|>"
        )

    # Generated assistant response (matching server.c on_token & render_chat)
    if reasoning and content:
        parts.append(
            f"<|message_model|><|content_thinking|>{reasoning}<|end_message|>"
            f"<|message_model|><|content_text|>{content}"
        )
    elif reasoning:
        parts.append(f"<|message_model|><|content_thinking|>{reasoning}")
    else:
        parts.append(f"<|message_model|><|content_text|>{content}")

    if finish_reason == "stop":
        parts.append("<|end_message|><|content_model_end_sampling|>")
    return "".join(parts)


def load_items(prompts_file: str | None) -> list[dict]:
    if not prompts_file:
        return [{"domain": "general", "messages": [{"role": "user", "content": p}], "prompt": p} for p in PROMPTS]
    items = []
    with open(prompts_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("{"):
                obj = json.loads(s)
                dom = str(obj.get("domain", "general"))
                if "messages" in obj:
                    msgs = obj["messages"]
                    prompt_preview = msgs[-1]["content"][:200]
                else:
                    msgs = [{"role": "user", "content": obj["prompt"]}]
                    prompt_preview = obj["prompt"][:200]
                items.append({
                    "domain": dom,
                    "messages": msgs,
                    "prompt": prompt_preview,
                    "split": obj.get("split"),
                    "max_tokens": obj.get("max_tokens"),
                })
            else:
                items.append({"domain": "general", "messages": [{"role": "user", "content": s}], "prompt": s[:200]})
    return items


def main():
    ap = argparse.ArgumentParser(description="Generate on-policy rollouts and INKT0001 taps for DFlash 2 fine-tuning")
    ap.add_argument("--model", required=True, help="Target quantized Inkling-2-Mini GGUF")
    ap.add_argument("--drafter", default=None, help="Optional DFlash 2 drafter GGUF to accelerate rollout generation")
    ap.add_argument("--out-dir", required=True, help="Directory for train.tapsbin and val.tapsbin")
    ap.add_argument("--prompts-file", default=None, help="Optional newline-delimited or JSONL ({prompt|messages, domain, split}) prompts file")
    ap.add_argument("--max-tokens", type=int, default=448)
    ap.add_argument("--val-count", type=int, default=60, help="Trailing prompts reserved for validation (if 'split' field absent)")
    ap.add_argument("--concurrency", type=int, default=4, help="Parallel ink-server slots")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--port", type=int, default=18999)
    ap.add_argument("--sample-frac", type=float, default=0.20, help="Fraction of train prompts sampled at T=0.6 (rest greedy T=0)")
    ap.add_argument("--skip-gen", action="store_true", help="Skip rollout generation and rebuild taps from existing rollouts.jsonl")
    ap.add_argument("--server", default=str(REPO_ROOT / ".build/release/ink-server"))
    ap.add_argument("--tool", default=str(REPO_ROOT / ".build/release/ink-tool"))
    args = ap.parse_args()

    items = load_items(args.prompts_file)
    os.makedirs(args.out_dir, exist_ok=True)
    rollouts_path = os.path.join(args.out_dir, "rollouts.jsonl")

    # Determine train/val indices (honor explicit "split" field if present, else last val_count)
    has_split = any(it.get("split") in ("train", "val") for it in items)
    if has_split:
        for it in items:
            if it.get("split") not in ("train", "val"):
                it["split"] = "train"
    else:
        n_train = max(1, len(items) - args.val_count)
        for i, it in enumerate(items):
            it["split"] = "train" if i < n_train else "val"

    # Load existing rollouts for seamless resume
    completed: dict[int, dict] = {}
    if os.path.isfile(rollouts_path):
        with open(rollouts_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                completed[int(rec["idx"])] = rec
        print(f"Resumed {len(completed)}/{len(items)} existing rollouts from {rollouts_path}", flush=True)

    todo = [i for i in range(len(items)) if i not in completed]

    if todo and not args.skip_gen:
        cmd = [
            args.server, args.model,
            "--port", str(args.port),
            "--ctx", str(args.ctx),
            "--slots", str(args.concurrency),
            "--checkpoints", str(args.concurrency),
        ]
        if args.drafter:
            cmd += ["--dflash", args.drafter]
        log_path = os.path.join(args.out_dir, "gen_server.log")
        log_f = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
        try:
            ready = False
            for _ in range(400):
                if proc.poll() is not None:
                    log_f.close()
                    raise RuntimeError(f"Server exited early; see {log_path}")
                try:
                    if urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=1).status == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.1)
            if not ready:
                raise RuntimeError(f"Server timed out waiting for readiness; see {log_path}")

            t0 = time.time()
            print(f"Generating {len(todo)} on-policy rollouts ({args.concurrency} concurrent slots, max_tokens={args.max_tokens})...", flush=True)
            sample_mod = max(1, int(round(1.0 / args.sample_frac))) if args.sample_frac > 0 else 0
            lock = threading.Lock()
            done_cnt = len(completed)
            tot_gen = 0

            def gen_one(idx: int):
                it = items[idx]
                is_val = (it["split"] == "val")
                temp = 0.0 if (is_val or sample_mod == 0 or (idx % sample_mod != sample_mod - 1)) else 0.6
                max_toks = int(it["max_tokens"]) if it.get("max_tokens") else args.max_tokens
                body = {
                    "model": "ink",
                    "messages": it["messages"],
                    "temperature": temp,
                    "top_p": 0.95,
                    "max_tokens": max_toks,
                    "seed": 1000 + idx,
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{args.port}/v1/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                r = json.loads(urllib.request.urlopen(req, timeout=600).read())
                ch = r["choices"][0]
                msg = ch["message"]
                finish = ch.get("finish_reason") or ""
                text = build_chat_text(
                    it["messages"],
                    msg.get("reasoning_content") or "",
                    msg.get("content") or "",
                    finish_reason=finish,
                )
                ntok = int(r.get("usage", {}).get("completion_tokens", 0))
                rec = {
                    "idx": idx,
                    "split": it["split"],
                    "domain": it["domain"],
                    "temp": temp,
                    "completion_tokens": ntok,
                    "finish_reason": finish,
                    "text": text,
                }
                return rec

            with open(rollouts_path, "a", encoding="utf-8") as rf:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                    for rec in ex.map(gen_one, todo):
                        with lock:
                            completed[rec["idx"]] = rec
                            rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            rf.flush()
                            done_cnt += 1
                            tot_gen += rec["completion_tokens"]
                            if done_cnt % 25 == 0 or done_cnt == len(items):
                                dt = max(time.time() - t0, 1e-3)
                                print(
                                    f"  {done_cnt}/{len(items)} done "
                                    f"(+{tot_gen} completion toks in {dt:.1f}s = {tot_gen / dt:.1f} tok/s)",
                                    flush=True,
                                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log_f.close()

    train_recs = [completed[i] for i in range(len(items)) if i in completed and completed[i]["split"] == "train"]
    val_recs = [completed[i] for i in range(len(items)) if i in completed and completed[i]["split"] == "val"]
    print(f"Preparing taps: {len(train_recs)} train seqs, {len(val_recs)} val seqs", flush=True)

    # Save val_meta.jsonl for per-domain val metrics in train_dflash2.py
    val_meta_path = os.path.join(args.out_dir, "val_meta.jsonl")
    with open(val_meta_path, "w", encoding="utf-8") as mf:
        for r in val_recs:
            mf.write(json.dumps({"idx": r["idx"], "domain": r["domain"], "completion_tokens": r["completion_tokens"]}) + "\n")

    for split, recs in [("val", val_recs), ("train", train_recs)]:
        if not recs:
            continue
        tbin = os.path.join(args.out_dir, f"{split}.txtbin")
        sbin = os.path.join(args.out_dir, f"{split}.seqbin")
        tapbin = os.path.join(args.out_dir, f"{split}.tapsbin")
        with open(tbin, "wb") as f:
            f.write(struct.pack("<I", len(recs)))
            for r in recs:
                b = r["text"].encode("utf-8")
                f.write(struct.pack("<I", len(b)) + b)
        subprocess.run([args.tool, "tokenize", args.model, "--in", tbin, "--out", sbin], check=True)
        # Verify no sequence exceeds ctx (truncate safely if any long prompt+completion did)
        max_len = args.ctx - 4
        trimmed = 0
        with open(sbin, "rb") as f:
            n_s = struct.unpack("<I", f.read(4))[0]
            seqs = []
            for _ in range(n_s):
                sl = struct.unpack("<I", f.read(4))[0]
                ids = struct.unpack(f"<{sl}i", f.read(sl * 4))
                if sl > max_len:
                    ids = ids[:max_len]
                    trimmed += 1
                seqs.append(ids)
        if trimmed:
            with open(sbin, "wb") as f:
                f.write(struct.pack("<I", len(seqs)))
                for ids in seqs:
                    f.write(struct.pack("<I", len(ids)))
                    f.write(struct.pack(f"<{len(ids)}i", *ids))
            print(f"  Trimmed {trimmed} sequences in {sbin} to {max_len} tokens", flush=True)
        subprocess.run([args.tool, "taps", args.model, "--in", sbin, "--out", tapbin, "--ctx", str(args.ctx)], check=True)
        print(f"Built {tapbin} ({os.path.getsize(tapbin) / (1024*1024):.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
