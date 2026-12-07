#!/usr/bin/env python3
"""
Generate diverse on-policy rollouts from a quantized Inkling-2-Mini target via `ink-server`,
tokenize them with `ink-tool tokenize`, and extract exact hidden-state taps with `ink-tool taps`.
All prompts are strictly disjoint from the 7-workload evaluation benchmark suite.
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import struct
import subprocess
import time
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# 64 diverse prompts across coding, systems, math, JSON/structured output, prose, and refactoring
# (strictly disjoint from the 7 benchmark workloads!)
PROMPTS = [
    # --- Coding / Algorithms (Python, C, Rust, Swift, TS) ---
    "Write a Python implementation of a Trie (prefix tree) with insert, search, starts_with, and delete methods, including type hints.",
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq, returning both distances and reconstructed paths.",
    "Write a Python LRU cache using collections.OrderedDict with O(1) get, put, and peek operations plus docstrings.",
    "Write a Python implementation of a Disjoint Set Union (Union-Find) with path compression and union by rank.",
    "Write a Python async rate limiter using asyncio.Lock and a sliding window log of timestamps.",
    "Write a C function to parse an IPv4 CIDR string like '192.168.1.0/24' into network address and netmask without regex.",
    "Write a C ring buffer (circular queue) struct supporting push, pop, peek, and full/empty checks for fixed-size uint32_t elements.",
    "Write a Rust function to merge overlapping intervals represented as Vec<(i64, i64)> with unit tests.",
    "Write a Swift generic MinHeap struct conforming to Sequence with push, pop, and peek methods.",
    "Write a TypeScript function implementing deep clone for plain objects, arrays, Dates, Maps, and Sets with cycle detection.",
    "Write a Python implementation of A* pathfinding on a 2D grid with obstacles and Manhattan heuristic.",
    "Write a Python expression evaluator for arithmetic strings supporting +, -, *, /, parentheses, and unary minus using shunting-yard.",
    "Write a Python bloom filter using bytearray and double hashing with configurable false positive rate.",
    "Write a Python topological sort using Kahn's algorithm that detects cycles and raises ValueError.",
    "Write a Python implementation of consistent hashing with virtual nodes using bisect.",
    "Write a Python generator that streams CSV rows from a file-like object handling quoted commas and escaped quotes.",
    "Write a C function implementing binary search lower_bound and upper_bound on a sorted int64_t array.",
    "Write a Python implementation of a segment tree supporting point updates and range sum queries in O(log n).",
    "Write a Python context manager that captures stdout and measures elapsed wall time and peak tracemalloc memory.",
    "Write a Python SQL query builder class supporting select, where, order_by, limit, and parameterized placeholders.",
    # --- Math / Logic / Quantitative ---
    "Solve step by step: A cylindrical water tank has radius 3 meters and height 8 meters. Water flows in at 0.5 cubic meters per minute while leaking at 0.1 cubic meters per minute. How many minutes does it take to fill the tank to 75% capacity?",
    "Solve step by step: Find the sum of all integers between 1 and 500 that are divisible by 3 or 5, but not by 15.",
    "Solve step by step: A bag contains 5 red, 4 blue, and 3 green marbles. Three marbles are drawn without replacement. What is the probability of drawing at least two red marbles?",
    "Solve step by step: Derive the closed-form solution for the recurrence a_n = 3*a_{n-1} - 2*a_{n-2} with a_0 = 2 and a_1 = 5.",
    "Solve step by step: Two cyclists start 120 km apart and ride toward each other at 18 km/h and 22 km/h. A bee starts with the first cyclist and flies back and forth at 45 km/h until they meet. How far does the bee fly?",
    "Solve step by step: Find all real values of x satisfying log_2(x - 1) + log_2(x + 3) = 5.",
    "Solve step by step: A factory has two machines. Machine A produces 60% of items with a 2% defect rate; Machine B produces 40% with a 5% defect rate. Given an item is defective, what is the probability it came from Machine B?",
    "Solve step by step: Compute the eigenvalues and eigenvectors of the 2x2 matrix [[4, 2], [1, 3]].",
    "Solve step by step: How many distinct ways can you arrange the letters of the word 'STATISTICS'?",
    "Solve step by step: A loan of $20,000 is compounded monthly at 6% annual interest. What is the exact monthly payment to pay it off in 36 months? Write out the formula and approximate numerical value.",
    # --- Structured JSON / Config / Schemas ---
    "Output a valid JSON object for an e-commerce order invoice with fields: order_id, created_at, customer (id, name, email), items (array of 4 objects with sku, title, qty, unit_price_cents), subtotal_cents, tax_cents, total_cents. Output JSON only.",
    "Output a valid JSON schema (Draft 2020-12) describing a Kubernetes-style microservice deployment config with name, replicas, image, resources, env, and healthcheck. Output JSON only.",
    "Output a valid JSON object representing a weather forecast for San Francisco over 5 days with date, high_c, low_c, condition, precipitation_prob, and wind_kph. Output JSON only.",
    "Output a valid JSON object for a REST API OpenAPI-like endpoint catalog containing 4 endpoints with method, path, auth_required, rate_limit_rpm, and response_codes. Output JSON only.",
    "Output a valid JSON object describing a database migration plan with version, author, checksum, steps (array of 4 SQL DDL operations with id, action, table, reversible). Output JSON only.",
    "Output a valid JSON object representing a CI/CD pipeline graph with stages, jobs (4 jobs with name, runs_on, needs, commands, timeout_min), and artifacts. Output JSON only.",
    "Output a valid JSON object representing a library catalog of 5 classic computer science books with isbn, title, authors, year, topics, and copies_available. Output JSON only.",
    "Output a valid JSON object for a telemetry alert rule configuration containing 4 rules with rule_id, metric, operator, threshold, duration_sec, severity, and notify_channels. Output JSON only.",
    # --- Technical Prose / Explanations ---
    "Explain how B+ trees differ from LSM-trees in database storage engines, comparing write amplification, read amplification, range scans, and compaction overhead.",
    "Explain how virtual memory paging, TLBs, and page faults work on modern ARM64 processors, including multi-level page table walks.",
    "Explain how TCP congestion control evolves across slow start, congestion avoidance, fast retransmit, and BBR pacing.",
    "Explain how FlashAttention reduces GPU HBM memory traffic from O(N^2) to O(N) using tiling and online softmax rescaling.",
    "Explain the CAP theorem and PACELC theorem with concrete trade-offs made by Spanner, DynamoDB, and Raft-based stores like etcd.",
    "Explain how MVCC (Multi-Version Concurrency Control) works in PostgreSQL, including transaction IDs, tuple visibility, and why VACUUM is required.",
    "Explain how rotary position embeddings (RoPE) encode relative token distances in attention dot products and why YaRN/NTK scaling extends context length.",
    "Explain how Mixture-of-Experts (MoE) routing works in transformer inference, why load balancing matters, and why decode is memory-bandwidth bound.",
    "Explain how QUIC and HTTP/3 eliminate head-of-line blocking compared to HTTP/2 over TCP and how 0-RTT connection resumption works.",
    "Explain how garbage collection works in generational copying collectors versus concurrent mark-sweep collectors, including write barriers.",
    "Explain how SIMD vectorization and memory coalescing affect GPU kernel occupancy and register spilling on unified-memory GPUs.",
    "Explain how public-key TLS 1.3 handshakes achieve forward secrecy using ephemeral Diffie-Hellman (ECDHE) and X.509 certificate chains.",
    # --- Code Refactoring / Debugging ---
    "Refactor this Python function to be cleaner, handle empty inputs, avoid mutable default arguments, and include type hints:\n\n```python\ndef group_by(items, key_fn, acc={}):\n    for x in items:\n        k = key_fn(x)\n        if k not in acc:\n            acc[k] = []\n        acc[k].append(x)\n    return acc\n```",
    "Find and fix all concurrency and resource-leak bugs in this Python cache helper, and rewrite it cleanly:\n\n```python\nclass FileCache:\n    def __init__(self, path):\n        self.path = path\n        self.data = {}\n    def load(self):\n        f = open(self.path)\n        self.data = json.load(f)\n    def get(self, k):\n        return self.data[k]\n    def put(self, k, v):\n        self.data[k] = v\n        open(self.path, 'w').write(json.dumps(self.data))\n```",
    "Rewrite this nested callback-style JavaScript fetch pipeline into clean async/await with AbortController timeout, retry with exponential backoff, and proper error typing:\n\n```js\nfunction getUser(id, cb) {\n  fetch('/api/users/' + id).then(r => r.json()).then(u => {\n    fetch('/api/orgs/' + u.orgId).then(r2 => r2.json()).then(o => cb(null, {u, o}));\n  }).catch(e => cb(e));\n}\n```",
    "Refactor this C function to eliminate buffer overflow vulnerabilities, handle integer overflow, and return explicit error codes:\n\n```c\nchar *join_paths(const char *a, const char *b) {\n    char *out = malloc(strlen(a) + strlen(b) + 2);\n    strcpy(out, a);\n    strcat(out, \"/\");\n    strcat(out, b);\n    return out;\n}\n```",
    # --- Extra diverse prompts (for held-out val split, last 10) ---
    "Write a Python implementation of merge sort that counts the number of inversions in an array in O(n log n) time.",
    "Solve step by step: A car travels 150 km at 50 km/h and returns along the same route at 75 km/h. What is the average speed for the entire round trip?",
    "Output a valid JSON object representing a flight itinerary with booking_ref, passengers (2 objects), and segments (3 flights with flight_no, origin, dest, depart_utc, arrive_utc, aircraft). Output JSON only.",
    "Explain how lock-free ring buffers achieve single-producer single-consumer thread safety using acquire-release memory ordering without mutexes.",
    "Write a Python decorator implementing memoization with TTL expiration and a maxsize cap, plus a cache_clear() method.",
    "Solve step by step: In a group of 100 developers, 65 use Python, 50 use Rust, and 25 use both. How many use neither, and how many use only Rust?",
    "Output a valid JSON object representing a music playlist with id, name, owner, total_duration_sec, and tracks (5 objects with id, title, artist, album, duration_sec). Output JSON only.",
    "Explain how quantization-aware training (QAT) uses the straight-through estimator (STE) to train neural network weights robust to low-bit rounding.",
    "Refactor this Python URL parser into a dataclass with validation, query-parameter decoding, and safe default port handling:\n\n```python\ndef parse_url(u):\n    scheme, rest = u.split('://')\n    host_path = rest.split('/', 1)\n    return {'scheme': scheme, 'host': host_path[0], 'path': '/' + (host_path[1] if len(host_path) > 1 else '')}\n```",
    "Write a Python implementation of a bounded producer-consumer worker pool using queue.Queue and threading.Thread with graceful shutdown.",
]


def build_chat_text(prompt: str, reasoning: str, content: str) -> str:
    # Exact Inkling-2 chat template matching server.c
    s = (
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        f"<|message_user|><|content_text|>{prompt}<|end_message|>"
        "<|message_model|>"
    )
    if reasoning:
        s += f"<|content_thinking|>{reasoning}"
    if content:
        s += f"<|content_text|>{content}"
    return s


def main():
    ap = argparse.ArgumentParser(description="Generate on-policy rollouts and INKT0001 taps for DFlash 2 fine-tuning")
    ap.add_argument("--model", required=True, help="Target quantized Inkling-2-Mini GGUF")
    ap.add_argument("--drafter", default=None, help="Optional DFlash 2 drafter GGUF to accelerate rollout generation")
    ap.add_argument("--out-dir", required=True, help="Directory for train.tapsbin and val.tapsbin")
    ap.add_argument("--prompts-file", default=None, help="Optional newline-delimited or JSONL ({prompt:...}) prompts file")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--val-count", type=int, default=10, help="Trailing prompts reserved for validation")
    ap.add_argument("--concurrency", type=int, default=4, help="Parallel ink-server slots")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--port", type=int, default=18999)
    ap.add_argument("--server", default=str(REPO_ROOT / ".build/release/ink-server"))
    ap.add_argument("--tool", default=str(REPO_ROOT / ".build/release/ink-tool"))
    args = ap.parse_args()

    prompts = list(PROMPTS)
    if args.prompts_file:
        prompts = []
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("{"):
                    obj = json.loads(s)
                    prompts.append(obj["prompt"])
                else:
                    prompts.append(s)

    os.makedirs(args.out_dir, exist_ok=True)
    cmd = [args.server, args.model, "--port", str(args.port), "--ctx", str(args.ctx),
           "--slots", str(args.concurrency), "--checkpoints", str(args.concurrency)]
    if args.drafter:
        cmd += ["--dflash", args.drafter]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(250):
        if proc.poll() is not None:
            o, e = proc.communicate()
            raise RuntimeError(f"Server exited:\n{o}\n{e}")
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=1).status == 200:
                break
        except Exception:
            time.sleep(0.1)

    t0 = time.time()
    n_train = max(1, len(prompts) - args.val_count)
    print(f"Generating {len(prompts)} on-policy rollouts ({args.concurrency} concurrent slots)...", flush=True)

    def gen_one(idx_prompt):
        idx, prompt = idx_prompt
        # Greedy (T=0) on 80% of train + all val; T=0.6 on 20% of train for branch diversity
        temp = 0.0 if (idx % 5 != 4 or idx >= n_train) else 0.6
        body = {
            "model": "ink",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp,
            "top_p": 0.95,
            "max_tokens": args.max_tokens,
            "seed": 1000 + idx,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        r = json.loads(urllib.request.urlopen(req, timeout=300).read())
        msg = r["choices"][0]["message"]
        text = build_chat_text(prompt, msg.get("reasoning_content") or "", msg.get("content") or "")
        return idx, text, r.get("usage", {}).get("completion_tokens", 0)

    texts = [None] * len(prompts)
    tot_gen = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for idx, txt, ntok in ex.map(gen_one, enumerate(prompts)):
            texts[idx] = txt
            tot_gen += ntok
            if (idx + 1) % 16 == 0 or idx + 1 == len(prompts):
                print(f"  {idx + 1}/{len(prompts)} done ({tot_gen} completion toks in {time.time() - t0:.1f}s)", flush=True)

    proc.terminate()
    proc.communicate(timeout=15)

    for split, sub in [("train", texts[:n_train]), ("val", texts[n_train:])]:
        if not sub:
            continue
        tbin = os.path.join(args.out_dir, f"{split}.txtbin")
        sbin = os.path.join(args.out_dir, f"{split}.seqbin")
        tapbin = os.path.join(args.out_dir, f"{split}.tapsbin")
        with open(tbin, "wb") as f:
            f.write(struct.pack("<I", len(sub)))
            for s in sub:
                b = s.encode("utf-8")
                f.write(struct.pack("<I", len(b)) + b)
        subprocess.run([args.tool, "tokenize", args.model, "--in", tbin, "--out", sbin], check=True)
        subprocess.run([args.tool, "taps", args.model, "--in", sbin, "--out", tapbin, "--ctx", str(args.ctx)], check=True)
        print(f"Built {tapbin} ({os.path.getsize(tapbin) / (1024*1024):.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
