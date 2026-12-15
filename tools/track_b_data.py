#!/usr/bin/env python3
"""
Track B (Step B1) — Build Multi-Domain Calibration Corpus & Fixed 5-Domain Validation Yardstick.

Generates on-policy rollouts from the high-precision 128-expert teacher
(`models/Inkling-2-Mini-AD-Q4_K.gguf`) via `ink-server` (8 concurrent slots),
merges real agentic tool-calling trajectories from `eval_runs/`, and writes:
  - <out_dir>/calib_seqs.npz  : multi-domain calibration token sequences (~150K-250K tokens)
  - <out_dir>/val_yardstick.npz : fixed held-out 5-domain validation yardstick (~6K-10K tokens)
  - <out_dir>/val_prompts.jsonl : held-out prompts for qualitative generation checks
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import struct
import subprocess
import time
import urllib.request
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# 120 diverse calibration prompts across 5 domains (strictly disjoint from val)
# ---------------------------------------------------------------------------
CALIB_PROMPTS: list[tuple[str, str]] = [
    # --- Domain 1: Code (32 prompts: Python, C, C++, Rust, Swift, TS, SQL, Bash) ---
    ("code", "Write a Python implementation of a Trie (prefix tree) with insert, search, starts_with, and delete methods, including type hints."),
    ("code", "Write a Python implementation of Dijkstra's shortest path algorithm using heapq, returning both distances and reconstructed paths."),
    ("code", "Write a Python LRU cache using collections.OrderedDict with O(1) get, put, and peek operations plus docstrings."),
    ("code", "Write a Python implementation of a Disjoint Set Union (Union-Find) with path compression and union by rank."),
    ("code", "Write a Python async rate limiter using asyncio.Lock and a sliding window log of timestamps."),
    ("code", "Write a C function to parse an IPv4 CIDR string like '192.168.1.0/24' into network address and netmask without regex."),
    ("code", "Write a C ring buffer (circular queue) struct supporting push, pop, peek, and full/empty checks for fixed-size uint32_t elements."),
    ("code", "Write a Rust function to merge overlapping intervals represented as Vec<(i64, i64)> with unit tests."),
    ("code", "Write a Swift generic MinHeap struct conforming to Sequence with push, pop, and peek methods."),
    ("code", "Write a TypeScript function implementing deep clone for plain objects, arrays, Dates, Maps, and Sets with cycle detection."),
    ("code", "Write a Python implementation of A* pathfinding on a 2D grid with obstacles and Manhattan heuristic."),
    ("code", "Write a Python expression evaluator for arithmetic strings supporting +, -, *, /, parentheses, and unary minus using shunting-yard."),
    ("code", "Write a Python bloom filter using bytearray and double hashing with configurable false positive rate."),
    ("code", "Write a Python topological sort using Kahn's algorithm that detects cycles and raises ValueError."),
    ("code", "Write a Python implementation of consistent hashing with virtual nodes using bisect."),
    ("code", "Write a Python generator that streams CSV rows from a file-like object handling quoted commas and escaped quotes."),
    ("code", "Write a C function implementing binary search lower_bound and upper_bound on a sorted int64_t array."),
    ("code", "Write a Python implementation of a segment tree supporting point updates and range sum queries in O(log n)."),
    ("code", "Write a Python context manager that captures stdout and measures elapsed wall time and peak tracemalloc memory."),
    ("code", "Write a Python SQL query builder class supporting select, where, order_by, limit, and parameterized placeholders."),
    ("code", "Write a C++17 thread pool class with a fixed number of worker threads, task queue, and std::future return values."),
    ("code", "Write a Rust implementation of an iterator adapter that groups consecutive equal elements (run-length encoding)."),
    ("code", "Write a Swift async actor implementing a coalescing in-flight request cache (singleflight pattern) for generic keys and values."),
    ("code", "Write a TypeScript event emitter class with strongly typed event maps supporting on, once, off, and emit."),
    ("code", "Write a PostgreSQL query using CTEs and window functions to compute 7-day rolling revenue, month-over-month growth, and top 3 products per region."),
    ("code", "Write a Python implementation of a Fenwick tree (Binary Indexed Tree) supporting range queries and point updates with tests."),
    ("code", "Write a C implementation of a hash table with open addressing and linear probing for string keys and uint64_t values."),
    ("code", "Write a Python implementation of Tarjan's strongly connected components algorithm on a directed graph."),
    ("code", "Write a bash script with strict error handling that backs up a directory into dated tar.gz archives and prunes backups older than 14 days."),
    ("code", "Write a Python implementation of a B-tree node insertion and search with configurable minimum degree t."),
    ("code", "Write a Python implementation of Myers diff algorithm returning minimal edit script (insert, delete, equal) between two lists of lines."),
    ("code", "Write a C function that encodes and decodes unsigned 64-bit integers using LEB128 variable-length encoding with bounds checking."),

    # --- Domain 2: Math & Quantitative Reasoning (24 prompts) ---
    ("math", "Solve step by step: A cylindrical water tank has radius 3 meters and height 8 meters. Water flows in at 0.5 cubic meters per minute while leaking at 0.1 cubic meters per minute. How many minutes does it take to fill the tank to 75% capacity?"),
    ("math", "Solve step by step: Find the sum of all integers between 1 and 500 that are divisible by 3 or 5, but not by 15."),
    ("math", "Solve step by step: A bag contains 5 red, 4 blue, and 3 green marbles. Three marbles are drawn without replacement. What is the probability of drawing at least two red marbles?"),
    ("math", "Solve step by step: Derive the closed-form solution for the recurrence a_n = 3*a_{n-1} - 2*a_{n-2} with a_0 = 2 and a_1 = 5."),
    ("math", "Solve step by step: Two cyclists start 120 km apart and ride toward each other at 18 km/h and 22 km/h. A bee starts with the first cyclist and flies back and forth at 45 km/h until they meet. How far does the bee fly?"),
    ("math", "Solve step by step: Find all real values of x satisfying log_2(x - 1) + log_2(x + 3) = 5."),
    ("math", "Solve step by step: A factory has two machines. Machine A produces 60% of items with a 2% defect rate; Machine B produces 40% with a 5% defect rate. Given an item is defective, what is the probability it came from Machine B?"),
    ("math", "Solve step by step: Compute the eigenvalues and eigenvectors of the 2x2 matrix [[4, 2], [1, 3]]."),
    ("math", "Solve step by step: How many distinct ways can you arrange the letters of the word 'STATISTICS'?"),
    ("math", "Solve step by step: A loan of $20,000 is compounded monthly at 6% annual interest. What is the exact monthly payment to pay it off in 36 months? Write out the formula and approximate numerical value."),
    ("math", "Solve step by step: Evaluate the definite integral of x * e^(-2x) from 0 to infinity."),
    ("math", "Solve step by step: Find the remainder when 7^100 is divided by 13 using Fermat's Little Theorem."),
    ("math", "Solve step by step: A fair six-sided die is rolled until a 6 appears. What is the expected number of rolls, and what is the variance?"),
    ("math", "Solve step by step: Find the shortest distance from the point (2, -1, 3) to the plane 2x - y + 2z = 5."),
    ("math", "Solve step by step: Prove by mathematical induction that the sum of the first n odd positive integers equals n^2."),
    ("math", "Solve step by step: A rectangular garden of area 800 square meters is fenced on three sides with a wall on the fourth side. What dimensions minimize the total length of fencing?"),
    ("math", "Solve step by step: Solve the system of congruences x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7) using the Chinese Remainder Theorem."),
    ("math", "Solve step by step: If X and Y are independent standard normal random variables, what is the distribution of X^2 + Y^2 and what is P(X^2 + Y^2 > 4)?"),
    ("math", "Solve step by step: Find the Taylor series expansion of ln(1 + x) around x = 0 up to the x^5 term and determine its radius of convergence."),
    ("math", "Solve step by step: In a tournament of 10 teams where every team plays every other team twice, how many total matches are played? If 3 points are awarded for a win and 1 for a draw, what is the maximum possible total points across all teams?"),
    ("math", "Solve step by step: Compute the determinant and inverse of the 3x3 matrix [[1, 2, 0], [0, 1, 1], [2, 0, 3]]."),
    ("math", "Solve step by step: How many positive integer divisors does 720 have, and what is their sum?"),
    ("math", "Solve step by step: A radioactive isotope has a half-life of 12 years. How many years does it take for 90% of a sample to decay?"),
    ("math", "Solve step by step: Find the maximum value of f(x, y) = 3x + 4y subject to the constraint x^2 + y^2 = 25 using Lagrange multipliers."),

    # --- Domain 3: Structured JSON, Configs, Schemas & Tool Formats (20 prompts) ---
    ("json", "Output a valid JSON object for an e-commerce order invoice with fields: order_id, created_at, customer (id, name, email), items (array of 4 objects with sku, title, qty, unit_price_cents), subtotal_cents, tax_cents, total_cents. Output JSON only."),
    ("json", "Output a valid JSON schema (Draft 2020-12) describing a Kubernetes-style microservice deployment config with name, replicas, image, resources, env, and healthcheck. Output JSON only."),
    ("json", "Output a valid JSON object representing a weather forecast for San Francisco over 5 days with date, high_c, low_c, condition, precipitation_prob, and wind_kph. Output JSON only."),
    ("json", "Output a valid JSON object for a REST API OpenAPI-like endpoint catalog containing 4 endpoints with method, path, auth_required, rate_limit_rpm, and response_codes. Output JSON only."),
    ("json", "Output a valid JSON object describing a database migration plan with version, author, checksum, steps (array of 4 SQL DDL operations with id, action, table, reversible). Output JSON only."),
    ("json", "Output a valid JSON object representing a CI/CD pipeline graph with stages, jobs (4 jobs with name, runs_on, needs, commands, timeout_min), and artifacts. Output JSON only."),
    ("json", "Output a valid JSON object representing a library catalog of 5 classic computer science books with isbn, title, authors, year, topics, and copies_available. Output JSON only."),
    ("json", "Output a valid JSON object for a telemetry alert rule configuration containing 4 rules with rule_id, metric, operator, threshold, duration_sec, severity, and notify_channels. Output JSON only."),
    ("json", "Output a valid JSON object describing an OpenAI-style tool definition list for 4 filesystem tools: read_file, write_file, search_text, and list_dir, each with parameters JSON schema. Output JSON only."),
    ("json", "Output a valid JSON object representing a git release changelog with version, release_date, breaking_changes, features (3 items), bugfixes (3 items), and contributors. Output JSON only."),
    ("json", "Output a valid JSON object describing a role-based access control (RBAC) policy with roles (admin, editor, viewer, auditor), permissions, resource_patterns, and conditions. Output JSON only."),
    ("json", "Output a valid JSON object representing a distributed trace with trace_id, root_span, and 5 child spans (span_id, parent_id, service, operation, start_us, duration_us, status, tags). Output JSON only."),
    ("json", "Output a valid JSON object for a GraphQL introspection-like schema summary with 3 object types (User, Project, Issue), their fields, scalar types, and relations. Output JSON only."),
    ("json", "Output a valid JSON object describing a machine learning training experiment config with model_arch, optimizer, lr_schedule, quantization, dataset_splits, and eval_metrics. Output JSON only."),
    ("json", "Output a valid JSON object representing a smart home automation rule set with 4 triggers, conditions, actions, and fallback policies. Output JSON only."),
    ("json", "Output a valid JSON object describing a financial portfolio snapshot with account_id, currency, cash_balance, holdings (5 positions with ticker, shares, avg_cost, market_price, sector), and risk_metrics. Output JSON only."),
    ("json", "Output a valid JSON object representing a package manifest (dependencies, dev_dependencies, scripts, engines, license, exports) for a TypeScript monorepo library. Output JSON only."),
    ("json", "Output a valid JSON object describing a multi-region CDN routing table with regions, origin_pools, failover_order, cache_ttl_sec, and health_probe settings. Output JSON only."),
    ("json", "Output a valid JSON object representing a hospital appointment scheduling slot response with clinic_id, provider, timezone, and 6 available slots with start, end, modality, and copay_cents. Output JSON only."),
    ("json", "Output a valid JSON object describing a feature flag evaluation payload with environment, flags (5 flags with key, enabled, rollout_pct, targeting_rules, variants). Output JSON only."),

    # --- Domain 4: Technical Prose, General Knowledge & Explanations (28 prompts) ---
    ("prose", "Explain how B+ trees differ from LSM-trees in database storage engines, comparing write amplification, read amplification, range scans, and compaction overhead."),
    ("prose", "Explain how virtual memory paging, TLBs, and page faults work on modern ARM64 processors, including multi-level page table walks."),
    ("prose", "Explain how TCP congestion control evolves across slow start, congestion avoidance, fast retransmit, and BBR pacing."),
    ("prose", "Explain how FlashAttention reduces GPU HBM memory traffic from O(N^2) to O(N) using tiling and online softmax rescaling."),
    ("prose", "Explain the CAP theorem and PACELC theorem with concrete trade-offs made by Spanner, DynamoDB, and Raft-based stores like etcd."),
    ("prose", "Explain how MVCC (Multi-Version Concurrency Control) works in PostgreSQL, including transaction IDs, tuple visibility, and why VACUUM is required."),
    ("prose", "Explain how rotary position embeddings (RoPE) encode relative token distances in attention dot products and why YaRN/NTK scaling extends context length."),
    ("prose", "Explain how Mixture-of-Experts (MoE) routing works in transformer inference, why load balancing matters, and why decode is memory-bandwidth bound."),
    ("prose", "Explain how QUIC and HTTP/3 eliminate head-of-line blocking compared to HTTP/2 over TCP and how 0-RTT connection resumption works."),
    ("prose", "Explain how garbage collection works in generational copying collectors versus concurrent mark-sweep collectors, including write barriers."),
    ("prose", "Explain how SIMD vectorization and memory coalescing affect GPU kernel occupancy and register spilling on unified-memory GPUs."),
    ("prose", "Explain how public-key TLS 1.3 handshakes achieve forward secrecy using ephemeral Diffie-Hellman (ECDHE) and X.509 certificate chains."),
    ("prose", "Explain how speculative decoding accelerates autoregressive LLM inference while guaranteeing mathematically exact output distributions via rejection sampling."),
    ("prose", "Explain how Raft achieves distributed consensus through leader election, log replication, term numbers, and safety invariants."),
    ("prose", "Explain how CRISPR-Cas9 gene editing works at the molecular level, including guide RNA targeting, PAM sequences, and NHEJ vs HDR repair."),
    ("prose", "Explain the economic causes and consequences of inflation, contrasting demand-pull inflation, cost-push inflation, and central bank monetary policy tools."),
    ("prose", "Explain how modern lithium-ion batteries work during charging and discharging, why dendrite growth causes degradation, and how LFP differs from NMC chemistry."),
    ("prose", "Explain how compilers perform static single assignment (SSA) form conversion, dead code elimination, loop-invariant code motion, and register allocation."),
    ("prose", "Explain the key differences between symmetric encryption (AES-GCM), asymmetric encryption (RSA/ECC), and cryptographic hash functions (SHA-256), with practical use cases."),
    ("prose", "Explain how continental drift and plate tectonics form mountain ranges, ocean trenches, volcanic arcs, and earthquakes at convergent, divergent, and transform boundaries."),
    ("prose", "Explain how mRNA vaccines instruct human cells to mount an adaptive immune response, including lipid nanoparticles, translation, MHC presentation, and memory B/T cells."),
    ("prose", "Compare SQL relational databases, document stores, wide-column stores, and graph databases, giving concrete workload criteria for choosing each."),
    ("prose", "Explain how zero-knowledge proofs (zk-SNARKs and zk-STARKs) achieve completeness, soundness, and zero-knowledge without revealing the underlying witness."),
    ("prose", "Explain how modern out-of-order superscalar CPUs use branch prediction, register renaming, reorder buffers, and speculative execution to exploit instruction-level parallelism."),
    ("prose", "Write a clear executive summary comparing monolithic, modular-monolith, and microservices architectures for a 25-engineer SaaS team scaling from 10K to 1M users."),
    ("prose", "Explain the physiology of human sleep cycles across N1, N2, N3 slow-wave sleep, and REM sleep, and how circadian rhythm and adenosine regulate sleep pressure."),
    ("prose", "Explain how WebAssembly (Wasm) achieves near-native sandboxed execution in browsers and edge runtimes, including linear memory and WASI."),
    ("prose", "Write a short, vivid story (about 300 words) about a lighthouse keeper who discovers an unusual radio signal during a winter storm."),

    # --- Domain 5: Code Refactoring, Debugging & Engineering Docs (16 prompts) ---
    ("docs", "Refactor this Python function to be cleaner, handle empty inputs, avoid mutable default arguments, and include type hints:\n\n```python\ndef group_by(items, key_fn, acc={}):\n    for x in items:\n        k = key_fn(x)\n        if k not in acc:\n            acc[k] = []\n        acc[k].append(x)\n    return acc\n```"),
    ("docs", "Find and fix all concurrency and resource-leak bugs in this Python cache helper, and rewrite it cleanly:\n\n```python\nclass FileCache:\n    def __init__(self, path):\n        self.path = path\n        self.data = {}\n    def load(self):\n        f = open(self.path)\n        self.data = json.load(f)\n    def get(self, k):\n        return self.data[k]\n    def put(self, k, v):\n        self.data[k] = v\n        open(self.path, 'w').write(json.dumps(self.data))\n```"),
    ("docs", "Rewrite this nested callback-style JavaScript fetch pipeline into clean async/await with AbortController timeout, retry with exponential backoff, and proper error typing:\n\n```js\nfunction getUser(id, cb) {\n  fetch('/api/users/' + id).then(r => r.json()).then(u => {\n    fetch('/api/orgs/' + u.orgId).then(r2 => r2.json()).then(o => cb(null, {u, o}));\n  }).catch(e => cb(e));\n}\n```"),
    ("docs", "Refactor this C function to eliminate buffer overflow vulnerabilities, handle integer overflow, and return explicit error codes:\n\n```c\nchar *join_paths(const char *a, const char *b) {\n    char *out = malloc(strlen(a) + strlen(b) + 2);\n    strcpy(out, a);\n    strcat(out, \"/\");\n    strcat(out, b);\n    return out;\n}\n```"),
    ("docs", "Write a concise RFC/design doc for adding idempotency keys to a high-throughput payments HTTP API, covering storage schema, TTL, concurrent duplicate handling, and failure modes."),
    ("docs", "Review this SQL migration for zero-downtime deployment risks on a 500M-row PostgreSQL table and propose a safe multi-phase rollout:\n\n```sql\nALTER TABLE orders ADD COLUMN region TEXT NOT NULL DEFAULT 'us-east';\nCREATE INDEX idx_orders_region ON orders(region);\n```"),
    ("docs", "Debug and explain why this Go worker pool deadlocks or leaks goroutines when ctx is cancelled, then provide a corrected implementation:\n\n```go\nfunc run(ctx context.Context, jobs []int) []int {\n    ch := make(chan int)\n    out := make(chan int)\n    go func() {\n        for _, j := range jobs { ch <- j }\n        close(ch)\n    }()\n    for i := 0; i < 4; i++ {\n        go func() {\n            for j := range ch { out <- j * 2 }\n        }()\n    }\n    var res []int\n    for range jobs { res = append(res, <-out) }\n    return res\n}\n```"),
    ("docs", "Write a clear incident postmortem template filled out for a fictional DNS TTL misconfiguration outage, including timeline, root cause, 5 Whys, and concrete action items."),
    ("docs", "Explain the subtle memory-ordering bug in double-checked locking without acquire-release semantics in C++ and show the idiomatic C++11 fix using std::atomic and std::call_once."),
    ("docs", "Write a concise developer guide on profiling and fixing N+1 query problems in SQLAlchemy/Django ORM applications with concrete before/after code examples."),
    ("docs", "Review this Python FastAPI authentication middleware for timing attacks, JWT validation flaws, and header injection bugs, then rewrite it securely:\n\n```python\ndef verify(token, secret):\n    header, payload, sig = token.split('.')\n    expected = hmac.new(secret.encode(), (header+'.'+payload).encode(), 'sha256').hexdigest()\n    if sig == expected:\n        return json.loads(base64.b64decode(payload))\n    return None\n```"),
    ("docs", "Write an API migration guide helping users upgrade from v1 cursor-less offset pagination to v2 keyset cursor pagination, including request/response diffs and edge cases."),
    ("docs", "Analyze this recursive Python dynamic programming solution for stack overflow and redundant work, and refactor it into an iterative O(N) space solution:\n\n```python\ndef lcs(a, b, i=0, j=0):\n    if i == len(a) or j == len(b): return 0\n    if a[i] == b[j]: return 1 + lcs(a, b, i+1, j+1)\n    return max(lcs(a, b, i+1, j), lcs(a, b, i, j+1))\n```"),
    ("docs", "Write a checklist and runbook for safely rotating TLS certificates and database credentials across a multi-node Kubernetes cluster with zero dropped connections."),
    ("docs", "Explain how to diagnose and resolve high tail latency (p99 spikes) in a Linux microservice using perf, eBPF, ss, and cgroup CPU throttling metrics."),
    ("docs", "Refactor this Swift class to eliminate retain cycles, make it Sendable-safe under Swift 6 strict concurrency, and improve error handling:\n\n```swift\nclass Downloader {\n    var onComplete: ((Data?) -> Void)?\n    func fetch(url: URL) {\n        URLSession.shared.dataTask(with: url) { data, _, _ in\n            self.onComplete?(data)\n        }.resume()\n    }\n}\n```"),
]

# ---------------------------------------------------------------------------
# 20 strictly held-out validation prompts (4 per domain x 5 domains)
# ---------------------------------------------------------------------------
VAL_PROMPTS: list[tuple[str, str]] = [
    # --- Code (4) ---
    ("code", "Write a Python implementation of merge sort that counts the number of inversions in an array in O(n log n) time, with type hints and unit tests."),
    ("code", "Write a Python decorator implementing memoization with TTL expiration and a maxsize LRU cap, plus a cache_clear() and cache_info() method."),
    ("code", "Write a Python implementation of a bounded producer-consumer worker pool using queue.Queue and threading.Thread with graceful shutdown and exception propagation."),
    ("code", "Write a C function that implements an in-place quicksort on int32_t arrays using median-of-three pivot selection and insertion sort fallback for small partitions."),
    # --- Math (4) ---
    ("math", "Solve step by step: A car travels 150 km at 50 km/h and returns along the same route at 75 km/h. What is the average speed for the entire round trip, and why is it not 62.5 km/h?"),
    ("math", "Solve step by step: In a group of 100 developers, 65 use Python, 50 use Rust, and 25 use both. How many use neither, how many use only Rust, and if one developer is chosen uniformly at random from those who use at least one language, what is the probability they use both?"),
    ("math", "Solve step by step: Find the sum of the infinite geometric-like series S = sum_{k=1}^{infinity} k / 2^k, showing every algebraic step."),
    ("math", "Solve step by step: A biased coin lands heads with probability 0.6. It is tossed 5 times independently. Compute the exact probability of getting at least 4 heads."),
    # --- JSON / Structured (4) ---
    ("json", "Output a valid JSON object representing a flight itinerary with booking_ref, passengers (2 objects with id, full_name, frequent_flyer), and segments (3 flights with flight_no, origin, dest, depart_utc, arrive_utc, aircraft, seat). Output JSON only."),
    ("json", "Output a valid JSON object representing a music playlist with id, name, owner, total_duration_sec, and tracks (5 objects with id, title, artist, album, duration_sec, explicit). Output JSON only."),
    ("json", "Output a valid JSON schema (Draft 2020-12) for a webhook subscription object with url, secret, events (enum array), active (boolean), retry_policy (max_attempts, backoff_sec), and created_at. Output JSON only."),
    ("json", "Output a valid JSON object representing a server hardware inventory with hostname, cpu (model, cores, arch), memory_gb, disks (array of 3 NVMe drives with device, capacity_gb, wear_pct), and network_interfaces. Output JSON only."),
    # --- Prose (4) ---
    ("prose", "Explain how lock-free ring buffers achieve single-producer single-consumer thread safety using acquire-release memory ordering without mutexes, and explain why false sharing matters."),
    ("prose", "Explain how quantization-aware training (QAT) uses the straight-through estimator (STE) to train neural network weights robust to low-bit rounding, and compare it with post-training quantization (PTQ)."),
    ("prose", "Explain how modern DNS resolution works from stub resolver to recursive resolver, root servers, TLD servers, and authoritative nameservers, including DNSSEC validation."),
    ("prose", "Explain how vector databases implement Approximate Nearest Neighbor (ANN) search using HNSW graphs versus IVF-PQ, comparing recall, memory footprint, and build time."),
    # --- Docs / Refactoring (4) ---
    ("docs", "Refactor this Python URL parser into a clean dataclass with validation, query-parameter decoding, and safe default port handling:\n\n```python\ndef parse_url(u):\n    scheme, rest = u.split('://')\n    host_path = rest.split('/', 1)\n    return {'scheme': scheme, 'host': host_path[0], 'path': '/' + (host_path[1] if len(host_path) > 1 else '')}\n```"),
    ("docs", "Find and fix all subtle bugs in this Python rate-limiting token bucket implementation, make it thread-safe, and add docstrings:\n\n```python\nclass Bucket:\n    def __init__(self, rate, cap):\n        self.rate = rate\n        self.cap = cap\n        self.tokens = cap\n        self.last = time.time()\n    def allow(self):\n        now = time.time()\n        self.tokens += (now - self.last) * self.rate\n        self.last = now\n        if self.tokens >= 1:\n            self.tokens -= 1\n            return True\n        return False\n```"),
    ("docs", "Write a concise architecture decision record (ADR) evaluating SQLite WAL mode versus PostgreSQL for a local-first desktop sync engine with background replication."),
    ("docs", "Review this C string-trimming function for undefined behavior and edge cases (empty string, all-whitespace string, signed char), then rewrite it safely:\n\n```c\nchar *trim(char *s) {\n    while (isspace(*s)) s++;\n    char *e = s + strlen(s) - 1;\n    while (isspace(*e)) *e-- = 0;\n    return s;\n}\n```"),
]


def build_chat_text(prompt: str, reasoning: str, content: str, effort: str = "0.5") -> str:
    s = (
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{prompt}<|end_message|>"
        "<|message_model|>"
    )
    if reasoning:
        s += f"<|content_thinking|>{reasoning}<|end_message|><|message_model|>"
    if content:
        s += f"<|content_text|>{content}<|end_message|><|content_model_end_sampling|>"
    return s


def format_trace_messages(messages: list[dict[str, Any]], max_chars: int = 10000) -> str:
    parts = ["<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"]
    for m in messages:
        role = m.get("role", "")
        rt = {"system": "system", "developer": "system", "user": "user", "assistant": "model", "tool": "tool"}.get(role)
        if not rt:
            continue
        rc = m.get("reasoning_content") or m.get("reasoning") or ""
        tcs = m.get("tool_calls") or []
        content = m.get("content")
        if rt == "model" and rc:
            parts.append(f"<|message_model|><|content_thinking|>{rc}<|end_message|>")
        if isinstance(content, str) and content:
            hname = m.get("name", "") if rt == "tool" else ""
            parts.append(f"<|message_{rt}|>{hname}<|content_text|>{content}<|end_message|>")
        if rt == "model" and tcs:
            for tc in tcs:
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "eval_js")
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    parsed = {"code": str(raw_args)}
                if not isinstance(parsed, dict):
                    parsed = {"code": str(parsed)}
                call_obj = {"name": fname, "args": dict(sorted(parsed.items()))}
                parts.append(
                    f"<|message_model|>{fname}<|content_invoke_tool_json|>"
                    f"{json.dumps(call_obj, separators=(',', ':'))}<|end_message|>"
                )
        if rt == "model":
            parts.append("<|content_model_end_sampling|>")
    out = "".join(parts)
    return out[:max_chars]


def tokenize_texts(tool_path: str, model_path: str, texts: list[str], tmp_prefix: pathlib.Path) -> list[np.ndarray]:
    tbin = str(tmp_prefix) + ".txtbin"
    sbin = str(tmp_prefix) + ".seqbin"
    with open(tbin, "wb") as f:
        f.write(struct.pack("<I", len(texts)))
        for s in texts:
            b = s.encode("utf-8")
            f.write(struct.pack("<I", len(b)) + b)
    subprocess.run([tool_path, "tokenize", model_path, "--in", tbin, "--out", sbin], check=True)
    seqs = []
    with open(sbin, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        for _ in range(n):
            slen = struct.unpack("<I", f.read(4))[0]
            arr = np.frombuffer(f.read(slen * 4), dtype=np.int32).copy()
            seqs.append(arr)
    os.remove(tbin)
    os.remove(sbin)
    return seqs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(REPO_ROOT / "models/Inkling-2-Mini-AD-Q4_K.gguf"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "training_data/track_b"))
    ap.add_argument("--max-tokens", type=int, default=448)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--server", default=str(REPO_ROOT / ".build/release/ink-server"))
    ap.add_argument("--tool", default=str(REPO_ROOT / ".build/release/ink-tool"))
    ap.add_argument("--max-seq-len", type=int, default=1024)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_jobs = [("calib", d, p) for d, p in CALIB_PROMPTS] + [("val", d, p) for d, p in VAL_PROMPTS]

    cmd = [
        args.server, args.model,
        "--port", str(args.port),
        "--ctx", str(args.ctx),
        "--slots", str(args.concurrency),
        "--checkpoints", str(args.concurrency),
    ]
    print(f"[data] Starting ink-server on port {args.port} ({args.concurrency} slots)...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(300):
        if proc.poll() is not None:
            o, e = proc.communicate()
            raise RuntimeError(f"ink-server exited early:\n{o}\n{e}")
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=1).status == 200:
                break
        except Exception:
            time.sleep(0.1)
    else:
        proc.terminate()
        raise RuntimeError("Timed out waiting for ink-server")

    t0 = time.monotonic()
    print(f"[data] Generating {len(all_jobs)} on-policy rollouts ({len(CALIB_PROMPTS)} calib + {len(VAL_PROMPTS)} val)...", flush=True)

    def gen_one(idx_job):
        idx, (split, domain, prompt) = idx_job
        temp = 0.0 if (split == "val" or idx % 4 != 3) else 0.5
        body = {
            "model": "ink",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp,
            "top_p": 0.95,
            "max_tokens": args.max_tokens,
            "reasoning_effort": "medium",
            "seed": 4200 + idx,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        r = json.loads(urllib.request.urlopen(req, timeout=300).read())
        msg = r["choices"][0]["message"]
        text = build_chat_text(prompt, msg.get("reasoning_content") or "", msg.get("content") or "", effort="0.5")
        ntok = r.get("usage", {}).get("completion_tokens", 0)
        return idx, split, domain, prompt, text, ntok

    calib_items: list[tuple[str, str]] = []
    val_items: list[tuple[str, str]] = []
    val_prompts_meta: list[dict[str, Any]] = []
    tot_gen = 0

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for idx, split, domain, prompt, text, ntok in ex.map(gen_one, enumerate(all_jobs)):
                tot_gen += ntok
                if split == "calib":
                    calib_items.append((domain, text))
                else:
                    val_items.append((domain, text))
                    val_prompts_meta.append({"domain": domain, "prompt": prompt})
                done = len(calib_items) + len(val_items)
                if done % 16 == 0 or done == len(all_jobs):
                    dt = time.monotonic() - t0
                    print(f"  {done:3d}/{len(all_jobs)} done | {tot_gen:,} completion toks | {tot_gen/max(dt,1e-3):.1f} tok/s | {dt:.1f}s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=15)
        except Exception:
            proc.kill()

    # Add real agentic tool-calling trajectories from eval_runs (strictly keeping heldout5 in val!)
    calib_trace_files = [
        REPO_ROOT / "eval_runs/swebench_base_20261205_200533/traces.jsonl",
        REPO_ROOT / "eval_runs/validate_winning_automation/traces.jsonl",
    ]
    n_calib_traces = 0
    for tf in calib_trace_files:
        if not tf.exists():
            continue
        for line in tf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("full_messages") or row.get("messages")
            if msgs and len(msgs) >= 3:
                calib_items.append(("tool_trace", format_trace_messages(msgs, max_chars=9000)))
                n_calib_traces += 1

    val_trace_file = REPO_ROOT / "eval_runs/validate_winning_swebench_heldout5/traces.jsonl"
    n_val_traces = 0
    if val_trace_file.exists():
        for line in val_trace_file.read_text(encoding="utf-8").splitlines()[:2]:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("full_messages") or row.get("messages")
            if msgs and len(msgs) >= 3:
                val_items.append(("tool_trace", format_trace_messages(msgs, max_chars=4000)))
                n_val_traces += 1

    print(f"[data] Added {n_calib_traces} calib tool traces and {n_val_traces} held-out val tool traces", flush=True)

    # Tokenize via exact ink-tool tokenizer
    calib_seqs = tokenize_texts(args.tool, args.model, [t for _, t in calib_items], out_dir / "_tmp_calib")
    val_seqs = tokenize_texts(args.tool, args.model, [t for _, t in val_items], out_dir / "_tmp_val")

    # Truncate/chunk overly long sequences to max_seq_len so MLX forward/backward stays fast & uniform
    def chunk_seqs(items, seqs, max_len: int):
        out_toks, out_doms = [], []
        for (dom, _), arr in zip(items, seqs):
            if len(arr) < 16:
                continue
            for off in range(0, len(arr), max_len):
                sub = arr[off : off + max_len]
                if len(sub) >= 32:
                    out_toks.append(sub)
                    out_doms.append(dom)
        return out_toks, out_doms

    c_toks, c_doms = chunk_seqs(calib_items, calib_seqs, args.max_seq_len)
    v_toks, v_doms = chunk_seqs(val_items, val_seqs, args.max_seq_len)

    def save_ragged_npz(path: pathlib.Path, seqs: list[np.ndarray], doms: list[str]):
        offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
        for i, s in enumerate(seqs):
            offsets[i + 1] = offsets[i] + len(s)
        flat = np.concatenate(seqs).astype(np.int32)
        np.savez(path, tokens=flat, offsets=offsets, domains=np.array(doms))

    save_ragged_npz(out_dir / "calib_seqs.npz", c_toks, c_doms)
    save_ragged_npz(out_dir / "val_yardstick.npz", v_toks, v_doms)
    with open(out_dir / "val_prompts.jsonl", "w", encoding="utf-8") as f:
        for obj in val_prompts_meta:
            f.write(json.dumps(obj) + "\n")

    # Save raw texts too for qualitative inspection
    with open(out_dir / "calib_texts.jsonl", "w", encoding="utf-8") as f:
        for dom, txt in calib_items:
            f.write(json.dumps({"domain": dom, "text": txt}) + "\n")

    c_total = sum(len(s) for s in c_toks)
    v_total = sum(len(s) for s in v_toks)
    v_by_dom: dict[str, int] = {}
    for d, s in zip(v_doms, v_toks):
        v_by_dom[d] = v_by_dom.get(d, 0) + len(s)
    c_by_dom: dict[str, int] = {}
    for d, s in zip(c_doms, c_toks):
        c_by_dom[d] = c_by_dom.get(d, 0) + len(s)

    print(f"[data] Saved calib_seqs.npz: {len(c_toks)} seqs, {c_total:,} tokens {c_by_dom}", flush=True)
    print(f"[data] Saved val_yardstick.npz: {len(v_toks)} seqs, {v_total:,} tokens {v_by_dom}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
