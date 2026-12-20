#!/usr/bin/env python3
"""
Build a balanced, deduplicated 1,260-prompt multi-domain corpus (1,200 train + 60 val)
for M5 Max DFlash 2 drafter training (`docs/NEO_DRAFTER_PLAN.md`), strictly disjoint
from the 6 MacBook Neo evaluation prompts in `tools/check_neo_decode.py`:
  - code    (merge two sorted lists in Python)
  - math    (cyclist 30 km uphill 15 km/h / 45 km/h average speed)
  - story   (lighthouse keeper hears unfamiliar ship on radio)
  - cache   (LRU cache in JavaScript)
  - squares (first twenty square numbers and differences)
  - train   (mystery aboard overnight train in the Alps)

Domain balance:
  - 30% code  (360 train + 15 val)
  - 25% math  (300 train + 15 val)
  - 25% prose (300 train + 15 val)
  - 10% json  (120 train +  8 val)
  - 10% long  (120 train +  7 val) — multi-turn & long-context (512..1536 tok prompts)
"""

import argparse
import json
import os
import random
from typing import List, Dict

# Forbidden keywords/phrases from check_neo_decode.py to guarantee zero leakage
FORBIDDEN_PATTERNS = [
    "merge two sorted lists",
    "lighthouse keeper",
    "unfamiliar ship on the radio",
    "least recently used cache",
    "lru cache",
    "first twenty square numbers",
    "overnight train in the alps",
    "30 km uphill",
    "15 km/h and returns at 45 km/h",
]


def check_disjoint(item: Dict):
    blob = ""
    if "prompt" in item:
        blob = item["prompt"].lower()
    elif "messages" in item:
        blob = " ".join(m.get("content", "") for m in item["messages"]).lower()
    for pat in FORBIDDEN_PATTERNS:
        assert pat not in blob, f"Leakage detected ({pat!r}) in: {blob[:160]}"


def build_code_prompts(rng: random.Random) -> List[Dict]:
    items = []

    # 1. Data structures & algorithms across languages
    algo_specs = [
        ("Python", "a red-black tree with insert and in-order traversal"),
        ("Python", "a suffix array constructor using prefix doubling and LCP via Kasai's algorithm"),
        ("Python", "a Fenwick tree (Binary Indexed Tree) supporting range sum and point updates"),
        ("Python", "a skip list with probabilistic levels, search, insert, and delete"),
        ("Python", "a KMP string search function returning all start indices"),
        ("Python", "an Aho-Corasick multi-pattern string matcher"),
        ("Python", "a Tarjan strongly connected components algorithm on a directed graph"),
        ("Python", "a Kruskal minimum spanning tree solver using Disjoint Set Union"),
        ("Python", "a Bellman-Ford shortest path solver that detects negative cycles"),
        ("Python", "a Dinic maximum flow algorithm for directed capacitated graphs"),
        ("Python", "an interval tree supporting overlap queries"),
        ("Python", "a persistent singly-linked stack with O(1) push, pop, and version branching"),
        ("Python", "a Boyer-Moore-Horspool substring search function"),
        ("Python", "a Huffman encoder and decoder with canonical bit packing"),
        ("Python", "an LZ77 sliding-window compressor and decompressor"),
        ("Python", "a B-tree of configurable order supporting search and insert"),
        ("Python", "a quadtree for 2D point range queries and nearest neighbor search"),
        ("Python", "a Rabin-Karp rolling hash duplicate substring finder"),
        ("Python", "a topological sort using DFS with cycle detection and path reporting"),
        ("Python", "a token bucket rate limiter with thread safety and burst support"),
        ("Python", "an async semaphore-bounded HTTP batch fetcher with retries"),
        ("Python", "a recursive descent parser for boolean expressions with AND, OR, NOT, and parentheses"),
        ("Python", "a Myers diff algorithm producing minimal line-level edit scripts"),
        ("Python", "a reservoir sampling stream processor implementing Algorithm R"),
        ("Python", "a Count-Min Sketch for streaming heavy-hitter frequency estimation"),
        ("Python", "a HyperLogLog cardinality estimator using 64-bit hashing"),
        ("Python", "a consistent hashing ring with weighted virtual nodes"),
        ("Python", "a DAG task scheduler executing independent nodes concurrently via asyncio"),
        ("Python", "a memory-mapped write-ahead log (WAL) with CRC32 record checksums"),
        ("Python", "a cron expression parser that computes the next matching datetime"),
        ("Python", "a lock-striped concurrent hash map using threading.RLock"),
        ("Python", "a state machine library supporting guarded transitions and enter/exit hooks"),
        ("Python", "a binary heap priority queue supporting decrease_key in O(log n)"),
        ("Python", "an edit distance function with Damerau-Levenshtein transpositions and backtrace"),
        ("Python", "a JSONPath subset evaluator supporting wildcards and array slices"),
        ("Python", "a bloom filter with murmur-style double hashing and optimal k calculation"),
        ("Python", "a streaming CSV parser handling quoted newlines and escaped quotes"),
        ("Python", "an event bus supporting wildcard topic subscriptions like 'orders.*.created'"),
        ("Python", "a deterministic finite automaton (DFA) simulator from transition tables"),
        ("Python", "a simple garbage collector using mark-and-sweep over an object graph"),
        ("C", "a fixed-capacity ring buffer for uint64_t values with power-of-two masking"),
        ("C", "an arena bump allocator with explicit alignment and reset"),
        ("C", "a slab allocator for fixed-size 64-byte objects with a freelist"),
        ("C", "an open-addressing hash table using Robin Hood probing and FNV-1a"),
        ("C", "a UTF-8 decoder validating overlong encodings and surrogate code points"),
        ("C", "a varint (LEB128) encoder and decoder for unsigned 64-bit integers"),
        ("C", "an IPv6 address parser handling :: zero-compression into 16 bytes"),
        ("C", "a bitset supporting set, clear, test, popcount, and find-first-set"),
        ("C", "an intrusive doubly-linked list using container_of style macros"),
        ("C", "a CRC32C lookup-table implementation with incremental update"),
        ("C", "a binary search returning lower_bound and upper_bound on int64_t arrays"),
        ("C", "a minimal HTTP/1.1 request line and header parser without heap allocation"),
        ("C", "a command-line argument parser supporting short flags, long options, and '--'"),
        ("C", "a fixed-point Q16.16 multiplication, division, and square root library"),
        ("C", "a thread-safe bounded queue using pthread_mutex_t and pthread_cond_t"),
        ("C", "a base64 encoder and decoder with strict padding validation"),
        ("C", "a radix sort for uint32_t arrays using 8-bit passes"),
        ("C", "an in-place Fisher-Yates shuffle using xoshiro256** PRNG"),
        ("C", "a trie storing ASCII strings with prefix deletion and memory cleanup"),
        ("C", "a simple INI configuration file parser invoking a callback per key-value pair"),
        ("C++", "a move-only unique_handle RAII wrapper templated on a custom deleter"),
        ("C++", "a lock-free single-producer single-consumer queue using std::atomic acquire/release"),
        ("C++", "a small-vector container storing up to 8 elements inline before heap spill"),
        ("C++", "a compile-time constexpr FNV-1a string hash and switch-friendly literal"),
        ("C++", "a thread pool with work queue and std::future task submission"),
        ("C++", "a sparse set ECS component storage supporting O(1) add, remove, and dense iteration"),
        ("C++", "a flat sorted map backed by std::vector with lower_bound lookup"),
        ("C++", "an intrusive reference-counted smart pointer with atomic refcount"),
        ("C++", "a scoped timer profiler aggregating call counts and p95 latency"),
        ("C++", "a generic object pool returning custom-deleter std::unique_ptr handles"),
        ("Rust", "a generic binary min-heap with push, pop, peek, and IntoIterator"),
        ("Rust", "a zero-copy line-and-field TSV iterator over &str slices"),
        ("Rust", "an interval merger for Vec<(i64, i64)> with comprehensive unit tests"),
        ("Rust", "a typed state-machine builder for an HTTP connection lifecycle"),
        ("Rust", "a thread-safe TTL cache using RwLock and Instant timestamps"),
        ("Rust", "a small recursive-descent arithmetic parser returning Result<f64, ParseError>"),
        ("Rust", "a disjoint-set union structure with path halving and union by size"),
        ("Rust", "a trie map supporting longest-prefix lookup for URL routing"),
        ("Rust", "a bounded channel wrapper implementing exponential backoff retry on send"),
        ("Rust", "a bit-packed Bloom filter using Vec<u64> with configurable hash count"),
        ("Rust", "a topological dependency resolver detecting and reporting cycle paths"),
        ("Rust", "a custom serde-free JSON lexer emitting typed tokens with byte spans"),
        ("Swift", "a generic MinHeap struct conforming to Sequence and Collection helpers"),
        ("Swift", "an actor-based async image cache with in-flight request deduplication"),
        ("Swift", "a copy-on-write ring buffer backed by a managed buffer class"),
        ("Swift", "a URL query-string parser and builder preserving repeated keys"),
        ("Swift", "a Debouncer actor canceling prior sleeping tasks on rapid input"),
        ("Swift", "a graph shortest-path solver using Dijkstra over Hashable nodes"),
        ("Swift", "a binary search extension on RandomAccessCollection returning partitionPoint"),
        ("Swift", "a lightweight regex-free glob matcher supporting '*', '?', and '[abc]'"),
        ("Swift", "a thread-safe structured logger formatting JSON lines with log levels"),
        ("Swift", "a trie autocomplete engine returning the top-k words by frequency"),
        ("TypeScript", "a deep clone utility handling plain objects, Arrays, Dates, Maps, Sets, and cycles"),
        ("TypeScript", "a Promise pool limiting concurrency to N with ordered result collection"),
        ("TypeScript", "a type-safe event emitter with once(), off(), and typed payload maps"),
        ("TypeScript", "a reactive signal/computed dependency graph with automatic tracking"),
        ("TypeScript", "a sliding-window rate limiter middleware with per-key cleanup"),
        ("TypeScript", "a retry helper with jittered exponential backoff and AbortSignal support"),
        ("TypeScript", "a circuit breaker wrapper tracking rolling failure rates and half-open probes"),
        ("TypeScript", "a tiny virtual DOM diffing function generating patch operations"),
        ("TypeScript", "a URL template matcher extracting typed path parameters like /users/:id/posts/:slug"),
        ("TypeScript", "a deterministic topological sorter for build targets with clear cycle errors"),
        ("Go", "a worker pool using goroutines, channels, and context.Context cancellation"),
        ("Go", "a singleflight helper suppressing duplicate concurrent calls for the same key"),
        ("Go", "a token-bucket rate limiter middleware for net/http handlers"),
        ("Go", "a generic PriorityQueue implementing container/heap with Update support"),
        ("Go", "a streaming NDJSON reader that skips malformed lines while recording errors"),
        ("Go", "a graceful HTTP server shutdown helper draining in-flight requests"),
        ("Go", "a circuit breaker state machine safe for concurrent goroutines"),
        ("Go", "a consistent-hash load balancer supporting dynamic node add/remove"),
        ("Go", "a file-backed write-ahead log with segment rotation"),
        ("Go", "a concurrent directory tree checksum calculator bounded by a semaphore"),
    ]
    qualifiers = [
        "Include clean edge-case handling, brief complexity analysis, and 3 concise unit tests.",
        "Keep the implementation idiomatic, self-contained, and well-commented on tricky invariants.",
        "Explain the key design trade-offs after the code and verify corner cases.",
        "Write clean production-quality code with explicit error handling and a short usage example.",
    ]
    for i, (lang, desc) in enumerate(algo_specs):
        q = qualifiers[i % len(qualifiers)]
        items.append({"domain": "code", "prompt": f"Write {desc} in {lang}. {q}"})

    # 2. SQL & Database queries
    sql_topics = [
        "computing a 7-day rolling revenue average per product category with sparse dates filled",
        "finding the top 3 highest-paid employees per department handling salary ties via DENSE_RANK",
        "detecting user sessions from a raw clickstream table using a 30-minute inactivity gap",
        "building a recursive CTE to traverse an org chart and compute total subtree headcount",
        "calculating monthly cohort retention percentages from signup and activity event tables",
        "identifying consecutive streaks of daily logins of length >= 5 using gaps-and-islands",
        "reconciling double-entry ledger balances and flagging unbalanced journal entries",
        "finding pairs of products most frequently bought together in the same order",
        "computing funnel conversion rates across 4 ordered onboarding steps per week",
        "deduplicating customer records keeping the most recently updated non-null fields per email",
        "detecting anomalous hourly latency spikes exceeding 3 standard deviations above a 14-day baseline",
        "pivoting quarterly sales by region with year-over-year percentage growth",
        "implementing keyset pagination safely on a composite (created_at, id) index",
        "writing a materialized summary refresh query using PostgreSQL MERGE / UPSERT semantics",
        "finding overlapping room reservations in a scheduling table without self-join blowup",
        "computing weighted average cost basis for stock lots using FIFO accounting in SQL",
        "analyzing inventory stockout durations by joining restock and depletion timestamps",
        "building a tag-search query matching items that have ALL required tags and NONE of the excluded tags",
        "calculating p50, p90, and p99 response times per endpoint using percentile_cont",
        "diagnosing why an index on (status, created_at) is not used for a range query and fixing the query",
    ]
    for t in sql_topics:
        items.append({"domain": "code", "prompt": f"Write a PostgreSQL query for {t}. Include the minimal table schema and explain the indexing strategy."})

    # 3. Debugging, refactoring, and code review prompts
    debug_prompts = [
        "A Python asyncio service hangs during shutdown because background tasks ignore CancelledError inside a bare `except Exception:`. Explain why and show the corrected structured concurrency pattern.",
        "A Go service leaks goroutines whenever an HTTP client disconnects before a downstream channel send completes. Show the bug in a short snippet and fix it using select and context.",
        "A Rust function fails the borrow checker when mutably iterating a Vec while reading a sibling field on self. Show a minimal failing example and three clean ways to fix it.",
        "A C program crashes with a subtle strict-aliasing / unaligned-access UB when casting a `uint8_t*` network packet buffer directly to a `struct Header*`. Explain why and rewrite safely with `memcpy`.",
        "A TypeScript React hook suffers from a stale closure inside `setInterval` and fires duplicate fetches under StrictMode. Show the buggy version and the clean fixed implementation.",
        "A Python multiprocessing script deadlocks when using `fork` after threads have acquired logging locks. Explain what happens and show how to fix it with `spawn` and `QueueHandler`.",
        "A SQLite-backed web app throws `database is locked` under moderate concurrent writes. Explain WAL mode, `busy_timeout`, `BEGIN IMMEDIATE`, and show a clean Python wrapper.",
        "A C++ class defines a custom destructor to free a raw pointer but omits copy/move constructors (violating the Rule of Five). Show the double-free bug and refactor using RAII.",
        "A Swift app experiences a retain cycle between a view controller, an async closure, and a Combine sink. Illustrate the cycle and fix it cleanly with `[weak self]`.",
        "A Python floating-point billing function accumulates penny rounding errors using `float`. Refactor it with `decimal.Decimal` and proper banker's rounding plus unit tests.",
        "A Node.js stream pipeline silently drops backpressure when piping a fast readable into a slow writable using `.on('data')`. Rewrite using `stream.promises.pipeline`.",
        "A C integer overflow check `if (a + b < a)` gets optimized away by the compiler for signed `int`. Explain signed overflow UB and show safe overflow checks in C11.",
        "A Python caching decorator holds strong references to `self` on instance methods, leaking memory for every created object. Explain why and write a safe alternative.",
        "A Docker multi-stage build for a Rust binary invalidates the dependency cache on every single source edit. Show the broken Dockerfile and the fixed cached-build Dockerfile.",
        "A Git repository accidentally committed a 200 MB binary 5 commits ago on a feature branch. Walk through the safe commands to remove it cleanly without losing recent code edits.",
        "A Linux shell script breaks on filenames containing spaces, newlines, or leading dashes when looping `for f in $(find ...)`. Rewrite it safely using `find -print0` and `while IFS= read -r -d ''`.",
        "A Python dataclass uses `items: list = []` and a mutable default argument in a helper function. Explain the shared-state bug and refactor cleanly using `field(default_factory=list)`.",
        "A C++ `std::vector` push_back loop invalidates iterators and references held across growth. Show the crash scenario and two clean fixes.",
        "A PostgreSQL migration adds a `NOT NULL` column with a volatile default to a 50-million-row table and locks out production traffic. Show the zero-downtime multi-step migration plan.",
        "A JWT authentication handler accepts `alg: none` and confuses RS256 public keys with HS256 HMAC secrets. Explain both vulnerabilities and show a hardened verification function in Python.",
    ]
    for p in debug_prompts:
        items.append({"domain": "code", "prompt": p})

    # 4. Systems / architecture / CS deep dives (code + technical explanations)
    sys_topics = [
        "how Copy-on-Write (CoW) works in `fork()` and modern filesystems like APFS and Btrfs",
        "how epoll edge-triggered vs level-triggered event loops work and why non-blocking I/O is mandatory",
        "how Raft leader election and log replication maintain safety across network partitions",
        "how LSM-tree compaction strategies (size-tiered vs leveled) trade off write amplification and space amplification",
        "how CPU branch predictors (TAGE / bimodal) work and why branchless code sometimes wins",
        "how Apple Silicon unified memory architecture changes CPU-GPU synchronization and zero-copy buffer sharing",
        "how Metal command buffers, threadgroups, SIMD-groups, and threadgroup memory bank conflicts work",
        "how B+ tree page splits, sibling pointers, and latch crabbing enable concurrent range scans",
        "how write-ahead logging (WAL) with ARIES redo/undo recovery restores a database after a power failure",
        "how memory ordering (`relaxed`, `acquire`, `release`, `seq_cst`) maps to ARM64 `LDAR`/`STLR` instructions",
        "how HTTP/2 header compression (HPACK), multiplexing, and flow-control windows operate",
        "how TLS 1.3 reduces handshake latency to 1-RTT and provides forward secrecy via ECDHE",
        "how consistent hashing with bounded loads prevents hot-shard cascading failures",
        "how speculative decoding verifies a draft tree in one target forward pass while preserving the exact target distribution",
        "how KV cache quantization (per-group Q4/Q8) reduces LLM decode bandwidth while bounding attention error",
        "how FlashAttention tiles Q/K/V in SRAM with online softmax rescaling to avoid materializing the N×N matrix",
        "how garbage collection write barriers (card marking vs SATB) coordinate mutators with concurrent collectors",
        "how Linux cgroups v2 and namespaces isolate CPU, memory, PIDs, and network stacks in containers",
        "how DNS resolution, authoritative delegation, caching TTLs, and DNSSEC signatures work end-to-end",
        "how virtual memory TLBs, ASIDs, huge pages, and hardware page-table walks work on ARM64",
        "how bloom filters and cuckoo filters differ in deletion support, false-positive rate, and cache locality",
        "how Paxos and Raft compare on leader leases, membership changes, and log holes",
        "how SIMD auto-vectorization works in LLVM and what aliasing or loop-carried dependencies block it",
        "how QUIC connection migration survives Wi-Fi to cellular IP changes using connection IDs",
        "how NVMe queues, DMA scatter-gather lists, and `F_NOCACHE` direct I/O bypass the OS page cache",
        "how compiler SSA form enables dead-code elimination, GVN, and register allocation via graph coloring",
        "how dynamic linkers resolve symbols lazily via PLT/GOT and why RELRO hardens binaries",
        "how MVCC snapshot isolation in PostgreSQL avoids read-write locks and creates write-skew anomalies",
        "how Merkle trees enable O(log N) inclusion proofs and fast anti-entropy sync in distributed stores",
        "how tokenizers (BPE vs Unigram LM) split text into subwords and why byte-fallback eliminates UNK tokens",
        "how mixture-of-experts (MoE) load balancing and top-k routing affect batching efficiency",
        "how Walsh-Hadamard rotations spread outlier activation/weight magnitudes before low-bit quantization",
        "how lock-free hazard pointers and epoch-based reclamation solve safe memory reclamation in C++/Rust",
        "how zero-knowledge SNARKs compress verification time using polynomial commitments (high-level intuition)",
        "how WebAssembly linear memory, sandboxing, and component model interfaces work",
        "how Git stores commits, trees, blobs, and packfiles with delta compression",
        "how TCP BBR estimates bottleneck bandwidth and minimum RTT instead of relying on packet loss",
        "how distributed tracing propagates W3C `traceparent` context across async RPC boundaries",
        "how Kafka partitions, consumer groups, and offset commits guarantee per-key ordering",
        "how SQLite's B-tree pager, freelist, and rollback journal achieve atomic commits on POSIX filesystems",
    ]
    for t in sys_topics:
        items.append({"domain": "code", "prompt": f"Explain {t}. Use concrete mechanics, small diagrams or pseudocode where helpful, and highlight practical failure modes."})

    # 5. Additional varied coding tasks (Bash, Python stdlib, testing, CLI tools, numerical, ML)
    extra_code = [
        ("Python", "a mini autograd engine supporting +, *, pow, tanh, and backward() topological reverse-mode differentiation"),
        ("Python", "a 2D convolution function using NumPy stride tricks without explicit spatial loops"),
        ("Python", "a numerically stable log-sum-exp, softmax, and cross-entropy loss in pure NumPy"),
        ("Python", "a K-means++ clustering algorithm in NumPy with inertia convergence check"),
        ("Python", "a PCA implementation via SVD in NumPy supporting fit, transform, and inverse_transform"),
        ("Python", "a fast Walsh-Hadamard transform (FWHT) for power-of-two vectors in NumPy"),
        ("Python", "a mini BPE tokenizer trainer and encoder on UTF-8 byte sequences"),
        ("Python", "a cosine annealing learning rate scheduler with linear warmup and step inspection"),
        ("Python", "a CLI tool using argparse that finds duplicate files in a directory by size then partial/full SHA-256"),
        ("Python", "a markdown table formatter that aligns columns cleanly while preserving inline code pipes"),
        ("Python", "a minimal HTTP proxy server using asyncio streams with connect timeout handling"),
        ("Python", "a structured config loader merging defaults, YAML/JSON file, and prefixed environment variables"),
        ("Python", "a property-based shrinking test helper that generates random lists and shrinks failing counterexamples"),
        ("Python", "a weighted random sampler implementing Vose's Alias Method in O(1) per draw"),
        ("Python", "a dependency injection container supporting singleton and transient factories with cycle detection"),
        ("Python", "a simple SQLite migration runner tracking applied version numbers and checksums"),
        ("Python", "a calendar availability finder returning free 30-minute slots across N participants' busy intervals"),
        ("Python", "a graph coloring greedy solver using Welsh-Powell degree ordering"),
        ("Python", "a matrix chain multiplication DP optimizer returning both min cost and optimal parenthesization"),
        ("Python", "a sliding-window maximum deque function running in O(n) time"),
        ("Python", "a longest increasing subsequence solver in O(n log n) returning the actual sequence"),
        ("Python", "a trie-backed spell checker returning all dictionary words within Levenshtein distance <= 2"),
        ("Python", "a polynomial arithmetic class supporting add, mul, evaluate (Horner), and derivative"),
        ("Python", "a 2D convex hull solver using Andrew's monotone chain algorithm"),
        ("Python", "a line-segment intersection tester handling collinear overlapping segments"),
        ("Python", "a discrete-event simulator for an M/M/k service queue reporting average wait time and utilization"),
        ("Python", "a topological makefile-like build runner checking file mtimes to skip up-to-date targets"),
        ("Python", "a minimal Jinja-like template renderer supporting {{ var }}, {% if %}, and {% for %}"),
        ("Python", "a thread-safe rotating file logger writing gzipped archives when size exceeds a threshold"),
        ("Python", "a safe URL sanitizer that rejects javascript:/data: schemes and normalizes relative paths"),
        ("C", "a 2D matrix transpose using cache-friendly 16x16 tiling"),
        ("C", "a quicksort with median-of-three pivot selection and insertion-sort cutoff"),
        ("C", "a binary heap priority queue in plain C with dynamic array resizing"),
        ("C", "a streaming SHA-256 implementation with init, update, and final functions"),
        ("C", "a minimal bump-allocated JSON string unescaper handling \\uXXXX escapes"),
        ("C", "a ring-buffered printf logger writing to a fixed 4 KB static buffer without malloc"),
        ("C", "a Morton code (Z-order curve) 2D interleaver and de-interleaver using bit-twiddling"),
        ("C", "a 64-bit SipHash-2-4 keyed hash function"),
        ("C", "a red-black tree lookup and rotation helper for integer keys"),
        ("C", "a simple regex matcher supporting '.', '*', '^', and '$' recursively"),
        ("Rust", "a generic RingBuffer<T, const N: usize> using MaybeUninit with safe Drop"),
        ("Rust", "a command pipeline runner spawning two child processes connected via stdout->stdin pipe"),
        ("Rust", "a markdown frontmatter extractor splitting YAML header from body without external crates"),
        ("Rust", "a streaming run-length encoder/decoder implementing Iterator"),
        ("Rust", "an Arena<T> returning generational indices (index, generation) to prevent ABA bugs"),
        ("Rust", "a weighted reservoir sampler for streaming logs"),
        ("Rust", "a rate-limited async stream wrapper without relying on external timer crates"),
        ("Rust", "a tiny stack-based bytecode VM supporting arithmetic, jumps, and local variables"),
        ("Rust", "a deterministic UUIDv7 generator formatting millisecond timestamps"),
        ("Rust", "a parallel merge sort using std::thread::scope with sequential fallback below 4096 elements"),
        ("Swift", "a generic Result-based parser combinator library with map, flatMap, and choice"),
        ("Swift", "a bit-stream reader/writer for packing arbitrary bit widths into Data"),
        ("Swift", "a rate-limited AsyncSequence transforming bursts into paced elements"),
        ("Swift", "a diffable tree snapshot builder for nested sidebar items"),
        ("Swift", "a lightweight dependency graph topological sorter throwing on cycles"),
        ("Swift", "a fixed-size circular moving average calculator for sensor readings"),
        ("Swift", "a key-path based multi-criteria sort descriptor composer"),
        ("Swift", "a clean Codable wrapper that tolerates string-encoded numbers in messy JSON"),
        ("Swift", "an actor-backed connection pool with checkout timeout and health checks"),
        ("Swift", "a spatial hash grid for fast 2D collision broad-phase queries"),
        ("TypeScript", "a finite state machine hook with discriminated union actions and exhaustive checks"),
        ("TypeScript", "a schema validator supporting string, number, array, object, and optional fields with typed inference"),
        ("TypeScript", "a tiny observable stream class with map, filter, debounce, and unsubscribe"),
        ("TypeScript", "a deterministic seeded PRNG (Mulberry32) with weighted choice and shuffle helpers"),
        ("TypeScript", "a batching DataLoader coalescing single-key lookups within the same microtask tick"),
        ("TypeScript", "a safe deep-merge utility rejecting `__proto__` and `constructor` prototype pollution"),
        ("TypeScript", "an immutable undo/redo history manager with bounded stack depth"),
        ("TypeScript", "a cron-like interval scheduler with drift compensation"),
        ("TypeScript", "a CSV-to-typed-object converter with header validation and coercion errors"),
        ("TypeScript", "a structured diff formatter comparing two nested JSON objects"),
        ("Go", "a lock-free atomic metrics counter registry supporting snapshots and resets"),
        ("Go", "a bounded concurrent crawler respecting per-host rate limits and context cancellation"),
        ("Go", "a tiny HTTP router supporting path params and middleware chaining using only stdlib"),
        ("Go", "a streaming tar.gz archive builder skipping symlinks outside the root directory"),
        ("Go", "a generic RingBuffer[T] with Push, Pop, and Snapshot methods"),
        ("Go", "a backoff retry helper distinguishing retryable vs permanent errors via errors.As"),
        ("Go", "a clean io.Reader wrapper that enforces a read timeout and byte limit"),
        ("Go", "a batching flusher that flushes either every N items or every T milliseconds"),
        ("Go", "a tiny pub/sub broker with non-blocking slow-consumer drop counters"),
        ("Go", "a deterministic table-driven test suite for a semantic version (SemVer) parser and comparator"),
        ("Bash", "a portable bash script using `set -euo pipefail` that monitors disk usage across mounts and outputs JSON alerts"),
        ("Bash", "a bash script that safely rotates timestamped backups keeping the last 7 daily and 4 weekly archives"),
        ("Bash", "a bash script that parses Nginx access logs with awk to print the top 10 endpoints by p95 latency and 5xx rate"),
        ("Bash", "a bash script that runs a command with exponential backoff retry up to 5 times while preserving exit status"),
        ("Bash", "a bash script that verifies SHA-256 checksums in parallel using xargs and prints a clean pass/fail summary"),
        ("C++", "a constexpr lookup table generator for 8-bit bit-reversal and popcount"),
        ("C++", "a lock-free ring buffer with cache-line padding (`alignas(64)`) to prevent false sharing"),
        ("C++", "a zero-allocation string_view splitter iterator"),
        ("C++", "a typed variant visitor implementing a small JSON value AST and serializer"),
        ("C++", "a simple coroutine-free async callback chain or expected<T, E> monadic error pipeline"),
        ("C++", "a 2D BSP tree builder for static room partitioning"),
        ("C++", "a fixed-capacity circular deque supporting O(1) push/pop at both ends"),
        ("C++", "a custom PMR-like monotonic buffer resource with upstream fallback"),
        ("C++", "a SIMD-friendly Structure-of-Arrays (SoA) particle updater"),
        ("C++", "a compact bit-packed trie (LOUDS-style or static array) for dictionary lookup"),
        ("Python", "a minimal GraphQL-like query subset parser selecting nested fields from Python dicts"),
        ("Python", "a finite-difference 1D heat equation solver checking the CFL stability condition"),
        ("Python", "a Monte Carlo European option pricer with antithetic variates for variance reduction"),
        ("Python", "a Viterbi decoder for a discrete Hidden Markov Model in log space"),
        ("Python", "a beam search decoder with length penalty over a toy transition log-prob function"),
        ("Python", "a minimal SQL WHERE-clause evaluator supporting =, !=, <, >, IN, AND, OR"),
        ("Python", "a Raft-style term/vote state transition simulator for 3 nodes in pure Python"),
        ("Python", "a deterministic mock clock for testing timeout and retry logic without real sleeps"),
        ("Python", "a clean CLI progress bar / ETA renderer that gracefully falls back when stdout is not a TTY"),
        ("Python", "a dependency license auditor parsing pyproject.toml / requirements files and flagging mismatches"),
        ("Python", "a sparse CSR matrix class supporting matrix-vector multiplication and transpose"),
        ("Python", "a fast 1D median filter using two heaps (max-heap + min-heap) with lazy deletion"),
        ("Python", "a minimum-cost spanning arborescence or Prim's algorithm using heapq on adjacency lists"),
        ("Python", "a bidirectional BFS shortest-path finder on an unweighted social graph"),
        ("Python", "a thread-safe circuit breaker decorator configurable by failure threshold and recovery window"),
        ("Python", "a compact bitarray class backed by bytearray supporting slicing and bitwise ops"),
        ("Python", "a simple recursive glob-to-regex compiler supporting `**`, `*`, `?`, and character classes"),
        ("Python", "a streaming percentile estimator using P-square or Reservoir quantiles"),
        ("Python", "a clean async WebSocket-style frame parser (RFC 6455 header/masking) for binary payloads"),
        ("Python", "a structured diff viewer for two Python dictionaries highlighting added, removed, and changed paths"),
        ("Rust", "a zero-copy INI parser returning borrowed (&str, &str) slices"),
        ("Rust", "a tiny HTTP/1.1 chunked transfer-encoding decoder state machine"),
        ("Rust", "a generic Memoizer with bounded capacity using a ring eviction queue"),
        ("Rust", "a lock-free atomic sequence counter (seqlock) reader/writer for Copy structs"),
        ("Rust", "a small matrix type supporting multiplication, transpose, and LU decomposition"),
        ("TypeScript", "a custom URLSearchParams serializer supporting nested brackets like filter[status]=open"),
        ("TypeScript", "a tiny virtualized list window calculator returning visible start/end indices and spacer heights"),
        ("TypeScript", "a resilient fetch wrapper with ETag conditional caching and 304 handling"),
        ("TypeScript", "a deterministic topological orderer for database table seeding given foreign keys"),
        ("TypeScript", "a token-stream syntax highlighter for JSON returning span tokens"),
        ("Go", "a minimal DNS wire-format domain name encoder/decoder handling pointer compression"),
        ("Go", "a thread-safe sliding-window histogram tracking request latencies over the last 60 seconds"),
        ("Go", "a clean flag/config validator returning aggregated field errors"),
        ("Go", "a zero-allocation byte scanner splitting records on a multi-byte delimiter"),
        ("Go", "a simple leader-lease mock demonstrating fencing tokens to prevent stale writes"),
        ("Swift", "a clean AsyncThrowingStream adapter wrapping a delegate-based event producer"),
        ("Swift", "a generic Trie storing CaseInsensitive keys with prefix suggestion ranking"),
        ("Swift", "a lightweight SQLite C-API Swift wrapper safely binding text and int64 parameters"),
        ("Swift", "a monotonic deadline timer utility using ContinuousClock"),
        ("Swift", "a compact bitset struct supporting set algebra (union, intersection, symmetricDifference)"),
        ("C", "a zero-copy ring buffer for variable-length framed messages with length prefixes"),
        ("C", "a branchless UTF-8 leading-byte length classifier and codepoint validator"),
        ("C", "a compact sparse bit-vector supporting rank and select queries"),
        ("C", "a tiny coroutine-style Duff's device state machine parser for TLV packets"),
        ("C", "a fast binary-to-hex and hex-to-binary converter with strict error reporting"),
        ("Python", "a clean Python wrapper around `subprocess.run` capturing streamed stdout/stderr lines with a hard timeout"),
        ("Python", "a deterministic JSON canonicalizer (RFC 8785 JCS subset) for stable cryptographic signing"),
        ("Python", "a minimal spreadsheet formula evaluator resolving cell references (A1, B2) and detecting circular refs"),
        ("Python", "a clean implementation of Tarjan's bridges and articulation points in an undirected graph"),
        ("Python", "a multi-key radix trie for IPv4 longest-prefix-match routing tables"),
        ("Python", "a pure-Python Reed-Solomon GF(256) arithmetic helper (add, mul, inv, poly eval)"),
        ("Python", "a clean implementation of Miller-Rabin deterministic primality test for 64-bit integers"),
        ("Python", "a clean implementation of the Hungarian algorithm (Kuhn-Munkres) for minimum-cost bipartite matching"),
        ("Python", "a clean implementation of Manacher's O(n) longest palindromic substring algorithm"),
        ("Python", "a clean implementation of Z-algorithm string matching with pattern search helper"),
        ("Python", "a clean implementation of Floyd-Warshall all-pairs shortest paths with path reconstruction"),
        ("Python", "a clean implementation of Knuth's dancing links / backtracking Sudoku solver"),
        ("Python", "a clean implementation of 2D prefix sums and difference arrays for O(1) submatrix updates"),
        ("Python", "a clean implementation of Mo's algorithm for offline range distinct-element queries"),
        ("Python", "a clean implementation of Heavy-Light Decomposition (HLD) outline on a tree"),
        ("Python", "a clean implementation of a lazy-propagation segment tree supporting range add and range min"),
        ("Python", "a clean implementation of a treap (randomized BST) supporting split and merge"),
        ("Python", "a clean implementation of a persistent segment tree for kth-smallest range queries"),
        ("Python", "a clean implementation of Hopcroft-Karp maximum bipartite matching"),
        ("Python", "a clean implementation of Pollard's rho integer factorization helper"),
        ("Python", "a clean implementation of Strassen's matrix multiplication with naive base-case threshold"),
        ("Python", "a clean implementation of an iterative Cooley-Tukey FFT on power-of-two complex arrays"),
        ("Python", "a clean implementation of a 2D A* planner with diagonal octile heuristic and tie-breaking"),
        ("Python", "a clean implementation of simulated annealing for the Traveling Salesperson Problem"),
        ("Python", "a clean implementation of an Alpha-Beta pruning Tic-Tac-Toe / Connect-4 minimax engine"),
        ("Python", "a clean implementation of a Bloom-filtered LSM memtable + immutable SSTable stub"),
        ("Python", "a clean implementation of a Vector Clock class supporting increment, merge, and causal comparison"),
        ("Python", "a clean implementation of a G-Counter and PN-Counter CRDT with merge associativity tests"),
        ("Python", "a clean implementation of an OR-Set (Observed-Remove Set) CRDT"),
        ("Python", "a clean implementation of a Merkle tree supporting proof generation and verification"),
        ("Python", "a clean implementation of a Shamir's Secret Sharing scheme over a prime field"),
        ("Python", "a clean implementation of a tiny regex NFA engine using Thompson's construction"),
        ("Python", "a clean implementation of a Pratt parser for infix/prefix operators with precedence"),
        ("Python", "a clean implementation of an Earley or CYK context-free grammar parser"),
        ("Python", "a clean implementation of a Hindley-Milner unification algorithm for simple type expressions"),
        ("Python", "a clean implementation of a tiny Lisp/Scheme evaluator supporting define, lambda, let, and closures"),
        ("Python", "a clean implementation of a stack-based RPN calculator with user-defined variables"),
        ("Python", "a clean implementation of an Ear-clipping polygon triangulator for simple 2D polygons"),
        ("Python", "a clean implementation of a Barnes-Hut 2D quadtree gravity force approximator"),
        ("Python", "a clean implementation of a Perlin / value 2D noise generator with octave fBm"),
        ("Python", "a clean implementation of a marching squares contour extractor on a 2D scalar grid"),
        ("Python", "a clean implementation of a Voronoi / Delaunay Bowyer-Watson 2D triangulation"),
        ("Python", "a clean implementation of a Kalman filter for 1D constant-velocity target tracking"),
        ("Python", "a clean implementation of a PID controller with anti-windup clamping and derivative filtering"),
        ("Python", "a clean implementation of a Butterworth 1st/2nd-order digital low-pass biquad filter"),
        ("Python", "a clean implementation of a conjugate gradient solver for symmetric positive-definite systems"),
        ("Python", "a clean implementation of a 4th-order Runge-Kutta (RK4) ODE integrator tested on harmonic motion"),
        ("Python", "a clean implementation of cubic spline interpolation through sorted (x, y) control points"),
        ("Python", "a clean implementation of Newton-Raphson and Brent's root-finding methods"),
        ("Python", "a clean implementation of Nelder-Mead simplex optimization for 2D functions"),
    ]
    for i, (lang, desc) in enumerate(extra_code):
        q = qualifiers[(i + 1) % len(qualifiers)]
        items.append({"domain": "code", "prompt": f"Implement {desc} in {lang}. {q}"})

    rng.shuffle(items)
    assert len(items) >= 375, f"Need >=375 code prompts, got {len(items)}"
    return items[:375]


def build_math_prompts(rng: random.Random) -> List[Dict]:
    items = []

    # 1. Parameterized algebra, quadratics, logs, systems, sequences
    for idx in range(55):
        kind = idx % 11
        if kind == 0:
            a, b, c = rng.randint(2, 9), rng.randint(3, 15), rng.randint(1, 12)
            p = f"Solve step by step: Find all real solutions to {a}x^2 - {b}x + {c} = 0, and find the vertex and axis of symmetry of the parabola y = {a}x^2 - {b}x + {c}."
        elif kind == 1:
            r1, r2 = rng.randint(2, 6), rng.randint(2, 6)
            while r1 == r2:
                r2 = rng.randint(2, 7)
            c1, c2 = rng.randint(1, 5), rng.randint(1, 5)
            a0, a1 = c1 + c2, c1 * r1 + c2 * r2
            s1, p1 = r1 + r2, r1 * r2
            p = f"Solve step by step: Find the closed-form solution for the linear recurrence a_n = {s1}*a_{{n-1}} - {p1}*a_{{n-2}} with a_0 = {a0} and a_1 = {a1}. Verify for n = 2 and n = 3."
        elif kind == 2:
            a, b, rhs = rng.randint(2, 7), rng.randint(1, 8), rng.randint(4, 9)
            p = f"Solve step by step: Find all real values of x satisfying log_2(x + {a}) + log_2(x - {b}) = {rhs}. Be sure to check domain restrictions."
        elif kind == 3:
            n = rng.randint(120, 950)
            d1, d2 = rng.choice([(3, 7), (4, 6), (3, 8), (5, 7), (4, 9), (6, 9)])
            p = f"Solve step by step: Find the sum of all positive integers up to {n} that are divisible by {d1} or {d2}, using inclusion-exclusion."
        elif kind == 4:
            a, b, c, d = rng.randint(1, 6), rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 6)
            p = f"Solve step by step: Compute the eigenvalues, trace, determinant, and eigenvectors of the 2x2 matrix [[{a}, {b}], [{c}, {d}]]."
        elif kind == 5:
            r = rng.randint(2, 8)
            h = rng.randint(5, 16)
            fin = round(rng.uniform(0.4, 1.5), 2)
            fout = round(rng.uniform(0.05, fin * 0.4), 2)
            pct = rng.choice([60, 70, 75, 80, 85])
            p = f"Solve step by step: A cylindrical tank has radius {r} m and height {h} m. Water flows in at {fin} m^3/min and drains at {fout} m^3/min. How many minutes does it take to reach {pct}% capacity?"
        elif kind == 6:
            principal = rng.choice([12000, 18000, 25000, 32000, 45000])
            apr = rng.choice([4.5, 5.4, 6.0, 7.2, 8.4])
            months = rng.choice([24, 36, 48, 60])
            p = f"Solve step by step: A loan of ${principal:,} carries {apr}% annual interest compounded monthly. Derive and compute the fixed monthly payment to pay it off in {months} months."
        elif kind == 7:
            t1, t2 = rng.randint(3, 10), rng.randint(4, 12)
            t3 = rng.randint(6, 18)
            p = f"Solve step by step: Pipe A can fill a reservoir in {t1} hours, Pipe B can fill it in {t2} hours, and Drain C can empty it in {t3} hours. If all three are opened simultaneously, how long does it take to fill the reservoir?"
        elif kind == 8:
            c1, c2 = rng.randint(10, 30), rng.randint(45, 80)
            target = rng.randint(c1 + 5, c2 - 5)
            vol = rng.choice([20, 30, 40, 50, 60])
            p = f"Solve step by step: How many liters of a {c1}% saline solution must be mixed with a {c2}% saline solution to obtain {vol} liters of a {target}% saline solution?"
        elif kind == 9:
            a1, d = rng.randint(3, 19), rng.randint(2, 9)
            n = rng.randint(15, 45)
            p = f"Solve step by step: An arithmetic sequence has first term {a1} and common difference {d}. Find the {n}th term, the sum of the first {n} terms, and how many terms are needed for the sum to exceed 5000."
        else:
            x0, y0 = rng.randint(-5, 5), rng.randint(-5, 5)
            a, b, c = rng.randint(1, 6), rng.randint(1, 6), rng.randint(-12, 12)
            p = f"Solve step by step: Find the shortest perpendicular distance from the point ({x0}, {y0}) to the line {a}x + {b}y + ({c}) = 0, and find the foot of the perpendicular."
        items.append({"domain": "math", "prompt": p})

    # 2. Probability, Bayes, Combinatorics, Statistics (strictly unique parameterizations)
    prob_words = ["MISSISSIPPI", "COMBINATORICS", "MATHEMATICS", "PROBABILITY", "BOOKKEEPER", "ALGORITHMIC"]
    prob_pwin = ["1/3", "2/5", "3/7", "1/4", "3/8", "2/7"]
    prob_lam = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    prob_ntot = [80, 100, 120, 150, 180, 200]
    prob_hats = [5, 6, 7, 8, 9, 10]
    prob_dice = [4, 5, 6, 7, 8, 10]
    for idx in range(60):
        kind = idx % 10
        j = idx // 10
        if kind == 0:
            r, b, g = 3 + j, 4 + (j % 4), 2 + ((j * 2) % 5)
            k = 3 if j % 2 == 0 else 4
            p = f"Solve step by step: An urn contains {r} red, {b} blue, and {g} green balls. {k} balls are drawn without replacement. What is the probability of drawing at least 2 red balls?"
        elif kind == 1:
            p_a = [30, 40, 50, 55, 65, 70][j]
            d_a = [1, 2, 2, 3, 1, 3][j]
            d_b = [4, 5, 6, 7, 8, 6][j]
            p = f"Solve step by step: Supplier A provides {p_a}% of chips with a {d_a}% defect rate, while Supplier B provides {100-p_a}% with a {d_b}% defect rate. Given a randomly selected chip is defective, what is the probability it came from Supplier B?"
        elif kind == 2:
            word = prob_words[j]
            p = f"Solve step by step: How many distinct permutations can be formed from all letters of the word '{word}'? Also find how many of them keep all occurrences of the most frequent letter adjacent."
        elif kind == 3:
            n = prob_dice[j]
            p = f"Solve step by step: A fair 6-sided die is rolled {n} times. Compute the probability of getting at least one 6, the expected number of 6s, and the variance of the count of 6s."
        elif kind == 4:
            lam = prob_lam[j]
            p = f"Solve step by step: Requests arrive at a server according to a Poisson process with mean {lam} per minute. Find the probability of receiving 0, 1, or at most 2 requests in a 1-minute interval."
        elif kind == 5:
            prev = [0.2, 0.5, 1.0, 2.0, 4.0, 5.0][j]
            sens = [94, 95, 97, 98, 99, 96][j]
            spec = [90, 92, 95, 96, 98, 94][j]
            p = f"Solve step by step: A diagnostic test has {sens}% sensitivity and {spec}% specificity for a condition with {prev}% prevalence. Compute the positive predictive value (PPV) for a single positive test and for two independent positive tests."
        elif kind == 6:
            n_items = 9 + j * 2
            k_bins = 3 + (j % 3)
            p = f"Solve step by step: Using stars and bars, how many ways can {n_items} identical tasks be distributed among {k_bins} distinct workers if (a) any worker may receive 0 tasks, and (b) every worker must receive at least 1 task?"
        elif kind == 7:
            p_win = prob_pwin[j]
            p = f"Solve step by step: In a repeated independent game where each round succeeds with probability {p_win}, compute the expected number of rounds until the first success and the expected number of rounds until two consecutive successes."
        elif kind == 8:
            n_tot = prob_ntot[j]
            a_cnt = int(n_tot * 0.55)
            b_cnt = int(n_tot * 0.45)
            c_cnt = int(n_tot * 0.30)
            ab = int(n_tot * 0.20)
            bc = int(n_tot * 0.15)
            ac = int(n_tot * 0.10)
            abc = int(n_tot * 0.05)
            p = f"Solve step by step: In a survey of {n_tot} engineers, {a_cnt} use Python, {b_cnt} use Rust, {c_cnt} use Go; {ab} use Python & Rust, {bc} use Rust & Go, {ac} use Python & Go, and {abc} use all three. How many use none of the three, and how many use exactly one?"
        else:
            n = prob_hats[j]
            p = f"Solve step by step: {n} people check their hats at a coat check and the hats are returned uniformly at random. What is the expected number of people who receive their own hat, and what is the probability that nobody receives their own hat (derangements)?"
        items.append({"domain": "math", "prompt": p})

    # 3. Calculus, ODEs, Series, Linear Algebra, Number Theory, Geometry, Proofs
    curated_math = [
        "Solve step by step: Evaluate the definite integral of x^2 * e^x from 0 to 1 using integration by parts.",
        "Solve step by step: Evaluate the integral of 1 / (x^2 + 4x + 13) dx by completing the square and trig/arctan substitution.",
        "Solve step by step: Find the maximum volume of a closed right circular cylinder that has a total surface area of 150*pi square centimeters.",
        "Solve step by step: Find the Taylor series of ln(1 + x) centered at x = 0 up to the x^5 term, determine its radius of convergence, and estimate ln(1.2).",
        "Solve step by step: Solve the first-order linear differential equation dy/dx + 2*y = 6*e^x with initial condition y(0) = 4.",
        "Solve step by step: Solve the second-order ODE y'' - 5y' + 6y = 0 with y(0) = 2 and y'(0) = 5.",
        "Solve step by step: Compute the limit as x -> 0 of (sin(3x) - 3x) / x^3 using both L'Hopital's rule and Taylor expansion.",
        "Solve step by step: Find all local extrema and inflection points of f(x) = x^4 - 4x^3 + 10.",
        "Solve step by step: Compute the area enclosed between the curves y = x^2 - 2x and y = 4 - x^2.",
        "Solve step by step: Use Lagrange multipliers to maximize f(x, y) = x*y subject to the ellipse constraint x^2/9 + y^2/4 = 1.",
        "Solve step by step: Compute the gradient, directional derivative in direction (3, 4), and tangent plane to z = x^2*y + sin(y) at (1, 0).",
        "Solve step by step: Evaluate the improper integral from 1 to infinity of 1 / (x * (ln x)^2) dx and check convergence.",
        "Solve step by step: Compute the arc length of the curve y = (2/3) * x^(3/2) from x = 0 to x = 3.",
        "Solve step by step: Determine whether the infinite series sum_{n=1}^inf (n^2 / 2^n) converges, and compute its exact sum.",
        "Solve step by step: Compute the exact value of the Gaussian integral int_{-inf}^{inf} e^{-a*x^2} dx for a > 0 via polar coordinates.",
        "Solve step by step: Find the volume of the solid formed by rotating y = sqrt(x) around the x-axis from x = 0 to x = 4, and also around the y-axis.",
        "Solve step by step: Evaluate the double integral of (x + 2y) over the triangular region bounded by x = 0, y = 0, and x + y = 2.",
        "Solve step by step: Use the divergence theorem or direct parameterization to compute the line integral of F = (-y, x) around the unit circle.",
        "Solve step by step: Find the orthogonal projection of v = (3, 4, 5) onto the subspace spanned by u1 = (1, 1, 0) and u2 = (0, 1, 1).",
        "Solve step by step: Apply Gram-Schmidt orthonormalization to the vectors (1, 1, 1), (1, 0, 1), and (0, 1, 1).",
        "Solve step by step: Find the least-squares best-fit line y = mx + b for the points (0, 1), (1, 2), (2, 2), (3, 4) using the normal equations.",
        "Solve step by step: Compute the SVD of the 2x2 matrix A = [[3, 0], [0, -2]] and verify A = U * Sigma * V^T.",
        "Solve step by step: Prove that if A is a real symmetric matrix, eigenvectors corresponding to distinct eigenvalues are orthogonal.",
        "Solve step by step: Compute the determinant and inverse of the 3x3 matrix [[2, 1, 0], [1, 3, 1], [0, 1, 2]].",
        "Solve step by step: Find a basis for the null space and column space of [[1, 2, 1, 3], [2, 4, 3, 7], [1, 2, 2, 4]] and verify Rank-Nullity.",
        "Solve step by step: Use the Euclidean algorithm to compute gcd(462, 1071) and express it as a Bezout linear combination 462*x + 1071*y.",
        "Solve step by step: Solve the system of congruences x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7) using the Chinese Remainder Theorem.",
        "Solve step by step: Compute 7^2025 mod 13 using Fermat's Little Theorem.",
        "Solve step by step: Find the last two digits of 3^1000 using Euler's totient theorem.",
        "Solve step by step: Prove by mathematical induction that sum_{k=1}^n k^3 = (n(n+1)/2)^2 for all integers n >= 1.",
        "Solve step by step: Prove that sqrt(3) is irrational using proof by contradiction.",
        "Solve step by step: Prove that there are infinitely many primes congruent to 3 (mod 4).",
        "Solve step by step: Find all integer solutions to the linear Diophantine equation 15x + 21y = 33.",
        "Solve step by step: How many trailing zeros does 100! (100 factorial) have in base 10, and what is the exponent of 2 in 100!?",
        "Solve step by step: Use the Pigeonhole Principle to prove that among any 5 points inside a unit square of side length 1, two are at distance <= sqrt(2)/2.",
        "Solve step by step: Derive the formula for the sum of the first n Fibonacci numbers F_1 + F_2 + ... + F_n = F_{n+2} - 1 and prove it.",
        "Solve step by step: Find the number of ways to tile a 2 x 10 rectangle using 1 x 2 dominoes and explain the recurrence.",
        "Solve step by step: Compute the Catalan number C_5 and explain two distinct combinatorial objects it counts.",
        "Solve step by step: A triangle has side lengths 7, 8, and 9. Compute its area using Heron's formula, its circumradius, and its inradius.",
        "Solve step by step: Two circles of radius 5 have centers 6 units apart. Compute the exact area of their intersection lens.",
        "Solve step by step: A regular hexagon is inscribed in a circle of radius 10. Compute the area between the circle and the hexagon.",
        "Solve step by step: Find the equation of the circle passing through the points (1, 0), (0, 1), and (3, 4).",
        "Solve step by step: Prove the Cauchy-Schwarz inequality (sum a_i b_i)^2 <= (sum a_i^2)(sum b_i^2) and state when equality holds.",
        "Solve step by step: Prove AM-GM for two and three nonnegative reals, and use it to minimize x + 16/x for x > 0.",
        "Solve step by step: A Markov chain has transition matrix [[0.8, 0.2], [0.3, 0.7]]. Find its stationary distribution and 2-step transition matrix.",
        "Solve step by step: In a coupon collector problem with 6 distinct coupons, compute the exact expected number of draws to collect all 6.",
        "Solve step by step: Two independent Uniform(0, 1) random variables X and Y are chosen. Find P(X + Y <= 1.2) and E[max(X, Y)].",
        "Solve step by step: A random variable X follows an Exponential distribution with rate lambda = 0.5. Prove its memoryless property and compute E[X^2].",
        "Solve step by step: Compute the entropy H(X) in bits of a discrete distribution (1/2, 1/4, 1/8, 1/8) and its KL divergence from the uniform distribution.",
        "Solve step by step: Show that the sum of two independent Normal random variables N(mu1, s1^2) and N(mu2, s2^2) has mean mu1+mu2 and variance s1^2+s2^2 using MGFs.",
        "Solve step by step: Solve the minimax value and mixed-strategy Nash equilibrium of the zero-sum payoff matrix [[3, -1], [-2, 4]].",
        "Solve step by step: Using generating functions, find the number of nonnegative integer solutions to x1 + x2 + x3 = 10 with x1 <= 4.",
        "Solve step by step: Compute the chromatic polynomial of a cycle graph C_4 and verify for k = 2 and k = 3 colors.",
        "Solve step by step: Prove Euler's formula V - E + F = 2 for connected planar graphs and deduce that K_5 is non-planar.",
        "Solve step by step: A binary tree has n internal nodes, each with exactly 2 children. Prove it has n + 1 leaves.",
        "Solve step by step: Derive the time complexity of T(n) = 2*T(n/2) + n*log(n) using a recursion tree.",
        "Solve step by step: Derive the closed form of the Master Theorem solution for T(n) = 4*T(n/2) + n^2 and T(n) = 3*T(n/2) + n.",
        "Solve step by step: Compute the exact derivative of f(x) = x^x for x > 0 and find where it attains its minimum.",
        "Solve step by step: Evaluate the integral of sin^3(x) * cos^2(x) dx.",
        "Solve step by step: Find the Fourier series coefficients of the 2*pi-periodic square wave f(x) = 1 on (0, pi) and -1 on (-pi, 0).",
        "Solve step by step: Convert the complex number z = -1 + i*sqrt(3) to polar form and compute z^6 using De Moivre's theorem.",
        "Solve step by step: Find all 4th roots of -16 in the complex plane and plot their coordinates.",
        "Solve step by step: A projectile is launched at 30 m/s at 40 degrees above horizontal (g = 9.8 m/s^2). Compute flight time, max height, and range.",
        "Solve step by step: A block of mass 5 kg slides down a 30-degree incline with kinetic friction coefficient mu = 0.2. Find its acceleration.",
        "Solve step by step: A capacitor of 100 microfarads discharges through a 10 kilohm resistor from 12 V. How long until the voltage drops to 3 V?",
        "Solve step by step: A radioactive isotope has a half-life of 14 days. How much of an 80 g sample remains after 35 days, and when does 10 g remain?",
        "Solve step by step: A population grows logistically with K = 1000, r = 0.2/year, and P(0) = 100. Find P(t) and the time when P = 500.",
        "Solve step by step: Find the surface area of a cone with base radius 6 and height 8, and verify using lateral slant height.",
        "Solve step by step: In a 3D cube of side length 4, find the angle between a space diagonal and an adjacent face diagonal.",
        "Solve step by step: Find the shortest distance between the skew lines r1(t) = (1, 0, 2) + t(1, 2, -1) and r2(s) = (0, 1, 1) + s(2, -1, 1).",
        "Solve step by step: Show that the set of all 2x2 invertible matrices over R forms a non-abelian group under matrix multiplication.",
        "Solve step by step: Find all subgroups of the cyclic group Z_12 and draw their inclusion lattice.",
        "Solve step by step: Determine whether the polynomial x^3 + x + 1 is irreducible over GF(2) and over Q.",
        "Solve step by step: Compute the Legendre symbol (5 / 23) using quadratic reciprocity.",
        "Solve step by step: Solve the recurrence x_{n+1} = (x_n + 5/x_n)/2 starting from x_0 = 2 for 3 iterations to approximate sqrt(5) and bound the error.",
        "Solve step by step: Estimate the integral of 1/(1 + x^2) from 0 to 1 using Simpson's rule with n = 4 subintervals and compare to pi/4.",
        "Solve step by step: Derive the backpropagation gradient dL/dW and dL/dx for a softmax + cross-entropy layer.",
        "Solve step by step: Derive the variance of the output of a linear layer y = Wx when x ~ N(0, I) and explain He/Kaiming initialization.",
        "Solve step by step: Show why RMSNorm is invariant to uniform input scaling x -> c*x (for c > 0) and compute its Jacobian.",
        "Solve step by step: Derive the closed-form solution for ridge regression (X^T X + lambda I)^{-1} X^T y and explain why lambda > 0 guarantees invertibility.",
        "Solve step by step: Prove Jensen's inequality for convex functions and apply it to show KL divergence D_KL(P || Q) >= 0.",
        "Solve step by step: Compute the expected number of comparisons in randomized Quicksort on n distinct elements via indicator random variables.",
        "Solve step by step: Compute the exact false-positive probability formula (1 - e^{-kn/m})^k of a Bloom filter and solve for optimal k.",
        "Solve step by step: Solve the optimization problem: minimize 2x + 3y subject to x + y >= 4, 2x + y >= 6, x >= 0, y >= 0.",
        "Solve step by step: Find the expected value and variance of the sum of two independent rolls of an 8-sided die.",
        "Solve step by step: In a tournament of 16 players (single elimination), how many matches are played, and if 2 specific players are equally matched with everyone, what is the probability they meet?",
        "Solve step by step: A fair coin is tossed until either HHT or HTT appears. Which pattern is more likely to appear first, and with what probability?",
        "Solve step by step: A frog jumps along vertices of a triangle, moving to each of the other two vertices with probability 1/2 each step. What is the probability it is back at the start after n steps?",
        "Solve step by step: Find all pairs of positive integers (a, b) such that 1/a + 1/b = 1/6.",
        "Solve step by step: Find the remainder when 2^100 + 3^100 is divided by 7.",
        "Solve step by step: Determine the number of positive divisors and the sum of positive divisors of 720.",
        "Solve step by step: Simplify the nested radical sqrt(7 + 4*sqrt(3)) and verify by squaring.",
        "Solve step by step: Solve the system: x + y = 7, x^2 + y^2 = 29, and compute x^3 + y^3.",
        "Solve step by step: Find the equation of the tangent line to the implicit curve x^3 + y^3 = 6xy (Folium of Descartes) at the point (3, 3).",
        "Solve step by step: Compute the exact value of cos(pi/12) and sin(pi/12) using angle-difference identities.",
        "Solve step by step: Prove the identity tan(3x) = (3*tan(x) - tan^3(x)) / (1 - 3*tan^2(x)).",
        "Solve step by step: Compute the sum sum_{k=0}^n C(n, k) * k^2 using differentiation of (1 + x)^n.",
        "Solve step by step: Find the coefficient of x^5 in the expansion of (2x - 3/x)^9.",
        "Solve step by step: Show that the harmonic series diverges using Cauchy's condensation test.",
        "Solve step by step: Compute the Jacobian determinant of spherical coordinates (r, theta, phi) -> (x, y, z).",
        "Solve step by step: Derive the moment generating function of a Binomial(n, p) random variable and use it to find the mean and variance.",
        "Solve step by step: Compute the Bayes estimator under squared-error loss for a Bernoulli parameter p with a Beta(a, b) prior after k successes in n trials.",
        "Solve step by step: Show that for any matrix A, the matrices A^T A and A A^T share the same nonzero eigenvalues.",
        "Solve step by step: Prove that every tree on n >= 2 vertices has at least two leaves.",
        "Solve step by step: Find the minimum number of edges to add to a graph with 12 vertices and 4 connected components to make it connected.",
        "Solve step by step: Compute the expected number of fixed points in a random permutation of n elements and the variance of that count.",
        "Solve step by step: A box contains 4 white and 6 black balls. Balls are drawn without replacement until a white ball appears. Find the expected number of draws.",
        "Solve step by step: Solve the functional equation f(x + y) = f(x) + f(y) + 2xy for all differentiable functions with f'(0) = 3.",
        "Solve step by step: Find the maximum value of sin(x) + sqrt(3)*cos(x) and all x in [0, 2*pi] where it occurs.",
        "Solve step by step: A wire of length 40 cm is cut into two pieces, one bent into a circle and the other into a square. How should it be cut to minimize total area?",
        "Solve step by step: Evaluate the limit as n -> inf of (1 + 3/n)^{2n} rigorously using logarithms.",
        "Solve step by step: Prove that n^5 - n is always divisible by 30 for every integer n.",
        "Solve step by step: Find all real x satisfying |2x - 5| + |x + 1| = 10.",
        "Solve step by step: Derive the formula for the sum of an infinite geometric series and use it to express 0.272727... as a reduced fraction.",
        "Solve step by step: A chord of length 16 cm is 6 cm from the center of a circle. Find the radius and the area of the minor circular segment.",
        "Solve step by step: In a regular tetrahedron of edge length 6, compute the height, volume, and dihedral angle.",
        "Solve step by step: Compute the Laplace transform of t^2 * e^{-3t} and use Laplace transforms to solve y' + 3y = e^{-2t}, y(0) = 1.",
        "Solve step by step: Find the matrix exponential e^{At} for A = [[0, -1], [1, 0]] using its power series.",
        "Solve step by step: Show that a 2x2 nilpotent matrix N != 0 satisfies N^2 = 0 and has trace 0 and determinant 0.",
        "Solve step by step: Solve the word problem: Two ferries leave opposite shores of a 42 km strait at the same time at 24 km/h and 32 km/h. When and where do they meet?",
    ]
    for p in curated_math:
        items.append({"domain": "math", "prompt": p})

    # 4. Additional reasoning/logic/word problems to reach 315 total
    logic_scenarios = [
        ("A bakery makes sourdough and rye loaves. Sourdough takes 20 min of kneading and 40 min of baking; rye takes 30 min of kneading and 30 min of baking. With 6 hours of kneading and 7 hours of baking available, and profits of $5 and $4 respectively, how many of each maximize profit?"),
        ("Three switches outside a closed room control three incandescent bulbs inside. You may enter the room only once. Explain the classic physical solution and verify every case."),
        ("You have 12 identical-looking coins, one of which is counterfeit (either heavier or lighter), and a balance scale. Explain how to identify the counterfeit coin and whether it is heavier or lighter in 3 weighings."),
        ("Four hikers must cross a rickety bridge at night with one flashlight; at most two can cross at a time. Their crossing times are 1, 2, 5, and 10 minutes. Find the minimum total crossing time and prove it is optimal."),
        ("You have a 5-liter jug and a 3-liter jug with no markings and an unlimited water supply. Show the shortest sequence of steps to measure exactly 4 liters."),
        ("A snail climbs 3 meters up a 10-meter well each day and slides down 2 meters each night. On which day does it reach the top? Generalize to height H, climb U, slip D."),
        ("In a room of 23 people, show step by step why the probability that at least two share a birthday exceeds 50%."),
        ("Explain the Monty Hall problem with 3 doors and generalize the win probability of switching to N doors where the host opens k losing doors."),
        ("Suppose 5 pirates divide 100 gold coins by majority vote (strictly >= half survive, proposer votes). Solve backward from 2 pirates to 5 pirates to find the subgame-perfect equilibrium."),
        ("A clock shows 3:15. What is the exact acute angle between the hour and minute hands? When is the next time after 3:00 that the hands overlap?"),
        ("A rectangular garden is bordered on one side by a river and needs 120 meters of fencing on the other three sides. What dimensions maximize the area?"),
        ("If a store marks up an item by 25% and later discounts it by 20%, what is the net percentage change? What discount returns a p% markup back to the original price?"),
        ("Three people split a restaurant bill unevenly: Alice pays twice as much as Bob, and Carol pays $14 more than Bob. If the total is $118, how much does each pay?"),
        ("A bookstore buys 40 copies of a novel at $12 each. It sells 28 copies at $22 and discounts the rest by 40% off the retail price. What is the total profit and profit margin?"),
        ("A train 180 meters long travels at 72 km/h. How many seconds does it take to completely pass a signal post, and how long to completely cross a 420-meter bridge?"),
        ("A chemist needs to dilute 2 liters of 90% alcohol down to 60% alcohol by adding pure water. How much water must be added?"),
        ("An investor splits $50,000 between a 4% bond fund and a 7% equity fund to earn $2,860 in annual interest. How much goes into each fund?"),
        ("A conference has 40 attendees who each shake hands with everyone they haven't met. If every attendee shakes exactly 6 hands, how many total handshakes occur?"),
        ("A rectangular sheet of cardboard 24 cm by 18 cm has equal squares of side x cut from all four corners and folded into an open box. Find x maximizing the box volume."),
        ("Two gears with 24 teeth and 36 teeth mesh together. How many full rotations must the smaller gear make before the same pair of teeth touch again?"),
        ("A staircase has 10 steps and you can climb 1, 2, or 3 steps at a time. Compute the exact number of distinct ways to reach the top."),
        ("A digital lock has a 4-digit PIN (0-9). How many PINs have no repeated digits, and how many have at least one repeated digit?"),
        ("A runner completes a 10 km race: the first 4 km at 12 km/h, the next 4 km at 10 km/h, and the final 2 km at 15 km/h. What is the total time and overall average pace?"),
        ("A factory's output increases by 12% in Year 1, drops by 5% in Year 2, and increases by 10% in Year 3. What is the cumulative percentage change and the compound annual growth rate (CAGR)?"),
        ("In a league of 10 teams where every team plays every other team twice (home and away), how many total games are played in a season?"),
        ("A painter can paint a house in 6 days, an apprentice in 10 days. They work together for 2 days, then the apprentice finishes alone. How many additional days are required?"),
        ("A spherical balloon is inflated at a constant rate of 100 cm^3/s. How fast is its radius increasing when the radius is 5 cm?"),
        ("A ladder 10 meters long leans against a vertical wall. Its base slides away at 0.6 m/s. How fast is the top sliding down when the base is 6 m from the wall?"),
        ("Three dice are rolled. What is the probability that the sum equals 10, and what is the probability that all three faces are distinct?"),
        ("A committee of 5 is chosen from 7 women and 6 men. How many committees contain at least 3 women?"),
        ("Suppose a fair coin is flipped 8 times. What is the probability of getting strictly more heads than tails?"),
        ("A bag holds cards numbered 1 through 50. One card is drawn at random. What is the probability the number is a multiple of 4 or a multiple of 6?"),
        ("Find the smallest positive integer n such that 2n is a perfect square and 3n is a perfect cube."),
        ("What is the units digit of 7^77 + 3^33? Explain the periodicity step by step."),
        ("A right triangle has legs of length a and b and hypotenuse c. Show that the inradius is r = (a + b - c) / 2."),
        ("An equilateral triangle and a square have the same perimeter of 24 cm. Which has the larger area, and by what ratio?"),
        ("A circular track has circumference 400 m. Two joggers start together running in opposite directions at 4 m/s and 6 m/s. When do they meet for the first and fifth times?"),
        ("A water lily doubles its area every day and covers a pond completely on Day 30. On what day was it 1/4 covered, and on what day was it 1/16 covered?"),
        ("A bookstore offers 'Buy 3, get the cheapest 1 free'. If you buy books costing $18, $15, $12, $10, $9, and $6, how should you group them into transactions to minimize cost?"),
        ("Suppose x + 1/x = 5. Without solving for x, compute x^2 + 1/x^2, x^3 + 1/x^3, and x^4 + 1/x^4."),
        ("Five books A, B, C, D, E are placed on a shelf. How many arrangements have A and B separated by at least one book?"),
        ("A chessboard has two opposite corner squares removed (62 squares left). Prove why it cannot be tiled by 31 dominoes."),
        ("How many rectangles of all sizes (including squares) exist on a standard 8x8 chessboard?"),
        ("Find the sum of the interior angles of a regular dodecagon (12-gon) and the measure of each exterior angle."),
        ("A cylindrical glass of radius 4 cm contains water to depth 10 cm. A steel sphere of radius 3 cm is submerged completely. How much does the water level rise?"),
        ("A sequence is defined by a_1 = 2 and a_{n+1} = 2*a_n + 1. Conjecture a closed formula and prove it by induction."),
        ("A coffee shop sells small ($3), medium ($4), and large ($5) cups. On Monday it sold 95 cups for $370, with twice as many mediums as smalls. How many of each size were sold?"),
        ("Find the sum of all 3-digit numbers that can be formed using the digits 1, 2, 3, 4 without repetition."),
        ("Two numbers have LCM 180 and GCD 6. If one number is 36, find the other number and prove the product identity."),
        ("A cone and a hemisphere share the same base radius r and have equal volumes. Find the height of the cone in terms of r."),
        ("If log_10(2) ≈ 0.3010 and log_10(3) ≈ 0.4771, estimate log_10(72) and the number of digits in 2^100."),
        ("A delivery drone flies 8 km east, then 6 km north, then 3 km west. How far is it from its starting point, and at what bearing?"),
        ("Five friends have average age 28. When a sixth friend joins, the average becomes 30. What is the sixth friend's age?"),
        ("A 3x3 magic square uses the integers 1 through 9. Prove that the magic constant must be 15 and the center entry must be 5."),
        ("In a standard 52-card deck, compute the probability of being dealt a 5-card flush (all same suit, including straight flushes) and a full house."),
        ("A car depreciates by 15% of its value each year. After how many years is it worth less than half its purchase price?"),
        ("Two concentric circles have radii 10 and 6. Find the length of a chord of the larger circle that is tangent to the smaller circle."),
        ("Solve for x: 4^x - 6 * 2^x + 8 = 0 step by step."),
        ("Compute the exact value of sum_{k=1}^{50} 1 / (k * (k + 1)) using telescoping fractions."),
        ("Compute the exact value of sum_{k=1}^{20} k * 2^k using the shift-and-subtract method."),
        ("A boat travels 24 km downstream in 2 hours and returns the same 24 km upstream in 3 hours. Find the boat's speed in still water and the river current speed."),
        ("In how many ways can 10 identical coins be distributed into 4 numbered boxes so that every box gets at least 2 coins?"),
        ("A biased coin has P(H) = 0.6. What is the probability of getting exactly 4 heads in 6 flips?"),
        ("Find the shortest path length along the surface of a 3 x 4 x 5 rectangular box from one corner to the diagonally opposite corner."),
        ("Prove that for any odd integer n, n^2 - 1 is divisible by 8."),
        ("Suppose f(x) = (2x + 3) / (x - 1). Find its inverse function f^{-1}(x), its domain, and its vertical/horizontal asymptotes."),
        ("A trapezoid has parallel bases 10 and 18 and non-parallel legs 5 and 5. Compute its height and area."),
        ("A tank drains according to Torricelli's law dh/dt = -0.1*sqrt(h) from initial height h(0) = 9 m. When is the tank empty?"),
        ("Solve the inequality (x - 3)(x + 2) / (x - 1) <= 0 and express the solution in interval notation."),
        ("Determine the number of real roots of x^3 - 3x + 1 = 0 using calculus (extrema and Intermediate Value Theorem)."),
        ("A regular polygon has 54 diagonals. How many sides does it have?"),
        ("Compute the dot product, cross product, and area of the parallelogram spanned by u = (2, -1, 3) and v = (1, 4, -2)."),
        ("Find the Maclaurin series of cos(x^2) up to x^8 and use it to approximate the integral of cos(x^2) from 0 to 0.5."),
        ("A geometric progression has 2nd term 12 and 5th term 324. Find the first term, common ratio, and sum of the first 6 terms."),
        ("A fair 12-sided die is rolled twice. What is the probability that the second roll is strictly greater than the first roll?"),
        ("A 100-meter rope is cut into three pieces so that the second piece is twice the first and the third is 10 meters longer than the second. Find all three lengths."),
        ("Prove that the sum of any two consecutive triangular numbers is a perfect square."),
        ("How many 4-digit even integers greater than 3000 can be formed from the digits {1, 2, 3, 4, 5, 6} without repetition?"),
        ("A pendulum's period is T = 2*pi*sqrt(L/g). If its length increases by 4%, by approximately what percentage does its period change?"),
        ("Compute the exact sum of the infinite series 1/3 + 2/9 + 3/27 + 4/81 + ..."),
    ]
    for p in logic_scenarios:
        items.append({"domain": "math", "prompt": f"Solve step by step: {p}"})

    rng.shuffle(items)
    assert len(items) >= 315, f"Need >=315 math prompts, got {len(items)}"
    return items[:315]


def build_prose_prompts(rng: random.Random) -> List[Dict]:
    items = []

    # 1. Creative fiction openings, atmospheric scenes, character dialogue (targeting story/mystery prose!)
    fiction_prompts = [
        "Write a short story about a retired watchmaker who discovers a pocket watch that runs backward only during thunderstorms.",
        "Write the opening chapter of a cozy mystery set in a coastal bookshop during a week-long winter power outage.",
        "Write a vivid atmospheric scene of a night baker preparing sourdough at 3 a.m. while an unexpected visitor knocks at the alley door.",
        "Write a short sci-fi story about a botanical archivist aboard a generation ship who finds an uncatalogued seed packet.",
        "Write the opening of a detective story set inside a crowded botanical conservatory after an antique map vanishes.",
        "Write a short story told through three letters exchanged between two estranged siblings restoring their grandmother's orchard.",
        "Write a tense dialogue between a seasoned harbor pilot and a nervous first-time captain navigating dense fog.",
        "Write a quiet, lyrical short story about a cello repairer who hears a familiar melody coming from the courtyard below.",
        "Write the opening scene of a fantasy novel set in a city carved into salt cliffs where rain is traded like currency.",
        "Write a short story about an amateur radio operator in the desert who picks up a weather broadcast from thirty years ago.",
        "Write a suspenseful opening of a mystery set at a remote mountain observatory during a solar eclipse.",
        "Write a humorous short story about a stray cat that gradually takes over the scheduling decisions of a small municipal library.",
        "Write a short story about a cartographer hired to map an island whose coastline seems to shift every low tide.",
        "Write a poignant scene between a grandfather and granddaughter sorting through an attic trunk full of old postcards.",
        "Write the opening of a historical fiction story set in 1890s Lisbon during the construction of a hilltop tramway.",
        "Write a short story about a deep-sea cable technician who discovers strange rhythmic taps coming from a decommissioned line.",
        "Write a whimsical fantasy vignette about an apothecary who bottles forgotten smells—fresh rain, cedar shavings, and summer dust.",
        "Write a noir-flavored opening scene set in a 24-hour diner at 2 a.m. when a courier leaves the wrong briefcase behind.",
        "Write a short story about two rival chess players who meet every Sunday in a park and never learn each other's last names.",
        "Write an evocative scene describing the first morning of autumn in a small mountain valley town.",
        "Write a short story about an antique book restorer who finds pressed wildflowers and a coded margin note inside a 17th-century atlas.",
        "Write a dialogue-driven scene where two astronauts on a lunar outpost debate whether to investigate an anomalous seismic ping.",
        "Write the opening of an adventure novel about a young glassblower who stows away on a merchant airship.",
        "Write a short story about a street musician whose violin case keeps collecting unusual tokens instead of coins.",
        "Write a mysterious short story set in a grand, nearly empty seaside hotel on the final night before it closes for winter.",
        "Write a warm slice-of-life story about a neighborhood bike mechanic teaching a teenager how to true a bent wheel.",
        "Write a sci-fi vignette about an AI museum docent that starts curating exhibits for an audience of one last visitor.",
        "Write the opening of a maritime adventure set aboard a wooden research schooner crossing the Drake Passage.",
        "Write a short story about a fire lookout stationed on a ridge in Oregon who notices a lantern blinking from an abandoned trail.",
        "Write a quiet character study of an architect revisiting a bridge she designed forty years earlier.",
        "Write a short story about a translator working on a dead language who realizes the poem she is translating is a recipe.",
        "Write a suspenseful scene set in an underground subway maintenance tunnel after the last midnight shuttle passes.",
        "Write a fantasy vignette about a blacksmith who forges bells whose tone changes depending on whether the ringer speaks truth.",
        "Write a short story about a freelance photographer hired to document a town that is about to be submerged by a new reservoir.",
        "Write a comedic scene about a fiercely competitive small-town pie baking contest plagued by a sudden flour shortage.",
        "Write the opening of a cyber-thriller set in a neon-lit rainstorm in Osaka where an acoustic engineer hears an impossible echo.",
        "Write a short story about a retired postman who finds one undelivered envelope wedged behind a sorting rack from 1978.",
        "Write a gentle fable about a stubborn river stone that dreams of becoming sea glass.",
        "Write a tense courtroom cross-examination scene where a single timestamped receipt unravels an alibi.",
        "Write a short story about a beekeeper who notices her hives producing unusually dark, eucalyptus-scented honey after a wildfire.",
        "Write the opening scene of a gothic mystery set in a crumbling cliffside abbey converted into a boarding school.",
        "Write a short story about a ceramicist who repairs a shattered heirloom bowl using gold lacquer (kintsugi) for a reluctant client.",
        "Write a sci-fi story about a terraforming surveyor on Mars who finds frost forming in geometric spirals inside a lava tube.",
        "Write a lively dialogue between two sisters trying to assemble an inherited Scandinavian bookcase without instructions.",
        "Write a short story about a jazz pianist playing a nearly empty lounge in Chicago on a blizzard night.",
        "Write the opening of a spy thriller set at a snowy diplomatic conference in Vienna.",
        "Write a short story about a meteorologist stationed in Antarctica who tracks a strangely stationary cloud bank.",
        "Write a heartwarming story about an elderly bookstore cat helping a shy child pick out their first adventure novel.",
        "Write a short story about a museum night guard who notices one tiny figure in a Dutch landscape painting has moved.",
        "Write a dramatic scene aboard a small bush plane making an emergency landing on a gravel riverbar in Alaska.",
        "Write a short story about a perfumier who loses her sense of smell for a winter and rediscovers memory through sound and texture.",
        "Write the opening of a mystery set during a summer music festival in a Tuscan hill town.",
        "Write a short story about a calligrapher commissioned to copy a treaty whose final clause is deliberately left blank.",
        "Write a reflective monologue from an old oak tree watching generations of students cross a university quad.",
        "Write a short story about an amateur astronomer who spots a tiny transient glint near Jupiter's moons.",
        "Write a vivid scene describing a bustling spice market in Marrakech just before sunset.",
        "Write a short story about a ferry captain on Puget Sound who recognizes a passenger carrying a distinctive brass compass.",
        "Write a fantasy opening about an apprentice mapmaker who accidentally inks a door onto a blank margin—and it opens.",
        "Write a short story about a sound designer recording rain on different rooftops across a city.",
        "Write a suspenseful scene in a snowed-in mountain cabin where the fireplace chimney reveals a hidden tin box.",
        "Write a short story about a retired librarian organizing the private collection of an eccentric magician.",
        "Write a dialogue between a skeptical journalist and a quiet oceanographer claiming to have recorded an unknown whale dialect.",
        "Write the opening of a sci-fi mystery on an orbital elevator halfway between Earth and geostationary dock.",
        "Write a short story about a tailor who remembers every client's life milestones by the alterations on a single wool coat.",
        "Write a witty short story about a museum tour guide who accidentally invents a legend that historians start investigating.",
        "Write an atmospheric scene of a midnight fish auction in a misty port town.",
        "Write a short story about two strangers stranded in a small regional airport terminal during a spring thunderstorm.",
        "Write the opening of an alternate-history story where hot-air dirigibles remained the primary mode of transoceanic travel.",
        "Write a short story about a violin maker searching a high-altitude spruce forest for a single resonant fallen tree.",
        "Write a tense scene in an art auction house when two bidders realize the painting on the easel is not the one in the catalog.",
        "Write a short story about a botanist who inherits a greenhouse filled with plants that only bloom at midnight.",
        "Write a tender story about a son cooking his mother's handwritten recipe for the first time from stains and margin notes.",
        "Write the opening of a detective story set on a riverboat cruising down the Mississippi in late summer.",
        "Write a short story about a clocktower caretaker who keeps a ledger of every coin dropped onto the observation deck.",
        "Write a sci-fi vignette about a courier delivering physical paper books across a flooded future Venice.",
        "Write a quiet dialogue between two longtime friends sitting on a porch watching fireflies after a long summer storm.",
        "Write a short story about an archaeological diver mapping a sunken Roman cargo vessel in clear Aegean water.",
        "Write the opening of a fantasy mystery in a monastery where monks transcribe dreams instead of chronicles.",
        "Write a short story about a toy-train builder who recreates his vanished hometown down to the corner bakery.",
        "Write a vivid scene of a dawn hot-air balloon launch over Cappadocia's valleys.",
    ]
    for p in fiction_prompts:
        items.append({"domain": "prose", "prompt": p})

    # 2. Additional creative variations (settings x characters x catalysts) for rich prose diversity
    settings = [
        "a rain-soaked ferry terminal in November",
        "a sunlit glasshouse at the edge of an old university",
        "a cedar-scented timber mill in the Pacific Northwest",
        "a quiet second-hand record shop on a Tuesday afternoon",
        "a windswept stone pier along the Scottish coast",
        "a narrow bookbinder's workshop above a cobbled alley",
        "a high-desert gas station just before dawn",
        "a bustling nocturnal noodle stall under elevated concrete tracks",
        "a hillside vineyard at the end of harvest week",
        "an echoing municipal swimming pool closed for winter maintenance",
        "a quiet observatory dome perched above a pine forest",
        "a sunlit pottery studio overlooking a muddy river bend",
    ]
    catalysts = [
        "an unmarked brass key arrives in the morning mail",
        "two strangers realize they are carrying identical notebooks",
        "the power flickers out and someone starts humming a forgotten tune",
        "an old photograph slips out from behind a loose wall panel",
        "a sudden downpour traps two reluctant rivals under the same awning",
        "a stray dog drops a weathered leather satchel at the protagonist's feet",
        "a phone booth that has been disconnected for years begins to ring",
        "a handwritten postcard arrives forty years past its postmark date",
    ]
    styles = [
        "Write a grounded, character-driven short story (~300 words) set in",
        "Write the opening two paragraphs of a literary mystery set in",
        "Write a vivid sensory scene with natural dialogue set in",
    ]
    combos = [(st, se, ca) for se in settings for ca in catalysts for st in styles]
    rng.shuffle(combos)
    for st, se, ca in combos[:80]:
        items.append({"domain": "prose", "prompt": f"{st} {se}, where {ca}."})

    # 3. Essays, explainers, history, science, philosophy, practical guides, everyday chat
    nonfiction_prompts = [
        "Explain how sourdough fermentation works—from wild yeast and lactobacilli symbiosis to gluten development and oven spring.",
        "Compare the architectural philosophy of Japanese joinery with modern steel-frame construction, focusing on repairability and seismic resilience.",
        "Explain why the sky turns orange and crimson at sunset using Rayleigh scattering, aerosol size, and optical path length.",
        "Write a clear, engaging overview of how the printing press transformed European literacy, mapmaking, and scientific publishing in the 15th and 16th centuries.",
        "Explain how ocean currents like the Gulf Stream regulate regional climates and what drives thermohaline circulation.",
        "Write a practical beginner's guide to brewing great pour-over coffee, explaining grind size, water temperature, bloom, and extraction balance.",
        "Explain how honeybees communicate food sources through the waggle dance and how they navigate using polarized sunlight.",
        "Compare Stoicism and Epicureanism on the nature of a good life, emotional resilience, and civic duty.",
        "Explain how vaccines train the adaptive immune system, distinguishing innate responses, B-cells, T-cells, and memory cells.",
        "Write an accessible explanation of why musical scales have 12 semitones and why equal temperament was invented to resolve the Pythagorean comma.",
        "Explain how plate tectonics drives earthquakes, volcanic arcs, and mountain building like the Himalayas.",
        "Write a concise essay on why urban green spaces measurably improve microclimates, stormwater drainage, and public health.",
        "Explain how bird migration combines geomagnetic sensing, celestial cues, and learned landmarks across thousands of kilometers.",
        "Explain the economics of public goods, free-rider problems, and Elinor Ostrom's principles for governing shared commons.",
        "Write a clear guide to caring for cast-iron cookware, explaining polymerization of seasoning oil and why soap isn't actually fatal.",
        "Explain how CRISPR-Cas9 works as a bacterial immune defense and how scientists repurposed it for targeted gene editing.",
        "Compare how Roman concrete achieved multi-millennium marine durability compared to modern Portland cement.",
        "Explain the greenhouse effect clearly using incoming shortwave solar radiation vs outgoing longwave infrared absorption.",
        "Write an engaging history of celestial navigation—from the astrolabe and sextant to John Harrison's marine chronometer.",
        "Explain how sleep cycles (NREM deep sleep and REM) support memory consolidation and metabolic waste clearance in the brain.",
        "Write a thoughtful essay comparing handwritten journaling with digital note-taking for deep thinking and retention.",
        "Explain how coral reefs build limestone skeletons, why symbiotic zooxanthellae matter, and what triggers coral bleaching.",
        "Explain the difference between weather and climate, and why chaotic atmospheric dynamics limit deterministic forecasts to roughly two weeks.",
        "Write a practical 3-day travel itinerary for someone visiting Kyoto for the first time who loves quiet gardens, craft workshops, and local food.",
        "Explain how suspension bridges distribute tension and compression across cables, towers, and anchorages.",
        "Write a clear explanation of how lithium-ion batteries store charge via intercalation and why fast charging accelerates degradation.",
        "Explain how photosynthesis splits water in the light reactions and fixes carbon in the Calvin cycle.",
        "Compare Gothic cathedrals and Renaissance basilicas in terms of structural engineering, natural light, and spatial proportions.",
        "Explain how optical fibers trap light via total internal reflection and why wavelength-division multiplexing multiplies capacity.",
        "Write a balanced, thoughtful essay on the trade-offs of remote work versus co-located studios for creative teams.",
        "Explain how fermentation differs across cheese, kimchi, miso, and vinegar, highlighting the microbes and flavor compounds involved.",
        "Explain why ice floats on liquid water, how hydrogen bonding creates an open crystal lattice, and why that matters for aquatic life.",
        "Write an accessible guide to reading a company's income statement, balance sheet, and cash flow statement together.",
        "Explain how modern weather radar uses the Doppler effect and dual polarization to distinguish rain, hail, and debris.",
        "Write an engaging explanation of how paper is made from wood pulp, how fiber length affects strength, and why acid-free paper lasts centuries.",
        "Explain how human color vision works via S, M, and L cone cells, opponent processing, and why magenta is not a spectral wavelength.",
        "Compare the Silk Road maritime and overland trade networks and how monsoon winds dictated Indian Ocean voyages.",
        "Explain how jet engines generate thrust through the Brayton cycle and why high-bypass turbofans are quieter and more fuel-efficient.",
        "Write a clear explanation of cognitive biases—specifically confirmation bias, base-rate neglect, and survivorship bias—with everyday examples.",
        "Explain how glaciers carve U-shaped valleys, moraines, and fjords over geological timescales.",
        "Write a practical guide to starting a small balcony herb garden, covering drainage, sunlight, soil mix, and pruning.",
        "Explain how violins produce rich overtones through bow slip-stick motion, bridge coupling, and wooden body resonances.",
        "Explain how GPS satellites determine your location to a few meters and why both special and general relativity corrections are required.",
        "Write a concise historical sketch of how the metric system was designed during the French Revolution and why standard units matter.",
        "Explain how trees transport water to 100-meter-tall canopies via transpiration pull and cohesion-tension in xylem vessels.",
        "Compare traditional oil painting glazing techniques with watercolor wet-on-wet washes.",
        "Explain how volcanoes differ between effusive shield eruptions (like Hawaii) and explosive stratovolcanoes based on magma silica content.",
        "Write a practical guide to improving acoustic clarity in a home office or small recording room without expensive renovation.",
        "Explain how tides are created by lunar and solar gravitational gradients and why there are two high tides each day.",
        "Explain the concept of comparative advantage in international trade with a clear two-country numerical illustration.",
        "Write a thoughtful reflection on why boredom and unstructured downtime are important for creativity and problem solving.",
        "Explain how antibiotics target bacterial structures without harming human cells, and how horizontal gene transfer spreads resistance.",
        "Explain how an espresso machine uses 9 bars of pressure to create emulsified crema and intense extraction in 25–30 seconds.",
        "Write an engaging overview of how ancient Polynesian wayfinders navigated the open Pacific using star compasses and ocean swell patterns.",
        "Explain how solar photovoltaic cells convert photons into electric current across a p-n junction and what the Shockley-Queisser limit means.",
        "Explain how earthquakes are measured on the moment magnitude scale and why each unit increase represents roughly 32× more energy.",
        "Write a clear guide to stretching and warming up before a 5K run, contrasting dynamic warm-ups with static post-run cooldowns.",
        "Explain how MRI scanners use strong magnetic fields and radiofrequency pulses to image soft tissue without ionizing radiation.",
        "Compare the storytelling rhythms of short stories, novellas, and novels, and what makes a great short-story ending resonate.",
        "Explain how fungi form mycorrhizal networks with forest trees, exchanging mineral phosphorus for photosynthesized sugars.",
        "Write a clear explanation of how inflation, real interest rates, and central bank open-market operations interact.",
        "Explain how glass is annealed to relieve internal stresses and how tempered glass achieves shatter resistance.",
        "Write a practical guide to packing light for a two-week multi-climate trip using only a carry-on backpack.",
        "Explain how sonar and echolocation work in bats and dolphins, including frequency modulation and Doppler compensation.",
        "Write a short persuasive essay arguing for preserving local public libraries as vital third places in modern cities.",
        "Explain how the James Webb Space Telescope observes the early universe in infrared and why it orbits the Sun-Earth L2 Lagrange point.",
        "Explain how carbon-14 radiocarbon dating works, why calibration curves are needed, and its ~50,000-year limit.",
        "Write a clear culinary explanation of the Maillard reaction versus caramelization and how surface moisture controls searing.",
        "Explain how suspension geometry, tire grip, and weight transfer work when a bicycle leans through a corner.",
        "Write a thoughtful guide to conducting productive 1-on-1 design reviews that encourage candor without defensiveness.",
        "Explain how auroras form when solar wind particles interact with Earth's magnetosphere and excite upper-atmosphere oxygen and nitrogen.",
        "Explain how fountain pen capillary feeds balance ink flow and air exchange so the nib writes smoothly without blotting.",
        "Write an engaging overview of the Bauhaus design movement and how its emphasis on utility still shapes everyday objects.",
        "Explain how desalination plants use reverse osmosis membranes, energy recovery devices, and brine management.",
        "Write a concise guide to making a rich vegetable stock from kitchen scraps, explaining aromatics, simmering temperature, and timing.",
        "Explain how tidal marshes and mangroves buffer coastlines against storm surges while sequestering carbon.",
        "Explain the difference between deductive, inductive, and abductive reasoning with concrete everyday examples.",
        "Write a clear overview of how modern air traffic control separates aircraft vertically and horizontally across en-route sectors.",
        "Explain how camera aperture, shutter speed, and ISO interact in the exposure triangle and shape depth of field and motion blur.",
        "Write a practical checklist for preparing a home emergency kit for a 72-hour power and water outage.",
        "Explain how maple syrup is made from spring sap flow, freeze-thaw pressure cycles, and evaporator boiling.",
        "Explain how violins, pianos, and clarinets produce distinct timbres even when playing the exact same pitch (A4 = 440 Hz).",
        "Write a balanced analysis of the advantages and challenges of high-speed rail compared to regional short-haul flights.",
        "Explain how tectonic hotspots created the Hawaiian island chain and why older islands erode into atolls.",
        "Write a clear explanation of how double-blind randomized controlled trials minimize confounding and placebo effects.",
        "Explain how origami fold patterns like the Miura-ori tessellation are used in deployable spacecraft solar arrays.",
        "Write a warm, practical letter of advice to someone starting their first software engineering job next Monday.",
        "Explain how glaciers record ancient atmospheric CO2 concentrations in trapped air bubbles within ice cores.",
        "Explain how suspension of fine clay particles and mineral composition give glacial lakes their vivid turquoise color.",
        "Write a concise overview of how the Rosetta Stone enabled Jean-François Champollion to decipher Egyptian hieroglyphs.",
        "Explain how heat pumps achieve >300% apparent efficiency by moving ambient thermal energy rather than generating heat directly.",
        "Write a clear guide to pruning fruit trees in late winter to encourage sunlight penetration and sturdy fruiting branches.",
        "Explain how bioluminescence works chemically via luciferin and luciferase in fireflies and deep-sea organisms.",
        "Explain why bridges ice over before surrounding roadways during crisp autumn mornings.",
        "Write a short essay on the craft of clear technical writing—favoring concrete nouns, active verbs, and earned diagrams.",
        "Explain how medieval stained glass artisans colored glass with metallic oxides like cobalt, gold, and copper.",
        "Explain how noise-canceling headphones combine passive isolation with phase-inverted destructive interference for low frequencies.",
        "Write a clear explanation of how bookbinding signatures are folded, sewn, and cased into a hardcover volume.",
        "Explain how desert cacti conserve water through CAM photosynthesis, waxy cuticles, and pleated stems.",
        "Write a thoughtful guide to learning a new spoken language effectively as a busy adult using comprehensible input and spaced repetition.",
        "Explain how geothermal power plants tap subterranean heat reservoirs and how enhanced geothermal systems expand geography.",
        "Explain how sourdough discard, buttermilk, or baking soda leaven pancakes differently in texture and flavor.",
        "Write an engaging history of how postage stamps and uniform postal rates revolutionized 19th-century communication.",
        "Explain how snowflakes develop six-fold symmetry while every crystal acquires a unique branching pattern during its fall.",
        "Explain how modern seismographs detect P-waves and S-waves to triangulate an earthquake's epicenter within seconds.",
        "Write a concise essay on why small, reversible experiments outperform grand upfront plans under uncertainty.",
        "Explain how traditional indigo dyeing uses vat reduction to make an insoluble pigment bond permanently to cotton fibers.",
        "Explain how circadian rhythms synchronize to morning daylight via melanopsin retinal ganglion cells.",
        "Write a practical guide to sharpening kitchen knives on a whetstone, explaining bevel angle, burr formation, and stropping.",
        "Explain how ancient Roman aqueducts used subtle gravity gradients, inverted siphons, and settling basins to supply water.",
        "Explain how cloud seeding works in theory, what silver iodide nuclei do, and why measuring net precipitation gain is difficult.",
        "Write an engaging portrait of a morning routine in a bustling coastal farmers' market as vendors set up stalls before 7 a.m.",
        "Explain how tidal locking caused the Moon to always show the same face to Earth over billions of years.",
        "Explain how dry-stone walling stays standing for centuries without mortar through batter, through-stones, and gravity.",
        "Write a clear guide to reading topographic contour maps—identifying ridges, saddles, steep cliffs, and stream valleys.",
        "Explain how violins' soundposts and bass bars work invisibly inside the instrument to balance low and high frequencies.",
        "Write a short, friendly email declining a consulting invitation gracefully while keeping the door open for future collaboration.",
        "Write a concise book-club discussion guide (5 thoughtful questions) for a classic sci-fi novel about first contact.",
        "Write a crisp, reassuring status update to customers explaining a 20-minute service outage, root cause, and prevention steps.",
        "Write a clear, empathetic onboarding welcome note for a new teammate joining a distributed engineering team.",
        "Explain how coastal fog forms along Northern California in summer through upwelling cold ocean water and inland valley heat.",
        "Explain how traditional adobe and rammed-earth buildings use thermal mass to keep interiors cool by day and warm by night.",
        "Explain how wood-fired kilns produce natural ash glazes on stoneware pottery at temperatures above 1,250 degrees Celsius.",
        "Write a short essay on why good maps deliberately omit detail—balancing legibility, hierarchy, and purpose.",
        "Explain how sea otters act as a keystone species protecting kelp forests from sea urchin barrens.",
        "Explain how the human ear's cochlea separates complex sound waves into frequency bands along the basilar membrane.",
        "Write a practical guide to fermenting crisp lacto-fermented dill pickles at home, explaining salt brine percentage by weight.",
        "Explain how sailing ships tack upwind using airfoil lift on sails and lateral resistance from the keel.",
        "Explain how ancient Greek Eratosthenes measured Earth's circumference to within a few percent using shadows in Syene and Alexandria.",
        "Explain how tree rings (dendrochronology) reveal past droughts, fires, and volcanic cooling events.",
        "Write a clear explanation of how public-key cryptography differs from symmetric ciphers using the padlock-and-key analogy.",
        "Explain how hummingbirds hover with figure-eight wingbeats and survive cold nights using metabolic torpor.",
        "Explain how silk thread is spun from silkworm cocoons and why its triangular fiber cross-section gives it natural luster.",
        "Write a short essay comparing the joys of cooking from a strict recipe versus improvising from seasonal ingredients.",
        "Explain how suspension of butterfat in warm water creates stable culinary emulsions like beurre monté and hollandaise.",
        "Explain how alpine glaciers, snowpack, and spring snowmelt act as natural water reservoirs for downstream valleys.",
        "Explain how modern wind turbines adjust blade pitch and yaw to maximize aerodynamic efficiency while surviving gale winds.",
        "Explain how historical shipwrights steam-bent oak ribs without cracking the grain.",
        "Write a concise, clear FAQ explaining how composting turns food scraps and dry leaves into humus through aerobic microbes.",
        "Explain how optical illusions like the Müller-Lyer and checker-shadow illusions reveal shortcuts in human visual perception.",
        "Explain how tea processing (oxidation and firing) turns leaves from the same Camellia sinensis plant into green, oolong, and black tea.",
        "Explain how atmospheric rivers transport concentrated corridors of water vapor from the tropics to mid-latitude coastlines.",
        "Explain how traditional hand-cut dovetail joints resist pulling forces mechanically even before glue is applied.",
        "Explain how ocean phytoplankton generate roughly half of Earth's oxygen and drive the biological carbon pump.",
        "Write a short guide to troubleshooting common bread-baking issues: dense crumb, pale crust, gummy interior, and flat loaf.",
        "Explain how mechanical watch escapements regulate spring tension into steady ticks and why temperature-compensated balance wheels matter.",
        "Explain how glaciers and wind-blown loess deposits created some of the world's most fertile agricultural plains.",
        "Explain how birds avoid freezing their bare feet on ice using countercurrent heat exchange in their leg arteries and veins.",
        "Explain how cinema Foley artists recreate everyday sound effects in studio pits to make film scenes feel tactile and alive.",
        "Explain how lunar eclipses turn the Moon coppery red via atmospheric refraction of Earth's sunrises and sunsets.",
        "Explain how medieval guilds structured apprenticeships, journeyman travels, and masterpiece evaluations.",
        "Explain how peat bogs preserve organic artifacts for millennia through acidic, anaerobic, waterlogged conditions.",
        "Explain how sourdough starters recover after weeks in the refrigerator and how hydration ratio affects acidity.",
        "Explain how modern libraries organize knowledge using classification systems while adapting to digital archives.",
        "Explain how bats' roosting tendons lock passively so they expend zero muscular energy hanging upside down.",
    ]
    for p in nonfiction_prompts:
        items.append({"domain": "prose", "prompt": p})

    rng.shuffle(items)
    assert len(items) >= 315, f"Need >=315 prose prompts, got {len(items)}"
    return items[:315]


def build_json_prompts(rng: random.Random) -> List[Dict]:
    items = []
    json_specs = [
        "an e-commerce order invoice with order_id, created_at, customer (id, name, email), items (4 items with sku, title, qty, unit_price_cents), subtotal_cents, tax_cents, and total_cents",
        "a JSON Schema (Draft 2020-12) for a microservice deployment spec with service_name, replicas, image, resources (cpu, memory_mb), env, and readiness_probe",
        "a 5-day marine weather forecast for Monterey Bay with date, high_c, low_c, swell_m, wind_kph, visibility_km, and advisory",
        "an OpenAPI-style endpoint catalog with 5 REST endpoints specifying method, path, auth_scope, rate_limit_rpm, request_fields, and status_codes",
        "a database schema migration plan with version, author, checksum, dry_run, and 4 DDL steps (id, action, table, sql, reversible)",
        "a CI/CD build graph with trigger, cache_key, stages, 4 jobs (name, runner, needs, commands, timeout_min), and artifacts",
        "a library catalog of 5 classic systems engineering books with isbn, title, authors, year, topics, and copies_available",
        "a monitoring alert configuration with 5 rules containing rule_id, promql, threshold, for_duration_sec, severity, and pager_channels",
        "a flight itinerary with booking_ref, passengers (2 objects), baggage_kg, and 3 flight segments (flight_no, origin, dest, depart_utc, arrive_utc, aircraft)",
        "a curated music album tracklist with album_id, title, artist, release_year, genre, and 6 tracks (track_no, title, duration_sec, bpm)",
        "a tool-calling payload sequence showing 3 OpenAI-style function calls (`search_docs`, `read_file`, `run_tests`) with id, type, function.name, and parsed arguments",
        "a feature-flag targeting config with 4 flags having key, enabled, rollout_pct, allowlist_orgs, and fallback_variant",
        "a home solar + battery telemetry snapshot with timestamp_utc, array_kw, battery_soc_pct, grid_export_kw, inverter_temp_c, and 4 circuit loads",
        "a restaurant menu dataset with restaurant_name, currency, dietary_tags, and 6 dishes (id, name, category, price_cents, allergens, available)",
        "a clinical appointment schedule with clinic_id, date, clinician, and 5 time slots (slot_id, start_time, duration_min, visit_type, status)",
        "a package dependency lockfile excerpt with lockfile_version, runtime, and 5 packages (name, version, integrity_sha256, license, deps)",
        "a real-estate listing summary with listing_id, address, price_usd, beds, baths, sqft, hoa_monthly, features array, and open_houses",
        "a warehouse inventory transfer manifest with transfer_id, origin_hub, dest_hub, carrier, pallets (4 entries with sku, lot, qty, weight_kg)",
        "a university course syllabus structure with course_code, title, credits, instructor, grading_weights, and 6 weekly modules",
        "a bug-triage issue report with issue_id, title, severity, component, repro_steps, environment, affected_versions, and assignee",
        "a SaaS subscription billing webhook event with event_id, type, created_utc, account_id, plan, seats, amount_cents, and proration_lines",
        "a Kubernetes-style network policy document with namespace, pod_selector, ingress_rules (3 rules), and egress_rules (2 rules)",
        "a smart-greenhouse automation schedule with zone_id, target_temp_c, humidity_range, watering_cycles, and sensor_thresholds",
        "a podcast episode metadata record with show_id, episode_no, title, published_at, duration_sec, hosts, guests, and 5 chapter markers",
        "a recipe nutrition & prep manifest with recipe_id, servings, prep_min, cook_min, ingredients (6 objects with item, grams, prep), and macros_per_serving",
        "a GitHub-style pull request review summary with pr_number, repo, author, status, checks (4 checks), and inline_comments (3 comments)",
        "an ML training run manifest with run_id, model_arch, dataset_hash, hyperparams (lr, batch_size, warmup, steps), hardware, and eval_metrics",
        "a transit bus route timetable with route_id, agency, direction, stops (5 stops with stop_id, name, lat, lon), and departures",
        "a cloud IAM role policy with role_name, version, max_session_sec, and 4 statements (sid, effect, actions, resources, conditions)",
        "a hardware bill of materials (BOM) for a compact sensor node with revision, currency, and 6 components (part_no, mfr, desc, qty, unit_cost_usd)",
        "a conference schedule day with event_name, date, venue, and 5 sessions (session_id, room, start, end, title, speaker, track)",
        "an automated backup verification report with backup_id, host, started_utc, size_bytes, tables_checked (4 entries), and restore_test_passed",
        "a vehicle maintenance log with vin_masked, make, model, year, odometer_km, and 4 service entries (date, service_type, parts, cost_usd)",
        "a coffee roastery lot traceability record with lot_id, origin_country, region, altitude_m, varietal, process, roast_date, and tasting_notes",
        "a cybersecurity vulnerability advisory with cve_id, cvss_score, vector, affected_packages, fixed_version, mitigation, and references",
        "an A/B experiment readout with experiment_id, hypothesis, start_date, end_date, variants (control, treatment), metrics, and decision",
        "a podcast ad-insertion cue sheet with episode_id, total_sec, and 4 cue_points (id, offset_sec, slot_type, max_duration_sec, categories)",
        "a city bike-share station status payload with updated_utc, city, and 5 stations (station_id, name, docks_total, bikes_avail, ebikes_avail)",
        "a software release changelog entry with version, release_date, breaking_changes, features (3), bugfixes (3), and sha256_artifacts",
        "a multi-region DNS failover config with domain, ttl_sec, health_check, and 3 regional pools (region, ip, weight, priority)",
        "a book publishing production tracker with isbn13, title, editor, milestones (5 milestones with stage, due_date, owner, status)",
        "a drone photogrammetry flight plan with mission_id, area_ha, altitude_m, overlap_pct, waypoints (5 lat/lon/alt points), and battery_est_min",
        "a museum exhibit loan agreement summary with loan_id, lender, borrower, insurance_usd, climate_specs, and 3 artifacts",
        "a freight container customs declaration with container_no, vessel, port_of_loading, port_of_discharge, and 4 hs_code line items",
        "a clinical lab blood panel result (synthetic) with panel_id, collected_at, patient_age_band, and 6 biomarkers (name, value, unit, ref_range, flag)",
        "a game inventory & crafting recipe table with version, currency_name, and 5 recipes (id, output_item, craft_time_sec, ingredients)",
        "a newsletter campaign analytics report with campaign_id, sent_at, recipients, delivered, opens, clicks, unsubscribes, and top_links",
        "a data pipeline SLA contract with dataset, owner_team, freshness_max_min, schema_fields (5), quality_checks, and escalation",
        "a cinema screening room config with theater_id, screen_no, rows, seats_per_row, projection_format, audio_system, and accessibility_seats",
        "a botanical garden accession record with accession_no, scientific_name, family, origin_region, planted_year, zone, and watering_needs",
        "a Docker Compose-equivalent JSON service topology for a 4-service web stack (api, worker, postgres, redis) with ports, volumes, and depends_on",
        "a customer support ticket escalation object with ticket_id, tier, sla_deadline_utc, tags, timeline (4 events), and suggested_action",
        "a sports league standings table with league, season, as_of_date, and 6 teams (rank, team, played, won, drawn, lost, gd, points)",
        "a payment gateway idempotency ledger record with idempotency_key, merchant_id, amount_cents, currency, status, attempts, and response_code",
        "an IoT firmware OTA rollout manifest with firmware_version, min_bootloader, rollout_ring, sha256, binary_url, and rollback_criteria",
        "a geospatial GeoJSON FeatureCollection containing 4 mountain trailheads with coordinates, elevation_m, difficulty, and permit_required",
        "a structured meeting action-item summary with meeting_id, date, attendees, decisions (3), and action_items (4 with owner, task, due_date)",
        "a Terraform-style cloud infrastructure plan summary with workspace, provider, resources_to_add (3), resources_to_change (2), and cost_delta_usd",
        "a language localization bundle manifest with app_version, default_locale, locales (4), missing_keys_count, and pluralization_rules",
        "a warehouse robotic picker telemetry batch with robot_id, aisle, battery_pct, state, current_pick, and 4 recent sensor readings",
        "a webhook retry policy specification with endpoint_id, max_attempts, backoff_schedule_sec, timeout_ms, retry_status_codes, and dlq_topic",
        "a clean JSON-RPC 2.0 batch request and corresponding batch response for 3 calculator/inventory methods",
        "a financial portfolio allocation snapshot with portfolio_id, as_of_date, cash_usd, holdings (5 assets with ticker, shares, avg_cost, weight_pct)",
        "a Kubernetes HorizontalPodAutoscaler-like scaling policy in JSON with target_ref, min_replicas, max_replicas, metrics, and stabilization_window_sec",
        "a digital archive checksum manifest with archive_name, created_utc, algorithm, total_files, and 6 file entries (path, bytes, digest)",
        "a soil test & fertilizer recommendation JSON with parcel_id, sample_depth_cm, ph, npk_ppm, organic_matter_pct, and amendments",
        "a streaming video ABR rendition ladder with asset_id, codec, segment_sec, and 5 renditions (height, fps, bitrate_kbps, audio_kbps)",
        "a clinical trial eligibility criteria JSON schema with trial_id, phase, age_min, age_max, inclusion_criteria (4), and exclusion_criteria (4)",
        "a public API rate-limit tier matrix with version and 4 tiers (free, starter, pro, enterprise) specifying rpm, burst, daily_quota, and price_usd",
        "an airline loyalty account summary with member_id, tier, miles_balance, qualifying_segments, expiring_miles, and 4 recent transactions",
        "a bakery wholesale morning order sheet with delivery_date, route, and 5 cafe clients (cafe_name, drop_time, items array)",
        "a code-linter rule configuration JSON with extends, ignored_paths, and 8 rules specifying severity and rule options",
        "a scientific instrument calibration certificate with instrument_id, model, calibrated_at, valid_until, reference_std, and 5 test points",
        "a bike-commute trip log with rider_id, month, total_km, co2_saved_kg, and 5 rides (date, distance_km, elev_gain_m, avg_kph)",
        "a music festival stage tech rider in JSON with stage_name, power_amps, channels, monitors, backline_items, and changeover_min",
        "a microservice circuit-breaker metrics snapshot with service, collected_at, and 4 downstream dependencies (name, state, error_rate, p99_ms)",
        "a SaaS audit log export with org_id, export_range, and 5 events (event_id, actor, action, resource, ip_masked, timestamp_utc, outcome)",
        "a recipe meal-prep grocery list grouped by aisle (produce, pantry, dairy, spices) with item, qty, unit, and estimated_cost_usd",
        "a smart-thermostat weekly comfort schedule with timezone, eco_temp_c, and weekday/weekend setpoints across 4 periods",
        "a tabletop RPG encounter balance sheet with party_level, party_size, environment, monsters (4 objects), xp_budget, and treasure",
        "a web crawler robots & politeness configuration with user_agent, max_concurrency, crawl_delay_ms, allowed_domains, and url_filters",
        "a home network VLAN & DHCP reservation map with router_model, dns_servers, and 4 VLANs (id, name, subnet, gateway, devices)",
        "a book-club reading calendar for 6 months with club_name, meeting_day, and 6 monthly picks (month, title, author, pages, host)",
        "a containerized batch-job specification with job_name, image, command, env, cpu_cores, memory_gb, retry_limit, and output_bucket",
        "a weather-station daily summary with station_id, date, temp_min_c, temp_max_c, precip_mm, peak_gust_kph, pressure_hpa, and uv_max",
        "a customer onboarding checklist workflow with workflow_id, segment, and 6 ordered steps (step_id, title, owner_role, automated, sla_hours)",
        "a fleet EV charging schedule with depot_id, tariff_windows, max_grid_kw, and 4 vehicles (vehicle_id, soc_pct, target_soc_pct, depart_time)",
        "a GraphQL-to-REST migration mapping table with service, target_date, and 5 mappings (gql_field, rest_method, rest_path, owner, status)",
        "a bookstore inventory restock purchase order with po_number, distributor, terms, and 6 titles (isbn, title, qty, wholesale_cents)",
        "a structured tool-use agent trajectory summary with task_id, status, turns, tool_calls (4 steps with tool, latency_ms, ok), and final_verdict",
        "a soil-moisture sensor mesh topology with gateway_id, radio_band_mhz, interval_sec, and 5 nodes (node_id, rssi_dbm, battery_v, moisture_pct)",
        "a CI flakiness dashboard report with repo, window_days, total_runs, and 5 flaky tests (test_name, flake_rate_pct, avg_sec, owner)",
        "a structured resume / CV profile for a fictional marine robotics engineer with name, summary, skills, 2 roles, education, and publications",
        "a print-shop job ticket with job_id, client, paper_stock_gsm, trim_size_mm, colors, finishing, quantity, and proof_approved",
        "a clean OpenTelemetry-style span batch with service_name, trace_id, and 4 nested spans (span_id, parent_id, op, duration_ms, attributes)",
        "a coffee-shop shift roster for a Saturday with shop_id, date, and 5 shifts (employee, role, start, end, break_min)",
        "a software license compliance report with project, scanned_at, total_deps, summary_by_license, and 3 flagged_items",
        "a multi-currency treasury balance sheet with company, as_of_utc, base_currency, and 5 accounts (currency, balance, fx_rate, usd_equiv)",
        "a digital library lending policy config with max_loans, loan_days, renewals_allowed, hold_expiry_days, and fine_schedule",
        "a distributed lock lease table snapshot with cluster, term, and 5 active leases (resource_key, holder_id, fencing_token, expires_utc)",
        "a hardware thermal-test matrix with device, ambient_c, and 5 workloads (name, power_w, peak_temp_c, throttled, fan_rpm)",
        "a mountain-hut reservation ledger with hut_name, season, capacity, and 4 bookings (booking_id, party_size, check_in, nights, meals)",
        "a video-game server match telemetry summary with match_id, map, duration_sec, tick_rate_hz, team_scores, and 4 player stats",
        "a Kubernetes-style CronJob schedule config in JSON with name, schedule, concurrency_policy, history_limits, and job_template",
        "a structured NLP entity-extraction output for a fictional press release with doc_id, entities (6 objects with text, label, span), and sentiment",
        "a sailboat safety-equipment inspection checklist with vessel_name, inspector, date, and 6 categories (item, required, expiry, status)",
        "a podcast RSS feed JSON representation with title, link, language, categories, explicit, and 4 episodes",
        "a solar-eclipse viewing plan with location, date, contact_times_utc (C1..C4), totality_sec, equipment_list, and backup_site",
        "a data-warehouse table lineage graph with target_table, refresh_cadence, upstream_tables (4), transforms, and downstream_dashboards",
        "a structured customer refund decision object with refund_id, order_id, reason_code, eligible, amount_cents, policy_rule, and notes",
        "a neighborhood tool-library catalog with branch, membership_fee_usd, and 6 tools (tool_id, name, category, deposit_usd, status)",
        "a synthetic benchmark comparison table in JSON with suite, hardware, date, and 4 configs (name, throughput_tps, latency_ms, mem_gb)",
        "a clean YAML-convertible JSON config for an NGINX-like reverse proxy with upstreams (3), routes (4), tls_min_version, and gzip",
        "a botanical seed-swap inventory with organizer, season, and 6 seed packets (species, variety, harvest_year, germination_pct, packets_avail)",
        "a music studio session booking sheet with studio_room, date, engineer, sample_rate_hz, bit_depth, tracks_planned, and gear_list",
        "a warehouse cold-chain compliance log with shipment_id, min_c, max_c, breach_count, and 6 hourly sensor checkpoints",
        "a structured error-catalog specification with service, doc_base_url, and 6 error codes (code, http_status, retryable, message, remediation)",
        "a municipal recycling pickup schedule with city, effective_date, and 5 zones (zone_id, day, streams, holiday_shift)",
        "a multi-step agentic tool plan in JSON with goal, constraints, and 5 steps (step_id, tool_name, args, expected_output, fallback)",
        "a research paper metadata record with doi, title, authors (3 with affiliation), venue, year, keywords, and bibtex_key",
        "a home espresso dial-in log with bean_origin, roast_date, grinder_setting, and 4 shots (dose_g, yield_g, time_sec, temp_c, notes)",
        "a structured incident postmortem document with incident_id, severity, duration_min, impact, root_cause, timeline (4), and follow_ups (3)",
        "a bakery allergen & nutrition matrix for 5 pastries with item, calories, allergens array, vegan, gluten_free, and shelf_life_hours",
        "a clean JSON schema for a webhook subscription API payload with url, secret_ref, events enum, active boolean, and metadata map",
        "a cloud storage lifecycle policy with bucket, versioning, and 4 rules (id, prefix, transition_days, storage_class, expire_days)",
        "a clean OpenAI-style tool definition array declaring 3 tools (`query_metrics`, `create_ticket`, `fetch_logs`) with strict JSON Schema parameters",
        "a structured travel expense report with report_id, traveler, trip_purpose, currency, and 5 receipts (date, category, vendor, amount, reimbursable)",
        "a university lab equipment booking schedule with lab_id, date, safety_level, and 5 reservations (instrument, user, start, end, approved)",
    ]
    for i, spec in enumerate(json_specs):
        fmt = "Output valid JSON only, with no markdown fences or commentary." if i % 2 == 0 else "Output a clean, valid JSON object matching all requested fields."
        items.append({"domain": "json", "prompt": f"Generate {spec}. {fmt}"})

    rng.shuffle(items)
    assert len(items) >= 128, f"Need >=128 json prompts, got {len(items)}"
    return items[:128]


def build_long_context_prompts(rng: random.Random) -> List[Dict]:
    """
    Build 127 long-context & multi-turn conversations (512..1400 token contexts)
    so DFlash 2 context cross-attention stays sharp well past position 512!
    """
    items = []

    # Long reusable technical/narrative passages combined with diverse deep follow-up tasks
    code_modules = [
        (
            "TaskQueue",
            """```python
import heapq
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

@dataclass(order=True)
class ScheduledJob:
    run_at: float
    priority: int
    seq: int
    job_id: str = field(compare=False)
    fn: Callable[..., Any] = field(compare=False)
    args: Tuple[Any, ...] = field(default_factory=tuple, compare=False)
    retries: int = field(default=0, compare=False)
    max_retries: int = field(default=3, compare=False)
    cancelled: bool = field(default=False, compare=False)

class PriorityScheduler:
    def __init__(self, num_workers: int = 4):
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._heap: List[ScheduledJob] = []
        self._by_id: Dict[str, ScheduledJob] = {}
        self._seq = 0
        self._stopped = False
        self._metrics = {"submitted": 0, "succeeded": 0, "failed": 0, "retried": 0, "cancelled": 0}
        self._workers = [
            threading.Thread(target=self._worker_loop, name=f"sched-{i}", daemon=True)
            for i in range(num_workers)
        ]

    def start(self) -> None:
        for w in self._workers:
            w.start()

    def submit(self, job_id: str, fn: Callable[..., Any], *args: Any,
               delay: float = 0.0, priority: int = 10, max_retries: int = 3) -> None:
        with self._cv:
            if self._stopped:
                raise RuntimeError("scheduler stopped")
            self._seq += 1
            job = ScheduledJob(
                run_at=time.monotonic() + delay,
                priority=priority,
                seq=self._seq,
                job_id=job_id,
                fn=fn,
                args=args,
                max_retries=max_retries,
            )
            heapq.heappush(self._heap, job)
            self._by_id[job_id] = job
            self._metrics["submitted"] += 1
            self._cv.notify_all()

    def cancel(self, job_id: str) -> bool:
        with self._cv:
            job = self._by_id.get(job_id)
            if job is None or job.cancelled:
                return False
            job.cancelled = True
            self._metrics["cancelled"] += 1
            return True

    def _worker_loop(self) -> None:
        while True:
            with self._cv:
                while not self._stopped:
                    if not self._heap:
                        self._cv.wait()
                        continue
                    top = self._heap[0]
                    if top.cancelled:
                        heapq.heappop(self._heap)
                        continue
                    wait = top.run_at - time.monotonic()
                    if wait > 0:
                        self._cv.wait(timeout=wait)
                        continue
                    job = heapq.heappop(self._heap)
                    break
                else:
                    return
            try:
                job.fn(*job.args)
                with self._cv:
                    self._metrics["succeeded"] += 1
                    self._by_id.pop(job.job_id, None)
            except Exception:
                with self._cv:
                    if job.retries < job.max_retries and not job.cancelled:
                        job.retries += 1
                        job.run_at = time.monotonic() + (0.25 * (2 ** job.retries))
                        heapq.heappush(self._heap, job)
                        self._metrics["retried"] += 1
                        self._cv.notify_all()
                    else:
                        self._metrics["failed"] += 1
                        self._by_id.pop(job.job_id, None)
```"""
        ),
        (
            "StorageEngine",
            """```rust
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Record {
    pub seq: u64,
    pub key: Vec<u8>,
    pub value: Option<Vec<u8>>, // None represents tombstone deletion
}

pub struct MiniLogStore {
    dir: PathBuf,
    wal: File,
    memtable: BTreeMap<Vec<u8>, Option<Vec<u8>>>,
    next_seq: u64,
    bytes_written: u64,
    flush_threshold: u64,
}

impl MiniLogStore {
    pub fn open(dir: impl AsRef<Path>, flush_threshold: u64) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let wal_path = dir.join("active.wal");
        let mut wal = OpenOptions::new().create(true).read(true).append(true).open(&wal_path)?;
        let mut memtable = BTreeMap::new();
        let mut next_seq = 1u64;
        wal.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; 17];
        while wal.read_exact(&mut hdr).is_ok() {
            let seq = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
            let klen = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
            let vlen = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
            let kind = hdr[16];
            let mut key = vec![0u8; klen];
            wal.read_exact(&mut key)?;
            let val = if kind == 1 {
                let mut v = vec![0u8; vlen];
                wal.read_exact(&mut v)?;
                Some(v)
            } else {
                None
            };
            memtable.insert(key, val);
            next_seq = seq + 1;
        }
        let bytes_written = wal.metadata()?.len();
        Ok(Self { dir, wal, memtable, next_seq, bytes_written, flush_threshold })
    }

    pub fn put(&mut self, key: Vec<u8>, val: Vec<u8>) -> io::Result<u64> {
        let seq = self.next_seq;
        self.next_seq += 1;
        let mut buf = Vec::with_capacity(17 + key.len() + val.len());
        buf.extend_from_slice(&seq.to_le_bytes());
        buf.extend_from_slice(&(key.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(val.len() as u32).to_le_bytes());
        buf.push(1u8);
        buf.extend_from_slice(&key);
        buf.extend_from_slice(&val);
        self.wal.write_all(&buf)?;
        self.bytes_written += buf.len() as u64;
        self.memtable.insert(key, Some(val));
        Ok(seq)
    }

    pub fn delete(&mut self, key: Vec<u8>) -> io::Result<u64> {
        let seq = self.next_seq;
        self.next_seq += 1;
        let mut buf = Vec::with_capacity(17 + key.len());
        buf.extend_from_slice(&seq.to_le_bytes());
        buf.extend_from_slice(&(key.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.push(0u8);
        buf.extend_from_slice(&key);
        self.wal.write_all(&buf)?;
        self.bytes_written += buf.len() as u64;
        self.memtable.insert(key, None);
        Ok(seq)
    }

    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        self.memtable.get(key).and_then(|v| v.as_deref())
    }
}
```"""
        ),
        (
            "HttpRouter",
            """```typescript
type Handler = (req: Request, params: Record<string, string>) => Promise<Response> | Response;
type Middleware = (req: Request, next: () => Promise<Response>) => Promise<Response>;

interface RouteNode {
  staticChildren: Map<string, RouteNode>;
  paramName?: string;
  paramChild?: RouteNode;
  wildcardChild?: RouteNode;
  handlers: Map<string, Handler>;
}

function makeNode(): RouteNode {
  return { staticChildren: new Map(), handlers: new Map() };
}

export class EdgeRouter {
  private root: RouteNode = makeNode();
  private middlewares: Middleware[] = [];

  use(mw: Middleware): this {
    this.middlewares.push(mw);
    return this;
  }

  add(method: string, pattern: string, handler: Handler): this {
    const segs = pattern.split("/").filter(Boolean);
    let node = this.root;
    for (const seg of segs) {
      if (seg.startsWith(":")) {
        const name = seg.slice(1);
        if (!node.paramChild) {
          node.paramChild = makeNode();
          node.paramName = name;
        } else if (node.paramName !== name) {
          throw new Error(`Conflicting param names :${node.paramName} vs :${name}`);
        }
        node = node.paramChild;
      } else if (seg === "*") {
        if (!node.wildcardChild) node.wildcardChild = makeNode();
        node = node.wildcardChild;
        break;
      } else {
        let next = node.staticChildren.get(seg);
        if (!next) {
          next = makeNode();
          node.staticChildren.set(seg, next);
        }
        node = next;
      }
    }
    node.handlers.set(method.toUpperCase(), handler);
    return this;
  }

  match(method: string, pathname: string): { handler: Handler; params: Record<string, string> } | null {
    const segs = pathname.split("/").filter(Boolean);
    const params: Record<string, string> = {};
    let node: RouteNode | undefined = this.root;
    for (let i = 0; i < segs.length && node; i++) {
      const seg = segs[i];
      const exact = node.staticChildren.get(seg);
      if (exact) {
        node = exact;
      } else if (node.paramChild && node.paramName) {
        params[node.paramName] = decodeURIComponent(seg);
        node = node.paramChild;
      } else if (node.wildcardChild) {
        params["*"] = segs.slice(i).join("/");
        node = node.wildcardChild;
        break;
      } else {
        return null;
      }
    }
    const handler = node?.handlers.get(method.toUpperCase());
    return handler ? { handler, params } : null;
  }

  async handle(req: Request): Promise<Response> {
    const url = new URL(req.url);
    const matched = this.match(req.method, url.pathname);
    const dispatch = async (idx: number): Promise<Response> => {
      if (idx < this.middlewares.length) {
        return this.middlewares[idx](req, () => dispatch(idx + 1));
      }
      if (!matched) return new Response("Not Found", { status: 404 });
      return matched.handler(req, matched.params);
    };
    return dispatch(0);
  }
}
```"""
        ),
        (
            "RingBufferC",
            """```c
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Single-producer single-consumer byte ring buffer (capacity must be power of two)
typedef struct {
    uint8_t *buf;
    size_t mask;
    _Alignas(64) atomic_size_t head; // written by consumer, read by producer
    _Alignas(64) atomic_size_t tail; // written by producer, read by consumer
} spsc_bytes_t;

static inline bool spsc_init(spsc_bytes_t *q, uint8_t *storage, size_t cap) {
    if (!q || !storage || cap < 2 || (cap & (cap - 1)) != 0) return false;
    q->buf = storage;
    q->mask = cap - 1;
    atomic_init(&q->head, 0);
    atomic_init(&q->tail, 0);
    return true;
}

static inline size_t spsc_used(const spsc_bytes_t *q) {
    size_t t = atomic_load_explicit(&q->tail, memory_order_acquire);
    size_t h = atomic_load_explicit(&q->head, memory_order_acquire);
    return t - h;
}

static inline size_t spsc_write(spsc_bytes_t *q, const uint8_t *src, size_t n) {
    size_t cap = q->mask + 1;
    size_t t = atomic_load_explicit(&q->tail, memory_order_relaxed);
    size_t h = atomic_load_explicit(&q->head, memory_order_acquire);
    size_t free_bytes = cap - (t - h);
    if (n > free_bytes) n = free_bytes;
    if (n == 0) return 0;
    size_t idx = t & q->mask;
    size_t first = cap - idx;
    if (first > n) first = n;
    memcpy(q->buf + idx, src, first);
    if (n > first) memcpy(q->buf, src + first, n - first);
    atomic_store_explicit(&q->tail, t + n, memory_order_release);
    return n;
}

static inline size_t spsc_read(spsc_bytes_t *q, uint8_t *dst, size_t n) {
    size_t cap = q->mask + 1;
    size_t h = atomic_load_explicit(&q->head, memory_order_relaxed);
    size_t t = atomic_load_explicit(&q->tail, memory_order_acquire);
    size_t avail = t - h;
    if (n > avail) n = avail;
    if (n == 0) return 0;
    size_t idx = h & q->mask;
    size_t first = cap - idx;
    if (first > n) first = n;
    memcpy(dst, q->buf + idx, first);
    if (n > first) memcpy(dst + first, q->buf, n - first);
    atomic_store_explicit(&q->head, h + n, memory_order_release);
    return n;
}
```"""
        ),
    ]

    code_tasks = [
        "Review this implementation thoroughly for subtle concurrency, edge-case, and crash-safety bugs. List each issue by severity and provide concrete code fixes.",
        "Extend this code with graceful shutdown, structured observability counters, and a dead-letter / error-reporting hook without breaking existing callers.",
        "Write a thorough unit test suite covering edge cases, wraparound/recovery behavior, and error paths for this module.",
        "Explain the memory ordering, locking, or data-structure invariants in this code, and show how to optimize its hot path for 3x higher throughput.",
        "Design a clean v2 refactor of this module separating storage/transport from scheduling/routing logic, and write out the key interfaces and updated methods.",
        "Analyze how this module behaves under overload, partial I/O failures, or corrupted input, and implement defensive guards for the top 3 failure modes.",
        "Add batch operations (`submit_batch` / `write_batch` / `match_batch`) to this module and analyze the amortized complexity improvement.",
        "Port the core design of this module into idiomatic Go (or Python if already Python -> Rust) preserving its exact invariants and error handling.",
        "Write a concise architectural design doc (context, invariants, bottlenecks, migration plan) for deploying this component in a latency-sensitive service.",
        "Trace step by step what happens during a worst-case burst of 10,000 requests against this code, identifying every bottleneck and memory allocation.",
    ]

    for mod_name, code_blob in code_modules:
        for task in code_tasks:
            items.append({
                "domain": "long",
                "prompt": f"Here is our existing `{mod_name}` module:\n\n{code_blob}\n\n{task}",
            })

    # Long design / narrative / report documents with deep analysis or continuation prompts
    long_docs = [
        (
            "Regional Ferry Fleet Electrification Report",
            """Executive Brief — Cascadia Coastal Transit Authority (2026–2034 Fleet Plan)

1. Current Baseline:
The authority operates 14 diesel-electric passenger-and-vehicle ferries across 6 Puget Sound corridors, logging 1.42 million nautical miles annually and consuming 11.8 million gallons of ultra-low-sulfur marine diesel. Average vessel age is 27.4 years; 4 vessels exceed 40 years and experience 14% unscheduled dry-dock downtime due to obsolete propulsion switchgear and scarce gearbox spares. Fuel and maintenance account for 61% of operating cost.

2. Corridor Profiles:
- Corridor A (Bainbridge–Downtown, 7.6 nm, 35 min crossing, 18 min turnaround): highest ridership (6.2M/yr), 2 vessels on 45-min headways, peak power 4.8 MW. Ideal candidate for rapid shore charging (6 MW automated pantograph).
- Corridor B (Bremerton–Downtown, 14.1 nm, 60 min crossing, 22 min turnaround): commuter express, strict wake restrictions inside Rich Passage, needs 11.5 MWh battery pack or plug-in hybrid reserve for gale headwinds.
- Corridor C (Edmonds–Kingston, 4.9 nm, 30 min crossing, 15 min turnaround): heavy freight trucks, high peak-to-off-peak load variance, shore substation currently limited to 3.5 MVA until utility feeder upgrade in 2029.
- Corridor D (San Juan Inter-Island, 22.8 nm multi-stop loop): remote terminals with weak rural distribution lines; full battery-only infeasible without onboard biodiesel range extender or terminal microgrid storage (BESS).

3. Capital & Grid Constraints:
Terminal electrification requires $14M–$28M per slip for medium-voltage switchgear, 13.8 kV feeders, and 4 MWh dockside buffer batteries (to shave 6 MW charging peaks down to a steady 1.8 MW utility draw). Shipbuilding slot availability restricts new vessel deliveries to 2 hulls per year starting 2028. Converting 4 mid-life vessels from diesel to plug-in hybrid takes 9 months per hull in dry dock, reducing spare fleet margin below the 2-vessel resilience minimum during summer peak unless staged carefully.

4. Risk Register:
- Utility transformer lead times currently average 110 weeks.
- Winter windstorms (>45 kt) increase propulsion energy draw by 28–35%, requiring minimum 25% reserve state-of-charge at all times.
- Crew retraining on high-voltage DC bus isolation and lithium-iron-phosphate (LFP) thermal-runaway containment procedures requires 160 hours per licensed engineer."""
        ),
        (
            "Postmortem: Checkout Latency Cascade",
            """Incident Report INC-4821 — Checkout API p99 Latency Spike (180 ms -> 9.4 s)

Timeline (UTC):
- 14:02: Release v2.41.0 rolls out to `checkout-api` (24 pods across 3 AZs). Change includes a new promo-code eligibility check calling `loyalty-svc` synchronously inside the cart-pricing loop.
- 14:07: Flash sale banner goes live on mobile home screen; traffic rises from 1,400 RPS to 3,900 RPS (2.8x baseline).
- 14:09: `loyalty-svc` PostgreSQL read replica CPU hits 98%. Slow query log shows sequential scans on `member_grants(account_id, campaign_id)` because `campaign_id` was passed as text while column type is `bigint`, preventing index use.
- 14:11: `checkout-api` client timeout to `loyalty-svc` is configured at 4.0 s with 2 retries (no jitter, no retry budget). Effective request amplification reaches 3x -> 11,700 RPS against `loyalty-svc`.
- 14:13: `checkout-api` worker threads saturate waiting on `loyalty-svc`; connection pool to primary `orders-db` leaks/stalls behind queued requests, causing even non-promo checkouts to time out with 504 Gateway Timeout.
- 14:16: On-call triggers feature-flag kill switch `promo_loyalty_check=false`. Kill switch config cache has a 5-minute TTL and reloads lazily only after a request finishes, delaying recovery.
- 14:21: On-call rolls back `checkout-api` to v2.40.9 and restarts pods with rolling surge; latency recovers to 210 ms by 14:26.

Impact:
- 19 minutes of degraded checkout; ~14,200 failed checkout attempts (68% recovered on user retry within 10 minutes; estimated net lost orders ~4,500).
- Zero data corruption or duplicate charges (payment idempotency keys held cleanly).

Open Questions:
1. Why did staging load tests miss the implicit text-to-bigint cast?
2. How should retries, timeouts, bulkheads, and feature-flag propagation be redesigned so a secondary service (`loyalty-svc`) can never take down primary checkout?"""
        ),
        (
            "Archivist's Field Journal: The Sunken Mill",
            """Excerpt from Clara Vance's Survey Notes — October 14, Alder Creek Valley

We reached the lower stone weir just after seven, when mist still clung waist-high across the gravel bars. On the 1912 county plat map, Miller's Grist & Saw Mill sat thirty yards east of the iron footbridge, fed by a timber flume cut straight along the basalt bluff. Today only the granite wheel-pit and three courses of lime-mortared foundation walls remain above the blackberry brambles, yet the flume shelf is still unmistakable—a ruler-straight bench carved into dark stone, carpeted in licorice fern and wet alder leaves.

Inside the wheel-pit, our surveyor Tomas spotted two iron pintle hinges still leaded into the capstone and, wedged beneath a fallen cedar slab, a half-submerged cast-iron gear wheel nearly four feet across with wooden maple cogs mostly rotted away. Strangely, the upstream sluice gate was not rusted open as we expected from the 1938 flood photographs; someone had bolted a thick Douglas-fir plank across the intake grooves using galvanized carriage bolts that looked no older than thirty years. Behind the plank, tucked inside a dry notch beneath the overhang where rain never reaches, lay a galvanized surveyor's canister wrapped in faded oilcloth.

Tomas hesitated before touching it. The county permit covered surface photography and GPS measurements of the masonry, not excavation, and the canister clearly wasn't a century-old mill relic. Still, the lid had already worked loose, and a corner of waxed graph paper peeked out along with what looked like a brass plumb bob and a pencil stub sharpened to two inches."""
        ),
        (
            "Compiler Optimization Notes: Register Pressure & Tiling",
            """Internal Engineering Memo — Apple9 / A18 Pro Metal Kernel Performance Notes

Background:
During batched MoE decode (L = 2..8 tokens) with 1.5-bit trellis weights (`TQ1_5`) and 3-bit affine dense weights (`Q3`), our 5-core GPU is strictly memory-bandwidth bound at L=1 (~38 GB/s realized DRAM bandwidth) and transitions into a mixed bandwidth + register-pressure regime at L=4..8.

Observations from Metal shader counters:
1. When each SIMD-group (32 lanes) accumulates 4 output rows × 4 tokens in `float` (16 accumulators) plus holds an 8-element unpacked weight vector and 4 FWHT activation vectors, register count climbs from 64 to 112 per thread, dropping threadgroup occupancy from 4 resident waves to 2.
2. Keeping `tg_lut[512]` in threadgroup memory (16 KB) eliminates the transcendental bit-unpacking math, but bank conflicts appear whenever adjacent lanes index strides of 32 bytes. Padding or swizzling indices by `(idx ^ (lane & 7))` recovers 18% ALU utilization.
3. Moving the Walsh-Hadamard transform (FWHT-128) out of the MoE down-projection inner loop into a tiny pre-pass amortizes the butterfly stages across all 8 active experts and drops inner-loop instruction count by 22%.
4. On `lm_head` (200,058 rows × 2,304 cols), computing a 2-bit shortlist screen first reduces exact Q6_K CPU/GPU evaluation from 200K rows down to 256 candidates—a 780x work reduction—provided the 2-bit quantization error stays small enough to guarantee 99.9%+ top-1 recall (100% greedy parity verified across 6 multi-domain prompts).
5. Memory footprint budget on 8 GB devices is tight: keeping resident dirty `phys_footprint` below 1.0 GiB leaves ample headroom for macOS WindowServer, browser tabs, and the ANE runtime without triggering jetsam or swap thrashing."""
        ),
    ]

    doc_tasks = [
        "Summarize the 5 most critical insights from this document in crisp bullet points, then propose a prioritized 3-phase action plan with measurable exit criteria.",
        "Identify every hidden risk, unstated assumption, or tension in this text, and write concrete recommendations to mitigate each one.",
        "Continue this document seamlessly in the exact same voice and level of detail for another 300–400 words.",
        "Draft an executive Q&A memo answering the 4 toughest questions a skeptical stakeholder would ask after reading this.",
        "Convert the key facts, constraints, and open risks from this document into a structured technical decision matrix with clear trade-offs.",
        "Write a concise, well-structured engineering checklist derived directly from the details above so a team can execute safely next week.",
        "Critique the approach described above from a contrarian perspective: what simpler alternative might achieve 80% of the benefit at half the cost?",
    ]
    for title, doc in long_docs:
        for task in doc_tasks:
            items.append({
                "domain": "long",
                "prompt": f"Read the following document ({title}) carefully:\n\n{doc}\n\n{task}",
            })

    # Multi-turn realistic conversations (2–3 prior turns -> ~500-1000 token prompt before new assistant turn!)
    multiturn_convos = [
        [
            {"role": "user", "content": "We are designing a small local-first notes app in Swift + SQLite that syncs via CRDTs over an optional S3 bucket. What data model would you recommend for notes, tags, and edit history?"},
            {"role": "assistant", "content": "Use an append-only operation log table (`ops(hlc TEXT PRIMARY KEY, doc_id TEXT, actor_id TEXT, op_type TEXT, payload BLOB)`) paired with materialized view tables (`notes`, `note_tags`) rebuilt incrementally. For note text, either store LWW-Register per block/paragraph (simple, low overhead, ideal for Markdown blocks) or a lightweight RGA/Yjs-style sequence CRDT if simultaneous character-level editing matters. Hybrid Logical Clocks (HLC) give causal ordering plus human-readable timestamps without depending on synchronized wall clocks. For S3 sync, batch ops into immutable segment files keyed by `<actor_id>/<hlc_start>.seg` and maintain a small per-device cursor table so syncing is just `ListObjectsV2` + downloading unseen segments."},
            {"role": "user", "content": "That segment design is clean. Now walk through how compaction/snapshotting should work once a user has 50,000 ops over two years, so a brand-new device doesn't have to replay all 50,000 segments, while ensuring an offline laptop that wakes up after 3 weeks never loses edits."},
        ],
        [
            {"role": "user", "content": "I'm building a Python CLI benchmark harness that runs A/B comparisons between two server binaries on macOS. What statistical pitfalls should I avoid when measuring latency and throughput on a laptop?"},
            {"role": "assistant", "content": "Four big traps on laptops: (1) Thermal throttling—running all A trials then all B trials biases B downward as the SoC heats up. Always interleave AB/BA pairs with short cool-down pauses. (2) Cold-cache and JIT/Metal shader compilation—discard at least one warmup request per binary before timing. (3) Heavy-tailed latency distributions—report median, p95, and trimmed mean alongside raw mean, and use paired differences (e.g., Wilcoxon signed-rank or paired bootstrap CI) rather than unpaired t-tests. (4) Background OS noise—disable Spotlight indexing on scratch dirs, keep power plugged in or consistently on battery, and log both wall-clock and GPU/CPU time."},
            {"role": "user", "content": "Great points. Write a concise Python module `ab_stats.py` that takes paired AB/BA latency measurements (in ms), computes paired median difference, 95% bootstrap confidence interval, and outputs a clean verdict (faster / slower / inconclusive)."},
        ],
        [
            {"role": "user", "content": "Let's outline a short mystery story set in a 1920s botanical conservatory where a rare night-blooming orchid disappears before the society gala. Give me 4 intriguing suspects with distinct motives."},
            {"role": "assistant", "content": "Here are four suspects: (1) Dr. Henrik Lindqvist, the aging head botanist whose funding depends on proving the orchid's provenance—rumor says he misclassified it years ago and fears scrutiny from visiting Kew experts. (2) Clara Beaumont, a rival collector who bid unsuccessfully for the specimen in Lisbon and was seen sketching the greenhouse latch system. (3) Mateo Silva, the night boiler-keeper who owes heavy debts and knows every steam tunnel connecting the palm house to the street. (4) Eleanor Finch, a botanical illustrator who insists the plant's original field notes were stolen from her late father's expedition."},
            {"role": "user", "content": "Love those characters. Now write Scene 1 (around 350 words) where Detective Nora Sato arrives at the misty conservatory at dawn, inspects the empty glass bell jar, and notices one tiny physical clue that points away from an outside break-in."},
        ],
        [
            {"role": "user", "content": "We have a 12-million-row PostgreSQL `events` table (`id`, `org_id`, `user_id`, `event_type`, `payload jsonb`, `created_at timestamptz`). Dashboards filter by `org_id`, `event_type`, and last 30 days, and queries are taking 8 seconds. How should we optimize it?"},
            {"role": "assistant", "content": "First, create a composite B-tree index on `(org_id, event_type, created_at DESC)`—putting equality predicates first and the range column last lets Postgres perform a tight index range scan. Second, if dashboards aggregate counts per hour/day, maintain a monthly range-partitioned `events` table (partitioned by `created_at`) so old months drop cleanly without vacuum bloat, plus an hourly rollup table refreshed incrementally. Third, avoid indexing the entire `payload` JSONB with a giant GIN index unless arbitrary key lookups are required; instead use expression indexes on the 1–2 specific JSONB fields actually filtered."},
            {"role": "user", "content": "Let's implement the monthly partitioning + hourly rollup design. Write the exact PostgreSQL DDL for the partitioned `events` table, the composite index, the `events_hourly` rollup table, and the idempotent `INSERT ... ON CONFLICT DO UPDATE` refresh query for the last 2 hours."},
        ],
        [
            {"role": "user", "content": "Explain why low-bit weight quantization (like 4-bit or 2-bit) suffers from activation/weight outliers in transformer linear layers, and compare group-wise scaling vs Hadamard rotation."},
            {"role": "assistant", "content": "In uniform quantization, a single outlier weight of magnitude 5× the typical weight stretches the quantization grid across the entire row or group, starving normal weights of resolution and sharply increasing quantization MSE. Group-wise scaling (e.g., group size 32 or 64) isolates each outlier to just 32 weights, raising SQNR by ~3–5 dB at the cost of storing 1–2 extra scales per group (~0.5 bpw overhead). Hadamard rotation (FWHT) takes a complementary approach: multiplying weights and activations by an orthogonal Walsh-Hadamard matrix spreads outlier energy evenly across all coordinates (making values nearly Gaussian) without changing the inner product `x · w = (Hx) · (Hw)`, which makes even 1.5–2 bit codebooks work remarkably well."},
            {"role": "user", "content": "Now compare per-channel symmetric MSE-clipped INT4 (like Apple Neural Engine W4A16) against group-32 affine Q4 during Quantization-Aware Training (QAT). Why does training with group-32 QAT leave a gap when deploying on per-channel ANE INT4, and how should we fix the STE?"},
        ],
        [
            {"role": "user", "content": "I want to teach a 12-year-old how probability works using dice and card games—no dry formulas at first. Give me 3 fun hands-on mini-games that build intuition for expected value and independence."},
            {"role": "assistant", "content": "Try these three: (1) 'Pig' (push-your-luck die game): roll a 6-sided die repeatedly to bank points, but rolling a 1 wipes your turn's points—kids quickly discover the sweet spot around 20 points where expected gain turns negative. (2) 'Two-Dice Race': pick sums 2–12 as horses and race them across 10 steps; after two rounds kids vividly see why 7 wins far more than 2 or 12, naturally introducing combinations. (3) 'Coin Streak Detective': have them write 20 'fake' coin flips versus 20 real flips—real flips almost always have a streak of 4+ in a row, teaching independence and busting the gambler's fallacy."},
            {"role": "user", "content": "Those are awesome! Now write a short, friendly lesson script for the 'Two-Dice Race' activity, including a 6x6 grid explanation of why 7 is 6 times likelier than 12, and a bonus challenge question at the end."},
        ],
        [
            {"role": "user", "content": "We're migrating a small internal Rust HTTP service from blocking `ureq` + thread pool to `tokio` + `reqwest`. What are the top 4 pitfalls when mixing async code with CPU-bound or legacy blocking calls?"},
            {"role": "assistant", "content": "Watch out for: (1) Blocking the Tokio executor—calling `std::fs`, `std::thread::sleep`, or heavy JSON/crypto parsing directly inside an `async fn` stalls all tasks sharing that worker thread; offload via `tokio::task::spawn_blocking` or `rayon`. (2) Holding a `std::sync::Mutex` across an `.await` point—can deadlock the runtime; keep lock guards strictly inside synchronous blocks before awaiting. (3) Unbounded `tokio::spawn` fan-out—use `Semaphore` or `buffer_unordered(N)` to cap concurrency and memory. (4) Cancellation safety—dropping a future mid-`select!` can discard partial state if the inner operation isn't cancel-safe."},
            {"role": "user", "content": "Show a concrete Rust example demonstrating pitfall #1 and #3 fixed cleanly: an async handler that fetches up to 50 URLs with concurrency capped at 8, parses/compresses payloads via `spawn_blocking`, and enforces a 5-second per-URL timeout."},
        ],
        [
            {"role": "user", "content": "I'm planning a 4-day backpacking loop in the Sierra Nevada in late August at 9,000–11,500 ft elevation (~38 miles total). What are the most important gear and pacing considerations?"},
            {"role": "assistant", "content": "Late August in the High Sierra usually means dry trails, crisp nights (25–35°F above 10,000 ft), minimal snow on major passes, and occasional afternoon convective thunderstorms. Key essentials: an approved bear canister (required in most wilderness zones), a 20°F quilt/bag + R>=3.5 pad, sun protection (high UV at 11,000 ft), water filter with 2–3 L carry capacity for dry ridges, and a light rain shell/puffy. Plan to cross high passes before noon to beat afternoon lightning, hydrate aggressively to reduce altitude headaches, and budget Day 1 to shorter mileage (~7–8 miles) while acclimatizing."},
            {"role": "user", "content": "Can you draft a compact 4-day food & calorie menu (~3,200 kcal/day, lightweight no-cook lunches, hot dinners, fits in a BV500 bear canister) with approximate dry weights per day?"},
        ],
        [
            {"role": "user", "content": "We need to expose a clean JSON API for a job-processing service with idempotent job creation, status polling, and webhook delivery. Sketch the core endpoints and HTTP status codes."},
            {"role": "assistant", "content": "Core endpoints: `POST /v1/jobs` (requires `Idempotency-Key` header; returns `202 Accepted` with `job_id` and `Location: /v1/jobs/{id}`, or `200 OK` replaying the original job on duplicate key); `GET /v1/jobs/{id}` (returns `200 OK` with `status: queued|running|succeeded|failed|cancelled`, progress, timestamps, and `result_url` or structured `error`); `POST /v1/jobs/{id}/cancel` (returns `202 Accepted` or `409 Conflict` if already terminal); `GET /v1/jobs/{id}/events` (paginated audit trail). For webhooks, sign payloads with HMAC-SHA256 + timestamp header (`X-Signature: t=...,v1=...`) and retry with exponential backoff up to 24 hours."},
            {"role": "user", "content": "Now write the OpenAPI 3.1 YAML (or concise JSON) schema for `POST /v1/jobs` and `GET /v1/jobs/{id}`, plus a short Python webhook signature verification helper that prevents timing attacks and replay attacks."},
        ],
        [
            {"role": "user", "content": "What makes a sourdough loaf turn out with a tight, gummy crumb even when the starter seemed bubbly? Give me the 4 most common root causes."},
            {"role": "assistant", "content": "Usually one of four things: (1) Under-fermentation during bulk—cool kitchen temps (<70°F) mean a 4-hour bulk barely moves the dough, leaving dense bands near the bottom ('fool's crumb'). Go by 50–75% volume rise and jiggly aeration, not the clock. (2) Cutting the loaf while still hot—internal starch gelatinization sets during cooling; wait at least 2 hours. (3) Weak gluten development or over-hydration for your flour's protein content—do 3–4 gentle coil folds spaced 30 minutes apart. (4) Baking too cool or opening the Dutch oven lid too late, trapping steam without enough crust set."},
            {"role": "user", "content": "Walk me through a reliable weekend schedule for a 72% hydration country loaf (500 g flour: 80% bread flour, 20% whole wheat) starting Saturday morning at 9 a.m. for baking Sunday morning at 8 a.m."},
        ],
    ]

    # Expand multi-turn convos with varied follow-up turns / variations to build rich long-context samples
    for conv in multiturn_convos:
        items.append({"domain": "long", "messages": conv})

    # Additional 49 long-context synthesis/debugging/continuation prompts
    extra_long_pairs = [
        (code_modules[0], "Refactor `PriorityScheduler` to also support `shutdown(wait=True)` cleanly, preventing hung worker threads and ensuring in-flight jobs finish before returning."),
        (code_modules[0], "Add per-job timeout enforcement and a `stats()` snapshot method returning queue depth, oldest overdue job age, and success/retry ratios."),
        (code_modules[1], "Add SSTable flushing (`flush_to_sstable`) and binary-search point lookup across flushed SSTables to `MiniLogStore`, keeping crash safety intact."),
        (code_modules[1], "Add CRC32 checksums to every WAL record in `MiniLogStore` and handle torn tail writes cleanly during `open()` recovery."),
        (code_modules[2], "Add automatic `405 Method Not Allowed` with an accurate `Allow` header and `HEAD` fallback to `EdgeRouter`, plus unit tests."),
        (code_modules[2], "Fix any backtracking edge cases in `EdgeRouter.match` when a static prefix fails deeper down the tree and a sibling `:param` or `*` route should have matched."),
        (code_modules[3], "Add a zero-copy `spsc_peek_slice` + `spsc_consume` API to `spsc_bytes_t` so callers can parse framed messages without an intermediate copy."),
        (code_modules[3], "Prove formally why `spsc_write` and `spsc_read` are data-race free under the C11 memory model even when `head` and `tail` wrap around `SIZE_MAX`."),
        (long_docs[0], "Draft a JSON capital-budgeting summary for Corridors A–D capturing vessel counts, shore-charging MW, battery MWh, and key blockers from the report."),
        (long_docs[0], "Write a 400-word public town-hall speech from the Transit Authority director explaining the 2026–2034 electrification plan in plain, reassuring language."),
        (long_docs[1], "Write the exact PostgreSQL index migration, Go/Python retry-budget middleware, and non-blocking feature-flag poller needed to prevent INC-4821 from recurring."),
        (long_docs[1], "Draft a blameless engineering postmortem summary formatted for leadership: what went well, what went poorly, 5-whys root cause, and 6 concrete Jira tickets."),
        (long_docs[2], "Continue Clara Vance's field journal from the exact moment Tomas lifts the loose lid of the surveyor's canister. Keep the restrained, observant tone (~350 words)."),
        (long_docs[2], "Rewrite this scene from Tomas's first-person perspective, revealing why he hesitated before touching the canister."),
        (long_docs[3], "Based on these Metal kernel notes, design a benchmark plan to test whether moving from 5 drafter layers to 3 layers improves end-to-end tok/s on A18 Pro."),
        (long_docs[3], "Explain every single optimization in this memo to a strong C++ engineer who has never written a GPU compute shader before."),
    ]
    for (title, body), follow in extra_long_pairs:
        items.append({
            "domain": "long",
            "prompt": f"Context ({title}):\n\n{body}\n\nTask: {follow}",
        })

    # Add 33 more multi-turn coding/math/prose dialogues with substantial history
    extra_mt_topics = [
        ("Python async WebSocket chat server", "how to broadcast to rooms cleanly without holding a lock during slow sends", "Write the room manager class with per-client bounded queues and slow-consumer eviction."),
        ("C++20 memory pool for game entities", "how generational handles prevent dangling-pointer reuse bugs", "Implement `HandlePool<T>` with `emplace`, `get`, `erase`, and slot recycling."),
        ("SQL query optimization for multi-tenant SaaS", "why row-level security policies can hurt planner estimates", "Show how to structure composite indexes and RLS policies for a 50M-row `invoices` table."),
        ("Fourier analysis in audio DSP", "why window functions like Hann reduce spectral leakage", "Write a Python STFT + overlap-add magnitude-scaling filter in NumPy."),
        ("Distributed rate limiting with Redis", "comparing fixed window, sliding window log, and token bucket Lua scripts", "Write an atomic Redis Lua script implementing a token bucket with burst and TTL cleanup."),
        ("SwiftUI performance debugging", "why large ObservableObject updates trigger redundant view body invalidations", "Show how to refactor a dashboard screen using `@Observable` and fine-grained subviews."),
        ("Linear algebra for 3D graphics", "why quaternions avoid gimbal lock compared to Euler angles", "Write a clean C++ or Python quaternion class with `slerp`, rotation matrix conversion, and unit tests."),
        ("Git internals & merge conflicts", "how 3-way merge uses the merge-base commit and why criss-cross merges are tricky", "Walk through resolving a complex rebase conflict safely using `git rerere` and `git range-diff`."),
        ("Probability in A/B testing", "why peeking at p-values daily inflates false positive rates", "Explain sequential testing / alpha-spending and compute sample size for detecting a 1.5% lift from 10% baseline."),
        ("Rust error handling architecture", "when to use `thiserror` typed enums versus `anyhow` dynamic errors", "Design the error hierarchy for a CLI static-site generator with config, IO, template, and markdown errors."),
        ("Baking artisan pizza dough", "how 72-hour cold fermentation develops flavor and extensibility", "Write a baker's-percentage recipe and step-by-step schedule for 4 × 260g dough balls in a 500°F home oven with a steel."),
        ("Historical fiction scene crafting", "how to weave period details naturally without clunky exposition dumps", "Write a 350-word opening set in a 1904 Tokyo printmaker's shop on the eve of a woodblock exhibition."),
        ("Operating systems scheduling", "comparing CFS / EEVDF virtual runtime fairness with multi-level feedback queues", "Trace a concrete 4-process workload showing turnaround time and response latency under both schedulers."),
        ("Bayesian statistics in practice", "how conjugate priors update sequentially as new data arrives", "Walk through a Gamma-Poisson example modeling hourly support tickets before and after a product launch."),
        ("TypeScript API client design", "how discriminated unions eliminate impossible loading/error/data states", "Implement a typed fetch client with automatic token refresh deduplication and typed error variants."),
        ("Go profiling with pprof", "how to distinguish heap allocation pressure from CPU hot loops", "Show a realistic before/after Go string-parsing benchmark using `sync.Pool` and `strings.Builder`."),
        ("Climate & meteorology basics", "how Foehn / Chinook downslope winds warm and dry air adiabatically", "Explain the dry vs moist adiabatic lapse rates numerically for air rising 2,500 m over a mountain range and descending the leeward side."),
        ("Database isolation levels", "concrete anomalies: dirty read, non-repeatable read, phantom read, and write skew", "Construct a step-by-step two-transaction SQL schedule demonstrating write skew under Snapshot Isolation and fix it with `SELECT FOR UPDATE`."),
        ("Vector search & HNSW", "how hierarchical navigable small-world graphs achieve sub-linear ANN recall", "Explain the `M`, `efConstruction`, and `efSearch` trade-offs and write a minimal 2D greedy graph search in Python."),
        ("Personal finance & retirement math", "the difference between nominal return, real return, and sequence-of-returns risk", "Solve a concrete 30-year simulation comparing a 4% inflation-adjusted withdrawal under early vs late market drawdowns."),
        ("Embedded C state machines", "why table-driven FSMs beat deeply nested switch statements for protocol parsers", "Write a clean C table-driven parser for a framed binary sensor protocol with escape bytes and XOR checksum."),
        ("Container security hardening", "rootless containers, read-only rootfs, seccomp profiles, and dropping Linux capabilities", "Write a hardened multi-stage Dockerfile and runtime flags for a Python FastAPI service."),
        ("Acoustic ecology & bird song", "how urban background noise shifts songbird pitch and dawn-chorus timing", "Write a clear 350-word science-journalism feature explaining two landmark field studies and their open questions."),
        ("Graph algorithms for route planning", "why Contraction Hierarchies are orders of magnitude faster than plain Dijkstra on road networks", "Explain node contraction, shortcuts, and bidirectional search with a small 6-node worked example."),
        ("Frontend accessibility (a11y)", "focus trapping, roving tabindex, and ARIA roles for custom modal dialogs", "Write a clean, zero-dependency TypeScript accessible modal helper handling Escape, Tab cycling, and focus restoration."),
        ("Chemical kinetics & catalysis", "how catalysts lower activation energy without shifting equilibrium constants", "Derive the Arrhenius equation sensitivity numerically for a reaction whose activation energy drops from 80 to 55 kJ/mol at 300 K."),
        ("Distributed consensus timers", "why Raft election timeouts must be randomized and much larger than broadcast RTT", "Analyze what happens during a split vote in a 5-node cluster and write pseudocode for the candidate election loop."),
        ("Culinary knife skills & mise en place", "how uniform cut geometry controls even cooking and texture", "Write a practical step-by-step guide to prepping mirepoix and building a classic French pan sauce."),
        ("LLM inference serving", "how continuous batching and paged KV caches boost GPU utilization vs static batching", "Walk through memory math for serving 16 concurrent 4K-context requests on a 24 GB GPU with GQA 4:1."),
        ("Creative dialogue craft", "how subtext makes characters reveal what they want without stating it outright", "Write a 350-word scene where two business partners negotiate closing their neighborhood coffee roastery without ever saying the word 'bankrupt'."),
        ("Network packet capture debugging", "how to spot TCP zero-window stalls, duplicate ACKs, and MTU black holes in tcpdump", "Give the exact tcpdump/tshark filter commands and a step-by-step diagnostic playbook for intermittent API stalls."),
        ("Numerical stability in ML", "why naive variance `E[x^2] - E[x]^2` suffers catastrophic cancellation in float16/float32", "Implement Welford's online algorithm and parallel Chan merge formula in Python and verify against naive variance on shifted data."),
        ("Architecture of static site search", "building a compact client-side BM25 inverted index under 150 KB gzipped", "Write a Python index builder and tiny JavaScript BM25 query scorer with prefix matching."),
    ]
    for topic, subtopic, followup in extra_mt_topics:
        items.append({
            "domain": "long",
            "messages": [
                {"role": "user", "content": f"Let's discuss {topic}. Can you give me a clear, concise technical primer on {subtopic}?"},
                {
                    "role": "assistant",
                    "content": (
                        f"When working with {topic}, the core principle behind {subtopic} is balancing correctness, "
                        f"clarity, and bounded resource usage under realistic load. First, identify the exact invariants "
                        f"that must never break (such as ordering, memory bounds, or state consistency), then isolate "
                        f"the hot path from slow or fallible side effects. Measure with realistic inputs rather than "
                        f"synthetic micro-cases, and make failure modes explicit so callers can recover cleanly. "
                        f"If you'd like, we can now turn this directly into a concrete implementation or worked example."
                    ),
                },
                {"role": "user", "content": followup},
            ],
        })

    rng.shuffle(items)
    assert len(items) >= 127, f"Need >=127 long prompts, got {len(items)}"
    return items[:127]


def main():
    ap = argparse.ArgumentParser(description="Build 1,260-prompt multi-domain corpus for Neo DFlash 2 v2")
    ap.add_argument("--out", default="training_data/neo_dflash2_v2/prompts_neo_d2.jsonl")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    code = build_code_prompts(rng)      # 375 -> 360 train + 15 val
    math_p = build_math_prompts(rng)    # 315 -> 300 train + 15 val
    prose = build_prose_prompts(rng)    # 315 -> 300 train + 15 val
    jsn = build_json_prompts(rng)       # 128 -> 120 train +  8 val
    lng = build_long_context_prompts(rng)  # 127 -> 120 train +  7 val

    train_items = []
    val_items = []
    for pool, n_val in [(code, 15), (math_p, 15), (prose, 15), (jsn, 8), (lng, 7)]:
        for it in pool[:-n_val]:
            it["split"] = "train"
            train_items.append(it)
        for it in pool[-n_val:]:
            it["split"] = "val"
            val_items.append(it)

    rng.shuffle(train_items)

    # Deduplicate and verify strict disjointness from check_neo_decode.py
    seen = set()
    all_items = train_items + val_items
    for it in all_items:
        check_disjoint(it)
        key = json.dumps(it.get("messages") or it.get("prompt"), sort_keys=True)
        assert key not in seen, f"Duplicate prompt detected: {key[:120]}"
        seen.add(key)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for it in all_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    from collections import Counter
    tr_c = Counter(it["domain"] for it in train_items)
    va_c = Counter(it["domain"] for it in val_items)
    print(f"Wrote {len(all_items)} prompts -> {args.out}")
    print(f"  Train ({len(train_items)}): {dict(sorted(tr_c.items()))}")
    print(f"  Val   ({len(val_items)}): {dict(sorted(va_c.items()))}")


if __name__ == "__main__":
    main()
