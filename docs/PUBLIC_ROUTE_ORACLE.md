# Unpruned Inkling cache study, 2026-12-27

Public inputs are local only in eval_runs/routes_public. Keep the directory private. It may contain personal data or secrets. No tools from the transcripts are run. SHA256SUMS identifies the exact downloaded shards.

| File | Source | Included |
|---|---|---|
| coding.parquet | [SWE-chat public snapshot](https://huggingface.co/datasets/cfahlgren1/SWE-chat/resolve/main/conversations.parquet) | 2,692,480 rows, 5,825 distinct session IDs, 198 repo IDs |
| chat.parquet | [WildChat-1M shard 0](https://huggingface.co/datasets/allenai/WildChat-1M/resolve/main/data/train-00000-of-00014.parquet) | 59,855 records |
| commons.parquet | [Trace Commons](https://huggingface.co/datasets/trace-commons/agent-traces/resolve/main/data/train-00000-of-00001.parquet) | 30 sessions reserved for later |

## Reproduction

Use the oMLX Python environment with PyArrow, the local Inkling-2-Mini-oQ4e-mtp model and Metal. Start in the repo root with a fresh directory containing the input shards.

```sh
d=eval_runs/routes_public
/opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11 tools/public_routes.py "$d" 48 1024
c++ -O3 -std=c++17 tools/route_oracle.cpp -o /tmp/ink-route-oracle
(cd "$d" && /tmp/ink-route-oracle coding-*.bin >coding.csv && /tmp/ink-route-oracle chat-*.bin >chat.csv)
python3 tools/route_summary.py "$d/coding.csv" "$d/chat.csv"
```

Sample 48 unique prefixes per workload, at least 128 assistant tokens each. Coding sessions are sampled in shuffled repository order, then shuffled within repositories. Keep up to 32 messages per session, keyed by turn number. Chat uses shuffled batches from the start of one shard. These are convenience samples. The serialization approximates message roles and tool calls, omits schemas and caps message characters. No autonomous Inkling generation or training. Binary records contain a model-role byte and 48 visits × 8 ranked expert IDs. Each session starts empty. The loop reuses the same 12 layers three times.

The simulator processes all tokens sequentially, including prompts. Belady evicts the resident expert whose next use is farthest away, with mandatory admission. It minimizes total misses for this stream, not the assistant subset separately. Real batched prefill, simultaneous dispatch, context growth and OS page caching can change traffic. LRU is a baseline, not the production engine. Full capacity still pays compulsory loads.

Translate slots to a plain-decode budget using [the old Neo breakdown](NEO_2GB_PLAN.md) of 711 MiB fixed (63 + 138 + 440 + 70) and the existing simulator's TQ1_5 estimate of 1.617 decimal MB per expert. No drafter. This projects MLX top-8 routes onto that storage format. It does not measure a TQ checkpoint's routes or physical memory. Every additional 100 MiB outside the cache costs about 65 slots at fixed total memory.

## Results

98,304 tokens, including 51,885 assistant tokens. Traffic in decimal MB per token. Combined means are token-weighted. P90 is across session means. The first two traffic columns cover all tokens, the rest only assistant tokens.

| GiB | Slots | All LRU | All optimal | LRU | Optimal | Optimal p90 | Coding optimal | Chat optimal |
|---|---|---|---|---|---|---|---|---|
| 1.5 | 534 | 175.04 | 90.38 | 170.11 | 87.01 | 99.88 | 92.05 | 85.21 |
| 2.0 | 867 | 110.73 | 51.08 | 105.97 | 47.67 | 58.01 | 51.91 | 46.16 |
| 2.5 | 1199 | 70.34 | 29.85 | 65.72 | 26.76 | 35.62 | 30.49 | 25.43 |
| 3.0 | 1531 | 42.03 | 17.66 | 38.19 | 14.73 | 21.60 | 17.90 | 13.61 |
| 3.5 | 1863 | 23.75 | 10.70 | 20.53 | 7.92 | 13.53 | 10.59 | 6.97 |
| 4.0 | 2195 | 13.04 | 6.90 | 10.08 | 4.30 | 9.32 | 6.47 | 3.52 |
| 4.5 | 2527 | 7.07 | 5.12 | 4.41 | 2.72 | 8.04 | 4.71 | 2.01 |
| 5.0 | 2859 | 4.75 | 4.64 | 2.42 | 2.33 | 7.71 | 4.15 | 1.68 |
| 5.5 | 3072 | 4.63 | 4.63 | 2.33 | 2.33 | 7.71 | 4.14 | 1.68 |
| 6.0 | 3072 | 4.63 | 4.63 | 2.33 | 2.33 | 7.71 | 4.14 | 1.68 |

Start on-device comparisons at 2, 2.5 and 3 GiB. At 2 GiB, 15 tokens/s would require about 1.59 GB/s with LRU versus 0.72 GB/s for oracle assistant reads, before other I/O. Compare to the [historical Neo raw bandwidth](PERFORMANCE.md) of 1.52–1.84 GB/s. Measure sustained speed, stalls and actual footprint on long native sessions before selecting a floor.
