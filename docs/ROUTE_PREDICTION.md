# Predicting expert reuse on longer public sessions

December 27, 2026. This study extends [the initial oracle sweep](PUBLIC_ROUTE_ORACLE.md). The comparison asks how much traffic can be saved by better eviction alone, and how much additional traffic depends on the last two expert ranks.

## Held-out results

The holdout contains 123 sessions, 503,808 total tokens and 181,865 assistant tokens. Combined estimates weight tokens, so chat has more influence than its session count suggests. Each row below shows estimated decimal MB per assistant token.

| GiB | lru | arc | blend8 | blend32 | context | learn32 | trees | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5 | 182.65 | 180.21 | 168.72 | 166.32 | 163.25 | 166.61 | 162.10 | 92.59 |
| 2 | 113.16 | 111.62 | 103.11 | 99.69 | 98.83 | 99.47 | 97.73 | 51.10 |
| 2.5 | 70.64 | 69.59 | 63.69 | 60.91 | 60.56 | 60.17 | 60.59 | 28.83 |
| 3 | 41.63 | 41.55 | 38.45 | 36.12 | 35.99 | 35.65 | 36.89 | 15.80 |
| 3.5 | 22.33 | 22.27 | 21.68 | 19.94 | 19.88 | 19.70 | 20.98 | 8.11 |

### Cost and transfer at 2 GiB

| Policy | KiB | µs/token | All gap % | Assistant gap % | Assistant 95% interval | Sessions beating LRU |
| --- | --- | --- | --- | --- | --- | --- |
| arc | 36.0 | 2.0 | 3.7 | 2.5 | 2.0–2.9% | 93 |
| blend8 | 104.0 | 2.0 | 18.4 | 16.2 | 15.5–16.9% | 123 |
| blend32 | 104.0 | 4.4 | 24.1 | 21.7 | 20.9–22.6% | 123 |
| context | 308.0 | 6.4 | 25.4 | 23.1 | 22.3–23.9% | 123 |
| learn32 | 172.0 | 5.5 | 27.2 | 22.1 | 20.1–24.0% | 118 |
| trees | 131.7 | 182.2 | 29.4 | 24.9 | 23.2–26.6% | 119 |

Assistant gap recovered by workload, in percent. The context predictor looks at the first six visits of this token. It requires no future token IDs or draft model.

| Workload | Sessions | Assistant tokens | blend8 | blend32 | context | learn32 | trees |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coding | 64 | 66948 | 14.2 | 19.6 | 21.0 | 15.6 | 19.9 |
| commons | 11 | 6854 | 12.0 | 16.4 | 18.0 | 11.4 | 14.2 |
| chat | 48 | 108063 | 17.6 | 23.3 | 24.7 | 26.5 | 28.4 |

### Changing expert selection

Cold7 skips only an absent eighth expert. Cold6 skips absent seventh and eighth experts. The count of skipped calls is per assistant token across 384 references. These cases use blend32. Their savings cannot be attributed to eviction alone.

| GiB | Exact MB/token | Cold7 MB/token | Cold6 MB/token | Cold6 skipped | Cold6 extra reduction |
| --- | --- | --- | --- | --- | --- |
| 1.5 | 166.32 | 137.70 | 111.49 | 36.7 | 33.0% |
| 2 | 99.69 | 82.28 | 66.36 | 24.0 | 33.4% |
| 2.5 | 60.91 | 49.71 | 39.62 | 15.6 | 35.0% |
| 3 | 36.12 | 29.09 | 22.82 | 10.0 | 36.8% |
| 3.5 | 19.94 | 15.84 | 12.25 | 6.0 | 38.6% |

### Quality screen

On the first four held-out sessions per source, compare up to 128 evenly spaced next-token predictions targeting assistant positions per session. Use the shortest prefix in 1,024-token increments that contains at least 64 such targets. The reference is full top-8. For cold6, freeze the skip decisions from the 2 GiB replay, mask the corresponding ranks on each new forward pass and renormalize. The fixed rank mask does not follow changing cache state as hidden activations diverge.

| Policy | Same top prediction | Mean KL from top-8, nats |
|---|---|---|
| Cold6 | 1,427 / 1,488 (95.9%) | 0.0400 |
| Always top-6 | 1,377 / 1,488 (92.5%) | 0.0827 |

This measures sensitivity, not task success. Zero-probability reference entries contribute zero to KL. The two runs agreed on every session's top-1 counts. A learned router could be trained to retain the full distribution while penalizing actual cold reads. Use a fresh task holdout for that experiment.

### Decision

For an engine trial, start with blend32 at 2.5 GiB and compare with context at 2 GiB. At 2 GiB context beat LRU on every session, yet trees needed about 29 times its CPU time to save only another 1.1 MB per assistant token overall. At 2.5 GiB the learned table gives the best aggregate result by a small margin. At 2 GiB cold6 still reads more than exact blend32 at 2.5 GiB. Validate live task success and latency before accepting the quality tradeoff.

## Experimental design

Each trace is a cold-start 4,096-token prefix with at least 256 assistant tokens. The unpruned oQ4e Inkling model supplied 48 visits × 8 experts per token. A miss costs an estimated 1.617 MB of TQ1_5 storage. The plain-decode budget assumes 711 MiB elsewhere, no drafter. Varying this assumption shifts the horizontal axis. All policies see identical routes and slot counts. Predictor state is reported separately and is less than one expert slot.

- Coding sessions are split by repository before selection. The first 20 development sessions fit the reuse table and the trees. The next 12 compare hyperparameters at 2 and 3 GiB. Together these cover 31 repositories. No held-out labels train either model. There is no fine-tuning of Inkling.
- Test coding uses another 59 repositories. WildChat and Trace Commons are entirely outside fitting and tuning. Only the first qualifying sessions are used after deterministic selection. The summary rejects duplicate session IDs, duplicate 1,024-token prefixes and development repository overlap. Some sessions may overlap the earlier descriptive oracle study. Public sources may have related users or projects.
- Each message is capped at 16,000 characters. Coding uses up to 96 turns keyed by turn number. The replay approximates role and tool formatting and omits tool schemas. Trace Commons uses content or falls back to serialized calls. Original text stays local. These are recorded responses by other models, teacher-forced through Inkling.
- Both prompt and assistant positions update the cache. Each access is processed in rank order, with mandatory admission. Online policies use only seen ranks and routes. Belady knows future accesses. It minimizes total misses, so the assistant-only oracle is the assistant portion of that schedule. The gap fraction is (LRU misses − policy misses) / (LRU misses − oracle misses), aggregated before division. The 95% intervals resample paired sessions 2,000 times. They do not account for correlation between different sessions on one project.
- The all-token stream is serial. Real batched prefill, active-slot pins, concurrent reads, prefetch, pool geometry and GPU stalls are absent. ARC reproduces the single-pool decode list and ghost rules from the engine, without its scan-aware prefill. No result is measured Neo throughput.

## Candidates

| Label | Decision on a full-cache miss |
|---|---|
| lru, arc | Evict the least recent key, or use the adaptive probation and protected lists. |
| blend8, blend32 | Sample 8 or 32 residents with replacement. Evict the lowest sum of exponentially decayed counts with half-lives 32 and 2 tokens. The short count gets weight 16 at ≤2 GiB and 4 above that. History survives eviction. |
| context | Extend blend32 with the three most similar prior tokens in a 256-entry ring, matched by overlap in the first six visits. Protect experts from their remaining visits. The current suffix is unavailable at lookup. |
| learn32 | Sample 32 keys and estimate reuse within eight tokens from a 52 KiB table conditioned on age, frequency, previous rank group and loop membership. |
| trees | Sample 24 keys. Score each with 24 depth-four boosted trees trained on discounted next-use distance, using online counts, layer timing, rank and recency. |
| cold7, cold6 | Apply blend32 and bypass misses below the indicated rank cutoff. Hits still execute. The recorded route stream stays fixed, so this only estimates I/O potential. |
| oracle | Evict the resident whose next use is farthest away. |

Timing is median host CPU replay wall time per token across sessions, with other work running. It includes simulator bookkeeping and excludes file reads, future-index construction and model inference. KiB covers the predictor's arrays and resident index, excluding shared trace buffers. The forest parser expects a trusted local fit. The tree model omits the constant intercept because only ordering matters.

## Reproduce

Start from the three Parquet files listed in the [input manifest](PUBLIC_ROUTE_ORACLE.md). Use the oMLX Python with MLX, PyArrow and scikit-learn. Capture on a Metal-capable Mac. Run in a fresh output directory if changing sampling.

```sh
py=/opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11
root=$PWD
d=eval_runs/routes_public
"$py" tools/long_routes.py "$d" > "$d/long.log"
c++ -std=c++17 -O3 tools/route_predict.cpp -o /tmp/route_predict
python3 tools/test_route_predict.py
cd "$d/long"
/tmp/route_predict fit reuse.bin dev-0[01]?.bin
/tmp/route_predict examples - dev-0[01]?.bin > train.f32
OMP_NUM_THREADS=4 "$py" "$root/tools/fit_route_forest.py" train.f32 forest.txt
INK_FOREST=forest.txt /tmp/route_predict tune reuse.bin dev-02?.bin dev-03?.bin > dev.csv
"$py" "$root/tools/run_route_holdout.py" /tmp/route_predict
"$py" "$root/tools/route_holdout_summary.py" holdout.csv > results.csv
"$py" "$root/tools/route_sensitivity.py" .. /tmp/route_predict > sensitivity.csv
```

The original run added ARC in a separate pass saved in with_arc.csv. A fresh build includes it directly. The local long directory contains the fitted models, route files, hashed split metadata and results. No runtime defaults changed.
