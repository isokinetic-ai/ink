# Adaptive expert reads

## Native engine

Set `INK_CACHE_POLICY=blend32 INK_TAIL_SKIP=adaptive` before starting the process. Blend32 selects eviction victims. The independent adaptive switch can change outputs by skipping cold experts. Leave it unset for exact routing. Neither setting changes the configured cache size. Set `INK_GATE_LOG=1` for per-session counters at teardown.

For each streamed top-eight decode visit, the gate keeps resident experts and the first six ranks. It multiplies normalized weights by eight and adds 0.12 to rank seven. A cold tail expert below 0.64 + 0.06 × debt is skipped. The kernel renormalizes the survivors and adds the cold rank-eight indicator minus actual skips to debt, clamped to ±10. Reset clears debt and counters. Verification rows share pre-dispatch residency and accrue debt in row order, including rejected work. Skipped calls need not equal physical reads saved. Pinned layers, prompt prefill and other top-k settings bypass this policy.

The native check uses a repeated prompt, synchronous prefill and 128 generated tokens. Both adaptive runs produced identical tokens and skipped 124 calls against 122 cold rank-eight visits. The engine reported 2,049.9 MB read versus 2,125.8 MB with Blend32 alone. This is a smoke test on a partially pinned model, not a Neo footprint or speed estimate.

## Learned budget experiment

The [neural scorer](NEURAL_GATE.md) stays frozen. A 28-parameter tanh network uses the preceding student distribution's entropy, maximum probability, deviation from moving average entropy, recent reads and cache capacity. Its output adjusts the next token's cold-skip quota by up to ±75%. Accumulated shifts feed back at 5% per token to discourage sustained overspend. A lower quota allows more tail experts to run. This varies reads within a fixed memory allocation. It cannot add layers or expand the cache.

Twelve paired evolution-strategy updates use ten development sessions across all three capacities. Every third checkpoint competes on five validation sessions using final-distribution KL with a penalty for extra reads. The test uses 12 coding and 12 chat sessions unseen in previous runs. Coding repositories are distinct and excluded from fitting and validation, but some appeared in earlier tests. Each policy has independent KV and expert caches. Each window has 128 warm-up and 384 measured tokens. KL and top-choice agreement use assistant targets only. Traffic counts all measured tokens.

For each capacity we match the fixed neural scorer's aggregate reads by interpolating whole-policy results between a nominal quota and 0.65 or 1.35. This estimates an expected operating point. It does not enforce identical reads per session. Paired bootstrap samples retain all capacities for each session and preserve the workload mix. Teacher-forced MLX replay measures distribution fidelity, not task success or native latency.

## Reproduction

Run from the repository root with the previous study artifacts and MLX environment available.

```sh
swift build -c release
python3 tools/cache_study/check_adaptive.py
c++ -std=c++17 -O3 -dynamiclib tools/cache_study/live.cpp -o /tmp/ink-depth.dylib
python3 tools/cache_study/test_depth.py
python3 tools/cache_study/neural_data.py --depth
python3 tools/cache_study/depth.py
python3 tools/cache_study/eval_depth.py
```

## Held-out results

Step 3 was best among learned checkpoints. All four scored worse than fixed neural on validation. On 6,905 held-out assistant targets per capacity, lower KL is better. Footprint labels use the prior simulator estimates.

| Estimated GiB | Matched MB/token | Current adaptive KL | Fixed neural KL | Learned quota KL |
|---|---:|---:|---:|---:|
| 1.5 | 125.08 | 0.008240 | 0.009217 | 0.008736 |
| 2 | 74.03 | 0.007372 | 0.007106 | 0.008123 |
| 2.5 | 44.69 | 0.006663 | 0.007033 | 0.006618 |
| Pooled | 81.27 | 0.007425 | 0.007786 | 0.007826 |

The learned quota relaxed by more than 5% on 14.54% of measured token-capacity pairs (+0.67 reads versus fixed neural) and tightened by more than 5% on 11.30% (−0.48 reads). These are conditional comparisons across diverging caches. Pooled KL gain was −0.51% versus fixed neural (paired 95% interval −13.33% to +11.36%) and −5.40% versus current adaptive (−14.95% to +5.09%). Teacher top-choice agreement was 97.18%, versus 97.34% fixed neural and 97.33% current adaptive. Keep the learned controller offline. A useful next test would directly label the benefit per extra read by branching from identical cache and KV state.
