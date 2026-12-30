# Cache-aware routing pilot

December 27, 2026. The engine change, gate fitting and capacity forecast are independent. The two experiments are offline. Neither the base checkpoint nor the RL pipeline is modified.

## Enable exact eviction

Set `INK_CACHE_POLICY=blend32` on a streaming engine. Unset it to use ARC again. The model-open message reports slot count and history bytes when active. A fully resident model needs no eviction. `INK_CACHE_MB` is a cache budget, not total process memory.

- The engine retains the ARC machinery for prefill, free lists, resizing and fallback. On a full decode pool it samples 32 pool-local slots with replacement, ignoring loading and pinned slots. If all samples are excluded it falls back to the existing ARC selection.
- The score adds slow and fast access counts with half-lives of 32 and 2 full tokens. The fast weight is 16 up to 867 slots and 4 above. History costs 81,944 bytes per enabled model, keyed by physical expert. Early speculative reads do not count as demand. Normal and GPU-reported hits update history. A tick is a streamed visit, so batched passes, pinned layers and prefill are approximations of the serial replay.
- The policy changes residency only. Leave optional routing changes such as tail skipping disabled to test exact behavior. The 32-position streaming comparison on IQ2_M with 580 slots returned byte-identical full logit dumps. The C++ unit check covers decay, slot thresholds, pool offsets, exclusions and fallback.

## Predicting when more memory helps

Use a shadow cache of expert IDs at 867 slots. It estimates how much pressure the small cache would experience even while the live cache is larger. The offline replay uses the production blend scorer but uses scalar accesses without GPU pins or batched prefill. It starts empty, grows on demand without preloading, and keeps high-score entries on shrink. Additional reads for newly filled slots are counted. Copying weights, remapping Metal buffers, maintaining a shadow index and OS memory pressure are not timed. This is a traffic study.

We calibrated on the 32 development sessions from [the prediction study](ROUTE_PREDICTION.md), then used its 123 held-out sessions. Each has 4,096 tokens. All tokens count. The previous block's small-cache miss rate correlates 0.54 with the next 128-token block's savings from an extra 332 slots. High benefit means savings above the development 75th percentile. The two-level predictor expands above the development 75th percentile of misses and contracts below the 55th. It catches 64% of high-benefit windows with 54% precision against a 25% base rate.

| Policy | Average slots | MB/token | Same mean fixed MB/token |
|---|---:|---:|---:|
| Small | 867 | 104.54 | 104.54 |
| Two levels, 32 tokens | 968 | 90.59 | 89.50 |
| Two levels, 64 tokens | 966 | 90.74 | 89.76 |
| Two levels, 128 tokens | 966 | 90.82 | 89.76 |
| Gradual, 128 tokens | 947 | 92.13 | 92.35 |
| Large | 1,199 | 63.35 | 63.35 |

For the gradual follow-up, start at 867 slots and target 966 plus six slots per excess miss/token relative to the development mean. Move halfway, bounded to 867–1,199, ignoring changes below 16 slots. The 95th percentile fell from 113.74 to 107.95 MB/token at similar average capacity. The average saving is small. The gradual policy resized about 12 times per session and was explored after seeing the two-level results. Validate it on fresh sessions before relying on that difference. Fixed-size comparisons match the aggregate mean, so coding and chat may receive different shares. Keep production resizing under explicit memory-pressure control.

## Separate gate adapter

Fit only a 52-parameter routing head (48 visit offsets, two rank offsets and two normalized router weight features). No experts are removed. Only cold ranks 7 and 8 can be suppressed. Retained weights are renormalized. Full top-8 remains available by bypassing the adapter.

Twenty development sessions provide 256 evenly spaced positions each. For each candidate, measure squared relative change to the local MoE output if that expert is omitted. The gate optimizes expected single-drop error plus 0.02 per retained cold candidate, using 1,000 Adam steps and L2 regularization. The threshold is the median training score. This approximation ignores interactions between simultaneous drops. The 123,322 cold examples include both prompt and reply positions. The output is a standalone NumPy checkpoint, not an engine LoRA.

Evaluate on four sessions each from coding, Trace Commons and WildChat. Use prefixes of 1,024–4,096 tokens, stopping at the first 1,024-token boundary with at least 64 assistant targets. Evaluate up to 128 evenly spaced assistant predictions per session. Compare to frozen top-8 on the same tokens. Cold flags come from the original top-8 stream at 867 slots. They stay fixed for comparability as hidden states and chosen experts diverge. Skip counts cover all positions and are opportunities, not measured SSD savings. This does not test task success.

| Policy | Cold tail candidates skipped | Top-1 agreement | Mean KL from teacher, nats |
|---|---:|---:|---:|
| Skip cold rank 8 | 52.84% | 1,425/1,488 (95.77%) | 0.03668 |
| Learned gate | 51.41% | 1,420/1,488 (95.43%) | 0.05030 |
| Skip both cold ranks | 100% | 1,404/1,488 (94.35%) | 0.05237 |

The learned gate reduced the training proxy from 0.01402 to 0.00551 per candidate but beat the rank-eight heuristic on held-out KL in only 4 of 12 sessions. Keep the checkpoint offline. A next experiment should optimize final teacher logits or downstream loss directly, retaining the rank-eight comparison at matched cost. These test sessions were also used in the earlier sensitivity screen. A future selection decision needs fresh sessions.

## Native check and caveat

The longer fixed-input test compared all 128 full-vocabulary logit rows and a repeated ARC control. All three dumps matched byte for byte. With `INK_SYNC_PREFILL=1`, both policies also generated identical 128-token continuations twice from a 350-token README prompt. ARC reported 9,813.7 MB of reads and 70.7% hits, versus 9,497.3 MB and 71.6% for blend32. The host pinned 12 layers and used about 6.2 GiB overall. This single-prompt measurement does not establish Neo speed.

Default asynchronous prefill produced differing continuations, including between two ARC runs. Turning off speculative streaming and hit overlap, or disabling the shortlist, did not restore agreement. The root cause is unresolved. Use synchronous prefill for controlled comparisons. Engine defaults are unchanged.

## Reproduce

Use the local oMLX environment and the long-session corpus from the prior study. Keep these artifacts in their own directory. Use a fresh output directory if the model, inputs or sampling change.

```sh
py=/opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11
d=eval_runs/cache_adapter
mkdir -p "$d"
swift build -c release
c++ -std=c++17 -O2 tools/cache_study/test_blend.cpp -o /tmp/test-ink-blend
/tmp/test-ink-blend
c++ -std=c++17 -O3 tools/cache_study/budget.cpp -o /tmp/ink-budget
"$py" tools/cache_study/forecast.py eval_runs/routes_public/long "$d/smooth" /tmp/ink-budget
"$py" tools/cache_study/adapter.py collect
"$py" tools/cache_study/adapter.py train
"$py" tools/cache_study/adapter.py evaluate > "$d/quality.csv"
"$py" tools/cache_study/report.py "$d/quality.csv"
INK_SYNC_PREFILL=1 "$py" tools/cache_study/native_check.py "$d/native"
```

For other window lengths compile budget.cpp with `-DINK_WINDOW=64` or `-DINK_WINDOW=32` and supply that number as the fourth forecast.py argument. Reported storage amounts project the prior study's TQ1_5 slot sizes. The native check uses the unpruned IQ2_M model and its own slot size.
