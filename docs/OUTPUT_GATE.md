# Distilling expert selection from final token distributions

This is an offline follow-up to [the local-error pilot](CACHE_ADAPTER.md). It fits a small gate separately from the RL work. No changes to Inkling weights or engine defaults.

## Decision

Keep rank eight as the offline reference. At equal estimated reads the fitted gate had 16.6% higher KL. The paired 95% bootstrap interval for relative change spans a 3.4% improvement to a 67.7% deterioration. Top-1 agreement increased by 0.18 percentage points (interval −0.19 to +0.58). Neither establishes a win.

| Policy | Simulated MB/token | Mean KL, nats | Teacher top-1 agreement |
|---|---:|---:|---:|
| Rank eight | 85.580 | 0.021218 | 97.213% |
| Learned, same scheduled drops | 84.696 | 0.025340 | 97.342% |
| Learned, 80% of drops | 86.414 | 0.024188 | 97.445% |
| Learned, 120% of drops | 83.015 | 0.024915 | 97.497% |
| Learned, matched expected reads | 85.580 | 0.024747 | 97.395% |

The aggregate matched estimate gives 51.43% weight to the 80% quota and the remainder to nominal. Both policies then average 1,734,244 reads in expectation over 32,768 tokens. Quality uses 3,875 assistant targets. Independently matching each domain gives coding KL 0.038784 versus 0.042659 and chat KL 0.005547 versus 0.009629 (reference first). At the nominal quota the gate won KL on 10/32 sessions.

A priority for follow-up is to recompute cold flags online. In the reference replay 33.7% of planned drops would have been resident after earlier decisions. That number is 31.2% for the nominal learned gate. These results compare scheduled masks and should not be taken as a test of a live cache-aware router.

## Design

- Freeze the split before fitting. Ten 512-token coding prefixes from the original development pool fit the gate. Five other development sessions select hyperparameters. Test on 16 new coding sessions from 16 repositories outside the earlier 155-session replay and 16 new WildChat sessions. Each test prefix is 1,024 tokens. Reject earlier long-session IDs and repeated 128-token prefixes, including prefixes reconstructed from the initial 96 short examples. Require at least 64 assistant targets. These are convenience samples, not a population survey.
- For each fit session, run the full top-8 teacher and eight ablations. Each ablation suppresses the cold seventh and eighth ranks in one group of six consecutive visits. Renormalize surviving weights. Measure teacher-to-student KL over the full next-token vocabulary at up to 128 evenly spaced assistant targets. Mask zero-probability teacher entries. Divide by the number of drops per token and fit a relative log cost per group using the median session-centered log sensitivity. This is a black-box fit from final outputs. There is no backpropagation through quantized kernels.
- Given the teacher's 867-slot blend32 cold flags, each token has a budget equal to its cold rank-eight count. Select the cheapest cold candidates across ranks seven and eight. Cost is group log sensitivity plus a coefficient times log normalized router weight plus a surcharge on rank seven. Choose the coefficient and surcharge by minimum validation KL over six settings. The winner used zero weight coefficient and a rank-seven surcharge of one. The fitted group log costs in visit order were −0.238, 0.465, 0.503, 0.184, 0.167, −0.034, −0.130 and −0.906. Validation KL was 0.02035 versus 0.01881 for rank eight.
- Hold the gate fixed on test. Rerun the complete model with each mask, recording its own expert IDs. Independently replay each resulting stream through an empty 867-slot blend32 cache. Dropped ranks never trigger reads or update residency. Report all positions' traffic and assistant-only quality. Count one 1.617 MB expert per read as in the original simulator. This is a proxy for the TQ1_5 footprint applied to the MLX teacher, not hardware throughput.
- The primary comparison fixes the number of planned cold skips exactly per token. Actual replay reads can differ because routes and cache contents change. Also run the learned gate at 80% and 120% of that skip count, rounded per token. To match aggregate expected reads, mix the nominal policy with the bracketing policy using only their read counts. This estimates a randomized policy operating at the reference mean budget, not a single exact-read execution. Bootstrap 5,000 paired sessions, rematching the budget inside each resample. A positive KL reduction favors the learned gate.
- This is an offline quality screen. Both policies receive teacher-derived masks. The allocator sees all visits of one token. On the student's own route stream, some marked drops would already be hits. The comparison cannot establish the behavior of a live detector with dynamically recalculated cold flags. It also cannot establish task pass rates.

## Reproduce

Use the oMLX environment from the previous studies. Inputs are the same local Parquet files and long-session split. The run directory contains token IDs, so keep it private. The selection checkpoint contains only the costs and coefficients.

```sh
py=/opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11
c++ -std=c++17 -O3 tools/cache_study/budget.cpp -o /tmp/output-budget
"$py" tools/cache_study/test_output_gate.py
"$py" tools/cache_study/fresh.py
"$py" tools/cache_study/output_gate.py
"$py" tools/cache_study/match_output.py validation
"$py" tools/cache_study/match_output.py test
"$py" tools/cache_study/output_report.py
```
