# Closed-loop expert selection

This experiment follows [the frozen-mask study](OUTPUT_GATE.md). The target is final-vocabulary KL from the unmodified top-eight model at the same expected number of expert reads. The experiment is separate from capability RL. It changes no engine defaults or base weights.

## Results

Across 24 fresh sessions the locked gate reduced aggregate KL by 5.8% while reading 1.0% fewer bytes than rank eight. Matching expected traffic separately at each capacity gave a 9.1% reduction (95% paired interval from 3.3% worse to 20.4% better). It won 14 of 24 sessions under that mixture. Including the warm-up reads when matching budgets changed the estimated improvement to 9.3%.

| Estimated GiB | Rank-eight MB/token | Gate MB/token | Rank-eight KL | Gate KL | Equal-read gate KL | Relative KL reduction at equal reads |
|---|---:|---:|---:|---:|---:|---:|
| 1.5 | 125.19 | 124.08 | 0.013751 | 0.012845 | 0.012350 | 10.2% |
| 2.0 | 74.43 | 73.48 | 0.011199 | 0.010531 | 0.010127 | 9.6% |
| 2.5 | 44.02 | 43.61 | 0.009779 | 0.009339 | 0.009101 | 6.9% |

The lighter-suppression branch gets 11.73%, 15.61% and 11.34% of the matched mixture at increasing capacities. Pooled teacher top-choice agreement rose from 96.63% to 96.74% at equal expected reads. Independently matching each domain yielded 11.2% lower KL on coding and 5.3% lower on chat. Chat at 2.5 GiB was 2.1% worse. The estimates remain too uncertain for a production change. Validate on longer sessions and actual task outcomes before deployment.

## What is closed loop here?

The MLX harness advances one input token at a time. Each session, policy and capacity has an independent batch row, including KV and convolution state, expert residency, eviction history, random sampler and budget controller. At each of 48 visits, the model supplies the eight actual expert IDs and their normalized weights. The C++ controller checks the current row's cache before any admission. A skipped cold rank gets zero weight and no frequency update, read or cache entry. Remaining weights are renormalized. Later routing decisions therefore see the student's own changed hidden state. A loaded expert stays protected until that visit ends.

Each miss that is served loads one expert into a simulated cache using the engine's blend32 eviction scorer. The capacities of 534, 867 and 1,199 slots correspond to approximately 1.5, 2 and 2.5 GiB using the earlier TQ1_5 storage assumptions. Actual MLX weights remain resident, including the zero-weight branches. A read in this report is a simulated miss costing an estimated 1.617 MB. This exercise measures distributional quality and traffic, not hardware latency. All policies see the same recorded tokens, so generated replies do not branch.

## Fit and evaluation

- The baseline skips rank eight only if absent. The candidate can skip either or both cold ranks seven and eight. The first six and all hits always execute. Its score adds eight times normalized weight, a rank-seven retention bonus, and a scaled visit-group sensitivity from the earlier training-only ablations. A live threshold tracks the difference between the target number of skips (a multiple of that row's own cold rank-eight events) and actual skips. It changes by 0.06 per unit of outstanding debt, capped at ±10 units.
- Joint black-box training compares eight settings across all three capacities on ten development coding windows of 96 tokens. The first 24 warm each row. The objective averages log ratios of final KL with a 0.002 floor added to each loss and penalizes excess traffic above the baseline. Each session and budget has equal weight in fitting. The selected configuration is frozen before testing.
- The fresh split contains 12 coding repositories outside the prior long and output-gate evaluations and 12 chat sessions. Earlier session IDs and short-sample prefix matches are excluded. Windows start at a 32-token boundary and favor assistant-rich spans. Each row starts cold and processes 64 context tokens and 128 measured tokens. Report quality over the 2,870 assistant targets per budget and read counts over all 3,072 measured inputs per budget. Earlier context outside each window is omitted.
- At test time also run the gate at 65% and 135% of the nominal target skip rate. Mix the nominal and bracketing policy by observed read counts only to match the rank-eight mean separately at each capacity. This reports a randomized policy in expectation, not exact equality on individual sessions. Refit the mixture weights inside each of 5,000 paired session bootstrap draws. Pooled estimates keep all budgets of a session together. Positive relative KL reduction favors the gate.

## Checks and reproduction

The C++ tests exercise independent rows, repeated skips, promotion to a required rank, hits in the last rank, active-visit pinning and eviction, including a deliberately tiny eight-slot cache. GPU controls compare duplicate sessions and duplicate policies with different neighbors. The unsuppressed control must produce zero KL. Every measured row must account for exactly 384 decisions per token as a read, hit or skip.

From the repo root, use the existing local public shards, earlier splits and development tokens from the frozen-mask study. Use a fresh output directory when changing the experimental design. Input windows contain local token IDs and should stay private.

```sh
py=/opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11
c++ -O3 -std=c++17 -dynamiclib tools/cache_study/live.cpp -o /tmp/ink-live.dylib
c++ -O2 -std=c++17 tools/cache_study/test_live.cpp -o /tmp/test-live
/tmp/test-live
"$py" tools/cache_study/closed_data.py
"$py" tools/cache_study/check_live.py
"$py" tools/cache_study/train_live.py
"$py" tools/cache_study/eval_live.py
"$py" tools/cache_study/live_report.py
```

The local outputs are in `eval_runs/closed_gate`. The file `live_gate.json` contains the search settings, objective values and locked gate. The per-session counters and losses are in `test.csv`. The selected rank-seven bonus was 0.12, the sensitivity scale was zero and the initial cutoff was 0.64. With this setting, a cold seventh rank needs normalized weight at least 0.065 to be retained at zero debt, and a cold eighth rank needs 0.08. A hit is always retained.
