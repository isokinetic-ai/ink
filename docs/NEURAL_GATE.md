# Neural expert gate at matched I/O

This offline comparison uses the [closed-loop harness](CLOSED_GATE.md). It keeps the base Inkling weights, production engine and RL work unchanged.

## Results

Keep the current adaptive gate as the reference for the next experiment. It achieved the lowest pooled KL at matched reads. The neural gate had the highest teacher top-choice agreement, but its advantage over the current gate was 0.075 percentage points with a paired 95% interval of −0.089 to +0.250. This does not justify replacing the current gate.

| Estimated footprint | Matched MB/token | Rank-eight KL | Current KL | Neural KL |
|---|---:|---:|---:|---:|
| 1.5 GiB | 128.85 | 0.022316 | 0.020039 | 0.019312 |
| 2 GiB | 76.61 | 0.016372 | 0.016942 | 0.017896 |
| 2.5 GiB | 45.83 | 0.020407 | 0.015066 | 0.015512 |
| Pooled | 83.76 | 0.019698 | 0.017349 | 0.017573 |

The raw policies averaged 83.76, 83.14 and 83.14 MB/token respectively. Mixing in lighter suppression to equalize reads used 9.7%, 10.5% and 8.6% for the current gate and 9.3%, 10.7% and 9.2% for the neural gate in ascending budget order. Counting warm-up reads as well did not change the ordering.

- The current gate lowered pooled KL by 11.93% versus rank eight (95% interval 0.99% to 18.86%). The neural gate lowered it by 10.79% (−2.88% to 17.68%). Against the current gate the neural change was 1.29% worse, with an interval spanning 10.00% better to 11.27% worse.
- The neural gate beat rank eight on 32 of 48 sessions and the current gate on 25. Pooled top-choice agreement was 97.009% for rank eight, 97.176% for current and 97.251% for neural.
- With separate workload matching, coding KL was 0.030410, 0.025024 and 0.026031 respectively. Chat KL was 0.012695, 0.012308 and 0.012092. Neither workload shows a decisive neural advantage over the current gate.
- A single session contributed 33.6% of the pooled rank-eight loss. Removing each session in turn and rematching gave a neural gain of 7.36% to 13.45% versus rank eight and −5.39% to +2.41% versus the current gate. At 2 GiB alone the neural gain versus rank eight ranged from −13.28% to +5.81%. The apparent 2 GiB reversal is sensitive to session choice. These intervals are exploratory across several comparisons.

All 1,008 session/capacity/policy rows passed read, hit and skip accounting checks. The first eight sessions ran together and the rest ran four at a time to reduce memory pressure. The original eight were verified byte for byte after resuming. The model, sample and policies were held fixed.

## Design

- **Policies.** Rank eight always skips an absent eighth expert. The current gate uses the locked 0.12 rank-seven bonus, 0.64 cutoff and zero visit penalty. The neural gate adds a learned correction to that same score. All retain every hit and the first six ranks. The two adaptive gates use the same live feedback rule and can keep all eight experts.
- **Network.** Ten inputs feed eight ReLU units and one linear output. The inputs describe normalized candidate weight, rank, leading weight, tail weight gap, visit sensitivity, slot budget, recent expert use, recency, recent miss pressure and whether the other tail rank is resident. Only absent tail candidates need a forward pass. The 97 float32 parameters occupy 388 bytes. The harness stores a copy per experimental row. A production implementation could share the weights.
- **Training.** The objective compares full-vocabulary teacher KL against the current gate using the log ratio of losses with 0.002 added to each. Additional reads above the current gate are penalized at each capacity. Three pairs of opposite parameter perturbations per step see identical sequences, so their measured loss differences update all parameters without differentiating through hard cache decisions. Training uses twelve steps, three examples per step from ten coding sessions, 96 tokens per window and 24 warm-up tokens. Each candidate runs at 534, 867 and 1,199 slots. The final checkpoint minimizes that objective on five separate 160-token validation windows, among steps 3, 6, 9 and 12.
- **Fresh test.** Exclude prior long-study, output-gate and closed-loop session IDs and coding repositories, and reject prefix matches with the original short sample. Take 24 coding sessions from distinct remaining repositories and 24 chat sessions. Choose the first qualifying window at a 32-token boundary containing at least 160 assistant targets after warm-up. The 512-token windows include 128 warm-up and 384 measured tokens. This yields 18,432 measured input tokens and 12,751 assistant targets per budget (5,041 coding and 7,710 chat). Traces are teacher-forced and deliberately rich in assistant responses.
- **Independent state.** Each policy and budget gets separate model state, expert history, sampler, pressure and controller. The harness uses actual student routes, with no load or history update for a skipped expert. Calls use MLX with resident weights. A miss is charged 1.617 MB from the TQ1_5 storage model. The three footprints use the earlier 711 MiB non-expert estimate. This measures quality and simulated reads, not Neo wall time or task pass rate.
- **Matching.** At each capacity each adaptive policy runs at nominal, 65% and 135% of its own cold rank-eight skip rate. Mix the nominal run with the bracketing branch based on observed read counts alone. This matches rank eight in expected aggregate reads, not per-token or per-session reads. The pooled comparison sums losses and target counts after matching at each capacity. Uncertainty uses 5,000 paired session bootstrap draws stratified by workload, retaining all budgets of a session and rematching inside each draw. Individual workload summaries match separately within their group.
- **Timing.** Benchmark the C++ cache decision loop on corresponding route IDs and normalized router weights at 256 sampled positions from each of 20 development traces. Samples are replayed consecutively with a cold reset between traces. Rotate policy order, discard the first round, report medians of nine rounds. The benchmark includes cache bookkeeping and eviction and excludes MLX, Python, storage and GPU time. It estimates host cost on this machine.

## Reproduction

Use the local public shards, development data and split manifests described in the previous studies. The neural and current models share the previously locked gate parameters. The split contains tokenized sessions that should stay private. Rebuild in a clean study directory for changed inputs.

```sh
py=/opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11
s=tools/cache_study
c++ -std=c++17 -O3 -dynamiclib "$s/live.cpp" -o /tmp/ink-neural.dylib
c++ -std=c++17 -O2 "$s/test_live.cpp" -o /tmp/test-live
c++ -std=c++17 -O2 "$s/test_neural.cpp" -o /tmp/test-neural
c++ -std=c++17 -O3 "$s/neural_bench.cpp" -o /tmp/neural-bench
/tmp/test-live
/tmp/test-neural
"$py" "$s/neural_data.py"
"$py" "$s/neural.py"
"$py" "$s/eval_neural.py"
"$py" "$s/neural_report.py"
"$py" "$s/neural_bench.py"
```

The local output directory is `eval_runs/neural_gate`. The validation objective relative to the existing gate was 0.0286, 0.1156, 0.0264 and 0.1666 at the four checkpoints. Step 9 was locked before test. A zero network reproduced the existing gate over 8,000 random visits. Other tests verify that a skipped expert stays absent, divergent policies have independent histories and resident hits always remain active.

| Estimated budget | Rank eight, µs/token | Current, µs/token | Neural, µs/token |
|---|---:|---:|---:|
| 1.5 GiB | 9.03 | 9.29 | 9.76 |
| 2 GiB | 6.43 | 6.62 | 6.99 |
| 2.5 GiB | 4.82 | 5.18 | 5.53 |
