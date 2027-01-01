# Full router tuning and mixed expert precision

This isolated study uses the unpruned 24-layer model with 128 experts per layer. It does not touch the RL workflow, production model or runtime defaults. The base experts differ from the previous MLX-only adapter study, so compare policies within this run.

## Precision and profiling

Decode all TQ1_5 expert projections from the Full TQ15 k6 GGUF. Only the expert weights come from that file. The surrounding MLX model still uses its original top-eight routing, dense weights and attention. For each physical expert, also quantize the original MLX source projections with the repository's TQ1_25 trellis simulator. The two banks use 26 and 22 bytes per 128 weights including scales, respectively. Both banks are reconstructed into 8-bit affine MLX carriers for efficient evaluation. The packed byte counts are simulated. No mixed-format GGUF or native throughput measurement is implied.

Use 42 development sessions from the older output study (10 fit, 16 coding and 16 chat) with 512 tokens each. Earlier test data used for fitting here is excluded from this experiment's new test. Evaluate all eight expert outputs at each of 48 visits on a shared hidden input under unrestricted TQ1_5 routing. Score each expert by its squared output change times squared normalized router weight, divided by summed weighted expert energy at that visit. This is a local sensitivity proxy that ignores cancellation between experts. All 3,072 experts were observed across 8,257,536 activations.

Rank by accumulated distortion with a 32-observation global-mean prior divided by mean normalized miss share over the three budgets. Miss counts exclude the first 64 tokens of each trace. The first 96, 384 and 768 experts account for 0.20%, 1.76% and 5.12% of measured local distortion, and 2.65%, 13.99% and 29.88% of simulated training reads at 867 slots.

## Full router training

Each physical layer has an independent trainable 128 × 2,304 weight update with no rank restriction, a 128-element bias update and two per-expert residency coefficients (intercept and slope in normalized capacity). Repeated layers share their matrix across visits. The saved file includes full updated weights and biases and the residuals. Of 7,077,888 matrix entries, 7,077,824 changed at float32 precision. The full update Frobenius norm was 0.296% of the original norm.

Train on recorded hidden states and pre-admission cache masks from replay of the original routes. Sample capacities uniformly. Each layer uses 384 Adam steps of 512 examples, or 4,718,592 sampled layer visits over all layers. Use a sigmoid approximation around the eighth/ninth decision boundary with temperature 0.012, renormalized to the reference soft membership sum. Minimize sensitivity-weighted membership change and logit drift plus expected cold bytes using the 384-expert allocation. This trains core routers directly with a local surrogate. There is no end-to-end backpropagation through later layers or evolving cache states. Final evaluation uses hard top-eight decisions and independent closed-loop states.

## Validation and held-out design

Five separate coding sessions supply 192-token validation windows with 48 warm-up tokens. Test half and full parameter changes crossed with 96, 384 and 768 compressed experts. Minimize the average over budgets of positive fractional KL regression, ten times positive agreement loss and twice fractional byte change. All six settings lost to the unchanged baseline on validation. The best combined setting used half strength and 96 experts. At 2 GiB this saved 3.21% with 8.67% higher KL. Full strength with 768 saved 11.27% with 140.91% higher KL. Lock the best combined setting for all comparisons.

Test on 12 coding and 12 chat sessions screened against previous session IDs and prefixes. Coding repositories are distinct and excluded from fitting. Each policy starts cold with its own KV, routing, debt, eviction and byte-capacity state. The unchanged adaptive gate remains active for all students. The teacher uses unrestricted top-eight TQ1_5. Matching this teacher measures distribution fidelity and can penalize any precision change, even a benign one. No task-success claims follow from KL alone.

Capacities of 534, 867 and 1,199 regular experts represent the previous approximate 1.5, 2 and 2.5 GiB budgets. A regular expert costs 13 units, a compact one 11, each unit 124,416 bytes. The cache can use all freed space without fragmentation. The byte totals exclude alignment, metadata, hardware reads and non-expert traffic. A C++ replay check verifies uniform-cache parity and variable-size admission invariants. Ignore 128 warm-up inputs per session and count bytes over 384 more. Score assistant targets only. Resample paired sessions within each domain 5,000 times. The strict quality screen requires no increase in mean KL and no reduction in teacher top-choice agreement. This is not a statistical equivalence test.

## Reproduction

Use the prior study inputs, local oMLX Python and the full GGUF. Intermediate weights and inputs are local to the ignored run directory. The study uses approximately 65 GB of cached intermediates and requires a large unified-memory host.

```sh
mkdir -p eval_runs/core_router
c++ -O3 -std=c++17 -dynamiclib tools/cache_study/core_cache.cpp -o /tmp/ink-core.dylib
c++ -O2 -std=c++17 tools/cache_study/test_core_cache.cpp -o /tmp/test-core && /tmp/test-core
python3 tools/cache_study/neural_data.py --core
python3 tools/cache_study/core_weights.py
python3 tools/cache_study/core_profile.py
python3 tools/cache_study/core_train.py
python3 tools/cache_study/core_eval.py
python3 tools/cache_study/core_report.py
```

## Results

The 24 fresh sessions yielded 6,440 assistant targets and 9,216 measured inputs per budget. Savings compare expert bytes against uniform TQ1_5 with the current adaptive gate. Agreement is the change in percentage points versus that baseline. Positive KL change is worse.

| Estimated GiB | Router savings | Mixed savings | Combined savings (95% interval) | Combined KL change (95% interval) | Agreement change |
|---|---:|---:|---:|---:|---:|
| 1.5 | 2.18% | 0.49% | 2.55% (2.30–2.80) | +10.74% (+1.07 to +27.74) | −0.171 |
| 2 | 3.09% | 0.53% | 3.58% (3.26–3.92) | +2.84% (−22.73 to +25.46) | −0.109 |
| 2.5 | 3.38% | 0.97% | 4.44% (4.12–4.81) | +61.54% (+19.68 to +118.91) | −0.528 |

At 2 GiB the baseline, router, mixed and combined policies used 70.595, 68.414, 70.218 and 68.070 MB/token. Router alone lowered KL from 0.005202 to 0.005011 and lost two net top-choice matches. Combined KL was 0.005350 with seven fewer matches. Coding KL rose 13.55% while chat KL fell 3.08%. Combined byte savings were 3.47% and 3.70% respectively. The combined policy avoided 3.17% of reads. Counting warm-up bytes yielded 3.50% savings.

Keeping precision changes and learned residency terms but disabling the matrix and bias updates saved 3.34% at 2 GiB. Keeping precision and matrix/bias changes without the residency terms saved 0.94%. The main effect came from the learned residency terms. At 2.5 GiB KL rose from 0.003090 to 0.004992. Removing any one session still left a 27.24–65.78% increase. No combined policy cleared both quality criteria. Keep these weights experimental.
