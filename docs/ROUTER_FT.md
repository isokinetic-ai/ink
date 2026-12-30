# Cache-aware router fine-tuning

This offline experiment saves only router adapter arrays. It uses no RL checkpoints or reward data and leaves production models, engine code and defaults unchanged.

## Method

The 144 parameters are tied across experts within each of the 24 physical layers. Each layer learns a scale on its original router weights, a resident-expert logit offset and a resident-expert ranking bias. Each coefficient has an intercept and a slope in (slots − 867) / 333. The resident vector is taken immediately before each visit. The rank-only bias affects top-eight membership, while the sigmoid logits also determine combination weights. The adapter is deliberately small and cannot independently change every expert's weight vector.

The adaptive cold-tail gate and its quota remain fixed. Each policy has its own Blend32 residency, KV state and controller debt. The reference is the same model with zero adapter. An unrestricted teacher supplies the final next-token distribution. With zero parameters the adapted implementation matched the original live harness on two development windows across all capacities. Duplicate rows agreed exactly.

Training uses paired positive and negative parameter perturbations through hard top-eight selection and actual simulated admissions. Six variants and a baseline run on three 96-token windows per update, with 24 warm-up tokens, cycling through ten real coding sessions. The objective averages a per-session log KL ratio with a 0.003 floor, four times fractional excess reads and six times absolute agreement loss across capacities. Four saved checkpoints from 16 updates competed on five separate 160-token validation windows. Update eight won. The initialization is a uniform 0.0015 resident ranking bonus. Initial, half and double strength are diagnostic controls. The locked result uses the full selected checkpoint.

Evaluation uses 12 new coding and 12 new chat sessions. The coding repositories were used in prior tests, but were excluded from training and validation. Session IDs and prefixes were checked against earlier evaluation manifests. Each 512-token window starts cold. We exclude 128 tokens of history and count all reads over the following 384 inputs, scoring final KL and top-choice agreement on assistant targets only. Resample sessions 5,000 times within workload, keeping policies and capacities paired. We require non-increasing KL and non-decreasing agreement at the point estimate. This is a strict screening rule, not proof of equivalence. These are simulated expert reads under teacher forcing, not SSD latency or end-task quality. Memory labels use the earlier 1.617 MB per expert estimate.

## Precision targeting

On 32 development traces, rank the 1,536 experts in the repeated layers by probability of returning on the next pass, smoothing with 100 observations at the global rate. Compare the highest 384 against 384 selected by read volume at each capacity. Evaluate on 112 other 4,096-token traces with exact top-eight Blend32 replay and 128 warm-up tokens. The recurrence group had a 69.64% repeat rate. Its share of all reads was lower than its 12.5% share of all experts.

| Estimated GiB | Recurrence group read share | Read-heavy loop group | Read-heavy across all layers |
|---|---:|---:|---:|
| 1.5 | 11.96% | 18.01% | 21.07% |
| 2 | 10.90% | 16.23% | 21.60% |
| 2.5 | 9.42% | 14.45% | 22.74% |

A 25% reduction in bytes for the read-heavy group across all layers would save 5.27%, 5.40% and 5.69% respectively at fixed routing and slot counts. This is arithmetic on observed traffic. No weights were requantized. Recurrence does not imply functional redundancy, and precision sensitivity remains unmeasured. These savings cannot be added directly to router results.

## Reproduction

Run from the project root with the prior cache study inputs and MLX environment.

```sh
mkdir -p eval_runs/router_ft
c++ -std=c++17 -O3 -dynamiclib tools/cache_study/router_ft.cpp -o /tmp/ink-router-ft.dylib
python3 tools/cache_study/neural_data.py --router
python3 tools/cache_study/router_ft.py
python3 tools/cache_study/eval_router_ft.py
python3 tools/cache_study/router_report.py
c++ -std=c++17 -O3 tools/cache_study/precision_traffic.cpp -o /tmp/ink-precision
/tmp/ink-precision eval_runs/routes_public/long/dev-*.bin >eval_runs/router_ft/dev.txt
/tmp/ink-precision eval_runs/routes_public/long/{coding,chat}-*.bin >eval_runs/router_ft/traffic.txt
python3 tools/cache_study/precision_report.py
```

## Locked results

Each budget has 6,895 assistant targets and 9,216 measured input tokens. Negative KL change is better. Agreement changes are percentage points.

| Estimated GiB | Adaptive → tuned MB/token | Read savings (95% interval) | KL change (95% interval) | Agreement change (95% interval) |
|---|---:|---:|---:|---:|
| 1.5 | 124.80 → 122.23 | 2.06% (1.88, 2.23) | +14.69% (−8.02, 38.36) | +0.174 (−0.095, 0.440) |
| 2 | 73.09 → 70.94 | 2.93% (2.66, 3.19) | −2.32% (−26.36, 38.81) | −0.044 (−0.314, 0.229) |
| 2.5 | 43.24 → 41.69 | 3.58% (3.23, 3.96) | −11.82% (−26.17, 4.06) | −0.189 (−0.527, 0.148) |

None of the full, half or double strength settings cleared both quality criteria on the pooled workloads. At 2 GiB the initial bonus saved 1.88% but increased KL 13.85%. The tuned adapter saved 2.81% on coding with KL down 1.34% and agreement up 0.137 points. On chat it saved 3.08% with KL down 4.59% and agreement down 0.176 points. Pooled agreement dropped by three net matches. Counting warm-up reads still saved 2.85%. Quality uncertainty is too wide to certify equivalence. Keep this checkpoint offline.
