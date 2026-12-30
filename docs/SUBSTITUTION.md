# Loop retention and resident expert substitution

The experiments use the existing real coding and chat traces. Capacities of 534, 867 and 1,199 expert slots use the previous 1.5, 2 and 2.5 GiB estimates. One simulated expert miss costs 1.617 MB. These are estimates of expert traffic only. The MLX teacher and oracle run with resident weights. No production, base weight or RL changes are required.

## Exact routing

Replay 64 coding and 48 chat traces of 4,096 tokens each, omitting the first 128 from counts. The three passes through layers 6–17 share physical experts. Of 96 selections per pass, 54.64% on pass two and 53.81% on pass three were also selected in the preceding pass. Compare Blend32 to protecting all eight experts until their next pass within the token, or protecting just those known to recur. All strategies protect the current visit. The lookahead policy knows only the next pass. It still uses sampled Blend32 eviction.

| Estimated GiB | Blend32 reads/token | Protect all savings | Protect returning only | Repeated selections missed by Blend32 |
|---|---:|---:|---:|---:|
| 1.5 | 105.679 | 1.071% | 1.109% | 528,763 |
| 2 | 64.400 | −0.002% | −0.0001% | 13 |
| 2.5 | 39.030 | 0.011% | 0.011% | 2,164 |

There were 46,269,428 repeated selections. All were hits under protection. Blend32 changes its fast-history weight above 867 slots, so misses on this particular subset need not decrease monotonically. Stratified session bootstrap 95% intervals for protecting all were 1.043–1.098%, −0.006–0.001% and −0.002–0.024%. Since all selected experts run, quality is unchanged by construction.

## Substitution

Reuse the 24 [depth study](DEPTH_GATE.md) sessions. Choose each 256-token window by maximum assistant coverage after 64 warm-up tokens, breaking ties by earliest start. This is exploratory reuse of previous evaluation data. Every policy has independent cache, hidden routing and KV history. Each receives the same recorded inputs. Compare final vocabulary KL from the unrestricted top-eight teacher and top-choice agreement on assistant targets. Count reads on every measured input.

The reference is the current adaptive gate with Blend32. For skip quotas of 1, 1.4 and 1.8 times each policy's cold eighth-rank rate, take the four highest router-scoring resident experts outside the top eight remaining after admission. For each candidate, project the original full MoE output onto the segment between renormalized survivors and allocating all dropped mass to that candidate. Use the candidate and interpolation weight minimizing local squared error, including zero substitution as an option. One candidate may replace two dropped calls. Record the substitute in the eviction history. The simulator's skip counter tracks original dropped calls. Separate counters record replacements, which require no reads. Also run ordinary adaptive at 1.4 for comparison.

The oracle sees outputs of cold experts for free while scoring. It is privileged and limited to these alternatives. Local error minimization can worsen final predictions. The measured savings exclude oracle computation and cannot be deployed directly.

The joint estimate minimizes expected reads over mixtures of the three oracle settings and the baseline subject to no higher aggregate KL and no lower aggregate agreement. The hindsight selector instead chooses the cheapest complete rollout meeting both criteria separately for each session after seeing all targets. Neither estimate is a prospective guarantee. They can exploit sampling noise. No equivalence margin was assumed. A zero means no positive saving met the criteria in this policy family. The two experiments have different baselines and their savings cannot be added.

## Reproduce

From the repository root with the existing MLX environment and prior trace artifacts available, run

```sh
mkdir -p eval_runs/substitution
c++ -std=c++17 -O3 tools/cache_study/loops.cpp -o /tmp/ink-loops
/tmp/ink-loops eval_runs/routes_public/long/{coding,chat}-*.bin >eval_runs/substitution/loops.txt
c++ -std=c++17 -O3 -dynamiclib tools/cache_study/substitute.cpp -o /tmp/ink-sub.dylib
python3 tools/cache_study/substitute.py
python3 tools/cache_study/sub_report.py
```

The report columns follow baseline, substitution at 1, 1.4 and 1.8, then plain adaptive at 1.4. Bootstrap draws resample sessions within each workload, retaining paired policies.

## Findings on 4,135 assistant targets per budget

| GiB | Adaptive MB/token | Joint saving | KL-only saving | Per-session hindsight saving | Cross-fitted saving | Cross-fitted KL change | Agreement change (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 122.84 | 0% | 0% | 1.83% | 0.55% | +14.59% | −0.110 |
| 2 | 73.08 | 6.64% | 12.65% | 4.42% | 7.13% | −5.40% | −0.303 |
| 2.5 | 44.80 | 5.56% | 7.17% | 3.89% | 4.55% | +11.28% | −0.075 |

Cross-fitting uses SciPy linear programming to select mixtures on 20 sessions and evaluates expected outcomes on two coding and two chat sessions, rotating through six folds. The oracle still sees the full local output. No cross-fitted mixture preserved both metrics. For the joint optimization, 2.5th–97.5th bootstrap percentiles were 0–11.78%, 0–15.61% and 0–14.69%. Reoptimizing inside draws is a sensitivity check, not an equivalence test.

At 2 GiB the nominal substitution oracle used 0.10% more reads and reduced KL from 0.009080 to 0.007439 with agreement rising from 96.71% to 97.10%. The 1.4 quota saved 8.56% and reached KL 0.008227 but agreement fell to 96.47%. Plain adaptive at 1.4 saved 8.71%, with KL 0.008870 and agreement 96.44%. At 2.5 GiB the joint estimate was 11.99% for coding and only 0.10% for chat. At 2 GiB the separately optimized estimates were 3.80% and 3.60%. Pooled constraints allow losses on one workload to be offset by gains on another.

The strongest reason to keep investigating substitution is the nominal 2 GiB fidelity improvement. Test whether it can be learned from resident information alone before treating these numbers as achievable savings.
