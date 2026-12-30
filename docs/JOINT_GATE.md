# End-to-end cache-aware distillation on the Neo configuration

## What runs on the Neo

The [Neo build notes](NEO_FULL_MODEL.md) document the switch to plain S2 dense attention with the recheck checkpoint, four experts per visit and uniform TQ1_5 expert storage. Dense trellis and mixed expert precision are excluded. The previous top-eight adaptive gate is bypassed on the top-four path. This study uses top-four Blend32 as its reference student throughout. It measures simulated expert traffic and teacher fidelity, not Neo temperature, energy, SSD speed or task success.

The MLX model reconstructs all dense attention projections from the packed recheck.s2w codes, half scales and inverse column scales. It uses the previous study's uniform TQ1_5 experts reconstructed into 8-bit affine carriers. All 48 packed expert tensors were verified identical between the top-six source GGUF and top-four Neo build. Remaining components including the output head use MLX weights, so this is not bit-exact native execution. No production model or RL files are updated.

## Joint training

The teacher uses the same S2 dense and TQ1_5 expert weights with unrestricted top-eight routing. The student executes four experts throughout and keeps all 3,072 available. Trainable parameters are all 24 independent 128 × 2,304 router matrices, per-expert ranking bias and two residency coefficients, and 4,608 row-scale changes per expert across gate, up and down projections. These scales can be folded into block scales without adding read payload. The trellis codes stay fixed. The experiment applies the gains in MLX and does not export rounded block scales.

Train for six shuffled passes over 42 real sessions (26 coding and 16 chat), one 256-token assistant-rich window apiece. Use up to 64 assistant targets per window and full-vocabulary KL propagated through all 48 visits. Add a soft estimate of the cold fraction near the fourth score, ramping the penalty from 0.005 to 0.04. A straight-through surrogate gives the hard ranking bias a gradient through selected mixture weights. For each session, reconstruct pre-admission masks from the preceding pass's hard student routes, starting from the teacher's first four ranks. Cycle the three capacities twice for every session. The masks are lagged during training. Evaluation advances the actual current policy's cache after every visit.

The final checkpoint was fixed before evaluation. All 7,077,888 router matrix updates are nonzero. Scale changes cover 3,070 experts. The two remaining experts were never selected for a scale update. The router-only comparison switches off expert gains from the jointly trained checkpoint. The stronger variant doubles the router residual while retaining the learned expert gains.

## Evaluation

Twelve new coding and twelve new chat sessions passed session and prefix overlap checks against earlier studies, with distinct coding repositories outside training. Each row starts cold and processes 1,024 recorded tokens, excluding the first 256 from totals. There are 18,432 measured inputs and 13,067 assistant targets per budget. Each policy has independent KV, expert residency and eviction state. The teacher scores all eight experts, while the students execute exactly four per visit. The baseline produces identical quality measurements across capacities. Count a miss as 1.617408 MB. The 534, 867 and 1,199 slot capacities keep the historical approximate footprint labels, not measured process memory at this context length.

Lower KL and higher teacher top-choice agreement are better. The strict screen requires both to be at least as good as the unchanged student. Point estimates are not equivalence guarantees. Intervals use 5,000 paired bootstrap resamples within domain.

## Reproduction

Use the local oMLX environment with the prior [uniform expert carriers](CORE_ROUTER.md), dense checkpoint and trace inputs.

```sh
mkdir -p eval_runs/joint_gate
c++ -std=c++17 -O3 -dynamiclib tools/cache_study/joint_cache.cpp -o /tmp/ink-joint.dylib
python3 tools/cache_study/neural_data.py --joint
python3 tools/cache_study/joint_train.py
python3 tools/cache_study/check_joint.py
python3 tools/cache_study/joint_eval.py
python3 tools/cache_study/joint_report.py
```

## Locked results

| Estimated GiB | Baseline MB/token | Joint savings | Doubled router savings (95% interval) | Doubled router KL change | Agreement change (pp) |
|---|---:|---:|---:|---:|---:|
| 1.5 | 61.448 | 1.40% | 2.51% (2.31–2.76) | −24.74% | +0.620 |
| 2 | 36.711 | 1.74% | 3.41% (3.18–3.67) | −24.86% | +0.811 |
| 2.5 | 21.225 | 2.63% | 4.33% (4.03–4.68) | −25.01% | +0.597 |

The unchanged joint checkpoint lowered KL on all 24 sessions at all three capacities. At 2 GiB, baseline KL was 0.058683 and agreement was 91.789%. With expert changes disabled, KL was 0.058698 and agreement was 91.850%. Including the gains achieved 0.044326 and 92.623%. Doubling the entire router residual achieved 0.044093 and 92.600%. The expert gains provided most of the fidelity improvement. Training KL and evaluation KL are measured against the eight-expert S2 teacher, not an external ground truth.

## Exploratory follow-up

After seeing the quality margin, evaluate the same fixed checkpoint with only the learned residency coefficients scaled by 4, 8 or 16. The remaining router parameters and expert gains stay at trained strength. This reuses the test sample. These settings require confirmation on independent data. Run `python3 tools/cache_study/joint_sweep.py` followed by `python3 tools/cache_study/joint_sweep_report.py`.

| Estimated GiB | 16× residency MB/token | Savings (95% interval) | KL change | Agreement change (pp) |
|---|---:|---:|---:|---:|
| 1.5 | 51.491 | 16.20% (15.39–17.31) | −23.79% | +0.727 |
| 2 | 29.078 | 20.79% (19.80–22.04) | −23.94% | +0.872 |
| 2.5 | 15.962 | 24.80% (23.58–26.35) | −24.82% | +0.742 |

The stronger residency-only sweep exactly reproduced all baseline rows. At 2 GiB the strongest tested setting saved 21.51% on coding and 20.02% on chat. Both quality metrics improved in both domains. Intervals describe sampling uncertainty for fixed settings. They do not correct for exploratory selection. These measurements do not establish a maximum or downstream task accuracy.

## Admission, representation and carving probes

Inspired by [DataForge's MoE article](https://thedataforge.ai/blog/beyond-017-tok-s-frontier-ai-on-your-desk/), replay the unchanged baseline's batched S2 top-four routes on the same sessions. These are frozen-route estimates, separate from the closed-loop experiments. Both bypass policies reserve four transient slots. Comparing post-access decayed frequency to the proposed victim bypassed no reads and increased misses by 0.66–0.74% because of that reservation. Comparing pre-access scores increased misses by 15–19%. These are local variants, not a replication of their engine.

A 1.0625-bit universal resident plane would need 3.026 GiB for the experts alone. At 867 slots, a universal base would have to fit in 0.459 bits per weight before leaving space for any refinements. The fixed-route 1.375-bit replay saved 27.12%, 35.18% and 41.39% on the three budgets by changing both capacity and bytes per miss. These are payload scenarios without quality, thermals or kernel measurements. They should not be added to the routing savings.

The old 984-expert plan covers 50.97% of the current unmodified model's calls on measured inputs. For each session, rank experts by 90% prefix frequency (first 256 tokens) and 10% frequency on boundary positions from the other 23 sessions. Keep a minimum of four per physical layer. Boundary positions include role and content markers and their immediately preceding tokens (412 positions total). This covers 77.44% of calls and 83.34% near boundaries at 984 experts, versus 77.17% and 70.10% with prefix frequency alone. At 867 slots, coverage is 74.05% and 79.65%. The best static set with full session hindsight covers 86.51% at 984. These figures measure ID overlap, not the old model's accuracy. A follow-up should fit masks only on development data, train with the actual mask and retain cold fallback for difficult calls.

```sh
python3 tools/cache_study/joint_routes.py
for name in admission formats; do
    c++ -std=c++17 -O3 tools/cache_study/joint_${name}.cpp -o /tmp/ink-${name}
    /tmp/ink-${name} <eval_runs/joint_gate/top4.bin >eval_runs/joint_gate/${name}.txt
done
python3 tools/cache_study/joint_formats.py
python3 tools/cache_study/joint_carve.py
```
