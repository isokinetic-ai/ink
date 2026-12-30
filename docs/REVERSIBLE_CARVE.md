# Neo execution checks and reversible carving

The starting checkpoint is the [joint Neo model](JOINT_GATE.md) with S2 recheck attention, uniform TQ1_5 experts carried in MLX and top-four execution. The stronger joint policy multiplies only the learned residency terms by 16. All data and checkpoints are separate from the RL workflow. No production model, engine behavior or server defaults change.

## Execution suite

These are 36 new local tasks with greedy generation at 867 slots (approximately 2 GiB). The suite is a small engineering check, not an external benchmark. Each model gets the same prompts, trailing space padding within category and a fresh cache for every task. No reference answers are supplied. The execution results are separate from teacher fidelity and simulated traffic.

- **Coding** generates a single SQLite query for each of 12 requests. Each query must return the correct ordered rows across five independently populated, in-memory databases. Only restricted read queries run. The limit is 144 generated tokens. This tests SQL coding, not repository editing.
- **Reasoning** covers 12 arithmetic, counting and logic questions. A 32-token first attempt frequently truncated calculations. All models use the same revised prompt and 256-token limit. The strict score requires an integer on the final line. The numeric score also accepts a terminal labeled answer or simple Markdown emphasis. That secondary rule was added after inspecting the initial formatting failures. Unfinished responses fail.
- **Tool use** requires native JSON calls to read a virtual input file, transform its contents and write the requested virtual output. The grader checks the actual stored value after trimming outer whitespace. The 320-token turn budget includes injected tool responses. The harness continues after thinking messages. An initial harness that stopped at the first thinking message was discarded.

The original joint, stronger joint and unchanged top-four runs were completed before carve training. The same prompts were used after training, without training on them. The task suite has limited statistical power. A one-answer change is 8.33 percentage points within a category.

## Reversible selection and recovery

Start with the stronger joint model. Observe 64 prefix tokens and count physical expert calls. Combine 90% session frequency with 10% boundary frequency from teacher routes on the training set. Give each physical layer at least four preferred experts and fill the remainder globally to 534, 867 or 1,199. This set is a preference and does not allocate a second cache or pin weights. It is rebuilt for each session. No expert is deleted.

After the prefix, subtract 0.045 from a cold outsider's ranking score. A sufficiently strong outside expert still wins and can enter the ordinary Blend32 cache. Hits remain eligible without penalty. At message, role, tool, thinking, content and termination markers, bypass the carve penalty. The ordinary learned residency preference stays active. Inference uses only the current input and preceding history. Turning off the carve removes the membership penalty and preserves the trained weights.

Continue joint distillation for 252 steps on 42 real 320-token windows, cycling all capacities twice per session. Train all router matrices, biases, residency coefficients and expert row-scale gains through final-vocabulary KL against the uniform top-eight teacher. The loss gives threefold weight to marker positions and their immediately preceding positions. These are 604 of 3,233 training targets. The carve penalty ramps over the first three passes. Training uses previous-pass cache replays. Evaluation uses independent online caches. The prior and training masks never use evaluation sessions.

The four comparisons are the original stronger joint checkpoint, the same checkpoint with the carve applied immediately, the recovered checkpoint with the carve enabled and the recovered checkpoint with the carve disabled. The disabled control isolates what the inference-time selection contributes after training. Switching off is evaluated from a fresh session, not as a mid-generation rollback.

## Trace replay

Reuse the 24 real sessions from the joint study, excluded from parameter fitting but previously seen in exploratory analysis. Within each 1,024-token trace use the earliest 512-token window that maximizes assistant targets after a 128-token warm-up. Count all 384 measured input positions and score assistant targets only. Every variant has its own KV and expert state. All use the same recorded inputs. Sessions are resampled in pairs across policies within coding and chat strata, with 5,000 bootstrap draws. Byte estimates use 1.617408 MB per expert miss. These are not on-device speed, power or temperature measurements.

## Reproduction

Use the oMLX environment and prior joint artifacts. From the repository root run

```sh
mkdir -p eval_runs/reversible
c++ -std=c++17 -O3 -dynamiclib tools/cache_study/joint_cache.cpp -o /tmp/ink-joint.dylib
python3 tools/cache_study/validate_joint.py
python3 tools/cache_study/test_reversible.py
python3 tools/cache_study/train_reversible.py
python3 tools/cache_study/eval_reversible.py
python3 tools/cache_study/task_report.py
python3 tools/cache_study/reversible_report.py
```

## Execution results

| Policy | SQL /12 | Numeric /12 | Strict numeric /12 | File tasks /12 | Total using numeric /36 |
|---|---:|---:|---:|---:|---:|
| Unchanged Neo | 5 | 8 | 2 | 10 | 23 |
| Joint | 5 | 8 | 2 | 11 | 24 |
| Strong joint, first batch | 6 | 8 | 0 | 11 | 25 |
| Strong joint, carve batch | 6 | 9 | 2 | 9 | 24 |
| Carve before recovery | 7 | 8 | 0 | 10 | 25 |
| Carve after recovery | 5 | 9 | 2 | 11 | 25 |
| Recovered, carve disabled | 6 | 7 | 2 | 11 | 24 |

Repeating the strong control in the larger batch produced identical response records on only 8 SQL, 3 reasoning and 7 tool cases. The repeat differs in batch size and evaluation path. Greedy output is sensitive to small numerical changes. Use the same-batch control for comparisons. Recovery did not improve total task passes over the untrained carve. It lost two SQL passes and gained one numeric and one file task. All policies read the input file on all 12 cases. The suite supports further testing, not a general capability gain.

## Held-out trace results

There were 8,386 assistant targets per budget. Relative changes below use strong joint on these same windows. Decreasing KL and increasing agreement indicate better teacher fidelity.

| Estimated GiB | MB/token before → after | Read saving (95% interval) | KL change (95% interval) | Agreement pp (95% interval) |
|---|---:|---:|---:|---:|
| 1.5 | 50.624 → 41.953 | 17.13% (16.36–18.05) | −3.39% (−6.09 to −0.62) | −0.119 (−0.540 to +0.293) |
| 2 | 28.629 → 23.196 | 18.98% (17.90–20.24) | −5.73% (−7.70 to −3.59) | +0.453 (+0.136 to +0.792) |
| 2.5 | 15.674 → 12.636 | 19.38% (18.06–21.06) | −5.54% (−7.98 to −3.10) | +0.382 (+0.075 to +0.649) |

At 2 GiB the untrained carve saved 18.26% but raised KL 3.26%. Recovery lowered KL 8.70% relative to the untrained carve. Compared with the recovered checkpoint with selection disabled, enabling the carve saved 18.21% but increased KL 4.13%. Selection and recovery therefore made different contributions. At 2 GiB the recovered carve reduced reads 19.60% on coding and 18.35% on chat. Some 28.48% of non-marker calls after prefix selection still went outside the preferred set, including hits. Permanent deletion would change this policy substantially.

The 1.5 GiB policy missed the strict agreement criterion, especially on coding (−0.554 points). Do not combine these percentages with the earlier 1,024-token estimates. No native export, task-level equivalence claim or thermal measurement is implied.
