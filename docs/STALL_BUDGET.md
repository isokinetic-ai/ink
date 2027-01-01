# Skipping waits for experts

`INK_STALL_BUDGET=0.1` lets the engine use the experts already in memory when they score almost as well as the ones the router
wanted. It is off by default, and off means the output is the same as before. It needs no training and no new weights.

## The rule

A layer visit stalls when any of its four experts isn't in memory. The wait follows the number of stalled visits (about 2.3 ms each
on the Neo) better than the number of experts read. So the choice is made per visit:

1. Take the router's four best experts. If all are in memory, go on.
2. Otherwise find the four best that are in memory. If their scores add up to less than the budget below the wanted four, use them.
3. If not, load all the missing ones, as before. A strongly wanted expert still always gets in.

It runs in the `spec_check_cache` kernel, which clears the scores of the absent experts so that the rest of the visit follows.
Replies depend on what is in the cache, so the same prompt can give different replies.

It covers passes of one token. Checking drafted tokens, prefill, several chats at once and `INK_TAIL_SKIP` still route exactly.

## Results on unseen sessions

December 28, simulated with `tools/carve_lab` on the Neo's S2 and `TQ1_5` weights. The full top-8 model is the teacher. Settings
were chosen on 12 other tasks. The intervals are 95%, resampled by session.

17 agent tasks, 8,550 reply tokens, current weights:

| Cache | Budget | Stalls per token | Reads per token | KL | KL against exact |
|---|---:|---:|---:|---:|---:|
| 867 experts (2 GB) | off | 15.25 | 21.83 | 0.0496 | |
| | 0.05 | 11.32 | 17.62 | 0.0489 | −1.6% (−3.6 to +0.2) |
| | 0.1 | 8.86 | 14.76 | 0.0507 | +2.1% (+0.3 to +3.5) |
| | 0.2 | 6.07 | 11.17 | 0.0521 | +4.9% (+1.4 to +8.5) |
| 1,900 experts (3.5 GB) | off | 3.09 | 3.49 | 0.0496 | |
| | 0.05 | 2.03 | 2.43 | 0.0494 | −0.4% (−2.2 to +1.5) |
| | 0.1 | 1.53 | 1.92 | 0.0496 | −0.1% (−2.0 to +1.5) |
| | 0.2 | 1.03 | 1.39 | 0.0508 | +2.4% (+0.7 to +4.4) |

12 chats, 5,247 reply tokens: at 867 experts, a budget of 0.1 cut stalls 41% (14.58 to 8.65) for +2.0% KL (+0.2 to +3.5). At 1,900 it
cut them 56% (2.87 to 1.27) for +1.0% (+0.1 to +2.2).

## Against the reversible carve

Same 17 tasks, with the jointly trained router that the [carve](REVERSIBLE_CARVE.md) starts from. This is my own version of the carve,
with its keep-set chosen from the whole prompt, not its recovered checkpoint.

| Cache | Policy | Stalls per token | Reads per token | KL against exact |
|---|---|---:|---:|---:|
| 867 | exact | 15.24 | 21.82 | |
| | carve | 10.79 | 14.30 | +1.8% (−1.0 to +5.7) |
| | budget 0.1 | 8.88 | 14.78 | +4.4% (+2.5 to +6.4) |
| 1,900 | exact | 3.09 | 3.48 | |
| | carve | 2.02 | 2.22 | +0.6% (−1.6 to +2.8) |
| | budget 0.1 | 1.53 | 1.91 | +2.7% (−0.1 to +5.9) |

- The budget avoids more waits and the carve costs slightly less accuracy, but the KL intervals overlap.
- "Exact" here has no residency bonus. The carve's own report compares with a router that has one, so its percentages differ.
- **The joint weights hardly help on these tasks:** KL 0.0490 against 0.0496 for the current ones. On the tuning tasks they were 14%
  better (0.0437 against 0.0508).

What didn't help on the tuning tasks: rebuilding the keep-set during the reply, a penalty that shrinks with recent use, protecting
preferred experts from eviction, other keep-set sizes, treating repeated loop passes differently, and making refusals add up until an
expert is loaded. Each moved along the same trade between stalls and KL. Budgets of 0.3 and up raised KL by 28% or more.

## On the Neo

One prompt, 128 reply tokens, one run each (two for the first row). Replies differ between rows. GPU time drifted by several ms with
temperature, so the table has only the time outside the GPU.

| `INK_RAM_MB` | Budget | Predictor's floor | Stalls per token | Outside the GPU, ms per token |
|---|---:|---:|---:|---:|
| 3,584 | off | 0.1 | 3.9 | 8.2–9.2 |
| 3,584 | 0.1 | 0.1 | 2.0 | 5.2 |
| 3,584 | 0.1 | 0.5 | 2.4 | 5.3 |
| 3,584 | off | 0.5 | 4.2 | 7.2 |
| 2,048 | off | 0.1 | 13.8 | 29.8 |
| 2,048 | 0.1 | 0.1 | 8.0 | 19.7 |
| 2,048 | 0.1 | 0.5 | 8.0 | 18.1 |

(Second 64 tokens of each reply.)

**The early-read predictor now skips guesses below 50%** (`INK_EARLY_FLOOR`, was 10%). At 3,584 MB with the budget on, it reads 2.5
experts per token instead of 8.1 with no clear change in speed. `SSD read` now includes its reads, and the memory report says how many
were used.

## Real tasks

22 small file and coding tasks with two seeds each, on the M5 Max with `INK_RAM_MB=2048`, one chat, suffix drafting, temperature 0.6.
The three servers ran at the same time, so compare the speeds only with each other.

| Budget | Passed | Reply speed |
|---|---:|---:|
| off | 43 of 44 | 38.3 tok/s |
| 0.1 | 44 of 44 | 43.8 tok/s |
| 0.2 | 44 of 44 | 45.3 tok/s |

The tasks are too easy to show a small loss of quality.

**On the Neo at the everyday 3,584 MB there was no measurable gain.** Four coding tasks, two runs each: 27.1 and 24.4 tok/s off, 27.5 and
25.6 at 0.1. Few visits stall at that size, and the GPU time is most of the total. So the rule is worth having for smaller caches, for
example when a compiler needs the memory, and stays off otherwise. Tasks at 2,048 MB on the Neo haven't been timed.

## A bug these tasks found

The first run of these tasks failed on about a quarter of them, with the rule on or off: `pread failed in streamed lm_head`. The read
error was a symptom. The model's scores were not numbers, so the engine looked up token 4,294,967,295.

**Cause.** When a pass of several tokens misses an expert, `spec_check_cache_b` switches off the rest of the pass. Its threads read a
shared flag that thread 0 could already have changed, and a late thread then left without switching off its share. Later visits ran on
stale data and overwrote the routing of the visit that was waiting. It has been there since December 13 (`8ece0d9`).

**Reach.** Only streamed models, in passes of two or more tokens that miss, so mostly when drafts are checked. About 6% of requests failed
at 2,048 MB. None failed in 61 replies at 3,584 MB, where passes rarely miss, but the bug was there too. Models that fit in memory
don't use this code. Text from streamed runs before the fix may have been affected without an error.

**Fix.** A second flag. After it, 201 replies in the failing setup and 595 in the runs above had no failed request. The engine now also
says when scores aren't numbers. With the rule off, `tools/check_tree_exact.cc` matches single-token decode exactly on the Neo (two runs
at 2,048 MB, one at 3,584). It doesn't on the M5 Max, before or after the fix: its kernels for several tokens round differently.

## Reproduction

`tools/carve_lab` needs `tools/cache_study` and the joint weights, which are not committed yet, and the oMLX Python.

```bash
python3 tools/carve_lab/sessions.py
c++ -std=c++17 -O3 -dynamiclib tools/carve_lab/policy.cpp -o /tmp/ink-carve-lab.dylib
python3 tools/carve_lab/lab.py run NAME CONFIGS.json --set test --sessions 99 --window 512 --rows 80 --weights none
```
