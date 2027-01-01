# One shared code for the global KV cache

December 27, 2026. An offline test of the idea in "The 2KB Token" (arXiv:2612.40502) on the full TQ15-k4 model. Nothing in the engine changed, and nothing was trained.

`q4` keeps 10 KB per token for the 8 global visits. Here each older token's keys and values from all 8 visits (16,384 numbers) become one int4 vector of 4,096 (2 KB) or 2,048 (1 KB) entries.

## Method

- **Fit:** six documents of 14,000 tokens each (C, Objective-C++, Python, Swift, Markdown), saved with `INK_KV=f32`. Subtract the mean, scale each head, take the top principal components, rotate them at random so the entries have equal variance, round to 16 levels, then refit the decoder by ridge regression.
- **Test:** compress a copy of an `.inkkv` file for text outside the fit, write the decoded values back as `f32`, and load it in the normal server. The first 4 and last 1,024 tokens stay exact.
- **Simpler than the paper:** heads are weighted equally instead of by how queries use them, every visit reads the whole code, and there is no training.

## Result

| Older tokens stored as | Relative error | KL, next 768 tokens | Exact lines copied from 19,396 tokens |
|---|---:|---:|---:|
| `f32` | 0 | 0 | 40 of 48 |
| `q4`, 10 KB | 0.009 | 0.006 | 41 of 48 |
| 2 KB | 0.11 | 0.015 | 35 of 48 |
| 2 KB, not rounded | 0.10 | 0.014 | 34 of 48 |
| 1 KB | 0.19 | 0.036 | 9 of 48 |
| Wiped | 1 | 0.097 | 0 of 48 |

Errors are from the copy document. Replies were capped at 240 tokens. `q4` is simulated with the engine's layout.

- **1 KB fails.** KL looks mild, but copying collapses. Judge KV changes by copying, not KL alone.
- **2 KB is close but worse.** With 48 questions, the gap to `q4` could still partly be chance.
- **The limit is the number of components, not int4.** Skipping the rounding doesn't help.

## Memory

With every visit reading the whole code, the encoder and decoder take about 270 MB as fp16. That cancels the savings up to about 33,000 tokens; at 128K it saves about 0.8 GB over `q4`. The paper's slices of 1,536 entries would cut the matrices to about 100 MB, but each visit would have less to work with. That wasn't tested.
