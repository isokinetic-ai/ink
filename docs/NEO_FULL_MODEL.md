# Full 128-expert Inkling 2 Mini on the MacBook Neo

The pruned Neo-2GB models keep 984 of 3,072 experts and never touch the SSD, but they fail tasks the unpruned model
passes. This build keeps every expert in the same 1.625 bpw `TQ1_5` format and streams the ones that aren't in RAM.

All Neo numbers are from an 8 GB A18 Pro in December 2026, mostly single short runs with other apps open. Expect
roughly 5–10% noise.

## Current compact default

Run `.build/release/ink-server` from the repository root. With no model argument or with the full TQ15 k4 model it selects trained S2, one 8,192-token slot, a 1,408 MiB engine budget and exact top-four routing. [Native comparison and reproduction](NEO_FRONTIER.md). Explicit model paths for other models keep their previous settings. Older measurements below use different builds and budgets.

## Build

```sh
python tools/build_neo_full.py --top-k 4    # MLX Python, see export_neo_gguf.py
```

This writes `models/Inkling-2-Mini-Full-TQ15-k4.gguf` and its trained S2 `.inkx` sidecar.
The builder requires `training_data/dense_2bit/recheck.s2w` or the Neo copy described below.
If you already have the GGUF, use the pack command below. Keep a backup of the old sidecar.
The 3,584 MiB configuration remains a larger-cache reference. The engine budget does not cap process footprint.

### Historical sidecars

Sidecars packed before December 23, 2026 still work but decode more slowly. Running
`ink-tool pack models/Inkling-2-Mini-Full-TQ15-k4.gguf --dense q3` takes 16 s on the Neo and writes the faster expert
layout (`INKX0004`), which older builds refuse to open.

`--dense t3` instead packs the [smaller dense format](#a-smaller-dense-format) (`INKX0005`), which decodes about 4%
faster on the Neo. It takes 61 s there and reads `tools/luts/dense_act_rms.f16`, so run it from the repository root. The
`q3` and `t3` sidecars write different text at temperature 0.

**The Neo runs `--dense s2` since December 25, 2026**: plain 2-bit dense weights
[trained with the compressed experts](#trained-with-the-compressed-experts), and later that day the
[`recheck` weights](#training-out-the-repeated-checks) trained from them.

```sh
ink-tool pack models/Inkling-2-Mini-Full-TQ15-k4.gguf --dense s2 --dense-weights training_data/dense_2bit/recheck.s2w
```

The weights file (173 MB) isn't in git; on the Neo it is `models/Inkling-2-Mini-Full-TQ15-k4.recheck.s2w`. Only the `.inkx`
changes. The previous ones are next to it as `.inkx.tq15-backup` and `.inkx.t3-backup`; to go back, stop the server and rename one
to `.inkx`. `tq15` against `t3`, `INK_RAM_MB=3584`, two server runs each, 150–200 reply tokens:

| Decode, tok/s | `t3` | `s2` |
|---|---:|---:|
| Two short coding prompts | 22.0–22.8 | 25.1–26.1 |
| After a 925-token prompt | 17.5–17.6 | 19.9–20.8 |

`recheck` decodes at the same speed as `tq15`: 26.4–27.4 against 26.2–27.8 on the two short prompts, 21.8–22.0 against 22.2–22.8 after
925 tokens. `tools/check_neo_prefill.py` passes at 400 and 1,601 tokens. The first long prompt after the
switch took 5 s longer, probably to compile ANE graphs for the new weights.

The first agent runs were much slower than these chats, for reasons that had nothing to do with the task:
see [What slowed agent work](#what-slowed-agent-work).

`--python` needs the sandboxed runtime from `make ink-python`; the Neo did not have it before this.

## Results

| | Pruned, top-4 | Full, top-4, 4 GiB | Full, top-4, 2 GiB |
|---|---:|---:|---:|
| Harness tasks passed (M5 Max, 8 tasks x 2 seeds) | 10/16 | 16/16 | not run |
| Decode, server, before the [faster expert kernels](#faster-expert-kernels) (tok/s) | 20–27 | 17–25 | 15 |
| The same with the k4 v3 drafter (tok/s) | 26–33 | 18–21 | 16–17 |
| Prefill, 1,024 tokens (tok/s) | 177 | 172 | 172 |

- The harness tasks are small and saturate. IQ2_M and Q4_K also score 16/16.
- On three real traces, the full top-4 model picks the same next token as Q4_K 58% of the time, against 65% for the
  pruned model and 70% for IQ2_M. It hasn't had the recovery training the pruned model got, and probably needs it.
- Once the cache is warm at 4 GiB, decode reads about 0.1 MB per token from the SSD.

## Prefill

Streamed `TQ1_5` models use the ANE for prompts of [320 tokens or more](#shorter-prompts-on-the-ane), and take up to 2,048 tokens per pass
([wider passes](#wider-passes)). Each pass sweeps all experts through the cache once. Two layers of reads are queued ahead
(`INK_PF_AHEAD1=1` goes back to one). The table and notes here are from the earlier 1,024-token passes.

| Prompt tokens | GPU only | ANE |
|---|---:|---:|
| 256 | 70 | GPU is used |
| 1,024 | 106 | 172 |
| 1,536 | 99 | 150 |
| 2,048 | 101 | 182 |

- With 512-token graphs the ANE path was slower at 256 tokens (55 against 70 tok/s).
- A cached layer visit takes about 87 ms at 1,024 tokens, which caps this design near 245 tok/s with no SSD reads.
- ANE and GPU prefill predict the actual next token equally often (49.8% and 49.3%). They agree with each other on 81%
  of top choices, the same as the M5 and Neo GPUs do.
- `INK_PF=fast` and loading only routed experts (`INK_SYNC_PREFILL=1`) didn't help on long prompts. Short follow-up passes now do the second [by default](#what-slowed-agent-work).

### Is the ANE path correct?

Yes. KL against the original model on the Neo itself, 11 texts of about 500 tokens, same tokens on both paths:

| | GPU | ANE | Difference |
|---|---:|---:|---:|
| 2-bit dense (`tq15`) | 0.3515 | 0.3519 | +0.0004 ± 0.0013 |
| `T3` dense | 0.518 | 0.528 | +0.010 ± 0.010 |

Passes of 512 and 1,024 tokens also leave bit-identical caches. Two weak spots were found by reading the code, and fixed:

- **A failed ANE request went unnoticed.** The rest of the pass ran on bad data and kept it in the cache. The session is now
  replayed on the GPU, and the ANE is dropped after three failures. Repeating only the failed pass isn't enough: it has
  already overwritten sliding-window keys it needs. `INK_DEBUG_ANE_FAIL=n` fails the nth request; failures in the first and
  second pass both give the same cache as a clean GPU prefill. No failure has been seen in normal use.
- **The key of a cached ANE graph covered only the first bytes of each layer's Q and output weights.** Weights that differed
  elsewhere could have reused an old graph. It now covers every dense weight.

Graphs for old weights are never deleted. The Neo had 25 GB of them in `$(getconf DARWIN_USER_CACHE_DIR)ink-ane`.

### Where a prefill pass goes

`INK_PF_TRACE=1` prints GPU time per stage and how long the GPU sat idle before it. 2-bit dense, `INK_RAM_MB=4096`, two runs of
3,072 tokens; ms per 1,024-token pass:

| | First pass | Later passes |
|---|---:|---:|
| Whole pass | 5,500–6,500 | 5,600–7,700 |
| Attention, GPU | 970–1,010 | 1,850–2,170 |
| Packing experts for the ANE, GPU | 800–900 | 760–810 |
| Expert tiles the GPU runs itself | 690–730 | 600–640 |
| Residual mixing and Q/K/V inputs, GPU | 480–510 | 450–480 |
| Router, GPU | 150 | 170 |
| GPU idle before packing, mostly waiting for experts | 1,410–2,170 | 1,050–1,860 |
| GPU idle before attention, waiting for the ANE | 380–750 | 270–1,170 |
| Read from the SSD | 2.5 GB | 1.9 GB |

- **SSD reads set the pace.** Every pass sweeps all 24 layers' experts, and only about 70% fit in memory.
- **Saving GPU time alone didn't help here.** Fast attention with `f32` experts cut GPU time from 7.8 to 6.8 s for 2,048 tokens,
  but at `INK_RAM_MB=4096` the whole prefill took longer in three of three pairs. The machine was swapping, which hid the
  gain. With wider passes and a 3,584 MB cache it is worth having, and is now the default.

### Wider passes

A pass now takes up to 2,048 tokens through a layer visit in groups of 1,024 while that visit's experts are loaded, so scratch
memory hardly grows (about 0.1 GB). Leftover tokens join the last pass as a group of their own, padded to the 1,024-token ANE
graph; under 128 of them run on the GPU. `INK_PF_WIDE=1024` goes back to single-group passes, and `INK_PF_ATTN=f32` to the
slower attention kernel.

**Output.** Caches are bit-identical to passes of 512 tokens at 1,024, 1,601, 2,048 and 3,500 tokens
(`tools/check_neo_prefill.py MODEL --ram-mb 3584`). A failed ANE request in the first or second wide pass still ends in the
clean GPU cache. Fast attention scored a KL of 0.3546 against 0.3519 for `f32` on the 11 texts above (+0.0027 ± 0.0024).

**Leftovers gained the most.** They used to sweep all experts again, once per 512 tokens. `INK_RAM_MB=3584`, one or two runs
each, fast attention on both sides, tok/s:

| Prompt tokens | 1,024-token passes | Wider passes |
|---|---:|---:|
| 1,601 | 129 | 183 |
| 2,000 | 137–141 | 207 |
| 3,500 | 172 | 192 |

**Even widths gained little.** Prefilling 4,096 tokens with a 3 GB cache took 18.5–20.0 s against 20.2–22.0 s, in three of three
pairs, although SSD reads halved. The GPU and ANE work is now the limit, at about 16 s. Passes of 4,096 were no faster.

**Memory matters more than width.** At `INK_RAM_MB=4096` prefill swaps 1–5 GB on an 8 GB Neo with other apps open, and 4,096
tokens took anywhere from 27 to 49 s with about 15 s of GPU work at either width.

Whole requests through the server, 120-token reply, one fresh server per run (each includes a graph load of up to 3.5 s that a
running server pays once), seconds:

| Prompt tokens | `INK_RAM_MB` | 1,024-token passes | Wider passes |
|---|---:|---:|---:|
| 1,844 | 3,584 | 28.6, 37.2 | 16.9, 17.8 |
| 2,735 | 3,584 | 28.3, 36.1 | 26.8, 27.5 |
| 5,240 | 3,584 | 41.6, 42.3 | 41.3, 45.8 |
| 5,240, `f32` attention in the first column | 4,096 | 54.3, 71.3 | 49.2, 54.5 |

- **Use `INK_RAM_MB=3584` when prompts are long.** Short coding chats decode about 7% slower than at 4,096 (25.0–26.0 against
  26.6–27.6 tok/s), which one long prompt more than repays. 3,072 is no faster at prefill and drops chat to 22 tok/s.
- Right after a long prompt, decode ran at 12–18 tok/s, not 25. Pass width makes no difference to this. See
  [below](#which-experts-a-prompt-leaves-behind) for the causes.
- The server frees prefill memory after each step, and takes 1,024 tokens first when 2,049–3,071 remain, so the leftover shares a
  pass.

### Shorter prompts on the ANE

Prompts under 1,024 tokens used to stay on the GPU, so 925 tokens took as long as 1,936. They now run padded in the 1,024-token
graph, as leftovers already did. Prefill with loaded graphs, `INK_RAM_MB=3584`, seconds:

| Prompt tokens | GPU | ANE, padded |
|---|---:|---:|
| 128 | 2.0–2.2 | 2.2–2.3 |
| 256 | 3.0–3.2 | 2.8–2.9 |
| 400 | 4.5–4.6 | 3.2–3.5 |
| 512 | 5.5–5.7 | 3.3–3.7 |
| 700 | 8.3 | 3.8 |
| 925 | 9.2–9.9 | 4.0–4.7 |

- The ANE takes over at 320 tokens. `INK_PF_ANE_FROM=1024` restores the old limit.
- A server's first ANE prompt also loads the graphs, once, which takes 1–5 s. A 925-token request with a 200-token reply went from
  18–21 s to 16–17 s on a fresh server each time, apart from one 24 s run that was the first to load them.
- Caches are bit-identical to 512-token ANE passes at 400, 600, 925 and 1,601 tokens. A failed ANE request at 700 tokens recovers to
  the clean GPU cache.

### Which experts a prompt leaves behind

Prefill sweeps whole layers through the cache. Layers that weren't needed again used to be evicted oldest first, so a reply started
with every expert of the last layers and few of the ones it needed. Now the least useful experts go first. Usefulness is how often
the recent prompt routed to an expert, plus how often earlier replies did. This adds no SSD reads. `INK_KEEP_HOT=0` turns it off.

Five real prompts of 925–5,055 tokens through the server on an M5 at 3,584 MB, first 64 reply tokens:

| | Misses per token | Stalls per token |
|---|---:|---:|
| Oldest first | 5.3 | 5.1 |
| Least useful first | 3.5 | 4.0 |

- **The gain on the Neo is small.** Over 200 reply tokens misses fell by 15–20% on three of four prompts (and not on the 925-token
  one), but reply speed changed by less than the noise between runs. Prefill time didn't change.
- **Misses weren't the main cause of slow replies.** GPU time per token is 28 ms with a short prompt on a cool Neo, 32 ms once it is
  warm, and 36–40 ms after 900 tokens or more. That is heat and attention over a longer context.
- Reading the missing useful experts back after the prompt was tried and removed. It cost up to 2 s of prefill and missed as often.

**The saved profile was wrong.** `ink-tool bench` feeds random tokens and saved their expert use to the `.inkp` file, and a server
stopped by a signal saved nothing. So the Neo warmed its cache from 193 tokens of noise. Benchmarks no longer write the file,
servers save about every 1,000 reply tokens, short runs no longer dilute it, and old files are ignored.

### Would compiled experts be faster?

Tested on one layer, not built into the engine. The GPU spends about 0.8 s per 1,024 tokens unpacking experts for the ANE.
Compiling the experts into ANE programs with 2-bit weights removes that step. **Verdict: it works, but it isn't worth building
for an 8 GB Neo.** Long prompts might reach about 400 tok/s, 1,000 is out of reach, and typical prompts would gain little or
nothing.

**Accuracy is fine.** `TQ1_5` can't be stored in a form the ANE reads without growing past 4 bits per weight. Four plain levels
fitted to the original weights, with one scale per row, do slightly better at 2 bits. All 3,072 experts converted, top 4, 3-bit
dense, simulated in MLX (one run each, no error bars):

| Experts | Error on layer 12 weights (SQNR) | KL | KL, code |
|---|---:|---:|---:|
| Original | | 0.405 | 0.263 |
| `TQ1_5` | 8.4 dB | 0.500 | 0.381 |
| 2-bit, scale per row | 9.3 dB | 0.476 | 0.362 |

The compiled experts match float math on the same weights to 45 dB, with real inputs on the Neo.

**Speed and memory on the Neo.** Layers were copies of one real 64-expert half:

| | |
|---|---:|
| Run, 256 tokens through one expert | 0.40–0.43 ms loaded, 0.52–0.58 ms while others load |
| Run, 128 and 64 tokens | about 0.5 and 0.3–0.4 ms |
| Load from the SSD, half a layer (128 MB) | about 100 ms |
| Load all 24 layers (6.1 GB) | about 4.7 s |
| Wired memory for 12 layers | 3.1 GB |

- **Loads don't speed up in parallel.** Loading 1, 2 or 4 programs ahead took 4.8–5.1 s each. Runs do overlap with loads.
- **One program holds 96 procedures but not 128**, on the Neo and the M5. A procedure is one expert at one token width, so a layer
  needs at least two programs. Extra widths share weights but make loading slower.

**Why it doesn't pay** (estimates from here on):

- Layers 6–17 run three times per token. Reloading them each time means 9.4 s of loading per 2,048 tokens, a limit of 218 tok/s,
  which is no better than today. They have to stay loaded.
- Those 12 layers take 3.1 GB, nearly all of the 3.5 GB the GPU's expert cache uses. Both don't fit, so every long prompt would
  empty the cache that decode needs, and refilling it takes about 2 s.
- GPU and ANE work is now about 4.0 s per 1,024 tokens. Compiled experts save about 1.4 s of it (unpacking, and the small tiles
  the GPU runs), which gives about 400 tok/s. Attention and mixing remain.
- Loading the 12 layers and refilling the cache cost 2–4.4 s per prompt, so it breaks even at roughly 1,500–3,200 tokens.
- Compiling only the hottest experts doesn't rescue it. In layer 12 the 32 most used take 48% of the traffic. Doing that for all
  12 layers would save about 0.5 s per 1,024 tokens and cost 0.8 GB of cache.

A Mac with room for both copies avoids the memory conflict. The 2-bit weights would add 6.1 GB to the 5 GB `TQ1_5` experts.
To repeat the test: `tools/ane_expert_export.py` writes the programs and `tools/ane_expert_probe.mm` measures them.

## Drafting

Drafted greedy output now matches single-token decode bit for bit on the A18 Pro, for this model and the pruned one.
`tools/check_tree_exact.cc` compares the final hidden state of every verified row, including branches and cache misses.
Use it for kernel changes: text comparisons miss rounding errors that only matter on near-ties. Two bugs were fixed:

- The exact tree-verify kernels were enabled only for resident models.
- Attention adds keys in blocks of eight. A branch row's own keys sat at their row position, sometimes one block later
  than in plain decoding. They are now read at their logical position. This affected the pruned model too.

The M5 doesn't use the exact kernels and still fails this check.

Drafting is now level with plain decoding or slightly faster at `INK_RAM_MB=4096`:

| Decode, tok/s | Plain | Drafted, before | Drafted, now |
|---|---:|---:|---:|
| Two-turn coding chat, 350 tokens each | 17–21 | 9–16 | 18–20 |
| `check_neo_decode.py`, 64 tokens | 18.8 | not run | 21.2 |

- Most of the loss was memory. A 4 GiB expert cache plus a 0.7 GiB drafter made the 8 GB Neo swap. The server now takes
  the drafter out of the cache budget once the two pass half of physical memory, here leaving 3,349 MiB.
- Streamed checks now transform each token's MoE input once instead of once per expert, like resident ones. In paired
  runs this saves 5–8% of GPU time at 2–8 rows.
- Metal 4 encoding didn't help streamed checks. Indirect dispatch, which lets a cache miss cancel the rest of a pass,
  costs 5–8%. Skipping it only pays when misses are rare, and 83 of 85 checks in the coding chat had at least one.

### Retraining the drafter on this model

The k4 v3 drafter learned from the pruned model's hidden states. v4 continues from it on 1,200 replies (674K tokens)
from the full model, with the v3 prompts and recipe: 1,200 steps, `--qat ane_w4 --train-selector --selector-lr-scale 0.35
--lr 4.5e-5 --frontier-boost 1.0 --tv-weight 0.25 --ce-weight 0.30 --decay-gamma 0.18 --root2-weight 0.15`. Generating
the data took 50 minutes on the M5 Max and training took 35.

v4 accepts more drafted tokens but isn't faster on the Neo, so v3 stays the recommended drafter:

| | Plain | v3 | v4 |
|---|---:|---:|---:|
| Accepted per draft, 60 held-out replies | – | 3.21 | 3.52 |
| Accepted per draft check on the Neo, standard / holdout prompts | – | 2.02 / 1.67 | 2.27 / 1.82 |
| Coding chat, mean of two runs (tok/s) | 19.7 | 21.2 | 20.6 |
| Standard prompts, 96 tokens (tok/s) | 20.3 | 22.6 | 22.2 |
| Holdout prompts, 96 tokens (tok/s) | 19.6 | 18.9 | 19.1 |

Greedy output matched plain decoding in every run. The speed differences between v3 and v4 are within run-to-run noise.
Acceptance isn't what limits drafting here, so more drafter training is unlikely to reach 30 tok/s by itself.

### Where a drafted token's time goes

Two-turn coding chat, 350 tokens each, `INK_RAM_MB=4096`, timed per pass on the Neo. Each instant counts once, as an SSD
read if one is running, then as GPU work, then as CPU:

| ms per token | GPU | SSD wait | Drafting | CPU | Total |
|---|---:|---:|---:|---:|---:|
| Plain | 45 | 4 | – | 1 | 50 |
| Drafted with v4, mean of two runs | 33 | 9 | 3 | 3 | 48 |

- **Drafting saves GPU time but doubles the SSD wait.** A plain pass misses about 3 experts and a drafted one 26–43, at
  roughly 1.2 ms each. Reads run one visit at a time, because a miss is only discovered when the GPU reaches it.
- **Few misses are recent evictions.** Only 2% had been read in the previous 5 passes and 6–9% in the previous 20.
- **Restarting after a miss costs almost no GPU time.** The cancelled remainder of a pass doesn't show up in the timings.
- **Swapping causes the worst turns.** Two of twelve fell to 13 tok/s, with 200–300 major page faults against 0–23 in the
  others. CPU time rose from 2–4 to 14 ms per token, and median draft time was about 60 ms against 20–53 elsewhere.
- **The Neo draft scheduler still isn't faster for streamed models.** It drafts far more often (2.6–3.4 tokens per pass
  against 1.5–2.1) but averaged 19.7 tok/s against 21.0 with v4, so streamed models keep the generic one.

In the fastest drafted run (22.8 tok/s), removing all SSD wait would give about 29 tok/s. Drafting at a steady 15 ms as
well would give about 30. These are upper limits from the timings, not results. Starting reads before the GPU needs
them is the largest target.

### Ways to cut the SSD wait

Baseline: about 47 ms per token with v4, 9 of them waiting on the SSD.

| Idea | SSD wait | Estimated decode | Cost |
|---|---:|---:|---|
| Prefetch predicted experts | about 6 ms | up to 23 tok/s | engine work, predictor memory |
| `TQ1_25` `gate_up`, `TQ1_5` `down` | about 6 ms | about 23 tok/s | quality, new kernels |
| `TQ1_25` everywhere | about 4 ms | about 24 tok/s | more quality, new kernels |
| Both | about 3 ms | about 25 tok/s | all of the above |

The decode figures are estimates that change only the SSD wait. Only prefetching has been built, and it gained far less
than this; see [Early reads in the engine](#early-reads-in-the-engine).

**Prefetching** (`tools/expert_prefetch_study.py`). A small network sees the drafted tokens, the three before them and the
experts used by the last 16 tokens. Replaying 60 held-out replies, with 1,777 cached experts and four tokens per pass:

| Prefetched per pass | Of those, unused | Misses left (17.4 without) |
|---:|---:|---:|
| 5.8 | 1.4 | 13.0 |
| 10.3 | 4.2 | 11.3 |
| 20.6 | 11.8 | 9.5 |

Token IDs alone avoid 21–34% of misses. Waiting to see the routes of layers 0–5 did worse, because those layers' own
misses can't be avoided any more.

**Smaller experts** (`tools/eval_full_codecs.py`). `TQ1_25` really takes 1.375 bits per weight, which makes experts 15%
smaller and fits 18% more. In the same replay misses fall 47%. Quality against the unquantized top-8 model:

| Top-4, 128 experts | KL | Same top choice | KL on code |
|---|---:|---:|---:|
| Unquantized | 0.40 | 81.2% | 0.26 |
| Q3 dense, unquantized experts | 0.46 | 79.4% | 0.33 |
| Q3 dense, `TQ1_5` (current) | 0.56 | 75.0% | 0.44 |
| `TQ1_5` `gate_up`, `TQ1_25` `down` | 0.62 | 72.8% | 0.52 |
| `TQ1_25` `gate_up`, `TQ1_5` `down` | 0.69 | 72.1% | 0.55 |
| `TQ1_25` everywhere | 0.78 | 70.9% | 0.65 |

No recovery training was applied to any row. Going from top-8 to top-4 costs more than any of the codecs.

**A larger cache** didn't work. The server reserves 747 MiB for the drafter, but its footprint is only about 138 MB
because its weights are mapped from disk. Giving 364 MiB back to the cache cut the SSD wait from 9 to 6 ms. The drafter's
pages then got evicted, median drafts went from about 25 to 35–45 ms, and decode fell from 21.4 to 19.7 tok/s.

**The original DSpark drafter** was slower than no drafter: 17.8 tok/s against 19.0 plain and 20.5 with v4. It accepts fewer
tokens, and drafts usually took 120–145 ms after a pause, against about 22 ms back to back. The `mtp.safetensors` in the
MLX checkpoint isn't a separate option: its config and tensors describe the same kind of drafter.

When benchmarking over SSH, hold the Neo awake with `caffeinate -disu`. With only `-i` it kept dropping into dark wake,
which stalled runs for minutes, and timings from those runs were up to 70% slower.

### Early reads in the engine

The engine loads `MODEL.gguf.inkr` when it exists, a 33 MB predictor written by `tools/train_expert_prefetch.py`. Before
each pass it predicts the experts, and four extra threads start reading the uncached ones. A slot becomes visible to the
GPU only after its read finishes and between command buffers, so predictions can't change output: replies matched and
`tools/check_tree_exact.cc` found no differing row. `INK_EARLY_READS=0` turns it off. Since December 28, single-token passes only read guesses of 50% and up.

Single-token passes on the Neo (4,096 MB, no drafter):

| | Misses | SSD wait | Other CPU time |
|---|---:|---:|---:|
| Off | 3.4 | 4.5 ms | 1.1 ms |
| Load above 0.35 | 2.3 | 3.1 ms | 1.4 ms |
| Load above 0.1 | 1.6 | 2.4 ms | 1.4 ms |

About 77% of the experts loaded at 0.35 were used. Passes with several tokens got slower at 0.1, so they use 0.35. The
overall gain is small, because the wait is small once decoding is mostly single-token. Two-turn coding chat, 200 tokens a
turn, four interleaved runs each:

| | Off | On |
|---|---:|---:|
| Plain | 18.8 tok/s | 19.1 tok/s |
| Suffix copying only (`--suffix`) | 23.0 tok/s | 23.3 tok/s |

GPU time drifted by about 4 ms per token between runs, so a gain this size only shows up in interleaved runs. An expert
that finishes loading in the middle of a command buffer still causes a restart, because the slot map can't safely change
while kernels read it.

### Suffix copying without a neural drafter

`--suffix` drafts by copying from the prompt and reply, and needs almost no memory, so the 747 MiB drafter reserve goes to
the expert cache. In the same chat at 350 tokens a turn it ran at 21.1–23.1 tok/s, against 19.1–21.9 with the v3 drafter
(which also uses suffix copying) and 18.4–20.2 plain. This is one chat whose second turn revises the first, which suits
copying; text with little repetition will gain less.

### Where the GPU time goes

`INK_PROFILE=1 ink-tool bench`, 32 plain tokens. Profiling runs each kernel alone and nearly doubles GPU time (76 ms per
token against about 42–46), so only the shares are useful:

| | Share |
|---|---:|
| Dense projections (`mvs_q3_rp`) | 39% |
| Expert `gate_up` | 26% |
| Expert `down` | 12% |
| Output head screen | 7% |
| Everything else | 16% |

30 tok/s needs the whole token in 33 ms, so without drafting most of the saving has to come from these kernels.

Switching one kernel off at a time in real passes gives costs in place, from a 43.1 ms GPU baseline: dense projections
16.9 ms, `gate_up` 10.6, `down` 5.0, output head 3.0, and about 6.6 for all the small kernels together.

### Faster expert kernels

Each token reads about 1.1 GB of weights (650 MB dense, 310 MB experts, 138 MB output head), which is about 18 ms at 60 GB/s.
The dense kernel already runs at the speed of a plain read of the same bytes. The expert kernels didn't, so they changed:

- **Codes come from two half-words** instead of one or two full words, so every lane does the same loads.
- **Four rows are interleaved by half-word** in the sidecar, so one load fetches the same position for all four.
- **Several groups of four rows share each input load.** In isolation `gate_up` fell from 189 to 126 µs and `down` from 94
  to 66 µs.
- **Router weights are kept as bf16.** The published values are bf16 stored as F32, so this is lossless. It halves their
  57 MB per token but saved only about 0.3 ms, within noise.

Same coding chat, 150 tokens a turn, four interleaved chats per row (two for the old sidecar), `INK_RAM_MB=4096`:

| tok/s | Before | After | After, old sidecar |
|---|---:|---:|---:|
| Plain | 20.6 | 23.1 | not run |
| `--suffix` | 24.1 | 27.7 | 25.3 |

The second turn, which revises the first, reaches 30–31 tok/s with `--suffix`. Replies, logits, prefill caches and every
row of multi-token passes are identical to before, at 4 GiB and, for multi-token passes, at 2 GiB.

These didn't help, or not enough to keep:

- **A concurrent encoder with explicit barriers** was 0.6–1.3 ms per token slower in all three rounds.
- **A texture-unit codebook** was slower than the threadgroup table once rows were interleaved.
- **Other row groupings for multi-token passes** were no faster than the current one.

**Heat matters as much as any of these.** The same 8-token pass took 120 ms on a cool Neo and 154 ms after three minutes
of load, and plain passes drift by about 4 ms. Compare builds only in interleaved runs.

### A smaller dense format

The dense projections are limited by bytes, so only fewer bytes speed them up. `Q3_1` spends a quarter of its 4.0 bpw on
scales. `T3` (`ink-tool pack --dense t3`) stores them at 3.125 bpw with a trellis like the experts', which frees 69 MB for
the expert cache. Columns are first scaled by activation size.

| On the Neo, identical tokens | `q3` | `t3` | Saved |
|---|---:|---:|---:|
| Plain decode, GPU (ms/token) | 35.0 | 33.0 | 2.0 ± 0.4 (22 runs each) |
| Plain decode, wall (ms/token) | 43.4 | 41.7 | 1.6 ± 1.1 |
| 4-token draft pass, GPU (ms) | 83 | 76 | 7 |
| 8-token draft pass, GPU (ms) | 147 | 125 | 22 |

- Wall time is noisy: two of the eleven interleaved blocks ran slower with `t3`, one of them by 7.6 ms with normal GPU time.
- In isolation the kernel saves 35 µs per projection. Preparing the inputs in separate dispatches gives some of it back.
- Prefill speed is the same within noise, at 1,024 tokens with the ANE and at 500 without it.
- Server replies differ between the formats, so their speeds aren't directly comparable. On one two-turn chat, `t3` ran at
  24.3 against 23.9 tok/s plain, and 25.9 against 27.0 with suffix drafting, where the other reply was easier to draft.
- On an M5 Max, `t3` decodes about 5% slower than `q3`. Use it only where memory bandwidth is the limit.
- 2.625 bpw made the kernel little or no faster.

`tools/eval_dense_trellis.py` compares KL against the unquantized top-8 model, with unquantized experts and top-4:

| Dense weights | Yardstick KL | Held-out calibration KL |
|---|---:|---:|
| Original 4-bit | 0.405 | 0.295 |
| `Q3_1` | 0.464 | 0.371 |
| Trellis | 0.500 | 0.396 |
| `T3`: trellis, columns scaled by activation size | 0.486 | 0.364 |

- `T3` is level with `Q3_1` on one set (−0.006 ± 0.005) and worse on the other (+0.022 ± 0.008).
- With `TQ1_5` experts, KL was equal on code (0.448), lower on prose (0.554 against 0.575) and higher on JSON (0.327
  against 0.313), math (0.335 against 0.311) and tool traces (1.13 against 1.09).
- Both pass all 28 coding and automation runs (14 tasks, 2 seeds). Those tasks saturate, so they can't show a small loss.

Draft passes still match single-token decode bit for bit. `tools/dense_trellis.py` regenerates the codebook and the
activation file, and its `check` command decodes a sidecar independently of the engine.

### What limits it now

A coding chat with `t3`, 150 tokens a turn, `INK_RAM_MB=4096`, on a warm Neo. This averages eight 32-token windows; one that
spanned the gap between the two replies is left out.

| Plain decode | ms/token |
|---|---:|
| GPU | 35.8 |
| GPU idle after an expert miss (2.4 restarts per token) | 2.3 |
| Encoding, cache bookkeeping, GPU launch and wake-up | 1.8 |
| Whole token (the parts overlap slightly) | 39.6 |

- **There is no hidden waste of several milliseconds on the CPU side.** `ink-tool bench` makes it look that way: its
  tokens fill the output head's shortlist with 1,536 rows, which costs about 2.8 ms, where real text needs 1–9 rows.
- **Indirect dispatches are free.** Replacing them all with direct ones changed GPU time by 0.4 ms, within the drift.
- **Heat is the largest effect.** Back-to-back `bench` runs went from 31 to 39 ms of GPU time per token within about a minute.

`tools/neo_kernel_probe` separates the limits of the dense kernel, per 8,664-row projection (10th percentile, to skip
throttled runs):

| µs | Whole kernel | Arithmetic only | Memory only |
|---|---:|---:|---:|
| `T3`, 3.125 bpw | 177 | 172 | 152 |
| 2-bit trellis, 2.125 bpw | 135 | 128 | not run |
| Plain 2-bit codes, 2.125 bpw | 105 | 100 | not run |

`T3` is close to both limits, so tuning its kernel can't gain much. Plain 2-bit codes reduce both, because they need no
table lookups. `tools/eval_dense_trellis.py --two-bit` measures what 2 bits cost in quality, as KL added to `T3`:

| Moved to 2 bits | Yardstick | Held-out calibration |
|---|---:|---:|
| `gate`, trellis | +0.004 ± 0.008 | −0.017 ± 0.017 |
| `q` and `gate`, trellis | +0.081 ± 0.010 | +0.023 ± 0.014 |
| Everything, trellis | +0.239 ± 0.022 | +0.159 ± 0.021 |
| `gate`, plain | +0.061 ± 0.007 | +0.023 ± 0.009 |
| `q`, plain | +0.081 ± 0.009 | +0.058 ± 0.015 |
| `k` and `v`, plain | +0.141 ± 0.011 | +0.106 ± 0.012 |
| Output projection, plain | +0.174 ± 0.014 | +0.125 ± 0.018 |
| Everything, plain | +0.357 ± 0.024 | +0.265 ± 0.030 |

Expected savings per token, scaling the 14.9 ms of dense time by the probe and then by 0.8, because isolated
kernels have overstated savings before:

| | Saves | Needs |
|---|---:|---|
| Trellis on `gate` only | 0.7 ms | A second kernel and format; no training |
| Trellis everywhere | 2.8 ms | Training to recover quality |
| Plain 2-bit everywhere | 4.8 ms | Training to recover more quality |

Only plain 2-bit everywhere comes near 33 ms on a warm Neo (about 35), and it is unusable without
training, which the next section tries.

### Output head and attention, December 28

GPU work a token fell 11% in real coding tasks on the Neo: 41.9 to 37.4 ms of wall time (medians of 300 tokens each, old and
new kernels alternating within one run, four tasks, temperature 0.6 and min-p 0.02, 3,584 MB).

| Alternating old and new, every expert treated as loaded | Old | New |
|---|---|---|
| 2,000 tokens of history, attention only | 36.5 ms | 34.4 ms |
| 2,000 tokens, output head only | 37.7 ms | 35.4 ms |
| 2,000 tokens, both | 39.0 ms | 35.1 ms |
| 6,000 tokens, both | 41.8 ms | 37.4 ms |

**Output head.** The screen read all 145 MB of 2-bit rows to find a handful of candidates. The same bits are now stored as two
planes, and `lm_sp_scan` reads only the sign plane (58 MB). Inputs are rounded to integers and split into bit planes, so 32
products take one AND and one popcount per input bit. The best 2,048 rows are then scored with both planes, and the exact rows
still come from the SSD. In 1,365 states, a quarter of them greedy and the rest sampled at temperature 1.2, the 2-bit screen's
favourite never ranked below 28th of 200,058 by sign alone.

| Head scan, median | Old | New |
|---|---|---|
| 1 token | 3.05 ms | 1.29 ms |
| 4-token draft check | 6.86 ms | 1.45 ms |
| 8-token draft check | 7.34 ms | 2.66 ms |
| 1 token, every row scored | 3.05 ms | 3.7 ms |

Greedy decoding uses the short list, and so does sampling that reaches at most 4 logits below the best token, such as our
min-p 0.02 at temperature 0.6. Wider sampling still scores every row, which is a little slower than before. Coarse 5-bit
inputs are enough for the sign scan but not for scoring: with them every sampled token fell back to reading the whole layer.
`INK_LM_ALL_ROWS=1` turns the sampled short list off and `INK_NO_LM_PLANES=1` restores the old layout.

**Attention.** `attn_split` waits at a barrier twice for every 8 keys and runs a `simd_sum` for every score. `attn_rows` gives
each thread one key, scores it for three heads, and sums values once per 256 keys: 75 to 51 us for a sliding-window visit, 151
to 80 us for a global one over 2,040 tokens, 411 to 337 us over 8,100. One template serves single tokens and draft checks. Its
sums round differently from `attn_split`, so replies can differ from older builds. `tools/check_tree_exact.cc` finds no
differing row on the Neo with prompts of 60, 1,000, 1,300 and 2,200 tokens. It needs the 4-bit cache. `INK_NO_ATT_ROWS=1` turns it off.

What didn't help, so nobody has to try it again:

- **Tables of products for the experts.** Multiply each input group by every code once, then let rows look results up. Best
  layout 135 us against 125. It does as many lookups as the wide table, and lookups are what costs.
- **Larger expert threadgroups**, to build the lookup table fewer times: 136 against 127 us for gate/up, 66 to 72 against 68 for down.
- **Direct instead of indirect dispatches, or a concurrent encoder with explicit barriers:** no difference with every expert loaded.
- **Attention without staging** (each simdgroup reads its own keys): 40 against 35 ms a token. **Skipping values with tiny
  weights:** 36 to 38 against 32 to 33 ms.

What is left, in time a token on a short history (about 26 ms): dense layers 7.5 ms, which is what reading their 345 MB takes.
Experts about 12.5 ms against 7 ms to read them; the rest is decoding the trellis codes, so only a different weight format
would get it back. About 5 ms is spread over some 800 small steps that wait for each other.

To compare kernels, alternate them token by token: `tools/neo_kernel_probe/ab_patch.py` adds that to a scratch copy of the
engine. Whole runs vary by more than 5 ms with heat and SSD reads.

### An expert format made of XORs, December 28

Not in the engine. `TQ1_5` turns every 12-bit window into four weights through a table, one lookup per 4 weights. The same kind of
trellis can be built from XORs only: 192 stored bits per 128 weights expand into two or three bit planes, 32 weights per
instruction, and AND plus popcount multiplies them with inputs rounded to 4-6 bits, as in the output head. The size stays 1.625 bits.

| Neo, four experts, median (10th percentile) | Gate and up | Down | Weight error, real weights |
|---|---:|---:|---:|
| `TQ1_5` today | 126 (124) us | 72 (66) us | 8.38 dB |
| XOR, 3 planes, 512 states, 6/5/4-bit inputs | 109 (105) | 56 (56) | 8.04 |
| XOR, 2 planes, 64 states, 4-bit inputs | 100 (96) | 57 (51) | 7.56 |
| Sign plane only | 75 (67) | 36 (34) | 3.3-4.0 |
| Reading the bytes only | 98 (92) | 51 (46) | |

- **It saves about 1.5 ms a token with three planes, 2 ms with two** (48 visits), not the 5 ms that the gap to raw memory speed
  suggested. Reading experts at 1.625 bits takes about 7 ms in these kernels, so further gains need fewer bytes.
- Rounding inputs to 5 bits costs 0.05-0.1 dB, 4 bits about 0.25 dB. `TQ1_25` is 6.94 dB. KL for the new codes wasn't measured.
- These timings use random weights and leave out the pass that rounds the inputs. There is no packer or engine path yet.
- Codes whose top plane is stored as is would let signs stay in RAM and the rest (0.5 bits) come from the SSD. The ones found so
  far reach 6.9-7.5 dB on real weights against 7.8-8.0 on Gaussian samples. The circular encoder is the first suspect.

`tools/xor_trellis`: `search.py` finds codes on the GPU, `codec.py` compresses with any code or table (`FORMATS` in `formats.py`),
`quality.py` scores a format in the full model, and `kernels.py` writes kernels for `tools/neo_kernel_probe`. With that encoder,
codes with plain sign bits reach 8.0 dB, so the 6.9-7.5 above came from the first encoder.

### Smaller experts, December 28

Compressing all experts takes 0.5 to 4 minutes on the M5 Max, so sizes were compared in the full model instead of by weight error.
Two bit planes, one-byte scales, Neo S2 dense weights, top 4. Tasks are 50 automation and coding tasks with seeds 42 to 44, run on the M5
with the experts unpacked into a 4-bit GGUF, so they test the weights and not the new kernels. The engine runs both sizes since [December 29](#1-and-125-bit-experts-in-the-engine).

| Experts | Bits | All 3,072 | Neo, one visit | Misses a token, 3.1 / 1.6 GB | KL, code / harness | Tasks |
|---|---:|---:|---:|---:|---:|---:|
| `TQ1_5` | 1.625 | 5.0 GB | 192 us | 4.0 / 21 | 0.053 / 0.115 | 149 of 150 |
| 1.25, healed | 1.315 | 4.0 GB | 143 us | 1.5 / 16 | 0.065 / 0.139 | 148 |
| 1.0 gate and up, 1.25 down, healed | 1.148 | 3.5 GB | about 129 us | 0.4 / 12 | 0.067 / 0.142 | 145 |
| 1.0, healed | 1.065 | 3.3 GB | 124 us | 0.03 / 10 | 0.068 / 0.149 | 140 |
| 1.0, before healing | 1.065 | 3.3 GB | 124 us | 0.02 / 9 | 0.080 / 0.211 | not run |

- KL is against the unquantized top-8 model. Original experts score 0.059 / 0.115 with the same dense weights, which were trained
  with `TQ1_5` in place. Misses come from a least-recently-used replay without early reads. Neo times are probe medians for gate, up
  and down of four experts, including input rounding, with random weights.
- **Healing** retrained the dense weights around the 1-bit experts for 160 steps (45 minutes, 72 GB). All healed rows use those weights.
- **Calibration matters at 1 bit and not at 1.6.** Weighting errors by real inputs, and letting later blocks absorb earlier blocks' errors,
  cut the 1-bit code KL from 0.148 to 0.076. On `TQ1_5` it raised KL slightly.
- **More bits for a few experts** helps, but choosing them by measured error didn't: 300 chosen and 300 random experts at 1.25 bits gave
  the same KL (0.0666 and 0.0662 on code).

**Healed for a night (December 29).** Dense weights retrained for each size, starting from the 160-step ones: 1,000 steps at 1 bit (4.5 hours)
and 700 at 1.25 (2.6 hours). Tasks are the same 50 with seeds 42 to 47, 300 tries each.

| Experts | KL, code / harness / chat / mixed | Tasks | Tokens | Median a try | Misses a token, 3.1 / 1.6 GB |
|---|---|---:|---:|---:|---:|
| `TQ1_5` | 0.053 / 0.115 / 0.271 / 0.362 | 298 of 300 | 91,737 | 279 | 4.0 / 21 |
| 1.25, 1.315 bits | 0.045 / 0.121 / 0.306 / 0.411 | 298 | 107,886 | 315 | 1.4 / 15 |
| 1.0, 1.065 bits | 0.044 / 0.133 / 0.357 / 0.480 | 291 | 108,093 | 284 | 0.03 / 9 |

- Healing was still improving the scores when it stopped. The lower code KL than `TQ1_5` is not a win for the format: `TQ1_5`'s dense
  weights were trained for fewer steps.
- **Both write about 18% more tokens**, which cancels their 6 to 9% saving in GPU time a token on an average task. At 1 bit it
  is a few tasks with very long thoughts (a typical try is as long as today's). At 1.25 bits most tasks are somewhat longer.
  By task, the ratio to `TQ1_5` is 1.21 (95% interval 1.02 to 1.43) and 1.17 (1.05 to 1.27), on the 234 tries with saved traces.
- 4 of the 9 failures at 1 bit are `code_defaults`, where it rereads two files instead of editing them. `TQ1_5` failed it once too.
- One failure was partly the harness's: an edit sent to `eval_python` ran as code, did nothing and reported success. Fixed. It happened in
  3 of 5,359 calls, so it does not explain the difference.
- The weights are `training_data/dense_2bit/night_q10.s2w` and `night_q125.s2w`, on the M5 only.

### 1 and 1.25-bit experts in the engine

Both healed sizes run in every path: single tokens, draft checks, GPU prompt passes, and the Neural Engine's share of prompts. The packed
file replaces only the `.inkx`. The GGUF stays the `TQ1_5` one, whose expert shapes still describe the model.

    quality.py score q10+c --pack --dense=dense_2bit/night_q10.s2w      # experts_q10+c.inkq, the stored bits, 2 to 5 minutes
    ink-tool pack MODEL.gguf --dense s2 --dense-weights night_q10.s2w --experts experts_q10+c.inkq    # 4.25 GB at 1.25 bits, 3.5 GB at 1

**On the Neo, real agent work.** 8 runtime tasks with seeds 42 and 43, server on the Neo, other apps open, runs interleaved:

| Memory limit | Experts | Reply tokens/s | A pass | New prompt tokens/s | Tokens written | Time, 16 tasks | Passed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3,584 MB | `TQ1_5` | 27.0 | 60.2 ms | 80 | 4,994 | 310 s | 16 |
| | 1.25 | 35.0 | 44.0 ms | 90 | 6,015 | 298 s | 15 |
| | 1.0 | 38.3 | 43.8 ms | 98 | 7,826 | 338 s | 16 |
| 2,560 MB | `TQ1_5` | 21.3 | 70.7 ms | 83 | 5,662 | 372 s | 15 |
| | 1.25 | 26.9 | 57.1 ms | 104 | 6,251 | 348 s | 16 |
| | 1.0 | **34.6** | 45.0 ms | 120 | 6,623 | 296 s | 15 |
| 2,048 MB | `TQ1_5` | 17.2 | 87.2 ms | 73 | 6,399 | 501 s | 15 |
| | 1.25 | 22.5 | 67.8 ms | 92 | 5,972 | 386 s | 16 |
| | 1.0 | 24.7 | 60.7 ms | 104 | 6,948 | 391 s | 16 |

- **Writing is 30 to 60% faster**, much more than the 6 to 9% of GPU time the kernels save. The rest is fewer experts read from the SSD.
- **With 3.5 GB the tasks take as long as before**, since both write more. From 2.5 GB down they finish sooner. Two seeds of 8 tasks are too
  few to rank sizes by total time: how much a try writes varies more than the speed. The speeds repeat within a few percent.
- `TQ1_5` also has a trained early-read predictor (`.inkr`) and the other two don't.
- **On the M5, all 50 tasks with seeds 42 to 44:** 148 of 150 at 1 bit and 145 at 1.25, no failed requests. The 4-bit stand-ins above got
  291 and 298 of 300, so 1.25's lead there didn't repeat. The difference between the sizes is within noise.

**Long prompts, 2,048 tokens, cold.** 12.7 to 13.4 s for both new sizes at 3,584 MB. `TQ1_5` took 15.4 to 20.5 s there, but 11.3 s with a
2,048 MB limit: filling 3.1 GB of cache first pushes other apps out. For the same reason the engine no longer keeps every 1-bit expert resident
on an 8 GB Mac, although they fit under the limit. That took 19 to 26 s, with about 4 GB swapped.

**The Neural Engine does its part.** It takes about 80% of the expert work in a 2,048-token prompt, as with `TQ1_5`. The GPU unpacks experts to
8-bit rows for it, undoing the rotation and column scales. Leaving experts on the GPU took 14.2 s instead of 12.0 s at 1.25 bits.

| KL to the unquantized model, code / harness | One token at a time | GPU prompt passes | With the Neural Engine |
|---|---:|---:|---:|
| `TQ1_5` | 0.0219 / 0.0818 | 0.0215 / 0.0830 | 0.0209 / 0.0792 |
| 1.25 | 0.0143 / 0.0738 | 0.0144 / 0.0712 | 0.0140 / 0.0726 |
| 1.0 | 0.0127 / 0.0799 | 0.0128 / 0.0799 | 0.0120 / 0.0830 |

Measured on the M5 and its Neural Engine, on the beginnings of texts (`tools/xor_trellis/engine_kl.py`). Compare within the table only.

**`check_neo_prefill.py` on another Mac** stops with a missing ANE graph. That is not a fault: the engine turns the Neural Engine on by itself
only on an A18 Pro. On the M5, prompts run on the GPU unless `engine_kl.py --by ane` or the `INK_ANE_*` settings ask for it, so **task runs on
the M5 don't cover the Neo's prompt path**. On the Neo the check passes for all three sizes.

How it works:

- A unit is four rows: a scale byte per row and block of 128, then the stored bits. The two signs of each weight are XORs of rotated words of them.
  An expert ends with one inverse scale per column. The kernels round inputs to 5 bits, and take popcounts of XORed bit planes.
- Up to 8 tokens share the unpacked weights. All GPU paths run the same row code, so draft checks match single tokens bit for bit
  (`check_tree_exact.cc`, M5 and Neo, with cache misses). `tools/xor_trellis/check.py` compares packed bits with the trained weights (44.8 dB, the
  8-bit rounding of the saved ones) and the kernels with a plain product (22 dB, from the 5-bit inputs).
- Saved contexts are tied to the exact weights, so one size refuses another's, except between a model and its `--helper`.

**What a bare `ink-server` runs** depends on the Mac. It stops with instructions if that model isn't in `models/` (or `$INK_MODELS_DIR`), or if the
`.inkx` with the 1-bit experts is missing.

| Memory | Setup | Model | Settings |
|---|---|---|---|
| under 16 GB | `8gb` | `Full-X100-k4`, 1-bit experts | 2,560 MB, one slot, 16,384 tokens, S2 |
| 16 to 31 GB | `16gb` | `AD-IQ2_M` | four slots, 32,768 tokens, `--suffix` |
| 32 GB and up | `32gb` | `AD-Q4_K` | the same |

- `--setup` picks another row. **`ink-server --setup 8gb` on the M5 is the way to try Neo changes there:** same model, memory limit and settings, and prompts
  of 320 tokens and up use the Neural Engine, which that chip doesn't do by itself. Speed still has to be measured on the Neo.
- Flags, `INK_RAM_MB` and a model path override the row. The 16 GB row follows the model's size and has not been run on such a Mac.
- On an A-series chip the `8gb` setup leaves suffix drafting off. With it the 1-bit model wrote 32.2 tokens/s instead of 31.2 (16 tasks each).
- `TQ1_5` is no longer a setup. Its GGUF is still the base that 1 and 1.25-bit experts are packed on. Compare quality with the standard models.

**Making prompts faster.** On the Neo, `INK_RAM_MB=2560`, 2-bit dense, before and after in alternating runs:

| Prompt | Before | After |
|---|---:|---:|
| 2,048 tokens, 1-bit | 10.9, 11.1 s | 8.1, 7.2 s |
| 2,048 tokens, 1.25-bit | 11.5, 12.0 s | 7.4, 7.4 s |
| 700 tokens, 1-bit | 4.9, 5.2 s | 2.9, 3.0 s |
| Server, 1,837 tokens, 1-bit | 10.8, 11.2, 11.0 s | 7.3, 7.3, 7.4 s |

- **Unpacking for the Neural Engine took 640 µs an expert, now about 300.** Gate and up weights stay rotated and the inputs are rotated
  instead, as `TQ1_5` does on the GPU (420 to 175 µs, of which about 110 is writing the 5.3 MB). Down does its rotation in half
  precision (221 to 122 µs).
- **Passes of 1,025 to 2,048 tokens unpack each expert once, not once per 1,024 tokens.** Both groups run attention first, then go through the
  layer's experts together. `act` and `z` hold four slots a token instead of eight, so this costs about 10 MB. `INK_PF_JOINT=0` turns it off.
- **The Neural Engine takes 92% of the expert work in those passes, up from 81%**, with up to 64 experts a visit instead of 36.
- **GPU tiles.** Two tokens at once took twice as long as one after the other (53 and 23 µs), so they now run one by one. Down runs its
  8-token tiles as two halves.
- **Reply kernels stay as they are.** One token through four experts takes 79 + 43 µs. Just reading those weights takes 58 + 31. Wider loads, 16-bit
  counters and sharing the input split between threadgroups gained nothing there, and carry-save adders ran out of registers (5 times slower on tiles).

KL is unchanged (Neural Engine: 1-bit .0122/.0824, 1.25-bit .0136/.0715). With all experts sent one way, caches are byte-identical with and
without joined groups. `check_neo_prefill.py --experts ane|gpu` compares with 512-token passes. Its `ane` mode needs lengths whose last pass isn't
short, such as 2,048: short last passes use other kernels. `tools/neo_kernel_probe/xor_experts.mm` times the kernels.

**Attention in prompts.** Attention took a third of the GPU's time in a 2,048-token pass. These kernels run when `INK_PF_ATTN=fast`, the default on
the Neo. Per-kernel totals for 2,048 tokens there:

| | Before | After |
|---|---:|---:|
| Attention | 1,385 ms | 922 ms |
| Query, key and value preparation | 496 ms | 121 ms |
| Position scores | (in the line above) | 90 ms |
| Unpacking the context | (in the first line) | 64 ms |
| **Together** | **1,881 ms** | **1,197 ms** |

A whole 2,048-token prompt, with the Neural Engine, in four alternating pairs: 7.2, 7.4, 7.7 and 12.1 s before (the slowest was the first
run of the session), 6.6, 6.9, 7.3 and 7.7 s after. GPU work fell from 6.1 to 5.6 s. 10,000 tokens, one run each: 47.3 to 41.3 s.

- **Keys and values are unpacked once a slice** (`pf_kv_window`), not again for every 64 queries and each of the three query heads that share them.
  The window holds up to 6,144 tokens (24 MB). Global layers past that unpack their own, as before.
- **Position scores are one matrix product** in half precision (`pf_rel`): 0.4 ms a slice, down from 2.3. Halving that table saves the 24 MB back.
- **The softmax rescales its sums only when a score passes the reference by 2^11**, not at every new maximum. Scores stay in full precision.
- Slower or no better: plain 8x8 matrix tiles (2.3 times slower), 128 queries at a time, 128 keys at a time.

On a 7,000-token text, KL against full-precision attention averages lower than the old kernel's in every range. Against the unquantized model it is
unchanged. `tools/neo_kernel_probe/prefill_attention.mm` times the kernels.

**On an M5 Max, fully in memory.** The kernels above were made for the Neo's few GPU cores. With 40 cores most of the time went to waiting for
memory: a thread asked for a block of its row, waited, then asked for the next, up to 18 times. Both engines from a cool start, `bench` on this
repository's documents:

| tok/s | Neo's kernels | M5 kernels |
|---|---:|---:|
| Prompt of 4,000 tokens, GPU time | 1,690 | 3,510 |
| The same, wall time with first use of the weights | 1,535 | 2,890 |
| Replies, one stream | 128 | 165 |
| Replies, four streams together | 265 | 360 |

- **Replies (`INK_WIDE_GPU`):** more threads share a row, so its blocks are fetched at the same time. Four lanes share an expert row, four SIMD groups a
  router or controller row, and attention for one token uses 16 SIMD groups. On by itself for models fully in memory with 30 or more GPU cores. It
  also takes the 2-bit model from 104 to 114 tok/s and does nothing for the 4-bit one. Fetching several blocks ahead in one thread was slower.
- **Prompts (`INK_XOR_TC`):** passes of 64 tokens and up unpack experts to half precision and multiply on the M5's matrix units. Inputs are not
  rounded to 5 bits there. Prompts with an adapter keep the old kernels. With this on, `INK_PF=fast` is the default.
- **Memory:** 3.6 GB of mapped weights plus 0.95 GB for one conversation of a few thousand tokens, so 4.6 GB in all. A server with three
  conversations uses 1.3 GB plus the weights.
- **Under sustained load** the machine slows down by a third within a few minutes: 2,000 tok/s for prompts and 135 for replies.
- **Accuracy:** KL to the unquantized model is 0.0215 code and 0.0967 harness in prompts (0.0221 and 0.0951 before). Drafts still match single
  tokens bit for bit. The 50 tasks: 293 of 300 with seeds 42 to 47, and 148 of 150 on seeds 45 to 47 for both the new and the old kernels.
- **The Neo and `--setup 8gb` don't change.** Streamed models keep the Neo's kernels, and their logits are bit-identical to the engine before.
- `INK_WIDE_GPU=0 INK_XOR_TC=0 INK_PF=exact` gives the old behavior. `INK_PREFILL_CHUNK` only affects evaluation passes; prompts use `INK_PF_CHUNK`,
  and sizes of 512 to 2,048 take the same time.

**Healing overnight.** `tools/xor_trellis/heal_night.sh` continues from the last night's weights with a new text order, trains for a given number of
hours, scores, packs a new `.inkx` beside the current one, and runs the 50 tasks with three seeds through the engine. It replaces nothing in use.

    nohup zsh tools/xor_trellis/heal_night.sh q10 4.5 q125 4.5 > /dev/null &     # needs 75 GB of memory; results in eval_runs/xor_trellis/heal.log

### Experts of different sizes in the engine

The healed mix `U26` runs on the Neo: 1,079 experts of 1 bit, 599 of 1.25, 1,036 of 1.5, 158 of 2, and 200 removed. It works in every path of
the section above. `-Full-U26-` in the file name selects it.

    mix_experts.py mixes/neo_26.json experts_mix_u26.inkm          # collects the packed formats, 4.0 GB
    mix_gguf.py HEALED-Q4_K.gguf Inkling-2-Mini-Full-TQ15-k4.gguf Inkling-2-Mini-Full-U26-k4.gguf
    ink-tool pack Inkling-2-Mini-Full-U26-k4.gguf --dense q4 --experts experts_mix_u26.inkm

**The dense format decides the speed, not the experts.** Neo, `INK_RAM_MB=2560`, other apps open, the same 900-token prompt and 400 given
tokens for every model (`tools/check_forced_decode.cc`), with the server's sampling window:

| Experts | Dense | Runs | Reply tokens/s | GPU per token |
|---|---|---:|---:|---:|
| U26 | 4-bit | 2 | 16.7 to 18.2 | 39.6 ms |
| 1.25 | 4-bit | 2 | 18.2 to 18.6 | 37.0 ms |
| U26 | 2-bit, borrowed | 3 | 24.3 to 25.5 | 29.7 ms |
| 1.25 | 2-bit | 7 | 24.4 to 25.7 | 27.2 ms |
| 1.25, stored in the mixed format | 2-bit | 3 | 25.0 to 25.4 | 27.1 ms |
| 1.0 | 2-bit | 2 | 30.2 to 30.5 | 26.6 ms |

- **One kernel for all four sizes costs nothing.** The last 1.25 row is the same weights through it, with the same output bit for bit.
- U26 was healed with 4-bit dense weights. The 2-bit ones here are the 1.25-bit model's (`night_q125.s2w`), not trained for U26, and **they ruin its
  coding**. Serve U26 with 4-bit dense, or with the mix in "Which dense weights need 4 bits".
  Training 2-bit weights for U26 didn't fix this (below).

**Which dense weights U26 can use.** 120 answers to `coding_questions.py` on the M5, except where noted. The Neo speeds are two runs each in one
session, slower than the table above for all formats:

| Dense weights | Coding questions passed | Tokens each | Neo reply tokens/s |
|---|---:|---:|---:|
| 4-bit | **100 of 120 (83%)** | 635 | 17.0 to 17.3 |
| `T3`, 3.125 bits | 97 of 120 (81%) | 698 | 18.9 |
| `Q3_1`, 4 bits with scales | 88 of 120 (73%) | 834 | 17.9 |
| 2-bit, U26's own rounded without training (`round_dense.py`) | 59 of 120 (49%) | 2,088 | as below |
| 2-bit, trained for U26, six versions pooled (Mac mini) | 163 of 360 (45%) | 918 | as below |
| 2-bit, the 1.25-bit model's trained ones | 25 of 60 (42%, on the Neo, stopped early) | | 22.5 |

- Rounding without training is no way out: half the answers are wrong and three times as long.
- **Training the 2-bit weights with U26's experts in place didn't help coding.** Two hours, about 510 steps, 60 answers per version: 29 passed before
  training, then 29, 27, 28, 28, 28 and 23 (steps 80 to 480). Answers shrank from 2,593 to 665-1,157 tokens. The stop rule ended the run early,
  with the learning rate still at three quarters of its peak, so a full 5-hour run is untested.
- It did bring the engine's KL down, from 0.0836 / 0.1214 rounded to 0.0551 / 0.1020 at step 480. On code that is closer than 4-bit dense, which
  passes nearly twice as many questions. The export is therefore sound, and KL can't choose between dense formats.
- The 3-bit formats are safe or nearly so, but gain only 1 to 2 tokens/s. `T3` against 4-bit is within noise on quality.
- All failures of the 2-bit run on the Neo also fail when graded again with Python 3.11 and 3.15.
- With 4-bit dense, 300 tokens decoded on the Neo match the M5's narrow kernels bit for bit.
- `T3` decoded to nonsense on the M5 with its wide kernels, in older builds too. Its threads fill a lookup table together, and the wide kernel has half as many, so
  half the table was never written. Fixed: 1.956 loss per token on 96 tokens, as with `INK_WIDE_GPU=0`, against 5.318 before. The Neo and M4 never ran it.

| KL to the unquantized model, code / harness | One token at a time | GPU prompt passes | With the Neural Engine |
|---|---:|---:|---:|
| the 4-bit stand-in that was evaluated | 0.0612 / 0.0670 | 0.0721 / 0.0651 | |
| U26, 4-bit dense | 0.0599 / 0.0650 | 0.0624 / 0.0665 | 0.0631 / 0.0636 |
| U26, 2-bit dense | | 0.0211 / 0.0729 | |

Low KL here does not mean good coding: the 2-bit row has the best code score and fails most coding questions. So does the 1.25-bit model (0.0146).

How it works:

- An expert is 4, 5, 6 or 8 pieces of 270,336 bytes, for 1, 1.25, 1.5 or 2 bits. Pieces need not be neighbours in the cache, so any free ones
  will do and eviction leaves no gaps. The cache's first piece is a table that lists the pieces of each expert.
- 1.5 and 2-bit experts have three bit planes instead of two. `tools/xor_trellis/check.py` covers all four sizes.
- Streamed and resident runs match bit for bit, also with evictions and after the cache was shrunk and grown (M5).
- **Draft checks match single tokens bit for bit only with 2-bit dense weights.** With 4-bit ones rounding differs, for the 1.25-bit model and older
  builds too.
- These files always use the standard eviction policy, and have no early-read predictor.

### Training for plain 2-bit weights

`tools/train_dense_2bit.py` trains the dense weights as plain 2-bit codes, with experts and routers frozen, to match the
unquantized top-8 model's predictions with top-4 routing. The pilot ran 400 steps of four texts (about 850,000 tokens of
chats and calibration texts), which took 40 minutes and 53 GB on the M5 Max. The control is the same training without rounding.

KL against the unquantized top-8 model, lower is better. ± is the standard error of the difference from `T3`:

| | General | Calibration | Chat | Verified traces | Harness runs |
|---|---:|---:|---:|---:|---:|
| Texts | 20 | 9 | 17 | 26 | 12 |
| Original dense weights | 0.270 | 0.242 | 0.247 | 0.066 | 0.078 |
| `T3` | 0.309 | 0.285 | 0.281 | 0.090 | 0.106 |
| 2-bit, untrained | 0.643 | 0.586 | 0.621 | 0.265 | 0.306 |
| **2-bit, trained** | **0.226** | **0.195** | **0.236** | **0.096** | **0.122** |
| Difference from `T3` | −0.083 ± 0.013 | −0.090 ± 0.013 | −0.045 ± 0.011 | +0.007 ± 0.007 | +0.016 ± 0.006 |
| Control, trained without rounding | 0.176 | 0.143 | 0.187 | 0.078 | 0.097 |

- **The pass mark, set beforehand, was at most +0.05 over `T3`.** Every set meets it.
- **Two bits still cost something.** The trained 2-bit model is 0.05 worse than the control on general text and 0.02–0.025
  worse on tool use. Most of the gain over `T3` comes from training itself, which would probably help `T3` too.
- **Tool use gains least.** The training mix had few tool traces, so a full run should add `verified_v3` and harness runs.
- **Expert choices don't get harder to cache.** A simulated least-recently-used cache of 2,190 experts misses 1.54 times per
  token on chats, against 1.78 for `T3`.
- **Overlapping test texts are left out.** Several test texts share passages with the training data, and three long chats are
  entirely in it. The table keeps only general, calibration and chat texts with under 5% of their 16-token runs in common.
  Tool-use columns score assistant tokens only.

These runs use the original experts, not the Neo's `TQ1_5` ones. That turned out to matter.

### Plain 2-bit weights in the engine

`--dense s2` stores the trained weights: per tensor, one inverse scale per column, then 136-byte units of 4 rows × 128 columns.

```bash
python tools/train_dense_2bit.py export --name pilot
ink-tool pack MODEL.gguf --dense s2 --dense-weights training_data/dense_2bit/pilot.s2w
```

**Speed on the Neo** (`INK_RAM_MB=4096`, interleaved runs; two coding chats of two turns each):

| | `T3` | 2-bit |
|---|---:|---:|
| Chat, no drafting | 25.1 tok/s (40.0 ms/token) | **30.2 tok/s (33.1 ms/token)** |
| GPU time per token | 35.1 ms | 29.2 ms |
| Restarts after expert misses, per token | 2.8 | 2.1 |
| Chat with suffix drafting, one chat | 28.0 tok/s | 30.8 tok/s |
| 8-token pass, GPU | 134 ms | 125 ms |
| 4-token pass, GPU | 66 ms | 66 ms |
| Prefill of 1,024 tokens, GPU | 3.2 s | 3.2 s |

The two models write different replies, so part of the gain may come from the text. Draft passes match single-token decode bit
for bit, also at `INK_RAM_MB=2048`. One run of that check failed on a file read and more than ten repeats passed. The likely cause
is [a race that was fixed on December 28](STALL_BUDGET.md#a-bug-these-tasks-found).

**Quality with `TQ1_5` experts.** The pilot weights lose their advantage. KL on the same texts:

| | General | Calibration | Chat | Verified traces | Harness runs |
|---|---:|---:|---:|---:|---:|
| Original dense weights, trainer | 0.384 | 0.347 | 0.414 | 0.105 | 0.123 |
| `T3`, engine | 0.452 | 0.403 | 0.473 | 0.134 | 0.149 |
| `T3`, trainer | 0.441 | 0.391 | 0.458 | 0.125 | 0.147 |
| 2-bit pilot, engine | 0.505 | 0.450 | 0.509 | 0.211 | 0.245 |
| 2-bit pilot, trainer | 0.501 | 0.446 | 0.508 | 0.211 | 0.245 |

The trainer reads the experts straight from the model file (`--experts`) and agrees with the engine, so the engine is right
and the loss comes from training against the original experts.

### Trained with the compressed experts

`tq15` continues from the pilot for 800 steps with the `TQ1_5` experts in place, on the pilot's texts plus 700 `verified_v3`
traces and the harness runs not kept for scoring (107 minutes, 71 GB).

```bash
python tools/train_dense_2bit.py score --experts MODEL.gguf   # the T3 baseline
python tools/train_dense_2bit.py train --name tq15 --experts MODEL.gguf --traces 700 --steps 800 \
    --resume training_data/dense_2bit/pilot.safetensors
```

| KL | General | Calibration | Chat | Verified traces | Harness runs |
|---|---:|---:|---:|---:|---:|
| `T3`, engine | 0.452 | 0.403 | 0.473 | 0.134 | 0.149 |
| **`tq15`, engine** | **0.354** | **0.313** | **0.377** | **0.048** | **0.115** |
| `tq15`, trainer | 0.351 | 0.308 | 0.371 | 0.048 | 0.114 |

The first three columns are the clean ones. The verified traces share templates with the training data, and 11 of the 12
harness runs come from task families that were also trained on.

**Speed on the Neo:** 29.0 tok/s without drafting against 24.9 for `T3`, and 32.5 against 28.3 with suffix drafting (one chat).
Draft passes match single-token decode.

**Coding tasks:** 22 tasks × 8 seeds on the M5. No task is in the training data.

| | Passed | Hit the turn limit | Tool errors |
|---|---:|---:|---:|
| Original model, Q4_K, top-8 | 176/176 | 0 | 59 |
| `T3` | 175/176 | 1 | 43 |
| `tq15` | 171/176 | 10 | 109 |

So lower KL did not carry over to agent behavior. Most of `tq15`'s extra errors come from one habit: after a correct edit it
imports the changed module to check it, gets the sandbox's stale import (a bug, since fixed), and keeps retrying (7 of the 10 turn limits are
`code_route`). The other failures are ordinary mistakes: a missing argument, a wrong regular expression, unsorted output. The difference in passes
could be chance; the difference in turn limits is not likely to be (p ≈ 0.01).

### Training out the repeated checks

**The sandbox was partly to blame.** `eval_python` kept a module imported before an edit, so a correct edit looked wrong when
checked. That is fixed (`ae65255`). The model should still not get stuck when a check misleads it, so `recheck` trains on such
runs: small edit-and-check tasks (`tools/eval/recheck_tasks.py`) run with the old sandbox, by the original model (passing runs
only) and by `tq15` (all runs). The unquantized model's predictions on both are the target. Half the training windows come from
these 403 runs, each with its whole earlier conversation as context; the rest is `tq15`'s own data.

```bash
python tools/train_dense_2bit.py train --name recheck --experts MODEL.gguf --traces 700 --steps 300 --lr 0.004 --scale-lr 2e-4 \
    --resume training_data/dense_2bit/tq15.safetensors --recovery training_data/recheck/train.npz --share 0.5 \
    --recovery-test training_data/recheck/test.npz    # 56 minutes of steps, 72 GB
```

| KL, trainer | General | Calibration | Chat | Verified traces | Harness runs | Stuck runs |
|---|---:|---:|---:|---:|---:|---:|
| `tq15` | 0.349 | 0.306 | 0.372 | 0.048 | 0.115 | 0.305 |
| `recheck` | 0.348 | 0.302 | 0.365 | 0.052 | 0.115 | **0.109** |

Two changes to the trainer matter for any later run. Tool output and user text no longer count in the loss: there the original
model's own predictions change with rounding (KL 1.1 against itself). And runs with fewer than 8 assistant tokens to score
are dropped: a run with none gives 0/0, which turned a first attempt's weights into NaN at step 77.

**108 new stuck-check tasks, old sandbox.** Class and package edits were never trained on.

| | Passed | Hit the turn limit | Limit on class and package edits | Turns |
|---|---:|---:|---:|---:|
| `tq15` | 87 | 27 | 16 of 36 | 8.8 |
| `recheck` | **106** | **3** | **1 of 36** | 6.9 |

**Coding tasks.** The 22 tasks from the last section, 8 seeds a row, all on the engine of December 24 22:18:

| | Sandbox | Seeds | Passed | Hit the turn limit |
|---|---|---|---:|---:|
| Original model, Q4_K, top-8 | fixed | 42–49 | 176/176 | 0 |
| `tq15` | old | 42–49 | 169/176 | 2 |
| `tq15` | fixed | 42–49 | 162/176 | 1 |
| `tq15` | fixed | 50–57 | 169/176 | 0 |
| `tq15`, `INK_PF_ATTN=f32` | fixed | 42–49 | 165/176 | 2 |
| `tq15`, `INK_PF_ATTN=f32` | fixed | 50–57 | 169/176 | 0 |
| `recheck` | old | 42–49 | 172/176 | 2 |
| `recheck` | fixed | 42–49 | 170/176 | 2 |
| `recheck` | fixed | 50–57 | 173/176 | 2 |

- **The faster prefill arithmetic does not cost passes:** 331 of 352 with it, 334 of 352 without. The 162 that raised the question
  was a low draw. Identical settings differ by up to 7 passes between seed sets, so one row of 176 cannot rank two models.
- **`recheck` is probably a little better on ordinary tasks:** 343 of 352 against 331 (p ≈ 0.04 if every run counted as
  independent, which runs of the same task are not). It is not worse.
- **On these tasks turn limits no longer separate the two,** even with the old sandbox: `tq15` hit 2 there now and 10 on
  December 24, with an older engine. The clear gain is on the stuck-check tasks.
- **The gap to the original model remains.** `code_defaults` and `code_route` make up 36 of the 59 failures.

The Neo runs `recheck` since December 25, 2026, at the speed of `tq15` (see [Build](#build)). The weights are in `training_data/dense_2bit/`, which git ignores.

### What slowed agent work

Agent replies ran at 12–14 tok/s on the Neo while the chat benchmarks reached 22–28. All of the causes were bugs or waste in our own code:

| Cause | Effect on the Neo | Fix |
|---|---|---|
| Sampling at any temperature above 0 read the whole 380 MB output layer from the SSD for every token. Only greedy decoding used the 2-bit copy in RAM, and our chat benchmarks were all greedy. | 58 ms a token | Screen with the 2-bit copy, then read exact rows for every token that could be sampled |
| When a longer draft needed a wider attention buffer, the engine also doubled its context dimension. Suffix drafts lengthen one token at a time. | 3.7 GB grew to 5.7 GB in five requests; then the GPU ran out of memory and every later request failed | Grow only the short dimension |
| The harness dropped the model's thinking from the history, although the chat template keeps it, so the server's cached copy stopped matching. | A third more prompt to read each turn | Send `reasoning_content` back |
| Follow-up prompts were split at the last message to take a checkpoint nobody used. | A second pass, about 1.5 s | Split only new conversations, or 512+ tokens |
| Each Python session compiled the 28 MB interpreter again. | 1.1–1.5 s a session, now 0.16 s | `make ink-python` compiles it once |
| Every `ink` run read the same system prompt and tools again. The disk cache never worked inside `ink`, which freed its path. | 7.3 s for the first prompt, now 1.3 s | Save that prefix in `~/Library/Caches/ink/prompts` (at most 1 GB; `INK_KV_DIR` moves it) |

Two coding tasks, `--python --native-files`, temperature 0.6, `INK_RAM_MB=3584`, with the usual apps open; every run passed:

| | Replies | Reading a tool result | New prompt tokens per turn |
|---|---:|---:|---:|
| Before (2 seeds, 14 turns) | 14.3 tok/s | 3.6 s | 166 |
| After (3 seeds, 42 turns) | **23.2 tok/s** | **1.9 s** | 86 |

- **Sampled text is unchanged.** On the M5 Max, 16 of 16 replies matched the full output layer token for token. Over 850 positions the
  best token was always right, and the largest total difference in probability was 4e-5. `INK_LM_CHECK=1` repeats this
  check on live requests. Requests with a logit bias, a penalty or a grammar still read the full layer.
- **Task results did not change:** 171 of 176 on the 22 tasks with all fixes, against 172 without the history fix and 176 with only
  that one added. This set moves by up to 7 between runs. None of the last two hit the turn limit; 2 did before.
- **Tool results took about 1.9 s for 86 tokens** at this point ([faster since](#faster-short-passes)). A pass loaded every expert,
  2.2 GB, and its GPU work alone took 1.0–1.9 s for 81–181 tokens. Passes under 256
  tokens that continue a conversation now load only the experts they use, which reads 60–78% less. The pass takes as long as before, but the
  reply after it no longer has to reload its own experts: 26.9 tok/s over 26 turns against 23.2 without. The state it leaves is identical.
  `INK_SYNC_PREFILL=0` goes back.

### Sampling without min-p

A request that set no `min_p`, which is the API's default, got half the speed: any token within 11 nats of the best could be sampled, so the
server read thousands of exact output rows from the SSD, or all of them, for every token. Our own tasks set `min_p` to 0.02 and never showed it.
Replies of 80 tokens on the Neo, 1-bit, two runs each:

| Sampling | Before | After |
|---|---:|---:|
| Temperature 1 (the API's default) | 18.2, 18.2 tok/s | 28.9, 23.4 tok/s |
| The same after a 2,800-token prompt | 19.2, 18.8 | 25.2, 24.7 |
| Temperature 0.6, top-p 0.95, min-p 0.02 (the harness) | 32.8, 33.0 | 32.8, 33.1 |

- **Only rows that can still win are read** (`race_streamed_lm`). The sampler gives each token a random bonus and takes the highest total. The bonus is
  known beforehand, so most tokens are ruled out from their 2-bit score: about 20 rows are read instead of thousands. Top-k, top-p and min-p are
  checked for the winner. `INK_LM_RACE=0` goes back.
- **The margin for the 2-bit score now fits each row.** The flat margin of 8 missed 1% of the tokens ranked 2nd to 5th, mostly the full stop, the space
  and the comma. A row's error is its own rounding error times the length of the hidden state (measured spread 1.02 times that), so the margin
  is 5 times this. The 256 worst rows stay exact in memory (0.5 MB).
- **Top-p was applied twice by the GPU sampler**, on every Mac: 0.95 acted like 0.90, and 0.5 like 0.25. Fixed, so replies with top-p are now slightly
  more varied, as asked. Earlier task results with `--top-p 0.95` really used about 0.90.
- **Check:** over 4,300 draws with 11 settings, every token matched the whole output layer with the GPU sampler. `INK_LM_CHECK=1` repeats this. Fewer than 1%
  needed the whole layer.
- Requests with a grammar, a bias, a penalty or a changing temperature still use the CPU sampler and read more, and so does a reply's first token.

### Faster short passes

A tool result of about 100 tokens took 2.1 s to read. It spreads over about 75 experts per layer visit, some four tokens each, and
the engine handled that badly:

| Cause | Fix |
|---|---|
| The expert kernels compute tiles of 8 tokens or more, so an expert with one token cost as much as one with eight. | `pf_*_tq15_few` multiply for exactly the tokens there are, like the decode kernels. Used for experts with up to 20 tokens (`INK_PF_FEW`, 0 = off) |
| The GPU waited for missing experts: 330–390 ms of an 86-token pass. | It runs the cached experts while the others load |
| The first token of a reply still read the whole output layer from the SSD. | The same screen as for the other tokens. Checkpoints keep the hidden row, so `ink_session_exact_logits` can compute the rest if a later request needs it |
| Dense tiles computed their padding rows. | Skipped |

One `gate_up` expert on its own, µs:

| Tokens | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tile kernel | 116 | 119 | 120 | 123 | 230 | 232 | 295 | 357 |
| `few` kernel | 31 | 36 | 59 | 108 | 168 | 217 | 323 | 434 |

`tools/bench_short_prefill.c`, continuing a 1,600-token session, `INK_RAM_MB=3584`, first run of each size, ms:

| Tokens | Before | After |
|---|---:|---:|
| 24 | 670 | 450 |
| 43 | 825 | 570–600 |
| 86 | 1,590 | 1,125–1,160 |
| 181 | 2,400 | 1,960–2,010 |

Two coding tasks, old and new builds alternating, temperature 0.6, usual apps open. All 16 runs passed:

| | Turns | New tokens per tool result | Reading it | Replies |
|---|---:|---:|---:|---:|
| Before, seeds 60–62 | 28 | 102 | 2.1 s | 22.6 tok/s |
| After, seeds 60–62 | 27 | 103 | **1.4 s** | 22.7 tok/s |

Seed 63 is left out because its old run took a different, longer route (166 new tokens a turn against 106).

- **Accuracy is unchanged:** KL to the original model on 18 texts of 256 tokens, in 64-token passes, is 0.3088 against 0.3105.
- **Repeated passes are still bit-identical, but different splits of one prompt no longer are.** The two kernels round differently, so
  `tools/check_neo_prefill.py` turns the new one off. It passes at 400 and 1,601 tokens.
- **What didn't help:** explicit fused multiply-adds, weights scaled in half precision, other row groupings, and mixing 16-bit and
  32-bit simdgroups. The new kernels reach about 480 billion multiply-adds a second. That style of code peaks at 620 on this GPU,
  and matrix instructions at 890.
- **What is left** of an 86-token pass is about 880 ms of GPU work and 200 ms of waiting for the SSD.

### Where agent turns go

Saved runs, labelled turn by turn. Neo times are estimated from its measured read and reply speeds, without tool time.

**Short coding and automation tasks** with today's setup: 352 runs, 1,441 turns, 347 passed, about 19 s a run.

| | How common | Estimated cost |
|---|---:|---:|
| The `[meter: ...]` line on every tool result. It is 52 of a result's 77 tokens, and the model never uses it | every result | 1.9 s a run (10%) |
| A first turn that only lists the files | 172 of 352 runs | 1.6 s (9%) |
| Checking again, re-reading an unchanged file, repeating a failed edit | 57 turns | 0.9 s (5%) |
| JSON around listings and edit confirmations | 1 in 4 results | 0.3 s (2%) |

The first two and the JSON are the harness's doing: together 3.4 s, 18%. Failed tool calls are rare, 27 of 1,249. Of those, 12 are `edit_file` with
indentation the file doesn't have, in 8 runs, where the error doesn't show what the file does contain.

The harness now leaves the meter out , lists the
files with the request, answers `edited config.json` instead of JSON, names the file in front of its text, and shows a failed edit
what the file really contains. Four of these tasks on the Neo, three seeds each, old and new alternating with the usual apps open:

| | Time per task | Turns | New tokens per tool result | Reading them |
|---|---:|---:|---:|---:|
| Before | 26.0 s | 4.8 | 98 | 1.38 s |
| After | **14.9 s** | 3.4 | 37 | **0.65 s** |

All 24 passed. These seeds were kind to the new version: over the full set turns barely changed (4.06 a run against 4.09).

- **Quality:** 171 of 176 on the full set, against 171 and 176 before. But 4 runs hit the turn limit, where none of the last 352 had.
- So the four tasks with the longest runs were repeated with 44 new seeds each: 167 of 176 passed against 170 with the old harness,
  6 hit the limit against 5, with 6% fewer turns and 2% more output. That is within chance, but a small loss can't be ruled out.
- **The stuck runs share a habit:** the model makes a coding mistake, then blames the tools (stale cache, wrong folder) instead of
  rereading its own code. That is something to train out.
- The longest of 191 long runs reached 29,000 of 32,768 tokens. The next section covers what happens when it fills up.

**Long automation tasks** (the UltraTerminal trial, 191 runs, 1,854 turns, 145 passed) used Bash, not the Python tool. Here the time
goes into thinking:

- 151 turns (8%) think for over 1,000 tokens or hit the 4,096-token limit. They hold 36% of all tokens.
- The usual cause is working through records by hand instead of writing a script, sometimes after already changing some.
- Office tasks passed 62 of 72 without such a turn and 11 of 25 with one. Harder tasks also need more thought, so this isn't all
  cause and effect.
- Failed commands are 5% of turns.

### Trimming long histories

Before, a session that outgrew the context failed on every later request with an error. Long histories are also slow. On the Neo,
in one chat per size:

| Tokens in the history | 640 | 4,300 | 8,000 | 16,000 |
|---|---:|---:|---:|---:|
| Reply speed, tok/s | 21.3 | 18.7 | 16.6 | 13.3 |

`ink` now trims the history (`Sources/InkHarness/Compaction.swift`), and says nothing about it until then:

- **During a request**, when about 85% of the context is used or replies fall below 65% of the session's first speed. It first asks
  the model for the facts it still needs, then clears old tool results. Calls, thoughts and the latest turns stay.
- **Before a new request**, when about 70% of the context is used (half at 8,192) or replies are slow. Only the earlier
  questions and answers stay.
- The start of the prompt never changes, so its cached 621 tokens still count. Everything after it is read again, so a trim aims
  for less than half of the context.
- If a trim for slow replies doesn't make them at least 25% faster, the session doesn't trim for that again. Before, it repeated
  every three turns. That happened on the Mac mini, where six tries share one server and are slow because of each other: 36 prompts of
  about 8,000 tokens were read from scratch in 25 minutes, 855 s of work. `INK_TRIM_SLOW=0` turns the speed rule off, and
  `ultraterminal_run.sh` sets it.
- `--keep-history` turns it off. Traces record `history_trims`, and `full_messages` still holds everything.

**What didn't work:**

- **Asking the model to trim.** With a `trim_history` call offered in a tool result it did so 0 of 24 times, and 4 of 12 as a
  message of its own. That would need training.
- **Relying on its thoughts.** They held 30 of 102 facts it needed later. Asked just before the trim, it wrote down 78, in 332
  tokens (about 14 s on the Neo). Free-form notes held 79 but took 1,104 tokens. `ink-server` has a request option for this,
  `response_only`: with a `response_format`, it skips thinking and tool calls without changing the prompt, so the cache still fits.
- **Earlier requests as plain questions and answers.** Without the steps between them, the model took an old request for the
  current one 14 times in 92. One message that lists them as finished, answered by "Understood. What is next?", had 0 in 92.

**Checks** on the Mac, trimming in a context of 8,192 tokens against the full history in 32,768, four seeds each:

| | Trimmed, 8k | Full history, 32k |
|---|---:|---:|
| 20 small tasks in one session | 73 of 80 | 79 of 80 |
| 24 questions, then all answers at once | 50 of 96 | 83 of 96 |
| 16 reports read in one request | 64 of 64 | 31 of 64 |

- **Small tasks:** none of the seven misses was in a request where a trim happened. An earlier build scored 76.
- **24 questions:** this result is noisy. A reply tends to list either all the sites or only the latest few, in both setups. The
  earlier build, with the same form of history, scored 84 of 96. Replaying only the last question three times per chat found 241
  of 288 answers after trims and 215 of 288 with the full history. Three other wordings of the history found 162 to 205.
- **Reports:** the first version left too much after a trim, so two of four runs trimmed 34 and 44 times and it scored 48 of 64.
  Now it takes 1 to 8 trims. A context of 8,192 stays tight: in a scripted test with three files read per step, 14 of 24 steps
  still trim (18 before). In the normal 32,768, with four files per step, it is 7 of 60.
- The 176 short coding and automation runs scored 172, and none of them trimmed.

**On the Neo**, one session of 40 small tasks in the normal context of 32,768 tokens:

| Trim between requests at | 50% | 70% (now) | never |
|---|---:|---:|---:|
| Solved | 36 of 40 | 37 of 40 | 39 of 40 |
| Trims | 2 | 1 | 0 |
| Total time | 1,109 s | 1,064 s | 965 s |
| Time spent reading | 316 s | 236 s | 138 s |
| Reply speed, tok/s | 22.5 | 20.9 | 22.6 |
| Total time without the tasks that hit the turn limit | 707 s | 790 s | 721 s |

- One run each, so the differences in score may be chance. Seven of the eight misses hit the limit of 12 turns, in all three
  setups. They took 76 to 244 s each. The eighth, after the trim at 70%, was a misspelled word in a file.
- Trimming does not make a session faster as long as it fits. Each trim costs 20 to 32 s of reading, and replies hardly slowed
  down without it (20.2 tok/s at 16,000 to 24,000 tokens), unlike in the table above.
- At 70%, the history reached 25,646 tokens before the trim at request 30, and requests 31 to 40 took 10.3 s each (15.6 s
  with the full history, 25.7 s at 50%).

With the context cut to 8,192 tokens, the app got all 16 reports right on the Neo in 347 s with four trims.
### Tasks that loop

In three sessions of 40 small tasks on the Neo, seven tasks repeated the same checks until the limit of 12 turns. They took 76 to
244 s each. There were two kinds of loop.

**Looking for a fault in the environment.** The model guessed a wrong file name, or wrote two results to the same file. Then it
suspected the working directory, a cache or a read-only copy instead of its own step. The tools gave it reasons to:

| Before | Now |
|---|---|
| `path not found or outside workspace: auto_lookup/codes.txt` | `there is no auto_lookup/codes.txt. auto_lookup has: catalog.json, order.txt`. Python's `FileNotFoundError` gets the same line. |
| Python never said which files it wrote. | `[Wrote code_version/cli.py (2 times)]` |
| `os.getcwd()` was `/`, which looked like the wrong place. | It is `/workspace`. The file tools accept that path too. |

Later requests in the same session also cited the old error, so one loop led to others.

**Thinking without end.** At low effort, almost no reply that thinks for more than about 1,000 tokens finishes. It goes back and
forth ("Hmm. Actually, maybe...") until `max_tokens`, and after being told to act it started over. One such task took 366 s.
`ink-server` now has a request option, `reasoning_budget`. At that many tokens it ends the thought, and the model continues from
there with a tool call or an answer. `ink` sends 1,500 at low effort. `--reasoning-budget N` changes it, and 0 turns it off.

**Checks:**

| | Before | Now |
|---|---:|---:|
| The seven loops replayed from the first slip, solved | 9 of 28 | 15 of 28 |
| ... of those, runs that reached the turn limit | 14 | 7 |
| Moments before a runaway thought, replies without any action | 14 of 141 | 0 of 276 |
| Four sessions of 40 tasks on the Mac, solved | 154 of 160 | 153 of 160 |
| ... tasks at the turn limit, replies cut off | 2, 3 | 0, 0 |
| 176 short runs, solved (without the budget) | 172 | 174 |
| 40 tasks on the Neo, solved, time | 37, 1,064 s | 40, 823 s |

A second task order on the Neo, which has no "before", solved 39 of 40 in 1,866 s. Four tasks with long thoughts took 876 s of that.
One other task used all 12 turns searching for a module that doesn't exist, and still made the right edit.

**What didn't help:**

- **Writing two results to one file** stays unsolved: 0 of 8 replays. Saying outright that the last text replaced the first, and
  showing the old text, didn't change that. The model often repairs the file from the wrong contents and reports success.
- **Mixing up similar requests** also remains. In a long session, a request about `config.json` in one folder can remind the model
  of an earlier one in another folder, and it argues about which is meant. The budget limits each such thought to about 75 s on the
  Neo, but one task can have several.
- **A stronger message for repeated calls**, with the request in it, solved as many replays as without. The old hint
  (`--detect-repeats`) was there in most of these loops.

### Borrowing a larger model

A strongly compressed model sometimes repeats itself for hours: one try called the same two scripts from call 29 to call 82. `ink-server SMALL.gguf --helper
LARGER.gguf` lets another compression of the same model take a few turns.

- **Noticing it:** `StuckWatch` in the harness fires when the same call gives the same result three times within eight calls, or four calls give the same
  error. In 27 finished tries it fired in the looping one and briefly in two others. Those two kept sending a command that failed the same way. A reply
  cut off at the token limit counts too, and so does a thought that repeats the same lines. Such thoughts appeared only in the looping try, ten turns
  before its calls began to repeat.
- **Cleaning the history** comes first, because a larger model copies what it sees too. Repeated lines within a thought are kept once, with or without a
  helper. Turns at the end that only repeat earlier ones go, so what is left is a start that the server still has in its cache. A note on the last
  result says how often the call was made. Next step from two stuck points, 6 samples each, counted as good if it wasn't an earlier call again:

| History | 1-bit mix | 4-bit |
|---|---|---|
| as it was | 7 of 12 | 10 of 12 |
| repeats cut | 4 | 6 |
| repeats cut, with the note | 3 | **12** |

  At a third point ten looping thoughts were already in the history, and neither model got out with any of these. So help has to come early.
- **The helper** then gets three turns, and twice as many each further time in the same request, up to 24. Requests ask for it with `"helper": true`, and
  the harness does that by itself when `/health` says that there is one.
- **Only one model is in memory.** The server lets running replies finish, saves its contexts, closes one file, opens the other and loads the contexts. On
  the M5 a switch took 0.8 s with a 7,000-token history; reading it again would have taken 16 s.
- **Contexts carry over without any conversion**, because it is the same network. Measured as KL from the 4-bit model reading everything itself
  (`ink-tool handoff`):

| History | 1-bit mix alone | 4-bit on the mix's context | and rereading the last 1,024 tokens |
|---|---|---|---|
| 2,048 tokens | .226 | .161 | .110 |
| 6,144 | .110 | .058 | .075 |
| 14,336 | .201 | .071 | .043 |

- **On the Neo, the switch is cheap and the 4-bit model is slow.** 2,560 MB, about 3,500 tokens of history, 1-bit model with 4-bit helper, one or two
  runs each on a Mac that was also swapping for other apps:

| | 1-bit | 4-bit |
|---|---:|---:|
| switch to it (save, open, load) | 2.9 s | 1.6–3.0 s |
| write | 23–29 tok/s | 2.2–2.8 tok/s |
| read about 30 new tokens | 0.8 s | 8.4 s |
| read about 100 | | 12.9 s |
| read about 280 | | 15.7 s |
| read about 1,350 | 5.7 s | 47.8 s |

  So the number of tokens the helper writes matters far more than the number of switches. The small model should read long tool results, and having the
  4-bit model only read a turn, to check it, costs about as much as writing 40 tokens with it. Packing the 4-bit file as `.inkx` didn't make it faster.
- **What limits 4-bit is the SSD, and only reading less helps.** It uses eight experts a visit, so 132 of about 350 a token have to be read: 635 MB. The Neo's SSD
  gives 1.78 GB/s at most (a burst of three experts 1.65), and the engine already gets 1.4. Guessing the next layer's experts with its own router, from
  the state that the waiting layer has, was right for 76–91% of the reads but gained nothing, because the disk was already busy. Neither did other
  read sizes or thread counts. That code isn't kept.
- **Two ways to read less**, measured on 8 unsure thoughts from finished tries (89 tokens each after 1,500 of context). The first column is the KL from 4-bit
  with everything in memory. Speeds are for one 66-token reply on the Neo each, 2,560 MB:

| | KL from 4-bit | Same first choice | Neo, tok/s |
|---|---:|---:|---:|
| healed 1-bit mix, all in memory | .289 | 74% | about 26, estimated |
| 4-bit | .029 | 91% | 2.2 |
| 4-bit, `INK_STALL_BUDGET=0.3` | .037 | 90% | 2.8 |
| 4-bit, 0.6 | .058 | 87% | 3.4 |
| 4-bit, 1.0 | .114 | 83% | 4.5 |
| 4-bit, 2.0 | .415 | 68% | 7.3 |
| 2-bit (`IQ2_M`) | .131 | 80% | 5.9 |
| **2-bit, 0.6** | .162 | 80% | **9.5** |
| 2-bit, 1.0 | .228 | 76% | 10.9 |
| 2-bit, 2.0 | .51 (7 texts) | 67% | 15.0 |

  The 2-bit model also reads twice as fast: 8 s instead of 16 s for 105 or 295 tokens. A helper that reads 300 tokens and writes a thought of 100
  would take about 18 s instead of 61 s. Whether its thoughts rescue as many tasks isn't known yet: closeness on single tokens isn't success.
  `ink-tool force` and `tools/reply_drift.py` make this comparison.
- **Unsure turns (being tested, off by default).** Most failed tries never loop. `ink-server` counts the tokens of a turn's thoughts at which the model had no clear choice:
  entropy above 1.8 nats among the choices at least a tenth as likely as the best one, all of which a screened lm_head row has too. The count is in
  `usage.unsure_tokens` and in the trace. With `--helper-unsure N`, a turn with at least N of them is dropped before its call runs, and the helper writes
  it from the same history. `--helper-random R` drops R turns per 1,000 tokens at random instead, to compare at equal cost. Creative writing is unsure
  by nature, so this is for tasks with tools only. In 29 finished tries, 12 failed and 17 passed, the failed ones had the more unsure worst turn 91% of
  the time (the longest turn alone: 58%). 15 unsure tokens were reached in 10 of the failed and 3 of the passed, in 5% of the turns with 16% of the
  tokens. The limits were chosen on these same tries, so that is optimistic.
- **The trouble is in the thoughts, not the calls.** Per 1,000 tokens the small model had 24 unsure ones in thoughts and 1 in calls, and 4-bit would have
  begun 13% of the thoughts' tokens differently but 3% of the calls'. Doubt in thoughts alone told failed from passed 94% of the time, with 15 reached in
  10 of 12 and 1 of 17. Doubt in calls alone: 52%. Confident slips in calls exist, but were as common in passed tries. So the count above covers thoughts only.
- **`--helper-first N`**: the helper takes the first N turns of a request and the small model goes on from there. Being tested, to see how few of
  its tokens keep its pass rate.
- **`--helper-thinks`** makes use of that: the small model stops when an unsure thought ends, the helper writes only a new thought, and the small model
  goes on from it. Helping with whole turns would rewrite 12% of all tokens in those tries, this 9%. Requests: `"stop_after_thought": true`, or a number of
  unsure tokens, ends the reply there with finish reason `thought`. `"continue_thought": true` goes on from a last message that has only
  `reasoning_content`.
- **Scoring a finished run:** `ink-tool score SMALL.gguf LARGE.gguf NAME` reads the tokens in `NAME.i32` with both models and writes, for each one marked
  in `NAME.mask`, how far apart they are and how sure the small model was. With `-` for the large model it does the second alone, much faster.
- A helper can't be combined with a drafter or LoRA. A killed server leaves its contexts in the temporary folder, and the next one with a helper removes them.

### Staying awake

The Neo sleeps after a minute without input, and an 85-token reply once took 143 s because it slept for 141 of them. ink now blocks
sleep while it works: `ink` for a whole task, tools included, and `ink-server` while it has requests. It lets go as soon as it is
idle, and the display still turns off. `INK_ALLOW_SLEEP=1` turns this off.

It needs two power assertions. `PreventUserIdleSystemSleep` covers normal use, but does nothing in a dark wake, where a Mac used over
SSH often runs. `NetworkClientActive` covers that, on AC power only. Closing the lid or choosing Sleep can still put the Mac to
sleep.

### Giving memory back to tools

The expert cache takes 3.1 GB on the Neo. When a tool needs memory while the model waits, macOS compresses the cache and
swaps it out, although those experts are already on the SSD. The server now watches for this. If it has been idle for a second and
macOS reports memory pressure, it keeps the quarter of the cache that replies use most and returns the rest, 2.3 GB, in about 15 ms.
When the next request arrives it grows back into whatever is free, leaving a tenth of the memory alone.

A debug build of `ink` with the engine loaded, one or two runs each:

| | Build | Next 800-token request |
|---|---:|---:|
| Engine not loaded | 23–24 s | |
| Cache kept (`INK_KEEP_MEMORY=1`) | 27–32 s | 11.4–16.4 s |
| Cache given back | 27 s | 8.4 s |

So the gain is mostly in the request after the tool. Replies are the same at any cache size. If the GPU still runs out of memory, that request
fails, and the server replaces the GPU queue and starts the next one with a small cache.

### Prefill and decode agree in accuracy

Two bugs affected models that use fewer than 8 experts per token and whose experts are not `TQ1_5`: single-token decode always
combined 8 experts, and prefill read expert weights that compact mode had unloaded. No Neo build takes those paths, pruned or
full, and their output is bit-identical before and after the fix, so earlier harness and drafter results stand.

On the full `TQ1_5` model, prefill and decode still differ slightly: about 0.2% after the first layer. Later layers amplify it,
partly by changing close expert choices, until the top token differs on 7–27% of positions with `T3` and 2–6% with the pilot.
This is noise, not a loss. KL against the original model, first 256 tokens of 22 texts, on the M5:

| | Decode | Prefill | Difference |
|---|---:|---:|---:|
| `T3` | 0.663 | 0.651 | −0.011 ± 0.005 |
| 2-bit pilot | 0.524 | 0.525 | +0.001 ± 0.001 |

So a single greedy run can change with how the prompt was split between prefill and decode. Compare models over many seeds.

### What fewer SSD reads are worth

[Skipping waits for experts](STALL_BUDGET.md) avoids about half of the stalls below, off by default.

December 28, engine `d593506`, `recheck` weights, usual apps open, no drafting. Two agent prompts of about 2,000 tokens, first 64
tokens of each reply. Greedy, so every row decodes the same tokens. One run per prompt and size.

| `INK_RAM_MB` | Misses per token | Predictor's reads per token | GPU, ms | Everything else, ms | Total, ms |
|---|---:|---:|---:|---:|---:|
| 2,048 | 17.8 | 15.9 | 34.8 | 32.2 | 67.0 |
| 2,560 | 11.4 | 15.1 | 35.3 | 24.2 | 59.4 |
| 3,072 | 6.9 | 13.4 | 36.6 | 17.0 | 53.5 |
| 3,584 | 3.3 | 9.3 | 39.5 | 9.8 | 49.4 |
| 4,096 | 1.4 | 5.4 | 35.7 | 32.3 | 67.9 |

- **A miss costs about 1.5 ms.** If a cache policy avoids 19% of misses, expect about 5 ms (8%) at 2,048 MB, 3 ms (6%) at 2,560 and
  1 ms (2%) at 3,584. These are estimates. The larger gain may be the same speed from a smaller cache.
- **4,096 MB is too much with apps open.** It misses least and is as slow as 2,048. Memory pressure is the likely cause.
- **The predictor's reads were missing from `SSD read`** in this engine (fixed since, and it now skips weak guesses). Counting them, one
  prompt read:

| `INK_RAM_MB` | Predictor | Reads per token | Time outside the GPU |
|---|---|---:|---:|
| 3,584 | on | 11.8 | 8.8 ms |
| 3,584 | off | 6.8 | 9.8 ms |
| 2,048 | on | 33.4 | 31.2 ms |
| 2,048 | off | 25.5 | 32.0 ms |

  So it saves about 1 ms and reads 31–74% more. It was trained on December 23, before the dense weights changed. Studies that
  count only misses leave this traffic out, so compare cache policies with `INK_EARLY_READS=0` too.
- **Misses don't pile up after a prompt.** They stay at 2–4 per token through a reply of 150.
- **An 8,000-token history** takes 45–47 ms of GPU time per token, against about 37 for 2,000.

**LoRA adapters are cheap here.** Random adapters on six attention projections of every layer, same prompt, one run each:

| | Memory | GPU, ms per token | Prefill, tok/s |
|---|---:|---:|---:|
| None, first and last run | | 36.9, 41.7 | 238, 218 |
| Rank 8 | 11 MB | 42.8 | 209 |
| Rank 16 | 14 MB | 42.1 | 213 |
| Rank 32 | 20 MB | 43.3 | 206 |

- Against the last run, on an equally warm Neo, that is at most 1.5 ms and 5% of prefill. One run each can't rank the sizes.
- Sessions with an adapter aren't saved to disk (`kvcache.c`), so a new process reads the system prompt again.
- `tools/eval/train_mlx_lora.py` trains on the 4-bit model. An adapter for the Neo should be trained on its own 2-bit dense and
  `TQ1_5` weights: dense weights trained against other experts lost their advantage once those were swapped.

```bash
INK_PROFILE_READONLY=1 INK_STREAM_TIMING=1 INK_RAM_MB=2560 ink-tool generate MODEL.gguf --tokens "$TOKENS" --n 160
```

## Checked against a NumPy reference

`tools/reference/u26_ref.py` computes the U26 model in plain NumPy: 1 to 2-bit experts, top-4 routing, and 2, 4 or 8-bit dense weights. It shares no code with the
engine. `tools/reference/compare_logits.py` compares the engine's output with it. Measured on 96 tokens of one agent trace, KL to the reference:

| Dense weights | Reference with one norm moved by a float's last digit | Engine, all paths and chips |
|---|---:|---:|
| 2-bit | 0.007 | 0.008 to 0.011 |
| 4-bit | 0.070 | 0.053 to 0.123 |
| 8-bit (outputs at 4 bits, the rest at 2) | 0.036 to 0.043 | 0.036 to 0.055 |

- Paths: one token, passes of 4, and prompts, on an M5 Max, an M4 and the Neo. The M5's were also run with its wide and accelerator kernels on and off. No path
  stands out as wrong. One text can't rank them, and it can't exclude small losses.
- The Neo, the M4, and the M5 with its own kernels off give identical bits for single tokens and passes of 4. Their prompt kernels differ.
- The model amplifies any rounding difference, because the inputs of 1 to 2-bit experts are rounded to 5 bits. Without that step the same last-digit change moves the
  reference by 0.0000. So two correct kernels, or two chips, can write different answers to the same question at the same seed.
- The input rounding itself costs about 0.03 KL on this text.
- It isn't the only such step. 4-bit dense weights (half-precision products), 4 and 8-bit context memory, and the M5's accelerator kernels (16-bit inputs) turn tiny
  differences into visible ones in models without these experts too. That hid real bugs, so check kernels without all of them, as below.

**Checked without coarse rounding.** With IQ2_M, 8-bit dense and `INK_KV=f32`, kernels that are right agree to about 1e-6 after all 48 steps, and bugs stand out.
`tools/check_prompt_tail.cc` compares a token after a prompt with the same after single tokens. On the M5 Max:

- Replies with the wide kernels are right: 1,200 tokens, the same first choice every time, KL 4e-8 to the plain ones.
- **Prompt passes of 1 to 16 tokens were wrong with the wide kernels** since they were added (fe1874e): the loop controllers ran with 32 of their 128 threads, so most of each
  sum was missing and the state after the prompt was off by half or more. It also hit short rests, such as the last 5 tokens of a 2,053-token prompt. Fixed: 31 lengths are
  within 6e-6. `ink-server` was not affected, because it reads 16 tokens or fewer with `ink_forward`. `ink-tool` and callers of `ink_prefill` were.
- `ink_forward`, for batched replies and guess-ahead, matches single tokens bit for bit with `INK_NO_TARGET_TF=1`. By default the M5's accelerator takes passes of 4 tokens
  and up with 8 to 3-bit dense weights. It is about 1,000 times less exact at first (2e-4), so these replies differ from single ones. No loss was measured: see the 285 of 360
  below. It saves 7 to 9% of GPU time for passes of 8 and 7 to 15% for 16 with the U26 mix, and next to nothing for 4.
- Passes of 2 to 5 tokens with 4-bit dense weights now use the same half-precision products as single tokens, and match them bit for bit on all three Macs (on the M5 up to 3
  tokens, or all with `INK_NO_TARGET_TF=1`). Before, they never matched. No change in speed was measurable.

```bash
python tools/reference/u26_ref.py MODEL.gguf MIX.inkm OUT --gguf-py DIR --tokens FILE --count 96 --dense q4 --runs rounded,nudge1,exact
INK_TOP_K=4 INK_KV=f32 ink-tool eval MODEL.gguf --dense q4 --tokens 1,2,3 --batch 4 --dump batch4.f32
python tools/reference/compare_logits.py OUT.rounded.npy OUT.nudge1.npy batch4.f32
```

## Which dense weights need 4 bits

U26 with some dense tensors at 4 bits and the rest at the 2 bits of training step 80 (`tools/xor_trellis/mix_dense.py`, stored as 8-bit, so this
says nothing about speed). The 15 questions of `coding_questions.py`, 24 seeds each, without guess-ahead:

| At 4 bits | M5 Max | M4 |
|---|---:|---:|
| Nothing | 179 of 360 | |
| Attention outputs | 236 of 360 | 246 of 360 |
| Attention outputs and layers 12-17 | 278 of 360 | 278 of 360 |
| Everything | 294 of 360 | |

The packed mix itself, in `ink-server` on the M5 with all its own kernels on and four replies at a time: 285 of 360.

With guess-ahead on, the M5 got 231 with the outputs at 4 bits. Runs of 120 questions are too small to compare mixes: the same mix got 74 to 87
on the M5 with different kernels and guess-ahead settings, and 88 on the M4.

### 2-bit and 4-bit dense weights in one file

The engine runs such a mix directly. `--dense-q4` names what gets 4 bits, from the GGUF's own weights, and the rest comes from the 2-bit file:

    dense_checkpoint.py --apply s80.routers MODEL.gguf                  # the routers trained with these 2-bit weights, into a copy
    ink-tool pack MODEL.gguf --dense s2 --dense-weights s80.s2w --dense-q4 output,12-17 --experts experts_mix_u26.inkm

It takes layers (`12-17`), outputs (`output`, or `output@6-17`) and everything but the output (`inputs@3`), separated by commas. The other tensors of a layer are
multiplied together, so they share one format. Run it with `--dense s2` or without `--dense`. `ink-server` uses whatever a `-Full-U26-` model's `.inkx` was
packed with. The file starts with `INKX0007`, so older builds refuse it.

Speed on the Neo, `INK_RAM_MB=2560`, the same 900-token prompt and 400 given tokens, three rounds in alternating order on a warm machine:

| At 4 bits | File | Reply tokens/s | ms per token | GPU ms | Experts read per token |
|---|---:|---:|---:|---:|---:|
| Nothing | 4.17 GB | 22.5 to 24.1 | 43.3 | 30.8 | 10.2 |
| Outputs | 4.23 GB | 21.5 to 22.2 | 45.8 | 33.3 | 10.5 |
| **Outputs and layers 12-17** | 4.28 GB | **20.3 to 20.8** | 48.6 | 36.2 | 11.0 |
| Everything | 4.40 GB | 17.7 to 17.9 | 56.3 | 40.3 | 13.9 |

- All four have step 80's routers, so these speeds aren't comparable with other tables one to one.
- The mix gives the same bits for single tokens and passes of 4 on the Neo, the M4, and the M5 with its own kernels off.
- KL to the NumPy reference (`u26_ref.py --dense-q4`) is 0.042 to 0.060 over all paths and chips. Moving one norm of the reference by a float's last digit gives 0.031 to
  0.082 in five tries.
- A file with every layer at 4 bits matches plain 4-bit dense bit for bit, and plain 2-bit files and their output are unchanged.
- In `ink-server` on the Neo, two short questions ran at 28.5 tokens/s with 2.6 GB of memory. Longer contexts are slower, as in the table.
- Prompts on the Neural Engine differ from the GPU's by 0.064 KL (384 tokens). Reading the whole mix as 2-bit would be 0.112.

## Which experts to keep

`tools/expert_routing.py` replays agent traces through the unpruned model. Top-1 agreement with full top-8 routing on 11
held-out traces, 4,157 generated tokens:

| Policy | Agreement |
|---|---:|
| Top-6, all experts | 97.5% |
| Top-4, all experts | 95.0% |
| Shipped pruned set | 91.5% |
| Pruned set reselected on our own traces | 89.2% |
| Top-6, 934 resident, 0.05 bonus for resident experts | 97.4% |

Choosing the resident set per mode (thinking or tool call) needs 20–33% fewer cold experts than one general set at the
same 0.15 bonus, with similar agreement. The engine has the bonus (`INK_TAIL_SKIP`, `bias=`) but not per-mode sets.
`tools/expert_cache_sim.c` estimates SSD traffic from captured routes.
