# Full 128-expert Inkling 2 Mini on the MacBook Neo

The pruned Neo-2GB models keep 984 of 3,072 experts and never touch the SSD, but they fail tasks the unpruned model
passes. This build keeps every expert in the same 1.625 bpw `TQ1_5` format and streams the ones that aren't in RAM.

All Neo numbers are from an 8 GB A18 Pro in December 2026, mostly single short runs with other apps open. Expect
roughly 5–10% noise.

## Build

```sh
python tools/build_neo_full.py --top-k 4    # MLX Python, see export_neo_gguf.py
```

This writes `models/Inkling-2-Mini-Full-TQ15-k4.gguf` (5.9 GiB) and its `.inkx` sidecar (5.0 GiB). Rebuilding
reproduces both byte for byte. Run it with `INK_RAM_MB=4096`. The setting caps the expert cache, not the whole process:
one 4K-context slot peaks near 5 GB, and four 16K slots reached 7.4 GiB on an M5 Max.

## Results

| | Pruned, top-4 | Full, top-4, 4 GiB | Full, top-4, 2 GiB |
|---|---:|---:|---:|
| Harness tasks passed (M5 Max, 8 tasks x 2 seeds) | 10/16 | 16/16 | not run |
| Decode, server (tok/s) | 20–27 | 17–25 | 15 |
| Decode with the k4 v3 drafter (tok/s) | 26–33 | 18–21 | 16–17 |
| Prefill, 1,024 tokens (tok/s) | 177 | 172 | 172 |

- The harness tasks are small and saturate. IQ2_M and Q4_K also score 16/16.
- On three real traces, the full top-4 model picks the same next token as Q4_K 58% of the time, against 65% for the
  pruned model and 70% for IQ2_M. It hasn't had the recovery training the pruned model got, and probably needs it.
- Once the cache is warm at 4 GiB, decode reads about 0.1 MB per token from the SSD.

## Prefill

Streamed `TQ1_5` models use the ANE for full 1,024-token passes. Each pass sweeps all experts through the cache once, so
wider passes also halve the SSD reads. Two layers of reads are queued ahead (`INK_PF_AHEAD1=1` goes back to one).

| Prompt tokens | GPU only | ANE |
|---|---:|---:|
| 256 | 70 | GPU is used |
| 1,024 | 106 | 172 |
| 1,536 | 99 | 150 |
| 2,048 | 101 | 182 |

- Below 1,024 tokens the ANE path was slower (55 against 70 tok/s at 256), so short prompts stay on the GPU.
- A cached layer visit takes about 87 ms at 1,024 tokens, which caps this design near 245 tok/s with no SSD reads.
- The server prefills 2,048 tokens per step, so a remainder under 1,024 goes to the GPU. A 2,846-token prompt ran at
  109–132 tok/s, up from 97.
- ANE and GPU prefill predict the actual next token equally often (49.8% and 49.3%). They agree with each other on 81%
  of top choices, the same as the M5 and Neo GPUs do.
- `INK_PF=fast` and loading only routed experts (`INK_SYNC_PREFILL=1`) didn't help.

Check it with `tools/check_neo_prefill.py MODEL --ram-mb 4096`.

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

When benchmarking over SSH, hold the Neo awake with `caffeinate -disu`. With only `-i` it kept dropping into dark wake,
which stalled runs for minutes, and timings from those runs were up to 70% slower.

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
