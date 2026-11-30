# Performance

All numbers are greedy decoding with the default Q8 KV cache unless noted. Wall time includes CPU encoding; GPU time is from command-buffer timestamps.

## How to measure

```bash
ink bench MODEL.gguf --n 64                      # decode, short context
ink bench MODEL.gguf --n 64 --fill 4000          # decode at 4K context (also 16000, 32768, ...)
ink bench MODEL.gguf --batch 8 --n 64            # batched verify pass
ink generate MODEL.gguf --tokens <1024 ids> --n 1           # prefill speed (INK_PF=fast for fast mode)
ink generate MODEL.gguf --tokens <prompt ids> --n 128 --spec 7 --dspark DSPARK.gguf
INK_RAM_MB=6144 ink bench MODEL.gguf --n 64      # SSD streaming under a RAM budget
```

To add a machine, run these and send a PR with a new section like the one below: chip, GPU core count, RAM, macOS version and the ink commit.

## Apple M5 Max (40-core GPU), 128 GB, macOS 26 (ink 2026-11-29)

| | IQ2_M (8.7 GB) | Q4_K (16.5 GB) | atomic-engine, IQ2_M |
|---|---|---|---|
| Decode, short context | 100 tok/s (103 GPU) | 87 tok/s | 42 tok/s |
| Decode at 4K / 16K context | 90 / 81 tok/s | 75 / 70 tok/s | |
| Batched forward, 8 tokens per pass | 258–262 tok/s (265 GPU) | 218–222 tok/s | |
| Prefill 1K tokens, exact / fast | 1192 / 2296 tok/s GPU (901 / 1760 warm) | 893 / 1801 tok/s | 737 tok/s |
| Prefill 16K tokens, exact / fast | 688 / 1796 tok/s | 665 / 1220 tok/s | |
| 128 new tokens: plain / DSpark (prose / code / JSON) | 97 / 115 / 156 / 199 tok/s GPU | 80 / 86–99 tok/s | |

### SSD streaming (IQ2_M)

| `INK_RAM_MB` | Footprint | Decode (wall) | 8K fast fill + 32 dec | Code prompt with DSpark (GPU / wall) |
|---|---|---|---|---|
| unset (all resident) | ~8.7 GB | 100 tok/s | 5.55 s | 106 tok/s / 1.41 s |
| 8192 | 8.1–8.6 GiB | 81 tok/s | — | 114 tok/s / 1.49 s |
| 6144 | 6.1–6.6 GiB | 62 tok/s | 5.80 s (vs 6.72 s sync) | 119 tok/s / 1.78 s |

### Long context (IQ2_M, decode after filling with `INK_PF=fast`)

| Context | Session RAM (`q8` / `q4`) | +DSpark (Q8 KV) | Decode (`q8` / `q4`, wall) | Fill time (`fast`, `q8` / `q4`) | `.inkkv` load time |
|---|---|---|---|---|---|
| 32K | 0.88 / 0.61 GiB | +0.08 GiB | 76–79 / 78 tok/s | 20.9 s / 23.1 s | 0.088 s (`q8`) / 0.057 s (`q4`) |
| 32K (`INK_RAM_MB=6144`, `q4`) | 6.74 GiB total | — | 52.8 wall / 76.4 GPU tok/s | 26.3 s (async prefetch) | — |
| 64K | 1.42 / 0.92 GiB | +0.15 GiB | 74 / 66 tok/s | 54.4 s / 56.2 s | 0.099 s (`q4`, 755 MB) |
| 64K (`INK_RAM_MB=6144`, `q4`) | 6.59 GiB total | — | 45.8 wall / 64.4 GPU tok/s | — | 0.042 s |
| 128K | 2.7 / ~1.6 GiB | +0.29 GiB | 39 tok/s (`q8`, pre-Phase 9) | ~2.5 min (est.) | ~0.2 s (est.) |
| 256K | 5.0 / ~2.9 GiB | +0.57 GiB | 28 tok/s (`q8`, pre-Phase 9) | ~8 min (est.) | ~0.4 s (est.) |
| 1M | ~18.9 / ~10.8 GiB | +2.3 GiB | | | |

Global KV and attention scratch now grow dynamically on demand (opening a 1M-context session starts at **0.42 GiB** `phys_footprint`). DSpark's KV cache is quantized to Q8 (2.1 KB/tok, 3.76× smaller than FP32). `INK_KV=q4` uses asymmetric per-32-dim 4-bit KV (~10 KB/tok, 1.7× smaller than Q8) and matched FP32 64/64 free-running greedy tokens (83/84 teacher-forced argmax). `INK_KV=f16` roughly doubles Q8 session memory and isn't any faster.

### Prefix / KV cache (IQ2_M, M5 Max)

- **In-memory checkpointing** (`ink_session_checkpoint` / `ink_session_restore`, 2K-token wrapped prefix + DSpark): **5.1 ms save / 0.84 ms restore**, bitwise-identical logits, sharing the session's append-only global KV (~95 MB Q8 / ~50 MB Q4 regardless of context length).
- **Persistent `.inkkv` cache** (`ink_session_save` / `ink_session_load`): streams directly into GPU `Private` buffers in 32 MiB `MTLIOCommandBuffer` batches (~7–8 GB/s NVMe, ~40–50 MiB transient overhead), restoring a 64K Q4 context (`755 MB`) in **< 0.1 s** instead of 64 s of prefill.

## Apple M4 (10-core GPU), 32 GB, macOS 27.2.1 (ink `983493c`)

Metal 4 `matmul2d` (both 4-SG `exact` and 8-SG `64×64` `fast` prefill), SSD streaming (`MTLIOCommandBuffer`), and DSpark all run cleanly out of the box on Apple M4 (`decode == batch-8` bitwise identical, matching M5 Max).

| | IQ2_M (8.7 GB) |
|---|---|
| Decode, short context | 26.2 tok/s wall (26.4 GPU) |
| Decode at 4K / 16K context | 24.1 / 22.8 tok/s wall |
| Batched forward, 4 / 8 tokens per pass | 57.8 / 63.1 tok/s wall (`68.8` / `126.4 ms/pass` GPU) |
| Prefill 1K tokens, exact / fast | 93 / 228 tok/s GPU (11.1 s / 4.65 s wall) |
| Code 128 tokens: plain / DSpark | 26.2 / **41.1 tok/s GPU** (`6.25 s` → `4.48 s` wall, `4.74 tok/pass`) |
| Code 128 tokens (`INK_RAM_MB=6144`, `6.20 GiB`) + DSpark | **41.4 tok/s GPU** (`5.49 s` wall — faster than plain resident!) |
| Prose 128 tokens: plain / DSpark | 26.3 / 26.8 tok/s GPU (`6.17 s` → `6.01 s` wall) |
| `INK_RAM_MB=6144` decode, 0-ctx / 4K ctx | 19.9 / 19.4 tok/s wall (5.93 / 6.42 GiB `phys_footprint`) |

Comparing a base 10-core M4 (~120 GB/s) against a 40-core M5 Max (~546 GB/s): decode scales with memory bandwidth (0.26× speed on ~0.22× bandwidth), while 1K fast prefill is ~10× slower overall — roughly 4× from having a quarter as many GPU cores and ~2.5× per GPU core from M5's dedicated Neural Accelerators vs M4's `simdgroup_matrix` lowering. On M4, `INK_PF=fast` gives a **2.45×** prefill speedup over `exact` (228 vs 93 tok/s).
