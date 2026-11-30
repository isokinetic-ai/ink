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

## Apple M5 Max, 128 GB, macOS 26 (ink 2026-11-29)

| | IQ2_M (8.7 GB) | Q4_K (16.5 GB) | atomic-engine, IQ2_M |
|---|---|---|---|
| Decode, short context | 100 tok/s | 87 tok/s | 42 tok/s |
| Decode at 4K / 16K context | 88 / 71 tok/s | 75 / 70 tok/s | |
| Batched forward, 8 tokens per pass | 214 tok/s | 205 tok/s | |
| Prefill 1K tokens, exact / fast | 901 / 1745 tok/s | 893 / 1801 tok/s | 737 tok/s |
| Prefill 16K tokens, exact / fast | 688 / 1347 tok/s | 665 / 1220 tok/s | |
| Code prompt, 128 new tokens: plain / DSpark | 93 / 106–113 tok/s | 80 / 86–99 tok/s | |

### SSD streaming (IQ2_M)

| `INK_RAM_MB` | Footprint | Decode (wall) | Code prompt with DSpark (GPU / wall) |
|---|---|---|---|
| unset (all resident) | ~8.7 GB | 100 tok/s | 106 tok/s / 1.41 s |
| 8192 | 8.1–8.6 GiB | 81 tok/s | 114 tok/s / 1.49 s |
| 6144 | 6.1–6.6 GiB | 62 tok/s | 119 tok/s / 1.78 s |

### Long context (IQ2_M, decode after filling the context with `INK_PF=fast`)

| Context | Session memory (Q8 KV) | With DSpark | Decode | Fill time |
|---|---|---|---|---|
| 32K | 0.9 GB | 1.3 GB | 68 tok/s | 29 s |
| 64K | 1.5 GB | ~2.1 GB | 56 tok/s | 78 s |
| 128K | 2.7 GB | 3.8 GB | 39 tok/s | 4 min |
| 256K | 5.0 GB | 7.1 GB | 28 tok/s | 13 min |
| 512K | 9.6 GB | 13.8 GB | | |
| 1M | 18.9 GB | 27.1 GB | | |

The session memory is on top of the model weights. Allocation was measured up to 1M; decode was measured up to 256K. `INK_KV=f16` roughly doubles session memory (34 GB at 1M) and isn't any faster.
