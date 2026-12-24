# Performance

All numbers are greedy decoding with the default Q8 KV cache unless noted. Wall time includes CPU encoding; GPU time is from command-buffer timestamps.

## How to measure

```bash
ink-tool bench MODEL.gguf --n 64                      # decode, short context
ink-tool bench MODEL.gguf --n 64 --fill 4000          # decode at 4K context (also 16000, 32768, ...)
ink-tool bench MODEL.gguf --batch 8 --n 64            # batched verify pass
ink-tool generate MODEL.gguf --tokens <1024 ids> --n 1           # prefill speed (INK_PF=fast for fast mode)
ink-tool generate MODEL.gguf --tokens <prompt ids> --n 128 --spec 7 --dspark DSPARK.gguf
INK_RAM_MB=6144 ink-tool bench MODEL.gguf --n 64      # SSD streaming under a RAM budget
```

To add a machine, run these and send a PR with a new section like the one below: chip, GPU core count, RAM, macOS version and the ink commit.

## Apple M5 Max (40-core GPU), 128 GB, macOS 26 (ink 2026-11-29)

| | IQ2_M (8.7 GB) | Q4_K (16.5 GB) | oMLX `oQ4e-mtp` (17–23 GB) | atomic-engine, IQ2_M |
|---|---|---|---|---|
| Decode, short context | 100 tok/s (103 GPU) | 85 tok/s (87 GPU) | 45 tok/s (prose, MTP) | 42 tok/s |
| Decode at 4K / 16K / 32K context | 90 / 81 / 78 tok/s | 77 / 70 / 64 tok/s | 86 tok/s (4K code, MTP) | |
| Batched forward, 4 / 8 tokens per pass | 217 / 262 tok/s | 177 / 218–222 tok/s | | |
| Prefill 1K tokens, exact / fast | 1192 / 2296 tok/s GPU (901 / 1760 warm) | 1134 / 2165 tok/s GPU | 1028 tok/s (1.3K) | 737 tok/s |
| Prefill 4K / 16K tokens, fast | ~1900 / 1796 tok/s | ~1860 / 1590 tok/s | 1698 tok/s (4K) / — | |
| 128 new tokens (plain): prose / code | 97 / 97 tok/s GPU | 80 / 85 tok/s GPU | — | |
| 128 new tokens (DSpark / MTP): prose / code / JSON | 115 / 156 / 199 tok/s GPU | 66–75 / 114–133 tok/s GPU | 45 / 101 tok/s (MTP) | |

### macOS 27 / Metal 4.1, 2-bit shortlist `lm_head`, Suffix Tree Speculation, & Block-Sparse Global KV (`Phases 13–15`, M5 Max, 128 GB, macOS 27.2)

With Metal 4 native command encoding (`MTL4CommandQueue` + dual `MTL4CommandAllocator` + `MTL4ArgumentTable` + `MTLResidencySet`), MSL 4.1, zero-spill 576-thread `mixk`/`norm_rows`, 1-SG/TG `ctrl_down`, lazy 2-bit shortlist `lm_head` (`138 MiB` screen + exact `Q6_K`/`Q8_0` candidate verify, 100% exact greedy argmax, now wired into `ink-server` and `ink_decode_batch`), vLLM-style hash-indexed Suffix Tree speculation (`--suffix`, persisted in `--cache-dir`), repacked `IQ2_XXS` prefill, and Quest-style block-sparse global KV skipping (`--kv-sparse K` / `INK_KV_SPARSE=K`):

| Configuration (M5 Max, macOS 27.2) | Open time | Decode 0-ctx (wall / GPU) | Greedy + shortlist `lm_head` (wall / GPU) | Decode 4K-ctx (wall / GPU) | Batched 4 / 8 (GPU) |
|---|---|---|---|---|---|
| `IQ2_M` raw GGUF | 0.04 s | **107.4 / 110.3 tok/s** (`9.31 / 9.07 ms`) | — | 95.2 / 97.4 tok/s | 226.9 / **284.3 tok/s** |
| `IQ2_M` on-the-fly `--dense q8` | 0.08 s | **108.4 / 111.7 tok/s** (`9.23 / 8.95 ms`) | — | — | — |
| `IQ2_M` `INKX2 --dense q6` (6.5 bpw) | 0.04 s | **121.3 / 124.8 tok/s** (`8.24 / 8.02 ms`) | **128.4 / 132.3 tok/s** (`7.79 / 7.56 ms`) | **105.8 / 108.6 tok/s** | **236.1 / 281.0 tok/s** |
| `IQ2_M` on-the-fly `--dense q4` (5.0 bpw) | 0.36 s | **122.2 / 126.0 tok/s** (`8.18 / 7.94 ms`) | — | — | — |
| `Q4_K` raw GGUF | 0.07 s | **93.2 / 95.5 tok/s** (`10.72 / 10.48 ms`) | **97.5 / 99.9 tok/s** (`10.26 / 10.01 ms`) | 80.4 / 81.9 tok/s | 188.4 / 242.5 tok/s |

- **Long-context Quest Block-Sparse Global KV (`IQ2_M` `INKX2 --dense q6`, `INK_LM_SHORTLIST=1`, `INK_KV=q8`):**
  - **16K context:** dense `104.0 tok/s` wall (`9.62 ms`) → `--kv-sparse 32` **`105.4 tok/s`** (`9.49 ms`), `--kv-sparse 16` **`105.9 tok/s`** (`9.44 ms`).
  - **32K context:** dense `97.3 tok/s` wall (`10.28 ms`) → `--kv-sparse 64` **`102.6 tok/s`** (`9.75 ms`, −0.53 ms/tok, 100% exact on 14.4K needle-in-a-haystack), `--kv-sparse 32` **`104.2 tok/s`** (`9.60 ms`, −0.68 ms/tok, +6.9 tok/s, 100% needle recall & `plain == --suffix` exact), `--kv-sparse 16` **`104.4 tok/s`** (`9.57 ms`).
- **Repacked `IQ2_XXS` Prefill (`IQ2_M` `INKX2`, 4K tokens, warmed ABBA, bitwise identical):** `INK_PF=fast` `1,717 → 1,771 tok/s` GPU (`2385 → 2313 ms`, up to `1,876 tok/s` cold); `INK_PF=exact` `935 → 951 tok/s` GPU (`4380 → 4306 ms`).
- **`ink-server` greedy shortlist `lm_head` + Suffix Tree (`IQ2_M` `INKX2 --dense q6`, 100% exact):**
  - Plain 256-tok HTTP (incl. prefill): `101.4 → 105.5 tok/s` (`+4.1 tok/s`); 4-way concurrent `--slots 4`: `170.9 → 174.0 agg tok/s`.
  - Cross-request follow-up code refactor (200 toks): plain `107.5 tok/s` decode (`99.9` HTTP) → **`--suffix` (0 MB drafter): `144.5 tok/s` decode (`131.1` HTTP, +34%, 85% acc)** → **`--dspark` (Hybrid): `167.1 tok/s` decode (`149.4` HTTP, +55%, 78% acc)**. With `--cache-dir`, the 256K suffix corpus persists in `suffix.inks` and restores automatically across restarts.

### Phase 16: `Q8 t32` Dynamic LoRA, Multi-Slot Speculative Decoding (`N >= 2`), & Workspace Suffix Seeding (M5 Max, macOS 27.2)

- **Dynamic `Q8 t32` LoRA (`q8_step4` `A` + 32-row SIMD-transposed `q8_b32` `B`, `IQ2_M` `INKX2 --dense q6`, 64-tok decode):**
  - Empirically chosen over row-major FP16 (`3.0×` faster on dense, `6.8×` faster on batched-8 MoE, half RAM) and `Q4_1` (`16×` lower relative L2 error: `0.64%` of delta vs `10.4%`).
  - **Base (detached LoRA):** `116.2 tok/s` wall / `119.4 tok/s` GPU (`0.00 ms` overhead, `0.000000` zero-LoRA logit diff).
  - **Dense `r=32` (6 projs × 24 layers, 19.8 MB, loads in 0.00s):** **`101.3 tok/s` wall / `104.0 tok/s` GPU** (`0.000000` decode vs batch4 diff).
  - **Full Dense+MoE `r=32` (all 144 dense + 72 × 128 MoE expert matrices, 1,065 MB, loads in 0.16s):** **`85.9 tok/s` wall / `87.8 tok/s` GPU** (`< 1e-5` decode vs batch4 diff).
- **Multi-slot speculative decoding (`ink_forward_batch` + `lm_head_q2_screen_b_16`, `ink-server --slots 8 --suffix`, 160 toks/slot, 100% character-for-character exact vs serial plain):**
  - **4 concurrent slots:** plain `162.0 agg tok/s` → warm `--suffix` **`234.4 agg tok/s` (`+45%`, `59.5 tok/s` per stream, `98%` acc, `41` passes)**.
  - **8 concurrent slots:** plain `192.7 agg tok/s` → warm `--suffix` **`213.1 agg tok/s` (`+11%` incl. prefill, `~270 agg tok/s` decode-only, `99%` acc, `80` passes)**.
  - **Mixed base + LoRA 4-way concurrent batch:** 2 base + 2 `dense_r32` LoRA slots run simultaneously in `ink_forward_batch` with LoRA-tagged cross-slot KV reuse (`1–2 ms`) and 100% character-for-character exactness.
- **Workspace suffix seeding & `ink` / `InkHarness` (JSC Code Mode):** `ink-tool index` / `--seed-dir` indexes a 40-file workspace (~560K tokens) in **~0.2 s**, delivering **`121.4 tok/s` (47/74 acc, 1.70 tok/pass) on Turn 1** of an embedded `InkServer` + `InkHarness` `eval_js` tool call (with `0–5 ms` JSC execution time).

### Phase 18: GPU Stochastic Sampling, Lossless Ratio DSpark, Shortlisted DSpark, Wide-Chunk Prefill, & Tensor-Unit Batched Shortlist (M5 Max, macOS 27.2)

- **GPU stochastic sampling & lossless `min(1, p/q)` ratio DSpark (`ink-server`, `IQ2_M` `INKX2 --dense q6`, `T=0.8 / 1.0`, `top_p=0.95`, `top_k=40`):**
  - Plain stochastic decode: `108.9–109.1` → **`114.4–114.7 tok/s`** (**+5%**, zero CPU logit readback via sort-free GPU histogram top-p/top-k/min-p + Philox PRNG).
  - Stochastic DSpark (`code_T08_p95` / `code_T10_p95_k40`): `108.2` → **`126.9–163.3 / 136.0–142.6 tok/s`** (**+26–43%**, exact `min(1, p/q)` acceptance + residual `max(p - q, 0)` sampling).
  - Stochastic DSpark (`prose_T08_p95`): `101.3` → **`111.9 tok/s`** (per-channel depth/backoff gating avoids slowdowns on unpredictable prose).
- **Two-stage exact shortlist inside DSpark (`d_q2_tc_screen` → `d_q6_cand`/`d_q8_cand` → `d_w2_q4_cand`):** cuts profiled DSpark draft latency **−44.5%** (`4.14 → 2.30 ms/draft`, 0 extra weight RAM, 100% exact greedy match on `IQ2_M` & `Q4_K`), lifting greedy `ink-server` DSpark `code_T0` from `120.1–125.9` → **`133.4–138.7 tok/s`**.
- **Metal 4 tensor-unit batched shortlist (`lm_head_q2_tc_b_8/16`, `INK_LM_SHORTLIST=1`):** `3.15×` faster screen (`2.37 → 0.75 ms/pass`), lifting **Batch-8** `28.66 → 27.05 ms/pass` (**295.7 tok/s GPU, +6.0%**) and **Batch-16** `56.01 → 49.94 ms/pass` (**320.4 tok/s GPU, +12.2%**).
- **Wide-chunk prefill (`1024`/`2048` with 512-token attention sub-slicing) + online-softmax skip-rescale (`IQ2_M` `INKX2`, GPU tok/s):**
  - **1K:** `fast` `2,304 → 2,527 tok/s` (**+9.7%**), `exact` `1,218 → 1,327 tok/s` (**+9.0%**), `f32` `1,027 → 1,118 tok/s` (**+8.9%**).
  - **4K:** `fast` `1,897 → 2,073 tok/s` (**+9.3%**), `exact` `910 → 952 tok/s` (**+4.6%**), `f32` `804 → 892 tok/s` (**+10.9%**).
  - **16K:** `fast` `1,531 → 1,699 tok/s` (**+11.0%**), `exact` `737 → 755 tok/s` (**+2.4%**).
- **Incremental global KV resize (`ensure_kv_cap`):** resizes one global visit at a time, cutting peak memory overhead during context growth by **8×**.

### Phase 19: DFlash 2 Drafter (`Q8_0` / `Q6_K` / `Q4_K_M`) & Hybrid Drafter Kernels (M5 Max, macOS 27.2)

Auto-detected via `--dflash` / `--dspark` (fixed **22.3 MiB** sliding-window draft KV regardless of context length; reuses the 2-stage target `lm_head` shortlist; hybrid `mvs_b_8` + `d_q8_tc_n32` + `d_q4k_tc` cuts DFlash 2 `Q8_0` draft time to **2.83 ms/draft** and stock DSpark by **−13.4%**). Measured end-to-end on `ink-server` (350 generated tokens/workload, `INK_KV=q8`):

| Target & Workload | Plain | DSpark `Q8_0` (481 MB) | DFlash 2 `Q8_0` (513 MB) | DFlash 2 `Q4_K_M` (286 MB) |
|---|---:|---:|---:|---:|
| `IQ2_M` `code_T0` (greedy) | 115.3 tok/s | 142.2 (`3.10 t/p`) | **174.8 (`4.61 t/p`, +23% vs DSpark)** | 157.8 (`3.30 t/p`) |
| `IQ2_M` `code_T08_p95` (stoch) | 110.4 tok/s | 143.4 (`3.72 t/p`) | **157.7 (`4.86 t/p`)** | **177.4 (`5.65 t/p`)** |
| `IQ2_M` `math_T0` (greedy) | 112.0 tok/s | 129.8 (`3.04 t/p`) | **139.7 (`3.50 t/p`, +8%)** | 131.1 (`3.24 t/p`) |
| `IQ2_M` `prose_T08_p95` (stoch) | 107.5 tok/s | 98.1 (`1.33 t/p`) | **108.2 (`2.55 t/p`, +10%)** | 95.6 (`1.33 t/p`) |
| `IQ2_M` `rewrite_T0` (greedy) | 109.1 tok/s | 113.3 (`1.64 t/p`) | **124.4 (`2.29 t/p`, +10%)** | 119.1 (`2.06 t/p`) |
| `Q4_K` `code_T0` (greedy) | 81.3 tok/s | 106.3 (`2.63 t/p`) | **122.9 (`4.27 t/p`, +16%)** | 112.2 (`3.27 t/p`) |
| `Q4_K` `code_T08_p95` (stoch) | 74.0 tok/s | 97.9 (`2.99 t/p`) | **128.6 (`5.56 t/p`, +31%)** | 114.6 (`4.79 t/p`) |
| `Q4_K` `math_T0` (greedy) | 79.4 tok/s | 92.8 (`2.41 t/p`) | **109.1 (`3.76 t/p`, +18%)** | 102.7 (`3.65 t/p`) |

- **200-token coding `ink-tool generate` (`IQ2_M` `INKX2 --dense q6`, greedy):** DSpark `164.0 tok/s GPU (3.57 t/p)` → **DFlash 2 `Q8_0` `210.1–217.4 tok/s GPU (5.71 t/p)`** / **DFlash 2 `Q6_K` `217.8 tok/s GPU (5.88 t/p)`**.

### Phase 20: Splash-Inspired Zero-Barrier Drafter Kernels, Mixed-Precision `INKD0001` Sidecars, & Best-First 16-Node Trees (M5 Max, macOS 27.2)

- **Zero-barrier register-direct `d_rp_reg8_{q8,q6,q4}` (`INKD0001` sidecar via `ink-tool pack DRAFTER.gguf --dense q8|q6|q4`):** Packs the drafter backbone into contiguous `[r32][st][8]` tiles (`0.14–0.34 s`) while leaving `selector_predecessor` / `selector_successor` unquantized (`Q8_0`/`Q6_K`) in the `.gguf` (auto-loaded via zero-copy `mmap`, zero backbone `.gguf` pages touched). Cuts Metal 4 DFlash 2 `Q8_0` drafting time to **2.33 ms/draft (−20%)**, `q4` backbone to **2.50 ms/draft (−41% bandwidth)**, and DSpark `--dense q4` to **1.63 ms/draft (−22%)**.
- **Best-first priority tree (`d2_select_tree`) & 16-node DFlash 2 verification:** Replaces DSpark's fixed `{4,2,2,2,1,1,1}` schedule with on-demand best-first expansion (up to 32 candidates, 16-node verify batches), lifting 7-workload `IQ2_M` average from `145.0 → 153.8 tok/s (+6.1%)` and 3-workload `Q4_K` average from `113.1 → 124.4 tok/s (+10.0%)`.
- **Choosing a DFlash 2 setup:**
  - **Best speed & acceptance (high-RAM / M5 Max):** `DFlash 2 Q8_0` + `ink-tool pack ... --dense q8` (**~502 MiB** RSS; ABBA `+4.4%` over raw `Q8_0` on `IQ2_M code_T0` at **194.9 tok/s**, **124.4 tok/s avg / 132.1 tok/s `code_T08_p95` (`6.03 t/p`)** on `Q4_K`) or `DFlash 2 Q6_K` + `--dense q6` (**~389 MiB** RSS; **192.1 tok/s** `code_T0`, **172.8 tok/s** `math_T0`).
  - **Best low-RAM / M1–M4 bandwidth efficiency:** `DFlash 2 Q8_0` or `Q6_K` + `ink-tool pack ... --dense q4` (**~319–343 MiB** RSS, **−41% backbone bandwidth**, **3-iter L2-refit group-32 `Q4_1` backbone + exact `Q8_0`/`Q6_K` selector** — recovers full `Q8_0`-level acceptance: **4.62 tok/pass / 133.0 tok/s `code_T0` / 114.7 tok/s `math_T0`** on `Q4_K` and **180.3–186.7 tok/s** `code_T0` on `IQ2_M`, beating raw `Q4_K_M` GGUF's `3.30 t/p` by **+38%**!).

| Target & DFlash 2 Config (350 tok/wl, `ink-server`, `INK_KV=q8`) | Resident RSS | `code_T0` | `code_T08_p95` | `math_T0` |
|---|---:|---:|---:|---:|
| `IQ2_M` `Q8_0` raw (`best-first 16-node tree`) | 513 MiB | 189.7 (`4.73 t/p`) | **181.7 (`5.00 t/p`)** | 164.7 (`3.76 t/p`) |
| `IQ2_M` `Q8_0` + `.inkx --dense q8` (`d_rp_reg8_q8`) | ~502 MiB | **194.9 (`4.73 t/p`)** | 163.5 (`5.38 t/p`) | 165.9 (`3.85 t/p`) |
| `IQ2_M` `Q6_K` + `.inkx --dense q6` (`d_rp_reg8_q6`) | ~389 MiB | 192.1 (`4.73 t/p`) | 168.2 (`4.12 t/p`) | **172.8 (`4.12 t/p`)** |
| `IQ2_M` `Q8_0` + `.inkx --dense q4` (`d_rp_reg8_q4`) | ~343 MiB | 186.7 (`4.55 t/p`) | 157.1 (`4.55 t/p`) | 162.8 (`3.89 t/p`) |
| `IQ2_M` `Q6_K` + `.inkx --dense q4` (`d_rp_reg8_q4`) | **~319 MiB** | 180.3 (`4.61 t/p`) | 159.0 (`5.00 t/p`) | 140.5 (`3.72 t/p`) |
| `Q4_K` `Q8_0` + `.inkx --dense q8` (`d_rp_reg8_q8`) | ~502 MiB | 128.7 (`4.38 t/p`) | **132.1 (`6.03 t/p`)** | 112.4 (`3.89 t/p`) |
| `Q4_K` `Q8_0` + `.inkx --dense q4` (`d_rp_reg8_q4`) | **~343 MiB** | **133.0 (`4.73 t/p`)** | 116.2 (`5.00 t/p`) | **114.7 (`4.12 t/p`)** |

### Phase 21: TensorFold-Style Factored-Scale `d_rp_tf4` & Fused DFlash 2 Producers (M5 Max, macOS 27.2)

- **Factored-scale `matmul2d(16, 32, 32)` + `0x6400` FP16 bit-trick + software prefetch + 4 KB half-row reduction + fused `half/xsum` producers (`d_norm_xh`, `d2_conv0_xh`, `d2_conv1_norm_xh`, `d2_attn_*_xh`, `d2_swiglu_xh`):**
  - Eliminates **41 dispatches/barriers per draft** (90% of `d_f32_to_f16` calls removed) and cuts `q4` backbone matmuls from `82.85 → 61.20 ms` (**`0.956 ms/draft`**, **−26.1%** vs Phase 20, **2.06×** vs scalar `mvs_b_q4_rp_8`).
  - Total Metal 4 drafting time drops to **`1.81 ms/draft`** (`q4`, **−36%** vs Phase 19's `2.83 ms/draft`), `q6` `136 → 122 ms`, `q8` `147 → 134 ms`.
  - End-to-end `ink-server` (`.inkx --dense q4`, ~343 MiB RSS): `IQ2_M` `code_T0` ABBA **`180.7 → 187.1 tok/s (+3.5%)`**; `Q4_K` **`code_T0` `138.6 tok/s` (`4.73 t/p`, +70% over Plain)**, `code_T08_p95` **`126.6 tok/s` (`5.00 t/p`)**, `math_T0` **`120.7 tok/s` (`4.12 t/p`, +52% over Plain)**.

### Phase 22: Quant-Aware DFlash 2 Fine-Tuning & Q4 QAT Pipeline (M5 Max, MLX)

- **Pipeline (`ink-tool tokenize` + `ink-tool taps` + `tools/gen_dflash2_data.py` + `tools/train_dflash2.py`):** Extracts exact 4-layer target hidden taps (`[n, 9216]` FP16) at **`813 tok/s`** (`IQ2_M` `INKX2 --dense q6`) and runs **KL-Anchored Speculative Distillation** in pure Apple Silicon MLX (`~1.1–1.9 steps/s`, 100% Step-0 parity vs Metal `ink-tool draft`), reconstructing the quantized target's exact 200K-vocab soft distribution directly from tap 3 (`97.79%` exact argmax match) and optimizing Total Variation (`1 - sum min(P_target, Q_stu)`) anchored to the frozen BF16 base drafter.
- **Measured on 54 train / 10 val on-policy `IQ2_M` rollouts (23.7K train tokens, 160 steps in ~95–135 s):**
  - Held-out `val.tapsbin`: BF16 FT `4.645 → 4.680 tok/pass` (`top16: 85.1% → 85.2%`); Q4 STE QAT `top16: 84.6% → 85.0%` (closing 80% of the Q4-vs-BF16 unary gap) and `4.603 → 4.608 tok/pass`.
  - Unseen 7-workload `IQ2_M` `ink-server` ABBA (`.inkx --dense q4`, ~343 MiB RSS): `IQ2M-QAT` lifted `code_T0` **`4.49 → 4.79 t/p` (`155.6 → 169.4 tok/s`, +8.9%)**, `json_T0` **`2.08 → 2.23 t/p` (+7%)**, `rewrite_T0` **`2.21 → 2.43 t/p` (+10%)**, and 7-workload ABBA mean **`131.33 → 133.41 tok/s` (+1.6%)**; `IQ2M-FT` (`--dense q8`) lifted 7-workload average acceptance **`3.50 → 3.59 t/p`**.

### Phase 23: Target Batched `mvs_b_tf`, Non-M5 `d_rp_sg`, & Speculative Pipelining (M5 Max, macOS 27.2)

- **Target batched factored-scale `matmul2d(16, 32, 32)` (`mvs_b_tf_{q8,q6,q4}`, `L = 4..16`, zero sidecar change):**
  - **Batch-16 GPU (`IQ2_M` `INKX2 --dense q6` + shortlist):** `49.31 → 41.19 ms/pass` (**`388.5 tok/s` GPU, +19.7%, −8.12 ms/pass**).
  - **Batch-8 GPU:** `26.75 → 24.33 ms/pass` (**`328.9 tok/s` GPU, +10.0%**). **Batch-4 GPU:** `16.38 → 16.13 ms/pass` (**`247.9 tok/s`**).
  - **8-slot concurrent `ink-server` (128 tok/stream):** `189.4 → 204.2 agg tok/s` (**+7.8%**, `25.5 tok/s/stream`).
  - **7-workload `IQ2_M` DFlash 2 `ink-server` ABBA (`.inkx --dense q4`, incl. fused `d2_ingest` + zero-memcpy rollback):** `149.09 → 151.94 tok/s` (greedy 4-wl `151.07 → 154.26 tok/s`, `code_T0` up to **`200.9 tok/s`**; stochastic 3-wl `146.45 → 148.85 tok/s`).
- **Universal `simdgroup_half8x8` DFlash 2 kernel (`d_rp_sg_{q8,q6,q4}`):** brings native `INKD0001` `.inkx` sidecars + Phase 21 fused producers (41 fewer dispatches/draft) to M1–M4 and Mac Neo (A18 Pro), verified 64/64 exact parity across `q4`/`q6`/`q8`.

### Kernel-order repacking (`ink pack [--dense q8|q6|q4]`) & Adaptive Tree DSpark (M5 Max, Phase 12 baseline)

`ink pack MODEL.gguf [--dense q8|q6|q4]` (or `./tools/download-models.sh --pack [--dense q8|q6|q4]`) writes an `INKX0002` sidecar (`MODEL.gguf.inkx`, auto-detected by `ink` and `ink-server` via zero-copy `mmap`, leaving the `.gguf` untouched). Adaptive Tree DSpark runs automatically when `--dspark` is passed (disable with `INK_NO_TREE=1`).

| Config (`IQ2_M`, M5 Max) | Decode 0-ctx (wall / GPU) | Decode 4K-ctx (wall / GPU) | 200-tok PROSE plain / tree-DSpark (GPU) | 200-tok CODE plain / tree-DSpark (GPU) | 200-tok JSON plain / tree-DSpark (GPU) | Quality vs Q8 (143 pos) |
|---|---|---|---|---|---|---|
| Raw GGUF (prior chain DSpark) | 101.1 / 103.8 tok/s | 90.1 / 92.1 tok/s | 93.6 / 84.9 tok/s | 93.5 / 145.7 tok/s | 93.4 / 121.3 tok/s | reference |
| `INKX2 --dense q8` (lossless, default) | **105.4 / 108.4 tok/s** | **93.4 / 95.7 tok/s** | 100.0 / **96.7 tok/s** | 100.7 / **145.9 tok/s** | 100.1 / **132.7 tok/s** | 100% lossless |
| `INKX2 --dense q6` (6.5 bpw, L2 refit) | **111.8 / 115.1 tok/s** | **98.8 / 101.3 tok/s** | 106.9 / **103.3 tok/s** | 106.7 / **139.9 tok/s** | 106.8 / **148.5 tok/s** | 92.3% argmax, 0.016 med KL |
| `INKX2 --dense q4` (5.0 bpw Q4_1, L2 refit) | **118.7 / 122.2 tok/s** | **103.6 / 106.2 tok/s** | 112.9 / **108.9 tok/s** | 112.5 / **136.0 tok/s** | 112.1 / **122.1 tok/s** | 84.6% argmax, 0.036 med KL |

On `Q4_K` (16.5 GB), lossless `ink pack` (`--dense q8`) lifts short-context decode from `88.1 → 90.1 tok/s` wall (`90.2 → 92.2 tok/s` GPU) with bitwise-identical logits.

### SSD streaming & RAM footprints: Q4_K vs oMLX (M5 Max)

Measured on the same M5 Max against live `oMLX 0.8.2` serving `mlx-community/Inkling-2-Mini-oQ4e-mtp` (`17 GB` steady `phys_footprint`, `23 GB` peak). All `ink` `Q4_K` streaming configs use `Inkling-2-Mini-AD-Q4_K.gguf` (16.5 GB) with `INK_KV=q8`.

| Config | Footprint (`phys_footprint`) | Pinned layers | Decode 0-ctx (wall / GPU) | Decode 4K (wall) | Code 128 + DSpark (GPU / wall) | Prose 128 plain / DSpark (wall) |
|---|---|---|---|---|---|---|
| **oMLX `oQ4e-mtp` (baseline)** | **17 GB steady / 23 GB peak** | all | — | 85.5 tok/s (4K code, MTP) | **100.8 tok/s** / 1.44 s | — / **45.0 tok/s** (3.03 s, MTP) |
| `ink` `Q4_K` resident | ~16.5 GB file (0.4 GiB dirty) | 24/24 | **85.3 / 87.3 tok/s** | **76.5 tok/s** | **114–133 tok/s** / **1.40 s** | **1.84 s (~70 tok/s)** / 2.17 s |
| `ink` `Q4_K` `INK_RAM_MB=14336` | **14.1–14.8 GiB** | 18/24 (+1.81 GB) | 69.7 / 86.9 tok/s | 67.2 tok/s | **133.4 tok/s** / **1.51 s** | — / 2.30 s |
| `ink` `Q4_K` `INK_RAM_MB=12288` | **12.1–12.8 GiB** | 14/24 (+2.12 GB) | 57.1 / 86.3 tok/s | 55.6 tok/s | 131.8 tok/s / 1.80 s | — / 2.69 s |
| `ink` `Q4_K` `INK_RAM_MB=10240` | **10.1–10.8 GiB** | 12/24 (+1.21 GB) | **46.5** / 84.6 tok/s | **45.9 tok/s** | 133.5 tok/s / 2.39 s | — / 3.36 s |
| `ink` `Q4_K` `INK_RAM_MB=8192` | **8.1–8.8 GiB** | 9/24 (+0.91 GB) | 37.7 / 83.6 tok/s | 37.3 tok/s | 133.8 tok/s / 3.03 s | — / 4.35 s |
| `ink` `Q4_K` `INK_RAM_MB=6144` | **6.1–6.6 GiB** | 5/24 (+1.22 GB) | 31.4 / 80.8 tok/s | 31.3 tok/s | 131.2 tok/s / 3.60 s | — / 5.38 s |

**Takeaways vs oMLX (`17–23 GB`):**
- **Fully loaded (`Q4_K` resident vs oMLX):** `ink` is **1.6–1.8× faster on prose** (`~70 tok/s` wall / `80 GPU` plain vs `45 tok/s` oMLX MTP), **slightly faster on code with DSpark** (`1.40 s` vs `1.44 s` wall, `114–133` vs `101 tok/s`), and **1.1–2.1× faster on 1K prefill** (`1,134` exact / `2,165` fast vs `1,028 tok/s`).
- **RAM parity with oMLX's speed:** on general prose/decode, `Q4_K` at **`INK_RAM_MB=10240` (~10.1 GiB — less than half of oMLX's 23 GB peak)** matches oMLX's 45 tok/s prose decode (`46.5 tok/s` wall at 0-ctx, `45.9 tok/s` at 4K). On code with DSpark, `Q4_K` at **`INK_RAM_MB=14336` (~14.7 GiB)** is within 5% of oMLX (`1.51 s` vs `1.44 s` wall) — and **`IQ2_M` at `INK_RAM_MB=6144` (~6.3 GiB)** matches oMLX on code (`1.52 s` wall) and beats it on prose (`62 tok/s` plain / `1.88 s` DSpark) at **3.5× less peak RAM**.

### SSD streaming (IQ2_M)

| `INK_RAM_MB` | Footprint | Decode (wall) | 8K fast fill + 32 dec | Code 128 with DSpark (GPU / wall) |
|---|---|---|---|---|
| unset (all resident) | ~8.7 GB | 100 tok/s | 5.55 s | 156 tok/s / 0.98 s |
| 8192 | 8.1–8.6 GiB | 81 tok/s | — | 114 tok/s / 1.49 s |
| 6144 | 6.1–6.6 GiB | 62 tok/s | 5.80 s (vs 6.72 s sync) | 155 tok/s / 1.52 s |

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

- **In-memory checkpointing** (`ink_session_checkpoint` / `ink_session_restore`, 2K-token wrapped prefix + DSpark): **5.1 ms save / 0.84 ms restore** same-slot, **4.1–4.8 ms** cross-slot GPU-to-GPU clone, bitwise-identical logits, sharing the session's append-only global KV (~95 MB Q8 / ~50 MB Q4 regardless of context length).
- **Persistent `.inkkv` cache** (`ink_session_save` / `ink_session_load`): streams directly into GPU `Private` buffers in 32 MiB `MTLIOCommandBuffer` batches (~7–8 GB/s NVMe, ~40–50 MiB transient overhead), restoring a 64K Q4 context (`755 MB`) in **< 0.1 s** instead of 64 s of prefill.

### Concurrent continuous batching (`ink-server --slots`, M5 Max)

Measured end-to-end over HTTP on M5 Max (`128` generated tokens per concurrent request, greedy `temperature=0`, 100% character-for-character identical output to serial decoding). Cold numbers include fresh prompt prefill and lazy slot allocation; warm numbers reflect cached-prefix concurrent decode.

| Concurrent streams (`N`) | `IQ2_M` `ink-server` warm (cold) | `IQ2_M` per-stream (warm) | `Q4_K` `ink-server` warm (cold) | `Q4_K` per-stream (warm) | Raw `ink_decode_batch` (`IQ2_M` / `Q4_K`, short ctx) |
|---|---|---|---|---|---|
| `N = 1` (serial) | 89.9 tok/s (cold) | 89.9 tok/s | 68.8 tok/s (cold) | 68.8 tok/s | 101.9 / 88.2 tok/s |
| `N = 2` | **131.2 tok/s** (126.5 cold) | 65.6 tok/s | **100.9 tok/s** (89.5 cold) | 50.5 tok/s | 147.4 / 121.7 tok/s |
| `N = 4` | **175.5 tok/s** (159.5 cold) | 43.9 tok/s | **137.4 tok/s** (121.6 cold) | 34.3 tok/s | 201.4 / 168.0 tok/s |
| `N = 8` | **199.1 tok/s** (179.7 cold) | 24.9 tok/s | **157.4 tok/s** (145.6 cold) | 19.7 tok/s | 233.6 / 198.6 tok/s |
| `N = 4` (`IQ2_M`, `INK_RAM_MB=6144`) | **104.2 tok/s** (cold) | 26.0 tok/s | — | — | — |

- **Coding-subagent workload (`IQ2_M`, `--slots 4 --dspark`, 4 simultaneous SSE chat streams sharing a ~1K system prompt):** 3/4 streams clone the primed system-prompt checkpoint GPU-to-GPU in ~4 ms (`source=cross`), batch together during concurrent generation, and seamlessly hand the last surviving stream back to DSpark speculative decoding (**118.8 tok/s aggregate**, 100% exact).

## Apple M4 (10-core GPU), 32 GB, macOS 27.2.1

Metal 4.1 native encoding (`MTL4CommandQueue`), `INKX0002` repacking, 2-bit shortlist `lm_head`, auto-selected exact FP32 prefill (`pf_attn2_f32` + `simdgroup_float8x8` on non-`Apple10` GPUs), `IQ2_XXS` 128-bit half-grid SWAR unpack, zero-divergence 64-bit SWAR `Q2_0` unpack, `DM=8` DSpark tiles, SSD streaming (`MTLIOCommandBuffer`), and Suffix Tree + Adaptive Tree DSpark all run cleanly on Apple M4 (100% bitwise identical across raw, `INKX2`, `batch-8`, and `INK_RAM_MB=6144`).

| Configuration (Apple M4, `IQ2_M`, `INK_KV=q8`) | Phase 10 (`983493c`) | Phase 17 (M4-optimized) |
|---|---|---|
| Decode 0-ctx, raw GGUF | 26.2 / 26.4 tok/s (wall / GPU) | **28.4 / 28.7 tok/s** (`35.16 / 34.84 ms`) |
| Decode 0-ctx, raw GGUF + shortlist `lm_head` | — | **30.0 / 30.3 tok/s** (`33.31 / 32.99 ms`) |
| Decode 0-ctx, `INKX2 --dense q6` (no shortlist / shortlist) | — | **33.1 / 33.5 tok/s** → **35.3 / 35.7 tok/s** (`28.35 / 28.03 ms`) |
| Decode 0-ctx, on-the-fly `--dense q4` + shortlist | — | **36.2 / 36.6 tok/s** (`27.62 / 27.30 ms`) |
| Decode at 4K context (`INKX2 --dense q6` + shortlist) | 24.1 tok/s wall (raw) | **30.5 / 30.8 tok/s** (`32.78 / 32.45 ms`) |
| Decode at 16K context: dense / Quest `--kv-sparse 32` | — | **28.7 / 30.7 tok/s wall** (`29.0 / 31.0 GPU`, `.inkkv` load `44–157 ms`) |
| Decode at 32K context: dense / `--kv-sparse 64` / `32` | — | **26.6 / 29.8 / 30.6 tok/s wall** (`+15%`, `.inkkv` load `72–272 ms`) |
| Batched forward, 4 / 8 tokens per pass (`INKX2 --dense q6` + shortlist) | 57.8 / 63.1 tok/s (`68.8 / 126.4 ms`) | **63.2 / 68.2 tok/s** (`63.27 / 117.39 ms/pass` GPU) |
| Prefill 1K tokens, exact (default) / fast | 93 / 228 tok/s GPU (`11.1 s` / `4.65 s`) | **220 / 237 tok/s GPU** (**`4.65 s` GPU — 2.37× faster exact!**) |
| Short prompt (33 tokens) TTFT, exact | 1,448 ms GPU (`23 tok/s`) | **605 ms GPU** (`55 tok/s`, **2.39× faster**) |
| Code 128 tokens (`INKX2 --dense q6`): plain / `--suffix` / `--dspark` | 26.2 / — / 41.1 tok/s GPU | **35.3** / **57.8** (`4.41 tok/pass`) / **54.3 tok/s GPU** (`13.23 ms` draft) |
| `INK_RAM_MB=6144` decode 0-ctx (`5.95 GiB` `phys_footprint`) | 19.9 tok/s wall (raw) | **21.4 tok/s wall** (`31.3 tok/s` GPU, `--dense q6` + shortlist) |

### `ink-server` concurrent batching, speculation & SSD streaming (Apple M4, `IQ2_M`, `INKX2 --dense q6`)

Measured end-to-end over HTTP on Apple M4 (`temperature=0`, 100% character-for-character identical output across plain, `--suffix`, `--seed-dir`, `--dspark`, and `INK_RAM_MB=6144`):

| Concurrent streams (`N`, 128 tok/stream) | Plain warm (cold) | Plain per-stream (warm) | `--suffix` warm (cold) | `--suffix` per-stream (warm) |
|---|---|---|---|---|
| `N = 1` (serial) | **33.2 tok/s** (29.6 cold) | 33.2 tok/s | — | — |
| `N = 2` | **43.9 tok/s** (40.3 cold) | 21.9 tok/s | **65.6 tok/s** (+49%, 37.8 cold) | **32.8 tok/s** |
| `N = 4` | **56.9 tok/s** (50.9 cold) | 14.2 tok/s | **63.7 tok/s** (+12%, 49.6 cold) | **15.9 tok/s** |
| `N = 8` | **63.0 tok/s** (56.0 cold) | 7.9 tok/s | **61.9 tok/s** (55.8 cold) | 7.7 tok/s |
| `N = 4` (`INK_RAM_MB=6144` SSD streaming) | **38.2 tok/s** (31.6 cold) | 9.6 tok/s | — | — |

- **Single-slot `ink-server` (`IQ2_M` `INKX2 --dense q6`, warmed, 100% exact):**
  - **Code refactor / edit (128–220 tok):** plain `34.7 tok/s` decode (up to `30.8–33.1` at 1K prompt) → **`--suffix` `36.0–37.3 tok/s`** (`+13–15%`, 78–85% acc), `--dspark` `35.8 tok/s` (70–76% acc). `--seed-dir Sources/Ink` indexes 10 files (393K tokens) into the 256K rolling suffix cache in **0.10 s**.
  - **Structured JSON schema (`response_format`, valid JSON):** plain `25.8` HTTP tok/s → **`--dspark` `30.6` HTTP tok/s** (`+19%` on 182-tok schema).
- **M4 scaling takeaway:** Comparing a base 10-core M4 (~120 GB/s) against a 40-core M5 Max (~546 GB/s), decode scales better than raw memory bandwidth (**35.3 tok/s** on ~120 GB/s vs **128.4 tok/s** on ~546 GB/s = **0.275× speed on ~0.22× bandwidth**), while auto-selecting exact FP32 (`simdgroup_float8x8` + 4-SG `pf_attn2_f32`) on non-`Apple10` GPUs lifts exact 1K prefill from **93 → 220 tok/s** (within 7% of `INK_PF=fast`'s 237 tok/s with full FP32 precision). Because M4's 10-core GPU saturates around `~68 tok/s` aggregate (`batch-8 = 68.2 tok/s`, `N=8` server = `63.0 tok/s`, warm `N=2 --suffix` = `65.6 tok/s`), hardware-calibrated `extra[]` cost curves (`!has_neural_accel`) and multi-slot marginal-rate gating prevent cold-request over-drafting while letting 2 concurrent warm users each run at full single-stream speed (**32.8 tok/s/stream**).

## Apple A18 Pro / MacBook Neo (5-core GPU), 8 GB, macOS 27.2.1

MacBook Neo (`AGXMetalG17P`, 5-core `Apple9` GPU, 8 GB unified RAM, `recommendedMaxWorkingSetSize = 5.33 GiB`, `maxBufferLength = 4.00 GiB`, ~50 GB/s sustained DRAM, ~110–152 GB/s SLC) cannot fit `IQ2_M` (8.67 GB) in RAM or wrap a single >4 GiB Metal buffer. Phase 24 adds zero-env-var auto-streaming (`ws - 1312 MiB` ≈ `4.05 GiB` budget, safely below Neo's ~4.45 GiB macOS swap cliff), split resident/pinned Metal buffers (`<= maxBufferLength`), on-demand `token_embd` streaming (−248.5 MiB), full `INKX0002` streaming with repacked prefill kernels (eliminating 653 MiB of duplicate raw `Q8_0` dense tensors), a dual-stride LFU+LRU expert cache (+24–29% more cached experts in the same RAM), zero-sync indirect speculative GPU streaming (`spec_stream` + unified `0/24` pinned cache), exact Belady optimal prefill eviction, `0x6400` FP16 `mvs_q4_rp` + SWAR FP16 `lm_head_q2_screen`, universal `simdgroup_half8x8` `mvs_b_sg` (`L >= 6`) and `lm_head_q2_tc_b` (`L >= 8`), and unlocked 2-bit shortlist inside `ink_decode`/`ink_forward`/`ink_draft` under streaming.

| Configuration (MacBook Neo, 8 GB, `IQ2_M`, `INK_KV=q8`) | Baseline (pre-Phase 24) | Phase 24 (Neo-optimized) | Memory (`phys_footprint`) |
|---|---|---|---|
| Open out-of-the-box (zero env vars) | **Crashed** (>4 GiB `maxBufferLength`) | **0.86 s** (`0/24` pinned, `INKX2 --dense q6`) | **3.97 GiB** |
| Decode 0-ctx (`--n 128`, zero env vars, `--dense q6`) | 3.8 wall / 7.5 GPU tok/s (`INK_RAM_MB=4608`, 61.8% hits) | **8.0 wall / 13.4 GPU tok/s** (`124.9 / 74.4 ms`, 94.5% hits) | **3.97 GiB** |
| Decode 0-ctx (`--n 256`, `--dense q4`, shortlist) | — | **10.6 wall / 16.9 GPU tok/s** (`93.9 / 59.2 ms`, **96.4% hits**; **~13.3 wall / 19.2 GPU tok/s** warm) | **4.09 GiB** |
| Batched forward, 4 tokens/pass (`--dense q4`, shortlist, `--n 64`) | 5.6 wall / 16.4 GPU tok/s (37.5% hits) | **8.4 wall / 15.8 GPU tok/s** (`253.8 ms/pass`, 85.6% hits) | **4.12 GiB** |
| Batched forward, 8 tokens/pass (`--dense q4`, shortlist, `--n 64`) | 6.4 wall / 19.4 GPU tok/s (21.9% hits) | **9.3 wall / 17.9 GPU tok/s** (`447.5 ms/pass`, 79.4% hits) | **4.14 GiB** |
| Prefill 256 tokens (`--dense q4`, Belady optimal eviction) | 12.26 s wall (3,308 MB SSD, `9/24` pinned) | **~9.8 s wall** (57.6% cache hits vs 34.8% LRU, **−4.77 GB SSD I/O**) | **3.98 GiB** |
| Prefill 1,024 tokens (`--dense q4`, Belady optimal eviction) | — | **~22 s wall** (**~46.5 tok/s wall**, 55.3% hits) | **3.98 GiB** |
| Decode at 4K context (`--fill 4096 --n 8`, `--dense q4`, `KV_Q8`) | — | **3.8 wall / 6.7 GPU tok/s** (52.7% hits, zero crash) | **3.99 GiB** |
| `ink-server` real-world multi-domain chat (code / math / prose, 160 tok each, `--dense q4`) | — | **5.3 / 6.0 / 5.4 tok/s** decode (**4.84 tok/s** incl. 4s prefill; 100% exact Plain == `--suffix` == `--dflash`) | **~4.27 GiB** |

- **MacBook Neo takeaways:**
  - **Unified cache + `spec_stream` beats whole-layer pinning:** Pinning 9/24 whole layers wasted ~65% of RAM on cold experts (61.8% hits, 158 MB/tok SSD). Putting 100% of the ~3.0 GiB MoE budget into the dual-stride LFU+LRU cache with zero-sync indirect `spec_stream` hits **94.5–96.4%** (up to ~98% warm, ~17 MB/tok SSD), lifts wall speed **2.81×** (`3.8 → 10.6 tok/s`), cuts open time to **0.86 s**, and avoids A18 Pro's 48-CB/tok DVFS downclocking (**2.26×** GPU speedup: `7.5 → 16.9 tok/s`).
  - **Plain decode beats DFlash 2 on 8 GB streaming:** While DFlash 2 drafting runs in **~8.9 ms/draft** (`d_rp_sg_q4` + unlocked 2-bit shortlist) with 100% character-for-character parity, verifying `L=8` under SSD streaming triggers ~3× more unique expert misses than `L=1` and the ~320 MiB drafter reduces expert cache capacity. On 8 GB MacBook Neo, **Plain `--dense q4`** (or `--suffix` for repetitive edits, 0 MB GPU weight overhead) delivers the highest real-world chat throughput.

### MacBook Neo 2.0 GiB Footprint & Phase 25 Optimizations (Apple A18 Pro, 8 GB)

Measured on the same 8 GB MacBook Neo (`Inkling-2-Mini-AD-IQ2_M.gguf` + `INKX0002 --dense q4`) targeting a **~2.0 GiB `phys_footprint`** (`INK_RAM_MB=2048`) so users can run other apps comfortably alongside `ink`:

| Benchmark (`INK_RAM_MB=2048 --dense q4`, unless noted) | Before Phase 25 | After Phase 25 | Footprint (`phys_footprint`) | Notes |
|---|---:|---:|---:|---|
| **`L=1` decode (`bench --n 128`)** | 231.6 ms/tok wall (4.3 tok/s), 128.1 ms GPU | **143.4–157.4 ms/tok wall (6.4–7.0 tok/s)**, **57.8–57.9 ms GPU (17.3 tok/s)** | **1.98 GiB** (`0.61` pin + `1.29` cache) | **+62% wall, 2.22× GPU** via `SsdPool` + `gpu_awake_wait` + Hit-Overlap + 32-bit `q2_unpack4` |
| **`Batch-8` decode (`bench --n 128 --batch 8`)** | 447.5 ms/pass GPU (at 4.0 GiB!) | **250.1 ms/pass GPU (32.0 tok/s GPU)**, **95.3 ms/tok wall (10.5 tok/s)** | **2.00 GiB** | **1.79× faster GPU in HALF the RAM** via `forward_impl` Hit-Overlap + `gpu_awake_wait` |
| **Default Neo RAM `L=1` (`bench --n 128`, ~4 GiB)** | 152.3 ms/tok wall (6.6 tok/s), 81.3 ms GPU | **98.1 ms/tok wall (10.2 tok/s)**, **57.5 ms GPU (17.4 tok/s)** | **3.97 GiB** | **+55% wall, +41% GPU** |
| **512-tok prefill (`--fill 512`, 2.0 GiB)** | ~21.2 s wall (25.8 GB SSD, `pf_chunk=256` serialized) | **9.04 s wall (56.6 tok/s)**, **5.90 s GPU** (`8.98 s` / **5.03 s GPU** w/ ANE W8A8) | **1.99 GiB** steady-state | **2.35× faster wall** via `pf_chunk=512` + `kp1=cur_ps.pin_gen` GPU/SSD overlap fix |
| **1024-tok prefill (`--fill 1024`, 4.0 GiB)** | 15.39 s wall, 12.36 s GPU (`82.9 tok/s`) | **15.41 s wall, 10.28 s GPU (`99.6 tok/s`)** w/ `INK_ANE=1` (FP16) | **4.00 GiB** steady-state | **−2.08 s GPU (+20%)**, 0 MB persistent RAM; `INK_ANE=1` opt-in for strict default parity |
| **Real `ink-server` 3-prompt chat (`--ctx 4096`)** | 4.09–5.22 GiB (`MTLIO` staging bloat) | **Plain: 2.03 GiB** (`2.08` peak, `4.0–4.7 tok/s` dec) / **DFlash2: 2.22 GiB** (`2.27` peak, `3.73 tok/s` E2E) / **Suffix: 2.48 GiB** | **2.03–2.48 GiB** | **100% char-for-char parity** (`plain == suffix == dflash` on `code`/`math`/`prose`) |

Key Phase 25 engineering findings on Apple A18 Pro:
- **Streamed `lm_head` (`362.3 MiB` Q6_K omitted from RAM) + `KV_Q4` default:** Builds `m->lm_q2_buf` (`138 MiB`) via `F_NOCACHE` `pread`, evaluates the exact top-256 shortlist candidates on CPU via parallel `dispatch_apply` `pread` (`<0.1 ms` cached / `~2.9 ms` random), and streams full-vocab `eval`/sampling through double-buffered 8,192-row `F_NOCACHE` GPU chunks (`~15 MiB` transient). Cuts resident pinned footprint to **0.61 GB** and total `phys_footprint` to **1.98–2.00 GiB** with 100% bitwise `eval` parity (`INK_NO_STREAM_LM=1` disables).
- **4-thread `F_NOCACHE` `SsdPool` + `gpu_awake_wait` + Hit-Overlap:** Eliminates `MTLIO`'s hidden ~1–2 GiB staging bloat while hitting Neo's raw NVMe ceiling (**1.52–1.84 GB/s**). A 1-thread `coherent(system)` + `thread_scope(3)` keep-awake spin kernel (`gpu_awake_wait`, adapted from Splash; `INK_NO_GPU_AWAKE=1` disables) stops Apple9 GPU DVFS from downclocking 2.3× during 2–4 ms SSD stalls (`128.1 → 57.8 ms/tok` GPU). Hit-Overlap (`INK_NO_HIT_OVERLAP=1` disables) runs resident hit experts concurrently with `SsdPool` `pread` of missed experts (`moe_gate_up` in `L=1`, both `moe_gate_up_b` + `moe_down_b` in `L=2..16`), cutting Batch-8 GPU to **250.1 ms/pass (32.0 tok/s GPU)** with 100% bitwise parity.
- **Apple9 `moe_down_q2_0_rp` 32-bit SWAR + software prefetch:** Replacing 64-bit `ulong` SWAR with 32-bit `uint` SWAR + `pp + 1` prefetch speeds `moe_down_q2_0_rp` **−10.8%** (`190.9 → 170.3 us`, `31.3 → 35.1 GB/s`). Reverted `tg_grid` TG-staged LUT (`342.3 us` vs `334.7 us`) and 32-bit `iq2_unpack8` (`350.3 us`) on Apple9.
- **LFU+LRU vs ARC (`INK_CACHE_POLICY=arc|lfu|lru`):** Implemented O(1) scan-resistant `ArcPool`; empirical testing on 128-tok decode showed LFU+LRU (`85.9%` hits) beats ARC (`84.7%`, `+1.55 GB` SSD read) while preserving Belady optimal prefill eviction, so LFU+LRU remains default and ARC is opt-in.
- **Prefill GPU/SSD overlap fix & A18 Pro ANE prefill characterization:** Fixed a 1-line bug in `prefill_impl` where `pf_q_head++` ran before `enqueue_pf()`, zeroing `kp1` and letting Belady evict the currently-executing GPU layer's slots (serializing GPU and SSD). Restoring `pf_chunk = 512` (scratch is already freed after `ink_prefill`) and passing `kp1 = cur_ps.pin_gen` cut 2.0 GiB 512-tok prefill from ~21.2 s → **9.04 s** (**2.35× faster**). Prototyped direct `_ANEClient` MIL dynamic-weight matmuls on A18 Pro's 16-core 35-TOPS ANE (measured **11.5 TOPS** W8A8 at `1.64 ms` for `8664×2304×512`, `0.72 ms` for `2304×3072×512`, `0.55 ms` for fused MoE expert; **3.7 TOPS** exact FP16 at `5.28 ms` / `2.33 ms`, **0 MB persistent RAM**). Wired clean FP16 ANE dense prefill (`QKV+rel+gate+sink` + `out_proj`) with `MTLSharedEvent` GPU↔ANE handoff behind opt-in **`INK_ANE=1`** (cutting 1K-tok GPU compute **−2.08 s / +20%** to `99.6 tok/s` GPU with `0.000–0.022` log-prob delta, while keeping default GPU-only for 100% bitwise parity since dense projections are only 19.7% of Inkling's MoE prefill and 2.0 GiB cold prefill is SSD-bound).

### MacBook Neo Track A Optimizations (`ARC` Default, `L=1` Full Hit-Overlap, 1-Barrier `EXPDEC`, `.inkp`, `INK_TAIL_SKIP`, & ANE W8A16 / Hybrid MoE)

Measured on the same 8 GB MacBook Neo at `INK_RAM_MB=2048 --dense q4` (`1.98–2.05 GiB` `phys_footprint`, `556` expert cache slots) with zero model changes:

| Config (`INK_RAM_MB=2048 --dense q4`) | `L=1` `bench --n 128` (wall / GPU) | `Batch-8` / `Batch-16` `bench --n 128` (wall / GPU) | SSD Read (`L=1` / `B8`) | Quality vs Exact |
|---|---:|---:|---:|---|
| Phase 25 exact (cold cache, LFU, 4 IO thr) | 6.4–6.9 / 17.3 tok/s (`145–157 / 57.9 ms`) | `B8`: 10.5 / 32.0 tok/s (`95.3` / `250.1 ms/pass`) | 16.9 / 15.8 GB | **100% exact** |
| **Track A exact default (`ARC`, 8 IO thr, `.inkp`, `L=1` `dn`-overlap + wide `gu`, 1-bar `EXPDEC`)** | **7.8 / 18.7 tok/s** (`127.6 / 53.4 ms`) | **`B8`: 12.3 / 36.1 tok/s (`221.5 ms/pass`)** · **`B16`: 14.0 / 38.7 tok/s (`414.0 ms/pass`)** | **14.7 / 13.2 GB** | **100% bitwise exact** |
| **`INK_TAIL_SKIP=cold`** (`thr=0.08, rank=6`, cold-only) | **9.1 / 18.3 tok/s** (`110.3 / 54.5 ms`, `.inkp`) | `B8`: **12.7 / 33.0+ tok/s** (`79.0 ms/tok` cold) | **12.4 / 12.2 GB (−26%)** | **89.1% (57/64)** top-1 |
| **`INK_TAIL_SKIP=cold-agg`** (`thr=0.12, rank=5`, cold-only) | **10.2 / 17.9 tok/s** (`98.2 / 55.9 ms`, 93.1% hits) | `B8`: **21.3 / 38.8 tok/s** (`47.0 ms/tok` / **`206.2 ms/pass`**, `.inkp`) | **7.2 / 5.3 GB (−57–67%)** | **84.4% (54/64)** top-1 |

- **Scan-resistant `ARC` default (`INK_CACHE_POLICY=arc|lfu|lru`):** Revisiting `ARC` on **real multi-turn, multi-domain `ink-server` chat** (`--ctx 4096`, `code → math → prose`, 160 tok each, `Plain --dense q4`, 100% exact) proved `ARC` beats static `LFU+LRU` by **+23.0% E2E wall** at identical `2.04 GiB` footprint (`3.56 → 4.38 tok/s` E2E: `code` `3.5 → 4.9`, `math` `4.7 → 5.8`, `prose` `4.2 → 5.1 tok/s` decode), outperforming even `DFlash2 + cold tail-skip` (`4.11 tok/s`) with zero drafter RAM or quality loss. With the Belady `gpu_done` busy guard added to `ArcPool`, 2 GiB 512-tok prefill also improves to **`8.23–8.37 s` (`61–62 tok/s`)**.
- **8-thread `SsdPool` + full `L=1` `moe_down` Hit-Overlap + wide-tile `L=1` `gate_up`:** Bumping `SsdPool` default from `4 → 8` threads (`INK_IO_THREADS`, striped at `512 KB` for `< 4` misses), overlapping resident `moe_down` hits alongside `moe_gate_up` (`moe_down_q2_0_rp_z`, `moe_down_iq4_nl_rp_z`, `moe_combine_1_r` in exact `0..7` order), and widening `moe_gate_up_iq2_xxs_rp` (`8` SGs/TG, `9 KB` `sx[576]`, `128` rows/TG) cut 2 GiB exact `L=1` decode from `135.4 → 127.6 ms/tok` wall (**`7.8 tok/s` exact**) and **`53.4 ms/tok` GPU (`18.7 tok/s` GPU)**, 100% bitwise exact.
- **Hot-expert frequency profile pre-warming (`<model>.inkp`, `INKP0001`):** Accumulates `(layer, expert)` counts during streaming decode, saves atomically on close (`>= 4096` decode ops; `INK_NO_PROFILE=1` / `INK_PROFILE_READONLY=1` / `INK_EXPERT_PROFILE=<path>`), and pre-loads all `556/556` top experts (`1,292.3 MB`) in one offset-sorted sequential batch in **0.81–0.98 s (`1.31–1.61 GB/s`)** (`INK_NO_PREWARM=1` disables).
- **Cold-aware route tail skip (`INK_TAIL_SKIP=cold|cold-agg|turbo|turbo-max|<kv>`):** Opt-in (default `off` = 100% exact) router filter (`route_group_b_ts` + `moe_combine_1`). In `cold` mode, resident cache hits are never skipped.
- **1-barrier `rb`-amortized `EXPDEC` batched MoE (`moe_gate_up_iq2_xxs_b_rp`, `moe_down_q2_0_b_rp`, `moe_down_iq4_nl_b_rp`, 100% bitwise exact):** Stages the full activation vector once per 2-entry pair (**1 barrier total**, zero inner-loop barriers) amortized across wide row tiles (`128` rows/TG `gate_up` @ `18 KB`, `64` rows/TG `Q2_0`/`IQ4_NL` `down` @ `9 KB`). Lifts exact **`Batch-8` GPU to `221.5 ms/pass` (`36.1 tok/s` GPU)**, exact **`Batch-16` GPU to `414.0 ms/pass` (`38.7 tok/s` GPU, +18.2%)**, and `Batch-8` w/ `.inkp + cold-agg` to **`206.2 ms/pass` (`38.8 tok/s` GPU / `21.3 tok/s` wall)**.
- **ANE W8A16 Dense (`INK_ANE=1|w8a16`, `INK_ANE=fp16` fallback) & Concurrent Hybrid GPU+ANE MoE Prefill (`INK_ANE=all` / `INK_ANE_MOE=<K>`):**
  - Per-row symmetric INT8 weights × FP16 activations (`ane_pack_w_i8_rp_{q8,q6,q4}`, `qkv = 3.57 ms`, `out = 1.10–1.30 ms`, half IOSurface RAM, `0 MB` persistent) cuts 4 GB **1K-tok prefill** `15.06 → 13.49 s` wall (**+11.6% wall**, `75.9 tok/s`) and `12.98 → 10.44 s` GPU (**+24.3% GPU**, `98.1 tok/s`), and **512-tok prefill** `6.99 → 6.60 s` wall (`77.6 tok/s`) / `5.88 → 4.73 s` GPU (`108.1 tok/s`) with 5/5 top-1 exact match (`0.012` log-prob delta).
  - Concurrent 4-slot W8A16 fused MoE expert (`AneMoeCtx`, exact Inkling softcapped SwiGLU MIL, `0.90 ms/expert`, 5/5 top-1 exact match) pushes 512-tok GPU compute to **`4.04 s` (`126.8 tok/s` GPU, +45.6% GPU vs GPU-only)**; ready for zero-sync static expert partitioning once Track B eliminates NVMe streaming during prefill.
- **Next (Phase 26 / Track B on M5 Max):** Reaching **30+ tok/s wall at ~2.0 GiB** requires offline model re-encoding (layer-adaptive expert pruning + `~1.5 bpw` experts + `q3_step4` dense + compact `~120 MiB` DFlash 2) so all experts fit 100% resident in RAM. See the transfer-ready blueprint in [NEO_2GB_PLAN.md](NEO_2GB_PLAN.md).

### MacBook Neo Track B Results (`Inkling-2-Mini-Neo-2GB.gguf` — `TQ1_5` 1.625 bpw + `Q3` Dense + Compact Mmap)

Measured on the same 8 GB MacBook Neo (`AGXMetalG17P`, 5-core `Apple9` GPU, `recommendedMaxWorkingSetSize = 5.33 GiB`) using the Track B pruned `56`/`32`-expert `TQ1_5` + `Q3` dense `INKX0003` model (`1.80 GB` `.inkx` + `2.98 GB` `.gguf`, 100% RAM-resident with zero SSD expert streaming) and `Inkling-2-Mini-Neo-2GB-DFlash2-QAT-Q8_0.gguf` (`234 MB` `.inkx`):

| Benchmark (MacBook Neo, 8 GB, `Neo-2GB`) | Track B Baseline (`edfbd95`) | **Apple9-Optimized (`compact mmap` + `half4`/`tg_lut[512]`)** | Speedup |
|---|---:|---:|---:|
| **Model open** | `0.18 s` | **`0.05 – 0.09 s`** | **~3× faster** |
| **`L=1` decode (`n=64`, wall / GPU)** | `14.3 / 14.4 tok/s` (`70.0 / 69.5 ms`) | **`18.2–19.0 / 18.6–19.3 tok/s` (`52.5–55.1 / 51.7–53.8 ms`)** | **+33% (+4.3× vs 2 GiB `IQ2_M`)** |
| **`Batch-4` (`n=64`, wall / GPU)** | `19.9 tok/s` (`200.9 ms/pass`) | **`30.0 / 30.3 tok/s` (`132.0 ms/pass`)** | **+52%** |
| **`Batch-6` (`n=60`, wall / GPU)** | — | **`32.9 / 33.2 tok/s` (`180.9 ms/pass`)** | — |
| **`Batch-8` (`n=64`, wall / GPU)** | `24.3 tok/s` (`328.8 ms/pass`) | **`37.1 / 37.5 tok/s` (`213.1 ms/pass`)** | **+54%** |
| **`Batch-16` (`n=64`, wall / GPU)** | `26.4 tok/s` (`605.5 ms/pass`) | **`42.7 / 43.1 tok/s` (`371.1 ms/pass`)** | **+63%** |
| **`Prefill 512` GPU (wall / GPU)** | `55.4 / 80.7 tok/s` (`9.25 / 6.35 s`) | **`65.2–67.2 / 87.7–89.5 tok/s` (`7.62–7.85 / 5.72–5.84 s`)** | **+21% wall** |
| **`Prefill 512` `INK_ANE=1` W8A16** | `67.3 / 104.7 tok/s` (`7.61 / 4.89 s`) | **`72.8 / 110.7 tok/s` (`7.03 / 4.63 s`)** | **+31% vs GPU baseline** |
| **`Prefill 512` Hybrid GPU+ANE MoE (auto default)** | — | **`79.3–89.4 / 183–252 tok/s` (`5.73–6.46 / 2.03–2.80 s`, cold MIL)** | **+44% wall / 3.1× GPU** |
| **`Prefill 1024` Hybrid GPU+ANE MoE (auto default)** | `71.4 tok/s` GPU-only (`14.35 s`) | **`95.4–105.7 / 167–220 tok/s` (`9.68–10.73 / 4.65–6.14 s`)** | **+35–48% wall** |
| **`Prefill 4000` Hybrid GPU+ANE MoE (auto default)** | `71.8 / 75.1 tok/s` GPU-only (`55.68 / 53.23 s`) | **`131.9 / 175.7 tok/s` (`30.32 / 22.77 s`, ~`145 tok/s` steady-state, `0.83 GiB`)** | **+83.6% wall / 2.34× GPU** |
| **Warm `ink-server` 763-tok prefill (`--ctx 4096`)** | `79 tok/s` (`9.70 s`, `814 MB` dirty) | **`104 tok/s` (`7.36 s`, `935 MB` dirty, zero MIL recompile)** | **+31.8% TTFT** |
| **`Gen 128` `DFlash2-QAT` (`ink-tool`, GPU)** | **OOM** (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) | **`29.1–30.9 tok/s` GPU (`4.13–4.41 tok/pass`)** | **Unblocked + fast** |
| **3-Domain `ink-server --ctx 4096` Plain** | — | **`15.7 tok/s` decode / `13.9 tok/s` wall (`777 MB` dirty `phys_footprint` / `799 MB` peak)** | **+3.6× vs 2 GiB `IQ2_M` (`4.38 tok/s`)** |
| **3-Domain `ink-server --ctx 4096` `--dflash`** | **OOM** | **`14.9–16.2 tok/s` decode (`896 MB` dirty `phys_footprint` / `922 MB` peak)** | **Zero OOM** |

- **Compact mmap-resident mode + clean `lm_head` mmap slice (`Sources/Ink/ink_engine.mm`):** When a repacked `.inkx` sidecar supplies both dense and MoE weights, drops the dead multi-GB raw GGUF Metal buffer (compacting only `~63 MiB` of norms/convs/routers into `m->weights`, streaming `token_embd` on demand, and clean-mmapping ONLY the `380 MB` `Q6_K` `lm_head` slice into `m->lm_head_buf`), keeping Metal 4 active, cutting Neo-2GB Metal working set from `4.78 GB → ~2.1 GiB`, eliminating `DFlash2-QAT` Metal OOM, and reducing `L=1` wall-vs-GPU overhead to `0.8 ms/tok` (`0.35 GiB` dirty `phys_footprint` in `bench`, `777–896 MB` in `ink-server --ctx 4096`).
- **Apple9 `TQ1_5` & `Q3` kernel optimizations (`Sources/Ink/ink_kernels_metal.h`):**
  - Pre-negated 2 KB `threadgroup uint tg_lut[512]` (1-instruction LUT lookup, zero sign-flip branches/XOR, verified +4–12% over `constant` memory on `Batch-8`/`Batch-16` and +12% on prefill), `threadgroup half4` FWHT-128 activations + native FP16 `dot(half4, half4)`, pre-issued 4-row bitfield loads with a single `if (cross)` branch, 4-token amortization (`sx[4][576]` / `sa[4][288]`) in batched MoE, and split-expert `moe_down_tq15_rp_z` (`grid=(8, H/64)`, `4.25 KB` TG mem, 1 barrier total) + `moe_combine_1_r`.
  - Native 32-bit `0x64006400u` FP16 `half4` `q3_unpack8_h` in `mvs_q3_rp` (`L=1`), `mvs_b_q3_rp_t` (`L=2..16`), and `mvs_b_sg_q3` (restoring **100% bit-for-bit `L=1 == Batch-4 == Batch-8` parity** on `eval` and cutting `mvs_q3_rp` −28.5% to DRAM bandwidth), plus enabling `lm_head_q2_tc_b_8` at `L >= 4` on Apple9 (−14 ms/pass on `L=5..7`).
  - Verified zero regression on `Inkling-2-Mini-AD-IQ2_M.gguf` (`eval` bit-for-bit identical).
- **Concurrent Hybrid GPU+ANE `TQ1_5` MoE Prefill (auto-enabled on `Neo-2GB` for `L >= 256`, `INK_ANE=0` to disable):**
  - `ane_pack_moe_gu_tq15_rp` packs `TQ1_5` gate/up weights directly in the FWHT-128 rotated domain (zero outliers → lower INT8 quantization error, sharing rotated `s->p_y` with GPU), while `ane_pack_moe_dn_tq15_rp` applies exact in-register inverse `fwht128_sg` so the existing fused W8A16 `AneMoeCtx` softcapped-SwiGLU MIL graph runs unmodified (`16/16` exact greedy token match on 256-token prefill).
  - 8-slot (`2×4`) ping-pong double-buffered `AneMoeCtx` (`N=128` default on pruned models) with separate `ev_pack` (GPU→ANE) and `ev` (ANE→ANE/GPU) `MTLSharedEvent`s streams waves continuously on ANE while GPU executes remaining light experts (`fwht128_act_tiles` rotates only GPU tiles), and keeps compiled ANE contexts warm across turns in compact-mmap mode (`INK_ANE_TRANSIENT=1` to release immediately). Cuts 4K prefill from **`55.68 s → 30.32 s` (`131.9 tok/s` wall, +83.6%)** and warm 763-tok `ink-server` prefill from **`9.70 s → 7.36 s` (`104 tok/s`, +31.8%)** at `935 MB` dirty `phys_footprint`.

### Neo-2GB single-token decode audit (A18 Pro, baseline `3eb3161`)

Run `INK_PROFILE=1 .build/release/ink-tool bench models/Inkling-2-Mini-Neo-2GB.gguf --n 32` for kernel shares. Use separate unprofiled runs for wall time. At short context, gate/up took 36.3% of profiled time, Q3 dense 29.4%, down 20.1%, and the vocabulary screen 6.4%. The unprofiled baseline spent only 0.8–1.2 ms/token outside GPU time in the 96-token runs.

**Experiment left out of the default path.** Each resident MoE pass repeats top-8 selection in 144 gate/up and 288 down threadgroups. Computing the IDs once in a separate SIMD group and sharing them via `b_ids` preserved byte-identical logits for `eval --tokens 1,2,3,42,1234,987,16,9988`. In order, unprofiled `bench --n 96` wall times were 51.94 (shared), 54.48 (baseline), 56.74 (baseline), 57.36 (shared) ms/token. The 1.7% mean reduction was smaller than run-to-run variation and reversed in the second pair. Both builds reported 0.35 GiB footprint.

**Packed TQ1_5 decode experiments.** Both gate/up and down changed together. Each measured variant matched the eight-token logit dump above byte for byte. Times are mean wall ms/token for each build within the same run sequence. B denotes baseline and V denotes variant.

| Change | Tokens/run | Order | Baseline | Variant |
|---|---:|---|---:|---:|
| Load 24 words cooperatively, shuffle both sides of each field | 48 | BVVB | 53.40 | 64.99 |
| Build eight overlapping 30-bit windows per row, four shuffles per lane | 48 | BVVB | 53.65 | 56.36 |
| Original loads, unroll subblock loop by three | 64 | VBBVBVVB | 61.02 | 60.46 |

Both shuffle versions regressed. Unrolling reduced mean latency by 0.9%, but individual pairs changed direction and the baseline drifted from 57.59 to 63.87 ms/token. Retain the original kernels. A separate experiment could stage the gate/up input FWHT once per pass since all 144 groups transform the same vector. Preserve the half conversion point and compare full logits.

### Isolated Neo gate/up and down profiles

On the A18 Pro, `INK_PROFILE=1 .build/release/ink-tool bench models/Inkling-2-Mini-Neo-2GB.gguf --n 96` attributed 33.8% to gate/up and 18.5% to down (4,656 dispatches each including warm-up). The profiler disables Metal 4 encoding, separates dispatches and scales timestamp deltas to command-buffer duration. Use these shares for orientation only.

`tools/neo_profile.mm` patches the kernel source by text, so this section and the next two need a checkout from before
the interleaved `TQ1_5` layout (`aeefb0f`). For current kernels use `tools/neo_kernel_probe/`, and see
[Faster expert kernels](NEO_FULL_MODEL.md#faster-expert-kernels).

Build and run the independent diagnostic from the repository root.

```sh
clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation tools/neo_profile.mm -o /tmp/neo-profile
/tmp/neo-profile models/Inkling-2-Mini-Neo-2GB.gguf.inkx > /tmp/neo-profile.csv
```

Each sample divides GPU command-buffer time by 16 serial dispatches, one per layer using the first eight real experts, fixed synthetic logits and sine-wave activations. Two warm-up rounds precede 40 shuffled rounds. Original median times were 396.2 µs gate/up and 200.3 µs down. The gate/up projection processes twice as many weights (8 × 2304 × 2304 versus 8 × 2304 × 1152). Both take about 9.4 ps per logical weight in aggregate.

| Diagnostic change | Gate/up | Down |
|---|---:|---:|
| Reuse only 16 four-row blocks per expert | +2.4% | +0.5% |
| Direct expert IDs | 0.0% | −1.0% |
| Bypass FWHT | −0.4% | −0.2% |
| Ignore fields crossing word boundaries | −7.8% | −9.1% |
| Fold both indices into one lookup and duplicate the half pair | −20.4% | −19.1% |
| Replace codebook decode with a replicated scaled scalar | −31.3% | −34.0% |
| Process 9/18 or 5/9 inner iterations | −49.0% | −42.2% |

Values are medians of 100 × (probe / original − 1) within each round. The one-lookup probe was faster in 35/40 gate/up and 36/40 down rounds. Probes intentionally change results and can change compiler scheduling, register use and arithmetic. Effects overlap and cannot be added. These timings implicate the inner unpack/lookup/dot sequence, especially codebook expansion. They do not distinguish threadgroup bank conflicts, instruction throughput, occupancy or stalls. Smaller weight footprints alone showed no consistent win. The earlier FWHT staging idea has low priority given this result.

### Exact TQ1_5 lookup layouts on A18 Pro

Recompile the harness above and run `/tmp/neo-profile models/Inkling-2-Mini-Neo-2GB.gguf.inkx --lut`. The first untimed round compares all 16 layers of each isolated kernel output byte for byte against the original. The table generator checks the sign identities for all 4,096 windows. For window w the original uses two 32-bit pairs indexed by w >> 3 and w & 511. Bit 11 flips only the first pair's two signs. Thus 2,048 entries of eight bytes plus an XOR on the first word recover the full table exactly.

Median paired dispatch latency changes relative to the original 512-entry threadgroup table, three runs of 40 rounds each. The first two runs preceded the addition of the output check.

| Layout | Gate/up (%) | Down (%) |
|---|---:|---:|
| full, 4096 constant entries | +34.4 / +41.1 / +34.2 | +34.0 / +34.1 / +34.0 |
| constant512, two constant reads | +15.3 / +15.1 / +16.3 | +13.1 / +12.8 / +13.0 |
| tg256, two reads plus signs | 0.0 / 0.0 / −0.7 | +0.5 / +0.4 / −1.4 |
| tg2048, one threadgroup read plus signs | −0.7 / −1.6 / −3.2 | −6.6 / −6.1 / −7.4 |

Temporary engine builds applying each layout to both kernels and tg2048 to down alone matched the baseline 12,865,536-byte logits dump for `eval --tokens 1,2,3,42,1234,987,16,9988,33000,117,740,200,999,55,98765,1337` (SHA-256 `e6c35c8df170ba1062779bfcf056440ebe47ba5f326e6fe645542a8f0962324c`). Down-only tg2048 won three of four adjacent pairs in `bench --n 64` (BDDBDBBD, B baseline, D down-only). Mean wall latency fell from 60.27 to 59.50 ms/token. Baseline ranged from 54.19 to 63.12 ms/token, so retain the production default pending more precise end-to-end measurement.

### TQ1_5 2,048-entry table initialization on A18 Pro

Rebuild the diagnostic above and use `NEO_SEED=42 /tmp/neo-profile models/Inkling-2-Mini-Neo-2GB.gguf.inkx --init`. Seeds 42, 17, 91, 123 and 206 give 200 shuffled rounds. These are median paired **whole-dispatch latency changes** against tg2048, with identical inner decode arithmetic. Timings include initialization and the rest of each projection.

| Initialization | Gate/up | Down |
|---|---:|---:|
| unrolled, explicit unroll of the original copy | −0.07% | −0.02% |
| wide, copy two entries per store | −0.83% | −1.54% |
| pairs, synthesize from 512 packed pairs | −0.95% | −2.25% |
| wide_pairs, synthesize two entries per store | −1.05% | −3.27% |

For thread t and iteration i, adjacent entries 2t + 512i and 2t + 512i + 1 share a high pair indexed by (t >> 2) + 64i. Load the two low pairs once per thread, then emit four uint4 stores. This retains the 16 KiB threadgroup table. The variant beat tg2048 in 123/200 gate/up and 136/200 down rounds, with lower median latency in four and five runs respectively. Relative to the production 512-entry kernel it reduced paired median latency 3.35% and 9.62%. The pairs-only variant was slightly better for gate/up versus production, so the gate/up ranking depends on the comparison.

All variants matched the production kernel output bytes for each of 16 layers in both projections. Using the same 16-token eval sequence above, all four new initializers, tg2048 and the two separate wide_pairs gate-only and down-only builds matched the production logit dump and SHA-256 above. Engine changes were temporary. No end-to-end throughput estimate is inferred from these dispatch measurements.

### Neo wide_pairs in greedy generation

A temporary comparison build compiled both production and wide_pairs pipelines in one Metal library. Three sessions shared the model and independently decoded the same plain-text prompt using the production greedy shortlist. Each session warmed up for four tokens, then generated 96 timed tokens. All six session orders occurred four times per prompt in matched blocks of four tokens. Timing includes ink_decode and ink_argmax, excludes prefill, and uses no per-kernel profiler. All generated token IDs matched, including warm-up. This fixed-length test continued regardless of stop tokens.

| Wall tokens/s | Production | Down only | Both | Both vs production |
|---|---:|---:|---:|---:|
| Python merge | 17.08 | 17.36 | 17.79 | +4.12% |
| Cycling math | 15.62 | 15.89 | 16.30 | +4.39% |
| Lighthouse story | 15.08 | 15.20 | 15.66 | +3.81% |
| All 288 timed tokens per mode | 15.89 | 16.10 | 16.54 | +4.10% |

Both kernels together won 67/72 blocks (62.95 → 60.47 ms/token wall, 62.60 → 60.08 ms/token GPU). Down only won 57/72 (+1.35% aggregate throughput). Each prompt ran at a different point in the test, so compare configurations within rows.

A separate localhost /v1/chat/completions test used ink-server with one slot, context 4096, temperature zero, and the same three prompts with chat formatting. Four process launches ran production, both, both, production. Each had an untimed eight-token warm-up then three 48-token responses. All response choices matched by SHA-256 per prompt. Across six requests per mode the logged decode throughput rose from 16.10 to 16.35 tok/s (+1.6%, based on rounded server logs). Client latency including prefill averaged 4.200 vs 4.171 s (−0.7%). The first production run beat the first optimized run, while the second optimized run beat the final production run. This sample does not establish a repeatable request-level improvement. Production sources and release binaries were restored.

### Neo default after verification

Single-token TQ1_5 gate/up and split down now use the 2,048-entry table on Metal devices named `Apple A18 Pro` with at least 21 KiB of threadgroup memory. The production initializer derives both signs directly from the canonical 256-entry codebook and writes two entries at a time. It needs no generated constant table or model repack. Other devices retain the 512-entry path. Batched and prefill kernels are unchanged.

The `--init` diagnostic now includes `neo_default` alongside the historical `wide_pairs` prototype and 512-entry baseline. With seed 314, both production helpers matched the baseline outputs on all 16 layers. Fresh pre-change and default release binaries produced byte-identical full logits on the 16-token sequence above and 64 additional tokens from Python `random.Random(314).sample(range(200000), 64)`. The latter dump was 51,462,144 bytes with SHA-256 `377aa67f50d088136bf086f094beb7f6e75226b716ff19733003cdbc3785c814`.

### Neo-2GB greedy DFlash2 and suffix verification

On A18 Pro with the resident Neo-2GB model, a single active greedy server request can now compare weak suffix matches with DFlash2. Strong suffix matches still skip the neural draft. When a draft has already run, the server includes its cost for every candidate width, including single-token fallback. Verified misses trigger backoff and a fully accepted proposal clears it. In one initial trace the old policy spent 63 of 112 passes in cooldown without verifying a proposal and discarded another 15 drafts after running the drafter.

The batched TQ1_5 Metal kernels specialize the inner loop for one to four assignments per expert tile. Greedy Neo tree verification keeps the single-token projection arithmetic at six or more rows. The server also trims trees where a sibling would push a path into a different eight-key attention block. Both changes address observed greedy output drift. Explicitly setting `INK_TARGET_TF_MINL` overrides the projection choice.

| Server configuration | Code tok/s | Math tok/s | Story tok/s | Aggregate decode tok/s | Including prefill tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 15.61 | 14.68 | 15.13 | 15.13 | 12.08 |
| Previous suffix + DFlash2 | 15.80 | 15.76 | 16.00 | 15.85 | 12.67 |
| Revised suffix + DFlash2 | 17.27 | 17.66 | 19.60 | 18.12 | 14.19 |

Release builds, context 4096, one slot, QAT Q8_0 draft, temperature zero. Each process ran an eight-token warmup followed by three 64-token chat requests. The order was revised, previous, plain, previous, revised. Rates use total tokens divided by total time, with decode times taken from server logs. The previous build included per-pass timing logs. All six revised replies matched plain response choices and token counts. Previous math and story replies diverged, so those comparisons include differences in generated work. These short prompts do not exercise the wide ANE prefill path.

```bash
python3 tools/check_neo_decode.py models/*Neo-2GB.gguf models/*Neo*DFlash*.gguf
```

#### DFlash2 capture and acceptance checks

The Neo QAT draft declares `dflash.target_layers = [5, 23, 41, 48]`. The first three features are the residual inputs to zero-based visits 5, 23 and 41 of the unrolled target. Ink captures them just after visits 4, 22 and 40. The fourth feature is the normalized output consumed by the LM head. Packing and loading check any declared list against these four slots. Older files without the key still use the fixed layout.

For a diagnostic replay, the three 96-token greedy continuations from the decode check supplied 45 anchors each, spaced two tokens apart. Each anchor used the preceding context and allowed seven predictions. The sum of consecutive correct top choices across 135 anchors was 442 with the declared taps, 416 one visit earlier and 398 one visit later, holding the final norm fixed. Disabling the vocabulary shortlist or fused drafter kernels independently gave 442 each. Repacking the QAT draft backbone to Q8 gave 447. These are overlapping samples of three replies, so use them to check wiring, not to estimate throughput.

In server logs, `dflash2` counts accepted tokens over verified neural rows, including unused siblings in the denominator. `first hits` counts passes accepting at least one proposal, including a matching alternate branch. `lookup` covers suffix and fallback prompt copies. The decode check excludes warmup and reports accepted tokens per neural verification. A higher fraction can come from checking fewer rows, so compare all three metrics alongside wall time. With no `--dump`, `ink-tool draft` uses the normal shortlist. Dumping logits requires the full head.

For greedy Neo DFlash2 trees, `root alternatives` counts matches among verified alternatives to the top first token. `omitted matches` counts passes where no verified first token matched but an unverified alternative in the draft pool did. The target already supplies the first prediction, so neither counter requires extra inference. They exclude suffix copies and passes without tree verification.

On six 96-token prompts, the hybrid scheduler advanced on 122 of 144 neural passes. Seven advances came from 20 verified alternatives. Of the 22 misses, 11 had a matching alternative in the pool. That is an upper bound on recoverable first hits at those positions. Verifying more siblings can displace deeper continuations. In a paired trial, recalibrating from all proposed children of visited parents and skipping incompatible attention blocks during selection gave 115 of 139 first hits and 15.51 tok/s versus 15.84 tok/s for the existing scheduler. Both produced identical response choices. In a separate paired trial, retrying immediately after one miss and clearing backoff on any hit improved first hits from 81.9% to 84.1% and accepted tokens per verification from 1.99 to 2.21. Decode fell from 15.29 to 14.79 tok/s. These short runs show variability even between baseline runs. The scheduler stays unchanged.

```bash
python3 tools/check_dflash2_taps.py
python3 tools/check_neo_decode.py models/*Neo-2GB.gguf models/*Neo*DFlash*.gguf --tokens 96
python3 tools/check_neo_decode.py models/*Neo-2GB.gguf models/*Neo*DFlash*.gguf --tokens 96 --holdout
```

For a throughput comparison, add `--baseline-server /path/to/previous/ink-server` to both decode commands. This runs both binaries with the same draft and suffix settings and reverses their order for the holdout set. The default comparison checks plain greedy output. Both modes compare reply choices and completion counts and exclude warmup from aggregate throughput.

#### Neo greedy tree verification

On A18 Pro, five-, six- and eight-row Q3 trees prepare each dense input once per projection. Each group of eight values contributes two half-precision vectors and one FP32 sum in the same order as the original projection. The prepared inputs reuse the existing dense scratch buffer. This path covers greedy DFlash2 and suffix trees on resident Neo models. Other widths retain the original kernel. The scheduler, attention block guard, stochastic sampling and ANE prefill are unchanged.

The fixed-work check rotates binary trees of two through eight rows through the same positions and commits only the root. It reports GPU and wall time for the target forward pass, excluding drafting, rollback and the first warmup round. Build a copy against each release library, then compare columns 1, 2 and 5 for exact greedy prediction matches. The synthetic token stream isolates verification cost and does not measure acceptance.

```bash
swift build -c release
clang++ -std=c++17 -O3 -I Sources/Ink/include tools/bench_neo_tree.cc \
  .build/release/libInk.a -framework Accelerate -framework Metal -framework Foundation -framework IOSurface -o /tmp/bench_neo_tree
/tmp/bench_neo_tree models/*Neo-2GB.gguf 6 > /tmp/neo_tree.csv
```

In a same-process comparison, alternating the original and specialized projections over six measured rounds reduced median paired GPU time by 14.0% at five rows, 8.9% at six and 5.6% at eight. A separate release comparison ran the original, prototype, prototype and original with six measured rounds per process. Across five through eight rows, total GPU time fell from 12.03 to 10.85 seconds. The seven-row prototype regressed by 3.3% and the smaller trees had much less consistent gains. The final dispatch limits specialization to the three widths above. Device speed varied substantially across processes, so use paired measurements and check the server separately.

The final build matched all 210 argmax IDs across 42 fixed trees and all six 96-token greedy replies against the saved hybrid server. With an eight-token warmup per process and reversed order on the holdout, client throughput including prefill was 9.21 → 10.10 tok/s. The first set measured 9.62 → 9.91 and the holdout 8.83 → 10.31. One baseline server timer exceeded the client duration, so there is no valid combined decode-only rate. Device variability and the small sample limit the throughput estimate.

### Neo-2GB server startup and sparse prefill

On A18 Pro with the resident pruned TQ1_5 sidecar, the server now reads one byte per mapped sidecar page in the background during startup. With a drafter and a mapped LM head it also builds the existing 138 MiB Q2 shortlist early. Only the inference thread publishes the completed buffer to Metal. This brings forward CPU work, SSD reads and memory use, including on an idle server. Set `INK_NO_READ_AHEAD=1` to restore lazy startup. The OS can reclaim clean mapped pages, so the benefit depends on memory pressure.

For FP32 Metal prefill tiles with up to eight assignments, each SIMD group stages its own inputs and synchronizes locally within the reduction loop. The larger tiles and ANE scheduling stay unchanged. The 40-token prefill cache matched the previous build byte for byte.

TTFT measures HTTP request to first nonempty content or reasoning delta, excluding server launch, idle time and empty role chunks. Both versions used one slot, 4096 context, the same DFlash2 QAT Q8_0 drafter, suffix lookup and greedy generation. Each process handled a 35-token code prompt followed by a 36-token story prompt. The baseline included the preceding greedy draft scheduling improvements.

| Time after listening | Previous first request | Revised first request | Revised mean reduction |
| --- | ---: | ---: | ---: |
| Immediate, one pair | 3.481 s | 3.151 s | 9.5% |
| Four seconds idle, two pairs in opposite orders | 3.912 / 3.869 s | 1.908 / 3.543 s | 29.9% |

For the immediate pair, process launch to first text fell from 4.063 to 3.754 seconds. The two idle trials varied substantially. These results measure startup latency and give no estimate of sustained decode speed.

```bash
python3 tools/check_neo_decode.py models/*Neo-2GB.gguf models/*Neo*DFlash*.gguf --ttft-idle 0
python3 tools/check_neo_decode.py models/*Neo-2GB.gguf models/*Neo*DFlash*.gguf --ttft-idle 4
```

### Neo-2GB hybrid prefill above 512 tokens

On Apple A18 Pro with a resident pruned TQ1_5 model, default hybrid prefill now pairs complete 512-token passes. Each pair shares a 1,024-token dense graph and packs up to 256 assignments per ANE expert batch. Attention and expert selection retain their original 512-token boundaries. The final partial pair uses the previous schedule. A 1,601-token call therefore runs 1,024 + 512 + 65. Set `INK_PF_CHUNK=512` to reduce memory use or reproduce the old schedule. Forcing 1,024 explicitly also widens partial pairs and can change their results.

The original wide experiment ranked experts by total assignments across 1,024 tokens. This moved some assignments between W8A16 on the ANE and TQ1_5 on Metal, changing 200,057 of 200,058 final logits and the fifth greedy token on the README prompt. The corrected planner counts assignments separately for each half, applies the same thresholds and tie breaks, then batches assignments for each backend. This restored all 200,058 logits byte for byte and matched all 12 greedy tokens tested.

Metal packs weights for the ANE and handles the remaining assignments. Its TQ1_5 prefill kernels load a circular 30-bit window for each four overlapping indices and skip empty eight-token blocks in FP32 matrix multiplies.

Run both configurations with the same text. The first run includes first-use costs. Later runs reset session state and keep the ANE graphs warm. Timing excludes tokenization, model open and decode. The command reports the next greedy token ID for each pass. Repeated runs cannot be combined with a loaded KV cache.

```sh
model=models/Inkling-2-Mini-Neo-2GB.gguf
INK_ANE_LOG=1 INK_PF_CHUNK=512 .build/release/ink-tool bench "$model" --fill 1024 --in README.md --repeat 3 --n 1
INK_ANE_LOG=1 .build/release/ink-tool bench "$model" --fill 1024 --in README.md --repeat 3 --n 1
python3 tools/check_neo_prefill.py "$model"
```

The regression check verifies ANE graph sizes and compares serialized session state including logits, convolution history and KV data. It uses README text for 1,024 tokens and deterministic synthetic inputs for the other lengths.

| Release build, README prompt | First pass (s) | Warm passes (s) | Warm tok/s |
|---|---:|---:|---:|
| Hybrid, forced 512 | 11.60 | 8.71, 9.20 | 114.3 |
| Hybrid, paired default | 8.70 | 5.69, 5.42 | 184.3 |

Warm throughput rose 61% in this comparison. Both runs produced identical cache files. In the initial wide experiment, process peak footprint rose from 703 to 937 MiB.

#### Earlier measurements before the routing fix

A18 Pro, first 1,024 tokens of README.md, separate processes in measurement order. The previous engine was linked to the same benchmark driver. All runs used hybrid dense and MoE offload with the default expert cap. Warm throughput divides 2,048 tokens by both warm wall times combined.

| Engine | Chunk | First pass (s) | Warm passes (s) | Warm tok/s |
|---|---:|---:|---:|---:|
| Previous | 512 | 11.54 | 9.04, 9.03 | 113.3 |
| Experimental combined ranking | 1024 | 8.59 | 5.15, 4.69 | 208.1 |
| Previous, INK_PF=fast | 512 | 10.15 | 8.58, 9.69 | 112.1 |
| Updated Metal kernels | 512 | 11.71 | 9.82, 7.56 | 117.8 |

Timings varied substantially. An earlier sweep on the same prompt saw 5.63 s warm on the previous hybrid engine and 4.63 s wide at the default cap. Explicit caps of 16 and 24 did not beat the default on this prompt. A separate comparison with 82.84 s and 317.98 s stalls was excluded. These are prefill measurements only. No sustained decode or server TTFT speedup was measured.

#### ANE work distribution on the README prompt

`INK_ANE_LOG=1` reports routed assignments, batches and Metal tiles per pass. In a temporary comparison build, one session ran the paired default once to warm up, then each row twice in forward and reverse order with `INK_ANE=all INK_PF_CHUNK=1024`. The combined ranking switch was diagnostic only. All rows used the same dense ANE graph and 256-row MoE graph. Wall times varied, and release builds overlapped part of this diagnostic. Use these timings to check the direction of a tuning change.

| Expert policy | ANE rows of 393,216 | ANE batches | Metal tiles | Warm wall seconds |
|---|---:|---:|---:|---:|
| Combined ranking | 379,326 | 2,323 | 739 | 5.73, 6.95 |
| Cap 56 | 387,785 | 2,565 | 528 | 6.50, 6.33 |
| Paired default | 380,303 | 2,439 | 813 | 5.15, 6.51 |
| Cap 44 | 387,446 | 2,555 | 535 | 6.16, 6.41 |
| Cap 28 | 362,529 | 2,189 | 1,482 | 5.96, 6.23 |

The default routed 96.7% of assignments to the ANE and filled 60.9% of available batch rows. Neither metric measures ANE busy time. More offload gave no consistent throughput benefit here. After the same four generated tokens, the default gave `.` 19.75% probability and `cd` 16.84%, while combined ranking gave them 17.12% and 19.46%. The next token in the source text was `make`. This example demonstrates sensitivity of greedy decoding to routing, and cannot establish a general quality difference.

#### Adaptive ANE batches for paired Neo prefill

For paired passes the default now runs each expert in full 256-row batches followed by the smallest available graph that fits the remainder (64, 128 or 256). The planner groups requests by width after assigning work to Metal and the ANE. All graphs reuse the same eight packed weight slots and shared events. Each smaller graph adds its own FP16 input and output surfaces, together 13.5 MiB across eight slots. If a smaller graph fails to load, its jobs fall back to the next available size. Set `INK_ANE_ADAPT=0` for fixed 256-row batches while retaining paired passes. An explicit `INK_ANE_MOE_N` still selects a fixed width.

On the same 1,024-token README prompt, 380,303 assignments went to the ANE and Metal handled 813 tiles in both modes. Adaptive dispatch used 515 small, 518 medium and 1,406 full batches. Total capacity dropped from 624,384 to 459,200 rows, reducing padding by 67.7% and raising fill from 60.9% to 82.8%. Final logits matched the original 512-token reference byte for byte and all 12 greedy continuation tokens matched.

For a warm comparison a temporary driver kept all three graphs resident, reset one session before each prefill, warmed up once and alternated fixed (F) and adaptive (A) in FA AF AF FA order without profiling.

| Mode | Warm wall seconds in run order | Aggregate tok/s |
|---|---|---:|
| Fixed | 6.173, 10.103, 9.015, 7.172 | 126.2 |
| Adaptive | 5.671, 6.219, 7.792, 6.807 | 154.6 |

Adaptive won all four adjacent pairs. Aggregate throughput rose 22.6%, or 10.3% excluding the pair with the slowest fixed pass. The wide variation limits precision. Compare within this run, since the earlier 512 vs 1,024 measurements used different machine conditions.

```sh
model=models/Inkling-2-Mini-Neo-2GB.gguf
for adapt in 0 1; do
    INK_ANE_ADAPT=$adapt INK_ANE_LOG=1 .build/release/ink-tool bench "$model" \
        --fill 1024 --in README.md --repeat 3 --n 1
done
```

In separate release processes with the same README input, one prefill and one timed decode token, `/usr/bin/time -l` reported 982,402,248 bytes peak with fixed batches and 997,016,776 bytes with adaptive batches (+13.9 MiB). First prefill took 8.74 and 8.16 seconds respectively. The cache check passed at 1,024, 1,601 and 2,048 tokens, with all three widths exercised on each input.
