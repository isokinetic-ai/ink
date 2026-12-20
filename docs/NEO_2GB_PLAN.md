# Track B Execution Plan: 30+ tok/s at ~2.0 GiB on MacBook Neo (Apple A18 Pro)

This document is the transfer-ready engineering blueprint for **Phase 26 (Track B)**—offline model re-encoding, expert pruning, sub-2-bit quantization, and KL recovery on **Apple M5 Max (128 GB)** to produce a **~2.0 GiB, 30+ tok/s** Inkling 2 Mini build for **8 GB MacBook Neo (Apple A18 Pro)**.

---

## 1. Why Model Re-Encoding Is Required (Measured MacBook Neo Physics)

After Phase 24–25 and Track A (`stream_lm_head`, `KV_Q4`, 8-thread `F_NOCACHE` `SsdPool`, `ARC` default, `gpu_awake_wait`, full `L=1` + batched Hit-Overlap, wide-tile `L=1` `gate_up`, `.inkp` hot-expert pre-warming, 1-barrier `rb`-amortized `EXPDEC` batched MoE, `INK_TAIL_SKIP`, and W8A16 ANE dense + hybrid MoE prefill), the current `Inkling-2-Mini-AD-IQ2_M.gguf` (`6.7 GB` of experts across `24 × 128 = 3,072` experts at `2.03–2.74 MB/expert`) reaches:
- **`L=1` (`bench --n 128`, 2.0 GiB):** **`7.8 tok/s` wall / `18.7 tok/s` GPU** exact (`.inkp` + `ARC`); `9.1 tok/s` wall / `18.3 tok/s` GPU (`cold`, 89.1% top-1) to `10.2 tok/s` wall (`cold-agg`, 84.4% top-1).
- **`Batch-8` / `Batch-16` (`bench --n 128`, 2.0 GiB):** **`12.3 tok/s` wall / `36.1 tok/s` GPU (`221.5 ms/pass`)** exact `Batch-8` and **`14.0 tok/s` wall / `38.7 tok/s` GPU (`414.0 ms/pass`)** exact `Batch-16`; **`21.3 tok/s` wall / `38.8 tok/s` GPU (`206.2 ms/pass`)** on `Batch-8` with `cold-agg` + `.inkp`.
- **Real `ink-server` 3-prompt chat (`--ctx 4096`, `code`/`math`/`prose`, `2.04 GiB`):** **`4.38 tok/s` E2E wall (`4.9 / 5.8 / 5.1 tok/s` decode, 100% exact `Plain`)** via `ARC` default (+23% over `LFU+LRU`'s `3.56 tok/s`).
- **Prefill (`512`–`1K` tok):** `8.23–8.37 s` (`61–62 tok/s`) @ 2.0 GiB GPU; at 4.0 GiB, **`INK_ANE=1` (W8A16 dense)** cuts 1K prefill **`15.06 → 13.49 s` wall (+11.6%) / `12.98 → 10.44 s` GPU (`98.1 tok/s`, +24.3%)**, and **`INK_ANE=all` (hybrid GPU+ANE fused MoE)** cuts 512 GPU compute to **`4.04 s` (`126.8 tok/s` GPU, +45.6%)**.

Beyond Track A, `IQ2_M` hits two hard physical limits on the MacBook Neo:

| Measured Wall on MacBook Neo (A18 Pro, 8 GB) | Measured Limit | Current `IQ2_M` @ 2.0 GiB | Budget Needed for **30 tok/s** (`33.3 ms/tok`) |
|---|---:|---:|---:|
| **NVMe SSD bandwidth (`F_NOCACHE` 4-thr `pread`)** | `1.52–1.84 GB/s` | `132–180 MB/tok` exact (`56–97 MB/tok` w/ `INK_TAIL_SKIP`) → `31–98 ms/tok` I/O | **`0 MB/tok` (100% RAM-resident)** or `≤ 20 MB/tok` (`>97%` hits) |
| **5-core Apple9 GPU DRAM bandwidth (realized)** | `~35–42 GB/s` | `~1.58 GB/tok` (`L=1`: `780 MB` MoE + `660 MB` Q4 dense + `140 MB` `lm_q2`) → **`18.1 tok/s` GPU** (**`35.9–38.8 tok/s` GPU** on Batch-8/16) | **`≤ 1.0–1.1 GB/tok` (`L=1` → 25–30 tok/s)** + **DFlash 2 (`2.5–3.5 t/p` → 40–60+ tok/s)** |

**Key takeaway:** The 5-core A18 Pro GPU is *already* capable of **`36–39 tok/s`** on `Batch-8`/`Batch-16` today (`206–223 ms/pass` on `Batch-8`, `425 ms/pass` on `Batch-16`). The sole blocker to **30+ tok/s wall** at **~2.0 GiB** is that `IQ2_M`'s `6.7 GB` of experts exceed our `1.29 GiB` expert budget by **5.2×** (forcing NVMe streaming and keeping per-expert size at `2.03–2.74 MB`).

---

## 2. Target Footprint Budget (`≤ 2.0–2.1 GiB` — 100% RAM-Resident, Zero SSD Streaming)

| Component | Current `IQ2_M` (`INK_RAM_MB=2048`) | **Target `Inkling-2-Mini-Neo-2GB`** | How |
|---|---:|---:|---|
| Non-MoE resident (`m->weights`: norms, convs, routers, controllers) | `63 MiB` | `63 MiB` | Unchanged (`token_embd` + `lm_head` streamed) |
| `lm_head` 2-bit shortlist (`m->lm_q2_buf`) | `138 MiB` | `138 MiB` | Unchanged (`pread` top-256 exact CPU eval) |
| Dense attention projections (`dense_repack_buf`) | `440 MiB` (`q4_step4`, 5.0 bpw) | **`~290 MiB`** (`q3_step4`, ~3.5 bpw) | Group-32 3-bit affine dense repack |
| KV cache (`KV_Q4`, 512–4096 ctx) + session scratch | `~70 MiB` | `~70 MiB` | Unchanged |
| **Routed MoE experts (ALL layers)** | `1,290 MiB` cache (20% of `6.7 GB`!) | **`~1,420 MiB` (100% of model!)** | Layer-adaptive pruning (`56` core / `32` outer, avg `44` E/layer) + **`~1.5 bpw`** (`gate_up` + `down`) |
| **Total Plain Decode `phys_footprint`** | `1.98 GiB` (streaming) | **`~1.98 GiB` (100% resident, 0 MB/tok SSD)** | **Zero NVMe stalls** |
| Optional compact DFlash 2 drafter (`INKD0001 --dense q4`) | `245 MiB` (5-layer) | **`~120–150 MiB`** (3-layer Q4 QAT) | Slimmed drafter via `tools/train_dflash2.py --qat q4` |
| **Total Speculative `phys_footprint`** | `2.22 GiB` | **`~2.10 GiB`** | Fits cleanly alongside macOS + user apps on 8 GB Neo |

### Exact Expert Size & Speed Math
- One Inkling expert has `2 * 1152 * 2304 + 2304 * 1152 = 7,962,624` parameters (`7.96M`).
- At **`1.50 bpw`** (e.g. Hadamard-rotated trellis `TQK6` or `IQ1_M` / group-32 1.5-bit VQ across *both* `gate_up` and `down`, replacing current `2.625 bpw` `Q2_0` and `4.5 bpw` `IQ4_NL` on `down`):
  - **1 expert = `1.49 MB`** (vs `2.03–2.74 MB` today — **−35% to −46% smaller**).
  - At **`1.35 bpw`** (1.25-bit `gate_up` + 1.5-bit `down`): **1 expert = `1.34 MB`**.
  - **Layer-adaptive pruning (`56` experts in 12 core loop layers `blk.6..17` [75% of all 48 visits] + `32` experts in 12 outer layers `blk.0..5, 18..23` = `1,056` total experts vs `3,072`):**
    - `1,056 × 1.34–1.49 MB` = **`1.42–1.57 GB`** → **100% fits in RAM inside `2.0 GiB` `phys_footprint`!**
  - **Projected Neo decode speed (0 MB/tok SSD):**
    - `L=1` DRAM read: `48 × 8 × 1.35 MB` (`518 MB` MoE) + `480 MB` (`q3` dense) + `138 MB` (`lm_q2`) = **`1.14 GB/tok`** → **`~24–28 tok/s` plain wall**!
    - **With `TOP_K: 8 → 6` (or `4`) KL distillation:** MoE read drops to `259–388 MB/tok` (`0.88–1.01 GB/tok` total) → **`~29–35 tok/s` plain wall**!
    - **With compact DFlash 2 (`2.5–3.5 tok/pass`, zero SSD verify penalty!):** **`40–65 tok/s` interactive wall at `~2.1 GiB`**!

---

## 3. Alternative Encoding Tiers (Fallback Tradeoff Matrix)

If quality evaluation on M5 Max shows `44` avg experts @ `1.5 bpw` loses too much general knowledge, fall back cleanly along this ladder (all supported by the same `INKX0003` format):

| Variant | Experts / Layer | Expert bpw | Total Experts Size | RAM Fit @ 2.0 GiB | Expected Neo Wall Speed (`L=1` / `DFlash2`) |
|---|---|---:|---:|---|---|
| **Tier 1 (Target): `Neo-2GB-Resident`** | `56` core / `32` outer (`1,056` tot) | `1.35–1.50` | `1.42–1.57 GB` | **100% Resident** | **25–30 / 45–60 tok/s** |
| **Tier 2 (Higher Quality): `Neo-2GB-64E`** | `64` uniform (`1,536` tot) | `1.50` | `2.29 GB` | **~60% Resident** (`>96%` hit rate) | **18–22 / 30–40 tok/s** |
| **Tier 3 (Zero Pruning): `Neo-1.5b-128E`** | `128` uniform (`3,072` tot) | `1.50` | `4.58 GB` | **~30% Resident** (`~93%` hit rate, w/ `cold` skip) | **14–18 / 22–30 tok/s** |
| **Tier 4 (Compute Cut): `Neo-TopK4/6`** | Any above + `TOP_K = 4` or `6` | `1.50–2.0` | Same | Same (+25–50% fewer misses) | **+30–60% on all tiers** |

---

## 4. Step-by-Step Execution Plan on M5 Max (128 GB)

All offline work runs natively on the **M5 Max** using the existing `ink` CLI + MLX training pipeline established in Phase 22 (`tools/gen_dflash2_data.py`, `tools/train_dflash2.py`, `ink-tool taps`).

### Step B1 — Collect Multi-Domain Calibration Corpus & Expert Importance Scores (~15–20 min)
1. Use `tools/gen_dflash2_data.py` (or a curated 500–1,000 prompt mix: Python/Swift/C++ coding, math/reasoning, English prose, tool-calling JSON, summarization; ~250K–500K tokens total).
2. Add a lightweight **`--dump-expert-stats <path>`** mode (or Python/MLX forward hook on the FP16/BF16 or Q8_0 Inkling-2-Mini checkpoint) that records per `(layer, expert)`:
   - **Activation count** `N[l][e]`
   - **Sum of routing weights** `W[l][e] = sum_t w_{l,e}(t)`
   - **REAP / activation-norm importance** `I[l][e] = sum_t w_{l,e}(t) * ||FFN_{l,e}(x_t)||_2` (proven superior to frequency-only pruning in ISTA-DASLab's Coder & REAP because high-norm rare experts are preserved!).
3. Save a fixed held-out **validation set** (`val_prompts.jsonl` + 5 × 1,000-token `quant_quality` KL yardstick: code, math, prose, tool JSON, docs) so every variant is scored against the exact same unpruned teacher (`Q8_0` / `BF16`).

### Step B2 — Layer-Adaptive Expert Pruning & Zero-Shot Sweep (~15 min)
1. Write `tools/prune_experts.py`:
   - Input: full `BF16` or `Q8_0` Inkling-2-Mini checkpoint + importance table `I[l][e]`.
   - For each layer `l`, select the top `K_l` experts by `I[l][e]` (testing `64` uniform, `56/32` core/outer, `48` uniform, and `40/24`).
   - Slice `blk.l.ffn_gate_up_exps.weight`, `blk.l.ffn_down_exps.weight`, `blk.l.ffn_gate_inp.weight`, and `blk.l.exp_probs_b.bias` to `[K_l, ...]`.
   - Export as a clean GGUF (or MLX safetensors for Step B3 recovery).
2. Measure zero-shot KL divergence & perplexity on the 5K-token yardstick to pick the best `K_l` distribution before investing in recovery fine-tuning.

### Step B3 — KL-Anchored Recovery Fine-Tuning & Optional `TOP_K` Distillation in MLX (~45–90 min on M5 Max)
1. **Teacher targets:** Pre-compute teacher top-64 log-probs (or final hidden taps via `ink-tool taps` + `lm_head`, reusing Phase 22's zero-storage reconstruction trick!) on ~250K–500K calibration tokens using the full 128-expert `Q8_0` model on M5 Max (`~800 tok/s` → ~10 min).
2. **Recovery training (`tools/recover_pruned_mlx.py`):**
   - Train in MLX with **FP32 master weights + BF16 matmuls** (critical Phase 22 lesson!).
   - Trainable parameters: all 24 routers (`ffn_gate_inp`, `exp_probs_b`), residual/loop controllers, and rank-32 LoRA adapters on `attn_*` + surviving `ffn_down` experts (merged cleanly back into weights after training → zero inference overhead!).
   - Loss: `KL(P_teacher || P_student)` (temperature 1.0) over top-64 vocabulary logits + small CE anchor (`0.1 * CE`), ~1–2 epochs (`~30–60 min` on M5 Max 40-core GPU).
3. **Optional `TOP_K` sweep (`8 → 6` and `8 → 4`):** Run the same recovery script with `top_k = 6` and `top_k = 4` and compare quality vs speed directly on the yardstick!

### Step B4 — Sub-2-Bit Expert Encoding (`~1.5 bpw`) + `Q3` Dense (`INKX0003`)
Evaluate two candidate 1.5-bit encodings on the pruned, recovered checkpoint (measured on the 5K-token KL yardstick):
1. **Candidate 1 (Fastest Metal Decode): Hadamard-Rotated 1.58-Bit / 2-Bit Codebook (`TQK6` / `IQ1_M` / `Q1_5`):**
   - Apply fast Walsh-Hadamard transform (FWHT, block-64 or block-256—literally 6 butterfly stages in registers, `< 2 us`!) to `ffn_gate_up` inputs and `ffn_down` outputs (just like Strata's [GYRO.md](file:///Users/byronellis/Sources/strata/docs/GYRO.md) and Apple AFM3).
   - Quantize rotated `gate_up` and `down` blocks to **1.5–1.75 bpw** (trellis/lookup-table `TQK6` or `IQ1_M` / 4-element 6-bit codebook with per-block FP16 scale, 16-byte aligned for coalesced Apple9 loads!).
2. **Candidate 2 (Simplest Baseline): Uniform `IQ2_XXS` (2.06 bpw) on BOTH `gate_up` AND `down`:**
   - Already cuts `down` from `Q2_0` (2.625 bpw) / `IQ4_NL` (4.5 bpw) → `2.06 bpw` (`1.96 MB/expert`, `-28%` on `IQ4_NL` layers), zero new quantization research, and already has tuned Apple9 kernels (`moe_gate_up_iq2_xxs_rp`).
3. **Dense Backbone (`q3_step4`):**
   - Extend `INKX0002` Section 1 (`q8_step4` / `q6_step4` / `q4_step4`) with **`q3_step4`** (3-bit group-32 affine: 4 rows × 256 cols = `4 rows × (8×4 B d/m + 96 B q3) = 512 B` vs `640 B` for `q4_step4` → **−20% RAM & dense bandwidth**, or `q3_g64` = `448 B` → **−30%**, saving `~130–150 MiB`!).
4. **`INKX0003` Sidecar Format:**
   - Extend `Inkx2Header` with:
     - `uint16_t n_experts[N_LAYERS]` (supports layer-adaptive `56`/`32` or uniform `48`/`64`/`128`)
     - `uint8_t top_k` (`4`, `6`, or `8`)
     - `uint8_t expert_fmt` (`0` = existing repacked `IQ2_XXS`/`Q2_0`, `1` = `IQ2_XXS` everywhere, `2` = FWHT + `1.5 bpw` trellis/codebook)
     - `uint8_t dense_fmt` (`0` = q8, `1` = q6, `2` = q4, `3` = q3)
     - Optional embedded `INKP0001` hot-expert frequency table inside the header so Neo starts pre-warmed out of the box!

### Step B5 — Compact Neo DFlash 2 Drafter (~120 MiB)
1. Using Phase 22's `tools/train_dflash2.py --qat q4 --loss kl_anchor` on M5 Max, train a **3-layer Q4 QAT DFlash 2 drafter** directly on taps extracted from the **pruned, 1.5-bit Neo target model** (`ink-tool taps`).
2. Pack to `INKD0001 --dense q4` (`~120–140 MiB` total footprint, ~5–6 ms/draft on Apple9 via `d_rp_sg_q4`).

### Step B6 — Engine Kernels (`ink`) & Final Verification on MacBook Neo
1. Update `Sources/Ink/ink_engine.mm` and `Sources/Ink/ink_kernels_metal.h`:
   - Parameterize `E_l` (`n_experts[layer]`) and `top_k` in router (`topK` helper), `route_group_b`, `spec_check_cache`, and `INKX0003` loader (100% backwards-compatible with existing 128-expert GGUFs & `INKX0002`!).
   - Add `mvs_q3_rp` / `mvs_b_sg_q3` and `moe_gate_up_1p5_rp` / `moe_down_1p5_rp` (+ FWHT helper if trellis/rotated).
   - **Unlock zero-sync Hybrid GPU + ANE MoE Prefill (`AneMoeCtx`, `N=128`):** Track A already built and verified `AneDenseCtx` (W8A16 `11.5 TOPS`) and `AneMoeCtx` (W8A16 fused softcapped-SwiGLU MoE, `0.90 ms/expert`, `126.8 tok/s` GPU on 512 tok). Once Track B fits all `56`/`32` experts 100% in RAM (averaging `73–128` tokens/expert!), remove the `p_counts` CPU `flush_cb` by having `pf_plan` statically skip `e < K_ane` for GPU tiles while packing `e = 0..K_ane-1` to ANE (`N=128`) in 1–2 waves with zero CPU sync → targeting **`130–160+ tok/s` wall prefill** on MacBook Neo!
2. Transfer the packed `~1.6–2.0 GB` Neo model + `~120 MiB` drafter to MacBook Neo and validate against the **Phase 26 Acceptance Gates**:
   - **Footprint:** `phys_footprint ≤ 2.10 GiB` on `ink-server --ctx 4096 --slots 1` (Plain & DFlash 2).
   - **Speed:** **`≥ 25 tok/s` plain** and **`≥ 30–40 tok/s` effective** on real multi-domain `ink-server` chat (`code`, `math`, `prose`).
   - **Quality & Parity:** Verified KL & perplexity on the 5K-token yardstick, passing answers on coding/math/prose/tool-calling prompts, and **100% character-for-character `plain == suffix == dflash` parity**.

### MacBook Neo Track B Verification Summary (Executed on 8 GB MacBook Neo)
- **Footprint & OOM fix:** Compact mmap-resident mode + clean `Q6_K` `lm_head` mmap slice cuts Neo-2GB Metal working set from `4.78 GB → ~2.1 GiB`, delivering `0.05–0.09 s` open time, `0.35 GiB` dirty `phys_footprint` in `bench`, `777 MB` (`799 MB` peak) in `ink-server --ctx 4096` Plain, and `896 MB` (`922 MB` peak) with `DFlash2-QAT` (zero OOM).
- **Throughput (`Neo-2GB` `TQ1_5` + `Q3` dense):** Apple9 `tg_lut[512]` + `half4` FWHT activations + `moe_down_tq15_rp_z` + 4-token batched amortization + FP16 `q3_unpack8_h` + `L >= 4` TC shortlist achieve **`18.2–19.0 tok/s` wall (`19.3 tok/s` GPU)** on `L=1`, **`30.0 tok/s`** `Batch-4`, **`37.1 tok/s`** `Batch-8`, **`42.7 tok/s`** `Batch-16`, **`29.1–30.9 tok/s` GPU** on `Gen 128 DFlash2-QAT`, and **`15.7 tok/s` decode (`13.9 tok/s` wall)** on 3-domain `ink-server --ctx 4096` Plain (**3.6×** faster than 2 GiB `IQ2_M`).
- **Hybrid GPU+ANE `TQ1_5` MoE Prefill (auto-enabled on Neo-2GB for `L >= 256`):** 8-slot (`2×4`) ping-pong double-buffered `AneMoeCtx` (`N=128`, `ane_pack_moe_gu_tq15_rp` in FWHT domain + `ane_pack_moe_dn_tq15_rp` with in-register inverse `fwht128_sg`) cuts 4K prefill **`55.68 s → 30.32 s` (`131.9 tok/s` wall, +83.6%, `~145 tok/s` steady-state)**, 1K prefill **`13.52–14.35 s → 9.68–10.73 s` (`95–106 tok/s`)**, and warm 763-tok `ink-server` TTFT **`9.70 s → 7.36 s` (`104 tok/s`)** with `16/16` exact greedy match at `935 MB` dirty `phys_footprint`.
- **Stage 1–3 Neo decode & ANE drafter (`2cf50a0`):** Wide-LUT pre-FWHT batched MoE, `d_rp_neo_q4`, `R=1` `q3_tree_2..8`, per-depth `kNeo` scheduler, zero-LUT bank-conflict-free Q2 shortlist (`d_q2_tc_screen_m8`: `7.75 → 6.08 ms`, `-21.5%`), and native A18 Pro ANE `W4A16` DFlash2 backbone (`AneDFlash2Ctx`: `5.5–6.6 ms` hot backbone, `14.5–15.6 ms` total draft, `1..5` layers supported, unchanged `0.83 GiB` `phys_footprint`) bring real 6-prompt `ink-server` decode to **`20.7–22.0 tok/s` cool (`19.7 tok/s` warm)** at `~1.95–2.20` accepted tokens/draft.
- **Next step (M5 Max drafter training → `28–35+ tok/s`):** See [docs/NEO_DRAFTER_PLAN.md](NEO_DRAFTER_PLAN.md) for the complete M5 Max plan (scaled `1.2K–2K` on-policy `Neo-2GB` corpus, direct target top-32 KL distillation via `INKT0002`, exact `--qat ane_w4` per-channel INT4 QAT, and 5-layer vs. 3-layer sweep).
