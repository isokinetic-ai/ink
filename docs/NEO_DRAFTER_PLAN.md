# MacBook Neo DFlash 2 Drafter Training Plan (M5 Max → MacBook Neo)

Transfer-ready training blueprint for closing the remaining gap from **~20–22 tok/s → 28–35+ tok/s** effective decode at **~2.0 GiB footprint** on **8 GB MacBook Neo (Apple A18 Pro)** by training a higher-acceptance, ANE-INT4-matched DFlash 2 drafter on **Apple M5 Max (128 GB)**.

---

## 1. Current Baseline on MacBook Neo (`2cf50a0`)

All engine-side optimizations on MacBook Neo are landed and verified (`100%` exact greedy parity on 6/6 prompts and `105/105` `bench_neo_tree` argmax IDs):

| Metric | Measured on MacBook Neo (`2cf50a0`) |
|---|---|
| Target model | `models/Inkling-2-Mini-Neo-2GB.gguf` + `.inkx` (`1.8G`, `TQ1_5` 56/32 experts + `Q3` dense) |
| Current drafter | `models/Inkling-2-Mini-Neo-2GB-DFlash2-QAT-Q8_0.gguf` + `.inkx` (5-layer, `234 MB` Q4_1 / `184 MB` ANE INT4) |
| Plain target decode | `~15.7 tok/s` real chat (`~18.5–19.0 tok/s` `L=1` bench) |
| Target tree verify (`bench_neo_tree`) | `L=2: 71 ms`, `L=3: 84 ms`, `L=4: 99 ms`, `L=5: 119 ms`, `L=6: 133 ms`, `L=7: 156 ms`, `L=8: 176 ms` |
| Draft latency (Stage 3 ANE W4A16 + Q2 shortlist) | **`14.5–15.6 ms`** hot (`5.5–6.6 ms` ANE 5-layer INT4 backbone + `6.08 ms` `d_q2_tc_screen_m8` + `~2.5 ms` GPU attn/cand/select) |
| Real 6-prompt acceptance (`check_neo_decode.py`) | **`72–74%` row accept**, **`~1.95–2.20` accepted tokens / draft verification** (`~2.4–2.9 tok/pass` w/ suffix lookup) |
| Real 6-prompt decode throughput | **`20.7–22.0 tok/s` cool / `19.7 tok/s` warm** (`0.83 GiB` `phys_footprint` in `ink-tool`, `~0.92 GiB` in `ink-server`) |

### Exact Speed Math to Reach `30+ tok/s` on MacBook Neo
Because `AneDFlash2Ctx` + zero-LUT Q2 shortlist already brought drafting down to **`14.5–15.6 ms`** (and **`~12.2 ms`** for a 3-layer drafter), throughput is now dominated by **accepted tokens per draft verification**:

| Accepted / Draft (`+1` bonus = `tok/pass`) | Verify Width `L` | Est. Round Time (`T_draft + T_verify`) | Projected Neo Effective Decode |
|---:|---:|---:|---:|
| `2.0` (`3.0 tok/pass`) — **Today** | `L=4` | `15 + 99 = 114 ms` (plus missed passes) | `~20–22 tok/s` |
| `2.6` (`3.6 tok/pass`) | `L=4..5` | `14 + 109 = 123 ms` | **`~29 tok/s`** |
| `3.0` (`4.0 tok/pass`) | `L=5` | `14 + 119 = 133 ms` | **`~30–32 tok/s`** |
| `3.5` (`4.5 tok/pass`) | `L=5..6` | `14 + 126 = 140 ms` | **`~32–35 tok/s`** |
| `4.0` (`5.0 tok/pass`) | `L=6` | `14 + 133 = 147 ms` | **`~34–37 tok/s`** |

**Key Trade-Off Rule (5-Layer vs. 3-Layer):**
- `AneDFlash2Ctx` in [ink_engine.mm](file:///Users/byronellis/Sources/ink/Sources/Ink/ink_engine.mm) already supports arbitrary **`1..5` layers** out of the box (`pre0` + `mid1..mid(L-1)` + `post_last`, dynamically read from GGUF `blk.<i>`).
- Cutting `5 → 3` layers saves `~2.3 ms/draft` (`14.8 → ~12.5 ms`, worth `~+0.4–0.5 tok/s`) and `~72 MB` ANE weight memory (`184 → 112 MB`).
- By contrast, **each `+0.5` accepted tokens/draft is worth `+3.5–4.5 tok/s`**.
- **Decision rule:** Train **both 5-layer and 3-layer** on M5 Max; only ship 3-layer if its held-out acceptance stays within **`≤ 0.15` accepted tokens/draft** of 5-layer.

---

## 2. Root-Cause Diagnosis of Current Low Acceptance (`~1.95–2.20` acc/draft)

Auditing [gen_dflash2_data.py](file:///Users/byronellis/Sources/ink/tools/gen_dflash2_data.py) and [train_dflash2.py](file:///Users/byronellis/Sources/ink/tools/train_dflash2.py) reveals **five specific bottlenecks** limiting the current `Neo-2GB` drafter:

1. **Severe under-data (`54` train prompts / `~20K` tokens):**
   `tools/gen_dflash2_data.py` currently has only `64` hardcoded prompts (`54` train, `10` val, `max_tokens=384`). Fine-tuning `~370M` drafter parameters on `54` sequences causes heavy overfitting and poor generalization on creative prose (`story`, `train`) and diverse coding/math continuations.
2. **Stale teacher anchor in `--loss kl_anchor`:**
   `train_dflash2.py` anchors `65%` of the loss (`1 - alpha = 0.65`) to the **old frozen BF16 drafter trained on the unpruned 128-expert FP16 target** — *not* to `Inkling-2-Mini-Neo-2GB.gguf`'s actual logit distribution. Because `Neo-2GB` has pruned experts (`56/32`) and `1.625`-bit weights, its distribution shifted from the unpruned model; anchoring `65%` to the old drafter actively fights adaptation to `Neo-2GB`.
3. **Quantization mismatch with A18 Pro ANE (`--qat q4` ≠ `AneDFlash2Ctx` `W4A16`):**
   `train_dflash2.py --qat q4` simulates **group-32 affine Q4 (`q4_step4`)**, whereas Stage 3 runs the drafter backbone on A18 Pro ANE using **per-channel symmetric MSE-clipped INT4** (`q ∈ [-7, 7]`, one FP16 scale per output row on `q, k, v, out, gate, up, down`, with `attn_conv_proj`, `ffn_conv_proj`, `sel_hid` in per-channel INT8). Naive post-training quantization to per-channel INT4 drops SQNR to `18.5–19.3 dB` (vs. `22.1 dB` Q4_1), costing `~0.2–0.4` tok/pass on harder creative prompts (`story`/`train`). Training with exact **`--qat ane_w4`** eliminates this gap completely.
4. **Suboptimal position weighting & frozen selector codebooks:**
   `train_dflash2.py` defaults to `decay_gamma = 0.25` (flat across all 7 positions) and freezes `sel_prev`/`sel_next`. On MacBook Neo, `kNeo` verifies **`L = 2..5`** (`positions 1..4` matter most), and `check_neo_decode.py` reports `11–14` missed passes per 3 prompts where an unverified root alternative matched the target. Sharpening `decay_gamma` (`0.35–0.45`) and fine-tuning the selector head/codebooks at low LR improves both chain length and top-2 root accuracy.
5. **No direct target top-K distillation signal:**
   One-hot CE only supervises the argmax token. `ink_extract_taps` in [ink_engine.mm](file:///Users/byronellis/Sources/ink/Sources/Ink/ink_engine.mm) (`line 9961`) *already computes full `logits[n, INK_VOCAB]`* of `Inkling-2-Mini-Neo-2GB.gguf` during `--argmax` tap extraction — saving the exact target **top-32 `(id, logit)`** per token (`192 B/tok`, `<1.1%` of tap size) unlocks exact **Target-Logit Top-K KL Distillation** (`KL(P_neo_target || P_drafter)`).

---

## 3. Step-by-Step Execution Plan on M5 Max (128 GB)

### Step D1 — Upgrade Data & Training Pipeline (`~30 min` coding on M5 Max)

1. **Add optional `--topk 32` target logit dump to `ink-tool taps` (`INKT0002`):**
   - In [ink_engine.mm](file:///Users/byronellis/Sources/ink/Sources/Ink/ink_engine.mm) (`ink_extract_taps`) and [main.c](file:///Users/byronellis/Sources/ink/Sources/ink-tool/main.c) (`cmd == "taps"`):
     - Keep `INKT0001` 100% backwards-compatible; when `--topk K` (e.g. `32`) is passed, write `INKT0002` header `(magic, n_seqs, has_am, topk)` and per token write `int32_t top_ids[K]` + `uint16_t top_logits_f16[K]` extracted directly from `logits.data()` (already computed in `ink_prefill`!).
     - Cost: only `192 B/tok` (`~96 MB` for `500K` tokens).
2. **Add `--qat ane_w4` + Target Top-K KL loss to [train_dflash2.py](file:///Users/byronellis/Sources/ink/tools/train_dflash2.py):**
   - Implement `fake_quant_ane_w4(w)` matching `AneDFlash2Ctx::pack_int4_pc` in [ink_engine.mm](file:///Users/byronellis/Sources/ink/Sources/Ink/ink_engine.mm) **exactly**:
     - Per-output-row symmetric INT4 (`[-7, 7]`) with MSE-optimal clip ratio (or fast fixed/search clip `c ∈ [0.80, 1.0]` over `max(|w_row|)` -> `s = fp16(c * amax / 7.0)`), applied to `q, k, v, out, gate, up, down`.
     - Per-output-row symmetric INT8 (`[-127, 127]`) STE on `attn_conv_proj, ffn_conv_proj, sel_hid` (matching `AneDFlash2Ctx`).
     - Keep `fc` in `fake_quant_q4_g32` (since `flush_pending_dspark` runs `d2_fc` on GPU Q4_1!).
     - Add an eval line `[VAL (ANE-W4)]` alongside `VAL (BF16)` and `VAL (Q4)` so every checkpoint reports **exact A18 Pro ANE-W4 simulated `tok/pass` and per-position acceptance `pos[0..6]`**!
   - Implement `--loss target_kl` (when `INKT0002` top-K logits are present):
     - Softmax over target's top-32 softcapped logits `P_T = softmax(cap(z_T) / T)` (`T = 1.0`, plus optional `0.2 * CE(argmax)` hard anchor).
     - Compute `KL(P_T || P_drafter)` on the top-32 union (or full vocab via target's exact top-32 probabilities + drafter `log_softmax` over full vocab — exact forward KL on the top-32 mass, which covers `>99%` of probability mass!).
     - Keep top-16 candidate selector CE (`sel_weight = 0.5`, plus optional teacher-forced + 1-step self-conditioned selector loss).
     - Remove dependence on the stale unpruned BF16 reference drafter!
   - Also verify `eval` reports **both**:
     - Greedy chain `tok/pass` (`pos_acc[0..6]`)
     - **Top-2 root recall** (matches `kNeo` root branching in [server.c](file:///Users/byronellis/Sources/ink/Sources/InkServerCore/server.c))

### Step D2 — Generate Large Multi-Domain On-Policy Corpus from `Neo-2GB` (`~30–45 min` on M5 Max)

> **CRITICAL:** Every rollout MUST be generated on-policy by **`Inkling-2-Mini-Neo-2GB.gguf`** itself (not FP16/Q8_0 Inkling!), and MUST be **strictly disjoint** from the 6 evaluation prompts in [check_neo_decode.py](file:///Users/byronellis/Sources/ink/tools/check_neo_decode.py) (`code`, `math`, `story`, `cache`, `squares`, `train`).

1. Build a **`1,200–2,000` prompt corpus** (`prompts_neo_d2.jsonl`, `~500K–800K` tokens at `max_tokens=384..512`) balanced across domains:
   - **30% Coding & Systems** (Python, C/C++, Swift, Rust, TypeScript, SQL, debugging, refactoring, algorithms)
   - **25% Math & Step-by-Step Reasoning** (algebra, probability, combinatorics, calculus, word problems — matching `thinking` traces)
   - **25% Creative Prose, Dialogue & General Chat** (short fiction, descriptive writing, essays, summaries — specifically targeting `story` and `train`, where current acceptance is lowest at `1.8–2.2 tok/pass`!)
   - **10% Structured Output / JSON / Tool Calling** (schemas, configs, API responses, function-call JSON)
   - **10% Long-Context / Multi-Turn Continuations** (`512–1536` token contexts so DFlash 2 context cross-attention stays sharp past position 512)
   - Reserve **60 balanced prompts** (`15` code, `15` math, `15` prose, `15` structured/long) as a fixed held-out `val.tapsbin` (`~25K` tokens).
2. Run `tools/gen_dflash2_data.py` on M5 Max with `--model models/Inkling-2-Mini-Neo-2GB.gguf --drafter models/Inkling-2-Mini-Neo-2GB-DFlash2-QAT-Q8_0.gguf --concurrency 4..8 --max-tokens 512` (using `--topk 32` in `ink-tool taps`).
   - Mix **80% greedy (`temperature=0`) + 20% mild sampling (`temperature=0.6`)** on-policy rollouts so the drafter generalizes beyond greedy modes while staying razor-sharp on greedy decode.

### Step D3 — Disciplined Ablation Sweep on M5 Max (`~2–3 hours` total)

Initialize from the best pre-trained 5-layer FP16/Q8_0 DFlash 2 checkpoint (NOT from an already over-quantized checkpoint if the clean base Q8_0 drafter is available on M5 Max; verify Step 0 `VAL (ANE-W4)` first!).

| Run | Layers | Init | QAT Mode | Loss | Key Hyperparams | Goal |
|---|---|---|---|---|---|---|
| **Baseline Check** | 5 | Current `Neo-2GB-DFlash2-QAT-Q8_0` | eval-only | — | `--eval-only` | Record exact Step-0 `VAL (BF16 / Q4 / ANE-W4)` on the 60-prompt val set |
| **Run A (Primary 5L)** | 5 | Base 5L Q8_0 | `ane_w4` | `target_kl` + `0.2 CE` | `steps=1500–2500`, `blocks_per_seq=32`, `grad_accum=4`, `lr=1.5e-4`, `decay_gamma=0.35`, `sel_weight=0.5` | **Maximize acceptance** with zero ANE-W4 quantization loss (`184 MB`, `~14.5 ms/draft`) |
| **Run A+Sel (Stage 2)** | 5 | Best Run A | `ane_w4` | `target_kl` + `0.2 CE` | `+500 steps`, `--train-selector`, `lr=3e-5` (backbone) / `1e-5` (selector) | Test whether unfreezing `sel_prev`/`sel_next` lifts `tok/pass` & root top-2 recall |
| **Run B (Compact 3L)** | 3 | `[0, 2, 4]` from Run A | `ane_w4` | `target_kl` + `0.2 CE` | `steps=2000`, `lr=2e-4`, `decay_gamma=0.35` | Compact **`~112 MB` ANE / `~12.2 ms/draft`** candidate; compare `tok/pass` vs Run A |
| **Run C (Mid 4L, optional)** | 4 | `[0, 1, 3, 4]` from Run A | `ane_w4` | `target_kl` + `0.2 CE` | Only if Run B drops `>0.25` acc/draft below Run A | Middle ground (`~148 MB` ANE / `~13.4 ms/draft`) |

**Tips for M5 Max Training:**
- Keep **FP32 master weights + BF16 matmuls** (already standard in `train_dflash2.py`).
- Watch `VAL (ANE-W4)` every `50` steps — save best checkpoint by **`VAL (ANE-W4)` `tok/pass`** (NOT train loss!).
- Check per-domain `VAL (ANE-W4)` (code / math / prose / JSON) to ensure creative prose improves alongside code & math.
- Note on `AneDFlash2Ctx` cache keys: `AneDFlash2Ctx` hashes the quantized weight blob into `~/Library/Caches/ink-ane/ink_d2_w4_<nl>_<hash>`, so dropping in a new `.gguf` automatically compiles and caches a fresh ANE model without stale-cache collisions!

### Step D4 — Pack & Transfer Back to MacBook Neo

1. Export the top 1–2 winners (best 5-layer AND best 3-layer if within `0.15–0.20` acc/draft) as `Q8_0` GGUFs:
   - `models/Inkling-2-Mini-Neo-2GB-DFlash2-v2-5L-Q8_0.gguf`
   - `models/Inkling-2-Mini-Neo-2GB-DFlash2-v2-3L-Q8_0.gguf` (if competitive)
2. Pack companion GPU `.inkx` (`INKD0001 --dense q4`, needed for `d2_fc` + `L2[i].k/v` context KV projection and `INK_NO_ANE_D2=1` fallback):
   ```bash
   .build/release/ink-tool pack models/Inkling-2-Mini-Neo-2GB-DFlash2-v2-5L-Q8_0.gguf --dense q4
   ```
   *(Verify `ink-tool pack` supports `num_layers != 5` before packing a 3-layer GGUF — `collect_drafter_backbone_mats` already uses `d->d2_n_layers` dynamically!)*
3. Copy the `.gguf` + `.gguf.inkx` back to MacBook Neo and run the exact Stage 3 acceptance gates:
   - `python3 tools/check_dflash2_taps.py` (`11/11` pass)
   - Paired AB + BA `python3 tools/check_neo_decode.py --tokens 96 --baseline-server /tmp/ink-server-stage2` on **both standard (`code`, `math`, `story`) and `--holdout` (`cache`, `squares`, `train`)**:
     - **Parity:** `6/6` exact greedy match (`plain == hybrid`).
     - **Acceptance target:** **`≥ 3.0` accepted tokens / draft verification** (`≥ 3.8–4.0 tok/pass` overall).
     - **Throughput target:** **`27–32+ tok/s`** effective decode on MacBook Neo (`~12–15 ms` draft on ANE W4A16).
     - **Footprint gate:** `phys_footprint ≤ 2.0 GiB` in `ink-server --ctx 4096 --slots 1` (`≤ 0.95 GiB` dirty resident).
   - If the new drafter changes optimal draft length/branching (higher acceptance makes `L=5..6` profitable more often!), re-verify `kNeo` depth thresholds in [server.c](file:///Users/byronellis/Sources/ink/Sources/InkServerCore/server.c) on MacBook Neo after transferring.

---

## 4. MacBook Neo Benchmark Results (`v2-5L-sel`) & Next-Step M5 Max Options

### Measured Results on MacBook Neo (`v2-5L-sel` + Recalibrated `kNeo`)
- **3-layer drafter verdict:** Acceptance dropped too much on M5 Max to beat 5-layer (`~2.3 ms` draft savings cannot offset even `-0.2` acc/draft on Neo).
- **`Inkling-2-Mini-Neo-2GB-DFlash2-v2-5L-sel-Q8_0.gguf` (`--qat ane_w4`, full-vocab target KL, selector fine-tuned, `0.83 GiB` `phys_footprint`, `6/6` exact greedy parity):**
  - **Standard (`code`, `math`, `story`) cool (running 2nd vs. plain):** **`22.12 tok/s`** vs. `17.51 tok/s` plain (**`+26.3%`**), `75.0%` row accept, **`83.1%` first-hit** (up from `75.3%` on `v1`), `story` jumped `19.1 → 21.1 tok/s`.
  - **Holdout (`cache`, `squares`, `train`) cool (running 2nd vs. plain):** **`21.61 tok/s`** vs. `17.39 tok/s` plain (**`+24.3%`**), `74.2%` row accept, **`squares` hit `29.5 tok/s` (`5.05 tok/pass`)**, `train` jumped to `19.1 tok/s`.
  - **ANE W4A16 vs. GPU Q4_1 on `v2-5L-sel`:** ANE W4A16 achieved **`22.12 tok/s` (`1.263×` plain, `2.06` acc/draft)** vs. GPU Q4_1 (`INK_NO_ANE_D2=1`) **`20.35 tok/s` (`1.203×` plain, `1.99` acc/draft)** — `--qat ane_w4` eliminated the `v1` ANE INT4 accuracy dip completely.
  - **Recalibrated `kNeo[2..8]` in [server.c](file:///Users/byronellis/Sources/ink/Sources/InkServerCore/server.c):** Updating the stale verify ratios `{0.31, 0.64, 0.79, 1.09, 1.41, 1.79, 2.14}` to Stage 3's measured `{0.25, 0.46, 0.74, 1.08, 1.33, 1.73, 2.08}` added **`+1.0%` paired AB+BA** across all 6 prompts (`21.24` vs. `21.03 tok/s` warm; **`+7.6%`** over `v1`'s `19.74 tok/s` warm, hitting `84.5–86.7%` first-hit on standard and up to `2.38` acc/draft on holdout).

### Concrete M5 Max Options to Push from `~21–22 tok/s` → `28–32+ tok/s`

First-token accuracy is now very strong (`83–87%` standard, `94%` `squares`), so the remaining gap to `30 tok/s` sits in **two distinct places**:

1. **Option 1 (Highest Guaranteed Speedup): Target-Side `TOP_K: 8 → 6` (or `4`) KL Distillation on `Neo-2GB`**
   - Right now, target verify (`L=1: 57 ms`, `L=4: 99 ms`, `L=5: 119 ms`) spends ~45–55% of time reading `8` `TQ1_5` experts per layer (`48 × 8 = 384` expert reads per token).
   - Distilling `Neo-2GB` itself from `TOP_K=8 → 6` (using the existing MLX KL-recovery pipeline in [NEO_2GB_PLAN.md](NEO_2GB_PLAN.md) Step B3, keeping the exact same `1.8G` `.inkx` footprint!) cuts MoE DRAM reads by **`-25%`** (`-50%` at `TOP_K=4`):
     - Projected `L=1` plain: `~17.5 → ~20.5–22 tok/s` (`~46–49 ms`)
     - Projected `L=4..5` verify: `99–119 ms → ~80–95 ms`
     - Even at `v2-5L-sel`'s **current** acceptance (`2.1–2.4` acc/draft), `TOP_K=6` pushes Neo speculative decode straight to **`~26–29 tok/s`** (`~30+ tok/s` with `TOP_K=4` if quality holds!).
   - *Note:* Re-extract taps and run a short `~500`-step `v2` drafter adaptation pass on the `TOP_K=6` target afterward.

2. **Option 2 (Drafter-Side Multi-Step Chain Coherence, Positions `2..5`):**
   - `v2-5L-sel` hits **`83–87%` on position 1**, yet mean accepted length is `~2.06–2.38` tokens/draft (`cache`, `train`, `code` decay sharply after pos 1).
   - **Self-conditioned / scheduled-sampling selector training:** `train_dflash2.py` currently teacher-forces `prev_toks` for the Markov selector (`[anchor, target_0, target_1, ...]`), whereas inference (`d2_select_chain` / `d2_select_tree`) feeds the drafter's *own* predicted tokens. Mixing scheduled-sampling / 2-pass predicted predecessors into the selector loss + adding a **multi-step chain / beam consistency loss** over positions `1..5` directly trains positions `2..5` to stay coherent without teacher forcing.
   - **Lower `decay_gamma` in Stage 2 (`0.35 → 0.15–0.20`):** Once position-1 accuracy is already `>83%`, shifting loss weight toward positions `2..5` directly targets accepted chain length rather than over-optimizing position 1.
   - **Root top-2 calibration (`check_neo_decode.py` still logs `8–12` missed passes per 3 prompts where an unverified root alternative matched):** Ensure top-2 confidence is well-calibrated (or add a small top-2 ranking margin term on position 1) so `kNeo` profitably branches on uncertain roots (`cache`, `train`).

3. **Option 3 (Architectural Drafter Exploration on M5 Max):**
   - **Deeper/narrower vs. Eagle-style autoregressive lightweight head:** DFlash 2 predicts positions `1..7` in parallel (`[anchor, MASK×7]`), which naturally loses conditional dependence at positions `3..6` on high-entropy prose (`story`, `train`). If Option 2 hits a parallel-drafting ceiling around `~2.5` acc/draft, explore either:
     - **2-step iterative refinement** (run a fast 1–2 layer refinement pass conditioned on the top-1 draft tokens from pass 1 — fits cleanly on ANE in `+2 ms`), or
     - **2-layer EAGLE-3-style autoregressive drafter** on ANE (`~1.5 ms/step × 4 = 6 ms` total, full exact left-to-right token conditioning, zero parallel independence gap!).

---

## 5. M5 Max `TOP_K = 6` & `TOP_K = 4` Target Distillation Results & Neo Engine Hand-Off

Executed Option 1 on M5 Max using [recover_pruned_mlx.py](file:///Users/byronellis/Sources/ink/tools/recover_pruned_mlx.py) (`160` steps, `plan_c50_o32_984E.json`, `dense_r=32`, `w2_r=16`) followed by [polish_qat_tq15.py](file:///Users/byronellis/Sources/ink/tools/polish_qat_tq15.py) (`100` steps exact `TQ1_5 L=9 + Q3-STE`, best at step 75) and [export_neo_gguf.py](file:///Users/byronellis/Sources/ink/tools/export_neo_gguf.py).

### Complete `TOP_K = 8 / 6 / 4` Quality Pareto Curve (6-Domain Track B Yardstick)

| Model | `top_k` | MoE BW Cut | Stage-1 Pre-Quant KL | **Stage-2 Post-`TQ1_5 + Q3` KL** | **Val PPL** (`teacher = 3.963`) | **Top-1 Agree** | `code / math / json / prose / docs / tool` KL | Projected Neo Decode (w/ `v2-5L-sel`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Shipped `Neo-2GB` | `8` | `0%` | `0.4448` | `0.6153` | `3.991` (`+0.028`) | `75.5%` | `.526 / .380 / .509 / .967 / .629 / .678` | `21.2–22.1 tok/s` *(measured)* |
| **`Neo-2GB-k6`** | **`6`** | **`-25%`** | **`0.4448`** | **`0.6138`** *(better)* | **`4.038`** (`+0.075`) | **`74.8%`** (`75.2%`@100) | `.539 / .392 / .486 / .963 / .614 / .687` | **`~26–29 tok/s`** |
| **`Neo-2GB-k4`** | **`4`** | **`-50%`** | **`0.4911`** | **`0.6572`** (`+0.042`) | **`4.108`** (`+0.145`) | **`73.9%`** (`74.0%`@100) | `.568 / .414 / .521 / 1.037 / .666 / .734` | **`~30–35+ tok/s`** |

- **`Inkling-2-Mini-Neo-2GB-k6.gguf` (`2.77 GiB`, `inkling2_loop.expert_used_count = 6`):** Essentially lossless — lower overall post-quant KL than shipped `k=8` (`0.6138` vs. `0.6153`), beating `k=8` on `json`, `prose`, and `docs` while cutting **25% of MoE DRAM reads/FLOPs**.
- **`Inkling-2-Mini-Neo-2GB-k4.gguf` (`2.77 GiB`, `inkling2_loop.expert_used_count = 4`):** Cuts **50% of MoE reads/compute** at only `+0.042` KL (`0.6572`, still `-0.060` better than unpolished `k=8` PTQ) and `+0.117` PPL (`4.108` vs. `3.991`).

### Engine Wiring Checklist for MacBook Neo (`m->top_k`)
1. **Parse & propagate `m->top_k` BEFORE packing `.inkx`:**
   - In `Sources/Ink/ink_engine.mm`, read `inkling2_loop.expert_used_count` from GGUF into `m->top_k` (default `8`, clamp/validate `1..8`, used for `4`, `6`, `8`), write `hdr3.top_k = m->top_k` on `ink-tool pack --dense q3`, and load `m->top_k = hdr3.top_k` when opening `INKX0003`.
   - Do **not** pack `.inkx` for `k6`/`k4` until `m->top_k` parsing is wired (otherwise `hdr3.top_k` gets stamped as `8`).
2. **Minimal Metal kernel wiring (zero stride changes to batched `TQ1_5` kernels):**
   - Keep the existing 8-slot `ids[L][8]` / `wts[L][8]` stride everywhere so `asgn / 8`, `moe_gate_up_tq15_*`, `moe_down_tq15_*`, and `pf_moe_*` need **zero** stride changes.
   - Pass `top_k` (`uint`) to the router kernels (`route_1`, `route_group_b`, `route_group_b_ts`, and prefill router): select top `K = top_k` experts, normalize their `K` weights to sum to `1 * route_scale`, and write `id = 0xFFFFFFFFu`, `w = 0.0f` for slots `K..7` (so slots `K..7` never match `tids[a] == t` and are never added to `counts[]`, `lists[]`, or `active[]`).
   - On `L=1` decode, dispatch `m->top_k` (instead of `TOP_K = 8`) expert threadgroups for `moe_gate_up` and `moe_down` (and sum `0..top_k-1`).
   - In `pf_moe_sum` (and any batched MoE sum over `k = 0..7`), loop `k < top_k` (or skip `wts == 0.0f`) so uncomputed slots `K..7` are never accumulated.
   - In `AneMoeCtx` prefill (`pf_plan`), inactive slots are already excluded from `counts[]`, so hybrid GPU+ANE prefill works cleanly with zero changes.
3. **Validation & Follow-Up:**
   - Pack both `Inkling-2-Mini-Neo-2GB-k6.gguf` and `Inkling-2-Mini-Neo-2GB-k4.gguf` with `.build/release/ink-tool pack ... --dense q3` and run `bench`, `bench_neo_tree`, and `check_neo_decode.py` (standard + `--holdout`) on MacBook Neo (`plain` and `hybrid` with `v2-5L-sel`, plus recalibrating `kNeo[2..8]` if `T_verify` drops by 20–35%).
   - Once the winning target (`k6` vs. `k4`) is chosen, return to M5 Max to extract fresh taps from that target and run a short **`v3` DFlash 2** adaptation pass combining Option 2 (scheduled-sampling selector + `decay_gamma = 0.15–0.20` + root top-2 calibration).

### MacBook Neo `m->top_k` Measured Results (`k=8` vs. `k=6` vs. `k=4`, Unadapted `v2-5L-sel`)

All three targets pass `100%` exact greedy parity (`plain == hybrid` across all 6 prompts, `check_neo_prefill.py` `1024`-tok identical session caches, and `105/105` `k=8` `bench_neo_tree` backwards compatibility):

| Target Model | `L=1` Bench (`--n 64`) | 1K Hybrid Prefill (`check_neo_prefill`) | `L=2 / 4 / 6 / 8` Tree Verify | Plain 6-Prompt Avg (`std / hold`) | **Hybrid 6-Prompt Avg w/ Unadapted `k=8` `v2-5L-sel` (`std / hold`)** | `phys_footprint` (`bench` / `1K`) |
|---|---:|---:|---|---:|---:|---|
| `Neo-2GB` (`k=8`) | `~18.5 tok/s` (`54.5 ms`) | `~105 tok/s` | `67.7 / 97.6 / 126.1 / 166.3 ms` | `17.51 / 17.39 tok/s` | `22.12 / 21.61 tok/s` (`2.06–2.12` acc/draft) | `0.35 / 0.93 GiB` |
| **`Neo-2GB-k6`** | **`21.8 tok/s`** (`45.9 ms`, `+18%`) | **`135.4 tok/s`** (`285 tok/s` GPU) | `63.8 / 86.5 / 116.0 / 151.1 ms` | **`20.10 / 19.90 tok/s`** | **`23.55 / 23.65 tok/s`** (`math 27.6`, `squares 28.9`, `1.95–2.05` acc/draft) | `0.36 / 0.93 GiB` |
| **`Neo-2GB-k4`** | **`26.3 tok/s`** (`38.0 ms`, `+42%`) | **`174.8 tok/s`** (`347 tok/s` GPU) | `55.5 / 75.5 / 99.7 / 132.1 ms` | **`24.32 / 24.02 tok/s`** | **`28.10 / 28.97 tok/s`** (`code 27.7`, `math 29.9`, `story 26.8`, **`squares 42.2`**!, `1.70–2.08` acc/draft) | `0.35 / 0.93 GiB` |

- **Per-`top_k` scheduler curves (`kNeo4`, `kNeo6`, `kNeo`):** Added `ink_model_top_k()` in [ink.h](file:///Users/byronellis/Sources/ink/Sources/Ink/include/ink.h) and wired exact measured `dec_ms_ema` (`38 / 46 / 56.5 ms`) and `extra[2..8]` curves in [server.c](file:///Users/byronellis/Sources/ink/Sources/InkServerCore/server.c).
- **Qualitative check (`code`, `math`, `story`):** Both `k=6` and `k=4` produce clean, coherent reasoning and exact math (`k=4` solved `180/60 + 120/40 = 6h → 300/6 = 50 km/h` cleanly within 160 tokens).
- **Next on M5 Max (`v3` DFlash 2):** Even *before* drafter adaptation, `Neo-2GB-k4` already averages **`28.0 tok/s` across all 6 prompts** (`28.97 tok/s` holdout, `42.2 tok/s` on `squares`) while `v2-5L-sel` drops to `1.71` acc/draft on standard `k=4` prompts (vs. `2.06` on `k=8`). Adapting `v3` DFlash 2 to `k=4` (or `k=6`) taps with Option 2 (scheduled-sampling selector + lower `decay_gamma = 0.15–0.20` + root top-2 calibration) is projected to push **`Neo-2GB-k4` cleanly past `31–35+ tok/s`** (and **`Neo-2GB-k6` to `26–29+ tok/s`**) at the exact same `<1 GiB` dirty footprint!

---

## 6. M5 Max `v3` DFlash 2 Adaptation on `Neo-2GB-k4` (`v3-k4-5L`)

Implemented Option 2 chain-coherence upgrades in [train_dflash2.py](file:///Users/byronellis/Sources/ink/tools/train_dflash2.py):
- **Greedy chain-frontier weighting (`--frontier-boost 1.0`):** runs a stop-gradient 7-step greedy selector chain per batch to locate each block's exact break position `k*` and boosts weight `2.0×` at `k*` and `1.5×` at `k*+1` (directly extending accepted chain length with exact teacher-forced bigram conditioning).
- **Total Variation overlap (`--tv-weight 0.25`)** matching exact speculative acceptance `sum min(P_target, P_student)` alongside full-vocab `target_kl` + `ce_weight=0.30`.
- **Lower position decay (`--decay-gamma 0.18`)** pouring 2–3× more gradient into positions `2..5` + **root top-2 calibration (`--root2-weight 0.15`)** upweighting pos-0 selector CE whenever `target_0` falls outside top-2.

Trained `1,200` steps (`41.9 min`, `--qat ane_w4`, unfrozen selector `--selector-lr-scale 0.35`, `lr=4.5e-5`, initialized from `v2-5L-sel`) on `1,200` fresh on-policy `Neo-2GB-k4` rollouts (`671,896` train tokens, `60` held-out val seqs / `34,798` tokens):

| Evaluation Set (`Neo-2GB-k4` Target, ANE-W4) | Unadapted `v2-5L-sel` | **Adapted `v3-k4-5L`** | Gain |
|---|---:|---:|---:|
| **60-Prompt Held-Out Val (`VAL ANE-W4`)** | `4.319 tok/pass` (`acc=3.319`, `top16=83.8%`, `root2=87.7%`) | **`4.670 tok/pass`** (`acc=3.670`, `top16=87.4%`, **`root2=90.3%`**) | **`+0.351 tok/pass`** (`pos[2..5]` `+5–6%`) |
| **6 Unseen Neo Prompts (`ink-tool draft`, `INK_ANE_D2=1`, first-96)** | `3.065 acc` (`4.065 t/p`) | **`3.413 acc` (`4.413 t/p`)** (`math +0.74`, `squares +0.53`, `train +0.52`, `story +0.22`) | **`+0.348 acc` (`+11.4%`)** |
| **6 Unseen Neo Prompts (`ink-tool draft`, `INK_ANE_D2=1`, full-192)** | `2.971 acc` (`3.971 t/p`) | **`3.210 acc` (`4.210 t/p`)** *(ANE-W4 `3.210` > GPU-Q4 `3.109`!)* | **`+0.239 acc`** |

### Transfer-Ready Artifacts for MacBook Neo
- `models/Inkling-2-Mini-Neo-2GB-k4-DFlash2-v3-5L-Q8_0.gguf` (`513M`)
- `models/Inkling-2-Mini-Neo-2GB-k4-DFlash2-v3-5L-Q8_0.gguf.inkx` (`234M`, packed with `--dense q4`)

### Measured Results on MacBook Neo (`Neo-2GB-k4` + `v3-k4-5L`) — `30+ tok/s` Goal Achieved!

Verified with `100%` exact greedy parity (`6/6` prompts `plain == hybrid`, `11/11` `check_dflash2_taps.py`) at **`1,544 MB` (`1.51 GiB`, peak `1,550 MB`)** `ink-server --ctx 4096 --slots 1` `phys_footprint` (and `0.84 GiB` in `ink-tool`):

| Benchmark (`check_neo_decode.py --tokens 96`) | Plain `Neo-2GB-k4` | Unadapted `v2-5L-sel` | **Adapted `v3-k4-5L` (ANE W4A16)** | Per-Prompt Breakdown (`v3-k4-5L`) |
|---|---:|---:|---:|---|
| **Standard (`code`, `math`, `story`)** *(hybrid 2nd)* | `25.37 tok/s` | `28.10 tok/s` (`1.70` acc, `85.1%` 1st-hit) | **`30.97 tok/s`** (`+22.1%`, `1.96` acc, **`91.2%` 1st-hit**) | `code 29.9` (`2.82 t/p`), `math 33.7` (`3.31 t/p`), `story 29.7` (`2.46 t/p`) |
| **Holdout (`cache`, `squares`, `train`)** *(hybrid 2nd)* | `27.93 tok/s` | `28.97 tok/s` (`2.08` acc, `76.0%` 1st-hit) | **`30.67 tok/s`** (`+9.8%`, `2.12` acc, `76.0%` 1st-hit) | `cache 25.0` (`1.88 t/p`), **`squares 41.4`** (`5.05 t/p`, `18/18` 1st-hit), `train 29.7` (`2.13 t/p`) |
| **Paired AB+BA (`ANE W4A16` vs. `GPU Q4_1`)** | — | — | **`32.38 tok/s` ANE** (`31.72` std 2nd / **`33.07` hold 1st**, `squares 47.2`!) vs. `32.56 tok/s` GPU (`35.04` std 1st / `30.41` hold 2nd) | ANE W4A16 & GPU Q4_1 are within `0.5%` symmetric throughput (`ANE` leads `plain→hybrid` speedup `1.221×` vs. `1.200×`, `+0.08` acc/draft on std, `~50 MB` smaller weight footprint) |

- **Goal status:** Target of **`~2.0 GiB` footprint** and **`30+ tok/s` effective decode** on 8 GB MacBook Neo is **achieved**:
  - **Footprint:** **`1.51 GiB`** live `ink-server --ctx 4096 --slots 1` `phys_footprint` (`1.8G` target `.inkx`, `184 MB` ANE W4A16 drafter).
  - **Effective decode:** **`30.7–31.0 tok/s`** running warm after plain (and **`32.4–35.0 tok/s`** cool/paired, peaking at **`41.4–47.2 tok/s`** on `squares` and **`33.7–38.0 tok/s`** on `math`), up from `~10.5 tok/s` at the start of the Neo optimization effort (**`~3.0×` speedup**)!
- **Key remaining bottleneck (if pushing further toward `35–40 tok/s`):** On `Neo-2GB-k4`, plain `L=1` decode is now `35–38 ms` (`26–29 tok/s`), raising `T_draft / T_decode` to `~0.39` (`15 ms / 38 ms`). On high-entropy prompts like `cache` (`25.0–26.2 tok/s`, `66%` first-hit + `8` omitted root-2 matches = `~93%` top-2 recall), further gains come from either faster drafting (`~8–10 ms`, e.g. narrower Q2 shortlist / 3–4L distilled drafter without acceptance loss) or recovering more root-2 matches without breaking 8-key attention block parity.




