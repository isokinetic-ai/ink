# Inkling 2 Mini: forward pass, as implemented by `ink`

This is the engine's working spec: what one forward pass computes, how the GGUF tensors map onto it, and which kernels it needs.

Sources:
- oMLX's MLX implementation (`omlx/patches/inkling2/{model,kernels}.py`, Apache-2.0)
- atomic-engine's graph (`src/models/inkling2{,-loop}.cpp`, MIT)
- The `AtomicChat/Inkling-2-Mini-GGUF` files

Items marked **verify** are conventions the reference harness must confirm before kernels depend on them.

## Shapes

| | |
|---|---|
| hidden `H` | 2304 |
| layers | 24 (sliding: all except 5, 11, 17, 23, which are global) |
| attention | 24 query heads, 8 KV heads, head dim 128 (same for sliding and global) |
| sliding window | 1024 (keys at backward distance `d < 1024`) |
| relative bias | `d_rel` 16, extent 1024 |
| short conv | kernel 4 |
| attention-residual block | 6 layers (boundaries at layers 0, 6, 12, 18) |
| MoE | 128 routed experts, top-8, no shared experts, expert FFN 1152, `route_scale` 8 |
| softcaps | MLP gate 4, MLP up 25, final logits 30 |
| clips | q/k L2 clip 22.627 (= 16·√2), relative-query L2 clip 8.0 |
| log scaling (global only) | floor 8192, alpha 0.1 |
| vocab | 201024 (200058 real; padded ids get logit −∞) |
| loop | core layers 6–17, 3 passes, controller rank 64 |
| RMSNorm eps | 1e-6 |

No RoPE. Position comes from the short convolutions, the relative bias and the sink.

## Layer schedule (one entry per *visit*)

```
0..5            pass 0      (prelude)
6..17           pass 0, 1, 2 (core)
18..23          pass 0      (coda)
```

That's 48 visits. **Every visit owns its own cache entry:** a KV cache and four conv states. The loop passes don't share KV.

## Notation

- `urms(x)`: RMS-normalize with no gain, in FP32.
- `RMSNorm_w(x)`: `urms(x) · w`.
- `mix(blocks, p, Q)`: attention-residual mix. The sources are `S = [blocks..., p]`, all unit-RMS FP32 `[H]`. For each query row `q ∈ Q` (`[nq, H]`): `w = softmax_s(S·q · H^-½)` (precise softmax), output `Σ_s w_s S_s`. Returns `[nq, H]`.
- `conv(x, w, state, scale)`: causal depthwise conv over the last 4 tokens, `Σ_j w[c, j] · x[t−3+j]`. In GGUF every static conv (`attn_{k,v}_conv`, `*_post_conv`, sliding or global) uses this layout, so tap `w[:, 3]` is the current token. The MLX code stores the global static taps reversed; the GGUF converter already normalized them. The output is `(conv + x) · scale`. State is the last 3 inputs.
- `dynconv` adds per-token taps `dyn[head, lag] · x[t − lag]`, where lag 0 is the current token. `dyn` comes from `attn_{k,v}_conv_proj`, laid out as `[lag + 4·head]`.
- `softcap(x, c) = tanh(x/c) · c`.
- `l2clip(x, g, t) = (x·g) · min(t / (‖x·g‖ + 1e-6), 1)`, per head.

## Forward

```
h = RMSNorm_embd(embed[token])                       # partial block sum, bf16
blocks = []                                          # completed unit-RMS blocks
for visit (i, pass) in schedule:
    if i == 6 and pass == 0: prelude = (h, copy(blocks))
    if i == 6 and pass > 0:                          # restart the core
        bank = (blocks[len(prelude.blocks)+1:], urms(h))
        h, blocks = prelude
    h = layer_i(h, blocks, cache[visit], bank if pass > 0 else none)
x = mix(blocks, urms(h), output_res_query)[0]
logits = softcap(lm_head(RMSNorm_out(x)), 30); logits[200058:] = −∞
```

### `layer_i(h, blocks, cache, bank)`

```
h_n = urms(h)
# attention inputs
if i == 0:        xq = xk = xv = h
elif sliding:     xq = xk = xv = mix(blocks, h_n, attn_res_query[1])
else:             xq, xk, xv = mix(blocks, h_n, attn_res_query[3])
if bank:          M = mix(bank.blocks, bank.partial, loop_msg_query[4])  # 4 message rows: q,k,v,ffn
                  xq, xk, xv = ctrl_{q,k,v}(x, M[0..2])
sliding:  xq, xk, xv = RMSNorm_attn(...)      # with no bank, only xq is used: k, v also come from xq
global:   xq = RMSNorm_qin(xq); xk = RMSNorm_kin(xk); xv = RMSNorm_vin(xv)

q    = Wq·xq   [24×128]       r    = Wrel·xq [24×16]
gate = Wgate·xq [24×128]      sink = Wsink·xq [24]
k    = Wk·xk   [8×128]        v    = Wv·xv   [8×128]
sliding: k = conv(k, k_conv, s0, 1/√5);  v = conv(v, v_conv, s1, 1/√5)
global:  k = dynconv(k, Wkconvproj·xk, k_conv, s0, 1/√9)   # static conv + per-token dynamic taps
         v = dynconv(v, Wvconvproj·xv, v_conv, s1, 1/√9)
q = l2clip(q, q_clip, 22.63);  k = l2clip(k, 1, 22.63);  v = urms(v)
r = l2clip(r, rel_clip, 8.0)
global: τ = 1 + 0.1·ln(max((pos+1)/8192, 1));  q *= τ;  r *= τ
rel = r · rel_bias            # [24 × 1024]: bias for backward distance d
o = attention(q, K, V, rel, sink)        # below
a = Wo·(o · sigmoid(gate))
a = conv(a, attn_post_conv, s2, 1/√5)
if i % 6 == 0:  blocks.append(h_n);  resid = a          # block boundary: start a new partial sum
else:           resid = h + a
y = mix(blocks, urms(resid), ffn_res_query[1])[0]
if bank: y = ctrl_ffn(y, M[3])
m = MoE(RMSNorm_ffn(y))
m = conv(m, ffn_post_conv, s3, 1/√5)
return resid + m
```

### Attention with relative bias and sink

For a query at position `p` and key at `p − d` (`d ≥ 0`):
- `logit = q·k / √128 + (d < 1024 ? rel[d] : 0)`
- Sliding layers only see `d < 1024`. Global layers see every earlier key.
- A sink of value zero is added per head, with logit `sink`.
- Softmax over `{sink} ∪ keys`. The output is `Σ softmax · v`; the sink contributes nothing to the sum, only to the normalizer.
- GQA: 3 query heads per KV head.

### Loop controller `ctrl(x, m)`

```
z    = [bf16(urms(x)), bf16(urms(m))]           # rounded to bf16, accumulated in FP32
low  = bf16(z · W_down)                         # W_down: [2H → 64]; the x half and the m half are separate matmuls, summed
gain = tanh(low · W_gain);  forget = tanh(low · W_forget)   # [64 → H] each
out  = (1 − forget) · x + gain · m
```

`loop_*_ctrl_down` (`[4608, 64]`) takes `concat(urms(x), urms(m))`, with the x half first (atomic-engine's `control()`).

### MoE

```
logits = x · W_router (FP32)            s = sigmoid(logits)
top8 by (s + exp_probs_b)               w_k = s_k / Σ s · 8      # bias only affects selection
per expert e: [g, u] = W13_e · x       act = softcap(g,4)·sigmoid(g)·softcap(u,25)
out = Σ_k w_k · W2_e · act
```

In GGUF, `ffn_gate_up_exps` is laid out as **`[gate rows 0..1151 | up rows 1152..2303]`**, which the reference harness confirms. The MLX checkpoint is interleaved instead.

## Reference harness

[`tools/reference/inkling_ref.py`](../tools/reference/inkling_ref.py) is this spec as a plain FP32 NumPy forward pass over a GGUF's dequantized weights. [`validate.py`](../tools/reference/validate.py) checks it against atomic-engine's `llama-server` on the same file.

Last run, on the Q4_K file with 2 prompts and 12 greedy tokens each: argmax agreed 24/24, and the largest top-5 log-probability difference was 0.042. With `--dump`, the harness writes logits, per-visit outputs and expert routes to an `.npz`, which ink's kernels are checked against.

## GGUF tensor map

Names are `blk.N.*`, and the shapes listed are GGUF `ne` order (input dimension first).

| GGUF | Role | Shape | Q4_K file | IQ2_M file |
|---|---|---|---|---|
| `token_embd` | embedding | 2304×201024 | Q8_0 | Q4_K |
| `token_embd_norm` | embedding RMSNorm | 2304 | F32 | F32 |
| `attn_res_query` | attention-residual queries (absent in layer 0) | 2304×{1,3} | F32 | F32 |
| `attn_norm` (sliding) / `attn_{q,k,v}_inp_norm` (global) | attention input norms | 2304 | F32 | F32 |
| `attn_q`, `attn_gate` | | 2304×3072 | Q8_0 | Q8_0 |
| `attn_k`, `attn_v` | | 2304×1024 | Q8_0 | Q8_0 |
| `attn_rel` | relative query | 2304×384 | Q8_0 | Q8_0 |
| `attn_sink_proj` | | 2304×24 | Q8_0 | Q8_0 |
| `attn_{k,v}_conv` | static conv taps | 4×1024 | F32 | F32 |
| `attn_{k,v}_conv_proj` (global) | dynamic taps | 2304×32 | Q8_0 | Q8_0 |
| `attn_q_clip`, `attn_rel_clip` | per-head gains for `l2clip` | 128×24, 16×24 | F32 | F32 |
| `attn_rel_bias` | relative bias projection | 16×1024 | F32 | F32 |
| `attn_output` | | 3072×2304 | Q8_0 | Q8_0 |
| `attn_post_conv`, `ffn_post_conv` | | 4×2304 | F32 | F32 |
| `ffn_res_query`, `ffn_norm` | | 2304 | F32 | F32 |
| `ffn_gate_inp`, `exp_probs_b` | router, selection bias | 2304×128, 128 | F32 | F32 |
| `ffn_gate_up_exps` | W13 | 2304×2304×128 | **Q4_K** | **IQ2_XXS** |
| `ffn_down_exps` | W2 | 1152×2304×128 | **Q5_0** | **Q2_0** (16 layers), **IQ4_NL** (8 layers) |
| `loop_msg_query` (layers 6–17) | | 2304×4 | F32 | F32 |
| `loop_{q,k,v,ffn}_ctrl_down` | | 4608×64 | Q8_0 | Q8_0 |
| `loop_{q,k,v,ffn}_ctrl_{gain,forget}` | | 64×2304 | Q8_0 | Q8_0 |
| `output_res_query`, `output_norm` | | 2304 | F32 | F32 |
| `output` | lm_head | 2304×201024 | Q8_0 | Q6_K |

**Sizes:** the Q4_K file is 9.17 GB of Q4_K, 5.61 GB of Q5_0 and 1.7 GB of Q8_0. The experts dominate; the dense weights are about 1.7 GB.

## Kernel set

- **Phase 2 (Q4_K file):** quantized mat-vec and mat-mul for Q8_0, Q4_K and Q5_0, an expert gather version for Q4_K and Q5_0, and an embedding row lookup.
- **Phase 4 (IQ2_M file):** adds IQ2_XXS, Q2_0, IQ4_NL and Q6_K.

**Other kernels:**
- attention-residual mix, for block counts up to 5 and 1, 3 or 4 queries
- RMSNorm and `urms`
- the static and dynamic short convs, with their state
- `l2clip`
- the relative-bias table
- banded attention with a sink: decode and prefill, sliding and global
- router top-8
- softcapped SwiGLU
- loop controller
- final softcap and the vocab mask

## KV and state per visit

- **Sliding visits (40):** a K/V ring buffer of 1024 × 8 heads × 128.
- **Global visits (8):** layers 5 and 23 once each, and layers 11 and 17 three times each. Their K/V grows with context: 8 visits × 8 heads × 128 × 2 (K and V) = 16K values per token, which is 32 KB at fp16 and 8 KB at q4.
- **Conv state (every visit):** 3 rows each of k (1024), v (1024), attention output (2304) and FFN output (2304).

## Decode performance (Phase 3)

Measured on an M5 Max with the Q4_K GGUF, greedy decode, everything in RAM, exact against the FP32 reference:

| context | ms/token | tok/s |
|---|---|---|
| 1–64 | 12.6 | 79.5 |
| ~1K | 15.7 | 63.6 |
| ~4K | 18.1 | 55.2 |

The Phase 2 baseline was 18.0 ms/token (55.5 tok/s) at short context and 59.8 ms (16.7 tok/s) at 4K.

**What changed:**
- **Fusion:** a visit is now about 9 dispatches, or 16 with a loop bank, down from about 55. Decode went from ~2,600 dispatches per token to ~620.
  - `mixk` does the attention-residual mix together with its own `urms`, the block append, the RMSNorm epilogue and the inverse RMS of its output.
  - `mvs` is a segmented Q8_0 matvec. It runs all of a visit's projections in one dispatch, and its epilogues fold in the output projection's post-conv and residual, and the softcap on the final logits.
  - `qkv_post` handles per-head clip and RMS, the k/v convs with their state, the KV store and the relative-bias table.
  - Attention applies the sigmoid gate directly.
  - Gate/up does top-8 routing and the softcapped SwiGLU in the same kernel.
  - Down sums over all 8 experts with their weights, then applies the post-conv and residual.
  - The loop controllers are two dispatches for q, k and v together.
- **Matrix-vector kernels:**
  - Q8_0 computes 4 rows per SIMD group, with 4 lanes per block and `packed_char4` loads.
  - Q4_K reads each block header as one `uint4`, with 16 values per lane per header and two superblocks per step.
- **Attention:** split-K flash decoding, with 128-key chunks per KV head. Each lane scores its own key, and a combine pass merges the chunks with the sink.

**Where it stands:**
- **Bandwidth:** about 2.9 GB of weights are read per token. The output layer streams at ~510–580 GB/s, but the cold expert kernels manage only ~380–400 GB/s, which looks limited by scattered expert rows. A weight layout made for streaming, planned with Phase 4, is the next big gain for them.
- **KV precision:** the KV cache stays FP32. FP16 (`kv_t` in the kernels) halves KV traffic but drifts by up to about 1 log-prob on some positions. It needs evaluating on real text alongside the Phase 5 KV work.
- **Next levers:** speculative decoding (with the MTP head or the DSpark draft) needs a batched verify pass; GPU-side sampling with pipelined command buffers would save about 0.4 ms/token of CPU.

## Batched forward and speculative decoding

`ink_forward(s, tokens, n)` runs up to 16 tokens in one pass, starting at the session position, and produces logits for every token. Its main pieces:

- **Dense weights:** each Q8_0 block is read once and applied to all tokens (`mvs_b`).
- **MoE:** grouped by expert. `route_group_b` builds per-expert assignment lists, so each active expert's weights are read once for all the tokens routed to it (`moe_gate_up_b`, `moe_down_b`, `moe_combine_b`).
- **Attention:** split-K with a query-token grid dimension.
- **Convs:** the short convs run sequentially over the batch inside their kernels and record their inputs, `[3 + L][C]` per conv per visit.
- **Rollback:** `ink_rollback(s, keep)` restores every conv state from that history and rewinds the position. KV entries past the position are ignored. Sliding-window rings hold 1,024 + 16 slots, so a rejected batch never overwrites keys an accepted position still needs.

The batched kernels follow exactly the same per-lane summation order as the decode kernels, so **batched and decode results are bitwise identical**. That was verified in every combination: all-batched, batch-then-decode, and batches of 5. It no longer holds for every pass: the M5's accelerator kernels (`mvs_b_tf_*`, from 4 tokens, off with `INK_NO_TARGET_TF=1`) and the M4's `mvs_b_sg_*` (from 6 tokens) round differently. 2-bit dense weights (`s2`) use neither.

This matters because MoE routing is sensitive. A 2e-5 difference can flip a near-tied expert choice and change the text. With bitwise identity, speculative decoding is lossless by construction: its output is identical to plain greedy.

`ink_generate` implements greedy decoding with prompt-lookup drafts:
- Drafts are the tokens that followed the latest earlier match of the longest suffix 4- down to 2-gram.
- The draft length is adaptive: it doubles after full acceptance, shrinks to the accepted length plus one after a rejection, and pauses speculation after repeated misses.

**Measured (M5 Max, Q4_K, 200 new tokens):**

| prompt | plain greedy | prompt-lookup speculation | tokens/pass |
|---|---|---|---|
| code rewrite (719-token prompt) | 70.9 tok/s | **115 tok/s** | 8.0 |
| short creative prompt | 74.7 tok/s | 72.4 tok/s | 1.02 |

Output is identical to plain greedy in all cases.

**Batched pass cost** (random tokens): 16.4 ms at L=1, 29.8 ms at 4, 47.9 ms at 8, 90.8 ms at 16. About 65% of it is experts: 16 tokens × top-8 touch roughly 90 distinct experts per visit, and every one must be read. Dense `mvs_b` is compute-bound at ~2.6 TFLOP/s for L=16.

The learned drafter, DSpark, is described below.

## Prefill (MMA)

`ink_prefill(s, tokens, n, all_logits)` runs passes of up to 512 tokens.

- **GEMMs:** `pf_q8` (dense Q8_0, segmented), `pf_router` (F32), `pf_gate_up` (Q4_K with fused SwiGLU) and `pf_down` (Q5_0) share one tile engine. Each threadgroup computes 64 weight rows × 32 tokens, 32 columns of K per step. Loaders split into `fetch`, which issues the next step's vectorized global reads before the current step's matmuls, and `deq`, which decodes into FP32 with the decode kernels' formulas.
- **Tensor units:** the tiles run on the M5's GPU matrix units through Metal 4 `matmul2d` (MetalPerformancePrimitives), not `simdgroup_matrix`. Measured on M5 Max:
  - half×half→float tensor ops: 60 TFLOPS (bf16 the same);
  - `simdgroup_matrix`: 16 TFLOPS at any precision, the same as plain FP32 FMA, because it runs on the shader ALUs and dequantization competes with it.

  Plain half tiles lose too much: the 48-visit loop amplifies the rounding into near-tie argmax flips. So by default (`INK_PF=exact`) both operands are split into hi and lo halves: x = xh + xl, and w·256 = wh + wl (the ×256 keeps wl clear of half underflow). One K=96 matmul per step computes `[xh | xh | xl] · [wh | wl | wh]ᵀ`. The dropped xl·wl term is about 2⁻²² relative, so results match the FP32 path to rounding.
  - The router always uses the FP32 path, because it picks the experts.
  - `INK_PF=fast` uses plain half tiles (K=32), about 1.5× faster still.
  - `INK_PF=f32` uses the shader-ALU FP32 MMAs. It is bitwise identical to the previous prefill.
- **Experts:** routing appends each assignment to its expert's list with atomics. `pf_plan` turns the lists into 32-assignment tiles and writes indirect dispatch arguments, so the expert GEMMs launch exactly the tiles needed with no CPU round trip.
- **Attention:** `pf_attn2` is flash attention. 4 SIMD groups (32 queries of one head) share 16-key K/V tiles, output accumulators stay in registers, and the online-softmax rescale is a multiply by a diagonal matrix. The relative bias, sink and sliding-window mask are applied per row.
- **Short convs** are FIR filters of their inputs, so they run in parallel over tokens (`pf_conv_post`, and the k/v convs inside `pf_qkv_post`). `pf_conv_save` then stores the last three inputs as the state.
- Only the last token's logits are computed unless `all_logits` is requested, for validation.

Prefill is not bitwise identical to decode, and doesn't need to be. Against the FP32 reference over 1,100 tokens:
- With 64-token passes, argmax agrees 1,098/1,100.
- Per-layer outputs differ only at rounding level (≤2e-6).
- The few larger log-prob differences (≤0.27) come from rounding flipping near-tied experts, the same MoE sensitivity seen between other paths.
- `INK_DEBUG_ATTN_V1=1` selects the simpler 8-query attention kernel, which matches the reference to 4 decimals.

**Accuracy** against the FP32 reference over 300 tokens of the code prompt:

| `INK_PF` | argmax | top-1 \|Δlogprob\| mean / max | worst top-5 \|Δ\| |
|---|---|---|---|
| `f32` | 300/300 | 0.0000 / 0.0000 | 0.0001 |
| `exact` (default) | 300/300 | 0.0000 / 0.0000 | 0.0001 |
| `fast` | 296/300 | 0.014 / 0.42 | 3.7 |

Greedy generation of 200 tokens after the code, tool-call and prose prompts:
- `exact` gives the same tokens as `f32` on all three.
- `fast` diverges on two of the three.
- Making any one GEMM kind lossy on its own (Q8, gate/up or down) already costs 0.1–0.4 log-prob, so the sensitivity isn't confined to one place.

**Measured (M5 Max, Q4_K, tok/s; run-to-run noise about ±5%, thermal):**

| prompt | `f32` | `exact` | `fast` |
|---|---|---|---|
| 719 tokens (code) | 721 | 862–898 | 1,323 |
| 1,024 tokens | 781 | 940 | 1,407 |
| 4,000 tokens | 667 | 701–772 | 1,005 |

At 4,000 tokens, attention (`pf_attn2`, still shader-ALU MMAs) takes about a third of the time. The exact split triples the matmul work, which caps its gain over FP32 at about 1.5×.

What was tried on the tile loader, all keeping FP32 output bitwise identical:
- prefetching the next step into registers;
- padding the tile rows against bank conflicts;
- double-buffering the threadgroup tiles;
- half-precision weight tiles.

None of them helped by more than 3%. With dequantization and FP32 MMAs sharing the same ALUs, there is no latency left to hide.

On the int8 path, the tensor units accept int8 quants directly (half×int8, 54 TFLOPS), but the per-block scale then has to be folded in every 32 columns. An elementwise pass over the cooperative accumulator costs about 2.5× the matmul, so the exact hi/lo split wins.

The profiler bills `pf_conv_save` with the preceding kernels' tail: removing it doesn't change the total.

**Tensor tiles for decode?** Not as they stand. The decode matvecs are bandwidth-bound (0.9 ms for the output layer, where a tile kernel took 2.2 ms at 1 token), and verify passes must stay bitwise identical to decode for exact speculation. Tensor-unit attention (`pf_attn2` on matmul2d with the same hi/lo split) is the next prefill lever.

## DSpark drafter

DSpark (`dspark-Inkling-2-Mini-Q8_0.gguf`, GGUF arch `dflash`, 368M parameters) proposes 7 tokens per block from the target's own hidden states. It shares the target's token embedding and lm_head. `ink_drafter_open` maps it next to the model, and `ink_session_set_drafter` attaches it to a session at position 0.

**Context.** For every committed position, the drafter needs four target features:
- the residual stream entering visits 5, 23 and 41 (the outputs of visits 4, 22 and 40);
- the final normed hidden state (`output_norm` of the output mix).

Every forward path (decode, batched, prefill) copies these taps (`d_tap`) when a drafter is attached, then injects them in the same command buffer:
- `d_ctxmix` computes, per draft layer, `rms(Σ ctx_mix[k] · feature_k) · ctx_norm` (no softmax). A fifth mix (`markov_ctx_mix`, `markov_ctx_norm`) gives `f_rnn`, which conditions the recurrent head.
- `attn_k_ctx` and `attn_v_ctx` project each layer's context mix into K/V (`mvs_b`, or MMA tiles for prefill passes over 16 tokens). `d_kctx_post` applies `k_ctx_norm` per head plus RoPE to K and stores both in the draft caches.
- The caches are rings of 2,048 for the two sliding layers and the full context for the global one. `f_rnn` has its own ring.

Rejected verify positions leave stale context behind. That's harmless: the next block overwrites those slots, and attention never reads past the block.

**Block** (`ink_draft(s, anchor, n, …)`, with n = session position):
- **Input:** row 0 is `rms(token_embd[anchor]) · token_embd_norm`, the drafter's own norm. Rows 1–7 are `mask_embd`, not normed.
- **3 layers, sliding pattern [T, F, T]:** pre-norm attention with `attn_q_norm`/`attn_k_norm` per head and NeoX RoPE (base 1e6, all 128 dims), then a SwiGLU FFN (9,216).
- **Attention:** every row sees context keys n−1024 … n−1 on sliding layers (all of them on the global layer), plus all 8 block rows, non-causally. Scale is 1/√128, with no sink or relative bias.
- **Recurrent head**, for rows i = 1 … n, in order:
  - `joint = joint_proj · [state | markov_w1[prev] | output_norm(h_i) | f_rnn(n−1)] + b` (768 = 3 × 256).
  - `state = cand + σ(gate) · (state − cand)` with `cand = tanh`, and `latent = tanh`.
  - `logits_i = softcap30(lm_head · output_norm(h_i) + markov_w2 · latent + b2)`.
  - `prev` starts as the anchor and is then each step's argmax, first maximum on ties.

Row i predicts the token at position n + i. Per step, `d_joint` runs one simdgroup per state element. `d_w2` fuses the 200,058-row correction with the base logits, softcap, and per-threadgroup max and softmax sum. `d_argmax` gives the draft token and its probability.

**Validation:**
- `tools/reference/dspark_ref.py` is the NumPy reference, and `dspark_check.py` drives it. It drafts at sampled anchors, counts acceptance against the target's greedy continuation, and with `--ink-dump` compares ink's draft tokens and logits.
- The reference accepts 6.72 of 7 on the code prompt and 0.52 on free text, matching atomic-engine's measured 18% acceptance on free text.
- ink agrees on 175/175 draft tokens. Its logits match the reference to 0.000 wherever the target's own features match. After position 881 of that sequence, the target itself drifts from the FP32 reference by rounding-level expert flips (argmax still 919/919), and the draft logits follow (top-1 ≤ 0.14 log-prob).

**Speculation policy** (`ink_generate` with a drafter):
- Draft up to 7 tokens, then verify the prefix with the best expected gain. That gain is accepted tokens, estimated as the drafter's cumulative probability ⁴ (which fits its observed calibration), minus the verify pass's extra cost over a decode step.
- Verify-to-decode cost ratios (random tokens): 1.22 at 1 token, 1.59 at 2, 1.96 at 3, 2.34 at 4, 2.80 at 5, 3.20 at 6, 3.56 at 7, 3.90 at 8.
- When no prefix pays, decode instead. Drafting then backs off, for 1, 2, 4, 8 and then 16 steps, with 3-token probes in between.

**Measured (M5 Max, Q4_K, greedy, output identical in every case):**

| prompt | plain greedy | prompt lookup | DSpark | tokens/pass |
|---|---|---|---|---|
| code rewrite (719-token prompt, 200 new) | 71.0 tok/s | 115.8 | **124.1** | 7.41 |
| tool calls: file 6 Linear issues (646-token chat prompt, 400 new) | 70.3 | 78.1 | **97.4** | 4.26 |
| short creative prompt (200 new) | 74.9 | 72.8 | 69.2 | 1.12 |

A draft costs about 5.2 ms of GPU time for 7 tokens:
- about 2.3 ms for the target's lm_head on 7 rows and about 2 ms for the three layers, both compute-bound in `mvs_b`;
- 1.3 ms for the 7 `markov_w2` steps (about 570 GB/s);
- 0.2 ms for the joint projections.

On free text, probes and the occasional verify cost about 7%. A host app can leave the drafter off for sessions that are mostly prose.

**Next steps:**
- A faster MMA tile loader, for prefill, decode, verify passes and the drafter's batched matmuls (all compute- or loader-bound at small token counts).
- GPU-side argmax for the target, to remove the per-pass CPU logit scan.

## Performance optimization plan & results (pre-SSD / pre-KV quant)

Target: **> 50 tok/s on <= 8–10 GB RAM** (with IQ2_M + SSD streaming + KV quantization coming next).

### Implemented & measured (M5 Max, Q4_K GGUF)

| workload | before | after | gain |
|---|---|---|---|
| decode, short context (1–32) | 12.64 ms wall / 12.20 ms GPU (79.1 / 82.0 tok/s) | **11.89 ms wall / 11.52 ms GPU (84.1 / 86.8 tok/s)** | +6% |
| decode, 4K context (4001–4032) | 18.1 ms (55.2 tok/s) | **14.17 ms wall / 13.74 ms GPU (70.6 / 72.8 tok/s)** | **+28–32%** |
| batched forward, L = 8 | 49.53 ms/pass | **38.06 ms/pass** | **+30%** |
| `moe_gate_up_q4_K` (cold) | 59.7 µs (400 GB/s) | **54.2–56.3 µs (424–441 GB/s)** | +6–10% |
| `moe_down_q5_0` (cold) | 39.2 µs (373 GB/s) | **31.3 µs (466 GB/s)** | **+25%** |
| `lm_head mvs_b` L = 4 | 1,353 µs (364 GB/s) | **975–1,068 µs (461–505 GB/s)** | **+27–39%** |
| `mixk` 5 blocks + norm | 10.6 µs | **7.0 µs** | **+51%** |
| DSpark draft (7 tokens) | 5.20 ms GPU | **3.50 ms GPU** | **+49%** |
| DSpark generate (short prompt, 64 new) | 93.3 tok/s GPU (79 ms draft) | **115.9 tok/s GPU (39 ms draft)** | **+24%** |
| prefill 1K / 4K (`INK_PF=exact`) | 940 / 701–772 tok/s | **1,096 / 981 tok/s** | **+17% / +27–40%** |
| prefill 1K / 4K (`INK_PF=fast`) | 1,407 / 1,005 tok/s | **2,030 / 1,859 tok/s** | **+44% / +85%** |
| session decode scratch RAM | ~360 MB permanent | **~35 MB** (prefill scratch transient + 8 slots, decode aliased to batched) | **−325 MB** |

**Verification:** decode and batched-8 remain **bitwise identical** (`cmp` 0 bytes diff); decode vs prior baseline max abs logit diff `9.5e-6`; 32-token `INK_PF=exact` prefill (including loop-controller GEMM and exact hi/lo tensor-unit `pf_attn2`) matches batched-8 to `4.96e-5` max logit diff; DSpark greedy generation produces identical tokens.

**What changed:**
1. **Coalesced GQA attention & head-major KV (`[8][kv_stride][128]`):**
   - `attn_split` and `attn_split_b` cooperate across all 32 lanes on `d = 0..127` for both `K` and `V`, holding all 3 GQA query heads per simdgroup so K/V are read once per 3 heads with 512 B contiguous reads (fixing the 4 KB power-of-2 strided K bottleneck).
   - Chunks are key-position-aligned (`ATT_CHUNK = 64`, 8-key blocks), so `attn_split_b` loads K/V once into threadgroup memory for up to 8 query tokens × 3 GQA heads while staying bitwise identical to `attn_split`. Single-chunk passes (`nchunks == 1`) fuse sink + gate directly.
   - `qkv_post` / `qkv_post_b` / `pf_qkv_post` clamp relative-bias computation to `min(pos + 1, 1024)` and vectorize `rel_bias` reads (`float4`).
2. **Decode & batched MoE / Q8 / row kernels:**
   - `moe_gate_up_q4_K`, `moe_down_q5_0`, and `mvs_q8_0` pre-issue loads across rows before ALU unpack/dot; `moe_down_q5_0` uses 2 rows/SG + `ushort` `qh` loads; both MoE decode kernels compute `top8` once per threadgroup; `mv_f32` launches 128 × 32 TGs to fill all GPU cores.
   - `mvs_b` is templated (`mvs_b_4` `R=4`, `mvs_b_8` / `mvs_b_16` `R=2`) without 16 KB `xt` TG staging or barriers; `moe_gate_up_b` / `moe_down_b` tile expert assignments in chunks of 4 to eliminate >150-register spilling.
   - Row kernels (`mixk`, `mixk_b`, `norm_rows`, `norm_rows_b`, `embed_norm`, `embed_norm_b`, `d_norm`, `d_ctxmix`) switched from 768 scalar threads to 192 `float4` threads (6 SGs). `ctrl_up` / `ctrl_up_b` vectorize Q8_0 with `packed_char4` and TG-cached `low[64]` across 36–108 TGs.
3. **DSpark drafter & speculation:**
   - Small-M Metal 4 `matmul2d` kernel (`d_q8_tc`, `16 × 64 × 32` plain `half`) handles DSpark `L = 4..16` projections and `lm_head`; `pf_q8_fast` handles `L > 16`.
   - `markov_w2` (102 MB BF16) is quantized to Q8_0 (54 MB) at `ink_drafter_open` (`d_w2_q8`, skipping `d_lg` writes when `logits == nullptr`).
   - `d_attn_split` + `d_attn_combine` group by `(8 KV heads, chunks)` sharing K/V across all 8 block rows × 3 GQA heads (24× less KV traffic).
   - `ink_generate` tries 3–4-gram prompt lookup before DSpark and adapts `extra[]` online from observed verify/decode timings.
4. **GPU argmax, prefill & scratch RAM:**
   - `mvs_q8_0` / `mvs_b_t` fuse per-TG argmax (`ep == 1`, or greedy-only `ep == 4` skipping `tanh` softcap and 800 KB–6.4 MB logit writes) + `lm_argmax`; `ink_generate` reads `argmax_tok` directly with zero CPU logit scan.
   - Prefill loop controllers (`L > 16`) run through `pf_ctrl_cat` → `pf_q8` → `pf_ctrl_apply_norm` (reusing `p_z`, eliminating ~30.8 GB of redundant unbatched weight reads per 512-token chunk).
   - `gemm_tile_tc` shrinks exact-path TG memory from 18 KB → 12 KB (`[wh|wl]` + `[xh|xl]` with 3 `K = 32` `op.run` calls), and `WQ8` / `WQ5` use `packed_ushort4` vectorized loads.
   - `pf_attn2` runs on Metal 4 `matmul2d` (`32 × 32` tiles, in-register rescaling via `get_multidimensional_index`), with hi/lo exact split by default (`INK_PF=exact`) and plain `half` for `INK_PF=fast`.
   - Decode scratch aliases batched scratch; GPU-only buffers use `MTLResourceStorageModePrivate`; prefill scratch (with 8 `p_slots` instead of 16) is allocated transiently in `ink_prefill` and released afterward.

**Dead ends measured:**
- 32 lanes/superblock + `UNITS = 4` in `moe_gate_up_q4_K` regressed 59.7 → 87.4 µs (doubled Q4_K scale-unpack ALU and halved load width from `uint2` to `uint`).
- Fusing `ctrl_up` + `norm_rows` into 1 TG per controller slot regressed 9.3 → 32.1 ms across 17 tokens because 1–3 GPU cores couldn't saturate memory bandwidth for `ctrl_gain`/`ctrl_forget`; keeping `ctrl_up` multi-TG (36–108 TGs) with `packed_char4` + 192-thread `norm_rows` won cleanly.

### Phase 4: IQ2_M support (`Inkling-2-Mini-AD-IQ2_M.gguf`, 8.67 GB)

Added full decode, batched verify (`L <= 16`), MMA prefill (`exact` / `fast` / `f32`), and DSpark drafter support for the mixed-quantization **IQ2_M** GGUF:
- `token_embd.weight`: `Q4_K` (0.26 GB) → `embed_norm_q4_K`, `embed_norm_q4_K_b`
- `output.weight` (`lm_head`): `Q6_K` (0.38 GB) → `lm_head_q6_K`, `lm_head_q6_K_b_{4,8,16}` (32 lanes/superblock, `float4` loads on `+0/+64` and `+32/+96` pairs), `pf_q6_K`, and `d_q6_tc` (`16 × 64 × 32` tensor-unit DSpark head)
- `blk.0..23.ffn_gate_up_exps.weight`: `IQ2_XXS` (4.20 GB) → `moe_gate_up_iq2_xxs`, `moe_gate_up_iq2_xxs_b`, `pf_gate_up_iq2_xxs` (32 lanes/superblock, `packed_ushort4` loads, branchless `popcount` even-parity sign bit, `select` sign flip)
- `blk.*.ffn_down_exps.weight`: mixed per-layer `Q2_0` (custom GGUF type 42, 64 vals / 18 B block, 16 layers, 1.53 GB) + `IQ4_NL` (8 layers, 1.53 GB) → `moe_down_q2_0{,_b}`, `pf_down_q2_0` (16 lanes/block, 2 rows/SG, 9 exact iterations) and `moe_down_iq4_nl{,_b}`, `pf_down_iq4_nl` (4 lanes/block, 2 rows/SG).

**Measured (M5 Max, `Inkling-2-Mini-AD-IQ2_M.gguf` vs `Q4_K`):**

| workload | Q4_K (15.0 GB) | IQ2_M (8.67 GB) | gain |
|---|---|---|---|
| decode, short context (1–32) | 11.89 ms wall / 11.52 ms GPU (84.1 / 86.8 tok/s) | **10.54 ms wall / 10.11 ms GPU (94.9 / 98.9 tok/s)** | **+13–14%** |
| decode, 4K context (4001–4032) | 14.17 ms wall / 13.74 ms GPU (70.6 / 72.8 tok/s) | **12.68 ms wall / 12.26 ms GPU (78.9 / 81.6 tok/s)** | **+12%** |
| batched forward, L = 8 | 38.06 ms/pass | **35.91 ms/pass (222.8 tok/s GPU)** | +6% |
| `moe_gate_up` (cold) | 54.2–56.3 µs (`Q4_K`) | **37.6 µs (`IQ2_XXS`, 291 GB/s)** | **+32%** |
| `moe_down` (cold) | 31.3 µs (`Q5_0`) | **24.4–25.8 µs (`Q2_0`), 31.1 µs (`IQ4_NL`)** | **+22% (`Q2_0`)** |
| `lm_head` batched L = 1 / L = 4 | 975–1,068 µs (`Q8_0` L=4) | **677 µs (561 GB/s) / 1,059 µs (`Q6_K`)** | **peak BW** |
| prefill 1K / 4K (`INK_PF=exact`) | 1,096 / 981 tok/s | **1,085 / 952 tok/s** | parity |
| prefill 1K / 4K (`INK_PF=fast`) | 2,030 / 1,859 tok/s | **2,072 / 1,714 tok/s** | parity |
| DSpark generate (Fibonacci, 64 new) | — | **110.3 tok/s GPU** (2.91 tok/pass, vs 87.8 plain) | +26% |

**Verification:**
- `ink eval` vs `atomic-engine` (`llama-server -fa off -ctk f32 -ctv f32`) on both validation prompts: **32/32 argmax agreement**, max top-5 `|Δlogprob| = 0.00021` (text) and `0.00005` (code).
- `ink eval` decode vs `--batch 8`: **bitwise identical** (`cmp` 0 bytes diff).
- `ink eval` decode vs `--prefill` (`INK_PF=exact`): max abs logit diff `4.2e-5`.
- `ink generate` plain vs `--spec 7 --dspark`: **identical 64 tokens**.
- Q4_K regression check: decode == batch-8 bitwise identical, `swift test` passed.

**IQ2_M dead ends measured:**
- Constant-memory `ksign4[16]` lookup table for `IQ2_XXS` sign application regressed `moe_gate_up_iq2_xxs` 37.6 → 44.3 µs (divergent lane indices serialize constant-memory lookups; `select(g0, -g0, ...)` is pure register ALU).
- Increasing `moe_down_q2_0` from 2 rows/SG (`H / 8 = 288` TGs) to 4 rows/SG (`H / 16 = 144` TGs) regressed 24.4 → 28.0 µs (too few TGs per core to hide cold DRAM latency).
- Switching `lm_head_q6_K_b` from 4 SGs × `R = 2..4` rows to 8 SGs × 1 row regressed L = 1/4/8 because it doubled `x` loads per SG; instead, switching `Q6_K` from 2-element `float2` loads to 4-element `float4` loads (`+0/+64` and `+32/+96` quarter pairs with pre-multiplied `d * scale`) cut `lm_head_q6_K_b` L = 1 to **677 µs (561 GB/s)** and lifted short decode from 94.8 → **98.9 tok/s GPU**.

### Phase 5: Q8 KV-cache quantization & 3-SG cooperative decode attention

Replaced the compile-time FP32 `kv_t` with runtime-selectable `INK_KV=q8` (default), `f16`, or `f32` across all decode, batched, and prefill KV kernels (`qkv_post`, `attn_split`, `qkv_post_b`, `attn_split_b`, `pf_qkv_post`, `pf_attn`, `pf_attn2`):
- **Contiguous interleaved per-32-dim Q8 layout (`struct kv_q8_head { half s[4]; int8_t q[128]; }`, 136 B / head-slot, 8-byte aligned):** matches `Q8_0` granularity (4 scales per 128-dim head, computed via 3-step `simd_shuffle_xor` max), stored contiguously in a single stream (eliminating two-buffer page scatter), cutting KV RAM and traffic **3.76×** vs FP32.
- **3-SG cooperative `attn_split` (`96` threads/TG = 1 SG per GQA query head) + `ATT_CHUNK_GLOBAL = 128`:** cooperatively loads each 8-key K/V block into 4 KB TG memory across all 3 GQA query heads (3× occupancy and 3× MLP, removing the 3.2 SGs/core latency bottleneck on the 40 sliding visits) and halves global `attn_combine` chunk count and `att_scratch` size while keeping decode == batch-8 bitwise identical.

**KV-cache RAM (40 sliding visits × 1,536 ring + 8 global visits × `(max_ctx + 512)`):**

| `max_ctx` | `INK_KV=f32` | `INK_KV=f16` | `INK_KV=q8` (default) | savings |
|---|---|---|---|---|
| 4K (4,096) | 805 MB | 403 MB | **214 MB** | **−591 MB (3.76×)** |
| 16K (16,384) | 1,611 MB | 805 MB | **428 MB** | **−1.18 GB (3.76×)** |
| 32K (32,768) | 2,684 MB | 1,342 MB | **713 MB** | **−1.97 GB (3.76×)** |

**Measured (M5 Max, `Inkling-2-Mini-AD-IQ2_M.gguf`):**

| context | `INK_KV=f32` (1-SG before) | `INK_KV=f32` (3-SG) | `INK_KV=f16` (3-SG) | `INK_KV=q8` (3-SG, default) |
|---|---|---|---|---|
| short (1–32) | 10.11 ms GPU (98.9 tok/s) | **9.84 ms GPU (101.7 tok/s)** | **9.83 ms GPU (101.7 tok/s)** | **9.94 ms GPU (100.6 tok/s)** |
| 4K (4001–4032) | 12.26 ms GPU (81.6 tok/s) | **11.92 ms GPU (83.9 tok/s)** | 12.20 ms GPU (81.9 tok/s) | **12.43 ms GPU (80.5 tok/s)** |
| 16K (16001–16032) | 15.88 ms GPU (63.0 tok/s) | 14.86 ms GPU (67.3 tok/s) | 12.89 ms GPU (77.6 tok/s) | **12.67 ms GPU (78.9 tok/s, +25%)** |
| 4K batched-8 | 47.81 ms/pass | 48.38 ms/pass | **47.59 ms/pass** | **47.63 ms/pass (168 tok/s)** |

- Notice Q8 decode slows by only **0.24 ms** going from 4K (**12.43 ms**) to 16K (**12.67 ms**), while cutting 16K KV RAM by **1.18 GB**.
- **Verification:**
  - `decode == batch-8` **bitwise identical** (`cmp` 0 bytes diff) for all three formats (`f32`, `f16`, `q8`).
  - `q8` vs `f32` on both validation prompts (text + Fibonacci code, 32 tokens each): **64/64 teacher-forced argmax agreement** and **64/64 exact free-running greedy token match** (median top-5 `|Δlogprob| = 0.084` text, `0.247` code).
  - `q8` + DSpark (`--spec 7`) vs plain greedy: **identical 64 tokens** (**110.9 tok/s GPU**, 3.05 tok/pass).
  - `pf_attn2_q8` keeps identical 18.0% prefill share vs 18.1% for `f32`.
- **Dead end measured:** storing Q8 scales in a separate tail array (`buf + 8 * kv_stride * 128`) added a second scattered DRAM stream megabytes away from `int8_t q[128]`, making `q8` 0.3–0.6 ms slower than `f16` at 4K–16K; interleaving `{ half s[4]; int8_t q[128]; }` (136 B contiguous) + 3-SG `attn_split` flipped `q8` ahead of both `f32` and `f16` at 16K (**12.67 ms** vs **12.89 ms** `f16` vs **14.86 ms** `f32`).

### Phase 6: Selective core-loop pinning, `MTLIOCommandBuffer` SSD streaming & decayed-LFU expert cache

Exploits Inkling 2 Mini's 3-pass core loop asymmetry (`blk.6..17` = 36/48 visits = **75% of all MoE compute**, **50% of expert weights**) to run **IQ2_M** (8.67 GB) and **Q4_K** (15.0 GB) strictly within a user-specified RAM budget (`INK_RAM_MB=<MiB>` or `INK_CACHE_MB=<MiB>`, default remains zero-copy full `mmap` when unset):
- **Selective pinning & compact resident buffer:** pins all dense weights (1.39 GB IQ2_M) → all 12 core-loop layers `blk.6..17` (3.54 GB IQ2_M) → smaller outer `Q2_0` prelude/coda layers if RAM budget permits after reserving at least `1.5 GiB` for the expert cache. Copies only dense + pinned tensors via `pread` with `F_NOCACHE` into a compact `MTLBuffer`, then immediately `munmap`s and closes the GGUF fd so file-backed mappings don't inflate RSS.
- **Direct SSD → GPU private cache via `MTLIOCommandBuffer`:** allocates a `MTLResourceStorageModePrivate` slot cache (`slot_stride = align_up(dn_off + dn_max, 4096)`, ≥ 128 slots so 512-token prefill holds any layer's full 128 experts simultaneously). All 15 MoE kernels (decode, batched verify, and prefill across `Q4_K`, `IQ2_XXS`, `Q5_0`, `Q2_0`, `IQ4_NL`) accept an optional `slot_map[128]` indirection (`use_map ? slot_map[eid] : eid`). On streamed layers, the GPU runs `route_group_b` to emit exact `top-k` expert IDs, `ensure_experts()` batches all misses into a single high-priority concurrent `MTLIOCommandBuffer` signaling a `MTLSharedEvent`, and the compute CB waits on that event (`[cb encodeWaitForEvent:]`) before executing `moe_gate_up` + `moe_down` directly out of `cache_buf`.
- **Scan-resistant decayed-LFU eviction (`INK_CACHE_POLICY=lru` to A/B):** tracks exact per-expert frequency across all `24 × 128 = 3,072` experts (6 KB, halved every 4,096 layer visits for topic adaptation) with a `pin_gen` guard preventing eviction of in-flight experts for the active layer. Evicts minimum `(exp_freq, lru)` instead of pure LRU, eliminating cyclic scan thrashing when batched DSpark passes touch more experts than fit in small caches (6.5× higher hit rate on `512 MB` cache, −18% to −33% SSD I/O on tight budgets).
- **Optional 16 KB-aligned `.inkx` sidecar (`ink pack MODEL.gguf [--out PATH]`):** repacks each expert's `(gate_up, down)` pair into a single 16 KB-aligned contiguous blob (`"INKX0001"`, auto-detected at `MODEL.gguf.inkx` or via `INK_SIDECAR`, disabled via `INK_NO_SIDECAR=1`).
- **Real RAM reporting (`ink_memory_report`):** reports macOS `task_vm_info.phys_footprint`, pinned/cache breakdown, cache hit rate, and SSD MB read in `info`, `bench`, and `generate`.

**Measured on M5 Max (`Inkling-2-Mini-AD-IQ2_M.gguf`, 8.67 GB, `INK_KV=q8` default):**

| config | `phys_footprint` | pinned layers | decode 0-ctx (wall) | decode 4K-ctx (wall) | Fib 128 greedy (wall / hits) | Fib 128 DSpark (wall / hits) | Colors 128 DSpark (wall / hits) |
|---|---|---|---|---|---|---|---|
| Resident (`mmap`) | 0.44–0.63 GiB\* | 24/24 | 10.73 ms (**93.2 tok/s**) | 12.89 ms (**77.6 tok/s**) | 1.58s (**81.0 tok/s**) | 1.21s (**105.8 tok/s**) | 1.00s (**128.0 tok/s**) |
| `INK_RAM_MB=8192` | **8.0–8.5 GiB** | 18/24 (+1.63 GB) | 12.79 ms (**78.2 tok/s**) | 13.37–13.90 ms (**72.0–74.8 tok/s**) | 1.83s (**69.9 tok/s**, 91.1%) | 1.40s (**91.4 tok/s**, 89.5%\*\*) | 1.18s (**108.5 tok/s**, 89.3%) |
| `INK_RAM_MB=7168` | **7.0–7.5 GiB** | 14/24 (+1.64 GB) | 14.66 ms (**68.2 tok/s**) | — | 2.11s (**60.7 tok/s**, 84.3%) | 1.55s (**82.6 tok/s**, 79.5%) | 1.28s (**100.0 tok/s**, 89.1%) |
| `INK_RAM_MB=6144` | **6.0–6.5 GiB** | 12/24 (+1.11 GB) | 16.81 ms (**59.5 tok/s**) | 17.85 ms (**56.0 tok/s**) | 2.39s (**53.6 tok/s**, 67.9%) | 1.68s (**76.2 tok/s**, 56.3%) | 1.48s (**86.5 tok/s**, 62.6%) |
| `INK_CACHE_MB=512` | **5.5–6.0 GiB** | 12/24 (+0.54 GB) | 18.58 ms (**53.8 tok/s**) | — | 2.58s (**49.6 tok/s**, 47.5%) | 1.90s (**67.4 tok/s**, 29.4%) | 1.69s (**75.7 tok/s**, 28.6%) |

\*Resident `mmap` maps clean file pages (which macOS `phys_footprint` excludes; true working set is ~8.7 GB), whereas streamed mode's pinned `MTLBuffer` + private `cache_buf` are counted in full by `phys_footprint`.
\*\*Cold NVMe SSD first run immediately after `F_NOCACHE` `ink pack` (`6.8 GB` packed in `0.83s`): `RAM_8192` Fib 128 DSpark ran in **1.40s (91.4 tok/s wall, 1,611 MB SSD read)**; `RAM_6144` (`6.10–6.49 GiB`) ran in **2.57s (49.8 tok/s wall)** greedy and **1.73s (74.0 tok/s wall)** DSpark.

**Q4_K (15.0 GB) under 8–10 GiB RAM (`bench n=64`, short ctx):**
- `INK_RAM_MB=10240` (`10.11 GiB`, 12/24 core layers pinned + 1.21 GB cache): **22.06 ms/tok wall (45.3 tok/s)**, 57.5% hits (vs 43.7 tok/s / 49.4% LRU).
- `INK_RAM_MB=8192` (`8.11 GiB`, 9/24 layers pinned + 0.91 GB cache): **27.51 ms/tok wall (36.3 tok/s)**, 63.4% hits (vs 33.1 tok/s / 52.0% LRU).

**Cache policy & sidecar findings:**
- **Decayed-LFU vs pure LRU:** strictly dominates across every tested budget and workload — `CACHE_512` DSpark hit rate **4.5% → 29.4%** (−26% SSD bytes), `RAM_6144` DSpark **37.8% → 56.3%** (−33% SSD bytes), `RAM_7168` DSpark **75.0% → 79.5%** (−18%), `Q4_K RAM_8192` **52.0% → 63.4%** (+10% wall tok/s, −24% SSD bytes).
- **Raw GGUF vs `.inkx` sidecar:** `MTLIOCommandQueueTypeConcurrent` issues `gate_up` (~1.37 MB) and `down` (~1.1–1.5 MB) reads concurrently on Apple NVMe SSD with near-parity against `.inkx` (`13.90 ms` GGUF vs `13.37 ms` `.inkx` at 4K `RAM_8192`; `16.81 ms` vs `17.58 ms` at 0-ctx `RAM_6144`). Streaming directly from the GGUF requires **zero extra disk space**, while `ink pack` remains optional for single-command 16 KB-aligned I/O.

**Verification:**
- Resident vs streamed (`INK_RAM_MB=6144`, `INK_CACHE_MB=512`, and `.inkx` sidecar) `ink eval` decode, `--batch 8`, and `--prefill`: **bitwise identical** (`cmp` 0 bytes diff) on IQ2_M and Q4_K (`INK_RAM_MB=8192`).
- Streamed (`INK_RAM_MB=6144`) `--spec 7 --dspark` vs resident plain greedy: **identical 64/64 and 128/128 output tokens**.
- `swift test` passed.

### Phase 7: Command-buffer pipelining & deferred GPU-side conv rollback

Eliminated CPU↔GPU submission bubbles and speculative-decoding rollback stalls across decode, batched verify, prefill, and DSpark:
- **Contiguous `Private` conv buffers + deferred GPU-side `conv_rollback` / `conv_zero`:** replaced the 48 separate `Shared` `conv_state` buffers (3.83 MB) and 48 separate `Shared` `hist` buffers (24.3 MB) with two single 256-byte-aligned `MTLResourceStorageModePrivate` buffers (`conv_buf`, `hist_buf`). `ink_rollback(s, keep)` no longer performs 192 CPU `memcpy`s — it simply rewinds `s->pos` and records `pending_rb_keep`, which the next pass flushes in **17.5 µs** on GPU via a single 48-TG `float4` `conv_rollback` dispatch (and `conv_zero` on new/reset sessions in **20 µs**) inside its existing compute encoder.
- **Unretained command buffers (`commandBufferWithUnretainedReferences`, `INK_RETAINED_CB=1` to toggle):** avoids ~3,000 ObjC retain/release pairs per token across `ink_decode`, `ink_forward`, `prefill_pass`, and `ink_draft` (all model/session/drafter buffers remain strongly owned for the full synchronous call).
- **Early-kickoff CB pipelining (`INK_CB_SPLIT=<K>`, default `4`, `0` disables):** commits the first `K = 4` visits of each un-flushed pinned run asynchronously (`[cb commit]` without waiting), overlapping CPU encoding of the remaining 44 visits (or 32 pinned core-loop visits in streamed mode) behind GPU execution of the first 4 visits; only waits on the final CB and sums GPU timestamps across all in-flight CBs.
- **Zero-allocation dispatch encoding:** replaced per-dispatch `NSString` `stringByAppendingString:` in `k_kv` (96 ObjC allocs/tok) with static string literals, and `std::vector` parameters in `mvs` / `mvsb` (96 heap allocs/tok) with `std::initializer_list`.

**Measured on M5 Max (`Inkling-2-Mini-AD-IQ2_M.gguf`, `INK_KV=q8`):**

| workload | before Phase 7 (wall / GPU / gap) | after Phase 7 (wall / GPU / gap) | gap reduction |
|---|---|---|---|
| decode 0-ctx (`bench n=64`) | 10.63 / 10.20 ms (0.43 ms gap, 94.0 tok/s) | **10.39–10.43 / 10.16–10.19 ms (0.23 ms gap, 95.9–96.3 tok/s)** | **−44%** |
| decode 4K-ctx (`bench n=64`) | 11.99 / 11.56 ms (0.43 ms gap, 83.4 tok/s) | **11.87 / 11.64 ms (0.23 ms gap, 84.3 tok/s)** | **−47%** |
| batched-8 (`bench n=64`) | 4.72 / 4.65 ms/tok (0.56 ms/pass gap) | **4.68 / 4.64 ms/tok (0.32 ms/pass gap, 213.6 tok/s)** | **−43%** |
| Fib 128 greedy (resident) | 1.58s wall (107 ms gap) | **1.54s wall (72 ms gap)** | **−33%** |
| Fib 128 DSpark (resident) | 2.24 ms/pass gap | **1.71 ms/pass gap** (`conv_rollback` 17.5 µs GPU) | **−24%** |
| `INK_RAM_MB=8192` decode 0-ctx | 13.02 ms wall (76.8 tok/s) | **12.84 ms wall (77.9 tok/s, 8.07 GiB)** | −0.18 ms/tok |
| `INK_RAM_MB=6144` decode 0-ctx | 16.81 ms wall (59.5 tok/s) | **16.66 ms wall (60.0 tok/s, 6.07 GiB)** | −0.15 ms/tok |

- **Ablation (`bench n=64` 0-ctx):** `RETAINED+SPLIT0` `11.04 ms` → `UNRET+SPLIT0` `10.65 ms` → `UNRET+SPLIT2` `10.46 ms` → **`UNRET+SPLIT4` `10.39 ms`** (`SPLIT8` `10.40 ms`).
- **Verification:**
  - `ink eval` decode == `--batch 8` == streamed (`INK_RAM_MB=6144`) == streamed `--prefill`: **bitwise identical** (`cmp` 0 bytes diff).
  - GPU `conv_rollback` exactness on 128-token generation: plain greedy == `--spec 6` prompt-lookup == `--spec 7 --dspark` resident == `--spec 7 --dspark` streamed (`INK_RAM_MB=6144`) across both Fibonacci and Colors (**128/128 exact tokens**).
  - `INK_PROFILE=1` verified (`conv_rollback` 17.5 µs, `conv_zero` 20 µs); `swift test` passed.

### Phase 8: Long-context attention, low-RAM KV (`q4` + dynamic growth + DSpark Q8), and prefix caching

1. **Dynamic global KV growth & 4-SG `attn_combine` (`ATT_CHUNK_GLOBAL = 256`):**
   - `ink_session_new(m, max_ctx)` now allocates global KV starting at `min(max_ctx, 4096)` slots and grows geometrically via GPU blit only as `pos` advances (`ensure_kv_cap`). `b_att` also grows dynamically with `(L, chunks)` rather than allocating 1.66 GB upfront for 1M context. Opening a `--ctx 1048576` session starts at **0.42 GiB** `phys_footprint`.
   - `attn_combine` / `attn_combine_b` switched from 1 SG (32 threads) to 4 SGs (128 threads) reducing chunks in parallel with deterministic merge order (preserving decode == batch bitwise identity), cutting 32K `attn_combine` from 1.50 ms/tok to < 0.6 ms/tok and lifting 32K Q8 decode from **67.9 → 76.9 tok/s GPU**.
2. **DSpark Q8 KV cache & `INK_KV=q4`:**
   - Quantized DSpark's `d_K`/`d_V` (`d_kctx_post`, `d_qk_post`, `d_attn_split`) from FP32 to per-32-dim `kv_q8_head` (136 B / head-slot, `Private` storage), cutting drafter KV memory **3.76×** (**8 KB/tok → 2.1 KB/tok**, saving ~6.3 GB at 1M) while maintaining **53/53** accepted drafts (**179 tok/s GPU**) and exact greedy output.
   - Added `INK_KV=q4` (`struct kv_q4_head { half s[4]; half mn[4]; uchar q[64]; }`, 80 B / head-slot, asymmetric per-32-dim, 16-byte aligned = **10 KB/tok** global, **1.7× smaller than Q8** / **6.4× smaller than F32**). Matched FP32 **64/64 free-running greedy tokens** (**83/84** teacher-forced argmax, median top-1 `|Δlogprob| = 0.011`), bitwise identical decode == batch-8, and **63.7 tok/s GPU** at 64K in **0.92 GiB** session RAM (**6.59 GiB** total `phys_footprint` with `INK_RAM_MB=6144` SSD streaming).
3. **Long-context `pf_attn2` optimization:**
   - Parallelized softmax across all 4 SGs (eliminating the single-SG `sg == 0` bottleneck), overlapped global `V` loads with score reads, added a branchless interior fast path when `d >= 1024` (skipping causal mask & `rel_bias` reads on >94% of tiles at 32K and >99.6% at 256K), switched to native `exp2`, and doubled `pf_attn2_fast` tile height to **64×32** (`32.0 KB` exact TG memory, direct register epilogue, `kv_load_h4` direct half4 dequant).
   - **Measured:** 1K prefill **1,096 → 1,192 tok/s exact** (`max |Δlogit| = 6.3e-5`, 80/80 argmax) and **2,057 → 2,174 tok/s fast**; 32K `pf_attn2_fast_q8` **11.96 s → 8.37 s (−30%)**, total 32K fill **30.7 s → 23.9 s**; 64K Q4 fill **64.2 s**.
4. **Prefix / KV cache (in-memory checkpointing & persistent `.inkkv`):**
   - `ink_session_checkpoint` / `ink_session_restore`: saves only `conv_buf` (3.66 MiB) + sliding-window rings + DSpark sliding rings (~95 MB Q8 / ~50 MB Q4 regardless of context length), sharing append-only global KV with exact `tok_hist` prefix verification (**5.1 ms save / 0.84 ms restore**, bitwise-identical logits, divergent checkpoints cleanly rejected).
   - `ink_session_save` / `ink_session_load` / `ink_cache_inspect` (and `--save-cache` / `--load-cache` in `ink` CLI, plus prefix-aware `ink_generate`): saves with `F_NOCACHE` via a single 16 MiB staging buffer + atomic rename; loads directly into GPU `Private` buffers in 32 MiB `MTLIOCommandBuffer` batches (~7–8 GB/s NVMe, ~40 MiB transient overhead). Restores 32K Q8 (`709 MB`) in **88 ms**, 32K Q4 (`419 MB`) in **57 ms**, and 64K Q4 (`755 MB`) in **42–99 ms** (verified 8/8 exact across `q8`/`q4`, with/without DSpark, short & wrapped rings).
- **Dead end measured:** Geometric split-K chunking (`32` chunks per power-of-two band) cut 1M `b_att` to 53 MB, but regressed 32K decode from 14.73 → 16.73 ms because the 4 oversized 1024-key tail chunks (`32` TGs on 40 cores) caused load imbalance; uniform `ATT_CHUNK_GLOBAL = 256` + dynamic `(L, chunks)` `b_att` + 4-SG `attn_combine` won cleanly (**13.00 ms GPU / 76.9 tok/s** at 32K).

### Phase 9: Async SSD prefill prefetch, dual-buffer long-context decode, and `64×64` 8-SG fast prefill

1. **1-layer-ahead hardware-synchronized NVMe prefill prefetch (`INK_SYNC_PREFILL=1` to toggle):**
   - Added `m->gpu_ev` (`MTLSharedEvent`), `CacheSlot::gpu_done`, and `ensure_experts(..., keep_pin1, keep_pin2, &out_pin_gen, &out_iocb)`.
   - In `prefill_pass` when `m->streaming && L >= 64 && m->cache_slots >= 256`, prefetches the next streamed layer (`all_128`) concurrently while the GPU executes the current layer's dense/attention/MoE work, signaling `m->gpu_ev` after each streamed layer's MoE so evicted slots synchronize in hardware without CPU stalls.
   - Waits on `[cur_ps.iocb waitUntilCompleted]` and releases it before issuing the following layer's prefetch, capping `MTLIOCommandQueue` internal staging memory to 1 layer (~250 MiB) — keeping `phys_footprint` flat at **6.61 GiB** (vs 6.59 GiB sync; depth-2 spiked to 12.13 GiB) while cutting 8K fast fill + 32 decode under `INK_RAM_MB=6144` from **6.72 s → 5.80 s** (vs **5.55 s** resident — recovering **79%** of SSD streaming prefill overhead) and 32K Q4 fill + decode to **26.33 s** at **6.74 GiB** `phys_footprint`.
   - Verified 128-token prefill resident == `INK_RAM_MB=6144` async **bitwise identical**.
2. **Long-context decode attention (`attn_split` & `attn_split_b`):**
   - Split the shared TG staging tile into separate `k_buf[8][32]` and `v_buf[8][32]` buffers, halving threadgroup barriers from **4 → 2** per 8 keys and issuing global K and V DRAM loads concurrently.
   - Added a branchless interior-chunk fast path (`p.slot_mod == 0 && ck_hi <= p.pos + 1 && p.pos + 1 - ck_hi >= 1024`) skipping causal bounds and `rel_bias` reads on interior global chunks, and switched softmax to native `exp2((x) * LOG2E)` across `attn_split`, `attn_combine`, `attn_split_b`, and `attn_combine_b`.
   - Verified `decode == batch-8` **bitwise identical** across `f32`, `q8`, and `q4`. Lifted **4K Q8 decode** `88 → 90.4 tok/s wall` (`92.5 GPU`), **16K Q8 decode** `71 → 81.2 tok/s wall` (`82.9 GPU`), **32K Q4 decode** `75 → 78.2 tok/s wall` (`79.7 GPU`), **64K Q8 decode** `56 → 74.1 tok/s wall` (`75.4 GPU`, **+32%**), and **64K Q4 decode** `63 → 65.6 tok/s wall` (`66.6 GPU`).
3. **`64×64` 8-SG (256-thread) Metal 4 `pf_attn2_fast_t`:** (since replaced by `pf_attn_fast_t`, see "Attention in prompts" in [NEO_FULL_MODEL.md](NEO_FULL_MODEL.md))
   - Stages each head's `64×128` `Qh` slice in L1-cached `device half` (`s->p_qh`, ≤ 3 MB transient scratch released after prefill), freeing the entire **32,768 B** threadgroup budget for `64×128` `KVt` (16 KB) + `64×64` `St` (16 KB, aliased as `Ph` 8 KB + `fac` 0.25 KB).
   - Runs `matmul2d<64×64×128, execution_simdgroups<8>>`, 8-SG parallel softmax (4 threads/row × 16 keys), overlapped V loads, branchless interior path (`d >= 1024`), and direct register epilogue.
   - Verified 80/80 argmax agreement against decode; lifted **1K fast prefill** to **2,296 tok/s GPU** (`446.1 ms` GPU, `0.54 s` wall), **16K fast fill** to **9.12 s** (`1,796 tok/s` wall, **+33%**), cut 32K `pf_attn2_fast_q8` from **8.37 s → 5.81 s** (**2.06×** faster than Phase 7's 11.96 s; total 32K Q8 fill **23.9 s → 20.9 s**), and cut 64K fast fill to **54.4 s (`q8`) / 56.2 s (`q4`)** (down from 78 s original / 64.2 s Phase 8).
4. **`lm_head_q6_K` 4-row pre-issued loads:**
   - Pre-issues `d`, `ql`, `qh`, and `scales` loads for all 4 rows before unpacking/dotting (`decode 0-ctx`: **100.1 tok/s wall / 102.7 tok/s GPU**).
5. **Dead ends measured and reverted:**
   - `threadgroup uint2 tg_grid[256]` LUT staging in `IQ2_XXS`: regressed 1K prefill `859 → 1,404 ms` (`exact`) and `471 → 651 ms` (`fast`), flat on decode (`38.1` vs `37.6 µs`); M5's hardware constant cache beats TG LUT reads.
   - `simd_shuffle(lv, nibble)` in `IQ4_NL`: regressed `moe_down_iq4_nl` from `31.1 → 76.8 µs`.
   - `lm_head_q6_K_b` with `R = 1` instead of `R = 2`: doubled `x` loads and regressed `L=8` (`2,511 → 2,896 µs`) and `L=16` (`7,177 → 7,570 µs`).
   - Folding `pf_conv_save` into `pf_qkv_post` / `pf_conv_post`: unsafe without cross-TG synchronization because `t = 0..2` threadgroups read `state[0..2]` concurrently with `t = L-1` (and profiled time is predominantly preceding-kernel tail billing).

### Phase 10: Spill-free batched verify kernels & scale-invariant DSpark calibration

1. **Batched verify kernel de-spilling (`mvs_b_t`, `lm_head_q6_K_b_t`, and all 5 grouped MoE `*_b` kernels):**
   - Previously, dynamic runtime loop bounds (`t < L`, `i < m`) indexed into `acc[...]` inside the inner K-loops, forcing thread-local accumulator spills; and ~60% of active experts at `L = 4..8` have `n == 1` yet still executed the 4-token tiled path.
   - Added dedicated scalar `n == 1` fast paths to `moe_gate_up_iq2_xxs_b`, `moe_down_q2_0_b`, `moe_down_iq4_nl_b`, `moe_gate_up_b` (`Q4_K`), and `moe_down_b` (`Q5_0`), unrolled the 4-token inner loops with compile-time constant indices (`#pragma unroll`), and pre-issued `lm_head_q6_K_b_t` block loads across rows.
   - **Measured on M5 Max (bitwise identical `decode == batch-8` across `IQ2_M` `f32`/`q8`/`q4` and `Q4_K` `q8`):**
     - `moe_gate_up_iq2_xxs_b`: **16.1 → 11.1 ms/pass (−31%)**; `moe_down_q2_0_b`: **5.59 → 3.99 ms/pass (−29%)**; `moe_down_iq4_nl_b`: **2.06 → 1.78 ms/pass (−14%)**.
     - `IQ2_M` batch-8: **35.93 → 30.15–30.71 ms/pass** (**220.6 → 257.6–262.4 tok/s wall / 260.5–265.3 GPU, +17–19%**); batch-4: **21.28 → 18.13–18.53 ms/pass** (**185.3 → 212.5–217.0 tok/s wall, +15–17%**).
     - `IQ2_M` batch-8 (`INK_RAM_MB=6144`): **145.6 → 159.4 tok/s wall** (`258.8 tok/s GPU`, `6.23 GiB` `phys_footprint`).
     - `Q4_K` batch-8: **205 → 218.1–222.2 tok/s wall** (`35.66–36.33 ms/pass GPU`).
2. **Scale-invariant DSpark verify-cost calibration (`ink_generate`):**
   - Removed the hardcoded M5 Max `dec_ms_ema = 12.5` (which poisoned `extra[]` on slower chips like base M4 where `decode ≈ 38 ms` and `batch-8 ≈ 150 ms`, throttling drafts even at 100% acceptance).
   - Switched to wall-clock self-calibration (`have_dec_ms` gated, `obs` clamped to `[0.05, 4.0]`), updated scale-invariant initial `extra[1..8]` for the faster Phase 10 verify kernels, and replaced `gain - extra` (`cum^4`) with exact expected throughput maximization `(1 + sum(cum)) / (1 + extra[1 + k])`.
   - **Measured on M5 Max (128 new tokens, `IQ2_M`, 128/128 exact greedy match):**
     - **Code:** `96.7 → 156.0 tok/s GPU` (`1.51 s → 0.98 s` wall, `4.41 tok/pass`, `99/144` accepted; `1.52 s` wall at `6.3 GiB` under `INK_RAM_MB=6144`).
     - **Prose:** `96.9 → 115.1 tok/s GPU` (`1.49 s → 1.27 s` wall, `2.67 tok/pass`, `80/156` accepted; `1.88 s` wall under `INK_RAM_MB=6144` vs `2.06 s` before).
     - **JSON:** `96.0 → 199.0 tok/s GPU` (`1.54 s → 0.84 s` wall, `6.40 tok/pass`, `108/127` accepted; `1.33 s` wall under `INK_RAM_MB=6144` — faster than plain resident).
3. **Dead ends measured and reverted:**
   - Hoisting 4-token `x` vectors (`xl0[4]..xh1[4]`, 72 floats) out of `r = 0..3` in `moe_gate_up_b` (`Q4_K`) regressed batch-8 from `35.7 → 50.9 ms/pass` due to register pressure; L1 cache reads won on both `Q4_K` and `IQ2_XXS`.
   - `R = 4` (`16 rows/TG`) in `mvs_b_8` regressed `62.3 → 64.3 ms` over 8 passes due to `acc[4][8]` register pressure (`R = 2` kept).
   - Pre-routing before attention in `ink_decode` was rejected by latency math: adding 12 extra CPU↔GPU syncs (~1.8 ms) to overlap only 3 global-attention layers (the other 9 streamed layers are 1K sliding-window ~0.08 ms each) is a net loss.

### Phase 11: Multi-session continuous batching (`ink_decode_batch`), cross-slot GPU cloning, and `ink-server --slots`

1. **Multi-session batched decode (`ink_decode_batch` + `conv_post_1` + `MTLDispatchTypeConcurrent`):**
   - Added `ink_decode_batch(ink_session **sessions, const int32_t *tokens, int n, ...)` (1–16 independent sessions at arbitrary context positions) and `ink_argmax(const ink_session *s)`.
   - Heavy weight-reading GEMMs (`embed_norm_*_b`, `mixk_b`, `ctrl_*_b`, `mvs_b`, `mv_f32_b`, `route_group_b`, `moe_gate_up_*_b`, `moe_down_*_b`, `lm_head_*_b`) run batched across all `n` sessions in a single GPU pass, amortizing model weight reads across concurrent requests.
   - Per-session stateful kernels (`qkv_post`, `attn_split`, `attn_combine`, `conv_post_1`, `moe_combine_b` with `L=1`, and optional `dspark_tap`) run inside a `MTLDispatchTypeConcurrent` compute encoder with `auto_barrier` disabled across the independent `t = 0..n-1` loops and a single `MTLBarrierScopeBuffers` barrier per stage — eliminating ~1,680 serialized Metal buffer-hazard barriers per 8-way step (+20% live `N=8` throughput) while keeping outputs **100% bitwise identical** (`memcmp == 0` on all 200,058 logits and DSpark drafts) to individual `ink_decode` calls.
2. **Cross-session GPU checkpoint cloning (`ink_session_restore`):**
   - Extended `ink_session_restore(dst, cp)` to accept checkpoints owned by another session (`dst != cp->owner`), blitting global `K/V[0..cp->pos)` (and DSpark `d_K/d_V` when attached) directly GPU-to-GPU in a single command buffer (**4.11 ms** plain / **4.77 ms** +DSpark, bitwise identical). Safe even while `cp->owner` is actively decoding.
3. **Continuous-batching `ink-server` scheduler (`--slots N`, default 4, max 16):**
   - Replaced the single-mutex `generate()` loop with a P-core (`QOS_CLASS_USER_INTERACTIVE`) `sched_thread` managing up to `N` concurrent slots with lazy slot allocation (slot 0 eager; slots `1..N-1` allocated only when concurrent demand requires them, preferring already-allocated idle slots so single-client workloads stay at 1 slot and trigger disk eviction normally).
   - Interleaves 512-token prefill chunks when other slots are decoding (2048 when alone; `2..16`-token short prompts/suffixes use `ink_forward` + `ink_rollback` to avoid transient prefill buffer allocations), promotes cache-hit slots immediately on step 1, uses GPU `ink_argmax` + zero-copy sampling when no bias/penalties are active, and automatically runs lossless DSpark/lookup speculative sampling when 1 slot is active while switching seamlessly to `ink_decode_batch` whenever 2+ slots are active.
   - **Measured on M5 Max (end-to-end HTTP `ink-server`, 128 new tokens/stream, 100% exact greedy match):**
     - `IQ2_M`: `N=1` `89.9` → `N=2` `131.2` → `N=4` `175.5` (`43.9/stream`) → **`N=8` `199.1 tok/s agg`** (`24.9/stream`, raw `ink_decode_batch` `233.6 tok/s`); `N=4` under `INK_RAM_MB=6144` hits **`104.2 tok/s agg`** (`26.0/stream`).
     - `Q4_K`: `N=1` `68.8` (cold) → `N=2` `100.9` → `N=4` `137.4` (`34.3/stream`) → **`N=8` `157.4 tok/s agg`** (`19.7/stream`, raw `ink_decode_batch` `198.6 tok/s`).
     - 4 simultaneous SSE coding subagents sharing a ~1K system prompt with `--dspark`: **3 cross-slot GPU clones**, automatic tail DSpark handoff, **`118.8 tok/s agg`**, 100% exact.

4. **Structured JSON grammars (`response_format` in `Sources/ink-server/grammar.{h,c}`):**
   - Added a zero-dependency byte-level CFG engine (`g_prog` + TCO pushdown stack set + 256-bit allowed-byte bitmaps + `TF_ASCII_PLAIN_STR` O(1) fast path) and JSON Schema compiler supporting `json_object` and `json_schema` (`properties`, `required`, `additionalProperties`, `items`, `prefixItems`, `minItems`/`maxItems`, `minLength`/`maxLength`, `pattern` regexes, `format`, `enum`, `const`, `anyOf`/`oneOf`, `allOf`, union `type` arrays, and recursive `$defs`/`$ref`).
   - Reasoning-aware chat gating (`GM_IDLE` → `GM_HEAD` → optional unconstrained `GM_THINK` when `reasoning_effort > 0` → constrained `GM_TEXT` → `GM_DONE`), exact top-1 GPU argmax & lazy candidate filtering in `sample_or_accept` (sub-0.2 ms overhead across the 200K vocab), and cloned-state DSpark draft pruning before `ink_forward`.
   - Verified 100% greedy exactness vs plain server, **187.1 tok/s** (`77/79` drafts accepted, `5.28 tok/pass`) on nested `json_schema` with DSpark, and 4 simultaneous mixed-schema requests batched cleanly on M5 Max.

### Phase 12: Kernel-order weight repacking (`INKX0002`), optional dense re-quantization (`--dense q8|q6|q4`), faster DSpark kernels, and Adaptive Tree DSpark

Inspired by [ComfyUI v0.45.0's LLM speedups](https://blog.comfy.org/p/doubling-llm-token-rates-in-comfyui), implemented all four complementary optimizations for Apple Silicon / Inkling 2 Mini:

1. **DSpark drafter kernel optimizations (`ink_kernels_metal.h`, `ink_engine.mm`):**
   - Upgraded `d_q8_tc` and `d_q6_tc` (`16 × 64` Metal 4 `matmul2d`) from `DK = 32` to `DK = 64` with union-aliased threadgroup staging (10 KB), halving threadgroup barriers (`d_q8_tc` `5.08 → 4.40 ms` across 4 anchors).
   - Vectorized `d_swiglu` with `float4` (`0.48 → 0.04 ms`, 12× faster).
   - Split `d_joint` into `d_joint_pre` (runs once *before* `d_q6_tc` over the 90% state/prev-independent columns `512..5119`, 256 TGs × 3 rows with unrolled scalar accumulators, `0.27 ms`) + `d_joint_step` (reads a contiguous `768 × 512` BF16 `d->joint_small` buffer, 0.78 MB, 2 iterations/lane, `0.74 ms`; total `1.48 → 1.01 ms`, −32%).
   - Quantized `markov_w2` at `ink_drafter_open` from `Q8_0` (54.4 MB) to 16-byte-aligned `Q4_0` (`w2_q4_row`, 144 B/row, 28.8 MB, saving 25 MB RAM; `INK_DSPARK_W2_Q8=1` to fall back) and moved `softcap/exp/base/b2` under `lane == 0` (`2.51 → 1.57–1.72 ms`, −31–37%).
   - Total 7-token DSpark draft time dropped from **3.72 ms → 3.26 ms GPU**.

2. **Adaptive Tree DSpark (`ink_draft_tree`, `ink_forward_tree`, `ink_rollback_tree`, `INK_NO_TREE=1` to toggle):**
   - **Single-CB multi-branch tree drafting (`d_joint_step_tree`, `d_w2_q4_tree<1>/<2>`, `d_topk_reduce`, `d_tree_expand`):** expands up to 2 frontier branches per depth (`cum_q >= 0.08`) in one command buffer with zero extra `markov_w2` weight reads, producing up to 18 candidate nodes across depths `1..D`.
   - **Target tree verification:** extended `MVSB`, `QKVB`, `ATTB`, and `MOEC` (`moe_combine_b`) with `is_tree`, packed 3-ancestor indices `anc[16]` for all 4 causal depthwise short convs, and tree `depth[16]` / `mask[16]` for attention (zero overhead when `is_tree == 0`). Generalized `conv_rollback` to arbitrary 3 history indices `hidx[3]`, added `kv_compact_visit` (compacting accepted non-spine KV slots `pos+path[k] → pos+k`), and deferred `dspark_inject` via `path[16]` indirection in `d_ctxmix` so DSpark's RoPE positions stay exact with zero extra syncs.
   - **Online-calibrated subtree selector & backoff (`ink_generate` and `ink-server`):** calibrates per-rank hit rate (`rank_hit`/`rank_pred`), selects the globally optimal connected rooted subtree of size `M = 1..8` maximizing `(1 + Σ q_i) / (1 + extra[M])`, and uses EMA `rate_ema` + `draft_ratio`-aware backoff to cut prose drafting from **347–421 ms → 57–82 ms**.

3. **Kernel-order weight repacking (`INKX0002`, `ink pack MODEL.gguf [--out PATH] [--dense q8|q6|q4]`):**
   - Repacks dense `Q8_0` attention projections (`q, k, v, rel, gate, sink, out, k_conv_proj, v_conv_proj`) and 16 KB-aligned per-expert `(gate_up + down)` blobs into lane-contiguous, 16-byte-aligned layouts (`q8_step4` 1,088 B, `iq2_unit4` 2,384 B, `q2_unit2` 656 B, `iq4nl_unit2` 1,296 B, `q4k_sb4` 576 B, `q5_unit2` 1,584 B — 0% size overhead on dense Q8, IQ4_NL, Q4_K, and Q5_0; +0.3% on IQ2_XXS).
   - Auto-detected at `MODEL.gguf.inkx` (or `INK_SIDECAR`, disabled with `INK_NO_SIDECAR=1`) via zero-copy `mmap` in resident mode, leaving the upstream `.gguf` untouched so SHA-256 verification and download resume stay intact. Wired into `./tools/download-models.sh --pack [--dense q8|q6|q4]`, exposed in the C library via `ink_pack_sidecar_ex` and `ink_model_open_ex(path, &opts)` (`dense_bits`, `auto_pack`, `sidecar`), and parallelized with `dispatch_apply` + atomic temp rename (**0.84 s** to pack `IQ2_M --dense q6`). Passing `--dense q6` / `--dense q4` (or `INK_DENSE=q6|q4`) without a matching sidecar repacks dense attention weights on the fly in RAM in **0.19–0.33 s** (`107.5` / `111.0 tok/s` wall with zero extra disk space; also supported inside `INK_RAM_MB` streaming).
   - **Optional dense attention re-quantization (`--dense q6` / `--dense q4`):** because dense `Q8_0` attention weights account for >50% of `IQ2_M` decode traffic (~1.32 GB/tok across 48 visits), `ink pack` optionally re-quantizes dense attention projections with offline iterative L2 scale/min refitting into `q6_step4` (832 B / 4×256 tile, 6.5 bpw symmetric, 1.31× smaller) or `q4_step4` (640 B / 4×256 tile, 5.0 bpw asymmetric Q4_1, 1.70× smaller).

**Measured on M5 Max (`Inkling-2-Mini-AD-IQ2_M.gguf` and `Q4_K`, `INK_KV=q8`):**

| Mode | Pack time / size | Decode 0-ctx (wall / GPU) | Decode 4K-ctx (wall / GPU) | Batch-8 GPU | 143-pos argmax & KL vs Q8 | 200-tok PROSE plain / tree-DSpark (GPU) | 200-tok CODE plain / tree-DSpark (GPU) | 200-tok JSON plain / tree-DSpark (GPU) |
|---|---|---|---|---|---|---|---|---|
| `IQ2_M` raw GGUF (baseline chain DSpark) | — | 9.89 / 9.64 ms (**101.1 / 103.8 tok/s**) | 11.10 / 10.85 ms (**90.1 / 92.1 tok/s**) | 28.85 ms (277.3 tok/s) | exact (ref) | 93.6 / 84.9 tok/s (347 ms dr) | 93.5 / 145.7 tok/s | 93.4 / 121.3 tok/s |
| `IQ2_M` `INKX2 --dense q8` (lossless) | 1.3 s / 7.5 GB | 9.49 / 9.23 ms (**105.4 / 108.4 tok/s**, +5%) | 10.70 / 10.45 ms (**93.4 / 95.7 tok/s**) | 29.22 ms (273.8 tok/s) | 100% lossless | 100.0 / **96.7 tok/s** (61 ms dr, **+14%**) | 100.7 / **145.9 tok/s** | 100.1 / **132.7 tok/s** (**+9%**) |
| `IQ2_M` `INKX2 --dense q6` (6.5 bpw) | 2.7 s / 7.3 GB | 8.94 / 8.69 ms (**111.8 / 115.1 tok/s**, +11%) | 10.12 / 9.88 ms (**98.8 / 101.3 tok/s**) | 29.04 ms (275.5 tok/s) | **92.3%** (132/143), **0.016 med** / 0.038 mean KL | 106.9 / **103.3 tok/s** (82 ms dr, **+22%**) | 106.7 / **139.9 tok/s** | 106.8 / **148.5 tok/s** (**+22%**) |
| `IQ2_M` `INKX2 --dense q4` (5.0 bpw) | 4.6 s / 7.2 GB | 8.43 / 8.18 ms (**118.7 / 122.2 tok/s**, +18%) | 9.65 / 9.42 ms (**103.6 / 106.2 tok/s**) | 29.40 ms (272.1 tok/s) | 84.6% (121/143), 0.036 med / 0.090 mean KL | 112.9 / **108.9 tok/s** (57 ms dr, **+28%**) | 112.5 / **136.0 tok/s** | 112.1 / **122.1 tok/s** |
| `Q4_K` raw GGUF → `INKX2 --dense q8` | 5.0 s / 15.0 GB | 11.35 → **11.09 ms** (**88.1 → 90.1 tok/s** wall, **92.2 GPU**) | — | 33.83 / 34.62 ms | **bitwise identical** | — | — | — |

**Verification:**
- `decode == batch-4 == batch-8`: **bitwise identical** (`cmp` 0 bytes diff) on `Q4_K` (raw and `q8`), and `IQ2_M` (`q8`, `q6`, `q4`). `Q4_K` raw vs `INKX2 q8` is bitwise identical; `IQ2_M` raw vs `INKX2 q8` differs only by 1-ULP FP32 reassociation (`max |Δlogit| = 0.013`).
- `ink generate` plain vs `--spec 7 --dspark` (Adaptive Tree DSpark): **9/9 exact 200-token matches** (`cmp` 0 diff) across PROSE, CODE, and JSON on `q8`, `q6`, and `q4`.
- `INK_RAM_MB=6144` SSD streaming verified clean when an `INKX0002` sidecar is present (`6.06 GiB` `phys_footprint`).

**Dead ends & pitfalls measured:**
- **Row-interleaved per-lane repacking:** initial `INKX0002` layout interleaved 2–4 rows per lane stride (`q01`/`q23` at 32 B stride, `iq2_unit4` `q[sb][ib32][8]`, `q4k_sb4` `qs[16][2]`), creating 16 B gaps between adjacent lanes and causing a **1.5×–4× regression** (`mvs_q8_rp` `7.1 → 29.1 µs`, `moe_gate_up_iq2_xxs_rp` `38.1 → 57.1 µs`). Making each row's per-lane loads 100% contiguous (`q[r][lane]`, `q[sb][r][ib32]`, `qs[r][idx16]`) flipped every kernel faster than raw.
- **Un-hoisted batched dequantization:** calling `q6_dot8` / `q4_dot8` inside the `t = 0..7` token loop in `mvs_b_*_rp_t` made `mvs_b_q6_rp_8` 50% slower than raw (`79.25` vs `52.95 ms`); hoisting `float4 wa[R], wb[R]` out of the `t` loop recovered **3.12 ms/pass** (`32.16 → 29.04 ms/pass`), and replacing `q6_dot8` with `q6_unpack8` in `mvs_q6_rp` restored identical FMA contraction (`decode == batch-8` bitwise identical).
- **Runtime-indexed `float ah[7]` in `d_joint_pre`:** spilled to thread-local memory (`1.34 ms`); unrolling scalar `ah0..ah6` with 256 TGs × 3 rows cut it **5×** to `0.27 ms`.

### Phase 13: macOS 27 / Metal 4.1 native command encoding & zero-spill decode control kernels

Upgraded the runtime and compute kernels to take advantage of macOS 27 (Metal 4.1, `Apple10` M5 Max) while retaining `@available(macOS 26.0, *)` / `@available(macOS 27.0, *)` runtime guards for the macOS 14 SwiftPM deployment target:

1. **MSL 4.1 (`MTLLanguageVersion4_1`) & pipeline descriptor hints (`build_pipelines`):**
   - Compiles the embedded Metal library with `MTLLanguageVersion4_1` on macOS 27+ (falling back to `MTLLanguageVersion4_0` on macOS 26), and builds every pipeline via `MTLComputePipelineDescriptor` with `threadGroupSizeIsMultipleOfThreadExecutionWidth = YES` (except the 1-thread `d_tree_expand` kernel), eliminating tail-lane predication across all decode, verify, prefill, and DSpark kernels.
2. **Metal 4 native command encoding (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ArgumentTable`, `MTLResidencySet`; `INK_NO_MTL4=1` to toggle):**
   - Eliminates per-dispatch Metal driver hazard tracking across the ~530 dispatches/token in `ink_decode`, `forward_impl` (`ink_forward` / `ink_forward_tree`), `ink_decode_batch` (multi-session `useResidencySets`), `ink_draft`, and `ink_draft_tree`.
   - Uses two reusable `MTL4CommandAllocator` / `MTL4CommandBuffer` pairs for dual-CB overlapped encoding (`kick_mtl4` at visit 12 with `barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice`), a 2 MiB `Shared` bump buffer (`s->param4`) for zero-copy inline parameter addresses via `setAddress:atIndex:`, and explicit `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:MTL4VisibilityOptionDevice` barriers.
   - Omitting blocking `[m_res4 requestResidency]` on the 9 GB mmap weight buffer keeps model open time at **0.04 s** (vs 0.62 s when calling `requestResidency`).
   - Overlaps independent dispatches barrier-free on `MTL4`: `mixk(attn)` + `mixk(msgs)` on bank visits (24 barriers/tok saved), `kv_compact_visit` across 48 visits (47 barriers saved), `dspark_tap(0..2)` with the next visit, and `embed` + `d_mask_rows` / `d_joint_pre` + `d_q6_tc` in DSpark.
   - **Isolated Metal 4 A/B (`IQ2_M` `INKX2 dense=q6`, 0-ctx, bitwise identical):** legacy `9.32 ms wall / 9.07 ms GPU` → Metal 4 **`9.11 ms wall / 8.86 ms GPU`** (**−0.21 ms/tok**); after kernel optimizations below, `8.49 ms` legacy → **`8.39 ms`** Metal 4.
3. **Zero-spill 576-thread `mixk` / `mixk_b` + `norm_rows` / `norm_rows_b`, coalesced `ctrl_up`, and mode-sized prefill TG memory:**
   - Replaced the 192-thread `mixk` / `mixk_b` (which spilled `float4 sv[10][3]` — 120 floats/thread — to thread-local memory) and `norm_rows` / `norm_rows_b` with **576-thread** (18 SIMDgroups = 1 `float4` per thread across `H = 2304`, reduced via `tg_sum18`) zero-spill kernels: cut `mixk` in `INK_PROFILE` by **−43%** (`125.96 → 71.73 ms`, `16.9% → 9.1%` share) and `norm_rows` `12.13 → 10.41 ms`.
   - Rewrote `ctrl_up` / `ctrl_up_b` to 128 threads/TG (2 SIMD lanes per row with `q8_dot32` + `simd_shuffle_xor(1)`), halving cache-line stride per SIMDgroup (`ctrl_up` `18.15 → 15.87 ms`), and fixed a pre-existing 64-vs-128 threadgroup dispatch mismatch on short prefill (`L <= 16`).
   - Sized `threadgroup float sm[tgf_for(MODE)]` in all 7 templated prefill GEMM kernels to the exact per-mode footprint (`8 KB` for `PF_FAST`, `12 KB` for `PF_EXACT`, `13.8 KB` for `PF_F32`).

**Measured on M5 Max (40-core GPU, macOS 27.2, Metal 4.1, 3-run median, `INK_KV=q8`):**

| Configuration | Open | Decode 0-ctx (wall) | Decode 0-ctx (GPU) | Decode 4K-ctx (wall / GPU) | Batch-4 / Batch-8 (GPU) |
|---|---:|---:|---:|---:|---:|
| `IQ2_M` raw GGUF (`INK_NO_SIDECAR=1`) | 0.04 s | 9.31 ms (**107.4 tok/s**) | 9.07 ms (**110.3 tok/s**) | 95.2 / 97.4 tok/s | 226.9 / 284.3 tok/s |
| `IQ2_M` on-the-fly `--dense q8` | 0.08 s | 9.23 ms (**108.4 tok/s**) | 8.95 ms (**111.7 tok/s**) | — | — |
| `IQ2_M` sidecar `INKX2 --dense q6` | 0.04 s | **8.39 ms (119.2 tok/s)** | **8.14 ms (122.9 tok/s)** | **104.2 / 107.2 tok/s** | **236.3 / 280.6 tok/s** |
| `IQ2_M` on-the-fly `--dense q4` | 0.36 s | **8.18 ms (122.2 tok/s)** | **7.94 ms (126.0 tok/s)** | — | — |
| `Q4_K` raw GGUF | 0.07 s | 10.72 ms (**93.2 tok/s**) | 10.48 ms (**95.5 tok/s**) | 80.4 / 81.9 tok/s | 188.4 / 242.5 tok/s |

- **Effective DRAM bandwidth (`IQ2_M` `INKX2 --dense q6`):** `8.14 ms` GPU for ~3.9 GB/token reaches **~479 GB/s effective DRAM bandwidth** (~88% of M5 Max's theoretical ceiling); ~72% of remaining decode GPU time is pure DRAM-bound weight reads (`mvs_q6_rp`, `moe_gate_up_iq2_xxs_rp`, `moe_down_*_rp`, `lm_head_q6_K`).
- **Verification:**
  - `ink_decode` Metal 4 == Legacy (`INK_NO_MTL4=1`) == `batch-4` == `batch-8`: **bitwise identical** (`cmp` 0 diff).
  - `ink_decode_batch` (4-way concurrent `ink-server --slots 4` under Metal 4 vs serial): **100% character-for-character identical**.
  - Short prefill (`L = 12`, exercising fixed 128-thread `ctrl_up_b`) vs `ink_decode`: **5/5 top-5 exact match** (`mean |Δlogit| = 0.033`).
  - `ink generate` plain vs `--spec 7 --dspark` (Adaptive Tree DSpark): **bitwise identical** across `IQ2_M` (`sidecar q6`, `raw`, on-the-fly `q8`, on-the-fly `q4`) and `Q4_K` (`raw`).
  - `INK_RAM_MB=6144` SSD streaming verified clean alongside `INKX0002` sidecar (`6.03 GiB` `phys_footprint`).

**Dead ends & macOS 27 features probed, measured, and reverted:**
- **Monolithic persistent decode megakernel (`decode_mega`, macOS 27 `optimizeForPersistentKernel = YES`, `coherent(device)` barriers):** regressed `9.04 → 12.49–12.82 ms` (+3.5 ms slower); hardware preemption cliff at 240 TGs (4 TGs/core register-file cap across 11 fused kernels starves DRAM-bound `mvs`/`moe` of the 32+ SIMDgroups/core needed to hide memory latency).
- **macOS 27 `MTLContentionReliefNone` on standalone compute pipelines:** measured `8.53 ms` vs `8.55 ms` (within 0.02 ms noise; zero gain).
- **macOS 27 persistent 3-in-1 `ctrl_fused` (`ctrl_down + ctrl_up + norm_rows` with `coherent(device)` barriers, 16 TGs/slot):** regressed `8.55 → 8.61 ms`; cutting `ctrl_up` from 108 → 48 TGs halved DRAM latency hiding for 30 MB/tok of controller weights and paid 96 coherent spin-wait barriers/tok.
- **macOS 27 multi-TG persistent `mixk_m27` (9 TGs × 64 threads with 2 `coherent(device)` barriers):** regressed `8.58 → 8.71 ms` (+0.13 ms); 242 coherent L2 atomic barriers/tok + persistent-kernel context switches outweighed the 9-core L2 split, whereas plain non-coherent 576-thread `mixk` cut `mixk` by −43% and delivered the real win.
- **Router `mv_f32` 2 rows/SG (`32 × 64`):** regressed `33.73 → 38.05 ms` in profile (32 TGs left 8 of 40 M5 Max cores idle); kept 1 row/SG (`64 × 64`).
- **`MTL4ComputeCommandEncoder` on 512-token `prefill_pass`:** regressed 4K prefill by **+5%** (`fast`, `1863 → 1960 ms`) and **+13%** (`exact`, `3669 → 4172 ms`) because global `MTL4VisibilityOptionDevice` barriers flush the entire L2 cache to DRAM on 10–30 MB prefill activations, whereas legacy serial `MTLComputeCommandEncoder` tracks per-buffer hazards without full-device L2 flushes. Kept `MTL4` on decode/verify/batch/DSpark and legacy `MTLCommandQueue` on `prefill_pass`.
- **Metal 4.1 `pf_attn2_fast_t` using `execution_simdgroup` (`8×64`) + `reduce_rows` + `opPV.get_left_input_cooperative_tensor<half, half, float>`:** both `reduce_rows` and `get_left_input_cooperative_tensor` require single-SIMDgroup scope (`execution_simdgroup`), which regressed 4K `pf_attn2_fast_q8` **1.88×** (`245.9 → 461.2 ms`) vs `execution_simdgroups<8>` `64×64` because narrow `M = 8` per-SG tiles underutilize the 16-row Neural Accelerator and incur register shuffle re-layout overhead.
- **`gemm_tile_tc<false>` `DK = 64` (`half × half`):** regressed 4K fast prefill `1858.6 → 2058.4 ms` (+10.7%) due to doubled register pressure (`v0[16], v1[16], wr0/1, xr0/1`).
- **Native `half × int8_t` / `float × int8_t` `matmul2d` on Q8_0 prefill GEMMs:** regressed **1.5×–2.45×** (`1.559 / 1.806 / 2.198 ms` vs `0.635 / 1.214 ms` for `half × half`) because per-32-block `d` scaling requires a separate `cTmp` accumulator (doubling register pressure) and an extra scale-accumulate pass every 32 columns.
- **`64×64` 8-SG dense prefill GEMM (`pf_q8_fast64`):** won by +6.1% on a standalone `512 × 8640 × 2304` microbench (`0.633` vs `0.672 ms`), but ABBA end-to-end 1K `INK_PF=fast` prefill was a wash (`440.9` vs `441.2 ms`; `116.87` vs `115.29 ms` in profile) because smaller projections (`ctrl_down` 768 rows, `o_proj` 2304 rows) had halved TG counts and wave imbalance on 40 cores. Reverted.

### Phase 14: Two-stage 2-bit shortlist `lm_head`, 1-SG/TG `ctrl_down`, and vLLM-style Suffix Tree Speculative Decoding

At ~88% of M5 Max theoretical DRAM bandwidth (`~479 GB/s` effective), further speedups require **moving fewer bytes per token** or **amortizing weight reads across more tokens**:

1. **Two-stage 2-bit shortlist `lm_head` (`lm_head_q2_screen`, `lm_q2_max/filter/plan`, `lm_head_q6_K_cand`/`lm_head_q8_0_cand`, `lm_argmax_cand`; `INK_NO_LM_SHORTLIST=1` to disable, `INK_LM_SHORTLIST=1` to force on `bench`):**
   - Inkling's 200,058-token `lm_head` moves **380 MB/tok** (`Q6_K`, `IQ2_M`) or **492 MB/tok** (`Q8_0`, `Q4_K`) — ~10% of the entire per-token DRAM read, already saturating M5 Max at `~560 GB/s` (`0.68 ms/tok`).
   - Lazily builds a 16-byte-aligned symmetric 2-bit per-32-block screen (`q2_lm_step4`, **138.0 MiB** — **2.64×–3.56× smaller**, 1-pass L2 scale refit, ~80 ms parallel CPU build on first greedy call; zero overhead on `ink info`/`eval`).
   - Uses a **3-tier priority bucket filter** (`[gmax-4.0]`, `[gmax-8.0]`, `[gmax-12.5]`, capped at 1,536 total candidates so flat/uncertain distributions can never evict top candidates), then evaluates **exact `Q6_K` / `Q8_0`** via GPU indirect dispatch on only the ~87–300 passing candidates (<0.5 MB) to produce exact argmax. Also runs batched (`lm_head_q2_screen_b_4`/`_8`) for `L <= 8` greedy verify passes.
   - **Measured on M5 Max (ABBA, 100% exact greedy match across 600/600 `IQ2_M` + 200/200 `Q4_K` + 768/768 real-workload tokens):**
     - `IQ2_M` `INKX2 --dense q6` 0-ctx decode: **`8.47 → 8.06 ms` wall (`118.1 → 124.1 tok/s`), `8.23 → 7.82 ms` GPU (`121.6 → 127.9 tok/s`, −0.41 ms/tok!)**.
     - `Q4_K` raw 0-ctx decode: **`10.88 → 10.26 ms` wall (`91.9 → 97.5 tok/s`), `10.62 → 10.01 ms` GPU (`94.1 → 99.9 tok/s`, −0.62 ms/tok!)**.
     - `IQ2_M` batched verify: `batch-4` `17.22 → 16.94 ms/pass` (`236.1 tok/s`), `batch-8` `29.17 → 28.70 ms/pass` (`278.7 tok/s`).
2. **1-SG/TG branchless `ctrl_down` / `ctrl_down_b`:**
   - Switched `ctrl_down` from 4 SGs/TG (`16` TGs on FFN, leaving 24/40 cores idle) to 1 SG/TG (`64` TGs on FFN, `192` on Attn) and split the `first` branch into two branchless `H / 32` loops (`ctrl_down` `31.46 → 24.16 ms` in `INK_PROFILE`, **−23%**, 100% bitwise identical).
3. **vLLM 0.34-style Hash-Indexed Suffix Tree Speculative Decoding (`Sources/Ink/ink_suffix.cpp`, `--suffix` / `--spec K`):**
   - Replaces the old brute-force 4-gram `lookup_draft` with an O(1) ring-buffer token corpus (`ink_suffix_cache`) using dual 2-gram / 4-gram recency-ordered hash chains, backward extension to true longest suffix matches (up to 32 tokens), and frequency-weighted priority-first tree construction (`ink_suffix_draft_tree`) feeding directly into `ink_forward_tree` + `ink_rollback_tree` (widened to `MAXB = 16` nodes, including `kv_compact_visit` and `extra[1..16]` online verify-cost calibration).
   - **Zero model weights, ~10–25 µs/step**, works standalone (`--suffix` / `--spec 12`, 0 MB drafter RAM) and in hybrid mode (`--dspark`, where strong `min_match >= 4` / `nd >= 3` suffix matches skip the 3.3 ms DSpark GPU pass while novel text falls back to Adaptive Tree DSpark).
   - **`ink-server` rolling 256K-token cross-request corpus (`g_suffix`):** indexes completed prompts and generations across requests alongside each active slot's incremental `local_sc` (extracting the top-1 linear spine for stochastic or JSON-schema-constrained requests so sampling distribution and grammar validity stay 100% exact).
   - **Measured on M5 Max (`IQ2_M` `INKX2 dense=q6`, 100% character-for-character / bitwise identical to plain greedy):**
     - CLI 256-token `code_edit`: plain `111.1` → old lookup `114.2` → **`--suffix` `116.2 tok/s GPU`** (0 MB drafter) → hybrid `suffix+dspark` **`123.6 tok/s GPU`**.
     - CLI 256-token `json`: plain `115.1` → **`--suffix` `118.9 tok/s GPU`** → `dspark` **`132.6 tok/s GPU`**.
     - CLI 256-token novel `prose`: plain `115.7` → **`--suffix` `114.1–115.1 tok/s`** (zero slowdown when no suffix matches).
     - `ink-server` cross-request refactor (Req 1 dataclass → Req 2 extended dataclass, 200 toks each):
       - Plain: Req 2 `107.5 tok/s` decode (`99.9 tok/s` HTTP wall).
       - **`--suffix` (0 MB drafter):** Req 2 **`144.5 tok/s` decode (`131.1 tok/s` HTTP wall, +34%, 95/112 = 85% acceptance, 1.92 tok/pass)**.
       - **`--dspark` (Hybrid Suffix + DSpark):** Req 2 **`167.1 tok/s` decode (`149.4 tok/s` HTTP wall, +55%, 158/202 = 78% acceptance, 4.76 tok/pass)**.
       - Verified `json_schema` + `temperature=0.7` under `--suffix` produces valid schema-constrained JSON.

**Dead ends & probes measured and rejected in Phase 14:**
- **FP16 router (`mv_f16` / `mv_f16_b`, 14.15 MB):** saved only `0.06 ms/tok` (`8.84 → 8.78 ms`) while flipping an expert route at token 41 (`max |Δlogit| = 0.504`). Reverted; router stays exact FP32.
- **Low-rank SVD shortlist `lm_head` (`K = 64..256`):** `output.weight` (`200,058 × 2,304`) is nearly full-rank (`rank 256` captures only 28.6% of spectral energy and 69% top-1 recall at 2K shortlist, vs 100% recall for full-rank 2-bit per-32-block). Rejected in favor of full-rank 2-bit shortlist.
- **Batched `lm_head_q2_screen_b_16` (`L = 9..16`):** `acc[2][16]` spilled registers and regressed `batch-16` `56.07 → 57.35 ms/pass`. Capped batched shortlist to `L <= 8` where it cleanly wins.
- **Confidence-gated MoE expert pruning:** probing Inkling's sigmoid router across 32 real tokens showed a flat top-8 normalized weight distribution (`mean [1.79, 1.49, 1.21, 0.96, 0.81, 0.68, 0.57, 0.49]`, `0.0% < 0.2`, `1.2% < 0.3`), meaning even the 8th expert carries ~6% of FFN mass — skipping experts would trade quality for negligible RAM savings. Not added.

### Phase 15: Server Shortlist `lm_head`, Quest Block-Sparse Global KV, Repacked `IQ2_XXS` Prefill, and Persistent Suffix Corpus

Extended the Phase 14 wins across `ink-server`, long-context decode (`16K–64K`), and `IQ2_M` prefill, while evaluating every remaining profile hotspot (and `dangxingyu/megakernel-zoo`'s persistent-kernel claims) with strict ABBA benchmarking on M5 Max:

1. **2-bit shortlist `lm_head` wired into `ink-server` & `ink_decode_batch` (`ink_session_set_greedy`, `ink_batch_argmax`):**
   - Automatically enables the lazy `138 MiB` 2-bit shortlist `lm_head` (plus exact `Q6_K`/`Q8_0` indirect candidate verify) in `ink-server` whenever a request is greedy and unconstrained (`(temperature <= 0 || top_k == 1)` with no `logit_bias`, penalties, or JSON grammar) — covering single-slot plain decode, `--suffix` / `--dspark` tree/linear verify (`L <= 8`), and multi-slot `ink_decode_batch` (`n <= 8` when all active slots are greedy).
   - **Measured on M5 Max (`IQ2_M` `INKX2 dense=q6`, warmed HTTP end-to-end incl. prefill, 100% character-for-character identical):**
     - Single-slot plain greedy (256 toks): `101.4 → 105.5 tok/s` (`2.53 → 2.43 s`, −0.39 ms/tok).
     - `--suffix` greedy: `111.2 tok/s` (`plain == --suffix` exact).
     - `--dspark` greedy: `115.8 → 117.9 tok/s` (`shortlist == no-shortlist` exact).
     - 4-way concurrent `--slots 4` (`ink_decode_batch`, 640 total toks): `170.9 → 174.0 agg tok/s` (all 4 streams exact).
2. **Quest-style Block-Sparse Global KV Skipping (`--kv-sparse K` / `INK_KV_SPARSE=K`, default `0` = exact dense):**
   - Maintains lazy per-64-key `half4 [min, max]` bounding boxes (`K_bbox`, `kv_bbox_build`) on the 8 global attention visits (`8 MiB` at 16K, `16 MiB` at 32K, `32 MiB` at 64K; built lazily via per-visit watermarks `kv_bbox_valid` so rollback/restore/load stay 100% consistent with zero `.inkkv` format break).
   - `attn_bbox_select` runs 12 SIMDgroups/TG (each loading `kmin`/`kmax` once for all 3 GQA query heads, zero inner barriers) to score every interior 64-key block by Quest's exact upper bound $\max_{h \in \text{GQA}} (\sum_d \max(q_d K_{\min,d}, q_d K_{\max,d}) - \text{sink}_h)$, then selects exact Top-`K` interior blocks via warp-only `simd_max` alongside sink block `0` and the recent 1,024-token window (`d < 1024`). `attn_split_sparse` and `attn_split_b_sparse` attend only the selected blocks (4 blocks / 256 keys per TG), keeping `ink_decode`, `ink_forward`/`ink_forward_tree`, and `ink_decode_batch` **100% bitwise identical** even when sparse KV is active.
   - Zero overhead for contexts `< 1,088 + 64·K` tokens (automatically falls back to dense `attn_split`).
   - **Measured on M5 Max (`IQ2_M` `INKX2 dense=q6`, `INK_LM_SHORTLIST=1`, ABBA):**
     - **16K decode:** dense `9.62 ms` (`104.0 / 106.7 tok/s`) → `K=32` **`9.49 ms` (`105.4 / 108.2 tok/s`)**, `K=16` **`9.44 ms` (`105.9 / 108.6 tok/s`)**.
     - **32K decode:** dense `10.28 ms` (`97.3 / 99.7 tok/s`) → `K=64` **`9.75 ms` (`102.6 / 105.2 tok/s`, −0.53 ms/tok)**, `K=32` **`9.60 ms` (`104.2 / 106.9 tok/s`, −0.68 ms/tok, +6.9 tok/s)**, `K=16` **`9.57 ms` (`104.4 / 107.3 tok/s`, −0.71 ms/tok)**.
     - **Real-text 14.4K needle-in-a-haystack verification:** `K=64` matched exact dense **100% character-for-character** across 128 generated tokens (`needle_ok=True`); `K=32` (attending only 3,136 / 14,441 keys) recalled the exact buried needle and matched `plain == --suffix` **100% character-for-character**.
3. **Repacked `IQ2_XXS` MoE Gate/Up Prefill (`pf_gate_up_iq2_xxs_rp` / `pf_gate_up_iq2_xxs_rp_fast`; `INK_NO_PF_RP=1` to toggle):**
   - Reads 16-byte-aligned `iq2_unit4` directly from `m->repack_buf` (eliminating misaligned 594-byte row strides and `packed_ushort4` loads), hoists superblock scales (`9` loads vs `72`), pre-multiplies `WSCALE` into `db`, and stages `half4` directly into threadgroup memory while preserving `8 KB` TG memory (4 TGs/core occupancy) in `fast` mode and full 71/72 overlapped prefetch.
   - **Measured on M5 Max (4K prefill, `IQ2_M` `INKX2`, warmed ABBA, `max |Δlogit| = 0` bitwise identical to raw):**
     - `INK_PF=fast`: `2385.0 → 2313.3 ms` (**`1,717 → 1,771 tok/s`**, −72 ms warmed / up to −171 ms cold-start ABBA).
     - `INK_PF=exact`: `4380.2 → 4306.2 ms` (**`935 → 951 tok/s`**, −74 ms).
4. **Persistent Suffix Corpus in `--cache-dir` (`ink_suffix_save`, `ink_suffix_load`, `INKS0001`):**
   - Atomically saves `ink-server`'s 256K-token cross-request `g_suffix` ring to `<cache-dir>/suffix.inks` (≤2.1 MiB, written after HTTP completion signal for 0 ms client latency) and restores it at startup in ~2 ms (`restored N suffix tok`), preserving cross-request Suffix Tree speedup across server restarts (**110.6 tok/s** vs **104.5 tok/s** plain on a fresh follow-up refactor immediately after restart, 100% identical, 0 MB drafter).

**Dead ends & external claims evaluated, measured, and reverted in Phase 15:**
- **Repacking & quantizing loop controllers (`ctrl_down_rp`/`ctrl_up_rp` in `Q8`/`Q6`/`Q4_1`):** all 48 loop-controller slots across the 12 core layers total only **30.1 MB**, fitting **100% inside M5 Max's System Level Cache (SLC)**. Even cutting controller weight size by 1.70× (`Q4_1`, 17.7 MB) saved `0.00 ms/tok` in ABBA (`8.48` vs `8.45–8.56 ms`), while `Q6` bit-unpacking ALU regressed by `+0.06–0.10 ms/tok` (`ctrl_down` `44.7 → 54.1 ms`, `ctrl_up` `24.2 → 31.9 ms` in profile). Reverted.
- **Fusing `ctrl_up` + `norm_rows` (`ctrl_up_norm`, `grid (nslot, 1)`, 576 threads):** eliminated 48 dispatches & barriers/tok, but running 1 TG (1 core) for `nslot = 1` over 313 KB regressed by **+0.50 ms/tok** (`8.80 → 9.30 ms`) vs 36 TGs across 36 cores + `norm_rows`. Reverted.
- **Hoisting loop-pass `mixk(msgs)` (`mixk_pass_msgs`, 48 TGs/pass):** cut `mixk` by −44 ms in serialized `INK_PROFILE=1`, but regressed non-profiled Metal 4 ABBA by **+0.04 ms/tok** (`8.805 → 8.845 ms`). Reason: in non-profiled Metal 4, `E.mixk(s->mixed)` (`bar = false`) ALREADY executes concurrently with `E.mixk(s->msgs)` inside the same barrier epoch with 0 extra barriers, and keeps its 36 KB output hot in L2 right before `ctrl_down`, whereas hoisting added 2 barriers and expanded `s->msgs` to 442 KB (evicted from L2 by intermediate layers). Reverted.
- **`K = 64` `pf_gate_up_iq2_xxs_rp_fast` (`12 KB` TG mem):** regressed `pf_gate_up_iq2_xxs_fast` from `796.6 → 1064.8 ms` because bumping TG memory from 8 KB → 12 KB halved threadgroup occupancy (4 → 2 TGs/core). Keeping `K = 32` (8 KB TG) delivered the clean −72 to −171 ms win.
- **Single-SG serial `attn_bbox_select` (8 TGs, 96 threads, `K` barrier rounds):** took `61.8 ms` in 32K profile (2× longer than `attn_split_sparse` itself!), regressing 32K decode `10.30 → 10.74 ms`. Parallelizing scoring across 12 SGs (zero inner barriers, 1 bbox load shared across 3 GQA heads) + warp-only `simd_max` Top-K cut it 3.2× to `19.3 ms` and flipped 32K decode to **−0.68 ms/tok faster** (`10.28 → 9.60 ms`).
- **Evaluation of [`dangxingyu/megakernel-zoo`](https://github.com/dangxingyu/megakernel-zoo) (~200 tok/s CUDA persistent megakernel):** targets NVIDIA H100/B200 (3.35–8 TB/s HBM3e) on dense 1B–8B models where launch overhead dominates. On Apple M5 Max (546 GB/s DRAM), Inkling 2 Mini moves ~3.7 GB/token on `IQ2_M dense=q6`, placing the physical single-token DRAM bandwidth ceiling at **~147 tok/s** (`546 / 3.7`). Moreover, Phase 13 already implemented and measured a macOS 27 persistent Metal decode megakernel (`decode_mega`, `optimizeForPersistentKernel = YES`, `coherent(device)` barriers) and proved it regresses by **+3.5 ms/tok** (`9.04 → 12.49 ms`) due to Apple GPU's 240-TG register-file preemption cliff starving DRAM-bound GEMVs of latency-hiding occupancy. Reaching 145–200+ tok/s on Apple Silicon therefore comes from moving fewer bytes per token (`--dense q6`, 2-bit shortlist `lm_head`, `--kv-sparse`) and amortizing weights across tokens (`--suffix`, `--dspark`, `--slots N`), not monolithic persistent kernels.

### Phase 17: Apple M1–M4 (`Apple7`–`Apple9`) prefill, `IQ2_XXS`/`Q2_0` ALU de-bottlenecking, and `DM=8` DSpark

Profiled `ink` end-to-end on a base 10-core Apple M4 (32 GB, ~120 GB/s DRAM, macOS 27.2.1 / Metal 4.1) and identified three architecture-specific bottlenecks where M5 Max (`Apple10`, 40 cores + dedicated in-GPU Neural Accelerators) and M1–M4 (`Apple7`–`Apple9`, shader-ALU `simdgroup_matrix` lowering) diverge sharply:

1. **Exact FP32 prefill auto-selection + 4-SG FP32 Flash Attention v2 (`pf_attn2_f32_t`, `pf_gate_up_iq2_xxs_rp_f32`):**
   - On M5 Max (`MTLGPUFamilyApple10`), `half×half` `matmul2d` runs at ~60 TFLOPS (3.75× FP32), so the hi/lo-split 3-pass `INK_PF=exact` (`gemm_tile_tc<true>`) beats FP32. On M4 (no GPU Neural Accelerators), `matmul2d` lowers to shader ALUs at the same ~3.8 TFLOPS rate as `simdgroup_float8x8`, making the 3-pass hi/lo split **2.3× slower** than exact FP32 (`10,995 ms / 93 tok/s` vs `~4,735 ms / 216 tok/s`).
   - Added runtime detection (`m->has_neural_accel = [m->dev supportsFamily:(MTLGPUFamily)1010]`) so unset `INK_PF` automatically selects exact `PF_F32` on M1–M4 and hi/lo `PF_EXACT` on M5+ (while still honoring explicit `INK_PF=exact|fast|f32` overrides).
   - Replaced the single-SG `pf_attn` v1 fallback (`2,330 ms`, 33.8% of 1K `PF_F32` prefill) with a 4-SG (128-thread) exact FP32 Flash Attention v2 kernel (`pf_attn2_f32_t`, `32×32` tiles, 4-SG parallel softmax, overlapped V loads, `8×8` diagonal-matrix in-register O rescaling, branchless interior global path, `~250 ms` on 1K — ~9× faster than `pf_attn` v1, matching `pf_attn` v1 to `1.5–3.5e-5` at layer 0), and added repacked `pf_gate_up_iq2_xxs_rp_f32`.
   - **Measured on M4 (1K prefill):** default exact jumped **`93 → 220 tok/s GPU`** (`11.14 s → 4.65 s` GPU, **2.37× faster**, with true FP32 accuracy); 33-token prompt TTFT dropped **`1,447 → 605 ms` (2.39× faster)**.
2. **ALU-optimized exact `IQ2_XXS` (128-bit `ulong2` half-bit grid + 64-bit SWAR sign expansion) and zero-divergence 64-bit SWAR `Q2_0` unpack:**
   - On 10-core M4, 2-bit MoE decode kernels (`moe_gate_up_iq2_xxs` at 48.7 GB/s, `moe_down_q2_0` at 57.7 GB/s) were heavily ALU-bound rather than DRAM-bound (~48.8% of total decode time).
   - Replaced `constant uint2 iq2xxs_grid[256]` + `uchar4→float4` + 8× `select(g, -g, ...)` with a single 128-bit `constant ulong2 iq2xxs_grid_h2[256]` lookup (pre-encoded exact IEEE-754 `half` bit patterns of `{8, 25, 43}`) + 64-bit SWAR sign-bit expansion (`(ulong(s4) * 0x1000200040008000ULL) & 0x8000800080008000ULL`) XORed directly into the `half4` sign bits (`iq2_unpack8`), **100% bitwise identical** to FP32 across all 6 `IQ2_XXS` decode/batch/prefill kernels (`-18.3%` on M5 Max `moe_gate_up_iq2_xxs_rp` as well).
   - Fixed the 20% SIMD lane divergence in `moe_down_q2_0_rp` / `moe_down_q2_0_b_rp` (`pp = half_; pp < 9; pp += 2` left lanes 16–31 idle on `pp = 8` → `pp = 0..8`, lanes 0–15 on `2*pp` and lanes 16–31 on `2*pp+1`, 32/32 lanes active and bitwise aligned with raw `Q2_0`), and replaced both the inline `uint→float` unpack and the initial 2 KB TG-staged `q2_0_lut` (which regressed M5 Max `moe_down_q2_0_rp` by `+23.8%` from 2 KB TG occupancy/bank overhead) with a zero-LUT, zero-TG 64-bit SWAR FP16 unpack (`q2_unpack4`: `((ulong(q) * 0x0000040010004001ULL) & 0x0003000300030003ULL) | 0x6400640064006400ULL`, subtracting `half4(1025.h)` → exact `{-1, 0, 1, 2}`), **100% bitwise identical** across all 5 `Q2_0` decode/batch/prefill kernels.
   - **Measured on M5 Max (ABBA, 100% bitwise identical across raw, `INKX2`, `batch-8`, and prefill):**
     - `moe_down_q2_0_rp` dropped **`172.6 → 138.7 ms`** (`-19.7%` vs TG LUT), lifting `IQ2_M` `INKX2 --dense q6` 0-ctx decode to **`121.3 / 124.8 tok/s`** (`8.24 / 8.02 ms`, no shortlist) and **`128.4 / 132.3 tok/s`** (`7.79 / 7.56 ms`, `INK_LM_SHORTLIST=1`, **`+4.2%`** over TG LUT and past 132 tok/s GPU).
   - **Measured on M4 (100% bitwise identical to baseline across raw, `INKX2`, `batch-8`, and `INK_RAM_MB=6144`):**
     - `moe_gate_up_iq2_xxs (cold)`: **`224.9 → 170.3 µs`** (`48.7 → 64.3 GB/s`, **+32%**; repacked `148.2 µs / 73.9 GB/s`); `moe_down_q2_0_rp (cold)`: **`83.6 µs / 71.4 GB/s`** with zero-TG 64-bit SWAR `q2_unpack4`.
     - Raw GGUF 0-ctx decode: **`38.03 → 35.16 ms`** (`26.3 → 28.4 tok/s` wall / `28.7 GPU`).
     - `INKX2 --dense q6` + 2-bit shortlist 0-ctx decode: **`31.97 → 28.35 ms`** (`31.3 → 35.3 tok/s` wall / **`35.7 GPU`**, `+4.4%` from `q2_unpack4` over TG LUT); on-the-fly `--dense q4` + shortlist **`36.2 wall / 36.6 GPU tok/s`**; `batch-8` **`68.2 tok/s GPU`**.
3. **`DM = 8` DSpark matmul tiles (`d_q8_tc_m8`, `d_q6_tc_m8`) for M1–M4:**
   - Templated `d_q8_tc_t<DM>` and `d_q6_tc_t<DM>` with `DM = 8` on non-Apple10 GPUs when `L <= 8`, eliminating the 50% wasted matrix rows of `DM = 16` on M4's shader ALUs (`ink_draft` dropped **`15.26 → 13.24 ms` GPU**, hybrid `--dspark` 128-tok code gen **`50.6 → 54.3 tok/s` GPU**, `--suffix` **`57.8 tok/s` GPU**, 128/128 exact).
4. **Hardware-calibrated M1–M4 speculative cost model & multi-slot marginal-rate draft allocator (`ink_model_has_neural_accel`, `server.c`, `ink_engine.mm`):**
   - Exposed `ink_model_has_neural_accel(model)` so both `ink_generate` and `ink-server` (`spec_cal_init`) initialize `extra[1..16]` and `draft_ms_ema` cleanly for M1–M4 (`extra[2]=0.47, extra[4]=1.21, extra[8]=3.08, extra[16]=7.30, draft=13 ms`) vs M5+ (`0.31, 0.80, 1.86, 5.05, 3 ms`), raising the online EMA cap from `6.0` to `9.0` and lowering hybrid suffix priority on M1–M4 (`min_m=3, sf_nd>=2`) so free suffix matches bypass a `13.2 ms` DSpark call.
   - Replaced `ink-server`'s multi-slot (`n_dec >= 2`) round-robin `tot_d >= n_dec` heuristic with a greedy marginal-rate allocator across all active slots using the true multi-slot batch cost ratio `((n_dec + sum(cum_q)) / n_dec) / ((1 + extra[n_dec + d]) / (1 + extra[n_dec]))` plus online batch timing calibration on `ink_decode_batch` / `ink_forward_batch`.
   - **Measured on M4 `ink-server` (`IQ2_M` `INKX2 --dense q6`, 100% exact):** eliminated cold multi-slot `--suffix` regressions (`N=4: 46.5 → 49.6`, `N=8: 50.5 → 55.8 agg tok/s`, matching plain `50.9 / 56.0`), lifted warm `N=2 --suffix` to **`65.6 agg tok/s` (`32.8/stream`, +49%)**, boosted `--dspark` JSON schema HTTP throughput to **`30.6 tok/s` (+19%)**, and confirmed **`38.2 agg tok/s`** at `INK_RAM_MB=6144 --slots 4` and **`30.6 tok/s`** at 32K context with Quest `--kv-sparse 32` (`+15%` over 32K dense `26.6 tok/s`).
5. **Dead ends measured on M4:**
   - **Second 128-entry `ksign` LUT (`gh[idx] ^ sh[s7]`):** adding a second divergent LUT regressed `iq2_xxs` from `329 → 533 µs` on M4 (divergent L1/constant serialization), whereas 64-bit SWAR multiply-XOR improved to `315 µs` with zero extra lookups.
   - **ANE offloading on M1–M4 for Inkling 2 Mini:** quantified against live M4 GPU profiles — dense `pf_q8` is only 21% of M4 prefill (MoE is 62% and dynamic top-8-of-128 IQ2_XXS/Q2_0 cannot run on ANE), and 120+ GPU↔ANE boundaries per 512-token chunk plus 1.4 GB duplicate weights cap any net prefill gain to <10% at high complexity; DSpark's 3 layers take only ~3 ms (memory-bandwidth-bound at 8 FLOPs/byte) while `d_q6_tc` (`Q6_K` target `lm_head`) dominates. ANE remains best suited for zero-contention CoreML sidecar models (e.g. workspace embeddings/reranking in `InkHarness`).

### Phase 18: GPU Stochastic Sampling, Lossless `min(1, p/q)` Ratio DSpark, Shortlisted DSpark, Wide-Chunk Prefill, & Tensor-Unit Batched Shortlist

Benchmarked [MTPLX](https://github.com/youssofal/MTPLX)'s Inkling 2 Mini backend against `ink` and implemented the highest-leverage engine and server optimizations with strict ABBA benchmarking and parity verification on Apple M5 Max (macOS 27.2, Metal 4.1):

1. **GPU Stochastic Sampling & Lossless Sampled DSpark (`min(1, p/q)` Ratio Verification; `INK_NO_GPU_SAMP=1` to toggle):**
   - Added stateless Philox-4x32-10 PRNG + sort-free GPU top-p/top-k/min-p sampling (`samp_max_part/reduce`, 256-bin fixed-point histogram `samp_hist_part/cut`, 1024-thread bitonic `samp_gather_part/cut`, and Gumbel-max `samp_z_race_part/reduce`) fused directly into `ink_decode_sample`, `ink_draft_sample`, `ink_forward_verify_sample`, and `ink_sample_last` (~2.3 MiB lazy scratch, zero 800 KB logit CPU readback).
   - Replaced the old point-mass greedy-draft filter (`T > 0` DSpark was slower than plain decode: `101–108 tok/s`) with exact **lossless speculative ratio verification** (`samp_decide_accept`: `u <= min(1, p(x)/q(x))` + `samp_residual_part/reduce` exact normalized `max(p - q, 0)` residual sampling with stable `log(-expm1(delta))` + bonus token), verified statistically across 80 seeds (`CPU plain == GPU plain == GPU DSpark`) on `T=1.0 full` and `T=0.8 top_p=0.95 top_k=40`.
   - Fixed a pre-existing checkpoint bug where `ink_session_set_greedy` was enabled *before* prefill/checkpointing, causing saved checkpoints to hold shortlist-only logits when reused by a subsequent stochastic request (`kvcache.c` now forces `greedy=0` during prefill and `server.c` enables greedy only upon entering `SL_DECODE`).
   - Added protocol-channel-aware (`THINK` / `TEXT` / `TOOLJSON`) depth & yield tracking (`ch_acc[3]`, `ch_depth[3]`, `ch_rate[3]`) plus smooth prefix-window suffix-copy width gating (`sf_wcap` 4..15, instant recovery on `>= 5`-gram matches).
2. **Two-Stage Exact Shortlist Inside DSpark (`d_q2_tc_screen`, `d_q6_cand`/`d_q8_cand`, `d_w2_q4_tree_cand1/2`, `d_w2_q4_cand`; `INK_NO_DSPARK_SHORTLIST=1` to toggle):**
   - Reuses the existing `138 MiB` 2-bit `m->lm_q2_buf` (0 extra weight RAM, 100% multilingual vocab coverage) on Metal 4 `matmul2d` (`d_q2_tc_screen`: `0.55 ms` vs `d_q6_tc` `1.25 ms`, **2.27× faster**), filters to ≤2,048 candidates via 3-tier priority buckets, refines exact `Q6_K`/`Q8_0` target logits (`0.023 ms`), and scans only ≤2,048 rows of `markov_w2` in 32 TGs (`d_w2_q4_tree_cand2`: `0.012 ms` vs `0.168 ms`, **14× faster**).
   - Cut profiled DSpark draft time by **−44.5%** (`4.14 → 2.30 ms/draft`) with 100% exact greedy parity across `IQ2_M` and `Q4_K`.
3. **Prefill Attention Skip-Rescale + Dynamic Wide Prefill Chunks (`INK_PF_CHUNK`, 512-Token Attention Sub-Slicing):**
   - Added online-softmax skip-rescale guards (`simd_any(f != 1.f)`) to `pf_attn2_f32_t` (plus mid-loop `simdgroup_barrier(mem_none)` at `dc == 7`: `636.0 → 589.4 ms`, **−7.3%** on 4K `INK_PF=f32`), `pf_attn2_t` (`822.0 → 792.9 ms`, **−3.5%**), `pf_attn2_fast_t` (`276.0 → 264.4 ms`, **−4.2%**), and decode `attn_split` / `attn_split_b` (100% bitwise identical).
   - Scaled resident prompt prefill chunks from `PB = 512` to `1024` (`exact` / 16 GB Macs) and `2048` (`fast` and `f32` on 32 GB+ Macs, amortizing MoE/dense weight reads 2–4×) while sub-slicing `pf_qkv_post` + `pf_conv_save` + `pf_attn2*` (and `dspark_inject`) at `512` tokens so `RING = 1536`, `.inkkv`/checkpoints, `p_rel` (48 MiB), and `p_qh` (3 MiB) stay completely unchanged, plus periodic CB kicks every 6–8 visits for M1–M4 watchdog safety.
4. **Metal 4 Tensor-Unit Batched Shortlist (`lm_head_q2_tc_b_8` / `lm_head_q2_tc_b_16`, `INK_NO_Q2_TC=1` to toggle) & One-Visit-at-a-Time Global KV Resize:**
   - Replaced shader-ALU `lm_head_q2_screen_b_8/16` (`2.37 ms/pass`) in `lm_head_shortlist_batch` with Metal 4 `matmul2d` `lm_head_q2_tc_b_8/16` (`0.75 ms/pass`, **3.15× faster**, 8× fewer `tg_max` partitions), lifting **Batch-4** `16.58 → 16.31 ms/pass`, **Batch-8** `28.66 → 27.05 ms/pass` (**295.7 tok/s GPU, +6.0%**), and **Batch-16** (15-token suffix-copy verify!) `56.01 → 49.94 ms/pass` (**−6.07 ms/pass, +12.2%**).
   - Updated `ensure_kv_cap` to grow and blit global `K`/`V` buffers one visit at a time inside an `@autoreleasepool`, cutting peak memory spike during context growth by **8×** (from 100% to 12.5% extra).

**Measured on M5 Max (40-core GPU, macOS 27.2, `IQ2_M` `INKX2 --dense q6`, `INK_KV=q8`):**

| Workload | Before Phase 18 | After Phase 18 | Gain |
|---|---:|---:|---:|
| `ink-server` plain stochastic (`T=0.8 / 1.0`) | 108.9 / 109.1 tok/s | **114.4 / 114.7 tok/s** | **+5.5 tok/s (+5%)** |
| `ink-server` DSpark `code_T0` (greedy) | 120.1–125.9 tok/s | **133.4–138.7 tok/s** | **+10–15%** |
| `ink-server` DSpark `code_T08_p95` / `code_T10_p95_k40` | 108.2 tok/s (`T=1.0`) | **126.9–163.3 / 136.0–142.6 tok/s** | **+26–43%** |
| `ink-server` DSpark `prose_T08_p95` | 101.3 tok/s | **111.9 tok/s** (vs 114.6 plain) | **+10.5% (no regression)** |
| DSpark draft latency (`INK_PROFILE`) | 4.14 ms/draft | **2.30 ms/draft** | **−44.5%** |
| Batch-8 / Batch-16 decode (`INK_LM_SHORTLIST=1`) | 28.66 / 56.01 ms/pass | **27.05 / 49.94 ms/pass** (`296 / 320 tok/s`) | **+6.0% / +12.2%** |
| 1K Prefill `fast` / `exact` / `f32` | 2,304 / 1,218 / 1,027 tok/s | **2,527 / 1,327 / 1,118 tok/s GPU** | **+9.7% / +9.0% / +8.9%** |
| 4K Prefill `fast` / `exact` / `f32` | 1,897 / 910 / 804 tok/s | **2,073 / 952 / 892 tok/s GPU** | **+9.3% / +4.6% / +10.9%** |
| 16K Prefill `fast` / `exact` | 1,531 / 737 tok/s | **1,699 / 755 tok/s GPU** | **+11.0% / +2.4%** |

**Verification:**
- `ink eval` decode == `--batch 8` == `INK_NO_MTL4=1` == `INK_RAM_MB=6144` (`Q8_0`): **bitwise identical**.
- `ink eval` `--prefill` (`INK_KV=f32`): `exact` `max|Δ| = 7.34e-5` (15/15 top-1), `f32` `max|Δ| = 9.35e-5` (15/15), `fast` 15/15 top-1.
- Exact greedy parity (`plain == no_mtl4 == shortlist == suffix == dspark == dspark_no_sl`): **12/12 exact** across `IQ2_M` and `Q4_K`; wide-chunk 1500-token prefill parity (`chunk=512 == 1024 == 2048`): **exact** plain and DSpark.
- `ink-server --slots 4` concurrent mixed greedy + stochastic + DSpark: **384 tokens in 2.72s (141.0 agg tok/s)**, zero errors.

**Dead ends measured and reverted in Phase 18:**
- **Raw unrefined 2-bit `lm_head` (`d_q2_tc`) inside DSpark:** ran 2.25× faster (`0.55 ms` vs `1.24 ms`), but 2-bit logit noise lowered DSpark draft acceptance (`2.28 → 1.76 tok/pass`, losing −4 to −31 tok/s). Adding Stage-2 exact `Q6_K`/`Q8_0` candidate refinement + shortlisted `markov_w2` scan kept the full speed win (`−44.5%` draft time) with 100% exact logits.
- **12-SG 3-head GQA K/V sharing in `pf_attn2_f32_t` (`384` threads, `31.375 KB` TG mem):** regressed 4K `pf_attn2_f32_q8` from `636.0 → 741.9 ms` (+16.6%) because `384 × 64` FP32 MMA registers exceeded per-core register capacity and shrank grid parallelism from `384 → 128` TGs (3.2 TGs/core on M5 Max). Reverting to 4-SG `pf_attn2_f32_t` with skip-rescale + mid-loop barrier won cleanly (`589.4 ms`, −7.3%).
- **Single-launch sliding-window decode attention (`attn_slide_1`, 24 TGs × 4 SGs):** eliminated 40 `attn_combine` dispatches/tok (`0.38 ms/tok`), but regressed 4K decode from `9.10–9.60 → 15.06–15.15 ms/tok` (+5.7 ms) because 24 TGs left 40% of M5 Max cores idle, read K/V 3× independently instead of cooperatively sharing across 3 GQA heads, and serialized K & V loads. Reverted while keeping the skip-rescale guard in `attn_split` / `attn_split_b`.

### Phase 19: DFlash 2 Drafter Support (`Q8_0` / `Q6_K` / `Q4_K_M`) & Hybrid Drafter Kernels

Added native support for **DFlash 2** (`incoai/Inkling-2-Mini-DFlash2`, GGUFs from `maternion/Inkling-2-Mini-DFlash2-GGUF`) auto-detected alongside stock DSpark via `--dspark` / `--dflash` / `--drafter` (`ink_drafter_open` checks for `selector_hidden.weight`; `ink_drafter_kind` reports `"dflash2"` vs `"dspark"`).

1. **Architecture & Metal kernels (`Sources/Ink/ink_kernels_metal.h`, `Sources/Ink/ink_engine.mm`):**
   - **Shared target taps & fixed 22.3 MiB sliding KV rings:** DFlash 2 taps the exact same 4 target layers (`[5, 23, 41, 48]` = visits 4, 22, 40 + `out_norm`), concatenates `[4 × 2304] → fc (9216→2304) → enc.output_norm`, and projects K/V into 5 fixed `2048`-slot sliding Q8 KV rings (`d2_kctx_post`, NeoX RoPE `theta = 10000.0`). Because all 5 layers are sliding-window (`2048`), draft KV memory is a fixed **22.3 MiB** regardless of context length (even at 1M tokens).
   - **5-layer dynamic-conv non-causal block decoder:** embeds `[anchor, mask_tok(200056) × 7]` via target `token_embd` + `token_embd_norm`, then runs 5 layers of `attn_norm → attn_conv_proj (576) → d2_conv (side 0, 2-tap grouped causal conv, group_size=16, 144 groups) → q/k/v → d2_qk_post (32 Q / 8 KV) → d2_attn_split/combine (4:1 GQA over committed rings + separate FP32 live K/V to prevent sliding-window slot-wraparound collision) → attn_output → d2_conv (side 1, fused residual add)`, followed by the matching SwiGLU FFN (`6912`) with pre/post dynamic conv.
   - **2-stage exact target shortlist + rank-256 top-16 candidate path selector:** reuses the target's `138 MiB` 2-bit `lm_q2_buf` (`d_q2_tc_screen` → `d_q2_max` → `d_q2_filter` → `d_q2_plan` → `d_q6_cand`/`d_q8_cand` with bias disabled via `b_off == 0ul`) to extract exact top-16 unary candidates (`d2_topk16_cand`), then scores pairwise transitions `dot(selector_predecessor[prev] * gate, selector_successor[cand])` with post-correction `30 * tanh(raw / 30)` softcap in a single 512-thread dispatch for greedy/stochastic chain (`d2_select_chain`, writing `SampLaw` + sparse `d_lg` for exact lossless `min(1, p/q)` verification) or Adaptive Tree (`d2_select_tree`, 100% compatible with existing `DTreeNode` / `ink_forward_tree`).
   - **Native `Q8_0`, `Q6_K`, and `Q4_K_M` drafter support & hybrid `dmm` dispatch:** added coalesced `mvs_b_q4k_8`, `mvs_b_q6k_8`, tensor-unit `d_q4k_tc` (`DM=8, DN=32, DK=64` with 128-bit `uint4` superblock header loads), higher-occupancy `d_q8_tc_n32` (`DM=8, DN=32, DK=64`), and multi-quant `d2_rank256_dot`. For `Q8_0` at `L = 4..8`, `dmm` dispatches `mvs_b_8` on narrow projections (`rows ≤ 2304`: `conv_proj`, `sel_hid`, `o`, `down`) and `d_q8_tc_n32` on wide projections (`qkv`, `gate+up`), cutting DFlash 2 `Q8_0` drafting time by **−25.4%** (`114 → 85 ms`, `2.83 ms/draft`) and stock DSpark drafting by **−13.4%** (`119 → 103 ms`).
   - **Full state & caching support:** in-memory `ink_session_checkpoint` / `ink_session_restore` (and cross-slot GPU clone) plus `.inkkv` v4 (`hdr.has_drafter = 2u`) save/load persist all 5 DFlash 2 sliding KV rings cleanly.
   - Added `dflash2` (`Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`, 538 MB) and `dflash2_q4` (`Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf`, 300 MB) to `tools/download-models.sh` with SHA-256 verification.

**Measured on M5 Max (`ink-server`, 350 generated tokens/workload, `INK_KV=q8`):**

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

**Verification:**
- Exact greedy parity verified on `IQ2_M` and `Q4_K` across `Plain == DFlash 2 (tree) == DFlash 2 (chain) == DFlash 2 (no-shortlist) == DFlash 2 (Q4_K_M)` (including `5.71 tok/pass` / `210.1 tok/s GPU` on 200-token coding generation).
- Sliding-window wraparound (`3,088`-token prompt > `2,048` ring) matched Plain bit-for-bit at `4.17 tok/pass` (`154.7 tok/s`).
- Stochastic `min(1, p/q)` ratio sampling verified deterministic per seed and statistically matched Plain GPU (`TV = 0.000` over 120 seeds).
- Memory checkpoints, 4-slot concurrent GPU cross-clone (`source=cross` in `2–3 ms`), and `.inkkv` v4 save/load (`21/33` identical draft trajectory) all verified exact.

### Phase 20: Splash-Inspired DFlash 2 Kernels, Mixed-Precision `INKD0001` Sidecars, and Best-First Priority Trees

Studied `incoai/splash` (the Metal reference engine where DFlash 2 originated) and ported its three highest-impact drafter optimizations into `ink`:

1. **Zero-barrier register-direct Metal 4 MPP drafter matmul (`d_rp_reg8_{q8,q6,q4}`, `d_f32_to_f16`):**
   - Repacks drafter backbone matrices (`47` matrices for DFlash 2, `27` for DSpark) into contiguous 32-row `[r32][st][8]` tiles of `q8_step4` / `q6_step4` / `q4_step4` (with 3-iteration L2-refit group-32 affine `Q4_1` and fast `uchar4` nibble unpacking).
   - Runs 8-SG Split-K (`256` threads/TG) `matmul2d(16, 32, 16)` reading `device half *` inputs directly (converted once via `d_f32_to_f16` into `s->d_xh`), decoding weights straight into cooperative tensor registers with **zero barriers inside the K-loop** and **1 single reduction barrier** at the end.
   - Cuts DFlash 2 `Q8_0` drafting time by **−16% to −20%** under Metal 4 (`2.92 → 2.33 ms/draft`), `q4` repacked backbone by **−22% to −48%** vs scalar `mvs_b_q4_rp_8` (`2.50 ms/draft`, `1.33 ms/draft` backbone matmuls), and stock DSpark `--dense q4` drafting by **−22%** (`2.09 → 1.63 ms/draft`).
2. **Mixed-precision `INKD0001` drafter sidecars (`ink-tool pack DRAFTER.gguf --dense q8|q6|q4`):**
   - Root-caused raw `Q4_K_M` GGUF's acceptance drop (`3.30` vs `4.61 tok/pass` on `code_T0`) to quantizing the tiny-read `selector_predecessor` and `selector_successor` codebooks (`16` rows = 4 KB read per draft).
   - `ink-tool pack` now auto-detects `dflash` GGUFs (`Q8_0` or `Q6_K`, DFlash 2 or DSpark) and packs ONLY the backbone matrices into a `DRAFTER.gguf.inkx` (`INKD0001`) sidecar in `0.14–0.34 s` (`233.6 MiB` for `--dense q4`, `303.7 MiB` for `--dense q6`, `393 MiB` for `--dense q8`), leaving `selector_predecessor` / `selector_successor` untouched at full `Q8_0`/`Q6_K` precision in the `.gguf`.
   - Auto-loaded via zero-copy `mmap` in `ink_drafter_open` (bypassable via `INK_DRAFT_DENSE=off`, or on-the-fly in-memory override via `INK_DRAFT_DENSE=q8|q6|q4`). Because backbone pages in the `.gguf` are never touched, total resident drafter RSS drops to **~319 MiB** (`Q6_K + --dense q4`) or **~343 MiB** (`Q8_0 + --dense q4`) while recovering full **`Q8_0`-level acceptance** (`4.50` vs `4.51 tok/pass` average on `Q4_K`, `4.61–5.00 tok/pass` on `IQ2_M` code) and cutting backbone memory bandwidth by **41%**.
   - Added `dflash2_q6` (`Inkling-2-Mini-DFlash2-Draft-Q6_K.gguf`, 418 MB, SHA-256 verified) to `tools/download-models.sh` and enabled `--pack` for `dflash2`, `dflash2_q6`, and `dspark`.
3. **Splash-style best-first priority tree (`d2_select_tree`) & 16-node DFlash 2 verify trees (`server.c`, `ink_engine.mm`):**
   - Replaced DSpark's fixed `{4, 2, 2, 2, 1, 1, 1}` schedule in `d2_select_tree` with on-demand best-first priority-queue expansion (up to 32 candidate nodes in parent-before-child descending `cum_q` order, top-4 branching per expanded node, zero wasted dot products on unexpanded leaves).
   - Unlocked `max_m = 16` tree verification for DFlash 2 in `server.c` and `ink_generate` (matching `ink_forward_tree`'s `MAXB = 16` capacity) and calibrated the `kM5[9..16]` prior slope, lifting 7-workload `IQ2_M` average throughput by **+6.1%** (`145.0 → 153.8 tok/s`) and 3-workload `Q4_K` average by **+7.9% to +10.6%** (`113.1 → 124.4 tok/s`).

**Measured on M5 Max (`ink-server`, 350 generated tokens/workload, `INK_KV=q8`):**

| Target & Config | Sidecar + Selector RSS | Avg tok/s (avg t/p) | `code_T0` | `code_T08_p95` | `math_T0` |
|---|---:|---:|---:|---:|---:|
| `IQ2_M` DFlash 2 `Q8_0` raw (`INKD` off) | 513 MiB | **153.8** (`3.42 t/p`, 7-wl) | 189.7 (`4.73`) | 181.7 (`5.00`) | 164.7 (`3.76`) |
| `IQ2_M` DFlash 2 `Q8_0` + `.inkx --dense q8` (ABBA) | ~502 MiB | **+4.4% vs raw** (`189.1` vs `181.1` `code_T0`) | **194.9** (`4.73`) | 163.5 (`5.38`) | **165.9** (`3.85`) |
| `IQ2_M` DFlash 2 `Q6_K` + `.inkx --dense q6` | ~389 MiB | — | **192.1** (`4.73`) | 168.2 (`4.12`) | **172.8** (`4.12`) |
| `IQ2_M` DFlash 2 `Q8_0` + `.inkx --dense q4` (ABBA) | **~343 MiB** | **+1.2% vs raw** (`183.3` vs `181.1` `code_T0`) | **186.7** (`4.55`) | 157.1 (`4.55`) | 162.8 (`3.89`) |
| `IQ2_M` DFlash 2 `Q6_K` + `.inkx --dense q4` | **~319 MiB** | — | 180.3 (`4.61`) | 159.0 (`5.00`) | 140.5 (`3.72`) |
| `Q4_K` DFlash 2 `Q8_0` raw | 513 MiB | 122.0 (`4.61 t/p`, 3-wl) | 127.3 (`4.38`) | 127.7 (`5.65`) | 110.9 (`3.80`) |
| `Q4_K` DFlash 2 `Q8_0` + `.inkx --dense q8` | ~502 MiB | **124.4** (`4.77 t/p`, 3-wl) | 128.7 (`4.38`) | **132.1** (`6.03`) | 112.4 (`3.89`) |
| `Q4_K` DFlash 2 `Q8_0` + `.inkx --dense q4` | **~343 MiB** | **121.3** (`4.62 t/p`, 3-wl) | **133.0** (`4.73`) | 116.2 (`5.00`) | **114.7** (`4.12`) |

**Verification:**
- Exact greedy parity verified (`Q4_K Plain == DFlash 2 .inkx q4` 997/997 chars; `IQ2_M Plain == DFlash 2 Q8_0 (16-node tree)` 947/947 + 926/926 chars; `.inkkv` v4 save/load 40/40 tokens exact with packed `.inkx`).
- 4-slot concurrent greedy + stochastic requests with checkpoints/clones and >2048 sliding-window wraparound verified clean on `ink-server` with packed `INKD0001` `.inkx` sidecar.

### Phase 21: TensorFold-Style Factored-Scale `matmul2d(16, 32, 32)`, 4 KB Half-Row Reduction, & Fused DFlash 2 Producers

Ported the four highest-impact DFlash 2 Metal 4 optimizations from `ashhart/TensorFold` (`dflash2_q4_fast.metal`, `dflash2_fuse.metal`) onto `ink`'s `INKD0001` packed drafter path (`q8_step4`, `q6_step4`, `q4_step4`):

1. **Factored-scale `matmul2d(16, 32, 32)` + IEEE-754 FP16 bit-trick + software prefetch (`d_rp_tf4_{q8,q6,q4}`, `d_rp_tf8_{q8,q6,q4}`):**
   - Unpacks 4-bit nibbles (`q4_step4`) and 6-bit codes (`q6_step4`) directly into raw integer `half2` registers via `(bits | 0x64006400u) - 1024.0h` / `1056.0h` (zero `int → half` casts, zero per-weight scale/bias FMAs), issues **one** `matmul2d(16, 32, 32, mode::multiply)` per 32-weight group instead of two `RK = 16` calls, prefetches step `st + 1` before `op.run(st)`, and applies per-group scales `d` and affine bias `m * xsum` **once per group in FP32** (verified `0.0` max error vs FP32 reference).
   - Half-row (`rows <= 8`, matching `DBLOCK = 8`) reduction uses `float C[8]` (half the registers) and **4 KB** threadgroup memory (`2`-half reduction, 4× smaller TG footprint than Phase 20's 16 KB, maximizing per-core TG occupancy; `INK_RP_TF=8` selects 8 KB 1-barrier variant, `INK_RP_TF=0` falls back to Phase 20 `d_rp_reg8`).
2. **Fused DFlash 2 elementwise + `half` + `xsum` producers (`d_norm_xh`, `d2_conv0_xh`, `d2_conv1_norm_xh`, `d2_attn_split_xh`, `d2_attn_combine_xh`, `d2_swiglu_xh`):**
   - Each producer directly emits contiguous `half` (`s->d_xh`) and per-32-group activation sums (`s->d_xs`, 27 KB) via in-register `simd_sum` / 3-step `simd_shuffle_xor` butterfly, while `d2_conv1_norm_xh` fuses `conv(side 1) + residual add + next RMSNorm + half + xsum` into a single 256-thread launch (3 dispatches → 1) and skips intermediate `d_y`, `d_o`, and `d_act` float writes.
   - Eliminates **41 dispatches and 41 barriers per draft** (90% of all `d_f32_to_f16` dispatches removed; `INK_D2_NO_FUSE=1` disables fusion for A/B).
3. **Measured on M5 Max (macOS 27.2 / Metal 4.1):**
   - **Backbone matmul kernel (`d_rp_tf4_q4`):** `82.85 → 61.20 ms` across 64 drafts (**`0.956 ms/draft`** — broke the 1.0 ms/draft barrier, **−26.1% vs Phase 20**, **2.06× vs `mvs_b_q4_rp_8`**).
   - **Total Metal 4 drafting time (200-tok coding, exact greedy parity across all 3 formats):** `q4` `127 → 116 ms` (**`1.81 ms/draft`**, **−36% vs Phase 19's `2.83 ms/draft`**), `q6` `136 → 122 ms`, `q8` `147 → 134 ms`.
   - **End-to-end `ink-server` (`.inkx --dense q4`, ~343 MiB RSS, 350 tok/wl):**
     - `IQ2_M` `code_T0` ABBA: `180.7 → 187.1 tok/s` (**+3.5%**, `4.49–4.55 t/p`).
     - `Q4_K`: `code_T0` **`138.6 tok/s`** (`4.73 t/p`, **+70% over Plain**, **+30% over DSpark**), `code_T08_p95` **`126.6 tok/s`** (`5.00 t/p`), `math_T0` **`120.7 tok/s`** (`4.12 t/p`, **+52% over Plain**).

### Phase 22: Quant-Aware DFlash 2 Fine-Tuning & Q4 QAT Pipeline (Apple Silicon MLX)

Added an end-to-end Apple-Silicon-native pipeline to adapt any DFlash 2 drafter GGUF directly to a specific quantized Inkling-2-Mini target (`IQ2_M`, `Q4_K`, etc.) and optionally train with group-32 affine 4-bit straight-through QAT (`--qat q4`) matched to `INKD0001 --dense q4`:

1. **Exact tap extraction (`ink_extract_taps`, `ink-tool tokenize`, `ink-tool taps`):**
   - `ink_extract_taps` (`Sources/Ink/include/ink.h`, `Sources/Ink/ink_engine.mm`) runs `ink_prefill` and dumps the exact 4 drafter tap points (`DTAP0, DTAP1, DTAP2, out_norm` → `[n, 9216]` FP16) into a compact `INKT0001` binary file at **~813 tok/s** on M5 Max (`IQ2_M` `INKX2 --dense q6`).
   - `tools/gen_dflash2_data.py` collects diverse on-policy rollouts via `ink-server` (configurable `--model`, `--drafter`, `--prompts-file`, `--out-dir`, `--concurrency`) and automatically builds `train.tapsbin` and `val.tapsbin`.
2. **Pure-MLX trainer & header-preserving GGUF exporter (`tools/train_dflash2.py`):**
   - Exact DFlash 2 forward pass verified to **100% Step-0 parity** against Metal `ink-tool draft` (`mean accepted = 2.00 == 2.00`).
   - **Three key empirical findings:**
     - *FP32 master weights + BF16 matmuls:* MLX `AdamW` inherits parameter dtype; storing weights in `bfloat16` rounds `beta2 = 0.999` to `1.0` and quantizes `lr ~ 1e-5` updates by `5×` ULP. Keeping master weights in `float32` and casting inside `QLinear` fixes optimizer dynamics at ~1.7–2.6 steps/s.
     - *Softcap parity on unary CE:* Stock DFlash 2 raw logits span `[-40.75, +54.0]`; omitting the `30 * tanh(logits / 30)` softcap adds ~1.05 nats of false penalty and causes immediate early validation regression.
     - *KL-Anchored Speculative Distillation (`--loss kl_anchor`):* Tap 3 (`taps[:, 6912:9216] @ lm_head.T`) reconstructs the quantized target's exact 200K-vocab soft probability distribution (`97.79%` argmax match with `IQ2_M` greedy rollouts) with zero extra storage. Blending a frozen BF16 base-drafter KL anchor (`KL(Q_ref || Q_stu)` over both unary logits and the top-16 candidate path selector) with **Total Variation (`1 - sum min(P_target, Q_stu)`)** prevents small-data forgetting and avoids Forward-KL's logit-flattening bias (which lowers `val_kl` while hurting `sum min(P, Q)`).
   - Exports drop-in `Q8_0` GGUFs compatible with `ink`, `ink-server`, and `ink-tool pack --dense q4|q6|q8`.
3. **Measured on M5 Max (54 train / 10 val on-policy `IQ2_M` rollouts, 23.7K train tokens, 160 steps in ~95–135 s):**
   - **Held-out validation (`val.tapsbin`):** BF16 KL-anchored FT improved **`4.645 → 4.680 tok/pass`** (`top16: 85.1% → 85.2%`); Q4 STE QAT lifted Q4 `top16` **`84.6% → 85.0%`** (closing 80% of the Q4-vs-BF16 unary shortlist gap) and `4.603 → 4.608 tok/pass`.
   - **Unseen 7-workload `IQ2_M` `ink-server` ABBA (`INKD0001 --dense q4`, ~343 MiB RSS):** `IQ2M-QAT` lifted `code_T0` **`4.49 → 4.79 tok/pass`** (`155.6 → 169.4 tok/s`, **+8.9%**), `json_T0` **`2.08 → 2.23 t/p`** (+7%), `rewrite_T0` **`2.21 → 2.43 t/p`** (+10%), and 7-workload ABBA mean **`131.33 → 133.41 tok/s`** (+1.6%); `IQ2M-FT` (`--dense q8`) lifted 7-workload average acceptance **`3.50 → 3.59 t/p`**. Scaling `--prompts-file` to larger or domain-specific corpora (500+ rollouts) can compound these gains further.

### Phase 23: Target Batched TensorFold `mvs_b_tf`, Universal Non-M5 `d_rp_sg`, Fused `d2_ingest`, & GPU Tree Sampling

1. **Target Batched Dense Factored-Scale `matmul2d(16, 32, 32)` (`mvs_b_tf_{q8,q6,q4}` + `mvsb_prep_xh`):**
   - Ports TensorFold's factored-scale `matmul2d(16, 32, 32)` + `0x6400` FP16 bit-trick directly onto existing `INKX0002` `[r4][st]` target dense tiles (zero sidecar format change, `L = 4..16`, `INK_NO_TARGET_TF=1` to disable) across `forward_impl`, `ink_decode_batch`, and `ink_forward_batch`.
   - Slashes scalar compute-bound batched dense attention (`mvs_b_q6_rp_16`: `13.56 ms/pass` → `~5.4 ms/pass`), cutting **Batch-16 GPU** from `49.31 → 41.19 ms/pass` (**`388.5 tok/s` GPU, +19.7%, −8.12 ms/pass**), **Batch-8 GPU** from `26.75 → 24.33 ms/pass` (**`328.9 tok/s` GPU, +10.0%**), **Batch-4 GPU** `16.38 → 16.13 ms/pass` (**`247.9 tok/s`**), and **8-slot concurrent `ink-server`** (`IQ2_M` `INKX2 --dense q6`) from `189.4 → 204.2 agg tok/s` (**+7.8%**).
2. **Universal Non-Apple10 `simdgroup_half8x8` DFlash 2 Kernel (`d_rp_sg_{q8,q6,q4}`):**
   - Hardware `simdgroup_multiply_accumulate` factored-scale kernel (4 SGs, 14 KB TG memory, `0x6400` bit-trick) operating natively on `INKD0001` `tile32` `.inkx` sidecars on non-Apple10 GPUs (M1–M4 and A18 Pro / Mac Neo; `INK_RP_SG=1` to test on M5). Verified 64/64 exact token & draft parity across `q4`/`q6`/`q8` (~15% faster per draft than scalar `mvs_b_q4_rp_8` even on M5 Max) and unlocks Phase 21's 41 eliminated dispatches/barriers on M1–M4 & A18 Pro.
3. **Speculative Pipelining & GPU Tree Sampling:**
   - Fused `dspark_inject` (`d_norm_xh` + `dmm_pre` across all 5 DFlash 2 K/V layers, eliminating 2 `d_f32_to_f16` dispatches + barriers per draft).
   - Skipped redundant 800 KB CPU `memcpy` (`b_logits → logits`) in `ink_rollback` / `ink_rollback_tree` on GPU-sampled passes.
   - Added `ink_forward_tree_sample` (`INK_STOCH_TREE=1` opt-in GPU stochastic tree verification); kept Leviathan-Chen `chain_ratio` as default for `T > 0` after ABBA showed `min(1, p/q)` outperforms independent-sample tree matching on well-calibrated `T = 0.8` drafts (`5.00` vs `3.93 t/p` on `Q4_K code_T08`).
   - Rejected after scientific A/B: FP16 router (flipped MoE top-8 routing ties) and separate-buffer `ctrl_rp` (+38 MiB RAM hurt `ink-server` SLC pressure).
4. **End-to-End `ink-server` ABBA (`IQ2_M`, DFlash 2 `Q8_0` + `.inkx --dense q4`, 7 workloads):** `149.09 → 151.94 tok/s` (**+1.9%** 7-wl mean; greedy 4-wl `151.07 → 154.26 tok/s`, `code_T0` up to **`200.9 tok/s`**, `rewrite_T0` **`143.4–152.2 tok/s`**; stochastic 3-wl `146.45 → 148.85 tok/s`).

### Phase 24: MacBook Neo (Apple A18 Pro, 8 GB) Memory, Zero-Sync Streaming, & Apple9 Kernel Optimizations

1. **8 GB Auto-Streaming, Split Metal Buffers, & On-Demand `token_embd` (`Sources/Ink/ink_engine.mm`):**
   - Auto-enables SSD streaming whenever model size exceeds `recommendedMaxWorkingSetSize` or `maxBufferLength` (4.0 GiB on A18 Pro), targeting `ws - 1312 MiB` (≈ `4.05 GiB`) on `<= 6 GiB` working-set Macs to stay cleanly below macOS's ~4.45 GiB swap cliff.
   - Splits non-MoE resident weights (`m->weights`) from pinned MoE experts (`m->pinned_moe_buf`, clamped `<= maxBufferLength - 32 MiB`) so no single Metal allocation exceeds 4 GiB.
   - Streams `token_embd` rows on demand via cached `pread` (`m->stream_embd`, toggle `INK_NO_STREAM_EMBD=1`) with consecutive-duplicate `memcpy` fast path, saving **248.5 MiB** on `IQ2_M` (**492 MiB** on `Q4_K`) with 100% bitwise parity.
2. **Full `INKX0002` Streaming, Dual-Stride Expert Cache, Zero-Sync `spec_stream`, & Belady Prefill (`Sources/Ink/ink_engine.mm`, `Sources/Ink/ink_kernels_metal.h`):**
   - Added repacked prefill loaders/kernels (`WDenseRp<FMT>`, `WQ4KGluRp`, `WQ2_0_RP`, `WIQ4NL_RP`, `WQ5_RP`) so `setup_streaming` loads `INKX0002` Section 1 repacked dense directly and omits 653 MiB of duplicate raw `Q8_0` dense tensors from RAM while streaming single 16 KB-aligned repacked MoE blobs via `MTLIO`.
   - Split the expert cache into two tightly sized pools (`cache_buf` for `Q2_0` 2.03 MiB + `cache_buf_lg` for `IQ4_NL` 2.74 MiB, `m->dual_cache`), fitting **+24–29% more cached experts** (~1,320 vs ~1,028 slots) in the same RAM.
   - Added zero-sync indirect speculative GPU cache streaming (`spec_stream`, toggle `INK_NO_SPEC_STREAM=1`, using `Enc::gate_buf` indirect dispatch + `m->gpu_slot_of` + `spec_check_cache` / `spec_check_cache_b` / `spec_zero_u3_if_miss`) and auto-defaulted unified cache (`INK_MAX_PIN=0`) on `ram_mb <= 4600`. Cuts CPU/GPU syncs ~5×, eliminates A18 Pro's 48-CB/tok DVFS downclocking, raises hit rate from **61.8% → 94.5–96.4%**, cuts open time to **0.86 s**, and lifts `IQ2_M` decode from `3.8 → 10.6 tok/s` wall (`7.5 → 16.9 tok/s` GPU).
   - Added exact **Belady optimal prefill eviction** (`belady_dist` computed from the remaining visit schedule `m->schedule[vi+1..47]`), eliminating cyclic LRU/LFU thrashing across the 3× core loop (`6..17`): `--fill 256` cache hits jump `34.8% → 57.6%` (**−4.77 GB SSD read**, `14.4 → 9.66 GB`), and `--fill 1024` runs at ~46.5 tok/s wall at `3.98 GiB`.
   - Fixed streaming `record_profile` to scale by per-flush GPU time rather than cumulative `s->gpu_seconds`.
3. **Apple9 / A18 Pro GPU Kernels & Unlocked Streaming Shortlists (`Sources/Ink/ink_kernels_metal.h`, `Sources/Ink/ink_engine.mm`):**
   - `mvs_q4_rp` `0x6400` FP16 bit-trick + `half4` dot (`q4_dot8_h`): cuts 6-segment projections `288.7 (q6) / 421.1 (raw) → 133.5–139.3 us` (**143–158 GB/s effective**).
   - SWAR `0x6400` FP16 unpack + `half4` dot in `lm_head_q2_screen` and `lm_head_q2_screen_b_t`: cuts 2-bit shortlist screen share from `11.1% → 6.6%` (~1.7× faster on A18 Pro).
   - Universal non-Apple10 `simdgroup_half8x8` batched dense GEMM (`mvs_b_sg_{q8,q6,q4}`, `L >= 6`) and `lm_head_q2_tc_b_{8,16}` (`L >= 8`): cuts `batch-8` GPU from `548 → 447.5 ms/pass` (`17.9 tok/s` GPU, `9.3 tok/s` wall).
   - Unlocked 2-bit shortlist `lm_head` in streaming `ink_decode`, `ink_forward`, `ink_decode_batch`, `ink_forward_batch`, `ink_draft`, and `ink_draft_tree` (cutting DFlash 2 drafting on Neo `47.5 → 8.9 ms/draft`).
   - **Measured dead ends (reverted):** FP16 inner-loop dots in `moe_gate_up_iq2_xxs_rp` (+25% slower: `323.7 → 403.3 us`) and `moe_down_q2_0_rp` (+11% slower: `175.6 → 194.6 us`), `q6_dot8_h` in `mvs_q6_rp` (flat `298.4` vs `288.7 us` and broke `plain == --suffix` exact tie-breaking on `dense=q6`), and Metal 4 `MTL4CommandQueue` inside `spec_stream` (slower ABBA than Metal 3 hardware `encodeWaitForEvent` on decode: `115.2` vs `112.5 ms/tok`, and risked `MTL4CommandQueueErrorTimeout` under streaming `ink-server --suffix`).
4. **Verification:** 100% bitwise-identical `eval` log-probs for raw (`INK_NO_SIDECAR=1`) and `INKX0002 --dense q8` vs baseline; 64/64 exact greedy parity (`plain == INK_NO_SPEC_STREAM=1 == --suffix == --dflash`) on `dense=q6`; 100% character-for-character parity across Plain, `--suffix`, and `--dflash` on 3×160-token real English/code/math `ink-server` prompts.

### Phase 25: MacBook Neo 2.0 GiB Footprint, `SsdPool` + `gpu_awake_wait` + Hit-Overlap, & A18 Pro ANE Prefill

1. **Streamed `lm_head` & 2.0 GiB Steady-State Footprint (`Sources/Ink/ink_engine.mm`, `Sources/Ink/ink_kernels_metal.h`):**
   - Omits `lm_head` (`362.3 MiB` Q6_K) from `m->weights` (`425 → 62.7 MiB`) when `m->stream_lm_head` is active (`INK_NO_STREAM_LM=1` disables), builds `m->lm_q2_buf` (`138 MiB`) directly from disk via chunked `F_NOCACHE` `pread`, evaluates top-256 shortlist candidates on CPU via parallel `dispatch_apply` `pread` (`<0.1 ms` warm), and streams full-vocab `eval`/sampling via double-buffered 8,192-row `F_NOCACHE` GPU chunks (`~15 MiB` transient).
   - Auto-defaults `KV_Q4` for streaming `max_ctx >= 512` (when `INK_KV` is unset) and starts global `kv_cap` at 512 (growing in 512-token steps). Drops `INK_RAM_MB=2048 --dense q4` steady-state footprint from `4.09 GiB` to **`1.98–2.00 GiB` `phys_footprint`** (`0.61 GB` pinned + `1.29 GB` cache; `ink-server --ctx 4096` **2.03 GiB** Plain / **2.22 GiB** DFlash 2 / **2.48 GiB** Suffix).
2. **4-Thread `F_NOCACHE` `SsdPool`, `gpu_awake_wait`, Hit-Overlap, & ARC Option (`Sources/Ink/ink_engine.mm`, `Sources/Ink/ink_kernels_metal.h`):**
   - Replaces `MTLIO` on streaming reads with a persistent 4-thread `F_NOCACHE` `pread` pool (`SsdPool`, `INK_USE_MTLIO=1` toggles back) writing directly into Shared `cache_buf`/`cache_buf_lg` and signaling `m->io_ev`, hitting MacBook Neo's raw NVMe ceiling (**1.52–1.84 GB/s**) with zero hidden Metal IO staging RAM.
   - Adds a 1-thread `gpu_awake_wait` (`coherent(system)` + `thread_scope(3)`, `INK_NO_GPU_AWAKE=1` disables) spin kernel during SSD misses to prevent Apple9 GPU DVFS from downclocking 2.3× (`128.1 → 57.8 ms/tok` GPU at 2.0 GiB).
   - Adds **Hit-Overlap** (`INK_NO_HIT_OVERLAP=1` disables): runs resident hit experts concurrently with `SsdPool` `pread` of missed experts (`moe_gate_up` in `L=1`, both `moe_gate_up_b` + `moe_down_b` in `L=2..16`), lifting 2.0 GiB `L=1` decode **+62%** (`4.3 → 6.4–7.0 tok/s` wall, `17.3 tok/s` GPU) and cutting 2.0 GiB Batch-8 GPU to **250.1 ms/pass (`32.0 tok/s` GPU, `10.5 tok/s` wall)** — **1.79× faster than Phase 24's 4 GiB Batch-8 in half the RAM**.
   - Adds O(1) scan-resistant `ArcPool` (`INK_CACHE_POLICY=arc|lfu|lru`); keeps LFU+LRU default after ABBA showed `85.9%` vs `84.7%` hit rate on decode.
3. **Apple9 `moe_down_q2_0_rp` Optimization, Prefill Overlap Fix, & A18 Pro ANE Dense Prefill (`Package.swift`, `Sources/Ink/ink_engine.mm`, `Sources/Ink/ink_kernels_metal.h`):**
   - Replaced 64-bit `ulong` SWAR in `q2_unpack4` with 32-bit `uint` SWAR + `pp + 1` prefetch (`190.9 → 170.3 us`, **−10.8%**, `35.1 GB/s`).
   - Fixed `prefill_impl` async overlap bug (`kp1 = cur_ps.pin_gen` + committing attention/router CB before `io_ev` wait, restoring `pf_chunk = 512`), cutting 2.0 GiB 512-token prefill from `~21.2 s` → **`9.04 s` (`56.6 tok/s`, 2.35× faster)** with 0 MB steady-state RAM overhead.
   - Implemented transient zero-persistent-RAM `_ANEClient` MIL dynamic-weight FP16 dense prefill offload (`AneDenseCtx` + `ane_pack_w_fp16_rp_{q8,q6,q4}` + `ane_pack_x_fp16_t` + `ane_scatter_y` + `MTLSharedEvent` GPU↔ANE handoff, 15-selector ABI check, cached in `~/Library/Caches/ink-ane/`, unloaded in `release_prefill_scratch`), gated opt-in via **`INK_ANE=1`** (`−2.08 s` GPU / `99.6 tok/s` GPU on 1K-tok prefill, `0.000–0.022` log-prob delta vs FP32 GPU).
4. **Verification:** 100% bit-for-bit identical `eval` log-probs (`INK_KV=q8 INK_NO_SIDECAR=1`) vs golden baseline; 100% character-for-character parity (`plain == suffix == dflash`) across all 3 real-world `ink-server` prompts (`code`, `math`, `prose`, 1,440 generated tokens) at **`2.03–2.48 GiB`** `phys_footprint`.
5. **Track A Streaming & Kernel Follow-Ups (`Sources/Ink/ink_engine.mm`, `Sources/Ink/ink_kernels_metal.h`, [NEO_2GB_PLAN.md](NEO_2GB_PLAN.md)):**
   - **Cold-aware route tail skip (`INK_TAIL_SKIP=cold|cold-agg|turbo|turbo-max|<kv>`, default `off`):** Adds `route_group_b_ts`, `moe_combine_1`, and zero-weight guard in `moe_combine_b`, wired into both `L=1` (with full `moe_gate_up_b + moe_down_b` Hit-Overlap) and `L=2..16`. Preserves all resident hits in `cold` mode while pruning low-weight SSD-miss tail experts (`+27–59%` wall speed on 2 GiB `L=1` bench: `8.1–10.2 tok/s`, `−26–57%` SSD; `12.7–19.9 tok/s` wall on `Batch-8`; `3.73 → 4.11 tok/s` E2E / `4.7–5.2 tok/s` decode on real 2 GiB `ink-server` DFlash 2 chat; `89.1%` / `84.4%` top-1 agreement vs exact on 64 real tokens).
   - **Hot-expert frequency profile pre-warming (`<model>.inkp`, `INKP0001`):** Tracks per-`(layer, expert)` counts across decode (`exp_total[24][128]`), merges & saves atomically on `ink_model_close` (`>= 4096` decode ops; `INK_NO_PROFILE=1` / `INK_PROFILE_READONLY=1` / `INK_EXPERT_PROFILE=<path>`), and pre-warms all `556/556` slots (`1,292.3 MB`) in one file-offset-sorted sequential 4-thread `SsdPool` batch in `0.81–0.98 s` (`1.31–1.61 GB/s`; `INK_NO_PREWARM=1` disables), lifting 2 GiB exact `L=1` decode to `7.5 tok/s` wall / `18.1 tok/s` GPU (`−12.7%` SSD, 100% bitwise exact).
   - **1-barrier `rb`-amortized `EXPDEC` batched MoE (`moe_gate_up_iq2_xxs_b_rp`, `moe_down_q2_0_b_rp`, `moe_down_iq4_nl_b_rp`), wide-tile `L=1` `gate_up`, full `L=1` `moe_down` Hit-Overlap, & 8-thread `SsdPool`:** Stages full activation vectors once per 2-entry pair (`1` barrier total, `128` rows/TG `gate_up` @ `18 KB`, `64` rows/TG `Q2_0`/`IQ4_NL` `down` @ `9 KB`); adds masked `moe_down_{q2_0,iq4_nl}_rp_z` + `moe_combine_1_r` for exact `0..7` order `L=1` `moe_down` Hit-Overlap and `9 KB` wide-tile `moe_gate_up_iq2_xxs_rp`. Lifts 2 GiB exact `L=1` decode to **`127.6 ms/tok` wall (`7.8 tok/s`) / `53.4 ms/tok` GPU (`18.7 tok/s`)**, exact `Batch-8` to **`221.5 ms/pass` (`36.1 tok/s` GPU)**, exact `Batch-16` to **`414.0 ms/pass` (`38.7 tok/s` GPU)**, and `Batch-8` w/ `.inkp + cold-agg` to **`206.2 ms/pass` (`38.8 tok/s` GPU / `21.3 tok/s` wall)**, verified 100% bit-for-bit identical vs golden.
   - **Scan-resistant `ARC` default (`cache_policy = 2`):** Switched streaming default from `LFU+LRU` to `ARC` (`INK_CACHE_POLICY=lfu|lru` opt-in) with Belady `gpu_done` busy guard after multi-turn 3-domain `ink-server` chat (`code → math → prose`, `2.04 GiB`) jumped **+23.0% E2E exact wall** (`3.56 → 4.38 tok/s`; `4.9 / 5.8 / 5.1 tok/s` decode) and 2 GiB 512-tok prefill dropped to **`8.23–8.37 s` (`61–62 tok/s`)**.
   - **ANE W8A16 Dense (`INK_ANE=1|w8a16`, `INK_ANE=fp16` fallback) & Concurrent Hybrid GPU+ANE Fused MoE Prefill (`AneMoeCtx`, `INK_ANE=all` / `INK_ANE_MOE=<K>`):** Upgrades `AneDenseCtx` to per-row symmetric INT8 × FP16 activations (`ane_pack_w_i8_rp_{q8,q6,q4}`, `qkv = 3.57 ms`, `out = 1.10–1.30 ms`), cutting 4 GB 1K prefill **`15.06 → 13.49 s` wall (+11.6%) / `12.98 → 10.44 s` GPU (+24.3%)** and 512 prefill **`6.99 → 6.60 s` wall / `5.88 → 4.73 s` GPU** (`5/5` top-1 match, `0.012` log-prob delta). Adds 4-slot concurrent W8A16 fused MoE expert (`AneMoeCtx`, exact Inkling softcapped SwiGLU MIL, `0.90 ms/expert`, `5/5` top-1 match), cutting 512-tok GPU compute to **`4.04 s` (`126.8 tok/s` GPU, +45.6% GPU)** ready for zero-sync static partitioning on Track B's RAM-resident model.
   - **Phase 26 (Track B) M5 Max Blueprint:** Documented the full offline model re-encoding plan (REAP layer-adaptive pruning + MLX KL recovery + `~1.5 bpw` experts + `q3_step4` dense + compact `~120 MiB` Q4 DFlash 2 + zero-sync ANE hybrid MoE prefill → 100% RAM-resident `~2.0 GiB` @ `30+ tok/s`) in [NEO_2GB_PLAN.md](NEO_2GB_PLAN.md).

### Roadmap status
All 25 engine, server, drafter fine-tuning, and low-RAM MacBook Neo phases (plus Track A runtime & ANE optimizations) are complete and verified across Apple M5 Max (128 GB), Apple M4 (32 GB), and Apple A18 Pro / MacBook Neo (8 GB, macOS 27.2.1 / Metal 4.1): M5 Max up to **128.4 tok/s wall / 132.3 tok/s GPU** greedy decode on `IQ2_M` `INKX2 --dense q6` + shortlist (**190.8–217.8 tok/s** greedy / **176.5–200.6 tok/s** stochastic with **DFlash 2 + `INKD0001`**, **328.9 tok/s** Batch-8 / **388.5 tok/s** Batch-16 GPU, **204.2 agg tok/s** 8-slot HTTP, **2,073–2,527 tok/s** fast prefill); base 10-core Apple M4 up to **35.3 tok/s wall / 35.7 tok/s GPU** greedy decode (**57.8 tok/s** `--suffix`, **68.2 tok/s** Batch-8, **220+ tok/s** exact prefill); and 8 GB MacBook Neo (5-core Apple A18 Pro) at **`1.98–2.05 GiB` `phys_footprint`** (`INK_RAM_MB=2048 --dense q4`, `ARC` default) achieving **7.8 tok/s wall / 18.7 tok/s GPU** exact (`9.1–10.2 tok/s` w/ `INK_TAIL_SKIP`) `L=1` decode, **221.5 ms/pass (`36.1 tok/s` GPU / `12.3 tok/s` wall)** exact (`206.2 ms/pass` / `38.8 tok/s` GPU / `21.3 tok/s` wall w/ `.inkp` + `cold-agg`) Batch-8, **414.0 ms/pass (`38.7 tok/s` GPU)** exact Batch-16, **8.23–8.37 s (`61–62 tok/s`)** 512-tok prefill, and **4.38 tok/s** E2E (`4.9–5.8 tok/s` decode, **100% exact Plain**) real-world multi-domain `ink-server` chat (**13.49 s wall / 98.1 tok/s GPU** 1K prefill w/ `INK_ANE=1` W8A16 and **126.8 tok/s GPU** w/ `INK_ANE=all` hybrid MoE at 4.0 GiB). Next up: **Phase 26 (Track B)** offline model re-encoding on M5 Max ([NEO_2GB_PLAN.md](NEO_2GB_PLAN.md)).
