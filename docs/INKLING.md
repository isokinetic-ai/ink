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

The batched kernels follow exactly the same per-lane summation order as the decode kernels, so **batched and decode results are bitwise identical**. That's verified in every combination: all-batched, batch-then-decode, and batches of 5.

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
3. **`64×64` 8-SG (256-thread) Metal 4 `pf_attn2_fast_t`:**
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

### Roadmap status
All 11 engine and server optimization phases are complete and verified on Apple M5 Max and Apple M4 (M5 Max up to **100.1 tok/s wall / 102.7 tok/s GPU decode**, **262 tok/s batch-8 verify**, **115–199 tok/s GPU DSpark**, **199 tok/s aggregate 8-way HTTP serving**, **74.1 tok/s wall at 64K Q8**, **1,192–2,296 tok/s GPU prefill**, **54.4 s 64K fast fill**, **6.2–6.7 GiB total `phys_footprint`** under `INK_RAM_MB=6144` SSD streaming, and **<100 ms** persistent `.inkkv` restore).
