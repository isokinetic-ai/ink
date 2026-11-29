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
