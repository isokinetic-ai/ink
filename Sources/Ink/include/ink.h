// ink: an inference engine for Inkling 2 Mini only, on Metal.
// The layout is fixed (see docs/INKLING.md); any other GGUF is rejected at open.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INK_VOCAB 201024

typedef struct ink_model ink_model;
typedef struct ink_session ink_session;
typedef struct ink_lora ink_lora;

typedef struct {
    // Dense attention weight repacking:
    //   0 = auto (mmap .inkx sidecar if present, else read GGUF directly),
    //   8 / 6 / 4 = force q8 (lossless) / q6 (6.5 bpw) / q4 (5.0 bpw Q4_1); if no matching .inkx
    //               sidecar exists, repacks dense weights on the fly in RAM (~0.2-0.3s, zero disk),
    //  -1 = disable repacking and read directly from the GGUF.
    int dense_bits;
    // 1 = automatically build & cache MODEL.gguf.inkx (parallelized, atomic rename, ~0.8s) if missing or mismatched.
    int auto_pack;
    // Optional explicit .inkx sidecar path (NULL = MODEL.gguf.inkx or $INK_SIDECAR).
    const char *sidecar;
    // MiB the caller will load next to a streamed model, such as a drafter. Comes out of the expert cache once
    // the RAM budget and this together pass half of physical memory.
    int reserve_mb;
} ink_model_opts;

// Opens and validates a GGUF, maps it and builds the Metal pipelines.
ink_model *ink_model_open(const char *path, char *err, size_t errlen);
ink_model *ink_model_open_ex(const char *path, const ink_model_opts *opts, char *err, size_t errlen);
void ink_model_close(ink_model *model);
// Human-readable summary (tensor types, sizes). Returns the number of bytes written.
size_t ink_model_describe(const ink_model *model, char *out, size_t outlen);
// Returns 1 if the Metal device has hardware Neural Accelerators (Apple10 / M5+), else 0 (M1-M4).
int ink_model_has_neural_accel(const ink_model *model);
// Resident repacked TQ1_5 model on MacBook Neo.
int ink_model_is_neo_hybrid(const ink_model *model);
int ink_model_top_k(const ink_model *model);
// Shrink or grow the streamed expert cache, for example while a compiler needs the memory. Replies stay the same; missing
// experts are read from the SSD. Call only while no session of the model is running. Returns the bytes given back
// (negative when growing), or 0 if nothing changed or the model isn't streamed.
int64_t ink_model_resize_cache(ink_model *model, uint64_t bytes);
// After a GPU error, replace the GPU queue so later calls work again. Call only while no session of the model is running,
// and reset the sessions that failed.
void ink_model_recover_gpu(ink_model *model);
// The cache's current size, and in full its size at open. Both are 0 when it can't be resized.
uint64_t ink_model_cache_bytes(const ink_model *model, uint64_t *full);
// Start optional asynchronous read-ahead before admitting server requests.
void ink_model_prepare_server(ink_model *model, int draft);

// A decoding session: per-visit KV caches and conv states for up to max_ctx tokens.
ink_session *ink_session_new(ink_model *model, int max_ctx, char *err, size_t errlen);
void ink_session_free(ink_session *s);
void ink_session_reset(ink_session *s);
int ink_session_pos(const ink_session *s);

// Appends one token and runs the forward pass. Returns 0 on success.
int ink_decode(ink_session *s, int32_t token, char *err, size_t errlen);
// Logits (INK_VOCAB floats, softcapped, padded ids at -inf) for the last decoded token.
const float *ink_logits(const ink_session *s);
// GPU-computed argmax token ID for the last decoded/prefilled/restored token.
int32_t ink_argmax(const ink_session *s);
// GPU-computed argmax token IDs for all tokens of the last ink_forward / ink_forward_tree pass.
const int32_t *ink_batch_argmax(const ink_session *s);
// Hint that only GPU argmax (not full 200K logits) will be read for subsequent decode/forward calls,
// enabling the 2-bit shortlist lm_head screen (exact greedy argmax, ~2.6x-3.5x less lm_head DRAM).
void ink_session_set_greedy(ink_session *s, int greedy_only);
// Hint that ink_logits / ink_batch_logits need only be exact within `window` of the best token (0 = everywhere).
// Models that stream lm_head from disk can then avoid reading the whole layer for every token.
void ink_session_set_screened(ink_session *s, float window);
// If the last ink_prefill (or the restored checkpoint of one) was screened, make ink_logits exact everywhere.
int ink_session_exact_logits(ink_session *s, char *err, size_t errlen);

// GPU-side stochastic sampling configuration (temperature > 0, no logit_bias/penalties/grammar).
typedef struct {
    float temperature;   // > 0
    float top_p;         // (0, 1]; >= 1.0 disables top-p
    float min_p;         // [0, 1); <= 0.0 disables min-p
    int   top_k;         // <= 0 disables top-k
    uint64_t seed;       // base RNG seed (combined with session position & purpose via Philox-4x32-10)
} ink_sample_cfg;

// GPU-side stochastic sampling from the last logits row of `s` (e.g. after prefill or checkpoint restore).
int ink_sample_last(ink_session *s, const ink_sample_cfg *cfg, int32_t *out_tok, char *err, size_t errlen);
// Decode + fused GPU stochastic sampling in the same command buffer (zero full-logit CPU readback).
int ink_decode_sample(ink_session *s, int32_t token, const ink_sample_cfg *cfg, int32_t *out_tok,
                      char *err, size_t errlen);
// DSpark stochastic drafting: samples up to 7 tokens from DSpark's filtered distribution q_i on GPU
// (keeping full draft logits + filtered law stats on GPU for exact ratio verification).
int ink_draft_sample(ink_session *s, int32_t anchor, int n, const ink_sample_cfg *cfg,
                     int32_t *out_tok, char *err, size_t errlen);
// Batched forward + fused GPU speculative verification in the same command buffer:
//   ratio_mode == 1: exact Leviathan-Chen min(1, p/q) + max(p - q, 0) residual against last ink_draft_sample
//   ratio_mode == 0: exact point-mass p(draft_tok) + (p \ {draft_tok}) residual (for Suffix/Copy drafts)
// Outputs accepted draft count (0..n-1) in *out_accepted and the next (corrected or bonus) token in *out_next_tok.
int ink_forward_verify_sample(ink_session *s, const int32_t *tokens, int n, const ink_sample_cfg *cfg,
                              int ratio_mode, int32_t *out_accepted, int32_t *out_next_tok,
                              char *err, size_t errlen);
// How undecided the model was at one token: the entropy (nats) of the choices at least a tenth as likely as the best one. Low is sure.
// From a row of logits, or for row `row` of the last pass that drew tokens itself. Both need only what a screened row has.
float ink_logits_doubt(const float *logits);
float ink_drawn_doubt(const ink_session *s, int row);
// Seconds spent in the last ink_decode on the GPU.
double ink_last_gpu_seconds(const ink_session *s);
// With INK_PROFILE=1 in the environment: per-kernel GPU time summed over decoded tokens.
// (Each dispatch is timed in its own encoder, so totals run higher than a normal decode.)
size_t ink_profile_report(const ink_session *s, char *out, size_t outlen);
// Times individual kernels on real weights and reports effective bandwidth.
// With INK_DEBUG=1: the residual stream after each of the 48 visits for the last token ([48][2304]).
const float *ink_debug_visits(const ink_session *s);
// Batched forward: up to 16 tokens in one pass from the current position. Logits for each token
// are at ink_batch_logits(s) + i * INK_VOCAB.
int ink_forward(ink_session *s, const int32_t *tokens, int n, char *err, size_t errlen);
const float *ink_batch_logits(const ink_session *s);
// Keep only the first `keep` tokens of the last ink_forward batch (speculative verify).
int ink_rollback(ink_session *s, int keep, char *err, size_t errlen);
// Tree-structured batched forward: up to 16 tokens arranged as a rooted tree (`parent[0] == -1`,
// `0 <= parent[i] < i` for `i >= 1`). Each node attends to the prefix plus its ancestors and runs
// short convs along its ancestor chain (bitwise identical to plain decode along every path).
int ink_forward_tree(ink_session *s, const int32_t *tokens, const int32_t *parent, int n, char *err, size_t errlen);
// Tree-structured batched forward + fused GPU stochastic sampling across all n tree nodes in the same CB:
// writes the exact target-sampled next token for each node 0..n-1 into out_toks[0..n-1] with zero CPU logit readback.
int ink_forward_tree_sample(ink_session *s, const int32_t *tokens, const int32_t *parent, int n,
                            const ink_sample_cfg *cfg, int32_t *out_toks, char *err, size_t errlen);
// Commit an accepted root-to-node path `path[0..n_keep-1]` (`path[0] == 0`, strictly increasing)
// from the last ink_forward_tree pass, compacting KV/conv/DSpark state onto pos..pos+n_keep-1.
int ink_rollback_tree(ink_session *s, const int32_t *path, int n_keep, char *err, size_t errlen);
// Multi-session batched decode: advances n independent sessions (1 <= n <= 16) by 1 token each in
// a single shared GPU pass (amortizing weight reads across all sessions). Each session's logits are
// left in ink_logits(sessions[i]). Bitwise identical to individual ink_decode calls.
int ink_decode_batch(ink_session **sessions, const int32_t *tokens, int n, char *err, size_t errlen);
// Multi-session speculative batched forward: feeds lens[i] (>= 1) tokens to session i from `tokens`
// (sum(lens) <= 16) in one shared GPU pass. Writes each session's logits/argmax to ink_batch_logits(sessions[i])
// / ink_batch_argmax(sessions[i]) and records conv history so each session can call ink_rollback independently.
int ink_forward_batch(ink_session **sessions, const int32_t *tokens, const int *lens, int n,
                      char *err, size_t errlen);

// Prefill: runs tokens through the model in passes of up to 512 tokens with MMA-tiled matmuls (not
// bitwise identical to decode). The last token's logits are left in ink_logits. With all_logits
// (n * INK_VOCAB floats), every token's logits are returned too (validation; 64-token passes).
int ink_prefill(ink_session *s, const int32_t *tokens, int n, float *all_logits, char *err, size_t errlen);

typedef struct {
    int generated, passes, drafted, accepted;
    double prefill_gpu_seconds, gpu_seconds, draft_gpu_seconds;   // gpu_seconds includes the others
    double prefill_wall_seconds;  // generation entry to first predicted token, including setup
} ink_gen_stats;
// Greedy generation from the current session position: prefills any uncached suffix of `prompt`
// (if the session already holds a matching prefix, prefill skips it automatically), then decodes
// up to max_new tokens into out. With spec_k > 0, drafts up to spec_k tokens per step (with the
// session's DSpark drafter if one is attached, at most 7, otherwise by prompt lookup) and verifies
// them in one batched pass. Output is identical to plain greedy decoding either way. Stops early at any of the stop tokens. Returns the count.
int ink_generate(ink_session *s, const int32_t *prompt, int n_prompt, int32_t *out, int max_new, int spec_k,
                 const int32_t *stop, int n_stop, ink_gen_stats *stats, char *err, size_t errlen);

// Lightweight in-session checkpoint for prefix reuse / branching (saves conv state + sliding-window
// rings, sharing the session's append-only global KV cache: ~95 MB in Q8 / ~50 MB in Q4 regardless
// of context length). Restoring rewinds the same session back to checkpoint_pos in <1 ms as long as
// global KV slots 0..pos-1 were not overwritten by a reset, load, or divergent branch.
typedef struct ink_checkpoint ink_checkpoint;
ink_checkpoint *ink_session_checkpoint(ink_session *s, char *err, size_t errlen);
int ink_session_restore(ink_session *s, const ink_checkpoint *cp, char *err, size_t errlen);
int ink_checkpoint_pos(const ink_checkpoint *cp);
void ink_checkpoint_free(ink_checkpoint *cp);

// Persistent full session snapshot on disk (.inkkv): saves complete session state at s->pos
// (model fingerprint, token IDs, conv state, sliding + global KV, optional DSpark state, and last
// token logits/argmax) with F_NOCACHE streaming writes (~16 MB staging RAM), and restores directly
// into GPU Private buffers via MTLIOCommandBuffer (zero CPU staging RAM).
// `tokens` (length n_tokens == s->pos) is optional; if NULL, the session's tracked token history is saved.
int ink_session_save(ink_session *s, const char *path, const int32_t *tokens, int n_tokens,
                     char *err, size_t errlen);
int ink_session_load(ink_session *s, const char *path, char *err, size_t errlen);

// Inspects an .inkkv cache file header (and optionally copies up to max_tokens cached token IDs)
// without loading KV buffers. Returns cached position (>= 0) on success, or -1 on error / mismatch.
int ink_cache_inspect(const ink_model *m, const char *path, int32_t *tokens_out, int max_tokens,
                      int *out_n_tokens, int *out_has_drafter, char *err, size_t errlen);

// Saved contexts belong to exact weights. Compressions of one model can continue from each other's: call this for each
// after opening it, and this process accepts the contexts of all of them. Unrelated models stay apart.
void ink_context_share(const ink_model *m);

// Returns the number of committed tokens currently tracked in the session and optionally copies up
// to max_tokens of them into tokens_out (for prefix matching in servers).
int ink_session_tokens(const ink_session *s, int32_t *tokens_out, int max_tokens);

// Speculative drafter (DSpark or DFlash 2 GGUF, auto-detected at open; supports Q8_0, Q6_K, and Q4_K_M
// for DFlash 2). Shares the model's token embedding and lm_head, and needs the target's hidden states for
// every committed position, so it is attached to a session at position 0.
typedef struct ink_drafter ink_drafter;
ink_drafter *ink_drafter_open(ink_model *model, const char *path, char *err, size_t errlen);
const char *ink_drafter_kind(const ink_drafter *d);
void ink_drafter_close(ink_drafter *d);
int ink_session_set_drafter(ink_session *s, ink_drafter *d, char *err, size_t errlen);
// Drafts up to 7 tokens following `anchor`, the token at the session position (not yet fed to
// the model). Optionally returns each draft token's probability under the drafter (conf, n floats)
// and each draft row's logits (n * 200058 floats). Returns n.
int ink_draft(ink_session *s, int32_t anchor, int n, int32_t *out, float *conf, float *logits, char *err, size_t errlen);
// Candidate tree node produced by ink_draft_tree (node 0 is the anchor at depth 0, parent -1).
typedef struct {
    int32_t token, parent;
    uint32_t depth, rank;
    float conf, cum_q;
} ink_tree_node;
// Drafts a multi-branch candidate tree up to max_depth (1..7) following `anchor` in a single GPU
// pass, returning the number of nodes written into `out` (including node 0 = anchor, <= max_out).
int ink_draft_tree(ink_session *s, int32_t anchor, int max_depth, ink_tree_node *out, int max_out, char *err, size_t errlen);

// Hash-indexed variable-length Suffix Tree speculative drafter (vLLM 0.34 / SuffixDecoding style):
// Zero model weights, ~10-30 us/step, supports per-request + rolling cross-request token corpus,
// frequency-weighted continuation voting, and probability-calibrated tree expansion for ink_forward_tree.
typedef struct ink_suffix_cache ink_suffix_cache;
ink_suffix_cache *ink_suffix_new(int capacity);
void ink_suffix_free(ink_suffix_cache *sc);
void ink_suffix_reset(ink_suffix_cache *sc);
// Appends tokens to the ring corpus; set new_seq=1 to start a new sequence boundary.
void ink_suffix_add(ink_suffix_cache *sc, const int32_t *tokens, int n, int new_seq);
// Persist/restore the suffix corpus to/from disk (atomic temp+rename on save; returns >=0 tokens loaded on load, -1 on error).
int ink_suffix_save(const ink_suffix_cache *sc, const char *path);
int ink_suffix_load(ink_suffix_cache *sc, const char *path);
// Proposes a frequency-weighted, probability-calibrated candidate tree into out[0..max_out-1]
// (node 0 = anchor hist[n_hist-1], depth 0, parent -1, conf 1.0) matching hist against `local`
// (current request corpus, may be NULL) and `global` (cross-request corpus, may be NULL).
// Returns total nodes written (>= 1; 1 means no match meeting min_match).
int ink_suffix_draft_tree(const ink_suffix_cache *local, const ink_suffix_cache *global,
                          const int32_t *hist, int n_hist,
                          int max_depth, int max_out, int min_match,
                          ink_tree_node *out);

// Workspace suffix indexing: seed a suffix cache from raw text, files, or a directory tree.
struct ink_tokenizer;
typedef struct {
    int files_indexed;
    int files_skipped;
    int tokens_added;
    int total_tokens;
    int capacity;
} ink_suffix_stats;
void ink_suffix_get_stats(const ink_suffix_cache *sc, ink_suffix_stats *out);
int ink_suffix_seed_text(ink_suffix_cache *sc, const struct ink_tokenizer *tok, const char *text, size_t len);
int ink_suffix_seed_file(ink_suffix_cache *sc, const struct ink_tokenizer *tok, const char *path, size_t max_file_bytes);
int ink_suffix_seed_dir(ink_suffix_cache *sc, const struct ink_tokenizer *tok, const char *path,
                        int max_files, size_t max_file_bytes, ink_suffix_stats *stats);

// Dynamic LoRA adapters (GGUF LoRA format, repacked on load to Q8 t32 layout in RAM).
// Supports dense attention projections (q, k, v, rel, gate, sink, k_conv_proj, v_conv_proj, output)
// and MoE experts (gate, up, down). Hot-swappable per session; zero overhead when detached.
ink_lora *ink_lora_open(ink_model *model, const char *path, char *err, size_t errlen);
void ink_lora_close(ink_lora *lora);
size_t ink_lora_describe(const ink_lora *lora, char *out, size_t outlen);
int ink_session_set_lora(ink_session *s, const ink_lora *lora, float scale, char *err, size_t errlen);

// Debugging: a session buffer by name (mixed, proj, qn, rel, o, resid, y, router, act, slots, hb0..hb3, K0, V0).
const float *ink_debug_buffer(const ink_session *s, const char *name, size_t *floats);
size_t ink_microbench(ink_model *model, char *out, size_t outlen);
// Repacks weights of gguf_path into a kernel-order, 16 KB-aligned sidecar (.inkx).
// dense_bits: 8 (lossless Q8_0), 6 (6.5 bpw symmetric Q6), or 4 (5.0 bpw asymmetric Q4_1).
int ink_pack_sidecar(const char *gguf_path, const char *out_path, char *err, size_t errlen);
int ink_pack_sidecar_ex(const char *gguf_path, const char *out_path, int dense_bits, char *err, size_t errlen);
// INK_DENSE_T3 (3.125 bpw trellis) also needs the activation sizes in side_path (tools/luts/dense_act_rms.f16).
// INK_DENSE_S2 (plain 2-bit codes, 2.125 bpw) needs trained weights there instead (tools/train_dense_2bit.py export).
#define INK_DENSE_T3 31
#define INK_DENSE_S2 21
// dense_q4 (or NULL): with S2, the tensors that get 4 bits (Q4_1, from the GGUF) instead, such as "output,12-17". Numbers are layers.
// experts_path (or NULL): experts as XOR codes from tools/xor_trellis/quality.py --pack, in place of the GGUF's.
int ink_pack_sidecar_rms(const char *gguf_path, const char *out_path, int dense_bits, const char *side_path, const char *dense_q4, const char *experts_path, char *err, size_t errlen);
// Reports physical memory footprint and (when streaming is active) expert cache hit rate and SSD I/O bytes.
size_t ink_memory_report(const ink_model *model, char *out, size_t outlen);

// Prefill `tokens[0..n-1]` through the target model and extract the 4 drafter-tapped hidden states
// (visits 4, 22, 40 + final out_norm -> [n][9216] FP16 in `out_taps_f16`). If `out_argmax != NULL`,
// also writes the target model's exact greedy next-token ID for each position into `out_argmax[0..n-1]`.
int ink_extract_taps(ink_session *s, const int32_t *tokens, int n,
                     uint16_t *out_taps_f16, int32_t *out_argmax, char *err, size_t errlen);

#ifdef __cplusplus
}
#endif
