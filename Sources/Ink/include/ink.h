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

// Opens and validates a GGUF, maps it and builds the Metal pipelines.
ink_model *ink_model_open(const char *path, char *err, size_t errlen);
void ink_model_close(ink_model *model);
// Human-readable summary (tensor types, sizes). Returns the number of bytes written.
size_t ink_model_describe(const ink_model *model, char *out, size_t outlen);

// A decoding session: per-visit KV caches and conv states for up to max_ctx tokens.
ink_session *ink_session_new(ink_model *model, int max_ctx, char *err, size_t errlen);
void ink_session_free(ink_session *s);
void ink_session_reset(ink_session *s);
int ink_session_pos(const ink_session *s);

// Appends one token and runs the forward pass. Returns 0 on success.
int ink_decode(ink_session *s, int32_t token, char *err, size_t errlen);
// Logits (INK_VOCAB floats, softcapped, padded ids at -inf) for the last decoded token.
const float *ink_logits(const ink_session *s);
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

// Prefill: runs tokens through the model in passes of up to 512 tokens with MMA-tiled matmuls (not
// bitwise identical to decode). The last token's logits are left in ink_logits. With all_logits
// (n * INK_VOCAB floats), every token's logits are returned too (validation; 64-token passes).
int ink_prefill(ink_session *s, const int32_t *tokens, int n, float *all_logits, char *err, size_t errlen);

typedef struct {
    int generated, passes, drafted, accepted;
    double prefill_gpu_seconds, gpu_seconds, draft_gpu_seconds;   // gpu_seconds includes the others
} ink_gen_stats;
// Greedy generation from a fresh session position: prefills the prompt in batches, then decodes up
// to max_new tokens into out. With spec_k > 0, drafts up to spec_k tokens per step (with the
// session's DSpark drafter if one is attached, at most 7, otherwise by prompt lookup) and verifies
// them in one batched pass. Output is identical to plain greedy decoding either way. Stops early at any of the stop tokens. Returns the count.
int ink_generate(ink_session *s, const int32_t *prompt, int n_prompt, int32_t *out, int max_new, int spec_k,
                 const int32_t *stop, int n_stop, ink_gen_stats *stats, char *err, size_t errlen);

// DSpark drafter (a separate GGUF, e.g. dspark-Inkling-2-Mini-Q8_0.gguf). It shares the model's
// token embedding and lm_head, and needs the target's hidden states for every committed position,
// so it is attached to a session at position 0; every forward path then also feeds the drafter.
typedef struct ink_drafter ink_drafter;
ink_drafter *ink_drafter_open(ink_model *model, const char *path, char *err, size_t errlen);
void ink_drafter_close(ink_drafter *d);
int ink_session_set_drafter(ink_session *s, ink_drafter *d, char *err, size_t errlen);
// Drafts up to 7 tokens following `anchor`, the token at the session position (not yet fed to
// the model). Optionally returns each draft token's probability under the drafter (conf, n floats)
// and each draft row's logits (n * 200058 floats). Returns n.
int ink_draft(ink_session *s, int32_t anchor, int n, int32_t *out, float *conf, float *logits, char *err, size_t errlen);

// Debugging: a session buffer by name (mixed, proj, qn, rel, o, resid, y, router, act, slots, hb0..hb3, K0, V0).
const float *ink_debug_buffer(const ink_session *s, const char *name, size_t *floats);
size_t ink_microbench(ink_model *model, char *out, size_t outlen);
// Repacks expert tensors of gguf_path into a 16 KB-aligned contiguous (gate_up + down) sidecar (.inkx).
int ink_pack_sidecar(const char *gguf_path, const char *out_path, char *err, size_t errlen);
// Reports physical memory footprint and (when streaming is active) expert cache hit rate and SSD I/O bytes.
size_t ink_memory_report(const ink_model *model, char *out, size_t outlen);

#ifdef __cplusplus
}
#endif
