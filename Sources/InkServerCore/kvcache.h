// Multi-slot prompt-prefix cache for ink-server, on top of the engine's session checkpoints.
//
// Each slot owns an ink_session (slots 1..N-1 are allocated lazily when concurrent requests arrive)
// and its own in-memory checkpoints. A new request can reuse:
//   - an idle slot's live session or in-memory checkpoint (~1 ms restore),
//   - ANY slot's in-memory checkpoint via cross-session GPU blit (~4 ms, even while that slot is
//     actively decoding — great for coding subagents sharing a system prompt), or
//   - the shared on-disk .inkkv tier (10-100 ms).
// Prefill is chunked (kvcache_prefill_step) so active decoding slots keep streaming smoothly.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "ink.h"

typedef struct kvcache kvcache;

typedef struct {
    int max_slots;            // concurrent session slots (1..16)
    int max_ctx;              // context window per slot
    int max_checkpoints;      // in-memory checkpoints kept per slot (0 disables them)
    const char *dir;          // directory for .inkkv files, or NULL for no disk tier
    uint64_t max_disk_bytes;  // disk tier budget. Conversations go before shared starts (system prompt and tools),
                              // least recently used first, unless shared starts take over half the budget
    uint64_t weights_tag;     // identifies the weights beyond the GGUF (the .inkx sidecar); part of the file name
    int min_save_tokens;      // smallest state worth saving to disk
    ink_drafter *drafter;     // optional DSpark drafter attached to every slot session
} kvcache_opts;

typedef struct {
    int reused;               // prompt tokens not prefilled
    const char *source;       // "none", "session", "memory", "cross" or "disk"
    int saved;                // .inkkv files written for this request
    double restore_s, save_s, prefill_s;
} kvcache_stats;

kvcache *kvcache_new(ink_model *m, const kvcache_opts *o, char *err, size_t errlen);
void kvcache_free(kvcache *c);

// Acquires the best idle slot for prompt[0..n), restores the longest cached prefix (from the slot
// itself, another slot's checkpoint, or disk), and sets *out_at to the number of already-filled
// tokens. Returns slot index >= 0 on success, -1 if no slot is idle or on fatal error.
int kvcache_acquire(kvcache *c, const int32_t *prompt, int n, int *out_at, kvcache_stats *st,
                    char *err, size_t errlen);
int kvcache_acquire_ex(kvcache *c, const int32_t *prompt, int n, const ink_lora *lora, float lora_scale,
                       uint64_t lora_tag, int *out_at, kvcache_stats *st, char *err, size_t errlen);

// Runs up to `max_tokens` of prefill on an acquired slot (stopping at `split` to take a checkpoint
// if split is within the chunk). Advances *at. Returns 1 when prefill is complete (*at == n),
// 0 if more chunks remain, or -1 on error (resetting the slot). The final logits need only be exact within
// `window` of the best token (0 = everywhere).
int kvcache_prefill_step(kvcache *c, int slot, const int32_t *prompt, int n, int split,
                         int *at, int max_tokens, float window, kvcache_stats *st, char *err, size_t errlen);

// Returns the ink_session owned by `slot`.
ink_session *kvcache_session(kvcache *c, int slot);

// Releases `slot` back to the idle pool after generation finishes (or fails if reset != 0).
void kvcache_release(kvcache *c, int slot, int reset);

// Writes what another cache on the same directory needs to go on: the longest cached start of prompt[0..n), and every slot's
// latest context. For handing over to another compression of the model. All slots must be idle.
void kvcache_hand_over(kvcache *c, const int32_t *prompt, int n);

// A short JSON summary for /health and logs.
size_t kvcache_describe(const kvcache *c, char *out, size_t n);
