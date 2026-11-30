// Prompt-prefix cache for ink-server, on top of the engine's session checkpoints.
//
// Checkpoints (ink_session_checkpoint) share the session's append-only global KV, so all live ones
// lie on the session's current token path, and restoring one rewinds the session in about 1 ms.
// When a request leaves that path, the most useful checkpoints are first saved to disk as .inkkv
// files (ink_session_save), and later requests load the longest one that prefixes their prompt.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "ink.h"

typedef struct kvcache kvcache;

typedef struct {
    int max_checkpoints;      // in-memory checkpoints kept (0 disables them)
    const char *dir;          // directory for .inkkv files, or NULL for no disk tier
    uint64_t max_disk_bytes;  // disk tier budget; least recently used files go first
    int min_save_tokens;      // smallest state worth saving to disk
    int has_drafter;          // 1 when the session has a DSpark drafter attached
} kvcache_opts;

typedef struct {
    int reused;               // prompt tokens not prefilled
    const char *source;       // "none", "session", "memory" or "disk"
    int saved;                // .inkkv files written for this request
    double restore_s, save_s, prefill_s;
} kvcache_stats;

kvcache *kvcache_new(ink_model *m, ink_session *s, const kvcache_opts *o);
void kvcache_free(kvcache *c);

// Brings the session to the end of prompt[0..n), reusing the longest cached prefix, and leaves the
// logits for prompt[n-1] in ink_logits. `split` (or -1) is an earlier position worth a checkpoint of
// its own, such as the start of the last message.
int kvcache_feed(kvcache *c, const int32_t *prompt, int n, int split, kvcache_stats *st, char *err, size_t errlen);

// A short summary for /health and logs.
size_t kvcache_describe(const kvcache *c, char *out, size_t n);
