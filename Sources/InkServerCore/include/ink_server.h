// Embeddable Inkling 2 Mini HTTP/OpenAI server C API (used by InkServer Swift library & ink-server CLI).
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "ink.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_server ink_server;

typedef struct {
    const char *model_path;
    const char *helper_path;       // optional larger compression of the same model, for requests with "helper": true.
                                   // Only one of the two is in memory; they hand their contexts to each other
    const char *host;              // default "127.0.0.1"
    int port;                      // 0 = ephemeral OS-assigned port
    int ctx;                       // default 32768
    int slots;                     // default 4 (1..16)
    const char *name;              // default "inkling-2-mini"
    const char *dspark_path;       // optional DSpark drafter GGUF
    int spec;                      // 0 = off, >0 = draft length
    int suffix;                    // 1 = enable Suffix Tree speculative decoding
    int dense_bits;                // 0 = auto, 8/6/4/3/INK_DENSE_T3/INK_DENSE_S2, -1 = raw
    int auto_pack;                 // 1 = auto-pack .inkx sidecar
    int kv_sparse_k;               // 0 = exact dense attention
    const char *reasoning_effort;  // optional default reasoning effort
    int checkpoints;               // default 4
    const char *cache_dir;         // optional disk KV + suffix.inks dir
    uint64_t cache_max_bytes;      // default 20 GiB
    int cache_min_tokens;          // default 512
    const char *suffix_file;       // optional suffix.inks path
    const char *const *seed_dirs;  // optional directories/files to seed suffix corpus at startup
    int n_seed_dirs;
    const char *const *lora_specs; // optional "[name=]path.gguf" LoRA adapters (up to 16)
    int n_lora_specs;
    int verbose;
    int suppress_request_log;
} ink_server_config;

void ink_server_config_default(ink_server_config *cfg);

// Starts the OpenAI-compatible HTTP server on a background accept thread.
// Only one active ink_server instance per process is supported.
ink_server *ink_server_start(const ink_server_config *cfg, char *err, size_t errlen);
int ink_server_port(const ink_server *srv);
const char *ink_server_host(const ink_server *srv);

// In-process suffix seeding & stats (zero HTTP overhead).
int ink_server_seed_dir(ink_server *srv, const char *path, ink_suffix_stats *stats);
int ink_server_seed_text(ink_server *srv, const char *text, size_t len);
void ink_server_suffix_stats(ink_server *srv, ink_suffix_stats *out);

// Stops the server, joins background threads, and frees model/KV/LoRA resources.
void ink_server_stop(ink_server *srv);

// Keeps the Mac from sleeping by itself between begin and end; the display may still turn off. Calls nest, from any thread.
// The system drops it if the process exits. INK_ALLOW_SLEEP=1 turns it off.
void ink_keep_awake_begin(void);
void ink_keep_awake_end(void);

// CLI entry point for the standalone `ink-server` executable.
int ink_server_cli_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif
