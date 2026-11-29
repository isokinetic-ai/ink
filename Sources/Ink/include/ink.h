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

#ifdef __cplusplus
}
#endif
