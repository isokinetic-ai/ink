// Byte-level CFG structured JSON grammar engine & JSON Schema compiler for ink-server.
// Supports OpenAI response_format: {"type":"text"}, {"type":"json_object"}, and
// {"type":"json_schema","json_schema":{"name":...,"schema":{...},"strict":...}}.
// Reasoning-aware for Inkling 2 chat templates: allows unconstrained <|thought|> blocks
// and engages JSON schema constraints automatically inside <|text|> content.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "ink_tokenizer.h"
#include "json.h"

typedef struct ink_vocab_idx ink_vocab_idx;
typedef struct ink_grammar ink_grammar;

// Precomputes piece pointers, lengths, control flags, and fast plain-string token flags
// across the tokenizer vocabulary (called once at server startup).
ink_vocab_idx *ink_vocab_idx_new(const ink_tokenizer *tok);
void ink_vocab_idx_free(ink_vocab_idx *vi);

// Chat-template token IDs used to gate JSON constraints around Inkling 2's reasoning blocks.
typedef struct {
    int32_t t_model, t_think, t_text, t_end, t_eos, t_eot, t_tooljson;
    int chat;         // 1 = /v1/chat/completions, 0 = /v1/completions
    int allow_tools;  // 1 if the request also provided tools[]
    int allow_think;  // 1 if reasoning_effort > 0 (0 skips <|content_thinking|> straight to JSON)
} ink_grammar_chat_cfg;

// Compiles an OpenAI `response_format` JSON value into a grammar instance.
// Returns NULL with err[0] == '\0' when unconstrained (rf == NULL or type == "text").
// Returns NULL with a diagnostic message in `err` on invalid response_format or schema error.
ink_grammar *ink_grammar_from_response_format(const jval *rf, const ink_vocab_idx *vi,
                                              const ink_grammar_chat_cfg *cfg,
                                              char *err, size_t errlen);

void ink_grammar_free(ink_grammar *g);

// Lightweight state clone sharing the immutable compiled rule table (for speculative draft validation).
ink_grammar *ink_grammar_clone(const ink_grammar *g);

// Returns 1 if `tok` is grammatically valid in the current state, 0 otherwise.
int ink_grammar_accepts(const ink_grammar *g, int32_t tok);

// Advances the grammar state by one committed token. Returns 0 on success, -1 if rejected.
int ink_grammar_advance(ink_grammar *g, int32_t tok);

// Returns 1 when the grammar is currently in an unconstrained phase (e.g. freeform thinking
// or tool-call generation outside the JSON text block) where sampling needs no token filtering.
int ink_grammar_is_unconstrained(const ink_grammar *g);
