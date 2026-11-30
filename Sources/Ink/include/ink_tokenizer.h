// ink tokenizer: the byte-level BPE (o200k-style pre-tokenizer) stored in the Inkling 2 Mini GGUF.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_tokenizer ink_tokenizer;

// Reads tokenizer.ggml.{tokens,token_type,merges} from the GGUF. Only gpt2/inkling2 is supported.
ink_tokenizer *ink_tokenizer_open(const char *gguf_path, char *err, size_t errlen);
void ink_tokenizer_free(ink_tokenizer *t);
int ink_tokenizer_n_vocab(const ink_tokenizer *t);

// Encodes UTF-8 text. With parse_special, control tokens written in the text ("<|end_message|>")
// become their ids; otherwise they are encoded as plain text. Writes at most cap ids and returns
// the total count, which may exceed cap (call again with a bigger buffer).
int ink_tokenize(const ink_tokenizer *t, const char *text, size_t len, int parse_special, int32_t *out, int cap);

// The bytes a token stands for (for control tokens, their text). Pieces of multibyte characters
// may be split across tokens, so streamed output must be buffered to UTF-8 boundaries.
const char *ink_token_piece(const ink_tokenizer *t, int32_t id, size_t *len);
// 1 for control tokens (<|...|>), 0 otherwise.
int ink_token_is_control(const ink_tokenizer *t, int32_t id);
// The id of a token by its exact vocabulary string ("<|message_model|>"), or -1.
int32_t ink_token_lookup(const ink_tokenizer *t, const char *s);

#ifdef __cplusplus
}
#endif
