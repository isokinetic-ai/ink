// Byte-level BPE tokenizer for Inkling 2 Mini (tokenizer.ggml.model = gpt2, pre = inkling2).
// The pre-tokenizer is the o200k regex, hand-compiled below; BPE applies the GGUF merges by rank.
#include "ink_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "unicode_tables.h"

// ------------------------------------------------------------------ string hash map

typedef struct { const char *key; uint32_t len; int32_t val; } hent;
typedef struct { hent *e; uint32_t mask; } hmap;

static uint64_t fnv(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 1099511628211ull; }
    return h;
}

static int hmap_init(hmap *m, size_t n) {
    uint32_t cap = 16;
    while (cap < n * 2) cap <<= 1;
    m->e = calloc(cap, sizeof *m->e);
    m->mask = cap - 1;
    return m->e ? 0 : -1;
}

static void hmap_put(hmap *m, const char *k, uint32_t n, int32_t v) {
    for (uint32_t i = (uint32_t)fnv(k, n) & m->mask;; i = (i + 1) & m->mask) {
        hent *e = &m->e[i];
        if (!e->key) { e->key = k; e->len = n; e->val = v; return; }
        if (e->len == n && !memcmp(e->key, k, n)) return;   // keep the first (lowest rank / id)
    }
}

static int32_t hmap_get(const hmap *m, const char *k, size_t n) {
    for (uint32_t i = (uint32_t)fnv(k, n) & m->mask;; i = (i + 1) & m->mask) {
        const hent *e = &m->e[i];
        if (!e->key) return -1;
        if (e->len == n && !memcmp(e->key, k, n)) return e->val;
    }
}

// ------------------------------------------------------------------ tokenizer

struct ink_tokenizer {
    int n_vocab;
    char **tok;          // vocabulary strings (byte-level encoded), NUL-terminated
    uint32_t *tok_len;
    char **piece;        // decoded bytes
    uint32_t *piece_len;
    uint8_t *control;
    char *merge_buf;     // merges "a b" strings
    hmap vocab, merges;
    int32_t *specials;   // control token ids, longest text first
    int n_specials;
    char byte_enc[256][3];   // GPT-2 bytes_to_unicode, UTF-8
    uint8_t byte_len[256];
};

static void build_byte_map(ink_tokenizer *t, int16_t dec[512]) {
    int n = 0;
    for (int i = 0; i < 512; i++) dec[i] = -1;
    for (int b = 0; b < 256; b++) {
        int keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        int cp = keep ? b : 256 + n++;
        if (cp < 0x80) { t->byte_enc[b][0] = (char)cp; t->byte_len[b] = 1; }
        else { t->byte_enc[b][0] = (char)(0xC0 | (cp >> 6)); t->byte_enc[b][1] = (char)(0x80 | (cp & 0x3F)); t->byte_len[b] = 2; }
        dec[cp] = (int16_t)b;
    }
}

// Decodes one UTF-8 code point; returns its length (invalid bytes count as one U+FFFD).
static int utf8_dec(const uint8_t *s, size_t n, uint32_t *cp) {
    uint8_t c = s[0];
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (!len || (size_t)len > n) { *cp = 0xFFFD; return 1; }
    uint32_t v = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) { *cp = 0xFFFD; return 1; }
        v = (v << 6) | (s[i] & 0x3F);
    }
    *cp = v;
    return len;
}

static int gguf_str_array(const gguf_file *f, const char *key, const gguf_kv **out) {
    const gguf_kv *kv = gguf_find_kv(f, key);
    if (!kv || kv->type != 9 || kv->arr_type != 8) return -1;
    *out = kv;
    return 0;
}

void ink_tokenizer_free(ink_tokenizer *t) {
    if (!t) return;
    for (int i = 0; t->tok && i < t->n_vocab; i++) { free(t->tok[i]); if (t->piece) free(t->piece[i]); }
    free(t->tok); free(t->tok_len); free(t->piece); free(t->piece_len); free(t->control);
    free(t->merge_buf); free(t->vocab.e); free(t->merges.e); free(t->specials);
    free(t);
}

ink_tokenizer *ink_tokenizer_open(const char *path, char *err, size_t errlen) {
    gguf_file f;
    if (gguf_open(&f, path, err, errlen) != 0) return NULL;
    ink_tokenizer *t = calloc(1, sizeof *t);
    const gguf_kv *toks, *merges, *model = gguf_find_kv(&f, "tokenizer.ggml.model"),
                  *types = gguf_find_kv(&f, "tokenizer.ggml.token_type");
    if (!model || model->type != 8 || model->str_len != 4 || memcmp(model->str, "gpt2", 4) ||
        gguf_str_array(&f, "tokenizer.ggml.tokens", &toks) || gguf_str_array(&f, "tokenizer.ggml.merges", &merges)) {
        snprintf(err, errlen, "%s: no gpt2 BPE tokenizer in GGUF", path);
        goto fail;
    }
    int16_t dec[512];
    build_byte_map(t, dec);
    t->n_vocab = (int)toks->arr_len;
    t->tok = calloc(t->n_vocab, sizeof *t->tok);
    t->tok_len = calloc(t->n_vocab, sizeof *t->tok_len);
    t->piece = calloc(t->n_vocab, sizeof *t->piece);
    t->piece_len = calloc(t->n_vocab, sizeof *t->piece_len);
    t->control = calloc(t->n_vocab, 1);
    if (hmap_init(&t->vocab, t->n_vocab)) goto oom;
    const uint8_t *p = toks->arr_data;
    for (int i = 0; i < t->n_vocab; i++) {
        uint64_t n;
        memcpy(&n, p, 8);
        p += 8;
        t->tok[i] = malloc(n + 1);
        t->piece[i] = malloc(n + 1);
        memcpy(t->tok[i], p, n);
        t->tok[i][n] = 0;
        t->tok_len[i] = (uint32_t)n;
        p += n;
        int ctl = 0;
        if (types && types->type == 9 && (types->arr_type == 4 || types->arr_type == 5) && (uint64_t)i < types->arr_len) {
            int32_t ty;
            memcpy(&ty, types->arr_data + 4 * (size_t)i, 4);
            ctl = ty == 3 || ty == 4;   // control or user-defined
        }
        t->control[i] = (uint8_t)ctl;
        if (ctl) {
            memcpy(t->piece[i], t->tok[i], n + 1);
            t->piece_len[i] = (uint32_t)n;
            t->n_specials++;
        } else {
            uint32_t m = 0;
            for (size_t k = 0; k < n;) {
                uint32_t cp;
                k += utf8_dec((const uint8_t *)t->tok[i] + k, n - k, &cp);
                t->piece[i][m++] = cp < 512 && dec[cp] >= 0 ? (char)dec[cp] : '?';
            }
            t->piece[i][m] = 0;
            t->piece_len[i] = m;
            hmap_put(&t->vocab, t->tok[i], (uint32_t)n, i);
        }
    }
    t->specials = malloc((size_t)(t->n_specials ? t->n_specials : 1) * sizeof *t->specials);
    for (int i = 0, k = 0; i < t->n_vocab; i++) if (t->control[i]) t->specials[k++] = i;
    for (int i = 1; i < t->n_specials; i++)   // longest first, so the longest match wins
        for (int k = i; k > 0 && t->tok_len[t->specials[k]] > t->tok_len[t->specials[k - 1]]; k--) {
            int32_t x = t->specials[k]; t->specials[k] = t->specials[k - 1]; t->specials[k - 1] = x;
        }

    // Merges: "left right" -> rank, stored back to back.
    size_t total = 0;
    p = merges->arr_data;
    for (uint64_t i = 0; i < merges->arr_len; i++) { uint64_t n; memcpy(&n, p, 8); p += 8 + n; total += n + 1; }
    t->merge_buf = malloc(total);
    if (!t->merge_buf || hmap_init(&t->merges, merges->arr_len)) goto oom;
    p = merges->arr_data;
    char *w = t->merge_buf;
    for (uint64_t i = 0; i < merges->arr_len; i++) {
        uint64_t n;
        memcpy(&n, p, 8);
        p += 8;
        memcpy(w, p, n);
        w[n] = 0;
        hmap_put(&t->merges, w, (uint32_t)n, (int32_t)i);
        w += n + 1;
        p += n;
    }
    gguf_close(&f);
    return t;
oom:
    snprintf(err, errlen, "out of memory loading tokenizer");
fail:
    gguf_close(&f);
    ink_tokenizer_free(t);
    return NULL;
}

int ink_tokenizer_n_vocab(const ink_tokenizer *t) { return t->n_vocab; }

const char *ink_token_piece(const ink_tokenizer *t, int32_t id, size_t *len) {
    if (id < 0 || id >= t->n_vocab) { *len = 0; return ""; }
    *len = t->piece_len[id];
    return t->piece[id];
}

int ink_token_is_control(const ink_tokenizer *t, int32_t id) { return id >= 0 && id < t->n_vocab && t->control[id]; }

int32_t ink_token_lookup(const ink_tokenizer *t, const char *s) {
    size_t n = strlen(s);
    int32_t id = hmap_get(&t->vocab, s, n);
    if (id >= 0) return id;
    for (int k = 0; k < t->n_specials; k++) {
        int32_t sp = t->specials[k];
        if (t->tok_len[sp] == n && !memcmp(t->tok[sp], s, n)) return sp;
    }
    return -1;
}

// ------------------------------------------------------------------ pre-tokenizer (o200k regex)
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+

enum { C_OTHER = 0, C_UP = 1, C_LO = 2, C_LMO = 3, C_MARK = 4, C_NUM = 5 };

static int uni_class(uint32_t cp) {
    if (cp < 0x80) {
        if (cp >= 'A' && cp <= 'Z') return C_UP;
        if (cp >= 'a' && cp <= 'z') return C_LO;
        if (cp >= '0' && cp <= '9') return C_NUM;
        return C_OTHER;
    }
    int lo = 0, hi = (int)(sizeof ink_uni_ranges / sizeof ink_uni_ranges[0]) - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < ink_uni_ranges[mid][0]) hi = mid - 1;
        else if (cp > ink_uni_ranges[mid][1]) lo = mid + 1;
        else return (int)ink_uni_ranges[mid][2];
    }
    return C_OTHER;
}

static int is_space(uint32_t c) {
    return (c >= 9 && c <= 13) || c == ' ' || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

typedef struct { uint32_t cp; uint32_t off; uint8_t cls, sp; } uch;

#define IS_UPSET(k) ((k) == C_UP || (k) == C_LMO || (k) == C_MARK)
#define IS_LOSET(k) ((k) == C_LO || (k) == C_LMO || (k) == C_MARK)
#define IS_LETTER(k) ((k) == C_UP || (k) == C_LO || (k) == C_LMO)

static int contraction(const uch *u, int i, int n) {
    if (i + 1 >= n || u[i].cp != '\'') return 0;
    uint32_t a = u[i + 1].cp | 0x20;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if (i + 2 < n) {
        uint32_t b = u[i + 2].cp | 0x20;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
    return 0;
}

static int prefix_ok(const uch *c) { return c->cp != '\r' && c->cp != '\n' && !IS_LETTER(c->cls) && c->cls != C_NUM; }

// Length (in code points) of the pre-token starting at i.
static int pretoken(const uch *u, int i, int n) {
    // Alternatives 1 and 2 (letter words), each tried with the optional prefix and then without.
    int with_prefix = prefix_ok(&u[i]) && i + 1 < n;
    for (int alt = 1; alt <= 2; alt++) {
        for (int pre = with_prefix; pre >= 0; pre--) {
            int s = i + pre, j = s;
            while (j < n && IS_UPSET(u[j].cls)) j++;
            int e = -1;
            if (alt == 1) {
                // U* L+: backtrack U* to the longest prefix that still leaves an L+.
                for (int k = j; k >= s && e < 0; k--)
                    if (k < n && IS_LOSET(u[k].cls)) { e = k; while (e < n && IS_LOSET(u[e].cls)) e++; }
            } else if (j > s) {
                e = j;   // U+ L*
                while (e < n && IS_LOSET(u[e].cls)) e++;
            }
            if (e >= 0) return e + contraction(u, e, n) - i;
        }
    }
    // 3: \p{N}{1,3}
    if (u[i].cls == C_NUM) {
        int e = i;
        while (e < n && e - i < 3 && u[e].cls == C_NUM) e++;
        return e - i;
    }
    // 4: ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
    {
        int s = i;
        if (u[s].cp == ' ' && s + 1 < n) s++;
#define PUNCT(c) (!(c).sp && !IS_LETTER((c).cls) && (c).cls != C_NUM)
        if (PUNCT(u[s])) {
            int e = s;
            while (e < n && PUNCT(u[e])) e++;
            while (e < n && (u[e].cp == '\r' || u[e].cp == '\n' || u[e].cp == '/')) e++;
            return e - i;
        }
#undef PUNCT
    }
    if (u[i].sp) {
        int j = i;
        while (j < n && u[j].sp) j++;
        // 5: \s*[\r\n]+ — up to the last newline in the whitespace run.
        for (int k = j - 1; k >= i; k--)
            if (u[k].cp == '\r' || u[k].cp == '\n') return k + 1 - i;
        // 6: \s+(?!\S)
        if (j == n) return j - i;
        if (j - 1 > i) return j - 1 - i;
        // 7: \s+
        return j - i;
    }
    return 1;
}

// ------------------------------------------------------------------ BPE

typedef struct { int32_t *out; int cap, n; } sink;

static void emit(sink *s, int32_t id) {
    if (s->n < s->cap) s->out[s->n] = id;
    s->n++;
}

// Byte-level BPE over the bytes [b, b+n).
static void bpe_word(const ink_tokenizer *t, const uint8_t *b, size_t n, sink *out) {
    // Encode bytes into the GPT-2 alphabet; symbols are spans of this buffer.
    char stack_enc[512];
    int stack_sym[2 * 256];
    char *enc = n * 2 <= sizeof stack_enc ? stack_enc : malloc(n * 2);
    int *st = n <= 256 ? stack_sym : malloc(n * 2 * sizeof *st);   // st[2k] = offset, st[2k+1] = len
    int *ln = st + n;
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        st[i] = (int)m;
        ln[i] = t->byte_len[b[i]];
        memcpy(enc + m, t->byte_enc[b[i]], t->byte_len[b[i]]);
        m += t->byte_len[b[i]];
    }
    int32_t whole = hmap_get(&t->vocab, enc, m);
    if (whole >= 0) { emit(out, whole); goto done; }
    int ns = (int)n;
    char key[1024];
    for (;;) {
        int best = -1, best_rank = 0x7fffffff;
        for (int k = 0; k + 1 < ns; k++) {
            size_t la = (size_t)ln[k], lb = (size_t)ln[k + 1];
            if (la + lb + 1 > sizeof key) continue;
            memcpy(key, enc + st[k], la);
            key[la] = ' ';
            memcpy(key + la + 1, enc + st[k + 1], lb);
            int32_t r = hmap_get(&t->merges, key, la + lb + 1);
            if (r >= 0 && r < best_rank) { best_rank = r; best = k; }
        }
        if (best < 0) break;
        ln[best] += ln[best + 1];   // spans are contiguous in enc
        for (int k = best + 1; k + 1 < ns; k++) { st[k] = st[k + 1]; ln[k] = ln[k + 1]; }
        ns--;
    }
    for (int k = 0; k < ns; k++) {
        int32_t id = hmap_get(&t->vocab, enc + st[k], (size_t)ln[k]);
        if (id >= 0) { emit(out, id); continue; }
        // Unknown symbol: fall back to single bytes (every byte is in the vocabulary).
        for (int q = 0; q < ln[k];) {
            uint32_t cp;
            int l = utf8_dec((const uint8_t *)enc + st[k] + q, (size_t)(ln[k] - q), &cp);
            int32_t bid = hmap_get(&t->vocab, enc + st[k] + q, (size_t)l);
            if (bid >= 0) emit(out, bid);
            q += l;
        }
    }
done:
    if (enc != stack_enc) free(enc);
    if (st != stack_sym) free(st);
}

static void encode_text(const ink_tokenizer *t, const uint8_t *s, size_t len, sink *out) {
    if (!len) return;
    uch *u = malloc((len + 1) * sizeof *u);
    int n = 0;
    for (size_t i = 0; i < len;) {
        uint32_t cp;
        int l = utf8_dec(s + i, len - i, &cp);
        u[n].cp = cp;
        u[n].off = (uint32_t)i;
        u[n].cls = (uint8_t)uni_class(cp);
        u[n].sp = (uint8_t)is_space(cp);
        n++;
        i += (size_t)l;
    }
    u[n].off = (uint32_t)len;
    for (int i = 0; i < n;) {
        int l = pretoken(u, i, n);
        bpe_word(t, s + u[i].off, u[i + l].off - u[i].off, out);
        i += l;
    }
    free(u);
}

int ink_tokenize(const ink_tokenizer *t, const char *text, size_t len, int parse_special, int32_t *out, int cap) {
    sink sk = { out, cap, 0 };
    const uint8_t *s = (const uint8_t *)text;
    size_t start = 0;
    if (parse_special) {
        for (size_t i = 0; i + 1 < len; i++) {
            if (s[i] != '<' || s[i + 1] != '|') continue;
            for (int k = 0; k < t->n_specials; k++) {
                int32_t id = t->specials[k];
                size_t n = t->tok_len[id];
                if (i + n <= len && !memcmp(s + i, t->tok[id], n)) {
                    encode_text(t, s + start, i - start, &sk);
                    emit(&sk, id);
                    start = i + n;
                    i = start - 1;
                    break;
                }
            }
        }
    }
    encode_text(t, s + start, len - start, &sk);
    return sk.n;
}
