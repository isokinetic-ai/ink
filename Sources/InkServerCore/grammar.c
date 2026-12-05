// Byte-level CFG structured JSON grammar engine & JSON Schema compiler for ink-server.
#include "grammar.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ------------------------------------------------------------------ vocabulary index

enum {
    TF_ASCII_PLAIN_STR = 1 << 0, // non-empty, non-ctrl, every byte in 0x20..0x7E \ {'"', '\\'}
};

struct ink_vocab_idx {
    int n_vocab;
    const char **piece;
    uint16_t *len;
    uint8_t *is_ctrl;
    uint8_t *flags;
};

ink_vocab_idx *ink_vocab_idx_new(const ink_tokenizer *tok) {
    int n = ink_tokenizer_n_vocab(tok);
    ink_vocab_idx *vi = calloc(1, sizeof *vi);
    vi->n_vocab = n;
    vi->piece = calloc((size_t)n, sizeof *vi->piece);
    vi->len = calloc((size_t)n, sizeof *vi->len);
    vi->is_ctrl = calloc((size_t)n, sizeof *vi->is_ctrl);
    vi->flags = calloc((size_t)n, sizeof *vi->flags);
    for (int i = 0; i < n; i++) {
        size_t l = 0;
        const char *p = ink_token_piece(tok, i, &l);
        int ctrl = ink_token_is_control(tok, i);
        vi->piece[i] = p;
        vi->len[i] = l > 65535 ? 65535 : (uint16_t)l;
        vi->is_ctrl[i] = (uint8_t)(ctrl ? 1 : 0);
        if (!ctrl && l > 0) {
            int plain = 1;
            for (size_t k = 0; k < l; k++) {
                unsigned char c = (unsigned char)p[k];
                if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') { plain = 0; break; }
            }
            if (plain) vi->flags[i] |= TF_ASCII_PLAIN_STR;
        }
    }
    return vi;
}

void ink_vocab_idx_free(ink_vocab_idx *vi) {
    if (!vi) return;
    free(vi->piece);
    free(vi->len);
    free(vi->is_ctrl);
    free(vi->flags);
    free(vi);
}

// ------------------------------------------------------------------ byte-level CFG representation

typedef struct {
    uint8_t is_ref;
    uint32_t rule;
    uint64_t bm[4]; // 256-bit allowed-byte bitmap when !is_ref
} g_elem;

typedef struct {
    g_elem *el;
    uint16_t len, cap;
} g_alt;

typedef struct {
    g_alt *alts;
    uint16_t n_alts, cap_alts;
    uint8_t is_unbounded_str; // 1 iff alt 0 is [ascii_plain] followed by tail-call to self
} g_rule;

typedef struct {
    g_rule *rules;
    uint32_t n_rules, cap_rules;
    uint32_t root_rule;
    int refcnt;
    // Cached built-in primitive rule IDs (UINT32_MAX = not built yet)
    uint32_t r_ws, r_esc, r_utf8_2, r_utf8_3, r_utf8_4, r_str_char, r_str_body;
    uint32_t r_string, r_digits, r_digits_tail, r_int_core, r_integer, r_number;
    uint32_t r_boolean, r_null, r_value, r_object, r_array;
} g_prog;

static inline void bm_zero(uint64_t bm[4]) { bm[0] = bm[1] = bm[2] = bm[3] = 0; }
static inline void bm_set(uint64_t bm[4], unsigned char b) { bm[b >> 6] |= 1ull << (b & 63); }
static inline void bm_range(uint64_t bm[4], unsigned char lo, unsigned char hi) {
    for (int b = lo; b <= hi; b++) bm_set(bm, (unsigned char)b);
}
static inline int bm_test(const uint64_t bm[4], unsigned char b) {
    return (int)((bm[b >> 6] >> (b & 63)) & 1ull);
}

static g_prog *prog_new(void) {
    g_prog *p = calloc(1, sizeof *p);
    p->refcnt = 1;
    p->r_ws = p->r_esc = p->r_utf8_2 = p->r_utf8_3 = p->r_utf8_4 = UINT32_MAX;
    p->r_str_char = p->r_str_body = p->r_string = UINT32_MAX;
    p->r_digits = p->r_digits_tail = p->r_int_core = p->r_integer = p->r_number = UINT32_MAX;
    p->r_boolean = p->r_null = p->r_value = p->r_object = p->r_array = UINT32_MAX;
    return p;
}

static void prog_release(g_prog *p) {
    if (!p || --p->refcnt > 0) return;
    for (uint32_t i = 0; i < p->n_rules; i++) {
        for (uint16_t a = 0; a < p->rules[i].n_alts; a++) free(p->rules[i].alts[a].el);
        free(p->rules[i].alts);
    }
    free(p->rules);
    free(p);
}

static uint32_t prog_decl_rule(g_prog *p) {
    if (p->n_rules == p->cap_rules) {
        p->cap_rules = p->cap_rules ? p->cap_rules * 2 : 32;
        p->rules = realloc(p->rules, (size_t)p->cap_rules * sizeof *p->rules);
    }
    uint32_t id = p->n_rules++;
    memset(&p->rules[id], 0, sizeof p->rules[id]);
    return id;
}

static g_alt *rule_new_alt(g_prog *p, uint32_t rid) {
    g_rule *r = &p->rules[rid];
    if (r->n_alts == r->cap_alts) {
        r->cap_alts = r->cap_alts ? (uint16_t)(r->cap_alts * 2) : 4;
        r->alts = realloc(r->alts, (size_t)r->cap_alts * sizeof *r->alts);
    }
    g_alt *a = &r->alts[r->n_alts++];
    memset(a, 0, sizeof *a);
    return a;
}

static void alt_push_elem(g_alt *a, g_elem e) {
    if (a->len == a->cap) {
        a->cap = a->cap ? (uint16_t)(a->cap * 2) : 4;
        a->el = realloc(a->el, (size_t)a->cap * sizeof *a->el);
    }
    a->el[a->len++] = e;
}

static void alt_push_ref(g_alt *a, uint32_t rid) {
    g_elem e;
    memset(&e, 0, sizeof e);
    e.is_ref = 1;
    e.rule = rid;
    alt_push_elem(a, e);
}

static void alt_push_bm(g_alt *a, const uint64_t bm[4]) {
    g_elem e;
    memset(&e, 0, sizeof e);
    memcpy(e.bm, bm, sizeof e.bm);
    alt_push_elem(a, e);
}

static void alt_push_byte(g_alt *a, unsigned char b) {
    uint64_t bm[4];
    bm_zero(bm);
    bm_set(bm, b);
    alt_push_bm(a, bm);
}

static void alt_push_lit(g_alt *a, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) alt_push_byte(a, (unsigned char)s[i]);
}

// ------------------------------------------------------------------ built-in JSON CFG primitives

static uint32_t get_ws(g_prog *p) {
    if (p->r_ws != UINT32_MAX) return p->r_ws;
    // Unambiguous LL(1) chain allowing 0..24 JSON whitespace bytes ([ \t\n\r]).
    uint64_t ws_bm[4];
    bm_zero(ws_bm);
    bm_set(ws_bm, ' '); bm_set(ws_bm, '\t'); bm_set(ws_bm, '\n'); bm_set(ws_bm, '\r');
    uint32_t cur = prog_decl_rule(p);
    rule_new_alt(p, cur); // empty
    for (int k = 0; k < 24; k++) {
        uint32_t nxt = prog_decl_rule(p);
        g_alt *a1 = rule_new_alt(p, nxt);
        alt_push_bm(a1, ws_bm);
        alt_push_ref(a1, cur);
        rule_new_alt(p, nxt); // empty
        cur = nxt;
    }
    p->r_ws = cur;
    return cur;
}

static void ensure_utf8_rules(g_prog *p) {
    if (p->r_utf8_2 != UINT32_MAX) return;
    uint64_t cont[4], b2[4], b3_1[4], b3_2[4], b3_3[4], b4_1[4], b4_2[4], b4_3[4];
    bm_zero(cont); bm_range(cont, 0x80, 0xBF);
    bm_zero(b2); bm_range(b2, 0xC2, 0xDF);

    p->r_utf8_2 = prog_decl_rule(p);
    { g_alt *a = rule_new_alt(p, p->r_utf8_2); alt_push_bm(a, b2); alt_push_bm(a, cont); }

    p->r_utf8_3 = prog_decl_rule(p);
    bm_zero(b3_1); bm_range(b3_1, 0xA0, 0xBF);
    bm_zero(b3_2); bm_range(b3_2, 0xE1, 0xEC); bm_range(b3_2, 0xEE, 0xEF);
    bm_zero(b3_3); bm_range(b3_3, 0x80, 0x9F);
    { g_alt *a = rule_new_alt(p, p->r_utf8_3); alt_push_byte(a, 0xE0); alt_push_bm(a, b3_1); alt_push_bm(a, cont); }
    { g_alt *a = rule_new_alt(p, p->r_utf8_3); alt_push_bm(a, b3_2); alt_push_bm(a, cont); alt_push_bm(a, cont); }
    { g_alt *a = rule_new_alt(p, p->r_utf8_3); alt_push_byte(a, 0xED); alt_push_bm(a, b3_3); alt_push_bm(a, cont); }

    p->r_utf8_4 = prog_decl_rule(p);
    bm_zero(b4_1); bm_range(b4_1, 0x90, 0xBF);
    bm_zero(b4_2); bm_range(b4_2, 0xF1, 0xF3);
    bm_zero(b4_3); bm_range(b4_3, 0x80, 0x8F);
    { g_alt *a = rule_new_alt(p, p->r_utf8_4); alt_push_byte(a, 0xF0); alt_push_bm(a, b4_1); alt_push_bm(a, cont); alt_push_bm(a, cont); }
    { g_alt *a = rule_new_alt(p, p->r_utf8_4); alt_push_bm(a, b4_2); alt_push_bm(a, cont); alt_push_bm(a, cont); alt_push_bm(a, cont); }
    { g_alt *a = rule_new_alt(p, p->r_utf8_4); alt_push_byte(a, 0xF4); alt_push_bm(a, b4_3); alt_push_bm(a, cont); alt_push_bm(a, cont); }
}

static uint32_t get_esc(g_prog *p) {
    if (p->r_esc != UINT32_MAX) return p->r_esc;
    p->r_esc = prog_decl_rule(p);
    uint64_t simple[4], hex[4];
    bm_zero(simple);
    const char *sc = "\"\\/bfnrt";
    for (int i = 0; sc[i]; i++) bm_set(simple, (unsigned char)sc[i]);
    bm_zero(hex); bm_range(hex, '0', '9'); bm_range(hex, 'a', 'f'); bm_range(hex, 'A', 'F');
    { g_alt *a = rule_new_alt(p, p->r_esc); alt_push_bm(a, simple); }
    {
        g_alt *a = rule_new_alt(p, p->r_esc);
        alt_push_byte(a, 'u');
        for (int k = 0; k < 4; k++) alt_push_bm(a, hex);
    }
    return p->r_esc;
}

static void make_ascii_plain_bm(uint64_t bm[4]) {
    bm_zero(bm);
    bm_range(bm, 0x20, 0x7E);
    bm['"' >> 6] &= ~(1ull << ('"' & 63));
    bm['\\' >> 6] &= ~(1ull << ('\\' & 63));
}

static uint32_t get_str_char(g_prog *p) {
    if (p->r_str_char != UINT32_MAX) return p->r_str_char;
    ensure_utf8_rules(p);
    uint32_t esc = get_esc(p);
    p->r_str_char = prog_decl_rule(p);
    uint64_t plain[4];
    make_ascii_plain_bm(plain);
    { g_alt *a = rule_new_alt(p, p->r_str_char); alt_push_bm(a, plain); }
    { g_alt *a = rule_new_alt(p, p->r_str_char); alt_push_byte(a, '\\'); alt_push_ref(a, esc); }
    { g_alt *a = rule_new_alt(p, p->r_str_char); alt_push_ref(a, p->r_utf8_2); }
    { g_alt *a = rule_new_alt(p, p->r_str_char); alt_push_ref(a, p->r_utf8_3); }
    { g_alt *a = rule_new_alt(p, p->r_str_char); alt_push_ref(a, p->r_utf8_4); }
    return p->r_str_char;
}

static uint32_t get_str_body(g_prog *p) {
    if (p->r_str_body != UINT32_MAX) return p->r_str_body;
    ensure_utf8_rules(p);
    uint32_t esc = get_esc(p);
    uint32_t r = prog_decl_rule(p);
    p->r_str_body = r;
    p->rules[r].is_unbounded_str = 1;
    uint64_t plain[4];
    make_ascii_plain_bm(plain);
    // Alt 0 MUST be [ascii_plain] followed by tail-call to self (used by TF_ASCII_PLAIN_STR shortcut).
    { g_alt *a = rule_new_alt(p, r); alt_push_bm(a, plain); alt_push_ref(a, r); }
    { g_alt *a = rule_new_alt(p, r); alt_push_byte(a, '\\'); alt_push_ref(a, esc); alt_push_ref(a, r); }
    { g_alt *a = rule_new_alt(p, r); alt_push_ref(a, p->r_utf8_2); alt_push_ref(a, r); }
    { g_alt *a = rule_new_alt(p, r); alt_push_ref(a, p->r_utf8_3); alt_push_ref(a, r); }
    { g_alt *a = rule_new_alt(p, r); alt_push_ref(a, p->r_utf8_4); alt_push_ref(a, r); }
    rule_new_alt(p, r); // empty
    return r;
}

static uint32_t get_string(g_prog *p) {
    if (p->r_string != UINT32_MAX) return p->r_string;
    uint32_t body = get_str_body(p);
    p->r_string = prog_decl_rule(p);
    g_alt *a = rule_new_alt(p, p->r_string);
    alt_push_byte(a, '"');
    alt_push_ref(a, body);
    alt_push_byte(a, '"');
    return p->r_string;
}

static uint32_t get_digits(g_prog *p) {
    if (p->r_digits != UINT32_MAX) return p->r_digits;
    uint64_t dig[4];
    bm_zero(dig); bm_range(dig, '0', '9');
    uint32_t tail = prog_decl_rule(p);
    p->r_digits_tail = tail;
    { g_alt *a = rule_new_alt(p, tail); alt_push_bm(a, dig); alt_push_ref(a, tail); }
    rule_new_alt(p, tail);
    p->r_digits = prog_decl_rule(p);
    { g_alt *a = rule_new_alt(p, p->r_digits); alt_push_bm(a, dig); alt_push_ref(a, tail); }
    return p->r_digits;
}

static uint32_t get_integer(g_prog *p) {
    if (p->r_integer != UINT32_MAX) return p->r_integer;
    get_digits(p);
    uint64_t nz[4];
    bm_zero(nz); bm_range(nz, '1', '9');
    p->r_int_core = prog_decl_rule(p);
    { g_alt *a = rule_new_alt(p, p->r_int_core); alt_push_byte(a, '0'); }
    { g_alt *a = rule_new_alt(p, p->r_int_core); alt_push_bm(a, nz); alt_push_ref(a, p->r_digits_tail); }
    p->r_integer = prog_decl_rule(p);
    { g_alt *a = rule_new_alt(p, p->r_integer); alt_push_byte(a, '-'); alt_push_ref(a, p->r_int_core); }
    { g_alt *a = rule_new_alt(p, p->r_integer); alt_push_ref(a, p->r_int_core); }
    return p->r_integer;
}

static uint32_t get_number(g_prog *p) {
    if (p->r_number != UINT32_MAX) return p->r_number;
    uint32_t r_int = get_integer(p);
    uint32_t r_dig = get_digits(p);
    uint32_t frac = prog_decl_rule(p);
    { g_alt *a = rule_new_alt(p, frac); alt_push_byte(a, '.'); alt_push_ref(a, r_dig); }
    rule_new_alt(p, frac);
    uint32_t sign = prog_decl_rule(p);
    { uint64_t bm[4]; bm_zero(bm); bm_set(bm, '+'); bm_set(bm, '-'); g_alt *a = rule_new_alt(p, sign); alt_push_bm(a, bm); }
    rule_new_alt(p, sign);
    uint32_t ex = prog_decl_rule(p);
    {
        uint64_t bm[4]; bm_zero(bm); bm_set(bm, 'e'); bm_set(bm, 'E');
        g_alt *a = rule_new_alt(p, ex);
        alt_push_bm(a, bm); alt_push_ref(a, sign); alt_push_ref(a, r_dig);
    }
    rule_new_alt(p, ex);
    p->r_number = prog_decl_rule(p);
    { g_alt *a = rule_new_alt(p, p->r_number); alt_push_ref(a, r_int); alt_push_ref(a, frac); alt_push_ref(a, ex); }
    return p->r_number;
}

static uint32_t get_boolean(g_prog *p) {
    if (p->r_boolean != UINT32_MAX) return p->r_boolean;
    p->r_boolean = prog_decl_rule(p);
    { g_alt *a = rule_new_alt(p, p->r_boolean); alt_push_lit(a, "true", 4); }
    { g_alt *a = rule_new_alt(p, p->r_boolean); alt_push_lit(a, "false", 5); }
    return p->r_boolean;
}

static uint32_t get_null(g_prog *p) {
    if (p->r_null != UINT32_MAX) return p->r_null;
    p->r_null = prog_decl_rule(p);
    { g_alt *a = rule_new_alt(p, p->r_null); alt_push_lit(a, "null", 4); }
    return p->r_null;
}

static uint32_t get_value(g_prog *p);

static uint32_t get_object(g_prog *p) {
    if (p->r_object != UINT32_MAX) return p->r_object;
    p->r_object = prog_decl_rule(p);
    uint32_t ws = get_ws(p);
    uint32_t str = get_string(p);
    uint32_t val = get_value(p);
    uint32_t kv = prog_decl_rule(p);
    {
        g_alt *a = rule_new_alt(p, kv);
        alt_push_ref(a, str); alt_push_ref(a, ws); alt_push_byte(a, ':'); alt_push_ref(a, ws); alt_push_ref(a, val);
    }
    uint32_t tail = prog_decl_rule(p);
    {
        g_alt *a = rule_new_alt(p, tail);
        alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); alt_push_ref(a, kv); alt_push_ref(a, tail);
    }
    rule_new_alt(p, tail);
    { g_alt *a = rule_new_alt(p, p->r_object); alt_push_byte(a, '{'); alt_push_ref(a, ws); alt_push_byte(a, '}'); }
    {
        g_alt *a = rule_new_alt(p, p->r_object);
        alt_push_byte(a, '{'); alt_push_ref(a, ws); alt_push_ref(a, kv); alt_push_ref(a, tail); alt_push_ref(a, ws); alt_push_byte(a, '}');
    }
    return p->r_object;
}

static uint32_t get_array(g_prog *p) {
    if (p->r_array != UINT32_MAX) return p->r_array;
    p->r_array = prog_decl_rule(p);
    uint32_t ws = get_ws(p);
    uint32_t val = get_value(p);
    uint32_t tail = prog_decl_rule(p);
    {
        g_alt *a = rule_new_alt(p, tail);
        alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); alt_push_ref(a, val); alt_push_ref(a, tail);
    }
    rule_new_alt(p, tail);
    { g_alt *a = rule_new_alt(p, p->r_array); alt_push_byte(a, '['); alt_push_ref(a, ws); alt_push_byte(a, ']'); }
    {
        g_alt *a = rule_new_alt(p, p->r_array);
        alt_push_byte(a, '['); alt_push_ref(a, ws); alt_push_ref(a, val); alt_push_ref(a, tail); alt_push_ref(a, ws); alt_push_byte(a, ']');
    }
    return p->r_array;
}

static uint32_t get_value(g_prog *p) {
    if (p->r_value != UINT32_MAX) return p->r_value;
    p->r_value = prog_decl_rule(p);
    uint32_t r_obj = get_object(p);
    uint32_t r_arr = get_array(p);
    uint32_t r_str = get_string(p);
    uint32_t r_num = get_number(p);
    uint32_t r_bool = get_boolean(p);
    uint32_t r_null = get_null(p);
    uint32_t all[6] = { r_obj, r_arr, r_str, r_num, r_bool, r_null };
    for (int i = 0; i < 6; i++) {
        g_alt *a = rule_new_alt(p, p->r_value);
        alt_push_ref(a, all[i]);
    }
    return p->r_value;
}

// Unambiguous LL(1) chain matching 0..max_k occurrences of `elem_rule`.
static uint32_t build_opt_chain(g_prog *p, uint32_t elem_rule, int max_k) {
    uint32_t cur = prog_decl_rule(p);
    rule_new_alt(p, cur); // empty
    for (int k = 0; k < max_k; k++) {
        uint32_t nxt = prog_decl_rule(p);
        g_alt *a = rule_new_alt(p, nxt);
        alt_push_ref(a, elem_rule);
        alt_push_ref(a, cur);
        rule_new_alt(p, nxt); // empty
        cur = nxt;
    }
    return cur;
}

// ------------------------------------------------------------------ regex -> JSON-string CFG compiler

typedef struct {
    g_prog *p;
    const char *s;
    size_t i, n;
    char *err;
    size_t errlen;
} re_ctx;

// Emits a single-character rule matching any byte in `bm` (for ASCII 0..127), properly JSON-escaped.
// If `allow_non_ascii` is set, also permits valid 2/3/4-byte UTF-8 sequences.
static uint32_t re_emit_charclass(g_prog *p, const uint64_t bm[4], int allow_non_ascii) {
    uint32_t r = prog_decl_rule(p);
    uint64_t plain[4];
    bm_zero(plain);
    for (int b = 0x20; b <= 0x7E; b++) {
        if (b == '"' || b == '\\') continue;
        if (bm_test(bm, (unsigned char)b)) bm_set(plain, (unsigned char)b);
    }
    if (plain[0] || plain[1] || plain[2] || plain[3]) {
        g_alt *a = rule_new_alt(p, r);
        alt_push_bm(a, plain);
    }
    if (bm_test(bm, '"'))  { g_alt *a = rule_new_alt(p, r); alt_push_lit(a, "\\\"", 2); }
    if (bm_test(bm, '\\')) { g_alt *a = rule_new_alt(p, r); alt_push_lit(a, "\\\\", 2); }
    if (bm_test(bm, '\n')) { g_alt *a = rule_new_alt(p, r); alt_push_lit(a, "\\n", 2); }
    if (bm_test(bm, '\r')) { g_alt *a = rule_new_alt(p, r); alt_push_lit(a, "\\r", 2); }
    if (bm_test(bm, '\t')) { g_alt *a = rule_new_alt(p, r); alt_push_lit(a, "\\t", 2); }
    if (bm_test(bm, '\b')) { g_alt *a = rule_new_alt(p, r); alt_push_lit(a, "\\b", 2); }
    if (bm_test(bm, '\f')) { g_alt *a = rule_new_alt(p, r); alt_push_lit(a, "\\f", 2); }
    if (allow_non_ascii) {
        ensure_utf8_rules(p);
        { g_alt *a = rule_new_alt(p, r); alt_push_ref(a, p->r_utf8_2); }
        { g_alt *a = rule_new_alt(p, r); alt_push_ref(a, p->r_utf8_3); }
        { g_alt *a = rule_new_alt(p, r); alt_push_ref(a, p->r_utf8_4); }
    }
    return r;
}

static void re_add_shorthand(uint64_t bm[4], int *non_ascii, char c) {
    switch (c) {
        case 'd': bm_range(bm, '0', '9'); break;
        case 'D':
            bm_range(bm, 0x09, 0x0D); bm_range(bm, 0x20, '0' - 1); bm_range(bm, '9' + 1, 0x7E);
            *non_ascii = 1; break;
        case 'w': bm_range(bm, 'a', 'z'); bm_range(bm, 'A', 'Z'); bm_range(bm, '0', '9'); bm_set(bm, '_'); break;
        case 'W': {
            uint64_t w[4]; bm_zero(w);
            bm_range(w, 'a', 'z'); bm_range(w, 'A', 'Z'); bm_range(w, '0', '9'); bm_set(w, '_');
            for (int b = 0x20; b <= 0x7E; b++) if (!bm_test(w, (unsigned char)b)) bm_set(bm, (unsigned char)b);
            bm_set(bm, '\t'); bm_set(bm, '\n'); bm_set(bm, '\r');
            *non_ascii = 1; break;
        }
        case 's': bm_set(bm, ' '); bm_set(bm, '\t'); bm_set(bm, '\n'); bm_set(bm, '\r'); bm_set(bm, '\f'); break;
        case 'S': bm_range(bm, 0x21, 0x7E); *non_ascii = 1; break;
        case 'n': bm_set(bm, '\n'); break;
        case 'r': bm_set(bm, '\r'); break;
        case 't': bm_set(bm, '\t'); break;
        case 'f': bm_set(bm, '\f'); break;
        case 'b': bm_set(bm, '\b'); break;
        default:  bm_set(bm, (unsigned char)c); break;
    }
}

static uint32_t re_parse_expr(re_ctx *rc, int depth);

static uint32_t re_parse_class(re_ctx *rc) {
    rc->i++; // skip '['
    int neg = 0;
    if (rc->i < rc->n && rc->s[rc->i] == '^') { neg = 1; rc->i++; }
    uint64_t bm[4];
    bm_zero(bm);
    int non_ascii = 0, first = 1;
    while (rc->i < rc->n && (first || rc->s[rc->i] != ']')) {
        first = 0;
        unsigned char c1 = 0;
        int is_shorthand = 0;
        if (rc->s[rc->i] == '\\' && rc->i + 1 < rc->n) {
            char e = rc->s[rc->i + 1];
            rc->i += 2;
            if (e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 's' || e == 'S') {
                re_add_shorthand(bm, &non_ascii, e);
                is_shorthand = 1;
            } else {
                c1 = e == 'n' ? '\n' : e == 'r' ? '\r' : e == 't' ? '\t' : e == 'f' ? '\f' : (unsigned char)e;
            }
        } else {
            c1 = (unsigned char)rc->s[rc->i++];
        }
        if (is_shorthand) continue;
        if (rc->i + 1 < rc->n && rc->s[rc->i] == '-' && rc->s[rc->i + 1] != ']') {
            rc->i++; // skip '-'
            unsigned char c2;
            if (rc->s[rc->i] == '\\' && rc->i + 1 < rc->n) {
                char e = rc->s[rc->i + 1];
                rc->i += 2;
                c2 = e == 'n' ? '\n' : e == 'r' ? '\r' : e == 't' ? '\t' : (unsigned char)e;
            } else {
                c2 = (unsigned char)rc->s[rc->i++];
            }
            if (c1 <= c2) bm_range(bm, c1, c2);
        } else {
            bm_set(bm, c1);
        }
    }
    if (rc->i >= rc->n || rc->s[rc->i] != ']') {
        snprintf(rc->err, rc->errlen, "unterminated [...] in schema pattern");
        return UINT32_MAX;
    }
    rc->i++; // skip ']'
    if (neg) {
        uint64_t inv[4];
        bm_zero(inv);
        for (int b = 0x20; b <= 0x7E; b++) if (!bm_test(bm, (unsigned char)b)) bm_set(inv, (unsigned char)b);
        if (!bm_test(bm, '\t')) bm_set(inv, '\t');
        if (!bm_test(bm, '\n')) bm_set(inv, '\n');
        if (!bm_test(bm, '\r')) bm_set(inv, '\r');
        memcpy(bm, inv, sizeof bm);
        non_ascii = !non_ascii;
    }
    return re_emit_charclass(rc->p, bm, non_ascii);
}

static uint32_t re_parse_atom(re_ctx *rc, int depth) {
    if (depth > 32) { snprintf(rc->err, rc->errlen, "schema pattern nesting too deep"); return UINT32_MAX; }
    if (rc->i >= rc->n) return UINT32_MAX;
    char c = rc->s[rc->i];
    if (c == '(') {
        rc->i++;
        if (rc->i + 1 < rc->n && rc->s[rc->i] == '?' && rc->s[rc->i + 1] == ':') rc->i += 2;
        uint32_t sub = re_parse_expr(rc, depth + 1);
        if (sub == UINT32_MAX) return UINT32_MAX;
        if (rc->i >= rc->n || rc->s[rc->i] != ')') {
            snprintf(rc->err, rc->errlen, "unterminated '(' in schema pattern");
            return UINT32_MAX;
        }
        rc->i++;
        return sub;
    }
    if (c == '[') return re_parse_class(rc);
    if (c == '.') {
        rc->i++;
        uint64_t bm[4];
        bm_zero(bm);
        bm_range(bm, 0x20, 0x7E);
        bm_set(bm, '\t');
        return re_emit_charclass(rc->p, bm, 1);
    }
    if (c == '\\') {
        rc->i++;
        if (rc->i >= rc->n) { snprintf(rc->err, rc->errlen, "trailing '\\' in schema pattern"); return UINT32_MAX; }
        char e = rc->s[rc->i++];
        uint64_t bm[4];
        bm_zero(bm);
        int non_ascii = 0;
        re_add_shorthand(bm, &non_ascii, e);
        return re_emit_charclass(rc->p, bm, non_ascii);
    }
    // Literal character (handle multi-byte UTF-8 directly)
    unsigned char b0 = (unsigned char)rc->s[rc->i];
    if (b0 >= 0x80) {
        int ulen = (b0 >> 5) == 6 ? 2 : (b0 >> 4) == 14 ? 3 : (b0 >> 3) == 30 ? 4 : 1;
        if (rc->i + (size_t)ulen > rc->n) ulen = (int)(rc->n - rc->i);
        uint32_t r = prog_decl_rule(rc->p);
        g_alt *a = rule_new_alt(rc->p, r);
        alt_push_lit(a, rc->s + rc->i, (size_t)ulen);
        rc->i += (size_t)ulen;
        return r;
    }
    rc->i++;
    uint64_t bm[4];
    bm_zero(bm);
    bm_set(bm, b0);
    return re_emit_charclass(rc->p, bm, 0);
}

static uint32_t re_parse_branch(re_ctx *rc, int depth) {
    uint32_t r = prog_decl_rule(rc->p);
    g_alt *seq = rule_new_alt(rc->p, r);
    while (rc->i < rc->n && rc->s[rc->i] != '|' && rc->s[rc->i] != ')') {
        if (rc->s[rc->i] == '^' || rc->s[rc->i] == '$') { rc->i++; continue; }
        uint32_t atom = re_parse_atom(rc, depth);
        if (atom == UINT32_MAX) return UINT32_MAX;
        // Quantifier?
        if (rc->i < rc->n && (rc->s[rc->i] == '*' || rc->s[rc->i] == '+' || rc->s[rc->i] == '?' || rc->s[rc->i] == '{')) {
            char q = rc->s[rc->i];
            int min_r = 0, max_r = -1; // max_r == -1 means unbounded
            if (q == '*') { rc->i++; min_r = 0; max_r = -1; }
            else if (q == '+') { rc->i++; min_r = 1; max_r = -1; }
            else if (q == '?') { rc->i++; min_r = 0; max_r = 1; }
            else if (q == '{') {
                size_t save = rc->i;
                rc->i++;
                int m = 0, has_m = 0;
                while (rc->i < rc->n && isdigit((unsigned char)rc->s[rc->i])) { m = m * 10 + (rc->s[rc->i++] - '0'); has_m = 1; }
                int mx = m;
                if (has_m && rc->i < rc->n && rc->s[rc->i] == ',') {
                    rc->i++;
                    if (rc->i < rc->n && rc->s[rc->i] == '}') { mx = -1; }
                    else {
                        mx = 0;
                        while (rc->i < rc->n && isdigit((unsigned char)rc->s[rc->i])) mx = mx * 10 + (rc->s[rc->i++] - '0');
                    }
                }
                if (has_m && rc->i < rc->n && rc->s[rc->i] == '}') {
                    rc->i++;
                    if (m > 64) m = 64;
                    if (mx > 64) mx = 64;
                    if (mx >= 0 && mx < m) mx = m;
                    min_r = m; max_r = mx;
                } else {
                    // Not a valid {m,n} quantifier; treat '{' as literal next iteration
                    rc->i = save;
                    min_r = 1; max_r = 1;
                }
            }
            if (rc->i < rc->n && rc->s[rc->i] == '?' && (q == '*' || q == '+' || q == '?' || q == '{'))
                rc->i++; // strip lazy modifier '?'
            // Note: rule_new_alt / prog_decl_rule may realloc p->rules, so refresh `seq` via indices!
            for (int k = 0; k < min_r; k++) alt_push_ref(&rc->p->rules[r].alts[0], atom);
            if (max_r < 0) {
                uint32_t star = prog_decl_rule(rc->p);
                { g_alt *a = rule_new_alt(rc->p, star); alt_push_ref(a, atom); alt_push_ref(a, star); }
                rule_new_alt(rc->p, star);
                alt_push_ref(&rc->p->rules[r].alts[0], star);
            } else if (max_r > min_r) {
                uint32_t opt = build_opt_chain(rc->p, atom, max_r - min_r);
                alt_push_ref(&rc->p->rules[r].alts[0], opt);
            }
            (void)seq;
        } else {
            alt_push_ref(&rc->p->rules[r].alts[0], atom);
        }
    }
    return r;
}

static uint32_t re_parse_expr(re_ctx *rc, int depth) {
    uint32_t b0 = re_parse_branch(rc, depth);
    if (b0 == UINT32_MAX) return UINT32_MAX;
    if (rc->i >= rc->n || rc->s[rc->i] != '|') return b0;
    uint32_t r = prog_decl_rule(rc->p);
    { g_alt *a = rule_new_alt(rc->p, r); alt_push_ref(a, b0); }
    while (rc->i < rc->n && rc->s[rc->i] == '|') {
        rc->i++;
        uint32_t bi = re_parse_branch(rc, depth);
        if (bi == UINT32_MAX) return UINT32_MAX;
        g_alt *a = rule_new_alt(rc->p, r);
        alt_push_ref(a, bi);
    }
    return r;
}

static uint32_t compile_regex_string(g_prog *p, const char *pat, size_t len, char *err, size_t errlen) {
    int anch_start = len > 0 && pat[0] == '^';
    int anch_end = len > 0 && pat[len - 1] == '$' && (len < 2 || pat[len - 2] != '\\');
    const char *s = pat + (anch_start ? 1 : 0);
    size_t n = len - (anch_start ? 1 : 0) - (anch_end ? 1 : 0);
    re_ctx rc = { p, s, 0, n, err, errlen };
    uint32_t body = re_parse_expr(&rc, 0);
    if (body == UINT32_MAX) return UINT32_MAX;
    if (rc.i != rc.n) {
        snprintf(err, errlen, "unexpected '%c' in schema pattern", rc.s[rc.i]);
        return UINT32_MAX;
    }
    uint32_t r = prog_decl_rule(p);
    uint32_t sb = (!anch_start || !anch_end) ? get_str_body(p) : UINT32_MAX;
    g_alt *a = rule_new_alt(p, r);
    alt_push_byte(a, '"');
    if (!anch_start) alt_push_ref(a, sb);
    alt_push_ref(a, body);
    if (!anch_end) alt_push_ref(a, sb);
    alt_push_byte(a, '"');
    return r;
}

// ------------------------------------------------------------------ JSON Schema -> CFG compiler

typedef struct {
    char *ref;
    uint32_t rule;
} ref_ent;

typedef struct {
    g_prog *p;
    const jval *root;
    ref_ent *refs;
    size_t n_refs, cap_refs;
    char *err;
    size_t errlen;
} sc_ctx;

static const jval *resolve_ptr(const jval *root, const char *ref) {
    if (!ref || ref[0] != '#') return NULL;
    if (ref[1] == '\0') return root;
    if (ref[1] != '/') return NULL;
    const jval *cur = root;
    const char *p = ref + 2;
    while (*p && cur) {
        const char *slash = strchr(p, '/');
        size_t len = slash ? (size_t)(slash - p) : strlen(p);
        // Unescape JSON Pointer ~1 -> / and ~0 -> ~
        char key[256];
        size_t k = 0;
        for (size_t i = 0; i < len && k + 1 < sizeof key; i++) {
            if (p[i] == '~' && i + 1 < len && (p[i + 1] == '0' || p[i + 1] == '1')) {
                key[k++] = p[i + 1] == '1' ? '/' : '~';
                i++;
            } else {
                key[k++] = p[i];
            }
        }
        key[k] = 0;
        if (cur->t == J_OBJ) {
            cur = json_get(cur, key);
        } else if (cur->t == J_ARR) {
            char *end = NULL;
            long idx = strtol(key, &end, 10);
            cur = (end && *end == 0 && idx >= 0 && (size_t)idx < cur->n) ? cur->items[idx] : NULL;
        } else {
            return NULL;
        }
        if (!slash) break;
        p = slash + 1;
    }
    return cur;
}

static uint32_t compile_literal(g_prog *p, const jval *v) {
    uint32_t r = prog_decl_rule(p);
    if (!v || v->t == J_NULL) { g_alt *a = rule_new_alt(p, r); alt_push_lit(a, "null", 4); return r; }
    if (v->t == J_BOOL) { g_alt *a = rule_new_alt(p, r); alt_push_lit(a, v->b ? "true" : "false", v->b ? 4 : 5); return r; }
    if (v->t == J_NUM || v->t == J_STR) {
        sbuf b = {0};
        json_write(&b, v, 0);
        g_alt *a = rule_new_alt(p, r);
        alt_push_lit(a, b.p, b.n);
        sb_free(&b);
        return r;
    }
    uint32_t ws = get_ws(p);
    if (v->t == J_ARR) {
        uint32_t *subs = malloc((v->n ? v->n : 1) * sizeof *subs);
        for (size_t i = 0; i < v->n; i++) subs[i] = compile_literal(p, v->items[i]);
        g_alt *a = rule_new_alt(p, r);
        alt_push_byte(a, '[');
        alt_push_ref(a, ws);
        for (size_t i = 0; i < v->n; i++) {
            if (i) { alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); }
            alt_push_ref(a, subs[i]);
        }
        alt_push_ref(a, ws);
        alt_push_byte(a, ']');
        free(subs);
        return r;
    }
    if (v->t == J_OBJ) {
        uint32_t *subs = malloc((v->n ? v->n : 1) * sizeof *subs);
        for (size_t i = 0; i < v->n; i++) subs[i] = compile_literal(p, v->items[i]);
        g_alt *a = rule_new_alt(p, r);
        alt_push_byte(a, '{');
        alt_push_ref(a, ws);
        for (size_t i = 0; i < v->n; i++) {
            if (i) { alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); }
            sbuf kb = {0};
            sb_json_str(&kb, v->keys[i], strlen(v->keys[i]));
            alt_push_lit(a, kb.p, kb.n);
            sb_free(&kb);
            alt_push_ref(a, ws); alt_push_byte(a, ':'); alt_push_ref(a, ws);
            alt_push_ref(a, subs[i]);
        }
        alt_push_ref(a, ws);
        alt_push_byte(a, '}');
        free(subs);
        return r;
    }
    return get_value(p);
}

static uint32_t compile_schema(sc_ctx *sc, const jval *s, int depth);

static uint32_t compile_string_schema(sc_ctx *sc, const jval *s) {
    const jval *pat = json_get(s, "pattern");
    if (pat && pat->t == J_STR)
        return compile_regex_string(sc->p, pat->str, pat->len, sc->err, sc->errlen);
    const char *fmt = json_str(json_get(s, "format"), NULL);
    if (fmt) {
        const char *fpat = NULL;
        if (!strcmp(fmt, "date")) fpat = "^[0-9]{4}-[0-9]{2}-[0-9]{2}$";
        else if (!strcmp(fmt, "time")) fpat = "^[0-9]{2}:[0-9]{2}:[0-9]{2}(\\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})?$";
        else if (!strcmp(fmt, "date-time")) fpat = "^[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt ][0-9]{2}:[0-9]{2}:[0-9]{2}(\\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})$";
        else if (!strcmp(fmt, "uuid")) fpat = "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$";
        else if (!strcmp(fmt, "email")) fpat = "^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$";
        else if (!strcmp(fmt, "ipv4")) fpat = "^[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}$";
        else if (!strcmp(fmt, "uri")) fpat = "^[a-zA-Z][a-zA-Z0-9+.-]*://[^\\s\"\\\\]+$";
        if (fpat) return compile_regex_string(sc->p, fpat, strlen(fpat), sc->err, sc->errlen);
    }
    const jval *mn = json_get(s, "minLength"), *mx = json_get(s, "maxLength");
    int has_mn = mn && mn->t == J_NUM && mn->num > 0;
    int has_mx = mx && mx->t == J_NUM && mx->num >= 0;
    if (has_mn || has_mx) {
        int lo = has_mn ? (int)mn->num : 0;
        int hi = has_mx ? (int)mx->num : -1;
        if (lo > 128) lo = 128;
        if (hi >= 0 && hi > 128) hi = 128;
        if (hi >= 0 && hi < lo) { snprintf(sc->err, sc->errlen, "maxLength < minLength"); return UINT32_MAX; }
        uint32_t ch = get_str_char(sc->p);
        uint32_t tail = hi < 0 ? get_str_body(sc->p) : build_opt_chain(sc->p, ch, hi - lo);
        uint32_t r = prog_decl_rule(sc->p);
        g_alt *a = rule_new_alt(sc->p, r);
        alt_push_byte(a, '"');
        for (int k = 0; k < lo; k++) alt_push_ref(a, ch);
        alt_push_ref(a, tail);
        alt_push_byte(a, '"');
        return r;
    }
    return get_string(sc->p);
}

static uint32_t compile_array_schema(sc_ctx *sc, const jval *s, int depth) {
    uint32_t ws = get_ws(sc->p);
    const jval *pitems = json_get(s, "prefixItems");
    const jval *items = json_get(s, "items");
    const jval *mn = json_get(s, "minItems"), *mx = json_get(s, "maxItems");
    int lo = (mn && mn->t == J_NUM && mn->num > 0) ? (int)mn->num : 0;
    int hi = (mx && mx->t == J_NUM && mx->num >= 0) ? (int)mx->num : -1;
    if (lo > 64) lo = 64;
    if (hi >= 0 && hi > 64) hi = 64;
    if (hi >= 0 && hi < lo) { snprintf(sc->err, sc->errlen, "maxItems < minItems"); return UINT32_MAX; }

    // Tuple / prefixItems
    if (pitems && pitems->t == J_ARR && pitems->n > 0) {
        size_t np = pitems->n;
        uint32_t *prules = malloc(np * sizeof *prules);
        for (size_t i = 0; i < np; i++) {
            prules[i] = compile_schema(sc, pitems->items[i], depth + 1);
            if (prules[i] == UINT32_MAX) { free(prules); return UINT32_MAX; }
        }
        int allow_extra = !(items && items->t == J_BOOL && !items->b);
        uint32_t extra_r = UINT32_MAX;
        if (allow_extra) {
            extra_r = (items && items->t == J_OBJ) ? compile_schema(sc, items, depth + 1) : get_value(sc->p);
            if (extra_r == UINT32_MAX) { free(prules); return UINT32_MAX; }
        }
        // Build unambiguous chain for positions 0..np then extra items
        uint32_t tail_had1 = prog_decl_rule(sc->p);
        uint32_t tail_had0 = prog_decl_rule(sc->p);
        if (allow_extra && (hi < 0 || (size_t)hi > np)) {
            uint32_t sep_ex = prog_decl_rule(sc->p);
            { g_alt *a = rule_new_alt(sc->p, sep_ex); alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); alt_push_ref(a, extra_r); }
            uint32_t rep;
            if (hi < 0) {
                rep = prog_decl_rule(sc->p);
                { g_alt *a = rule_new_alt(sc->p, rep); alt_push_ref(a, sep_ex); alt_push_ref(a, rep); }
                rule_new_alt(sc->p, rep);
            } else {
                rep = build_opt_chain(sc->p, sep_ex, hi - (int)np);
            }
            { g_alt *a = rule_new_alt(sc->p, tail_had1); alt_push_ref(a, rep); alt_push_ref(a, ws); alt_push_byte(a, ']'); }
            { g_alt *a = rule_new_alt(sc->p, tail_had0); alt_push_ref(a, ws); alt_push_byte(a, ']'); }
        } else {
            { g_alt *a = rule_new_alt(sc->p, tail_had1); alt_push_ref(a, ws); alt_push_byte(a, ']'); }
            { g_alt *a = rule_new_alt(sc->p, tail_had0); alt_push_ref(a, ws); alt_push_byte(a, ']'); }
        }
        uint32_t cur0 = tail_had0, cur1 = tail_had1;
        for (size_t i = np; i-- > 0;) {
            int req = (int)i < lo || (lo == 0 && !allow_extra && hi < 0); // tuple: allow optional suffix unless minItems
            if (lo == 0 && !mn) req = 1; // standard OpenAI tuple expects all prefixItems
            uint32_t n0 = prog_decl_rule(sc->p), n1 = prog_decl_rule(sc->p);
            { g_alt *a = rule_new_alt(sc->p, n0); alt_push_ref(a, prules[i]); alt_push_ref(a, cur1); }
            { g_alt *a = rule_new_alt(sc->p, n1); alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); alt_push_ref(a, prules[i]); alt_push_ref(a, cur1); }
            if (!req) {
                { g_alt *a = rule_new_alt(sc->p, n0); alt_push_ref(a, cur0); }
                { g_alt *a = rule_new_alt(sc->p, n1); alt_push_ref(a, cur1); }
            }
            cur0 = n0; cur1 = n1;
        }
        free(prules);
        uint32_t r = prog_decl_rule(sc->p);
        { g_alt *a = rule_new_alt(sc->p, r); alt_push_byte(a, '['); alt_push_ref(a, ws); alt_push_ref(a, cur0); }
        return r;
    }

    if (items && items->t == J_BOOL && !items->b) hi = 0;
    uint32_t elem = (items && items->t == J_OBJ) ? compile_schema(sc, items, depth + 1) : get_value(sc->p);
    if (elem == UINT32_MAX) return UINT32_MAX;

    if (hi == 0) {
        uint32_t r = prog_decl_rule(sc->p);
        g_alt *a = rule_new_alt(sc->p, r);
        alt_push_byte(a, '['); alt_push_ref(a, ws); alt_push_byte(a, ']');
        return r;
    }
    uint32_t sep_elem = prog_decl_rule(sc->p);
    { g_alt *a = rule_new_alt(sc->p, sep_elem); alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); alt_push_ref(a, elem); }

    uint32_t r = prog_decl_rule(sc->p);
    if (lo == 0) {
        // Empty array option
        g_alt *ae = rule_new_alt(sc->p, r);
        alt_push_byte(ae, '['); alt_push_ref(ae, ws); alt_push_byte(ae, ']');
    }
    // Non-empty array: 1st elem + (lo-1) required sep_elems + optional/unbounded tail
    int first_req = lo > 1 ? lo - 1 : 0;
    int max_extra = hi < 0 ? -1 : (hi - (lo > 1 ? lo : 1));
    uint32_t tail;
    if (max_extra < 0) {
        tail = prog_decl_rule(sc->p);
        { g_alt *a = rule_new_alt(sc->p, tail); alt_push_ref(a, sep_elem); alt_push_ref(a, tail); }
        rule_new_alt(sc->p, tail);
    } else {
        tail = build_opt_chain(sc->p, sep_elem, max_extra);
    }
    g_alt *a = rule_new_alt(sc->p, r);
    alt_push_byte(a, '['); alt_push_ref(a, ws); alt_push_ref(a, elem);
    for (int k = 0; k < first_req; k++) alt_push_ref(a, sep_elem);
    alt_push_ref(a, tail); alt_push_ref(a, ws); alt_push_byte(a, ']');
    return r;
}

static int key_is_required(const jval *req_arr, const char *key) {
    if (!req_arr || req_arr->t != J_ARR) return 0;
    for (size_t i = 0; i < req_arr->n; i++)
        if (req_arr->items[i]->t == J_STR && !strcmp(req_arr->items[i]->str, key)) return 1;
    return 0;
}

typedef struct {
    const char *key;
    const jval *schema;
    int required;
} prop_spec;

static uint32_t compile_object_props(sc_ctx *sc, const prop_spec *props, size_t n_props,
                                     const jval *addl, int depth) {
    uint32_t ws = get_ws(sc->p);
    int allow_addl = 1;
    uint32_t addl_val = UINT32_MAX;
    if (addl && addl->t == J_BOOL) allow_addl = addl->b;
    else if (addl && addl->t == J_OBJ) {
        allow_addl = 1;
        addl_val = compile_schema(sc, addl, depth + 1);
        if (addl_val == UINT32_MAX) return UINT32_MAX;
    }
    if (allow_addl && addl_val == UINT32_MAX) addl_val = get_value(sc->p);

    // Precompile each named property into a rule `"key" ws : ws val`.
    uint32_t *krules = malloc((n_props ? n_props : 1) * sizeof *krules);
    for (size_t i = 0; i < n_props; i++) {
        uint32_t vr = props[i].schema ? compile_schema(sc, props[i].schema, depth + 1) : get_value(sc->p);
        if (vr == UINT32_MAX) { free(krules); return UINT32_MAX; }
        uint32_t kr = prog_decl_rule(sc->p);
        sbuf kb = {0};
        sb_json_str(&kb, props[i].key, strlen(props[i].key));
        g_alt *a = rule_new_alt(sc->p, kr);
        alt_push_lit(a, kb.p, kb.n);
        sb_free(&kb);
        alt_push_ref(a, ws); alt_push_byte(a, ':'); alt_push_ref(a, ws); alt_push_ref(a, vr);
        krules[i] = kr;
    }

    // End of property chain: either `ws '}'` (if !allow_addl) or zero or more additional k:v pairs then `ws '}'`.
    uint32_t cur0 = prog_decl_rule(sc->p);
    uint32_t cur1 = prog_decl_rule(sc->p);
    if (!allow_addl) {
        { g_alt *a = rule_new_alt(sc->p, cur0); alt_push_ref(a, ws); alt_push_byte(a, '}'); }
        { g_alt *a = rule_new_alt(sc->p, cur1); alt_push_ref(a, ws); alt_push_byte(a, '}'); }
    } else {
        uint32_t str = get_string(sc->p);
        uint32_t ekv = prog_decl_rule(sc->p);
        { g_alt *a = rule_new_alt(sc->p, ekv); alt_push_ref(a, str); alt_push_ref(a, ws); alt_push_byte(a, ':'); alt_push_ref(a, ws); alt_push_ref(a, addl_val); }
        uint32_t etail = prog_decl_rule(sc->p);
        { g_alt *a = rule_new_alt(sc->p, etail); alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); alt_push_ref(a, ekv); alt_push_ref(a, etail); }
        { g_alt *a = rule_new_alt(sc->p, etail); alt_push_ref(a, ws); alt_push_byte(a, '}'); }
        // cur0: '}' | ekv etail
        { g_alt *a = rule_new_alt(sc->p, cur0); alt_push_ref(a, ws); alt_push_byte(a, '}'); }
        { g_alt *a = rule_new_alt(sc->p, cur0); alt_push_ref(a, ekv); alt_push_ref(a, etail); }
        // cur1: '}' | ',' ekv etail
        { g_alt *a = rule_new_alt(sc->p, cur1); alt_push_ref(a, ws); alt_push_byte(a, '}'); }
        { g_alt *a = rule_new_alt(sc->p, cur1); alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); alt_push_ref(a, ekv); alt_push_ref(a, etail); }
    }

    // Walk properties backward to build the unambiguous had0/had1 chain.
    for (size_t i = n_props; i-- > 0;) {
        uint32_t n0 = prog_decl_rule(sc->p);
        uint32_t n1 = prog_decl_rule(sc->p);
        { g_alt *a = rule_new_alt(sc->p, n0); alt_push_ref(a, krules[i]); alt_push_ref(a, cur1); }
        { g_alt *a = rule_new_alt(sc->p, n1); alt_push_ref(a, ws); alt_push_byte(a, ','); alt_push_ref(a, ws); alt_push_ref(a, krules[i]); alt_push_ref(a, cur1); }
        if (!props[i].required) {
            { g_alt *a = rule_new_alt(sc->p, n0); alt_push_ref(a, cur0); }
            { g_alt *a = rule_new_alt(sc->p, n1); alt_push_ref(a, cur1); }
        }
        cur0 = n0;
        cur1 = n1;
    }
    free(krules);

    uint32_t r = prog_decl_rule(sc->p);
    { g_alt *a = rule_new_alt(sc->p, r); alt_push_byte(a, '{'); alt_push_ref(a, ws); alt_push_ref(a, cur0); }
    return r;
}

static uint32_t compile_object_schema(sc_ctx *sc, const jval *s, int depth) {
    const jval *props_obj = json_get(s, "properties");
    const jval *req_arr = json_get(s, "required");
    const jval *addl = json_get(s, "additionalProperties");

    size_t n_props = 0;
    prop_spec *specs = NULL;
    if (props_obj && props_obj->t == J_OBJ && props_obj->n > 0) {
        specs = calloc(props_obj->n + (req_arr && req_arr->t == J_ARR ? req_arr->n : 0), sizeof *specs);
        for (size_t i = 0; i < props_obj->n; i++) {
            specs[n_props].key = props_obj->keys[i];
            specs[n_props].schema = props_obj->items[i];
            specs[n_props].required = key_is_required(req_arr, props_obj->keys[i]);
            n_props++;
        }
    }
    // Include any `required` keys not listed in `properties`.
    if (req_arr && req_arr->t == J_ARR) {
        if (!specs && req_arr->n > 0) specs = calloc(req_arr->n, sizeof *specs);
        for (size_t i = 0; i < req_arr->n; i++) {
            if (req_arr->items[i]->t != J_STR) continue;
            const char *k = req_arr->items[i]->str;
            int found = 0;
            for (size_t j = 0; j < n_props; j++) if (!strcmp(specs[j].key, k)) { found = 1; break; }
            if (!found) {
                specs[n_props].key = k;
                specs[n_props].schema = NULL;
                specs[n_props].required = 1;
                n_props++;
            }
        }
    }
    if (n_props == 0 && (!addl || (addl->t == J_BOOL && addl->b))) {
        free(specs);
        return get_object(sc->p);
    }
    uint32_t r = compile_object_props(sc, specs, n_props, addl, depth);
    free(specs);
    return r;
}

static uint32_t compile_typed_schema(sc_ctx *sc, const jval *s, const char *type, int depth) {
    if (!strcmp(type, "null")) return get_null(sc->p);
    if (!strcmp(type, "boolean")) return get_boolean(sc->p);
    if (!strcmp(type, "integer")) return get_integer(sc->p);
    if (!strcmp(type, "number")) return get_number(sc->p);
    if (!strcmp(type, "string")) return compile_string_schema(sc, s);
    if (!strcmp(type, "array")) return compile_array_schema(sc, s, depth);
    if (!strcmp(type, "object")) return compile_object_schema(sc, s, depth);
    snprintf(sc->err, sc->errlen, "unsupported JSON Schema type: %s", type);
    return UINT32_MAX;
}

static uint32_t compile_schema(sc_ctx *sc, const jval *s, int depth) {
    if (depth > 64) { snprintf(sc->err, sc->errlen, "JSON Schema nesting too deep"); return UINT32_MAX; }
    if (!s || (s->t == J_BOOL && s->b)) return get_value(sc->p);
    if (s->t == J_BOOL && !s->b) { snprintf(sc->err, sc->errlen, "unsatisfiable false JSON Schema"); return UINT32_MAX; }
    if (s->t != J_OBJ) { snprintf(sc->err, sc->errlen, "JSON Schema node must be an object or boolean"); return UINT32_MAX; }

    // 1. $ref (cached before compiling target so recursive schemas work cleanly)
    const jval *ref = json_get(s, "$ref");
    if (ref && ref->t == J_STR) {
        for (size_t i = 0; i < sc->n_refs; i++)
            if (!strcmp(sc->refs[i].ref, ref->str)) return sc->refs[i].rule;
        const jval *target = resolve_ptr(sc->root, ref->str);
        if (!target) { snprintf(sc->err, sc->errlen, "unresolved JSON Schema $ref: %s", ref->str); return UINT32_MAX; }
        if (target == s) { snprintf(sc->err, sc->errlen, "direct cyclic $ref: %s", ref->str); return UINT32_MAX; }
        uint32_t ph = prog_decl_rule(sc->p);
        if (sc->n_refs == sc->cap_refs) {
            sc->cap_refs = sc->cap_refs ? sc->cap_refs * 2 : 8;
            sc->refs = realloc(sc->refs, sc->cap_refs * sizeof *sc->refs);
        }
        sc->refs[sc->n_refs++] = (ref_ent){ strdup(ref->str), ph };
        uint32_t body = compile_schema(sc, target, depth + 1);
        if (body == UINT32_MAX) return UINT32_MAX;
        g_alt *a = rule_new_alt(sc->p, ph);
        alt_push_ref(a, body);
        return ph;
    }

    // 2. const / enum
    const jval *cnst = json_get(s, "const");
    if (cnst) return compile_literal(sc->p, cnst);
    const jval *en = json_get(s, "enum");
    if (en && en->t == J_ARR) {
        if (en->n == 0) { snprintf(sc->err, sc->errlen, "empty enum in JSON Schema"); return UINT32_MAX; }
        uint32_t r = prog_decl_rule(sc->p);
        for (size_t i = 0; i < en->n; i++) {
            uint32_t lit = compile_literal(sc->p, en->items[i]);
            g_alt *a = rule_new_alt(sc->p, r);
            alt_push_ref(a, lit);
        }
        return r;
    }

    // 3. anyOf / oneOf
    const jval *anyof = json_get(s, "anyOf");
    if (!anyof) anyof = json_get(s, "oneOf");
    if (anyof && anyof->t == J_ARR && anyof->n > 0) {
        uint32_t r = prog_decl_rule(sc->p);
        for (size_t i = 0; i < anyof->n; i++) {
            uint32_t br = compile_schema(sc, anyof->items[i], depth + 1);
            if (br == UINT32_MAX) return UINT32_MAX;
            g_alt *a = rule_new_alt(sc->p, r);
            alt_push_ref(a, br);
        }
        return r;
    }

    // 4. allOf (single branch unwrap, or object property/required merge)
    const jval *allof = json_get(s, "allOf");
    if (allof && allof->t == J_ARR && allof->n > 0) {
        if (allof->n == 1) return compile_schema(sc, allof->items[0], depth + 1);
        size_t cap = 16, np = 0;
        prop_spec *specs = calloc(cap, sizeof *specs);
        const jval *addl = json_get(s, "additionalProperties");
        for (size_t k = 0; k < allof->n; k++) {
            const jval *sub = allof->items[k];
            if (sub->t == J_OBJ && json_get(sub, "$ref") && json_get(sub, "$ref")->t == J_STR)
                sub = resolve_ptr(sc->root, json_get(sub, "$ref")->str);
            if (!sub || sub->t != J_OBJ) { free(specs); snprintf(sc->err, sc->errlen, "allOf branch must resolve to an object schema"); return UINT32_MAX; }
            const jval *po = json_get(sub, "properties");
            const jval *ra = json_get(sub, "required");
            const jval *ad = json_get(sub, "additionalProperties");
            if (ad && !addl) addl = ad;
            if (po && po->t == J_OBJ) {
                for (size_t i = 0; i < po->n; i++) {
                    int found = -1;
                    for (size_t j = 0; j < np; j++) if (!strcmp(specs[j].key, po->keys[i])) { found = (int)j; break; }
                    if (found >= 0) {
                        specs[found].schema = po->items[i];
                        if (key_is_required(ra, po->keys[i])) specs[found].required = 1;
                    } else {
                        if (np == cap) { cap *= 2; specs = realloc(specs, cap * sizeof *specs); }
                        specs[np++] = (prop_spec){ po->keys[i], po->items[i], key_is_required(ra, po->keys[i]) };
                    }
                }
            }
            if (ra && ra->t == J_ARR) {
                for (size_t i = 0; i < ra->n; i++) {
                    if (ra->items[i]->t != J_STR) continue;
                    int found = -1;
                    for (size_t j = 0; j < np; j++) if (!strcmp(specs[j].key, ra->items[i]->str)) { found = (int)j; break; }
                    if (found >= 0) specs[found].required = 1;
                    else {
                        if (np == cap) { cap *= 2; specs = realloc(specs, cap * sizeof *specs); }
                        specs[np++] = (prop_spec){ ra->items[i]->str, NULL, 1 };
                    }
                }
            }
        }
        uint32_t r = compile_object_props(sc, specs, np, addl, depth + 1);
        free(specs);
        return r;
    }

    // 5. type (string or union array of strings like ["string", "null"])
    const jval *tp = json_get(s, "type");
    if (tp && tp->t == J_STR) return compile_typed_schema(sc, s, tp->str, depth);
    if (tp && tp->t == J_ARR && tp->n > 0) {
        uint32_t r = prog_decl_rule(sc->p);
        for (size_t i = 0; i < tp->n; i++) {
            if (tp->items[i]->t != J_STR) { snprintf(sc->err, sc->errlen, "type array elements must be strings"); return UINT32_MAX; }
            uint32_t br = compile_typed_schema(sc, s, tp->items[i]->str, depth + 1);
            if (br == UINT32_MAX) return UINT32_MAX;
            g_alt *a = rule_new_alt(sc->p, r);
            alt_push_ref(a, br);
        }
        return r;
    }

    // 6. Implicit type inference from schema keywords
    if (json_get(s, "properties") || json_get(s, "required") || json_get(s, "additionalProperties"))
        return compile_object_schema(sc, s, depth);
    if (json_get(s, "items") || json_get(s, "prefixItems") || json_get(s, "minItems") || json_get(s, "maxItems"))
        return compile_array_schema(sc, s, depth);
    if (json_get(s, "pattern") || json_get(s, "format") || json_get(s, "minLength") || json_get(s, "maxLength"))
        return compile_string_schema(sc, s);

    return get_value(sc->p);
}

// ------------------------------------------------------------------ pushdown stack-set runtime

#define MAX_STACK_DEPTH 64
#define MAX_STACKS 256

typedef struct {
    uint32_t rule;
    uint16_t alt;
    uint16_t pos;
} g_frame;

typedef struct {
    uint16_t len;
    uint64_t hash;
    g_frame f[MAX_STACK_DEPTH];
} g_stack;

typedef struct {
    g_stack *s;
    int n, cap;
} g_set;

static inline void stack_copy(g_stack *dst, const g_stack *src) {
    dst->len = src->len;
    dst->hash = src->hash;
    if (src->len) memcpy(dst->f, src->f, (size_t)src->len * sizeof *src->f);
}

static uint64_t stack_hash(const g_stack *st) {
    uint64_t h = 1469598103934665603ull ^ st->len;
    for (uint16_t i = 0; i < st->len; i++) {
        uint64_t v = ((uint64_t)st->f[i].rule << 32) | ((uint64_t)st->f[i].alt << 16) | st->f[i].pos;
        h ^= v;
        h *= 1099511628211ull;
    }
    return h;
}

static int stack_eq(const g_stack *a, const g_stack *b) {
    if (a->hash != b->hash || a->len != b->len) return 0;
    return a->len == 0 || !memcmp(a->f, b->f, (size_t)a->len * sizeof *a->f);
}

static void set_free(g_set *gs) { free(gs->s); gs->s = NULL; gs->n = gs->cap = 0; }

static int set_contains(const g_set *gs, const g_stack *st) {
    for (int i = 0; i < gs->n; i++) if (stack_eq(&gs->s[i], st)) return 1;
    return 0;
}

static void set_push_unique(g_set *gs, const g_stack *st) {
    if (gs->n >= MAX_STACKS || set_contains(gs, st)) return;
    if (gs->n == gs->cap) {
        gs->cap = gs->cap ? gs->cap * 2 : 8;
        gs->s = realloc(gs->s, (size_t)gs->cap * sizeof *gs->s);
    }
    stack_copy(&gs->s[gs->n++], st);
}

static void set_clone(g_set *dst, const g_set *src) {
    dst->n = src->n;
    dst->cap = src->n ? src->n : 8;
    dst->s = malloc((size_t)dst->cap * sizeof *dst->s);
    for (int i = 0; i < src->n; i++) stack_copy(&dst->s[i], &src->s[i]);
}

// Expands all non-terminal G_REF frames in `in` into terminal-ready or empty stacks in `out`.
// Uses tail-call optimization (TCO) so recursive rules stay O(nesting depth), and a seen-set
// to guarantee termination and deduplication.
static void expand_set(const g_prog *p, const g_set *in, g_set *out) {
    g_set work = {0}, seen = {0};
    out->n = 0;
    for (int i = 0; i < in->n; i++) {
        g_stack st;
        stack_copy(&st, &in->s[i]);
        st.hash = stack_hash(&st);
        set_push_unique(&seen, &st);
        if (work.n == work.cap) {
            work.cap = work.cap ? work.cap * 2 : 8;
            work.s = realloc(work.s, (size_t)work.cap * sizeof *work.s);
        }
        stack_copy(&work.s[work.n++], &st);
    }
    int wi = 0;
    while (wi < work.n) {
        g_stack st;
        stack_copy(&st, &work.s[wi++]);
        while (st.len > 0) {
            g_frame top = st.f[st.len - 1];
            const g_alt *alt = &p->rules[top.rule].alts[top.alt];
            if (top.pos >= alt->len) st.len--;
            else break;
        }
        if (st.len == 0) {
            st.hash = stack_hash(&st);
            set_push_unique(out, &st);
            continue;
        }
        g_frame top = st.f[st.len - 1];
        const g_alt *alt = &p->rules[top.rule].alts[top.alt];
        const g_elem *el = &alt->el[top.pos];
        if (!el->is_ref) {
            st.hash = stack_hash(&st);
            set_push_unique(out, &st);
            continue;
        }
        const g_rule *tr = &p->rules[el->rule];
        int is_tail = (top.pos + 1 == alt->len);
        for (uint16_t a = 0; a < tr->n_alts; a++) {
            g_stack cand;
            stack_copy(&cand, &st);
            if (is_tail) {
                cand.f[cand.len - 1] = (g_frame){ el->rule, a, 0 };
            } else {
                if (cand.len >= MAX_STACK_DEPTH) continue;
                cand.f[cand.len - 1].pos++;
                cand.f[cand.len++] = (g_frame){ el->rule, a, 0 };
            }
            cand.hash = stack_hash(&cand);
            if (!set_contains(&seen, &cand)) {
                set_push_unique(&seen, &cand);
                if (work.n < MAX_STACKS * 4) {
                    if (work.n == work.cap) {
                        work.cap = work.cap ? work.cap * 2 : 8;
                        work.s = realloc(work.s, (size_t)work.cap * sizeof *work.s);
                    }
                    stack_copy(&work.s[work.n++], &cand);
                }
            }
        }
    }
    set_free(&work);
    set_free(&seen);
}

static void step_byte(const g_prog *p, const g_set *in, unsigned char b, g_set *out) {
    g_set next = {0};
    for (int i = 0; i < in->n; i++) {
        const g_stack *st = &in->s[i];
        if (st->len == 0) continue;
        g_frame top = st->f[st->len - 1];
        const g_elem *el = &p->rules[top.rule].alts[top.alt].el[top.pos];
        if (!el->is_ref && bm_test(el->bm, b)) {
            g_stack adv;
            stack_copy(&adv, st);
            adv.f[adv.len - 1].pos++;
            adv.hash = stack_hash(&adv);
            set_push_unique(&next, &adv);
        }
    }
    expand_set(p, &next, out);
    set_free(&next);
}

// ------------------------------------------------------------------ ink_grammar chat + CFG state

enum { GM_IDLE = 0, GM_HEAD, GM_THINK, GM_TOOL, GM_TEXT, GM_DONE };

struct ink_grammar {
    g_prog *prog;
    const ink_vocab_idx *vi;
    ink_grammar_chat_cfg cfg;
    int mode;
    int thought_done;
    int tool_done;
    g_set ss;
    uint64_t first_bm[4];
    int can_stop;
    int in_unbounded_str;
};

static void refresh_cache(ink_grammar *g) {
    bm_zero(g->first_bm);
    g->can_stop = 0;
    g->in_unbounded_str = 0;
    for (int i = 0; i < g->ss.n; i++) {
        const g_stack *st = &g->ss.s[i];
        if (st->len == 0) {
            g->can_stop = 1;
        } else {
            g_frame top = st->f[st->len - 1];
            const g_rule *r = &g->prog->rules[top.rule];
            const g_elem *el = &r->alts[top.alt].el[top.pos];
            for (int k = 0; k < 4; k++) g->first_bm[k] |= el->bm[k];
            if (r->is_unbounded_str && top.alt == 0 && top.pos == 0) g->in_unbounded_str = 1;
        }
    }
}

static void init_cfg_state(ink_grammar *g) {
    g_set seed = {0};
    const g_rule *rr = &g->prog->rules[g->prog->root_rule];
    for (uint16_t a = 0; a < rr->n_alts; a++) {
        g_stack st;
        st.len = 1;
        st.f[0] = (g_frame){ g->prog->root_rule, a, 0 };
        st.hash = stack_hash(&st);
        set_push_unique(&seed, &st);
    }
    expand_set(g->prog, &seed, &g->ss);
    set_free(&seed);
    refresh_cache(g);
}

// ------------------------------------------------------------------ public API

ink_grammar *ink_grammar_from_response_format(const jval *rf, const ink_vocab_idx *vi,
                                              const ink_grammar_chat_cfg *cfg,
                                              char *err, size_t errlen) {
    if (err && errlen) err[0] = '\0';
    if (!rf || rf->t == J_NULL) return NULL;
    if (rf->t != J_OBJ) { snprintf(err, errlen, "response_format must be an object"); return NULL; }
    const char *type = json_str(json_get(rf, "type"), NULL);
    if (!type) { snprintf(err, errlen, "response_format.type must be a string"); return NULL; }
    if (!strcmp(type, "text")) return NULL;

    g_prog *p = prog_new();
    uint32_t body = UINT32_MAX;
    if (!strcmp(type, "json_object")) {
        body = get_object(p);
    } else if (!strcmp(type, "json_schema")) {
        const jval *js = json_get(rf, "json_schema");
        const jval *schema = (js && js->t == J_OBJ) ? json_get(js, "schema") : json_get(rf, "schema");
        if (!schema || (schema->t != J_OBJ && schema->t != J_BOOL)) {
            prog_release(p);
            snprintf(err, errlen, "response_format.json_schema.schema must be a JSON Schema object");
            return NULL;
        }
        sc_ctx sc = { p, schema, NULL, 0, 0, err, errlen };
        body = compile_schema(&sc, schema, 0);
        for (size_t i = 0; i < sc.n_refs; i++) free(sc.refs[i].ref);
        free(sc.refs);
        if (body == UINT32_MAX) {
            if (err && errlen && !err[0]) snprintf(err, errlen, "failed to compile JSON Schema");
            prog_release(p);
            return NULL;
        }
    } else {
        prog_release(p);
        snprintf(err, errlen, "unsupported response_format.type: %s (expected text, json_object, or json_schema)", type);
        return NULL;
    }

    // Wrap root schema with optional leading/trailing JSON whitespace.
    uint32_t ws = get_ws(p);
    p->root_rule = prog_decl_rule(p);
    { g_alt *a = rule_new_alt(p, p->root_rule); alt_push_ref(a, ws); alt_push_ref(a, body); alt_push_ref(a, ws); }

    ink_grammar *g = calloc(1, sizeof *g);
    g->prog = p;
    g->vi = vi;
    g->cfg = *cfg;
    g->mode = cfg->chat ? GM_IDLE : GM_TEXT;
    init_cfg_state(g);
    return g;
}

void ink_grammar_free(ink_grammar *g) {
    if (!g) return;
    set_free(&g->ss);
    prog_release(g->prog);
    free(g);
}

ink_grammar *ink_grammar_clone(const ink_grammar *g) {
    if (!g) return NULL;
    ink_grammar *c = calloc(1, sizeof *c);
    *c = *g;
    c->prog->refcnt++;
    set_clone(&c->ss, &g->ss);
    return c;
}

int ink_grammar_is_unconstrained(const ink_grammar *g) {
    return !g;
}

int ink_grammar_accepts(const ink_grammar *g, int32_t tok) {
    if (!g) return 1;
    if (tok < 0 || tok >= g->vi->n_vocab) return 0;
    const ink_grammar_chat_cfg *c = &g->cfg;
    int ctrl = g->vi->is_ctrl[tok];

    switch (g->mode) {
        case GM_IDLE:
            if (tok == c->t_model) return 1;
            if (c->allow_tools && g->tool_done && (tok == c->t_eos || tok == c->t_eot)) return 1;
            return 0;
        case GM_HEAD:
            if (tok == c->t_text) return 1;
            if (c->allow_think && !g->thought_done && tok == c->t_think) return 1;
            if (c->allow_tools && (tok == c->t_tooljson || !ctrl)) return 1;
            return 0;
        case GM_THINK:
            return !ctrl || tok == c->t_end;
        case GM_TOOL:
            return !ctrl || tok == c->t_end;
        case GM_DONE:
            return tok == c->t_eos || tok == c->t_eot;
        case GM_TEXT:
            if (ctrl) {
                if (!g->can_stop) return 0;
                if (c->chat && tok == c->t_end) return 1;
                return tok == c->t_eos || tok == c->t_eot;
            }
            break;
    }

    // GM_TEXT normal token: fast-path checks before byte-stepping.
    uint16_t len = g->vi->len[tok];
    if (len == 0) return 0;
    const unsigned char *p = (const unsigned char *)g->vi->piece[tok];
    if (!bm_test(g->first_bm, p[0])) return 0;
    if (g->in_unbounded_str && (g->vi->flags[tok] & TF_ASCII_PLAIN_STR)) return 1;

    // Exact byte-by-byte verification on a temporary copy of the stack set.
    g_set cur = {0}, nxt = {0};
    step_byte(g->prog, &g->ss, p[0], &cur);
    for (uint16_t i = 1; i < len && cur.n > 0; i++) {
        step_byte(g->prog, &cur, p[i], &nxt);
        g_set tmp = cur; cur = nxt; nxt = tmp;
        nxt.n = 0;
    }
    int ok = cur.n > 0;
    set_free(&cur);
    set_free(&nxt);
    return ok;
}

int ink_grammar_advance(ink_grammar *g, int32_t tok) {
    if (!g) return 0;
    if (tok < 0 || tok >= g->vi->n_vocab) return -1;
    const ink_grammar_chat_cfg *c = &g->cfg;
    int ctrl = g->vi->is_ctrl[tok];

    switch (g->mode) {
        case GM_IDLE:
            if (tok == c->t_model) { g->mode = GM_HEAD; return 0; }
            if (c->allow_tools && g->tool_done && (tok == c->t_eos || tok == c->t_eot)) { g->mode = GM_DONE; return 0; }
            return -1;
        case GM_HEAD:
            if (tok == c->t_text) { g->mode = GM_TEXT; return 0; }
            if (c->allow_think && !g->thought_done && tok == c->t_think) { g->mode = GM_THINK; return 0; }
            if (c->allow_tools && tok == c->t_tooljson) { g->mode = GM_TOOL; return 0; }
            if (c->allow_tools && !ctrl) return 0;
            return -1;
        case GM_THINK:
            if (tok == c->t_end) { g->thought_done = 1; g->mode = GM_IDLE; return 0; }
            return ctrl ? -1 : 0;
        case GM_TOOL:
            if (tok == c->t_end) { g->tool_done = 1; g->mode = GM_IDLE; return 0; }
            return ctrl ? -1 : 0;
        case GM_DONE:
            return (tok == c->t_eos || tok == c->t_eot) ? 0 : -1;
        case GM_TEXT:
            if (ctrl) {
                if (!g->can_stop) return -1;
                if (c->chat && tok == c->t_end) { g->mode = GM_DONE; return 0; }
                if (tok == c->t_eos || tok == c->t_eot) { g->mode = GM_DONE; return 0; }
                return -1;
            }
            break;
    }

    uint16_t len = g->vi->len[tok];
    if (len == 0) return -1;
    const unsigned char *p = (const unsigned char *)g->vi->piece[tok];
    g_set cur = {0}, nxt = {0};
    step_byte(g->prog, &g->ss, p[0], &cur);
    for (uint16_t i = 1; i < len && cur.n > 0; i++) {
        step_byte(g->prog, &cur, p[i], &nxt);
        g_set tmp = cur; cur = nxt; nxt = tmp;
        nxt.n = 0;
    }
    set_free(&nxt);
    if (cur.n == 0) {
        set_free(&cur);
        return -1;
    }
    set_free(&g->ss);
    g->ss = cur;
    refresh_cache(g);
    return 0;
}
