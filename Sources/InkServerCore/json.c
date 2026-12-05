#include "json.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ------------------------------------------------------------------ string buffer

void sb_put(sbuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->n + n + 1) cap *= 2;
        b->p = realloc(b->p, cap);
        b->cap = cap;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

void sb_puts(sbuf *b, const char *s) { sb_put(b, s, strlen(s)); }

void sb_printf(sbuf *b, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n < (int)sizeof tmp) { sb_put(b, tmp, (size_t)n); return; }
    char *big = malloc((size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(big, (size_t)n + 1, fmt, ap);
    va_end(ap);
    sb_put(b, big, (size_t)n);
    free(big);
}

void sb_free(sbuf *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; }

void sb_json_str(sbuf *b, const char *s, size_t n) {
    sb_put(b, "\"", 1);
    size_t run = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        const char *esc = NULL;
        char u[8];
        switch (c) {
            case '"': esc = "\\\""; break;
            case '\\': esc = "\\\\"; break;
            case '\n': esc = "\\n"; break;
            case '\r': esc = "\\r"; break;
            case '\t': esc = "\\t"; break;
            case '\b': esc = "\\b"; break;
            case '\f': esc = "\\f"; break;
            default:
                if (c < 0x20) { snprintf(u, sizeof u, "\\u%04x", c); esc = u; }
        }
        if (!esc) continue;
        sb_put(b, s + run, i - run);
        sb_puts(b, esc);
        run = i + 1;
    }
    sb_put(b, s + run, n - run);
    sb_put(b, "\"", 1);
}

// ------------------------------------------------------------------ parser

typedef struct { const char *p, *end; char *err; size_t errlen; int depth; } jp;

static void ws(jp *j) { while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++; }

static jval *fail(jp *j, const char *msg) {
    if (j->err && !j->err[0]) snprintf(j->err, j->errlen, "%s", msg);
    return NULL;
}

static void put_utf8(sbuf *b, uint32_t cp) {
    char o[4];
    int n;
    if (cp < 0x80) { o[0] = (char)cp; n = 1; }
    else if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3F)); n = 2; }
    else if (cp < 0x10000) { o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[2] = (char)(0x80 | (cp & 0x3F)); n = 3; }
    else { o[0] = (char)(0xF0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F)); n = 4; }
    sb_put(b, o, (size_t)n);
}

static int hex4(const char *p, uint32_t *v) {
    *v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) return -1;
        *v = *v * 16 + (uint32_t)d;
    }
    return 0;
}

static int parse_string(jp *j, char **out, size_t *len) {
    j->p++;   // opening quote
    sbuf b = {0};
    sb_put(&b, "", 0);
    while (j->p < j->end && *j->p != '"') {
        const char *run = j->p;
        while (j->p < j->end && *j->p != '"' && *j->p != '\\' && (unsigned char)*j->p >= 0x20) j->p++;
        sb_put(&b, run, (size_t)(j->p - run));
        if (j->p >= j->end || *j->p == '"') break;
        if ((unsigned char)*j->p < 0x20) { sb_free(&b); fail(j, "control character in string"); return -1; }
        if (j->end - j->p < 2) break;
        char c = j->p[1];
        j->p += 2;
        switch (c) {
            case '"': sb_put(&b, "\"", 1); break;
            case '\\': sb_put(&b, "\\", 1); break;
            case '/': sb_put(&b, "/", 1); break;
            case 'b': sb_put(&b, "\b", 1); break;
            case 'f': sb_put(&b, "\f", 1); break;
            case 'n': sb_put(&b, "\n", 1); break;
            case 'r': sb_put(&b, "\r", 1); break;
            case 't': sb_put(&b, "\t", 1); break;
            case 'u': {
                uint32_t cp, lo;
                if (j->end - j->p < 4 || hex4(j->p, &cp)) { sb_free(&b); fail(j, "bad \\u escape"); return -1; }
                j->p += 4;
                if (cp >= 0xD800 && cp < 0xDC00 && j->end - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u' &&
                    !hex4(j->p + 2, &lo) && lo >= 0xDC00 && lo < 0xE000) {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    j->p += 6;
                } else if (cp >= 0xD800 && cp < 0xE000) {
                    cp = 0xFFFD;
                }
                put_utf8(&b, cp);
                break;
            }
            default: sb_free(&b); fail(j, "bad escape"); return -1;
        }
    }
    if (j->p >= j->end) { sb_free(&b); fail(j, "unterminated string"); return -1; }
    j->p++;
    *out = b.p;
    *len = b.n;
    return 0;
}

static jval *parse_value(jp *j);

static jval *newv(jtype t) {
    jval *v = calloc(1, sizeof *v);
    v->t = t;
    return v;
}

static void push(jval *v, char *key, jval *item) {
    if ((v->n & (v->n - 1)) == 0) {   // grow at powers of two
        size_t cap = v->n ? v->n * 2 : 4;
        v->items = realloc(v->items, cap * sizeof *v->items);
        if (v->t == J_OBJ) v->keys = realloc(v->keys, cap * sizeof *v->keys);
    }
    if (v->t == J_OBJ) v->keys[v->n] = key;
    v->items[v->n++] = item;
}

static jval *parse_value(jp *j) {
    ws(j);
    if (j->p >= j->end) return fail(j, "unexpected end of JSON");
    if (++j->depth > 256) return fail(j, "JSON nested too deeply");
    jval *v = NULL;
    char c = *j->p;
    if (c == '{' || c == '[') {
        int obj = c == '{';
        v = newv(obj ? J_OBJ : J_ARR);
        j->p++;
        ws(j);
        if (j->p < j->end && *j->p == (obj ? '}' : ']')) { j->p++; j->depth--; return v; }
        for (;;) {
            char *key = NULL;
            if (obj) {
                ws(j);
                size_t kl;
                if (j->p >= j->end || *j->p != '"' || parse_string(j, &key, &kl)) { json_free(v); return fail(j, "expected object key"); }
                ws(j);
                if (j->p >= j->end || *j->p != ':') { free(key); json_free(v); return fail(j, "expected ':'"); }
                j->p++;
            }
            jval *item = parse_value(j);
            if (!item) { free(key); json_free(v); return NULL; }
            push(v, key, item);
            ws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; continue; }
            if (j->p < j->end && *j->p == (obj ? '}' : ']')) { j->p++; break; }
            json_free(v);
            return fail(j, obj ? "expected ',' or '}'" : "expected ',' or ']'");
        }
    } else if (c == '"') {
        v = newv(J_STR);
        if (parse_string(j, &v->str, &v->len)) { free(v); return NULL; }
    } else if (c == 't' && j->end - j->p >= 4 && !memcmp(j->p, "true", 4)) {
        v = newv(J_BOOL); v->b = 1; j->p += 4;
    } else if (c == 'f' && j->end - j->p >= 5 && !memcmp(j->p, "false", 5)) {
        v = newv(J_BOOL); j->p += 5;
    } else if (c == 'n' && j->end - j->p >= 4 && !memcmp(j->p, "null", 4)) {
        v = newv(J_NULL); j->p += 4;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
        const char *s = j->p;
        if (*j->p == '-') j->p++;
        while (j->p < j->end && ((*j->p >= '0' && *j->p <= '9') || *j->p == '.' || *j->p == 'e' || *j->p == 'E' ||
                                 *j->p == '+' || *j->p == '-')) j->p++;
        v = newv(J_NUM);
        v->len = (size_t)(j->p - s);
        v->str = malloc(v->len + 1);
        memcpy(v->str, s, v->len);
        v->str[v->len] = 0;
        char *e;
        v->num = strtod(v->str, &e);
        if (*e) { json_free(v); return fail(j, "bad number"); }
    } else {
        return fail(j, "unexpected character in JSON");
    }
    j->depth--;
    return v;
}

jval *json_parse(const char *s, size_t n, char *err, size_t errlen) {
    if (err && errlen) err[0] = 0;
    jp j = { s, s + n, err, errlen, 0 };
    jval *v = parse_value(&j);
    if (!v) return NULL;
    ws(&j);
    if (j.p != j.end) { json_free(v); return fail(&j, "trailing characters after JSON"); }
    return v;
}

void json_free(jval *v) {
    if (!v) return;
    for (size_t i = 0; i < v->n; i++) {
        json_free(v->items[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->items);
    free(v->keys);
    free(v->str);
    free(v);
}

jval *json_get(const jval *o, const char *key) {
    if (!o || o->t != J_OBJ) return NULL;
    for (size_t i = o->n; i-- > 0;)   // the last duplicate wins, as in Python
        if (!strcmp(o->keys[i], key)) return o->items[i];
    return NULL;
}

const char *json_str(const jval *v, const char *def) { return v && v->t == J_STR ? v->str : def; }
double json_num(const jval *v, double def) { return v && v->t == J_NUM ? v->num : def; }
int json_bool(const jval *v, int def) { return v && v->t == J_BOOL ? v->b : def; }

// ------------------------------------------------------------------ writer

void json_write(sbuf *b, const jval *v, int sort_keys) {
    if (!v) { sb_puts(b, "null"); return; }
    switch (v->t) {
        case J_NULL: sb_puts(b, "null"); break;
        case J_BOOL: sb_puts(b, v->b ? "true" : "false"); break;
        case J_NUM: sb_put(b, v->str, v->len); break;
        case J_STR: sb_json_str(b, v->str, v->len); break;
        case J_ARR:
            sb_put(b, "[", 1);
            for (size_t i = 0; i < v->n; i++) {
                if (i) sb_put(b, ",", 1);
                json_write(b, v->items[i], sort_keys);
            }
            sb_put(b, "]", 1);
            break;
        case J_OBJ: {
            size_t *ord = malloc((v->n ? v->n : 1) * sizeof *ord);
            for (size_t i = 0; i < v->n; i++) ord[i] = i;
            if (sort_keys)   // insertion sort by UTF-8 bytes (= code point order, as Python sorts)
                for (size_t i = 1; i < v->n; i++)
                    for (size_t k = i; k > 0 && strcmp(v->keys[ord[k]], v->keys[ord[k - 1]]) < 0; k--) {
                        size_t x = ord[k]; ord[k] = ord[k - 1]; ord[k - 1] = x;
                    }
            sb_put(b, "{", 1);
            for (size_t i = 0; i < v->n; i++) {
                if (i) sb_put(b, ",", 1);
                sb_json_str(b, v->keys[ord[i]], strlen(v->keys[ord[i]]));
                sb_put(b, ":", 1);
                json_write(b, v->items[ord[i]], sort_keys);
            }
            sb_put(b, "}", 1);
            free(ord);
            break;
        }
    }
}
