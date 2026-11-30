// Small JSON reader/writer for ink-server.
#pragma once
#include <stdarg.h>
#include <stddef.h>

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jval jval;
struct jval {
    jtype t;
    int b;             // J_BOOL
    double num;        // J_NUM
    char *str;         // J_STR: decoded UTF-8 (NUL-terminated); J_NUM: the number's source text
    size_t len;
    jval **items;      // J_ARR and J_OBJ values
    char **keys;       // J_OBJ keys (NUL-terminated)
    size_t n;
};

jval *json_parse(const char *s, size_t n, char *err, size_t errlen);
void json_free(jval *v);

jval *json_get(const jval *obj, const char *key);   // NULL if obj is not an object or has no key
const char *json_str(const jval *v, const char *def);
double json_num(const jval *v, double def);
int json_bool(const jval *v, int def);

typedef struct { char *p; size_t n, cap; } sbuf;
void sb_put(sbuf *b, const char *s, size_t n);
void sb_puts(sbuf *b, const char *s);
void sb_printf(sbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void sb_free(sbuf *b);
// A JSON string literal with Python json.dumps(ensure_ascii=False) escaping.
void sb_json_str(sbuf *b, const char *s, size_t n);
// Compact serialization (",", ":"). sort_keys sorts object keys at every level.
void json_write(sbuf *b, const jval *v, int sort_keys);
