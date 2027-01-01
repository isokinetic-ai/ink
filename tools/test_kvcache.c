// Checks which files the prompt cache's disk tier keeps, with a stub engine (no model or GPU):
//   cc -I Sources/Ink/include -I Sources/InkServerCore -o /tmp/test_kvcache tools/test_kvcache.c \
//      Sources/InkServerCore/kvcache.c && /tmp/test_kvcache
#include <assert.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include "kvcache.h"

#define MAXT 4096
struct ink_session { int pos; int32_t t[MAXT]; };
struct ink_checkpoint { int pos; int32_t t[MAXT]; };

ink_session *ink_session_new(ink_model *m, int c, char *e, size_t n) { (void)m; (void)c; (void)e; (void)n; return calloc(1, sizeof(ink_session)); }
void ink_session_free(ink_session *s) { free(s); }
void ink_session_reset(ink_session *s) { s->pos = 0; }
int ink_session_pos(const ink_session *s) { return s->pos; }
int ink_session_tokens(const ink_session *s, int32_t *o, int max) {
    if (o) memcpy(o, s->t, (size_t)(s->pos < max ? s->pos : max) * 4);
    return s->pos;
}
int ink_session_set_drafter(ink_session *s, ink_drafter *d, char *e, size_t n) { (void)s; (void)d; (void)e; (void)n; return 0; }
int ink_session_set_lora(ink_session *s, const ink_lora *l, float f, char *e, size_t n) { (void)s; (void)l; (void)f; (void)e; (void)n; return 0; }
void ink_session_set_greedy(ink_session *s, int g) { (void)s; (void)g; }
void ink_session_set_screened(ink_session *s, float w) { (void)s; (void)w; }
int ink_session_exact_logits(ink_session *s, char *e, size_t n) { (void)s; (void)e; (void)n; return 0; }
ink_checkpoint *ink_session_checkpoint(ink_session *s, char *e, size_t n) {
    (void)e; (void)n;
    ink_checkpoint *c = malloc(sizeof *c);
    c->pos = s->pos; memcpy(c->t, s->t, sizeof c->t);
    return c;
}
int ink_session_restore(ink_session *s, const ink_checkpoint *c, char *e, size_t n) { (void)e; (void)n; s->pos = c->pos; memcpy(s->t, c->t, sizeof s->t); return 0; }
void ink_checkpoint_free(ink_checkpoint *c) { free(c); }
int ink_prefill(ink_session *s, const int32_t *t, int k, float *l, char *e, size_t n) {
    (void)l; (void)e; (void)n;
    memcpy(s->t + s->pos, t, (size_t)k * 4); s->pos += k;
    return 0;
}
int ink_decode(ink_session *s, int32_t t, char *e, size_t n) { return ink_prefill(s, &t, 1, NULL, e, n); }
int ink_forward(ink_session *s, const int32_t *t, int k, char *e, size_t n) { return ink_prefill(s, t, k, NULL, e, n); }
int ink_rollback(ink_session *s, int keep, char *e, size_t n) { (void)s; (void)keep; (void)e; (void)n; return 0; }
// A file is just its tokens, so its size is 4 bytes a token.
int ink_session_save(ink_session *s, const char *p, const int32_t *t, int k, char *e, size_t n) {
    (void)t; (void)k; (void)e; (void)n;
    FILE *f = fopen(p, "wb"); assert(f);
    fwrite(s->t, 4, (size_t)s->pos, f); fclose(f);
    return 0;
}
int ink_session_load(ink_session *s, const char *p, char *e, size_t n) {
    FILE *f = fopen(p, "rb");
    if (!f) { snprintf(e, n, "missing"); return -1; }
    s->pos = (int)fread(s->t, 4, MAXT, f); fclose(f);
    return 0;
}
int ink_cache_inspect(const ink_model *m, const char *p, int32_t *t, int max, int *nt, int *dr, char *e, size_t n) {
    (void)m; (void)e; (void)n;
    struct stat st;
    if (stat(p, &st)) return -1;
    int k = (int)(st.st_size / 4);
    if (nt) *nt = k;
    if (dr) *dr = 0;
    if (t) { FILE *f = fopen(p, "rb"); fread(t, 4, (size_t)(k < max ? k : max), f); fclose(f); }
    return k;
}

static char dir[] = "/tmp/kvcache-test-XXXXXX";

static kvcache *open_cache(uint64_t budget_tokens, uint64_t tag) {
    char err[256];
    kvcache_opts o = { 1, MAXT, 4, dir, budget_tokens * 4, tag, 512, NULL };
    kvcache *c = kvcache_new(NULL, &o, err, sizeof err);
    assert(c);
    return c;
}
// A prompt is a 600-token start chosen by `sys` plus its own messages.
static const char *ask(kvcache *c, int sys, int chat, int n) {
    static int32_t p[MAXT];
    for (int i = 0; i < n; i++) p[i] = i < 600 ? sys * 100000 + i : chat * 100000 + i;
    char err[256];
    kvcache_stats st;
    int at, slot = kvcache_acquire(c, p, n, &at, &st, err, sizeof err);
    assert(slot >= 0);
    while (!kvcache_prefill_step(c, slot, p, n, 600, &at, 1024, 0, &st, err, sizeof err)) {}
    kvcache_release(c, slot, 0);
    return st.source;
}
static void clear_dir(int age, int remove) {   // age every file by `age` seconds, or remove them all
    DIR *d = opendir(dir);
    struct dirent *e;
    char p[512];
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        if (remove) { unlink(p); continue; }
        struct stat st; stat(p, &st);
        struct timeval tv[2] = { { st.st_mtime - age, 0 }, { st.st_mtime - age, 0 } };
        utimes(p, tv);
    }
    closedir(d);
}
static int count_files(void) {
    DIR *d = opendir(dir);
    struct dirent *e;
    int n = 0;
    while ((e = readdir(d))) n += e->d_name[0] != '.';
    closedir(d);
    return n;
}
static int failed;
static void check(const char *what, const char *got, const char *want) {
    int ok = !strcmp(got, want);
    printf("%s  %s: %s\n", ok ? "ok  " : "FAIL", what, got);
    failed |= !ok;
}

int main(void) {
    assert(mkdtemp(dir));
    kvcache *c = open_cache(8000, 1);
    check("first session reads the prompt", ask(c, 1, 1, 700), "none");
    kvcache_free(c);
    c = open_cache(8000, 1);
    check("second process loads it", ask(c, 1, 2, 700), "disk");
    // Each switch to an unrelated prompt saves the conversation it replaces.
    for (int i = 0; i < 12; i++) ask(c, 1, 10 + i, 3000);
    kvcache_free(c);
    clear_dir(1000, 0);
    c = open_cache(4000, 1);   // forces eviction at startup
    check("start survives long conversations", ask(c, 1, 50, 700), "disk");
    kvcache_free(c);
    clear_dir(0, 1);

    // A saved start plus short questions leaves only the start on disk. Long conversations are still saved.
    char got[16];
    c = open_cache(MAXT * 100, 1); ask(c, 1, 1, 700); kvcache_free(c);
    c = open_cache(MAXT * 100, 1);
    for (int i = 0; i < 5; i++) ask(c, 1, 60 + i, 700);
    snprintf(got, sizeof got, "%d", count_files());
    check("files after short questions", got, "1");
    ask(c, 1, 70, 3000); ask(c, 1, 71, 700); ask(c, 2, 72, 700);
    snprintf(got, sizeof got, "%d", count_files());
    check("files after a long one and a new start", got, "3");
    kvcache_free(c);
    clear_dir(0, 1);

    // Starts alone: least recently used goes first, and use in one process counts in the next.
    c = open_cache(8000, 1);
    ask(c, 1, 1, 610);
    clear_dir(1000, 0);
    ask(c, 2, 1, 610); ask(c, 3, 1, 610);
    kvcache_free(c);
    clear_dir(1000, 0);
    c = open_cache(8000, 1); check("reuse the oldest start", ask(c, 1, 9, 700), "disk"); kvcache_free(c);
    c = open_cache(1300, 1); check("it is kept", ask(c, 1, 9, 700), "disk"); kvcache_free(c);

    c = open_cache(8000, 2);
    check("other weights never load it", ask(c, 1, 1, 700), "none");
    kvcache_free(c);
    c = open_cache(8000, 2);
    check("and save their own", ask(c, 1, 1, 700), "disk");
    kvcache_free(c);
    clear_dir(0, 1);
    rmdir(dir);
    return failed;
}
