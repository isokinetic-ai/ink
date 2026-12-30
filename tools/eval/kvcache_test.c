// The server's context cache on a fake engine: whatever it restores must be the start of the prompt.
// cc -g -fsanitize=address,undefined -ISources/Ink/include tools/eval/kvcache_test.c -o /tmp/kvcache_test && /tmp/kvcache_test
#include <assert.h>
#include "../../Sources/InkServerCore/kvcache.c"

struct ink_session { int32_t t[4096]; int n; };
struct ink_checkpoint { struct ink_session s; };

ink_session *ink_session_new(ink_model *m, int ctx, char *e, size_t l) { (void)m; (void)ctx; (void)e; (void)l; return calloc(1, sizeof(ink_session)); }
void ink_session_free(ink_session *s) { free(s); }
void ink_session_reset(ink_session *s) { s->n = 0; }
int ink_session_pos(const ink_session *s) { return s->n; }
int ink_session_tokens(const ink_session *s, int32_t *out, int max) { for (int i = 0; out && i < s->n && i < max; i++) out[i] = s->t[i]; return s->n; }
int ink_prefill(ink_session *s, const int32_t *t, int n, float *a, char *e, size_t l) { (void)a; (void)e; (void)l; memcpy(s->t + s->n, t, (size_t)n * 4); s->n += n; return 0; }
int ink_forward(ink_session *s, const int32_t *t, int n, char *e, size_t l) { return ink_prefill(s, t, n, NULL, e, l); }
int ink_decode(ink_session *s, int32_t t, char *e, size_t l) { return ink_prefill(s, &t, 1, NULL, e, l); }
int ink_rollback(ink_session *s, int keep, char *e, size_t l) { (void)s; (void)keep; (void)e; (void)l; return 0; }
ink_checkpoint *ink_session_checkpoint(ink_session *s, char *e, size_t l) { (void)e; (void)l; ink_checkpoint *c = malloc(sizeof *c); c->s = *s; return c; }
void ink_checkpoint_free(ink_checkpoint *c) { free(c); }
int ink_session_restore(ink_session *s, const ink_checkpoint *c, char *e, size_t l) { (void)e; (void)l; *s = c->s; return 0; }
int ink_session_exact_logits(ink_session *s, char *e, size_t l) { (void)s; (void)e; (void)l; return 0; }
void ink_session_set_greedy(ink_session *s, int g) { (void)s; (void)g; }
void ink_session_set_screened(ink_session *s, float w) { (void)s; (void)w; }
int ink_session_set_lora(ink_session *s, const ink_lora *a, float f, char *e, size_t l) { (void)s; (void)a; (void)f; (void)e; (void)l; return 0; }
int ink_session_set_drafter(ink_session *s, ink_drafter *d, char *e, size_t l) { (void)s; (void)d; (void)e; (void)l; return 0; }
int ink_session_save(ink_session *s, const char *path, const int32_t *t, int n, char *e, size_t l) {
    (void)t; (void)n; (void)e; (void)l;
    FILE *f = fopen(path, "wb"); assert(f); fwrite(s->t, 4, (size_t)s->n, f); fclose(f); return 0;
}
static int misplaced;   // makes the next load return another context, as a damaged file would
int ink_session_load(ink_session *s, const char *path, char *e, size_t l) {
    (void)e; (void)l;
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    s->n = (int)fread(s->t, 4, 4096, f); fclose(f); if (misplaced) { s->t[5] ^= 1; misplaced = 0; } return 0;
}
int ink_cache_inspect(const ink_model *m, const char *path, int32_t *out, int max, int *n, int *dr, char *e, size_t l) {
    (void)m; (void)e; (void)l; ink_session s;
    if (ink_session_load(&s, path, NULL, 0)) return -1;
    for (int i = 0; out && i < s.n && i < max; i++) out[i] = s.t[i];
    if (n) *n = s.n; if (dr) *dr = 0; return s.n;
}

int main(void) {
    freopen("/dev/null", "w", stderr);
    int from_disk = 0, wrong = 0;
    for (int slots = 1; slots <= 3; slots++) {
        char dir[] = "/tmp/kvcache-test-XXXXXX", err[256];
        assert(mkdtemp(dir));
        // Room for about five of the contexts below, so that files are dropped all the time.
        kvcache_opts o = { .max_slots = slots, .max_ctx = 4096, .max_checkpoints = 2, .dir = dir, .max_disk_bytes = 24000, .min_save_tokens = 64 };
        kvcache *c = kvcache_new(NULL, &o, err, sizeof err);
        static int32_t talk[12][4096]; int len[12];
        srandom((unsigned)slots);
        for (int k = 0; k < 12; k++) { len[k] = 200 + (int)(random() % 800); for (int i = 0; i < 4096; i++) talk[k][i] = i < 100 ? i : (int)(random() % 50000); }
        for (int step = 0; step < 4000; step++) {
            const int k = (int)(random() % 12), n = len[k];
            if (random() % 3 == 0 && len[k] < 3000) len[k] += 40;   // the conversation goes on
            if (random() % 50 == 0) kvcache_hand_over(c, talk[k], n);
            if (random() % 50 == 0) misplaced = 1;
            kvcache_stats st; int at = 0;
            const int s = kvcache_acquire(c, talk[k], n, &at, &st, err, sizeof err);
            assert(s >= 0);
            ink_session *live = kvcache_session(c, s);
            from_disk += !strcmp(st.source, "disk");
            wrong += live->n != at || memcmp(live->t, talk[k], (size_t)at * 4);
            while (!kvcache_prefill_step(c, s, talk[k], n, -1, &at, 512, 0, &st, err, sizeof err)) {}
            wrong += live->n != n || memcmp(live->t, talk[k], (size_t)n * 4);
            kvcache_release(c, s, 0);
        }
        while (c->n_de) disk_remove(c, 0);
        kvcache_free(c); rmdir(dir);
    }
    printf("%d restored from disk, %d wrong\n", from_disk, wrong);
    return wrong || from_disk < 100;
}
