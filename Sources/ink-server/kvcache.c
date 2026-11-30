#include "kvcache.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    ink_checkpoint *cp;
    int pos;
    uint64_t used;
} mem_ck;

typedef struct {
    char *path;
    int32_t *toks;
    int pos;
    uint64_t bytes, used;
} disk_ent;

struct kvcache {
    ink_model *m;
    ink_session *s;
    kvcache_opts o;
    mem_ck *ck;
    int n_ck;
    disk_ent *de;
    int n_de, cap_de;
    uint64_t clock, disk_bytes;
    int32_t *hist;
    int hist_cap;
};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t hash_tokens(const int32_t *t, int n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t *p = (const uint8_t *)t;
    for (size_t i = 0; i < (size_t)n * sizeof *t; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static int lcp(const int32_t *a, int na, const int32_t *b, int nb) {
    int n = na < nb ? na : nb, i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

// The session's committed tokens, in c->hist.
static int session_tokens(kvcache *c) {
    int n = ink_session_tokens(c->s, NULL, 0);
    if (n > c->hist_cap) {
        c->hist_cap = n * 2;
        c->hist = realloc(c->hist, (size_t)c->hist_cap * sizeof *c->hist);
    }
    return ink_session_tokens(c->s, c->hist, c->hist_cap);
}

// ------------------------------------------------------------------ disk tier

static void disk_add(kvcache *c, const char *path, const int32_t *toks, int pos, uint64_t bytes, uint64_t used) {
    if (c->n_de == c->cap_de) {
        c->cap_de = c->cap_de ? c->cap_de * 2 : 16;
        c->de = realloc(c->de, (size_t)c->cap_de * sizeof *c->de);
    }
    disk_ent *e = &c->de[c->n_de++];
    e->path = strdup(path);
    e->toks = malloc((size_t)(pos ? pos : 1) * sizeof *e->toks);
    memcpy(e->toks, toks, (size_t)pos * sizeof *toks);
    e->pos = pos;
    e->bytes = bytes;
    e->used = used;
    c->disk_bytes += bytes;
}

static void disk_remove(kvcache *c, int i) {
    disk_ent *e = &c->de[i];
    unlink(e->path);
    c->disk_bytes -= e->bytes;
    free(e->path);
    free(e->toks);
    c->de[i] = c->de[--c->n_de];
}

static void disk_trim(kvcache *c, int keep) {
    while (c->disk_bytes > c->o.max_disk_bytes && c->n_de > 1) {
        int lru = -1;
        for (int i = 0; i < c->n_de; i++)
            if (i != keep && (lru < 0 || c->de[i].used < c->de[lru].used)) lru = i;
        if (lru < 0) break;
        fprintf(stderr, "kvcache: dropping %s (%d tokens)\n", c->de[lru].path, c->de[lru].pos);
        if (keep == c->n_de - 1) keep = lru;   // disk_remove moves the last entry into lru's slot
        disk_remove(c, lru);
    }
}

static void disk_scan(kvcache *c) {
    DIR *d = opendir(c->o.dir);
    if (!d) return;
    struct dirent *ent;
    char path[2048], err[256];
    while ((ent = readdir(d))) {
        size_t l = strlen(ent->d_name);
        if (l < 6 || strcmp(ent->d_name + l - 6, ".inkkv")) continue;
        snprintf(path, sizeof path, "%s/%s", c->o.dir, ent->d_name);
        int n_tok = 0, has_dr = 0;
        int pos = ink_cache_inspect(c->m, path, NULL, 0, &n_tok, &has_dr, err, sizeof err);
        if (pos <= 0 || n_tok != pos) continue;   // other models' caches are left alone
        if (c->o.has_drafter && !has_dr) continue;   // cannot restore non-drafter cache into a drafter session
        int32_t *toks = malloc((size_t)pos * sizeof *toks);
        struct stat st;
        if (ink_cache_inspect(c->m, path, toks, pos, NULL, NULL, err, sizeof err) == pos && !stat(path, &st))
            disk_add(c, path, toks, pos, (uint64_t)st.st_size, (uint64_t)st.st_mtime);
        free(toks);
    }
    closedir(d);
}

static int disk_has(const kvcache *c, const int32_t *toks, int pos) {
    for (int i = 0; i < c->n_de; i++)
        if (c->de[i].pos == pos && !memcmp(c->de[i].toks, toks, (size_t)pos * sizeof *toks)) return 1;
    return 0;
}

// Saves the session as it stands (tokens = c->hist[0..pos)).
static int disk_save(kvcache *c, int pos, double *save_s) {
    if (disk_has(c, c->hist, pos)) return 0;
    char path[2048], err[512];
    snprintf(path, sizeof path, "%s/%016llx-%d%s.inkkv", c->o.dir,
             (unsigned long long)hash_tokens(c->hist, pos), pos, c->o.has_drafter ? "-ds" : "");
    double t0 = now_s();
    if (ink_session_save(c->s, path, NULL, 0, err, sizeof err)) {
        fprintf(stderr, "kvcache: save failed: %s\n", err);
        return 0;
    }
    *save_s += now_s() - t0;
    struct stat st;
    disk_add(c, path, c->hist, pos, stat(path, &st) ? 0 : (uint64_t)st.st_size, ++c->clock);
    disk_trim(c, c->n_de - 1);
    return 1;
}

// ------------------------------------------------------------------ in-memory checkpoints

static void ck_drop(kvcache *c, int i) {
    ink_checkpoint_free(c->ck[i].cp);
    c->ck[i] = c->ck[--c->n_ck];
}

static void ck_drop_above(kvcache *c, int pos) {
    for (int i = c->n_ck; i-- > 0;) if (c->ck[i].pos > pos) ck_drop(c, i);
}

static void ck_take(kvcache *c) {
    if (c->o.max_checkpoints <= 0) return;
    int pos = ink_session_pos(c->s);
    if (pos < 16) return;
    for (int i = 0; i < c->n_ck; i++)
        if (c->ck[i].pos == pos) { c->ck[i].used = ++c->clock; return; }
    if (c->n_ck == c->o.max_checkpoints) {
        int lru = 0;
        for (int i = 1; i < c->n_ck; i++) if (c->ck[i].used < c->ck[lru].used) lru = i;
        ck_drop(c, lru);
    }
    char err[256];
    ink_checkpoint *cp = ink_session_checkpoint(c->s, err, sizeof err);
    if (!cp) { fprintf(stderr, "kvcache: checkpoint failed: %s\n", err); return; }
    if (!c->ck) c->ck = calloc((size_t)c->o.max_checkpoints, sizeof *c->ck);
    c->ck[c->n_ck++] = (mem_ck){ cp, pos, ++c->clock };
}

// Before the session leaves its current path at `keep` (every checkpoint above it is about to be
// lost), saves the deepest and the shallowest of those to disk.
static void save_departing(kvcache *c, int keep, kvcache_stats *st) {
    if (!c->o.dir) return;
    int deep = -1, shallow = -1;
    for (int i = 0; i < c->n_ck; i++) {
        if (c->ck[i].pos - keep < c->o.min_save_tokens) continue;
        if (deep < 0 || c->ck[i].pos > c->ck[deep].pos) deep = i;
        if (shallow < 0 || c->ck[i].pos < c->ck[shallow].pos) shallow = i;
    }
    int order[2] = { deep, shallow != deep ? shallow : -1 };
    char err[256];
    for (int k = 0; k < 2; k++) {
        int i = order[k];
        if (i < 0) continue;
        if (ink_session_restore(c->s, c->ck[i].cp, err, sizeof err)) continue;   // deeper restores first, so shallower stays valid
        session_tokens(c);
        st->saved += disk_save(c, c->ck[i].pos, &st->save_s);
    }
}

// ------------------------------------------------------------------ API

kvcache *kvcache_new(ink_model *m, ink_session *s, const kvcache_opts *o) {
    kvcache *c = calloc(1, sizeof *c);
    c->m = m;
    c->s = s;
    c->o = *o;
    if (c->o.dir) {
        mkdir(c->o.dir, 0755);
        disk_scan(c);
        for (int i = 0; i < c->n_de; i++) if (c->de[i].used > c->clock) c->clock = c->de[i].used;   // mtimes
        disk_trim(c, -1);
    }
    return c;
}

void kvcache_free(kvcache *c) {
    if (!c) return;
    while (c->n_ck) ck_drop(c, c->n_ck - 1);
    for (int i = 0; i < c->n_de; i++) { free(c->de[i].path); free(c->de[i].toks); }
    free(c->de);
    free(c->ck);
    free(c->hist);
    free(c);
}

static int prefill(kvcache *c, const int32_t *t, int n, double *sec, char *err, size_t errlen) {
    if (n <= 0) return 0;
    double t0 = now_s();
    int rc = n == 1 ? ink_decode(c->s, t[0], err, errlen) : ink_prefill(c->s, t, n, NULL, err, errlen);
    *sec += now_s() - t0;
    return rc;
}

int kvcache_feed(kvcache *c, const int32_t *P, int n, int split, kvcache_stats *st, char *err, size_t errlen) {
    memset(st, 0, sizeof *st);
    int nh = session_tokens(c);
    int L = lcp(c->hist, nh, P, n);
    enum { NONE, SESSION, MEMORY, DISK } how = NONE;
    int best = 0, which = -1;
    if (nh > 0 && nh <= L) { best = nh; how = SESSION; }
    for (int i = 0; i < c->n_ck; i++)
        if (c->ck[i].pos <= L && c->ck[i].pos > best) { best = c->ck[i].pos; how = MEMORY; which = i; }
    int dbest = -1;
    for (int i = 0; i < c->n_de; i++) {
        const disk_ent *e = &c->de[i];
        if (e->pos <= n && e->pos >= best + 64 && (dbest < 0 || e->pos > c->de[dbest].pos) &&
            !memcmp(e->toks, P, (size_t)e->pos * sizeof *P))
            dbest = i;
    }
    if (dbest >= 0) { how = DISK; best = c->de[dbest].pos; which = dbest; }

    if (how != SESSION) save_departing(c, how == MEMORY ? best : 0, st);
    double t0 = now_s();
    if (how == MEMORY) {
        mem_ck *k = &c->ck[which];
        if (ink_session_restore(c->s, k->cp, err, errlen)) {
            fprintf(stderr, "kvcache: restore failed (%s); prefilling from scratch\n", err);
            how = NONE;
        } else {
            k->used = ++c->clock;
            ck_drop_above(c, best);
        }
    } else if (how == DISK) {
        while (c->n_ck) ck_drop(c, c->n_ck - 1);   // a load starts a new epoch
        if (ink_session_load(c->s, c->de[which].path, err, errlen)) {
            fprintf(stderr, "kvcache: load of %s failed (%s); prefilling from scratch\n", c->de[which].path, err);
            disk_remove(c, which);
            how = NONE;
        } else {
            c->de[which].used = ++c->clock;
        }
    }
    if (how == NONE) {
        while (c->n_ck) ck_drop(c, c->n_ck - 1);
        ink_session_reset(c->s);
        best = 0;
    }
    st->restore_s = now_s() - t0;
    st->reused = best;
    st->source = how == NONE ? "none" : how == SESSION ? "session" : how == MEMORY ? "memory" : "disk";

    int at = best;
    if (split > at + 16 && split < n) {   // e.g. the end of a shared system prompt
        if (prefill(c, P + at, split - at, &st->prefill_s, err, errlen)) goto fail;
        ck_take(c);
        at = split;
    }
    if (prefill(c, P + at, n - at, &st->prefill_s, err, errlen)) goto fail;
    ck_take(c);
    return 0;
fail:
    while (c->n_ck) ck_drop(c, c->n_ck - 1);
    ink_session_reset(c->s);
    return -1;
}

size_t kvcache_describe(const kvcache *c, char *out, size_t n) {
    int ckmax = 0;
    for (int i = 0; i < c->n_ck; i++) if (c->ck[i].pos > ckmax) ckmax = c->ck[i].pos;
    return (size_t)snprintf(out, n, "{\"checkpoints\":%d,\"deepest_checkpoint\":%d,\"disk_entries\":%d,\"disk_mb\":%.1f}",
                            c->n_ck, ckmax, c->n_de, c->disk_bytes / 1048576.0);
}
