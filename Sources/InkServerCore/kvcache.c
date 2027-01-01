#include "kvcache.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    ink_checkpoint *cp;
    int pos;
    uint64_t used;
    uint64_t lora_tag;
    int32_t *toks;   // copy of tokens[0..pos) so cross-slot matching never mutates another slot's hist
} mem_ck;

typedef struct {
    ink_session *s;
    mem_ck *ck;
    int n_ck;
    int busy;
    uint64_t used;
    uint64_t lora_tag;
    int32_t *hist;
    int hist_cap;
} kv_slot;

typedef struct {
    char *path;
    int32_t *toks;
    int pos;
    uint64_t bytes, used;
    int start;       // a conversation's shared start (system prompt and tools)
    int stale;       // written with other weights: never loaded, first to go
    int pinned;               // about to be loaded, so it must not be dropped
} disk_ent;

struct kvcache {
    ink_model *m;
    kvcache_opts o;
    kv_slot *slots;
    int n_slots;
    disk_ent *de;
    int n_de, cap_de;
    uint64_t clock, disk_bytes;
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

static int slot_tokens(kv_slot *sl) {
    if (!sl->s) return 0;
    int n = ink_session_tokens(sl->s, NULL, 0);
    if (n > sl->hist_cap) {
        sl->hist_cap = n * 2;
        sl->hist = realloc(sl->hist, (size_t)sl->hist_cap * sizeof *sl->hist);
    }
    return ink_session_tokens(sl->s, sl->hist, sl->hist_cap);
}

static int ensure_slot_session(kvcache *c, kv_slot *sl, char *err, size_t errlen) {
    if (sl->s) return 0;
    sl->s = ink_session_new(c->m, c->o.max_ctx, err, errlen);
    if (!sl->s) return -1;
    if (c->o.drafter && ink_session_set_drafter(sl->s, c->o.drafter, err, errlen)) {
        ink_session_free(sl->s);
        sl->s = NULL;
        return -1;
    }
    return 0;
}

// ------------------------------------------------------------------ disk tier

static void disk_add(kvcache *c, const char *path, const int32_t *toks, int pos, uint64_t bytes, uint64_t used, int start, int stale) {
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
    e->start = start;
    e->stale = stale;
    e->pinned = 0;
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

// Order of removal: files from other weights, then conversations, then shared starts. A shared start is small and
// saves seconds in every new session, so a few long conversations must not push it out. Starts can differ by folder
// or tool set, though, so they lose that protection once they fill half the budget.
static int disk_rank(const disk_ent *e, int protect) { return e->stale ? 0 : e->start && protect ? 2 : 1; }

static void disk_trim(kvcache *c, int keep) {
    while (c->disk_bytes > c->o.max_disk_bytes && c->n_de > 1) {
        uint64_t starts = 0;
        for (int i = 0; i < c->n_de; i++) if (c->de[i].start && !c->de[i].stale) starts += c->de[i].bytes;
        const int protect = starts <= c->o.max_disk_bytes / 2;
        int lru = -1;
        for (int i = 0; i < c->n_de; i++) {
            if (i == keep || c->de[i].pinned) continue;
            const int ri = disk_rank(&c->de[i], protect), rl = lru < 0 ? 3 : disk_rank(&c->de[lru], protect);
            if (ri < rl || (ri == rl && c->de[i].used < c->de[lru].used)) lru = i;
        }
        if (lru < 0) break;
        fprintf(stderr, "kvcache: dropping %s (%d tokens)\n", c->de[lru].path, c->de[lru].pos);
        if (keep == c->n_de - 1) keep = lru;
        disk_remove(c, lru);
    }
}

static void disk_scan(kvcache *c) {
    DIR *d = opendir(c->o.dir);
    if (!d) return;
    struct dirent *ent;
    char path[2048], err[256], tag[32];
    snprintf(tag, sizeof tag, "-w%016llx", (unsigned long long)c->o.weights_tag);
    while ((ent = readdir(d))) {
        size_t l = strlen(ent->d_name);
        if (l < 6 || strcmp(ent->d_name + l - 6, ".inkkv")) continue;
        snprintf(path, sizeof path, "%s/%s", c->o.dir, ent->d_name);
        int n_tok = 0, has_dr = 0;
        int pos = ink_cache_inspect(c->m, path, NULL, 0, &n_tok, &has_dr, err, sizeof err);
        if (pos <= 0 || n_tok != pos) continue;   // other models' caches are left alone
        if (c->o.drafter && !has_dr) continue;    // cannot restore non-drafter cache into a drafter session
        int32_t *toks = malloc((size_t)pos * sizeof *toks);
        struct stat st;
        if (ink_cache_inspect(c->m, path, toks, pos, NULL, NULL, err, sizeof err) == pos && !stat(path, &st))
            disk_add(c, path, toks, pos, (uint64_t)st.st_size, (uint64_t)st.st_mtime,
                     strstr(ent->d_name, "-start") != NULL, !strstr(ent->d_name, tag));
        free(toks);
    }
    closedir(d);
}

static int disk_has(const kvcache *c, const int32_t *toks, int pos) {
    for (int i = 0; i < c->n_de; i++)
        if (!c->de[i].stale && c->de[i].pos == pos && !memcmp(c->de[i].toks, toks, (size_t)pos * sizeof *toks)) return 1;
    return 0;
}

// The most tokens of toks[0..n) that a file holds.
static int disk_prefix(const kvcache *c, const int32_t *toks, int n) {
    int best = 0;
    for (int i = 0; i < c->n_de; i++) {
        const disk_ent *e = &c->de[i];
        if (!e->stale && e->pos <= n && e->pos > best && !memcmp(e->toks, toks, (size_t)e->pos * sizeof *toks)) best = e->pos;
    }
    return best;
}

static int disk_save(kvcache *c, kv_slot *sl, int pos, int start, double *save_s) {
    if (disk_has(c, sl->hist, pos)) return 0;
    char path[2048], err[512];
    snprintf(path, sizeof path, "%s/%016llx-%d%s-w%016llx%s.inkkv", c->o.dir,
             (unsigned long long)hash_tokens(sl->hist, pos), pos, c->o.drafter ? "-ds" : "",
             (unsigned long long)c->o.weights_tag, start ? "-start" : "");
    double t0 = now_s();
    if (ink_session_save(sl->s, path, NULL, 0, err, sizeof err)) {
        fprintf(stderr, "kvcache: save failed: %s\n", err);
        return 0;
    }
    *save_s += now_s() - t0;
    struct stat st;
    disk_add(c, path, sl->hist, pos, stat(path, &st) ? 0 : (uint64_t)st.st_size, ++c->clock, start, 0);
    disk_trim(c, c->n_de - 1);
    return 1;
}

// ------------------------------------------------------------------ in-memory checkpoints

static void ck_drop(kv_slot *sl, int i) {
    ink_checkpoint_free(sl->ck[i].cp);
    free(sl->ck[i].toks);
    sl->ck[i] = sl->ck[--sl->n_ck];
}

static void ck_drop_all(kv_slot *sl) {
    while (sl->n_ck) ck_drop(sl, sl->n_ck - 1);
}

static void ck_drop_above(kv_slot *sl, int pos) {
    for (int i = sl->n_ck; i-- > 0;) if (sl->ck[i].pos > pos) ck_drop(sl, i);
}

static void ck_take(kvcache *c, kv_slot *sl) {
    if (c->o.max_checkpoints <= 0 || !sl->s) return;
    int pos = ink_session_pos(sl->s);
    if (pos < 16) return;
    for (int i = 0; i < sl->n_ck; i++)
        if (sl->ck[i].pos == pos && sl->ck[i].lora_tag == sl->lora_tag) { sl->ck[i].used = ++c->clock; return; }
    if (sl->n_ck == c->o.max_checkpoints) {
        int lru = 0;
        for (int i = 1; i < sl->n_ck; i++) if (sl->ck[i].used < sl->ck[lru].used) lru = i;
        ck_drop(sl, lru);
    }
    char err[256];
    ink_checkpoint *cp = ink_session_checkpoint(sl->s, err, sizeof err);
    if (!cp) { fprintf(stderr, "kvcache: checkpoint failed: %s\n", err); return; }
    int nh = slot_tokens(sl);
    int32_t *toks = malloc((size_t)(pos ? pos : 1) * sizeof *toks);
    if (nh >= pos) memcpy(toks, sl->hist, (size_t)pos * sizeof *toks);
    if (!sl->ck) sl->ck = calloc((size_t)c->o.max_checkpoints, sizeof *sl->ck);
    sl->ck[sl->n_ck++] = (mem_ck){ cp, pos, ++c->clock, sl->lora_tag, toks };
}

static void save_departing(kvcache *c, kv_slot *sl, int keep, kvcache_stats *st) {
    if (!c->o.dir || !sl->s || sl->lora_tag != 0) return;
    int deep = -1, shallow = -1;
    for (int i = 0; i < sl->n_ck; i++) {
        // Skip it too if the disk already has most of it, such as the system prompt of a short conversation.
        const int have = disk_prefix(c, sl->ck[i].toks, sl->ck[i].pos);
        if (sl->ck[i].pos - (have > keep ? have : keep) < c->o.min_save_tokens) continue;
        if (deep < 0 || sl->ck[i].pos > sl->ck[deep].pos) deep = i;
        if (shallow < 0 || sl->ck[i].pos < sl->ck[shallow].pos) shallow = i;
    }
    int order[2] = { deep, shallow != deep ? shallow : -1 };
    char err[256];
    for (int k = 0; k < 2; k++) {
        int i = order[k];
        if (i < 0) continue;
        if (ink_session_restore(sl->s, sl->ck[i].cp, err, sizeof err)) continue;
        slot_tokens(sl);
        st->saved += disk_save(c, sl, sl->ck[i].pos, 0, &st->save_s);
    }
}

// ------------------------------------------------------------------ API

kvcache *kvcache_new(ink_model *m, const kvcache_opts *o, char *err, size_t errlen) {
    kvcache *c = calloc(1, sizeof *c);
    c->m = m;
    c->o = *o;
    c->o.dir = o->dir ? strdup(o->dir) : NULL;   // the caller may free its copy
    c->n_slots = o->max_slots < 1 ? 1 : o->max_slots > 16 ? 16 : o->max_slots;
    c->slots = calloc((size_t)c->n_slots, sizeof *c->slots);
    // Eagerly create slot 0 so startup fails fast on invalid ctx/drafter; slots 1..N-1 are lazy.
    if (ensure_slot_session(c, &c->slots[0], err, errlen)) {
        free(c->slots);
        free((char *)c->o.dir);
        free(c);
        return NULL;
    }
    if (c->o.dir) {
        mkdir(c->o.dir, 0755);
        disk_scan(c);
        for (int i = 0; i < c->n_de; i++) if (c->de[i].used > c->clock) c->clock = c->de[i].used;
        disk_trim(c, -1);
    }
    return c;
}

void kvcache_free(kvcache *c) {
    if (!c) return;
    for (int k = 0; k < c->n_slots; k++) {
        ck_drop_all(&c->slots[k]);
        if (c->slots[k].s) ink_session_free(c->slots[k].s);
        free(c->slots[k].ck);
        free(c->slots[k].hist);
    }
    free(c->slots);
    for (int i = 0; i < c->n_de; i++) { free(c->de[i].path); free(c->de[i].toks); }
    free(c->de);
    free((char *)c->o.dir);
    free(c);
}

int kvcache_acquire(kvcache *c, const int32_t *P, int n, int *out_at, kvcache_stats *st,
                    char *err, size_t errlen) {
    return kvcache_acquire_ex(c, P, n, NULL, 1.0f, 0, out_at, st, err, errlen);
}

int kvcache_acquire_ex(kvcache *c, const int32_t *P, int n, const ink_lora *lora, float lora_scale,
                       uint64_t lora_tag, int *out_at, kvcache_stats *st, char *err, size_t errlen) {
    memset(st, 0, sizeof *st);
    // 1. Choose the best idle slot: maximize same-slot prefix reuse; otherwise prefer an
    //    already-allocated idle slot (so single-client workloads stay at 1 slot and trigger
    //    disk eviction normally) before lazily allocating a new slot; tie-break by LRU.
    int chosen = -1, chosen_match = -1, chosen_alloc = -1;
    uint64_t chosen_used = UINT64_MAX;
    for (int k = 0; k < c->n_slots; k++) {
        kv_slot *sl = &c->slots[k];
        if (sl->busy) continue;
        int alloc = sl->s != NULL;
        int match = 0;
        if (alloc && sl->lora_tag == lora_tag) {
            int nh = slot_tokens(sl);
            int L = lcp(sl->hist, nh, P, n);
            if (nh > 0 && nh <= L) match = nh;
            for (int i = 0; i < sl->n_ck; i++)
                if (sl->ck[i].lora_tag == lora_tag && sl->ck[i].pos <= L && sl->ck[i].pos > match) match = sl->ck[i].pos;
        }
        int better = chosen < 0 || match > chosen_match ||
                     (match == chosen_match && alloc > chosen_alloc) ||
                     (match == chosen_match && alloc == chosen_alloc && sl->used < chosen_used);
        if (better) {
            chosen = k;
            chosen_match = match;
            chosen_alloc = alloc;
            chosen_used = sl->used;
        }
    }
    if (chosen < 0) return -1;

    kv_slot *sl = &c->slots[chosen];
    if (ensure_slot_session(c, sl, err, errlen)) return -1;
    if (ink_session_set_lora(sl->s, lora, lora_scale, err, errlen)) return -1;
    sl->busy = 1;
    sl->used = ++c->clock;

    // 2. Find the longest prefix across same-slot live session, same-slot checkpoints, cross-slot checkpoints, and disk.
    enum { NONE, SESSION, MEMORY, CROSS, DISK } how = NONE;
    int best = 0, which = -1, cross_slot = -1;
    if (sl->lora_tag == lora_tag) {
        int nh = slot_tokens(sl);
        int L = lcp(sl->hist, nh, P, n);
        if (nh > 0 && nh <= L) { best = nh; how = SESSION; }
        for (int i = 0; i < sl->n_ck; i++)
            if (sl->ck[i].lora_tag == lora_tag && sl->ck[i].pos <= L && sl->ck[i].pos > best) { best = sl->ck[i].pos; how = MEMORY; which = i; }
    }

    // Cross-slot GPU checkpoint clone (safe even if source slot is actively decoding!)
    for (int j = 0; j < c->n_slots; j++) {
        if (j == chosen || !c->slots[j].s) continue;
        kv_slot *src = &c->slots[j];
        for (int i = 0; i < src->n_ck; i++) {
            if (src->ck[i].lora_tag != lora_tag) continue;
            int cp_pos = src->ck[i].pos;
            if (cp_pos <= n && cp_pos > best + 16 && !memcmp(src->ck[i].toks, P, (size_t)cp_pos * sizeof *P)) {
                best = cp_pos;
                how = CROSS;
                cross_slot = j;
                which = i;
            }
        }
    }

    int dbest = -1;
    if (lora_tag == 0) {
        for (int i = 0; i < c->n_de; i++) {
            const disk_ent *e = &c->de[i];
            if (!e->stale && e->pos <= n && e->pos >= best + 64 && (dbest < 0 || e->pos > c->de[dbest].pos) &&
                !memcmp(e->toks, P, (size_t)e->pos * sizeof *P))
                dbest = i;
        }
    }
    if (dbest >= 0) { how = DISK; best = c->de[dbest].pos; which = dbest; }

    if (how == DISK) c->de[which].pinned = 1;
    if (how != SESSION) save_departing(c, sl, how == MEMORY ? best : 0, st);
    if (how == DISK) {   // saving can drop other files, which moves this one in the list
        for (which = 0; !c->de[which].pinned; which++) {}
        c->de[which].pinned = 0;
    }
    sl->lora_tag = lora_tag;
    double t0 = now_s();
    if (how == MEMORY) {
        mem_ck *k = &sl->ck[which];
        if (ink_session_restore(sl->s, k->cp, err, errlen)) {
            fprintf(stderr, "kvcache: restore failed (%s); prefilling from scratch\n", err);
            how = NONE;
        } else {
            k->used = ++c->clock;
            ck_drop_above(sl, best);
        }
    } else if (how == CROSS) {
        ck_drop_all(sl);
        mem_ck *k = &c->slots[cross_slot].ck[which];
        if (ink_session_restore(sl->s, k->cp, err, errlen)) {
            fprintf(stderr, "kvcache: cross-slot clone failed (%s); prefilling from scratch\n", err);
            how = NONE;
        } else {
            k->used = ++c->clock;
            ck_take(c, sl);
        }
    } else if (how == DISK) {
        ck_drop_all(sl);
        if (ink_session_load(sl->s, c->de[which].path, err, errlen)) {
            fprintf(stderr, "kvcache: load of %s failed (%s); prefilling from scratch\n", c->de[which].path, err);
            disk_remove(c, which);
            how = NONE;
        } else {
            c->de[which].used = ++c->clock;
            const int nh = slot_tokens(sl);
            if (nh != best || memcmp(sl->hist, P, (size_t)best * sizeof *P)) {   // never answer from another conversation
                fprintf(stderr, "kvcache: %s holds other tokens; prefilling from scratch\n", c->de[which].path);
                disk_remove(c, which);
                how = NONE;
            } else utimes(c->de[which].path, NULL);   // the next process orders files by modification time
        }
    }
    if (how == NONE) {
        ck_drop_all(sl);
        ink_session_reset(sl->s);
        best = 0;
    }
    st->restore_s = now_s() - t0;
    st->reused = best;
    st->source = how == NONE ? "none" : how == SESSION ? "session" : how == MEMORY ? "memory" : how == CROSS ? "cross" : "disk";
    *out_at = best;
    return chosen;
}

int kvcache_prefill_step(kvcache *c, int slot, const int32_t *P, int n, int split,
                         int *at, int max_tokens, float window, kvcache_stats *st, char *err, size_t errlen) {
    kv_slot *sl = &c->slots[slot];
    if (*at >= n) {
        // The saved logits may have been screened for a request with other sampling settings.
        if (ink_session_exact_logits(sl->s, err, errlen)) return -1;
        ck_take(c, sl);
        return 1;
    }
    // Streamed models read every expert once per pass, and a call under 1,024 tokens can't use the Neo's ANE path.
    // Take less now if that lets the leftover share the next pass.
    // The checkpoint before the last message is for other conversations that share the start of this one. A follow-up
    // turn already resumes from the end of the last prompt, so don't spend a whole extra pass on a few hundred tokens.
    const int cold = st->source && !strcmp(st->source, "none");
    if (!cold && split - *at < 512) split = -1;
    const int end = split > *at + 16 && split < n ? split : n;
    if (max_tokens == 2048 && end - *at > 2048 && end - *at < 3072) max_tokens = 1024;
    int target = *at + max_tokens;
    if (target > n) target = n;
    int take_split = 0;
    if (split > *at + 16 && split < n && split <= target) {
        target = split;
        take_split = 1;
    }
    int len = target - *at;
    double t0 = now_s();
    // Checkpoints must work for requests with any sampling settings. Those of ink_prefill keep what it takes to make
    // screened logits exact later. The short passes don't, so they compute exact ones now.
    ink_session_set_greedy(sl->s, 0);
    ink_session_set_screened(sl->s, len > 16 ? window : 0);
    int rc;
    if (len == 1) {
        rc = ink_decode(sl->s, P[*at], err, errlen);
    } else if (len <= 16) {
        rc = ink_forward(sl->s, P + *at, len, err, errlen);
        if (!rc) rc = ink_rollback(sl->s, len, err, errlen);
    } else {
        rc = ink_prefill(sl->s, P + *at, len, NULL, err, errlen);
    }
    st->prefill_s += now_s() - t0;
    if (rc) {
        ck_drop_all(sl);
        ink_session_reset(sl->s);
        return -1;
    }
    *at = target;
    if (take_split || *at >= n) ck_take(c, sl);
    // Save a new conversation's shared start (system prompt and tools) now, so later processes can load it.
    if (take_split && cold && c->o.dir && sl->lora_tag == 0 && split >= c->o.min_save_tokens) {
        slot_tokens(sl);
        st->saved += disk_save(c, sl, split, 1, &st->save_s);
    }
    return *at >= n ? 1 : 0;
}

ink_session *kvcache_session(kvcache *c, int slot) {
    return (slot >= 0 && slot < c->n_slots) ? c->slots[slot].s : NULL;
}

void kvcache_release(kvcache *c, int slot, int reset) {
    if (slot < 0 || slot >= c->n_slots) return;
    kv_slot *sl = &c->slots[slot];
    if (reset && sl->s) {
        ck_drop_all(sl);
        ink_session_reset(sl->s);
    }
    sl->busy = 0;
    sl->used = ++c->clock;
}

void kvcache_hand_over(kvcache *c, const int32_t *P, int n) {
    if (!c->o.dir) return;
    char err[256];
    double save_s = 0;
    for (int k = 0; k < c->n_slots; k++) {
        kv_slot *sl = &c->slots[k];
        if (!sl->s || sl->busy || sl->lora_tag) continue;
        // The live session comes first: restoring a checkpoint overwrites it.
        const int pos = slot_tokens(sl);
        if (pos >= c->o.min_save_tokens && pos == ink_session_pos(sl->s)) disk_save(c, sl, pos, 0, &save_s);
        int which = -1;
        for (int i = 0; i < sl->n_ck; i++)
            if (sl->ck[i].pos >= c->o.min_save_tokens && sl->ck[i].pos <= n && !memcmp(sl->ck[i].toks, P, (size_t)sl->ck[i].pos * sizeof *P) &&
                (which < 0 || sl->ck[i].pos > sl->ck[which].pos)) which = i;
        if (which >= 0 && !ink_session_restore(sl->s, sl->ck[which].cp, err, sizeof err)) {
            slot_tokens(sl);
            disk_save(c, sl, sl->ck[which].pos, 0, &save_s);
        }
    }
}

size_t kvcache_describe(const kvcache *c, char *out, size_t n) {
    int nck = 0, ckmax = 0, alloc = 0, busy = 0;
    for (int k = 0; k < c->n_slots; k++) {
        if (c->slots[k].s) alloc++;
        if (c->slots[k].busy) busy++;
        nck += c->slots[k].n_ck;
        for (int i = 0; i < c->slots[k].n_ck; i++)
            if (c->slots[k].ck[i].pos > ckmax) ckmax = c->slots[k].ck[i].pos;
    }
    return (size_t)snprintf(out, n,
                            "{\"slots\":%d,\"allocated_slots\":%d,\"active_slots\":%d,\"checkpoints\":%d,"
                            "\"deepest_checkpoint\":%d,\"disk_entries\":%d,\"disk_mb\":%.1f}",
                            c->n_slots, alloc, busy, nck, ckmax, c->n_de, c->disk_bytes / 1048576.0);
}
