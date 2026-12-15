#include "gguf.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { const uint8_t *p, *end; int bad; } cur_t;

static void need(cur_t *c, size_t n) { if ((size_t)(c->end - c->p) < n) c->bad = 1; }
static uint32_t rd_u32(cur_t *c) { uint32_t v = 0; need(c, 4); if (!c->bad) { memcpy(&v, c->p, 4); c->p += 4; } return v; }
static uint64_t rd_u64(cur_t *c) { uint64_t v = 0; need(c, 8); if (!c->bad) { memcpy(&v, c->p, 8); c->p += 8; } return v; }
static void skip(cur_t *c, uint64_t n) { need(c, n); if (!c->bad) c->p += n; }

static size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static void rd_string(cur_t *c, const char **s, uint64_t *len) {
    *len = rd_u64(c);
    *s = (const char *)c->p;
    skip(c, *len);
}

static void skip_value(cur_t *c, uint32_t type) {
    if (type == 8) { const char *s; uint64_t n; rd_string(c, &s, &n); return; }
    if (type == 9) {
        uint32_t at = rd_u32(c); uint64_t n = rd_u64(c);
        for (uint64_t i = 0; i < n && !c->bad; i++) skip_value(c, at);
        return;
    }
    size_t sz = scalar_size(type);
    if (!sz) { c->bad = 1; return; }
    skip(c, sz);
}

int gguf_open(gguf_file *f, const char *path, char *err, size_t errlen) {
    memset(f, 0, sizeof *f);
    f->fd = open(path, O_RDONLY);
    if (f->fd < 0) { snprintf(err, errlen, "cannot open %s", path); return -1; }
    struct stat st;
    if (fstat(f->fd, &st) != 0) { snprintf(err, errlen, "cannot stat %s", path); close(f->fd); return -1; }
    f->size = (size_t)st.st_size;
    void *m = mmap(NULL, f->size, PROT_READ, MAP_SHARED, f->fd, 0);
    if (m == MAP_FAILED) { snprintf(err, errlen, "mmap failed for %s", path); close(f->fd); return -1; }
    f->base = m;

    cur_t c = { f->base, f->base + f->size, 0 };
    if (rd_u32(&c) != 0x46554747u) { snprintf(err, errlen, "not a GGUF file"); gguf_close(f); return -1; }
    uint32_t version = rd_u32(&c);
    if (version != 3) { snprintf(err, errlen, "unsupported GGUF version %u", version); gguf_close(f); return -1; }
    f->n_tensors = rd_u64(&c);
    f->n_kv = rd_u64(&c);
    if (f->n_tensors > 100000 || f->n_kv > 100000) { snprintf(err, errlen, "implausible GGUF header"); gguf_close(f); return -1; }
    f->kvs = calloc(f->n_kv ? f->n_kv : 1, sizeof(gguf_kv));
    f->tensors = calloc(f->n_tensors ? f->n_tensors : 1, sizeof(gguf_tensor));

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < f->n_kv && !c.bad; i++) {
        gguf_kv *kv = &f->kvs[i];
        const char *k; uint64_t kl;
        rd_string(&c, &k, &kl);
        if (c.bad) break;
        snprintf(kv->key, sizeof kv->key, "%.*s", (int)kl, k);
        kv->type = rd_u32(&c);
        if (kv->type == 8) {
            rd_string(&c, &kv->str, &kv->str_len);
        } else if (kv->type == 9) {
            kv->arr_type = rd_u32(&c);
            kv->arr_len = rd_u64(&c);
            kv->arr_data = c.p;
            for (uint64_t j = 0; j < kv->arr_len && !c.bad; j++) skip_value(&c, kv->arr_type);
        } else {
            size_t sz = scalar_size(kv->type);
            if (!sz) { c.bad = 1; break; }
            need(&c, sz);
            if (c.bad) break;
            uint64_t raw = 0; memcpy(&raw, c.p, sz); c.p += sz;
            if (kv->type == 6) { float fv; memcpy(&fv, &raw, 4); kv->v.f = fv; }
            else if (kv->type == 12) { double dv; memcpy(&dv, &raw, 8); kv->v.f = dv; }
            else if (kv->type == 1) kv->v.i = (int8_t)raw;
            else if (kv->type == 3) kv->v.i = (int16_t)raw;
            else if (kv->type == 5) kv->v.i = (int32_t)raw;
            else kv->v.u = raw;
            if (!strcmp(kv->key, "general.alignment")) alignment = kv->v.u;
        }
    }
    for (uint64_t i = 0; i < f->n_tensors && !c.bad; i++) {
        gguf_tensor *t = &f->tensors[i];
        const char *n; uint64_t nl;
        rd_string(&c, &n, &nl);
        if (c.bad) break;
        snprintf(t->name, sizeof t->name, "%.*s", (int)nl, n);
        t->n_dims = rd_u32(&c);
        if (t->n_dims > 4) { c.bad = 1; break; }
        for (uint32_t d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->n_dims; d++) t->ne[d] = rd_u64(&c);
        t->type = rd_u32(&c);
        t->offset = rd_u64(&c);
    }
    if (c.bad) { snprintf(err, errlen, "truncated or malformed GGUF"); gguf_close(f); return -1; }
    uint64_t pos = (uint64_t)(c.p - f->base);
    f->data_offset = (pos + alignment - 1) / alignment * alignment;
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        gguf_tensor *t = &f->tensors[i];
        uint64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
        t->size = gguf_row_bytes(t->type, t->ne[0]) * rows;
        t->offset += f->data_offset;
        if (t->size && t->offset + t->size > f->size) {
            snprintf(err, errlen, "tensor %s extends past end of file", t->name);
            gguf_close(f); return -1;
        }
    }
    return 0;
}

void gguf_close(gguf_file *f) {
    if (f->base) munmap((void *)f->base, f->size);
    if (f->fd > 0) close(f->fd);
    free(f->tensors);
    free(f->kvs);
    memset(f, 0, sizeof *f);
}

const gguf_tensor *gguf_find(const gguf_file *f, const char *name) {
    for (uint64_t i = 0; i < f->n_tensors; i++)
        if (!strcmp(f->tensors[i].name, name)) return &f->tensors[i];
    return NULL;
}

const gguf_kv *gguf_find_kv(const gguf_file *f, const char *key) {
    for (uint64_t i = 0; i < f->n_kv; i++)
        if (!strcmp(f->kvs[i].key, key)) return &f->kvs[i];
    return NULL;
}

const char *gguf_type_name(uint32_t type) {
    switch (type) {
        case GGUF_TYPE_F32: return "F32"; case GGUF_TYPE_F16: return "F16";
        case GGUF_TYPE_Q5_0: return "Q5_0"; case GGUF_TYPE_Q8_0: return "Q8_0";
        case GGUF_TYPE_Q4_K: return "Q4_K"; case GGUF_TYPE_Q6_K: return "Q6_K";
        case GGUF_TYPE_IQ2_XXS: return "IQ2_XXS"; case GGUF_TYPE_IQ4_NL: return "IQ4_NL";
        case GGUF_TYPE_BF16: return "BF16"; case GGUF_TYPE_Q2_0: return "Q2_0";
        case GGUF_TYPE_TQ1_5: return "TQ1_5";
        default: return "?";
    }
}

uint64_t gguf_row_bytes(uint32_t type, uint64_t ne0) {
    switch (type) {
        case GGUF_TYPE_F32: return ne0 * 4;
        case GGUF_TYPE_F16: case GGUF_TYPE_BF16: return ne0 * 2;
        case GGUF_TYPE_Q8_0: return ne0 / 32 * 34;
        case GGUF_TYPE_Q5_0: return ne0 / 32 * 22;
        case GGUF_TYPE_Q4_K: return ne0 / 256 * 144;
        case GGUF_TYPE_Q6_K: return ne0 / 256 * 210;
        case GGUF_TYPE_IQ4_NL: return ne0 / 32 * 18;
        case GGUF_TYPE_IQ2_XXS: return ne0 / 256 * 66;
        case GGUF_TYPE_Q2_0: return ne0 / 64 * 18;
        case GGUF_TYPE_TQ1_5: return ne0 / 128 * 26;
        default: return 0;
    }
}
