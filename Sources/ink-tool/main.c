// ink: command-line driver for the engine, for checks and benchmarks.
//   ink info MODEL.gguf
//   ink eval MODEL.gguf --tokens 1,2,3 [--ctx N] [--dump logits.f32]
//   ink bench MODEL.gguf [--n 64] [--fill N [--in TEXT] [--repeat R]]     (INK_PROFILE=1 for a per-kernel breakdown)
//   ink eval ... --batch B                        (batched forward, B tokens per pass)
//   ink generate MODEL.gguf --tokens 1,2,3 [--n 128] [--spec K] [--dspark D.gguf]   (greedy; K = draft length)
//   ink draft MODEL.gguf --dspark D.gguf --tokens ... --start N [--every K] [--prefill] --dump drafts.bin
//       (for each anchor n = N, N+K, ...: 7 int32 draft tokens, then 7 x 200058 float32 logits)
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "ink.h"
#include "ink_tokenizer.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int usage(void) {
    fprintf(stderr, "usage: ink-tool info MODEL.gguf [--dense q8|q6|q4|q3|t3|s2|off] [--auto-pack]\n"
                    "       ink-tool pack MODEL.gguf [--out MODEL.gguf.inkx] [--dense q8|q6|q4|q3|t3|s2] [--act-rms tools/luts/dense_act_rms.f16] [--dense-weights TRAINED.s2w [--dense-q4 output,12-17]] [--experts CODED.inkq]\n"
                    "       ink-tool index MODEL.gguf DIR [--out suffix.inks] [--cap 262144] [--max-files 2000]\n"
                    "       ink-tool eval MODEL.gguf --tokens 1,2,3 [--ctx N] [--dump logits.f32] [--last-only] [--lora L.gguf] [--lora-scale F] [--dense q8|q6|q4|q3|t3|s2|off]\n"
                    "       ink-tool bench MODEL.gguf [--n 64] [--fill N [--in TEXT] [--repeat R]] [--lora L.gguf] [--lora-scale F] [--dense q8|q6|q4|q3|t3|s2|off] [--auto-pack] [--save-cache P] [--load-cache P]\n"
                    "       ink-tool kernels MODEL.gguf [--dense q8|q6|q4|q3|t3|s2|off]\n"
                    "       ink-tool generate MODEL.gguf --tokens 1,2,3 [--n 128] [--spec K | --suffix] [--dspark|--dflash D.gguf] [--lora L.gguf] [--lora-scale F] [--dense q8|q6|q4|q3|t3|s2|off] [--save-cache P] [--load-cache P]\n"
                    "       ink-tool draft MODEL.gguf --dspark|--dflash D.gguf --tokens ... --start N [--every K] [--dump drafts.bin]\n"
                    "       ink-tool taps MODEL.gguf --in seqs.bin --out taps.bin [--ctx N] [--dense q8|q6|q4|q3|t3|s2|off] [--argmax]\n"
                    "       ink-tool handoff FROM.gguf TO.gguf AT:TOKENS.i32[:MASK] ...      how well TO continues from the context FROM built\n"
                    "       ink-tool score SMALL.gguf LARGE.gguf|- NAME ...          what LARGE makes of each token in NAME.i32 that SMALL wrote (NAME.mask)\n"
                    "       ink-tool tokenize MODEL.gguf --in texts.bin --out seqs.bin\n");
    return 2;
}

static void top5(const float *logits, int *ids, float *lp) {
    float mx = -INFINITY;
    for (int i = 0; i < INK_VOCAB; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0;
    for (int i = 0; i < INK_VOCAB; i++) if (isfinite(logits[i])) sum += exp(logits[i] - mx);
    float lse = mx + (float)log(sum);
    for (int k = 0; k < 5; k++) { ids[k] = -1; lp[k] = -INFINITY; }
    for (int i = 0; i < INK_VOCAB; i++) {
        float v = logits[i] - lse;
        if (v <= lp[4]) continue;
        int k = 4;
        while (k > 0 && v > lp[k - 1]) { lp[k] = lp[k - 1]; ids[k] = ids[k - 1]; k--; }
        lp[k] = v; ids[k] = i;
    }
}

// How well one compression of a model continues from the context another one built. See usage.
static double logsum(const float *x, int n) {
    double m = x[0], s = 0;
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    for (int i = 0; i < n; i++) s += exp(x[i] - m);
    return m + log(s);
}
static void compare(const char *what, const float *p, const float *q, int n, const unsigned char *mask) {
    double kl = 0; int c = 0, same = 0;
    for (int t = 0; t < n; t++) {
        if (mask && !mask[t]) continue;
        const float *a = p + (size_t)t * INK_VOCAB, *b = q + (size_t)t * INK_VOCAB;
        const int V = 200058;
        double za = logsum(a, V), zb = logsum(b, V); int ia = 0, ib = 0;
        for (int i = 0; i < V; i++) {
            double la = a[i] - za;
            if (la > -30) kl += exp(la) * (la - (b[i] - zb));
            if (a[i] > a[ia]) ia = i;
            if (b[i] > b[ib]) ib = i;
        }
        c++; same += ia == ib;
    }
    printf("  %-34s KL %.4f  same first choice %.1f%%  (%d tokens)\n", what, kl / (c ? c : 1), 100.0 * same / (c ? c : 1), c);
}
static double secs(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int handoff(int argc, char **argv) {   // ink-tool handoff FROM.gguf TO.gguf --dense q4 AT:TOKENS.i32[:MASK] ...
    if (argc < 5) return usage();
    enum { NR = 4 };
    const int reread[NR] = {0, 256, 1024, 2048};
    ink_model_opts o = {4, 0, NULL, 0};
    char err[512] = "", path[NR][64];
    for (int a = 4; a < argc; a++) {
        if (!strcmp(argv[a], "--dense") || !strcmp(argv[a], "q4")) continue;
        char *spec = strdup(argv[a]), *f = strchr(spec, ':'); if (!f) return usage();
        *f++ = 0; char *mf = strchr(f, ':'); if (mf) *mf++ = 0;
        const int at = atoi(spec); static int32_t tok[40000]; static unsigned char mask[4096];
        FILE *h = fopen(f, "rb"); if (!h) { perror(f); return 1; }
        const int n = (int)fread(tok, 4, 40000, h); fclose(h);
        const int m = n - at; if (m < 2) return usage();
        if (mf) { h = fopen(mf, "rb"); if (!h) { perror(mf); return 1; } fread(mask, 1, sizeof mask, h); fclose(h); }
        const size_t sz = (size_t)m * INK_VOCAB * sizeof(float); float *P = malloc(sz), *Q = malloc(sz);
        printf("%s, %d tokens of context, %d after it\n", f, at, m);
#define TRY(x) do { if (x) { fprintf(stderr, "%s\n", err); return 1; } } while (0)
        double t0 = secs(); ink_model *A = ink_model_open_ex(argv[2], &o, err, sizeof err); TRY(!A); ink_context_share(A);
        double t_open = secs() - t0; ink_session *s = ink_session_new(A, n + 64, err, sizeof err); TRY(!s);
        int done = 0;
        for (int r = NR; r-- > 0;) {
            const int upto = at - reread[r]; snprintf(path[r], sizeof path[r], "/tmp/ink-handoff-%d-%d.inkkv", (int)getpid(), r); path[r][0] = upto < 16 ? 0 : path[r][0];
            if (!path[r][0]) continue;
            TRY(ink_prefill(s, tok + done, upto - done, NULL, err, sizeof err)); done = upto;
            t0 = secs(); TRY(ink_session_save(s, path[r], tok, upto, err, sizeof err));
            if (!r) printf("  open %.2f s, save %.2f s\n", t_open, secs() - t0);
        }
        TRY(ink_prefill(s, tok + at, m, Q, err, sizeof err)); ink_session_free(s); ink_model_close(A);
        t0 = secs(); ink_model *B = ink_model_open_ex(argv[3], &o, err, sizeof err); TRY(!B); t_open = secs() - t0; ink_context_share(B);
        s = ink_session_new(B, n + 64, err, sizeof err); TRY(!s);
        t0 = secs(); TRY(ink_prefill(s, tok, at, NULL, err, sizeof err)); double t_read = secs() - t0;
        TRY(ink_prefill(s, tok + at, m, P, err, sizeof err));
        const unsigned char *mk = mf ? mask : NULL;
        compare("the first model by itself", P, Q, m, mk);
        for (int r = 0; r < NR; r++) {
            if (!path[r][0]) continue;
            ink_session_reset(s); t0 = secs(); TRY(ink_session_load(s, path[r], err, sizeof err)); double t_load = secs() - t0;
            t0 = secs(); if (reread[r]) TRY(ink_prefill(s, tok + at - reread[r], reread[r], NULL, err, sizeof err)); double t_re = secs() - t0;
            TRY(ink_prefill(s, tok + at, m, Q, err, sizeof err));
            char what[80]; snprintf(what, sizeof what, "handed over, last %d read again", reread[r]); compare(what, P, Q, m, mk);
            if (r < 1 || r == 2) printf("      load %.2f s + read %.2f s, against %.2f s to read it all (open %.2f s)\n", t_load, t_re, t_read, t_open);
            unlink(path[r]);
        }
        ink_session_free(s); ink_model_close(B); free(P); free(Q); free(spec); fflush(stdout);
    }
    return 0;
}

// What the larger model B makes of a text that A wrote. For each token with MASK 1 writes nine floats: its position, KL(B, A), A's and B's
// log probability of it, A's entropy, A's lead of the first choice over the second (log), whether both have the same first choice, and A's
// entropy among the choices within 2.35 and 4 (log) of the first alone. With B missing its columns are 0.
static float near_entropy(const float *a, double first, double window) {
    double mass = 0, h = 0;
    for (int i = 0; i < 200058; i++) if (a[i] >= first - window) mass += exp(a[i] - first);
    for (int i = 0; i < 200058; i++) if (a[i] >= first - window) { const double p = exp(a[i] - first) / mass; h -= p * log(p); }
    return (float)h;
}
static void score_row(const float *b, const float *a, int32_t token, float *out) {
    const int V = 200058;
    const double za = logsum(a, V), zb = b ? logsum(b, V) : 0;
    double kl = 0, h = 0, first = -1e30, second = -1e30; int ia = 0, ib = 0;
    for (int i = 0; i < V; i++) {
        const double la = a[i] - za, lb = b ? b[i] - zb : -1e30;
        if (lb > -30) kl += exp(lb) * (lb - la);
        if (la > -30) h -= exp(la) * la;
        if (la > first) { second = first; first = la; ia = i; } else if (la > second) second = la;
        if (b && b[i] > b[ib]) ib = i;
    }
    out[1] = (float)kl; out[2] = (float)(a[token] - za); out[3] = b ? (float)(b[token] - zb) : 0;
    out[4] = (float)h; out[5] = (float)(first - second); out[6] = b && ia == ib;
    out[7] = near_entropy(a, first + za, 2.35); out[8] = near_entropy(a, first + za, 4);
}
static int score(int argc, char **argv) {   // ink-tool score A.gguf B.gguf|- NAME ...   reads NAME.i32 and NAME.mask, writes NAME.score
    if (argc < 5) return usage();
    enum { MAXN = 65536, STEP = 256 };
    char err[512] = "", path[2048];
    ink_model_opts o = {4, 0, NULL, 0};
    const int both = strcmp(argv[3], "-") ? 2 : 1;
    ink_model *m[2]; for (int k = 0; k < both; k++) TRY(!(m[k] = ink_model_open_ex(argv[2 + k], &o, err, sizeof err)));
    int32_t *tok = malloc(MAXN * 4); unsigned char *mask = malloc(MAXN);
    float *L[2] = {0}; for (int k = 0; k < both; k++) L[k] = malloc((size_t)STEP * INK_VOCAB * sizeof(float));
    for (int a = 4; a < argc; a++) {
        snprintf(path, sizeof path, "%s.i32", argv[a]); FILE *f = fopen(path, "rb"); if (!f) { perror(path); return 1; }
        const int n = (int)fread(tok, 4, MAXN, f); fclose(f);
        snprintf(path, sizeof path, "%s.mask", argv[a]); f = fopen(path, "rb"); if (!f) { perror(path); return 1; }
        if ((int)fread(mask, 1, MAXN, f) != n) { fprintf(stderr, "%s: not one byte for each token\n", path); return 1; } fclose(f);
        float *rows = malloc((size_t)n * 9 * sizeof(float)); int nr = 0; const double t0 = secs();
        ink_session *s[2]; for (int k = 0; k < both; k++) TRY(!(s[k] = ink_session_new(m[k], n + 64, err, sizeof err)));
        for (int at = 0; at < n;) {
            // Long stretches of other text need no logits, which makes them faster to read.
            int quiet = 0; while (at + quiet < n - 1 && !mask[at + quiet + 1]) quiet++;
            const int all = quiet < 64 && at < n - 1, want = all ? STEP : quiet ? quiet : 1, len = at + want > n ? n - at : want;
            for (int k = 0; k < both; k++) TRY(ink_prefill(s[k], tok + at, len, all ? L[k] : NULL, err, sizeof err));
            if (all) {
                int *which = malloc((size_t)len * sizeof *which), c = 0;
                for (int i = 0; i < len && at + i + 1 < n; i++) if (mask[at + i + 1]) which[c++] = i;
                float *out = rows + (size_t)nr * 9, *A = L[0], *B = L[1]; const int32_t *t = tok + at;
                dispatch_apply((size_t)c, DISPATCH_APPLY_AUTO, ^(size_t j) {
                    const int i = which[j]; float *r = out + j * 9; r[0] = (float)(at + i + 1);
                    score_row(B ? B + (size_t)i * INK_VOCAB : NULL, A + (size_t)i * INK_VOCAB, t[i + 1], r);
                });
                nr += c; free(which);
            }
            at += len;
        }
        for (int k = 0; k < both; k++) ink_session_free(s[k]);
        snprintf(path, sizeof path, "%s.score", argv[a]); f = fopen(path, "wb"); if (!f) { perror(path); return 1; }
        fwrite(rows, 36, (size_t)nr, f); fclose(f); free(rows);
        printf("%s: %d tokens, %d scored, %.1f s\n", argv[a], n, nr, secs() - t0); fflush(stdout);
    }
    return 0;
}

// Writes the logits for tokens START to START+N as they come out one token at a time, the way replies are written.
// Routing shortcuts such as INK_STALL_BUDGET only work there.
static int force(int argc, char **argv) {   // ink-tool force MODEL.gguf TOKENS.i32 START N OUT.f16
    if (argc != 7) return usage();
    char err[512] = "", rep[1024];
    const int start = atoi(argv[4]), n = atoi(argv[5]);
    if (start < 1 || n < 1) return usage();
    ink_model_opts o = {4, 0, NULL, 0};
    ink_model *m; TRY(!(m = ink_model_open_ex(argv[2], &o, err, sizeof err)));
    int32_t *tok = malloc((size_t)(start + n) * 4); FILE *f = fopen(argv[3], "rb"); if (!f) { perror(argv[3]); return 1; }
    if ((int)fread(tok, 4, (size_t)(start + n), f) != start + n) { fprintf(stderr, "%s: too short\n", argv[3]); return 1; } fclose(f);
    ink_session *s; TRY(!(s = ink_session_new(m, start + n + 64, err, sizeof err)));
    TRY(ink_prefill(s, tok, start, NULL, err, sizeof err));
    if (!(f = fopen(argv[6], "wb"))) { perror(argv[6]); return 1; }
    __fp16 *row = malloc(INK_VOCAB * sizeof *row); const double t0 = secs();
    for (int i = 0; i < n; i++) {     // the first row follows the first of the N tokens
        TRY(ink_decode(s, tok[start + i], err, sizeof err));
        const float *l = ink_logits(s); for (int k = 0; k < INK_VOCAB; k++) row[k] = (__fp16)l[k];
        fwrite(row, sizeof *row, INK_VOCAB, f);
    }
    fclose(f);
    if (!ink_memory_report(m, rep, sizeof rep)) *rep = 0;
    printf("%s: %.1f tok/s; %s\n", argv[6], n / (secs() - t0), rep);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "force")) return force(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "score")) return score(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "handoff")) return handoff(argc, argv);
    if (argc < 3) return usage();
    const char *cmd = argv[1], *path = argv[2];
    const char *tokens_arg = NULL, *dump = NULL, *dspark = NULL, *out_path = NULL, *in_path = NULL, *lora_path = NULL, *index_dir = NULL;
    const char *save_cache = NULL, *load_cache = NULL;
    float lora_scale = 1.0f;
    int repeat = 1, ctx = 4096, bench_n = 64, fill = 0, batch = 0, spec = 0, gen_n = 128, prefill = 0, start = -1, every = 1, dense_bits = 0, auto_pack = 0, want_argmax = 0;
    int idx_cap = 262144, idx_max_files = 2000;
    const char *act_rms = "tools/luts/dense_act_rms.f16", *dense_weights = NULL, *dense_q4 = NULL, *experts = NULL;
    int last_only = 0; // Prefill the full prompt and emit just the final logits.
    int arg0 = 3;
    if (!strcmp(cmd, "index") && argc >= 4 && argv[3][0] != '-') { index_dir = argv[3]; arg0 = 4; }
    for (int i = arg0; i < argc; i++) {
        if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens_arg = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--in") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--argmax")) want_argmax = 1;
        else if (!strcmp(argv[i], "--cap") && i + 1 < argc) idx_cap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-files") && i + 1 < argc) idx_max_files = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dense") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "q8") || !strcmp(v, "8")) dense_bits = 8;
            else if (!strcmp(v, "q6") || !strcmp(v, "6")) dense_bits = 6;
            else if (!strcmp(v, "q4") || !strcmp(v, "4")) dense_bits = 4;
            else if (!strcmp(v, "q3") || !strcmp(v, "3")) dense_bits = 3;
            else if (!strcmp(v, "t3")) dense_bits = INK_DENSE_T3;
            else if (!strcmp(v, "s2")) dense_bits = INK_DENSE_S2;
            else if (!strcmp(v, "off") || !strcmp(v, "none") || !strcmp(v, "raw")) dense_bits = -1;
            else return usage();
        }
        else if (!strcmp(argv[i], "--act-rms") && i + 1 < argc) act_rms = argv[++i];
        else if (!strcmp(argv[i], "--dense-weights") && i + 1 < argc) dense_weights = argv[++i];
        else if (!strcmp(argv[i], "--dense-q4") && i + 1 < argc) dense_q4 = argv[++i];
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) experts = argv[++i];
        else if (!strcmp(argv[i], "--auto-pack")) auto_pack = 1;
        else if (!strcmp(argv[i], "--save-cache") && i + 1 < argc) save_cache = argv[++i];
        else if (!strcmp(argv[i], "--load-cache") && i + 1 < argc) load_cache = argv[++i];
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) bench_n = gen_n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) repeat = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fill") && i + 1 < argc) fill = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--spec") && i + 1 < argc) spec = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--suffix")) { if (spec == 0) spec = 12; }
        else if (!strcmp(argv[i], "--last-only") && !strcmp(cmd, "eval")) last_only = prefill = 1;
        else if (!strcmp(argv[i], "--prefill")) prefill = 1;
        else if ((!strcmp(argv[i], "--dspark") || !strcmp(argv[i], "--dflash") || !strcmp(argv[i], "--drafter")) && i + 1 < argc) dspark = argv[++i];
        else if (!strcmp(argv[i], "--lora") && i + 1 < argc) lora_path = argv[++i];
        else if (!strcmp(argv[i], "--lora-scale") && i + 1 < argc) lora_scale = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--start") && i + 1 < argc) start = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--every") && i + 1 < argc) every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) gen_n = atoi(argv[++i]);
        else return usage();
    }

    if (repeat < 1 || (repeat > 1 && (strcmp(cmd, "bench") || fill < 1 || load_cache))) return usage();
    if (!strcmp(cmd, "bench") && in_path && fill < 1) return usage();
    if (!strcmp(cmd, "bench")) setenv("INK_PROFILE_READONLY", "1", 1);   // random tokens say nothing about real replies
    char err[512] = {0};
    double t0 = now();
    if (!strcmp(cmd, "pack")) {
        int pb = dense_bits > 0 ? dense_bits : 8;
        if (ink_pack_sidecar_rms(path, out_path, pb, pb == INK_DENSE_S2 ? dense_weights : act_rms, dense_q4, experts, err, sizeof err) != 0) { fprintf(stderr, "ink: %s\n", err); return 1; }
        fprintf(stderr, "packed sidecar (dense=%s%d%s%s) in %.2fs\n", pb == INK_DENSE_T3 ? "t" : pb == INK_DENSE_S2 ? "s" : "q", pb == INK_DENSE_T3 ? 3 : pb == INK_DENSE_S2 ? 2 : pb, dense_q4 ? ", q4 for " : "", dense_q4 ? dense_q4 : "", now() - t0);
        return 0;
    }
    if (!strcmp(cmd, "index")) {
        if (!index_dir) return usage();
        const char *dst = out_path ? out_path : "suffix.inks";
        ink_tokenizer *tok = ink_tokenizer_open(path, err, sizeof err);
        if (!tok) { fprintf(stderr, "ink: %s\n", err); return 1; }
        ink_suffix_cache *sc = ink_suffix_new(idx_cap);
        ink_suffix_stats st = {0};
        if (ink_suffix_seed_dir(sc, tok, index_dir, idx_max_files, 512 * 1024, &st) < 0) {
            fprintf(stderr, "ink: failed to index %s\n", index_dir);
            ink_suffix_free(sc); ink_tokenizer_free(tok); return 1;
        }
        if (ink_suffix_save(sc, dst) != 0) {
            fprintf(stderr, "ink: failed to save %s\n", dst);
            ink_suffix_free(sc); ink_tokenizer_free(tok); return 1;
        }
        fprintf(stderr, "indexed %d files (%d skipped), %d tokens (%d retained / %d cap) -> %s in %.2fs\n",
                st.files_indexed, st.files_skipped, st.tokens_added, st.total_tokens, st.capacity, dst, now() - t0);
        ink_suffix_free(sc);
        ink_tokenizer_free(tok);
        return 0;
    }
    if (!strcmp(cmd, "tokenize")) {
        if (!in_path || !out_path) return usage();
        ink_tokenizer *tok = ink_tokenizer_open(path, err, sizeof err);
        if (!tok) { fprintf(stderr, "ink: %s\n", err); return 1; }
        FILE *fi = fopen(in_path, "rb");
        if (!fi) { fprintf(stderr, "ink: cannot open %s\n", in_path); ink_tokenizer_free(tok); return 1; }
        uint32_t n_seqs = 0;
        if (fread(&n_seqs, 4, 1, fi) != 1) { fclose(fi); ink_tokenizer_free(tok); return 1; }
        FILE *fo = fopen(out_path, "wb");
        if (!fo) { fprintf(stderr, "ink: cannot create %s\n", out_path); fclose(fi); ink_tokenizer_free(tok); return 1; }
        fwrite(&n_seqs, 4, 1, fo);
        size_t tot = 0;
        for (uint32_t si = 0; si < n_seqs; si++) {
            uint32_t blen = 0;
            if (fread(&blen, 4, 1, fi) != 1) { fprintf(stderr, "ink: truncated %s\n", in_path); fclose(fi); fclose(fo); ink_tokenizer_free(tok); return 1; }
            char *buf = (char *)malloc(blen + 1);
            if (blen && fread(buf, 1, blen, fi) != blen) { free(buf); fclose(fi); fclose(fo); ink_tokenizer_free(tok); return 1; }
            buf[blen] = '\0';
            int need = ink_tokenize(tok, buf, blen, 1, NULL, 0);
            int32_t *ids = (int32_t *)malloc((size_t)(need > 0 ? need : 1) * sizeof(int32_t));
            int got = need > 0 ? ink_tokenize(tok, buf, blen, 1, ids, need) : 0;
            uint32_t ugot = (uint32_t)got;
            fwrite(&ugot, 4, 1, fo);
            if (got > 0) fwrite(ids, sizeof(int32_t), (size_t)got, fo);
            tot += (size_t)got;
            free(ids); free(buf);
        }
        fprintf(stderr, "tokenized %u seqs (%zu tokens) -> %s in %.2fs\n", n_seqs, tot, out_path, now() - t0);
        fclose(fi); fclose(fo); ink_tokenizer_free(tok);
        return 0;
    }
    ink_model_opts mopts = { dense_bits, auto_pack, NULL };
    ink_model *m = ink_model_open_ex(path, &mopts, err, sizeof err);
    if (!m) { fprintf(stderr, "ink: %s\n", err); return 1; }
    fprintf(stderr, "opened in %.2fs\n", now() - t0);
    if (!strcmp(cmd, "taps")) {
        if (!in_path || !out_path) { ink_model_close(m); return usage(); }
        FILE *fi = fopen(in_path, "rb");
        if (!fi) { fprintf(stderr, "ink: cannot open %s\n", in_path); ink_model_close(m); return 1; }
        uint32_t n_seqs = 0;
        if (fread(&n_seqs, 4, 1, fi) != 1 || n_seqs == 0) {
            fprintf(stderr, "ink: invalid seqs file %s\n", in_path); fclose(fi); ink_model_close(m); return 1;
        }
        FILE *fo = fopen(out_path, "wb");
        if (!fo) { fprintf(stderr, "ink: cannot create %s\n", out_path); fclose(fi); ink_model_close(m); return 1; }
        const char magic[8] = {'I','N','K','T','0','0','0','1'};
        uint32_t has_am = want_argmax ? 1u : 0u;
        fwrite(magic, 1, 8, fo);
        fwrite(&n_seqs, 4, 1, fo);
        fwrite(&has_am, 4, 1, fo);
        ink_session *s = ink_session_new(m, ctx, err, sizeof err);
        if (!s) { fprintf(stderr, "ink: %s\n", err); fclose(fi); fclose(fo); ink_model_close(m); return 1; }
        double ts0 = now();
        size_t tot_toks = 0;
        for (uint32_t si = 0; si < n_seqs; si++) {
            uint32_t slen = 0;
            if (fread(&slen, 4, 1, fi) != 1 || slen == 0 || (int)slen > ctx) {
                fprintf(stderr, "ink: bad seq %u length %u (ctx=%d)\n", si, slen, ctx);
                ink_session_free(s); fclose(fi); fclose(fo); ink_model_close(m); return 1;
            }
            int32_t *stoks = (int32_t *)malloc((size_t)slen * sizeof(int32_t));
            if (fread(stoks, sizeof(int32_t), slen, fi) != slen) {
                fprintf(stderr, "ink: truncated seq %u\n", si);
                free(stoks); ink_session_free(s); fclose(fi); fclose(fo); ink_model_close(m); return 1;
            }
            uint16_t *taps = (uint16_t *)malloc((size_t)slen * 9216u * sizeof(uint16_t));
            int32_t *am = want_argmax ? (int32_t *)malloc((size_t)slen * sizeof(int32_t)) : NULL;
            if (ink_extract_taps(s, stoks, (int)slen, taps, am, err, sizeof err) != 0) {
                fprintf(stderr, "ink: extract_taps failed on seq %u: %s\n", si, err);
                free(am); free(taps); free(stoks); ink_session_free(s); fclose(fi); fclose(fo); ink_model_close(m); return 1;
            }
            fwrite(&slen, 4, 1, fo);
            fwrite(stoks, sizeof(int32_t), slen, fo);
            if (am) fwrite(am, sizeof(int32_t), slen, fo);
            fwrite(taps, sizeof(uint16_t), (size_t)slen * 9216u, fo);
            tot_toks += slen;
            free(am); free(taps); free(stoks);
        }
        double dt = now() - ts0;
        fprintf(stderr, "extracted %u seqs (%zu tokens, argmax=%d) -> %s in %.2fs (%.0f tok/s)\n",
                n_seqs, tot_toks, want_argmax, out_path, dt, tot_toks / dt);
        ink_session_free(s); fclose(fi); fclose(fo); ink_model_close(m);
        return 0;
    }
    ink_lora *lora = NULL;
    if (lora_path) {
        double lt0 = now();
        lora = ink_lora_open(m, lora_path, err, sizeof err);
        if (!lora) { fprintf(stderr, "ink: %s\n", err); return 1; }
        char ldesc[256];
        ink_lora_describe(lora, ldesc, sizeof ldesc);
        fprintf(stderr, "loaded lora %s in %.2fs (scale=%.2f)\n", ldesc, now() - lt0, lora_scale);
    }

    if (!strcmp(cmd, "info")) {
        char out[4096], mem[512];
        ink_model_describe(m, out, sizeof out);
        fputs(out, stdout);
        if (ink_memory_report(m, mem, sizeof mem)) fputs(mem, stdout);
        ink_model_close(m);
        return 0;
    }
    if (!strcmp(cmd, "kernels")) {
        char out[4096];
        ink_microbench(m, out, sizeof out);
        fputs(out, stdout);
        ink_model_close(m);
        return 0;
    }
    if (!strcmp(cmd, "bench")) {
        int cached_pos = 0;
        if (load_cache) {
            cached_pos = ink_cache_inspect(m, load_cache, NULL, 0, NULL, NULL, err, sizeof err);
            if (cached_pos < 0) { fprintf(stderr, "ink: %s\n", err); return 1; }
        }
        if (cached_pos + fill + bench_n + 1 > ctx) ctx = cached_pos + fill + bench_n + 1;
        ink_session *s = ink_session_new(m, ctx, err, sizeof err);
        if (!s) { fprintf(stderr, "ink: %s\n", err); return 1; }
        if (lora && ink_session_set_lora(s, lora, lora_scale, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
        if (load_cache) {
            double lt0 = now();
            if (ink_session_load(s, load_cache, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
            fprintf(stderr, "loaded cache (%d tokens) in %.3fs\n", ink_session_pos(s), now() - lt0);
        }
        unsigned seed = 7;
        if (fill > 0) {
            int32_t *ft = malloc((size_t)fill * sizeof *ft);
            if (!ft) return 1;
            if (in_path) {
                FILE *f = fopen(in_path, "rb");
                if (!f) { perror(in_path); return 1; }
                if (fseek(f, 0, SEEK_END)) return 1;
                long len = ftell(f);
                if (len <= 0 || fseek(f, 0, SEEK_SET)) return 1;
                char *text = malloc((size_t)len);
                if (!text || fread(text, 1, (size_t)len, f) != (size_t)len) return 1;
                fclose(f);
                ink_tokenizer *tok = ink_tokenizer_open(path, err, sizeof err);
                if (!tok) { fprintf(stderr, "ink: %s\n", err); return 1; }
                int count = ink_tokenize(tok, text, (size_t)len, 0, ft, fill);
                ink_tokenizer_free(tok);
                free(text);
                if (count < fill) { fprintf(stderr, "ink: need %d tokens, got %d\n", fill, count); return 1; }
            } else {
                for (int i = 0; i < fill; i++) { seed = seed * 1103515245u + 12345u; ft[i] = (int)(seed % 200000); }
            }
            for (int r = 0; r < repeat; r++) {
                if (r) ink_session_reset(s);
                double pfw0 = now();
                if (ink_prefill(s, ft, fill, NULL, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); free(ft); return 1; }
                double pfw = now() - pfw0, pfg = ink_last_gpu_seconds(s);
                if (repeat > 1) fprintf(stderr, "run %d/%d argmax %d ", r + 1, repeat, ink_argmax(s));
                fprintf(stderr, "prefill %d tokens: %.2fs wall (%.1f tok/s), %.2fs GPU (%.1f tok/s)\n",
                        fill, pfw, fill / (pfw > 0 ? pfw : 1e-9), pfg, fill / (pfg > 0 ? pfg : 1e-9));
            }
            free(ft);
        }
        if (save_cache) {
            double st0 = now();
            if (ink_session_save(s, save_cache, NULL, 0, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
            fprintf(stderr, "saved cache (%d tokens) in %.3fs\n", ink_session_pos(s), now() - st0);
        }
        int base_pos = ink_session_pos(s);
        if (!getenv("INK_BENCH_FULL_LM")) ink_session_set_greedy(s, 1);
        if (ink_decode(s, 1000, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }   // warm-up
        double gpu = 0, wall = now();
        int passes = 0;
        for (int i = 0; i < bench_n;) {
            int L = batch > 0 ? (bench_n - i < batch ? bench_n - i : batch) : 1;
            int32_t chunk[16];
            for (int k = 0; k < L; k++) { seed = seed * 1103515245u + 12345u; chunk[k] = (int)(seed % 200000); }
            int rc = batch > 0 ? ink_forward(s, chunk, L, err, sizeof err) : ink_decode(s, chunk[0], err, sizeof err);
            if (rc) { fprintf(stderr, "ink: %s\n", err); return 1; }
            gpu += ink_last_gpu_seconds(s);
            i += L; passes++;
        }
        wall = now() - wall;
        if (batch > 0) printf("batched forward, %d tokens per pass: %.2f ms/pass GPU\n", batch, 1000 * gpu / passes);
        printf("decode at context %d..%d: %.2f ms/token wall (%.1f tok/s), %.2f ms/token GPU (%.1f tok/s)\n",
               base_pos + 1, base_pos + bench_n, 1000 * wall / bench_n, bench_n / wall, 1000 * gpu / bench_n, bench_n / gpu);
        char mem[512];
        if (ink_memory_report(m, mem, sizeof mem)) fputs(mem, stdout);
        char rep[8192];
        if (ink_profile_report(s, rep, sizeof rep)) fputs(rep, stdout);
        ink_session_free(s);
        ink_model_close(m);
        return 0;
    }
    if (strcmp(cmd, "eval") && strcmp(cmd, "generate") && strcmp(cmd, "draft")) return usage();
    if (!tokens_arg || !*tokens_arg) return usage();

    int n = 0, cap = 64;
    int *toks = malloc(cap * sizeof *toks);
    for (const char *p = tokens_arg; *p;) {
        if (n == cap) toks = realloc(toks, (cap *= 2) * sizeof *toks);
        toks[n++] = (int)strtol(p, (char **)&p, 10);
        if (*p == ',') p++;
    }

    ink_drafter *dr = NULL;
    if (dspark) {
        dr = ink_drafter_open(m, dspark, err, sizeof err);
        if (!dr) { fprintf(stderr, "ink: %s\n", err); return 1; }
    }
    if (!strcmp(cmd, "draft")) {
        if (!dr || start < 1 || start >= n || every < 1 || every > 16) return usage();
        if (n + 32 > ctx) ctx = n + 32;
        ink_session *s = ink_session_new(m, ctx, err, sizeof err);
        if (!s || ink_session_set_drafter(s, dr, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
        if (prefill) {
            if (ink_prefill(s, toks, start, NULL, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
        } else {   // decode matches the reference most closely
            for (int i = 0; i < start; i++)
                if (ink_decode(s, toks[i], err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
        }
        FILE *df = dump ? fopen(dump, "wb") : NULL;
        if (dump && !df) { perror(dump); return 1; }
        // Requesting full logits bypasses the serving shortlist.
        float *lg = df ? malloc((size_t)7 * 200058 * sizeof(float)) : NULL;
        if (df && !lg) { fclose(df); return 1; }
        int anchors = 0, acc_total = 0;
        double dgpu = 0;
        for (int at = start; at + 8 <= n; at += every) {
            int32_t d[7];
            float cf[7];
            if (ink_draft(s, toks[at], 7, d, cf, lg, err, sizeof err) < 0) { fprintf(stderr, "ink: %s\n", err); return 1; }
            dgpu += ink_last_gpu_seconds(s);
            int acc = 0;
            while (acc < 7 && d[acc] == toks[at + 1 + acc]) acc++;
            acc_total += acc; anchors++;
            printf("anchor %5d: accept %d  [", at, acc);
            for (int k = 0; k < 7; k++) printf("%s%d", k ? ", " : "", d[k]);
            printf("]  p [");
            for (int k = 0; k < 7; k++) printf("%s%.2f", k ? " " : "", cf[k]);
            printf("]\n");
            if (df) { fwrite(d, sizeof(int32_t), 7, df); fwrite(lg, sizeof(float), (size_t)7 * 200058, df); }
            // advance with single-token decodes (so a profile's mvs_b time is the drafter's alone)
            int len = every < n - at ? every : n - at;
            for (int k = 0; k < len; k++)
                if (ink_decode(s, toks[at + k], err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
        }
        if (df) fclose(df);
        char rep[8192];
        if (ink_profile_report(s, rep, sizeof rep)) fputs(rep, stderr);
        fprintf(stderr, "%d anchors, mean accepted %.2f of 7; draft %.2f ms GPU each\n", anchors,
                (double)acc_total / (anchors ? anchors : 1), 1000 * dgpu / (anchors ? anchors : 1));
        ink_session_free(s);
        ink_drafter_close(dr);
        ink_model_close(m);
        return 0;
    }

    if (!strcmp(cmd, "generate")) {
        int cached_pos = 0;
        if (load_cache) {
            cached_pos = ink_cache_inspect(m, load_cache, NULL, 0, NULL, NULL, err, sizeof err);
            if (cached_pos < 0) { fprintf(stderr, "ink: %s\n", err); return 1; }
        }
        if (n + gen_n + 32 > ctx) ctx = n + gen_n + 32;
        if (cached_pos + gen_n + 32 > ctx) ctx = cached_pos + gen_n + 32;
        ink_session *s = ink_session_new(m, ctx, err, sizeof err);
        if (!s) { fprintf(stderr, "ink: %s\n", err); return 1; }
        if (lora && ink_session_set_lora(s, lora, lora_scale, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
        if (dr && ink_session_set_drafter(s, dr, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
        if (load_cache) {
            double lt0 = now();
            if (ink_session_load(s, load_cache, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
            fprintf(stderr, "loaded cache (%d tokens) in %.3fs\n", ink_session_pos(s), now() - lt0);
        }
        int32_t *prompt = malloc(n * sizeof *prompt), *out = malloc((gen_n > 0 ? gen_n : 1) * sizeof *out);
        for (int i = 0; i < n; i++) prompt[i] = toks[i];
        const int32_t stop[] = {200006};
        ink_gen_stats st = {0};
        int uncached = n - ink_session_pos(s);
        double w0 = now();
        int got = 0;
        if (gen_n == 0) {
            int start_pos = ink_session_pos(s);
            if (n > start_pos) {
                if (ink_prefill(s, prompt + start_pos, n - start_pos, NULL, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
                st.prefill_gpu_seconds = st.gpu_seconds = ink_last_gpu_seconds(s);
            }
        } else {
            got = ink_generate(s, prompt, n, out, gen_n, spec, stop, 1, &st, err, sizeof err);
        }
        double w = now() - w0;
        if (got < 0) { fprintf(stderr, "ink: %s\n", err); return 1; }
        if (save_cache) {
            double st0 = now();
            if (ink_session_save(s, save_cache, NULL, 0, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
            fprintf(stderr, "saved cache (%d tokens) in %.3fs\n", ink_session_pos(s), now() - st0);
        }
        for (int i = 0; i < got; i++) printf("%s%d", i ? "," : "", out[i]);
        printf("\n");
        if (got > 0) {
            const double pf = st.prefill_wall_seconds, decode = w - pf;
            fprintf(stderr, "wall phases: prefill %.6f s (%.2f tok/s), decode %.6f s (%.2f tok/s)\n",
                    pf, uncached > 0 && pf > 0 ? uncached / pf : 0,
                    decode, decode > 0 ? (got - 1) / decode : 0);
        }
        double dec = st.gpu_seconds - st.prefill_gpu_seconds;
        if (st.prefill_gpu_seconds > 0)
            fprintf(stderr, "prompt %d tokens: prefill %.1f ms GPU (%.0f tok/s)\n", n, st.prefill_gpu_seconds * 1000, n / st.prefill_gpu_seconds);
        else
            fprintf(stderr, "prompt %d tokens: 100%% cached (0.0 ms prefill)\n", n);
        if (got > 0) {
            fprintf(stderr, "generated %d tokens in %d passes: %.1f tok/s (GPU), %.2f tokens/pass", got, st.passes,
                    got / (dec > 0 ? dec : 1e-9), (double)got / (st.passes ? st.passes : 1));
            if (spec) fprintf(stderr, ", drafts accepted %d/%d", st.accepted, st.drafted);
            if (st.draft_gpu_seconds > 0) fprintf(stderr, " (drafting %.0f ms GPU)", st.draft_gpu_seconds * 1000);
            fprintf(stderr, "; wall %.2fs\n", w);
        }
        char mem[512];
        if (ink_memory_report(m, mem, sizeof mem)) fputs(mem, stderr);
        char rep[8192];
        if (ink_profile_report(s, rep, sizeof rep)) fputs(rep, stderr);
        ink_session_free(s);
        ink_model_close(m);
        return 0;
    }
    ink_session *s = ink_session_new(m, ctx, err, sizeof err);
    if (!s) { fprintf(stderr, "ink: %s\n", err); return 1; }
    if (lora && ink_session_set_lora(s, lora, lora_scale, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
    FILE *df = dump ? fopen(dump, "wb") : NULL;
    double gpu = 0, wall = now();
    float *pf_all = NULL;
    if (prefill) {
        if (!last_only) pf_all = malloc((size_t)n * INK_VOCAB * sizeof(float));
        if (ink_prefill(s, toks, n, pf_all, err, sizeof err) != 0) { fprintf(stderr, "ink: %s\n", err); return 1; }
        gpu = ink_last_gpu_seconds(s);
    }
    for (int i = last_only ? n - 1 : 0; i < n; i++) {
        const float *lg;
        if (prefill) {
            lg = last_only ? ink_logits(s) : pf_all + (size_t)i * INK_VOCAB;
            goto have_logits;
        }
        static const int batch_until = -2;
        static int until = -2;
        if (until == -2) until = getenv("INK_BATCH_UNTIL") ? atoi(getenv("INK_BATCH_UNTIL")) : n;
        (void)batch_until;
        if (batch > 0 && i < until) {
            static int base = 0, len = 0;
            if (i == base + len) {
                base = i; len = n - i < batch ? n - i : batch;
                if (i + len > until) len = until - i;
                int32_t chunk[16];
                for (int k = 0; k < len; k++) chunk[k] = toks[i + k];
                if (ink_forward(s, chunk, len, err, sizeof err) != 0) { fprintf(stderr, "ink: %s\n", err); return 1; }
                gpu += ink_last_gpu_seconds(s);
            }
            lg = ink_batch_logits(s) + (size_t)(i - base) * INK_VOCAB;
        } else {
            if (ink_decode(s, toks[i], err, sizeof err) != 0) { fprintf(stderr, "ink: %s\n", err); return 1; }
            gpu += ink_last_gpu_seconds(s);
            lg = ink_logits(s);
        }
    have_logits:
        if (df) fwrite(lg, sizeof(float), INK_VOCAB, df);
        const float *dv = ink_debug_visits(s);
        if (dv && getenv("INK_DEBUG_OUT")) {
            FILE *vf = fopen(getenv("INK_DEBUG_OUT"), i ? "ab" : "wb");
            fwrite(dv, sizeof(float), 48 * 2304, vf);
            fclose(vf);
        }
        int ids[5]; float lp[5];
        top5(lg, ids, lp);
        printf("%d %d", i, toks[i]);
        for (int k = 0; k < 5; k++) printf(" %d:%.3f", ids[k], lp[k]);
        printf("\n");
    }
    wall = now() - wall;
    if (df) fclose(df);
    if (getenv("INK_DEBUG_DIR")) {
        static const char *names[] = {"mixed", "proj", "qn", "rel", "o", "resid", "y", "router", "act", "slots", "hb0", "hb1", "hb2", "hb3", "K0", "V0", "p_o", "p_qn"};
        for (int k = 0; k < 18; k++) {
            size_t nf = 0;
            const float *b = ink_debug_buffer(s, names[k], &nf);
            char fn[1024];
            snprintf(fn, sizeof fn, "%s/%s.f32", getenv("INK_DEBUG_DIR"), names[k]);
            FILE *f = fopen(fn, "wb");
            if (f && b) { fwrite(b, sizeof(float), nf, f); fclose(f); }
        }
    }
    fprintf(stderr, "%d tokens: %.1f ms/token wall, %.1f ms/token GPU (%.1f tok/s)\n",
            n, 1000 * wall / n, 1000 * gpu / n, n / wall);
    ink_session_free(s);
    ink_model_close(m);
    free(toks);
    return 0;
}
