// ink: command-line driver for the engine, for checks and benchmarks.
//   ink info MODEL.gguf
//   ink eval MODEL.gguf --tokens 1,2,3 [--ctx N] [--dump logits.f32]
//   ink bench MODEL.gguf [--n 64] [--fill N]     (INK_PROFILE=1 for a per-kernel breakdown)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ink.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int usage(void) {
    fprintf(stderr, "usage: ink info MODEL.gguf\n"
                    "       ink eval MODEL.gguf --tokens 1,2,3 [--ctx N] [--dump logits.f32]\n"
                    "       ink bench MODEL.gguf [--n 64] [--fill N]\n"
                    "       ink kernels MODEL.gguf\n");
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

int main(int argc, char **argv) {
    if (argc < 3) return usage();
    const char *cmd = argv[1], *path = argv[2];
    const char *tokens_arg = NULL, *dump = NULL;
    int ctx = 4096, bench_n = 64, fill = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens_arg = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) bench_n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fill") && i + 1 < argc) fill = atoi(argv[++i]);
        else return usage();
    }

    char err[512] = {0};
    double t0 = now();
    ink_model *m = ink_model_open(path, err, sizeof err);
    if (!m) { fprintf(stderr, "ink: %s\n", err); return 1; }
    fprintf(stderr, "opened in %.2fs\n", now() - t0);

    if (!strcmp(cmd, "info")) {
        char out[4096];
        ink_model_describe(m, out, sizeof out);
        fputs(out, stdout);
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
        if (fill + bench_n + 1 > ctx) ctx = fill + bench_n + 1;
        ink_session *s = ink_session_new(m, ctx, err, sizeof err);
        if (!s) { fprintf(stderr, "ink: %s\n", err); return 1; }
        unsigned seed = 7;
        for (int i = 0; i < fill; i++) {
            seed = seed * 1103515245u + 12345u;
            if (ink_decode(s, (int)(seed % 200000), err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
        }
        if (ink_decode(s, 1000, err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }   // warm-up
        double gpu = 0, wall = now();
        for (int i = 0; i < bench_n; i++) {
            seed = seed * 1103515245u + 12345u;
            if (ink_decode(s, (int)(seed % 200000), err, sizeof err)) { fprintf(stderr, "ink: %s\n", err); return 1; }
            gpu += ink_last_gpu_seconds(s);
        }
        wall = now() - wall;
        printf("decode at context %d..%d: %.2f ms/token wall (%.1f tok/s), %.2f ms/token GPU (%.1f tok/s)\n",
               fill + 1, fill + bench_n, 1000 * wall / bench_n, bench_n / wall, 1000 * gpu / bench_n, bench_n / gpu);
        char rep[8192];
        if (ink_profile_report(s, rep, sizeof rep)) fputs(rep, stdout);
        ink_session_free(s);
        ink_model_close(m);
        return 0;
    }
    if (strcmp(cmd, "eval") || !tokens_arg) return usage();

    int n = 0, cap = 64;
    int *toks = malloc(cap * sizeof *toks);
    for (const char *p = tokens_arg; *p;) {
        if (n == cap) toks = realloc(toks, (cap *= 2) * sizeof *toks);
        toks[n++] = (int)strtol(p, (char **)&p, 10);
        if (*p == ',') p++;
    }

    ink_session *s = ink_session_new(m, ctx, err, sizeof err);
    if (!s) { fprintf(stderr, "ink: %s\n", err); return 1; }
    FILE *df = dump ? fopen(dump, "wb") : NULL;
    double gpu = 0, wall = now();
    for (int i = 0; i < n; i++) {
        if (ink_decode(s, toks[i], err, sizeof err) != 0) { fprintf(stderr, "ink: %s\n", err); return 1; }
        gpu += ink_last_gpu_seconds(s);
        const float *lg = ink_logits(s);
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
        static const char *names[] = {"mixed", "proj", "qn", "rel", "o", "resid", "y", "router", "act", "slots", "hb0", "hb1", "hb2", "hb3", "K0", "V0"};
        for (int k = 0; k < 16; k++) {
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
