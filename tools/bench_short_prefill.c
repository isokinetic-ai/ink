// Times short prefill passes that continue a session, such as tool results, and writes the logits after each size.
//
//   ink-tool tokenize MODEL --in texts.bin --out tokens.bin     (at least 1,600 tokens plus the sizes below)
//   clang -O2 -ISources/Ink/include -c tools/bench_short_prefill.c -o /tmp/bsp.o
//   clang++ /tmp/bsp.o .build/release/libInk.a -o /tmp/bsp -framework Foundation -framework Metal -framework IOSurface
//     -framework Accelerate -framework CoreML
//   INK_RAM_MB=3584 /tmp/bsp MODEL tokens.bin logits.f32 [reps] [sizes...]
//
// WINDOW=6.6 screens the output layer as the server does. INK_PF_TRACE=1 and INK_PROFILE=1 work as usual.
#include "ink.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { CONTEXT = 1600, MAX_SIZES = 16, MAX_REPS = 64 };

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
    char err[512] = "";
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL tokens.bin logits.f32 [reps] [sizes...]\n", argv[0]); return 2; }
    setenv("INK_PROFILE_READONLY", "1", 1);
    int reps = argc > 4 ? atoi(argv[4]) : 5, sizes[MAX_SIZES] = {24, 43, 86, 130, 181}, n_sizes = 5, need = CONTEXT;
    if (reps < 1 || reps > MAX_REPS) { fprintf(stderr, "reps must be 1-%d\n", MAX_REPS); return 2; }
    if (argc > 5) for (n_sizes = 0; n_sizes < MAX_SIZES && 5 + n_sizes < argc; n_sizes++) sizes[n_sizes] = atoi(argv[5 + n_sizes]);
    for (int i = 0; i < n_sizes; i++) need += sizes[i];

    FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
    uint32_t head[2];
    if (!in || !out || fread(head, 4, 2, in) != 2 || (int)head[1] < need) { fprintf(stderr, "need %d tokens in %s\n", need, argv[2]); return 1; }
    int32_t *tokens = malloc(need * sizeof *tokens);
    if (fread(tokens, 4, need, in) != (size_t)need) return 1;
    ink_model *m = ink_model_open(argv[1], err, sizeof err);
    ink_session *s = m ? ink_session_new(m, need + 64, err, sizeof err) : NULL;
    if (!s || ink_prefill(s, tokens, CONTEXT, NULL, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    if (getenv("WINDOW")) ink_session_set_screened(s, atof(getenv("WINDOW")));

    for (int i = 0, at = CONTEXT; i < n_sizes; at += sizes[i++]) {
        double wall[MAX_REPS], gpu[MAX_REPS];
        ink_checkpoint *cp = ink_session_checkpoint(s, err, sizeof err);
        for (int r = 0; r < reps; r++) {
            if (!cp || ink_session_restore(s, cp, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
            double t0 = now();
            if (ink_prefill(s, tokens + at, sizes[i], NULL, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
            wall[r] = now() - t0;
            gpu[r] = ink_last_gpu_seconds(s);
        }
        const double first = wall[0];   // the only one whose experts were not just used
        fwrite(ink_logits(s), sizeof(float), INK_VOCAB, out);
        qsort(wall, reps, sizeof *wall, cmp);
        qsort(gpu, reps, sizeof *gpu, cmp);
        printf("%4d tokens: first %5.0f ms, median %5.0f, best %5.0f | GPU median %5.0f | top %d\n", sizes[i], first * 1e3,
               wall[reps / 2] * 1e3, wall[0] * 1e3, gpu[reps / 2] * 1e3, ink_argmax(s));
        ink_checkpoint_free(cp);
    }
    fclose(out);
    if (getenv("INK_PROFILE")) {
        char report[16384];
        ink_profile_report(s, report, sizeof report);
        puts(report);
    }
    ink_session_free(s);
    ink_model_close(m);
    return 0;
}
