// Replays routed expert IDs through an LRU cache to estimate SSD traffic for a slot budget.
//   cc -O2 tools/expert_cache_sim.c -o /tmp/expert_cache_sim
//   expert_cache_sim IDS.bin ORDER.bin SLOTS TOP_K [FETCH_RANKS]
// IDS.bin: one record per token, a mode byte then 48 visits x 8 expert IDs in rank order.
// ORDER.bin: 3072 int16 layer*128+expert keys, hottest first, used to prewarm the cache.
// Ranks at or past FETCH_RANKS are skipped when cold instead of being read.
#include <stdio.h>
#include <stdlib.h>

enum { VISITS = 48, REC = 1 + VISITS * 8, KEYS = 24 * 128 };
static const double MB_PER_EXPERT = 1.617;  // TQ1_5

static int cmp_long(const void *x, const void *y) {
    const long a = *(const long *)x, b = *(const long *)y;
    return (a > b) - (a < b);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s IDS.bin ORDER.bin SLOTS TOP_K [FETCH_RANKS]\n", argv[0]); return 2; }
    const int slots = atoi(argv[3]), top_k = atoi(argv[4]), fetch = argc > 5 ? atoi(argv[5]) : top_k;
    if (slots < 1 || slots > KEYS || top_k < 1 || top_k > 8) { fprintf(stderr, "bad SLOTS or TOP_K\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    const long tokens = ftell(f) / REC;
    rewind(f);
    unsigned char *ids = malloc((size_t)tokens * REC + 1);
    if (tokens < 1 || fread(ids, REC, (size_t)tokens, f) != (size_t)tokens) { fprintf(stderr, "bad %s\n", argv[1]); return 1; }
    fclose(f);
    short order[KEYS];
    f = fopen(argv[2], "rb");
    if (!f || fread(order, 2, KEYS, f) != KEYS) { fprintf(stderr, "bad %s\n", argv[2]); return 1; }
    fclose(f);

    static long last[KEYS];
    static char cached[KEYS];
    for (int i = 0; i < slots; i++) { cached[order[i]] = 1; last[order[i]] = -i; }
    long clock = 1, misses = 0, skipped = 0, *per_token = calloc((size_t)tokens, sizeof *per_token);
    for (long t = 0; t < tokens; t++) {
        const long before = misses;
        for (int v = 0; v < VISITS; v++) {
            const int layer = v < 6 ? v : v < 42 ? 6 + (v - 6) % 12 : v - 24;  // layers 6-17 loop three times
            for (int k = 0; k < top_k; k++) {
                const int e = layer * 128 + ids[t * REC + 1 + v * 8 + k];
                if (!cached[e] && k >= fetch) { skipped++; continue; }
                if (!cached[e]) {
                    int victim = -1;
                    for (int i = 0; i < KEYS; i++) if (cached[i] && (victim < 0 || last[i] < last[victim])) victim = i;
                    cached[victim] = 0;
                    cached[e] = 1;
                    misses++;
                }
                last[e] = clock++;
            }
        }
        per_token[t] = misses - before;
    }
    qsort(per_token, (size_t)tokens, sizeof *per_token, cmp_long);
    printf("slots=%d top_k=%d fetch_ranks=%d: %.1f misses/token (p50 %ld, p90 %ld), %.1f skipped, %.0f MB/token\n",
           slots, top_k, fetch, (double)misses / tokens, per_token[tokens / 2], per_token[tokens * 9 / 10],
           (double)skipped / tokens, misses * MB_PER_EXPERT / tokens);
    return 0;
}
