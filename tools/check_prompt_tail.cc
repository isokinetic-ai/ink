// Does a token get the same scores after a prompt as after the same tokens read one at a time?
//
//   clang++ -std=c++17 -O2 -I Sources/Ink/include tools/check_prompt_tail.cc .build/release/Ink.o \
//     -framework Accelerate -framework Metal -framework Foundation -framework IOSurface -framework IOKit -o /tmp/tail
//   INK_DEBUG=1 INK_KV=f32 /tmp/tail MODEL.gguf TOKENS.txt [START:]LEN...
//
// START tokens are read as one prompt, then LEN more as another prompt (with FORWARD=1 in passes of up to 16 as ink-server does for
// short prompts, batched replies and guess-ahead) or one at a time, then one more token. Prints how far its
// hidden state is off after the worst of the 48 steps. Kernels that are right differ by about 1e-6, so the limit is 1e-3. That needs a
// model and formats without coarse rounding, which amplifies any difference: 8-bit dense weights (the default here, BITS), not the 1 to
// 2-bit XOR experts, and INK_KV=f32. Passes of 1 to 16 tokens have kernels of their own, as do chips with 30 or more GPU cores.
#include "ink.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
int main(int argc, char **argv) {
    if (argc < 4) return fprintf(stderr, "usage: %s MODEL.gguf TOKENS.txt [START:]LEN...\n", argv[0]), 2;
    std::vector<int32_t> toks;
    std::ifstream f(argv[2]);
    for (int32_t x; f >> x; f.ignore(1)) toks.push_back(x);
    char err[1024] = {};
    ink_model_opts opts{};
    opts.dense_bits = getenv("BITS") ? atoi(getenv("BITS")) : 8;
    ink_model *m = ink_model_open_ex(argv[1], &opts, err, sizeof err);
    if (!m) return fprintf(stderr, "%s\n", err), 2;
    constexpr int STEPS = 48, WIDTH = 2304;
    const int forward = getenv("FORWARD") != nullptr, pass = getenv("PASS") ? std::max(1, std::min(16, atoi(getenv("PASS")))) : 16;
    int bad = 0;
    for (int a = 3; a < argc; a++) {
        const char *colon = strchr(argv[a], ':');
        const int start = colon ? atoi(argv[a]) : 0, len = atoi(colon ? colon + 1 : argv[a]);
        if (len < 1 || start < 0 || start + len >= (int)toks.size()) return fprintf(stderr, "%s: not enough tokens\n", argv[a]), 2;
        std::vector<float> state[2];
        for (int single = 0; single < 2; single++) {
            ink_session *s = ink_session_new(m, 4096, err, sizeof err);
            int rc = !s || (start && ink_prefill(s, toks.data(), start, nullptr, err, sizeof err));
            if (!rc && !single && !forward) rc = ink_prefill(s, toks.data() + start, len, nullptr, err, sizeof err);
            for (int i = 0; !single && forward && !rc && i < len; i += pass) {
                const int n = std::min(pass, len - i);
                rc = ink_forward(s, toks.data() + start + i, n, err, sizeof err) || ink_rollback(s, n, err, sizeof err);
            }
            for (int i = 0; single && !rc && i < len; i++) rc = ink_decode(s, toks[start + i], err, sizeof err);
            if (rc || ink_decode(s, toks[start + len], err, sizeof err)) return fprintf(stderr, "%s\n", err), 2;
            const float *d = ink_debug_visits(s);
            if (!d) return fprintf(stderr, "set INK_DEBUG=1\n"), 2;
            state[single].assign(d, d + STEPS * WIDTH);
            ink_session_free(s);
        }
        double worst = 0;
        int at = 0;
        for (int v = 0; v < STEPS; v++) {
            double diff = 0, all = 0;
            for (int i = v * WIDTH; i < (v + 1) * WIDTH; i++) diff += pow((double)state[0][i] - state[1][i], 2), all += pow((double)state[1][i], 2);
            const double r = sqrt(diff / all);
            if (!(r <= worst)) worst = r, at = v + 1;
        }
        const bool wrong = !(worst < 1e-3);
        bad += wrong;
        printf("%-9s off by %.0e at step %d%s\n", argv[a], worst, at, wrong ? "   WRONG" : "");
    }
    return bad != 0;
}
