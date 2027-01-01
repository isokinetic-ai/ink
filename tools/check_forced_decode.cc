// Speed and cache checks on a fixed text, so that models and builds are compared on the same tokens.
//
//   clang++ -std=c++17 -O2 -I Sources/Ink/include tools/check_forced_decode.cc .build/release/Ink.o \
//     -framework Accelerate -framework Metal -framework Foundation -framework IOSurface -framework IOKit -o /tmp/forced
//   INK_RAM_MB=2560 INK_DENSE=q4 /tmp/forced MODEL.gguf TOKENS.txt PROMPT [resize]
//
// Reads PROMPT tokens as a prompt and feeds the rest one at a time. Prints wall and GPU time per token, and a hash of
// every choice. "resize" does it again with the expert cache shrunk to 60%, and again after it has grown back.
#include "ink.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <pthread/qos.h>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 4) return std::fprintf(stderr, "usage: forced MODEL.gguf TOKENS.txt PROMPT [resize]\n"), 2;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  // as the server does; decode is far slower without it
    std::vector<int32_t> t;
    std::ifstream f(argv[2]);
    for (int32_t v; f >> v; f.ignore(1)) t.push_back(v);
    const int n = std::atoi(argv[3]), total = (int)t.size();
    if (n < 1 || n + 8 > total) return std::fprintf(stderr, "need more tokens than the prompt\n"), 2;
    char err[1024] = {};
    ink_model *m = ink_model_open(argv[1], err, sizeof err);
    ink_session *s = m ? ink_session_new(m, 4096, err, sizeof err) : nullptr;
    if (!s) return std::fprintf(stderr, "%s\n", err), 1;
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const uint64_t full = (uint64_t)(std::getenv("INK_RAM_MB") ? std::atoi(std::getenv("INK_RAM_MB")) : 2560) << 20;
    uint64_t first = 0;
    const bool resize = argc > 4 && !std::strcmp(argv[4], "resize");
    for (int run = 0; run < (resize ? 3 : 1); run++) {
        if (run) std::printf("cache change: %lld bytes given back\n", (long long)ink_model_resize_cache(m, run == 1 ? full * 6 / 10 : full));
        ink_session_reset(s);
        ink_session_set_screened(s, 2.35f);  // the server's window at temperature 0.6 and min-p 0.02; without it every token reads the whole output layer
        const auto a = clock::now();
        if (ink_prefill(s, t.data(), n, nullptr, err, sizeof err)) return std::fprintf(stderr, "%s\n", err), 1;
        const auto b = clock::now();
        std::vector<double> w;
        double gpu = 0;
        uint64_t h = 1469598103934665603ull;
        for (int i = n; i < total; i++) {
            const auto c = clock::now();
            if (ink_decode(s, t[i], err, sizeof err)) return std::fprintf(stderr, "%s\n", err), 1;
            h = (h ^ (uint64_t)ink_argmax(s)) * 1099511628211ull;
            w.push_back(ms(c, clock::now()));
            gpu += ink_last_gpu_seconds(s) * 1e3;
        }
        double sum = 0;
        for (double x : w) sum += x;
        std::vector<double> o = w;
        std::sort(o.begin(), o.end());
        std::printf("prompt %d: %.1f tok/s | reply %zu: %.1f tok/s, mean %.1f ms, median %.1f, 90%% %.1f, GPU %.1f | choices %016llx\n", n,
                    n / ms(a, b) * 1e3, w.size(), w.size() / sum * 1e3, sum / w.size(), o[o.size() / 2], o[o.size() * 9 / 10], gpu / w.size(),
                    (unsigned long long)h);
        std::fflush(stdout);
        if (!run) first = h;
        else if (h != first) return std::printf("FAILED: the reply changed with the cache size\n"), 1;
    }
    ink_session_free(s);
    ink_model_close(m);
}
