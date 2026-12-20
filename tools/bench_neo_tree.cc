// Fixed-work greedy tree verification. Build with the release libInk.a (see PERFORMANCE.md).
#include "ink.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>

int main(int argc, char **argv) {
    const int rounds = argc == 3 ? std::atoi(argv[2]) : 6;
    if ((argc != 2 && argc != 3) || rounds < 1 || rounds > 1000) {
        std::fprintf(stderr, "Usage: bench_neo_tree MODEL.gguf [rounds (1-1000)]\n");
        return 2;
    }
    char err[1024] = {};
    auto fail = [&] { std::fprintf(stderr, "%s\n", err); return 1; };
    std::unique_ptr<ink_model, decltype(&ink_model_close)> model(
        ink_model_open(argv[1], err, sizeof err), ink_model_close);
    if (!model) return fail();
    std::unique_ptr<ink_session, decltype(&ink_session_free)> session(
        ink_session_new(model.get(), 4096, err, sizeof err), ink_session_free);
    auto s = session.get();
    if (!s) return fail();
    ink_session_set_greedy(s, 1);

    // Rotate the widths across positions. Commit only the root so that the
    // next input never depends on the measured implementation's predictions.
    const int32_t parent[] = {-1, 0, 0, 1, 1, 2, 2, 3};
    const int32_t path[] = {0};
    uint32_t seed = 7;
    std::puts("round,rows,gpu_ms,wall_ms,argmax");
    for (int r = 0; r <= rounds; ++r) {
        ink_session_reset(s);
        if (ink_decode(s, 1, err, sizeof err)) return fail();
        for (int j = 0; j < 7; ++j) {
            int n = 2 + (r + j) % 7;
            int32_t tokens[8];
            for (auto &t : tokens) {
                seed = seed * 1103515245u + 12345u;
                t = seed % 200000u;
            }
            auto start = std::chrono::steady_clock::now();
            if (ink_forward_tree(s, tokens, parent, n, err, sizeof err)) return fail();
            auto elapsed = std::chrono::steady_clock::now() - start;
            if (r > 0) {
                std::printf("%d,%d,%.3f,%.3f,", r, n, 1000 * ink_last_gpu_seconds(s),
                            std::chrono::duration<double, std::milli>(elapsed).count());
                const auto *pred = ink_batch_argmax(s);
                for (int i = 0; i < n; ++i) std::printf("%s%d", i ? " " : "", pred[i]);
                std::puts("");
            }
            if (ink_rollback_tree(s, path, 1, err, sizeof err)) return fail();
        }
    }
    char report[16384];
    if (ink_profile_report(s, report, sizeof report)) std::fputs(report, stderr);
}
