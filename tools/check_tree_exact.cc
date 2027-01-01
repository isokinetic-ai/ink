// Checks that greedy draft verification leaves exactly the same model state as single-token decode, by
// comparing final hidden states bit for bit. Matching text is a weak test: rounding only shows on near-ties.
//
//   clang++ -std=c++17 -O2 -I Sources/Ink/include tools/check_tree_exact.cc .build/release/libInk.a \
//     -framework Accelerate -framework Metal -framework Foundation -framework IOSurface -o /tmp/check_tree_exact
//   INK_RAM_MB=4096 /tmp/check_tree_exact MODEL.gguf [tokens] [prompt-tokens]
//
// Decodes a greedy reply one token at a time, then replays it through trees that put the reply on every kind of
// path: chains, and branches behind wrong siblings. Set INK_RAM_MB low to also cover cache misses.
#include "ink.h"
#include "ink_tokenizer.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

constexpr int kHidden = 2304;

struct Shape {
    const char *name;
    std::vector<int32_t> parent;
    std::vector<int32_t> path;  // rows holding the real reply
};

int main(int argc, char **argv) {
    const int count = argc > 2 ? std::atoi(argv[2]) : 160, prompt_len = argc > 3 ? std::atoi(argv[3]) : 60;
    if (argc < 2 || argc > 4 || count < 16 || prompt_len < 1) {
        std::fprintf(stderr, "Usage: check_tree_exact MODEL.gguf [tokens >= 16] [prompt-tokens]\n");
        return 2;
    }
    char err[1024] = {};
    auto fail = [&] { std::fprintf(stderr, "%s\n", err); return 1; };
    std::unique_ptr<ink_model, decltype(&ink_model_close)> model(ink_model_open(argv[1], err, sizeof err), ink_model_close);
    if (!model) return fail();
    std::unique_ptr<ink_tokenizer, decltype(&ink_tokenizer_free)> tok(ink_tokenizer_open(argv[1], err, sizeof err),
                                                                      ink_tokenizer_free);
    if (!tok) return fail();
    std::unique_ptr<ink_session, decltype(&ink_session_free)> session(
        ink_session_new(model.get(), prompt_len + count + 64, err, sizeof err), ink_session_free);
    auto s = session.get();
    if (!s) return fail();
    ink_session_set_greedy(s, 1);

    std::string text;
    while (text.size() < (size_t)prompt_len * 8)
        text += "The keeper logged the weather, trimmed the lamp and wrote a Python script to sort the ships by name. ";
    std::vector<int32_t> prompt(text.size());
    prompt.resize((size_t)ink_tokenize(tok.get(), text.data(), text.size(), 0, prompt.data(), (int)prompt.size()));
    prompt.resize((size_t)prompt_len);

    auto hidden = [&](int row) -> const float * {
        size_t floats = 0;
        const float *x = ink_debug_buffer(s, "lm_x", &floats);
        return x && floats >= (size_t)(row + 1) * kHidden ? x + (size_t)row * kHidden : nullptr;
    };
    std::vector<int32_t> reply;
    std::vector<std::vector<float>> want;
    if (ink_prefill(s, prompt.data(), prompt_len, nullptr, err, sizeof err)) return fail();
    reply.push_back(ink_argmax(s));
    for (int i = 0; i < count; ++i) {
        if (ink_decode(s, reply.back(), err, sizeof err)) return fail();
        const float *x = hidden(0);
        if (!x) { std::fprintf(stderr, "final hidden states need a streamed lm_head (set INK_STREAM_LM=1)\n"); return 1; }
        want.emplace_back(x, x + kHidden);
        reply.push_back(ink_argmax(s));
    }

    const std::vector<Shape> shapes = {
        {"chain 2", {-1, 0}, {0, 1}},
        {"branch 3", {-1, 0, 0}, {0, 2}},
        {"chain 4", {-1, 0, 1, 2}, {0, 1, 2, 3}},
        {"branch 4", {-1, 0, 1, 0}, {0, 3}},
        {"branch 5", {-1, 0, 1, 0, 3}, {0, 3, 4}},
        {"branch 6", {-1, 0, 0, 1, 2, 4}, {0, 2, 4, 5}},
        {"chain 8", {-1, 0, 1, 2, 3, 4, 5, 6}, {0, 1, 2, 3, 4, 5, 6, 7}},
        {"branch 8", {-1, 0, 1, 2, 3, 0, 5, 6}, {0, 5, 6, 7}},
    };
    struct Result { int passes = 0, rows = 0, wrong = 0, first = -1; double gpu = 0, wall = 0; };
    std::map<std::string, Result> results;
    int bad = 0;
    for (size_t offset = 0; offset < shapes.size(); ++offset) {  // every shape starts at many positions
        ink_session_reset(s);
        if (ink_prefill(s, prompt.data(), prompt_len, nullptr, err, sizeof err)) return fail();
        size_t next = offset;
        for (int at = 0; at + 8 <= count;) {
            const Shape &shape = shapes[next++ % shapes.size()];
            const int n = (int)shape.parent.size(), keep = (int)shape.path.size();
            std::vector<int32_t> tokens((size_t)n);
            for (int i = 0; i < n; ++i) tokens[i] = 1000 + (at * 131 + i * 977) % 90000;  // wrong siblings
            for (int i = 0; i < keep; ++i) tokens[shape.path[i]] = reply[at + i];
            const auto start = std::chrono::steady_clock::now();
            if (ink_forward_tree(s, tokens.data(), shape.parent.data(), n, err, sizeof err)) return fail();
            Result &r = results[shape.name];
            r.wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            r.gpu += 1000 * ink_last_gpu_seconds(s);
            r.passes++;
            for (int i = 0; i < keep; ++i) {
                r.rows++;
                if (std::memcmp(hidden(shape.path[i]), want[at + i].data(), kHidden * sizeof(float))) {
                    if (r.first < 0) r.first = prompt_len + at + i;
                    r.wrong++;
                    bad++;
                }
            }
            if (ink_rollback_tree(s, shape.path.data(), keep, err, sizeof err)) return fail();
            at += keep;
        }
    }
    for (const Shape &shape : shapes) {
        const Result &r = results[shape.name];
        std::printf("%-9s %3d passes, %d of %d rows differ (first at position %d), %.1f ms GPU, %.1f ms wall\n", shape.name,
                    r.passes, r.wrong, r.rows, r.first, r.gpu / r.passes, r.wall / r.passes);
    }
    std::puts(bad ? "FAIL: verification changed the model state" : "Every verified row matches single-token decode.");
    return bad ? 1 : 0;
}
