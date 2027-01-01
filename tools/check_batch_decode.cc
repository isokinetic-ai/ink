// Do replies decoded together, with guessed tokens, get the same scores as one token at a time?
//
//   clang++ -std=c++17 -O2 -I Sources/Ink/include tools/check_batch_decode.cc .build/release/Ink.o \
//     -framework Accelerate -framework Metal -framework Foundation -framework IOSurface -framework IOKit -o /tmp/batch
//   INK_DENSE=q4 /tmp/batch MODEL.gguf TOKENS.txt [DUMP]
//
// STEP=1 reads the 40 tokens before them one at a time, because the kernels for prompts differ between chips.
// Four sessions read different parts of a text, then get 120 (or TOKENS) given tokens each: alone, batched as the server does, and in batches with
// two right guesses and a wrong one that is rolled back. Prints the KL of each to the first. If DUMP exists, also compares the first with
// it (another build or INK_WIDE_GPU), otherwise writes it. Equal fingerprints ("scores") on two Macs mean equal scores, bit for bit.
#include "ink.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <pthread/qos.h>
#include <vector>
constexpr int K = 4, P = 150, V = INK_VOCAB;
static const int N = std::getenv("TOKENS") ? std::atoi(std::getenv("TOKENS")) : 120;
static std::vector<float> ref;
struct Score { double sum = 0, worst = 0; int n = 0, other = 0, exact = 0; uint64_t h = 1469598103934665603ull; };
static void mix(uint64_t &h, const float *q) { for (int i = 0; i < V; i++) { uint32_t u; std::memcpy(&u, q + i, 4); h = (h ^ u) * 1099511628211ull; } }
static void compare(Score &r, const float *p, const float *q) {
    double zp = 0, zq = 0, kl = 0; int a = 0, b = 0; bool same = true;
    for (int i = 1; i < V; i++) { if (p[i] > p[a]) a = i; if (q[i] > q[b]) b = i; }
    for (int i = 0; i < V; i++) { zp += std::exp((double)p[i] - p[a]); zq += std::exp((double)q[i] - q[b]); same &= p[i] == q[i]; }
    for (int i = 0; i < V; i++) { double lp = (double)p[i] - p[a] - std::log(zp); if (lp > -25) kl += std::exp(lp) * (lp - ((double)q[i] - q[b] - std::log(zq))); }
    mix(r.h, q); r.sum += kl; r.worst = std::max(r.worst, kl); r.n++; r.other += a != b; r.exact += same;
}
// What the server samples from at temperature 0.6, min-p 0.02 and top-p 0.95. Returns half the summed difference of two such choices.
static std::vector<std::pair<int, double>> choice(const float *p) {
    int a = 0; for (int i = 1; i < V; i++) if (p[i] > p[a]) a = i;
    std::vector<std::pair<int, double>> c; double z = 0, acc = 0, t = 0;
    for (int i = 0; i < V; i++) { double x = std::exp(((double)p[i] - p[a]) / .6); if (x >= .02) c.push_back({i, x}), z += x; }
    std::sort(c.begin(), c.end(), [](auto &x, auto &y) { return x.second > y.second; });
    size_t n = 0; while (n < c.size() && acc < .95 * z) acc += c[n++].second;
    c.resize(n); for (auto &x : c) t += x.second; for (auto &x : c) x.second /= t; return c;
}
static double differs(const float *p, const float *q) {
    auto a = choice(p), b = choice(q); double d = 0;
    for (auto &x : a) { double y = 0; for (auto &z : b) if (z.first == x.first) y = z.second; d += std::max(0.0, x.second - y); }
    return d;
}
static void say(const char *n, const Score &r) { std::printf("%-34s KL mean %.5f, worst %.3f | other first choice %d of %d | bit for bit %d | scores %016llx\n", n, r.sum / r.n, r.worst, r.other, r.n, r.exact, (unsigned long long)r.h); std::fflush(stdout); }
int main(int argc, char **argv) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    std::vector<int32_t> t; std::ifstream f(argv[2]); for (int32_t v; f >> v; f.ignore(1)) t.push_back(v);
    if ((int)t.size() < K * (P + N + 4)) return std::fprintf(stderr, "need more tokens\n"), 2;
    char err[1024] = {}; ink_model *m = ink_model_open(argv[1], err, sizeof err); ink_session *s[K];
    auto fail = [&] { std::fprintf(stderr, "%s\n", err); return 1; };
    if (!m) return fail();
    for (auto &x : s) if (!(x = ink_session_new(m, 2048, err, sizeof err))) return fail();
    auto at = [&](int k, int i) { return t[k * (P + N + 4) + i]; };
    auto start = [&] { for (int k = 0; k < K; k++) { ink_session_reset(s[k]); 
        if (!std::getenv("STEP")) { if (ink_prefill(s[k], &t[k * (P + N + 4)], P, nullptr, err, sizeof err)) return false; }
        else for (int i = P - 40; i < P; i++) if (ink_decode(s[k], at(k, i), err, sizeof err)) return false; } return true; };
    ref.resize((size_t)K * N * V); auto R = [&](int k, int i) { return &ref[((size_t)k * N + i) * V]; };
    if (!start()) return fail();
    for (int k = 0; k < K; k++) for (int i = 0; i < N; i++) { if (ink_decode(s[k], at(k, P + i), err, sizeof err)) return fail(); std::copy_n(ink_logits(s[k]), V, R(k, i)); }
    { uint64_t h = Score().h; for (int i = 0; i < K * N; i++) mix(h, &ref[(size_t)i * V]); std::printf("alone: scores %016llx\n", (unsigned long long)h); }
    if (argc > 3) {
        std::ifstream d(argv[3], std::ios::binary);
        if (d) { std::vector<float> o(V); Score r; for (int i = 0; i < K * N; i++) { d.read((char *)o.data(), V * 4); compare(r, o.data(), &ref[(size_t)i * V]); } say("alone, against the other kernels", r); }
        else std::ofstream(argv[3], std::ios::binary).write((const char *)ref.data(), ref.size() * 4);
    }
    Score b, g, w[4];
    if (!start()) return fail();
    for (int i = 0; i < N; i++) { int32_t x[K]; for (int k = 0; k < K; k++) x[k] = at(k, P + i); if (ink_decode_batch(s, x, K, err, sizeof err)) return fail(); for (int k = 0; k < K; k++) compare(b, R(k, i), ink_logits(s[k])); }
    say("together", b);
    if (!start()) return fail();
    for (int i = 0; i + 3 <= N; i += 3) {
        int32_t x[16]; int len[K], n = 0;
        for (int k = 0; k < K; k++) { len[k] = 4; for (int j = 0; j < 3; j++) x[n++] = at(k, P + i + j); x[n++] = (at(k, P + i + 3) + 977) % 50000; }
        if (ink_forward_batch(s, x, len, K, err, sizeof err)) return fail();
        for (int k = 0; k < K; k++) { for (int j = 0; j < 3; j++) { compare(g, R(k, i + j), ink_batch_logits(s[k]) + (size_t)j * V); compare(w[j], R(k, i + j), ink_batch_logits(s[k]) + (size_t)j * V); } if (ink_rollback(s[k], 3, err, sizeof err)) return fail(); }
    }
    say("together, with guesses", g); say("  given token", w[0]); say("  first guess", w[1]); say("  second guess", w[2]);
    // As the server does it: only scores near the best token are exact, with random numbers of guesses, of which a random part is right.
    for (int guess = 0; guess < 2; guess++) {
        if (!start()) return fail();
        for (auto &x : s) ink_session_set_screened(x, 2.3482f);
        unsigned z = 1; auto rnd = [&](int n) { z = z * 1664525u + 1013904223u; return (int)((z >> 16) % n); };
        int pos[K] = {}, n = 0, bad = 0; double sum = 0, worst = 0;
        auto see = [&](const float *a, const float *b) { double d = differs(a, b); sum += d; worst = std::max(worst, d); n++; bad += d > .01; };
        while (*std::min_element(pos, pos + K) < N - 8) {
            int32_t x[16]; int len[K], good[K], m = 0;
            for (int k = 0; k < K; k++) { len[k] = guess ? 1 + rnd(4) : 1; good[k] = len[k] - 1 ? rnd(len[k]) : 0; if (pos[k] >= N - 8) pos[k] = N - 8, len[k] = 1, good[k] = 0;
                for (int j = 0; j < len[k]; j++) x[m++] = j <= good[k] ? at(k, P + pos[k] + j) : (at(k, P + pos[k] + j) + 977) % 50000; }
            if (guess ? ink_forward_batch(s, x, len, K, err, sizeof err) : ink_decode_batch(s, x, K, err, sizeof err)) return fail();
            for (int k = 0; k < K; k++) {
                const bool done = pos[k] >= N - 8;
                if (!done) for (int j = 0; j <= good[k]; j++) see(R(k, pos[k] + j), guess ? ink_batch_logits(s[k]) + (size_t)j * V : ink_logits(s[k]));
                if (guess && ink_rollback(s[k], done ? 1 : good[k] + 1, err, sizeof err)) return fail();
                if (!done) pos[k] += good[k] + 1;
            }
        }
        std::printf("as served, %-23s sampling differs by %.4f on average, worst %.3f | over 0.01 on %d of %d\n", guess ? "with random guesses" : "no guesses", sum / n, worst, bad, n); std::fflush(stdout);
    }
    for (auto &x : s) ink_session_free(x); ink_model_close(m);
}
