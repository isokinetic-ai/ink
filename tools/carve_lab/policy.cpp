// Expert choice and expert cache for the carve lab: one independent cache per row.
// c++ -std=c++17 -O3 -dynamiclib tools/carve_lab/policy.cpp -o /tmp/ink-carve-lab.dylib
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <thread>
constexpr int KEYS = 24 * 128;
struct Cfg {
    float cap;       // cache slots
    float hot;       // factor on the trained bonus for resident experts
    float margin;    // penalty for a cold expert outside the preferred set
    float refresh;   // rebuild the set every N reply tokens, 0 = once, at the start of the reply
    float half;      // half-life in tokens of the use counts, 0 = plain counts
    float prior;     // weight of the structural prior
    float soft;      // 1 = penalty shrinks with the expert's recent use, 0 = all or nothing
    float guard;     // eviction: extra value of a preferred expert
    float stall;     // give up at most this much router score to avoid a stall, 0 = off
    float in_stall;  // factor on the penalty once a visit stalls anyway
    float size;      // preferred set as a share of the cache
    float loop;      // factor on the penalty in the first two passes through the loop layers
    float first;     // tokens to count before the first set, 0 = the whole prompt
    float cold;      // penalty for any cold expert, also a preferred one
    float regret;    // refusals add up: score given up earlier for want of an expert counts this much towards loading it
    float forget;    // half-life of that in tokens
    float tags;      // 1 = no penalty and no stall budget on structural tokens (message starts, tool calls)
};
struct Blend {
    static constexpr int horizon = 4096;
    struct Entry { uint64_t last = 0; float slow = 0, fast = 0; } x[KEYS];
    uint64_t visit = 0; uint32_t rng = 713;
    static float table(int half, int i) {
        static const auto t = [] { std::vector<float> v(2 * (horizon + 1)); for (int i = 0; i <= horizon; i++) { v[i] = exp2f(-i / 256.f); v[horizon + 1 + i] = exp2f(-i / 16.f); } return v; }();
        return t[(half ? horizon + 1 : 0) + i];
    }
    int age(int k) const { return (int)std::min<uint64_t>(horizon, visit / 6 - x[k].last); }
    void record(int k) { int a = age(k); x[k].slow = x[k].slow * table(0, a) + 1; x[k].fast = x[k].fast * table(1, a) + 1; x[k].last = visit / 6; }
    float score(int k, int slots) const { int a = age(k); return x[k].slow * table(0, a) + (slots <= 867 ? 16.f : 4.f) * x[k].fast * table(1, a); }
};
struct Row {
    Cfg c; Blend b; const float *prior, *bonus;
    int pos[KEYS], n = 0; uint16_t ids[KEYS];
    float owed[KEYS]{}; float freq[KEYS]{}; float val[KEYS]{}; bool keep[KEYS]{}; float cut = 1;
    int seen = 0, reply = 0; bool have = false;
    long reads = 0, stalls = 0, tokens = 0, cold_kept = 0; bool stalled_now = false;
    Row() { std::fill_n(pos, KEYS, -1); }
    void build() {
        float fs = 1e-9f, ps = 1e-9f;
        for (int k = 0; k < KEYS; k++) { fs += freq[k]; ps += prior[k]; }
        for (int k = 0; k < KEYS; k++) val[k] = (1 - c.prior) * freq[k] / fs + c.prior * prior[k] / ps;
        std::fill_n(keep, KEYS, false);
        std::vector<int> o(128), r;
        for (int l = 0; l < 24; l++) {
            for (int e = 0; e < 128; e++) o[e] = l * 128 + e;
            std::partial_sort(o.begin(), o.begin() + 4, o.end(), [&](int i, int j) { return val[i] > val[j]; });
            for (int j = 0; j < 4; j++) keep[o[j]] = true;
        }
        for (int k = 0; k < KEYS; k++) if (!keep[k]) r.push_back(k);
        int want = std::clamp((int)(c.cap * c.size) - 96, 1, (int)r.size() - 1);
        std::nth_element(r.begin(), r.begin() + want, r.end(), [&](int i, int j) { return val[i] > val[j]; });
        for (int j = 0; j < want; j++) keep[r[j]] = true;
        cut = std::max(val[r[want]], 1e-9f);
        have = true;
    }
    void token(bool live) {   // before each token
        if (c.half > 0) { const float d = exp2f(-1.f / c.half); for (float &f : freq) f *= d; }
        if (live) {
            if (!have) build();
            else if (c.refresh > 0 && reply % (int)c.refresh == 0) build();
            if (c.regret > 0) { const float d = exp2f(-1.f / c.forget); for (float &o : owed) o *= d; }
            reply++; tokens++;
        } else if (c.first > 0 && seen == (int)c.first) build();
        seen++;
    }
    void admit(int l, const uint32_t *e, int k, bool count) {
        ++b.visit; bool stall = false;
        for (int j = 0; j < k; j++) {
            const int key = l * 128 + (int)e[j];
            b.record(key);
            if (!(c.first > 0 && have && c.refresh == 0)) freq[key] += 1;
            if (pos[key] >= 0) continue;
            stall = true; if (count) { reads++; cold_kept += keep[key]; }
            int s = n;
            if (n == (int)c.cap) {
                float low = INFINITY; s = -1;
                auto ok = [&](int i) { return ids[i] / 128 != l || std::find(e, e + k, ids[i] % 128) == e + k; };
                for (int i = 0; i < 32; i++) {
                    b.rng = b.rng * 1664525u + 1013904223u;
                    const int i2 = (int)((uint64_t(b.rng) * n) >> 32);
                    if (!ok(i2)) continue;
                    const float v = b.score(ids[i2], n) + (have && c.guard > 0 ? c.guard * std::min(1.f, val[ids[i2]] / cut) : 0.f);
                    if (v < low) { low = v; s = i2; }
                }
                if (s < 0) { s = 0; while (!ok(s)) s++; }
                pos[ids[s]] = -1;
            } else n++;
            pos[key] = s; ids[s] = (uint16_t)key;
        }
        if (count) stalls += stall;
    }
    static void top(const float *key, int k, uint32_t *out) {
        uint32_t o[128]; for (uint32_t e = 0; e < 128; e++) o[e] = e;
        std::partial_sort(o, o + k, o + 128, [&](uint32_t a, uint32_t b) { return key[a] > key[b] || (key[a] == key[b] && a < b); });
        std::copy(o, o + k, out);
    }
    // score: router score + bias without any preference. 0 = prompt, 1 = reply, 2 = reply, structural token
    void step(int l, int v, const float *score, int kind, uint32_t *out) {
        if (kind == 2 && c.tags == 0) kind = 1;
        for (int j = 4; j < 8; j++) out[j] = 0;
        if (kind == 0) { top(score, 4, out); admit(l, out, 4, false); return; }
        float base[128], key[128], pen[128]; int nhot = 0;
        const float cn = std::clamp((c.cap - 867.f) / 333.f, -1.f, 1.f);
        const float scale = v >= 6 && v < 30 ? c.loop : 1.f;
        for (int e = 0; e < 128; e++) {
            const int k = l * 128 + e; const bool h = pos[k] >= 0; nhot += h;
            base[e] = score[e] + (h ? c.hot * (bonus[2 * k] + cn * bonus[2 * k + 1]) : 0.f);
            const float out_ = c.soft > 0 ? 1.f - std::min(1.f, val[k] / cut) : (keep[k] ? 0.f : 1.f);
            pen[e] = h || kind == 2 ? 0.f : scale * (c.margin * out_ + c.cold);
            key[e] = base[e] - pen[e];
        }
        top(key, 4, out);
        auto any_cold = [&] { for (int j = 0; j < 4; j++) if (pos[l * 128 + (int)out[j]] < 0) return true; return false; };
        if (kind == 1 && any_cold()) {
            bool avoided = false;
            if (c.stall > 0 && nhot >= 4) {
                uint32_t alt[4]; float k2[128], loss = 0;
                for (int e = 0; e < 128; e++) k2[e] = pos[l * 128 + e] >= 0 ? base[e] : -INFINITY;
                top(k2, 4, alt);
                for (int j = 0; j < 4; j++) loss += score[out[j]] - score[alt[j]];
                float past = 0; int missing = 0;
                for (int j = 0; j < 4; j++) { const int k = l * 128 + (int)out[j]; if (pos[k] < 0) { past += owed[k]; missing++; } }
                if (loss + c.regret * past < c.stall * scale) {
                    if (c.regret > 0) for (int j = 0; j < 4; j++) { const int k = l * 128 + (int)out[j]; if (pos[k] < 0) owed[k] += loss / missing; }
                    std::copy(alt, alt + 4, out); avoided = true;
                } else for (int j = 0; j < 4; j++) owed[l * 128 + (int)out[j]] = 0;
            }
            if (!avoided && c.in_stall < 1.f) { for (int e = 0; e < 128; e++) key[e] = base[e] - c.in_stall * pen[e]; top(key, 4, out); }
        }
        admit(l, out, 4, true);
    }
};
using Batch = std::vector<Row>;
static int layer_of(int v) { return v < 6 ? v : v < 42 ? 6 + (v - 6) % 12 : v - 24; }
extern "C" {
Batch *lab_start(int n, const float *cfg, const float *prior, const float *bonus) {
    auto *b = new Batch(n);
    for (int i = 0; i < n; i++) { memcpy(&(*b)[i].c, cfg + i * (sizeof(Cfg) / 4), sizeof(Cfg)); (*b)[i].prior = prior; (*b)[i].bonus = bonus; }
    return b;
}
void lab_free(Batch *b) { delete b; }
void lab_prompt(Batch *b, int row, int tokens, const uint8_t *ids) {   // ids[tokens][48][4], the plain routes of the prompt
    Row &r = (*b)[row];
    for (int t = 0; t < tokens; t++) { r.token(false); for (int v = 0; v < 48; v++) { uint32_t e[4]; for (auto &x : e) x = *ids++; r.admit(layer_of(v), e, 4, false); } }
}
void lab_token(Batch *b, const uint8_t *kind) { for (size_t i = 0; i < b->size(); i++) (*b)[i].token(kind[i] != 0); }
void lab_step(Batch *b, int v, const float *score, const uint8_t *kind, uint32_t *out) {
    const int n = (int)b->size(), T = 8; std::vector<std::thread> th;
    auto run = [=](int t) { for (int i = t; i < n; i += T) (*b)[i].step(layer_of(v), v, score + i * 128, kind[i], out + i * 8); };
    for (int t = 1; t < T; t++) th.emplace_back(run, t);
    run(0); for (auto &x : th) x.join();
}
void lab_stats(Batch *b, long *out) { for (auto &r : *b) { *out++ = r.reads; *out++ = r.stalls; *out++ = r.tokens; *out++ = r.cold_kept; } }
}
