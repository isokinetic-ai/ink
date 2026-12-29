#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

// History is keyed by physical expert, not by cache slot. It survives eviction
// and resizing. A tick is one streamed layer visit (48 visits per full token).
struct InkBlend {
    static constexpr int horizon = 4096;
    struct Entry { uint64_t last = 0; float slow = 0, fast = 0; };
    Entry entries[24 * 128]{};
    float slow[horizon+1], fast[horizon+1];
    uint64_t visit = 0;
    uint32_t rng = 713;

    InkBlend() {
        for (int i = 0; i <= horizon; ++i) {
            slow[i] = std::exp2(-i / 256.0);
            fast[i] = std::exp2(-i / 16.0);
        }
    }
    int age(const Entry &x) const {
        return int(std::min<uint64_t>(horizon, visit / 6 - x.last));
    }
    void record(int key) {
        Entry &x = entries[key];
        int a = age(x);
        x.slow = x.slow * slow[a] + 1;
        x.fast = x.fast * fast[a] + 1;
        x.last = visit / 6;
    }
    float score(int key, uint32_t slots) const {
        const Entry &x = entries[key];
        int a = age(x);
        return x.slow * slow[a] + (slots <= 867 ? 16.f : 4.f) * x.fast * fast[a];
    }
    // Return a pool-local slot. Let ARC handle a sample with no eligible victim.
    template<class Eligible>
    int victim(uint32_t base, uint32_t count, uint32_t slots, const uint16_t *keys, Eligible eligible) {
        int best = -1;
        float low = INFINITY;
        for (int i = 0; i < 32; ++i) {
            rng = rng * 1664525u + 1013904223u;
            uint32_t j = uint32_t((uint64_t(rng) * count) >> 32);
            if (keys[j] >= 24*128 || !eligible(base+j)) continue;
            float value = score(keys[j], slots);
            if (value < low) { low = value; best = int(j); }
        }
        return best;
    }
};
