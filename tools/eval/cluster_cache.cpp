// Two LRU queues, one shared capacity. A hot touch gets a bounded age bonus.
// No prefetch: both queues start empty, and every miss costs one load.
#include <cstdint>
#include <vector>

extern "C" void replay(int n, int width, int keys, int capacity, int bonus,
                       const uint16_t *requests, const uint8_t *phase,
                       const uint8_t *hot, int64_t *hits) {
    const int cold = keys, warm = keys + 1;
    std::vector<int> prev(keys + 2, -1), next(keys + 2), stamp(keys + 2);
    prev[cold] = next[cold] = cold;
    prev[warm] = next[warm] = warm;
    auto remove = [&](int k) {
        next[prev[k]] = next[k];
        prev[next[k]] = prev[k];
        prev[k] = -1;
    };
    int size = 0;
    for (int i = 0; i < n * width; ++i) {
        int k = requests[i], p = phase[i / width];
        if (prev[k] >= 0) {
            ++hits[p];
            remove(k);
        } else if (size < capacity) {
            ++size;
        } else {
            int a = next[cold], b = next[warm];
            remove(a == cold || (b != warm && stamp[b] + bonus < stamp[a]) ? b : a);
        }
        // The observed phase affects only future requests.
        int q = cold + hot[p * keys + k];
        stamp[k] = i;
        prev[k] = prev[q];
        next[k] = q;
        next[prev[q]] = k;
        prev[q] = k;
    }
}
