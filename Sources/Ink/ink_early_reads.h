// Early expert reads for streamed models: a small network predicts the experts a pass will use, and a second set of
// reader threads loads the uncached ones while the GPU runs. Predictions only decide what to load, so they never change
// output. Weights come from MODEL.gguf.inkr, written by tools/train_expert_prefetch.py.
#pragma once
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

struct ExpertPredictor {
    static constexpr uint32_t KEYS = 24u * 128u;
    uint32_t vocab = 0, width = 0, hidden = 0, lags = 0, rows = 0;
    float decay = 0.f;
    void *map = MAP_FAILED;  // the whole file: clean pages the system can drop
    size_t map_len = 0;
    const float *scale = nullptr;
    const int8_t *table = nullptr;
    const float *lag = nullptr, *hist = nullptr, *row = nullptr, *norm = nullptr, *mid = nullptr, *mid_b = nullptr,
                *out = nullptr, *out_b = nullptr, *gain = nullptr;
    std::vector<float> h = std::vector<float>(KEYS, 0.f), prob = std::vector<float>(KEYS, 0.f);
    std::vector<uint8_t> used = std::vector<uint8_t>(KEYS, 0);  // experts the current pass has routed to
    const void *owner = nullptr;
    int last_pos = -1;

    ExpertPredictor() = default;
    ExpertPredictor(const ExpertPredictor &) = delete;
    ~ExpertPredictor() { if (map != MAP_FAILED) munmap(map, map_len); }

    bool load(const char *path) {
        const int fd = open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size > 44) {
            map_len = (size_t)st.st_size;
            map = mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        }
        close(fd);
        if (map == MAP_FAILED || memcmp(map, "INKR0001", 8)) return false;
        uint32_t d[8];
        memcpy(d, (const char *)map + 8, sizeof d);
        memcpy(&decay, (const char *)map + 40, 4);
        if (d[0] == 0 || d[0] > 1u << 20 || d[1] == 0 || d[1] > 1024 || d[2] == 0 || d[2] > 2048 || d[3] != KEYS ||
            d[4] == 0 || d[4] > 8 || d[5] == 0 || d[5] > 64) return false;
        vocab = d[0]; width = d[1]; hidden = d[2]; lags = d[4]; rows = d[5];
        const size_t H = hidden, n[10] = {lags * H * width, H * KEYS, rows * H, H, H * H, H, KEYS * H, KEYS, KEYS, vocab};
        const float **dst[10] = {&lag, &hist, &row, &norm, &mid, &mid_b, &out, &out_b, &gain, &scale};
        const float *p = (const float *)((const char *)map + 44);
        size_t total = 0;
        for (int k = 0; k < 10; k++) { *dst[k] = p + total; total += n[k]; }
        table = (const int8_t *)(p + total);
        return map_len == 44 + total * 4 + (size_t)vocab * width;
    }

    // y = m x, plus y when add is 1. m has one row per output.
    static void mul(const float *m, uint32_t r, uint32_t c, const float *x, float add, float *y) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)r, (int)c, 1.f, m, (int)c, x, 1, add, y, 1);
    }

    // Fold the previous pass into the history. A new session or a jump in position starts over.
    void advance(const void *session, int pos) {
        const int n = pos - last_pos;
        const float keep = session == owner && n > 0 && n <= 16 ? powf(decay, (float)n) : 0.f;
        for (uint32_t k = 0; k < KEYS; k++) { h[k] = keep > 0.f ? h[k] * keep + used[k] : 0.f; used[k] = 0; }
        owner = session; last_pos = pos;
    }

    // prob[k] = chance that any row uses expert k. parent may be null for a chain.
    void predict(const int32_t *tokens, const int32_t *parent, int n, const std::vector<int32_t> &past) {
        std::vector<float> base(hidden), x(hidden), y(hidden), e(width), z(KEYS);
        mul(hist, hidden, KEYS, h.data(), 0.f, base.data());
        std::fill(prob.begin(), prob.end(), 1.f);
        for (int r = 0; r < n; r++) {
            uint32_t depth = 0;
            for (int c = r; c > 0; c = parent ? parent[c] : c - 1) depth++;
            const float *rw = row + (size_t)std::min(depth, rows - 1) * hidden;
            for (uint32_t i = 0; i < hidden; i++) x[i] = base[i] + rw[i];
            int c = r;
            size_t back = 0;
            int32_t t = tokens[r];
            for (uint32_t j = 0; j < lags; j++) {
                if (j > 0) {
                    if (c > 0) { c = parent ? parent[c] : c - 1; t = tokens[c]; }
                    else if (back < past.size()) { back++; t = past[past.size() - back]; }
                }
                if (t < 0 || (uint32_t)t >= vocab) continue;
                const int8_t *q = table + (size_t)t * width;
                for (uint32_t i = 0; i < width; i++) e[i] = q[i] * scale[t];
                mul(lag + (size_t)j * hidden * width, hidden, width, e.data(), 1.f, x.data());
            }
            const float rms = 1.f / sqrtf(cblas_sdot((int)hidden, x.data(), 1, x.data(), 1) / hidden + 1e-5f);
            for (uint32_t i = 0; i < hidden; i++) x[i] *= rms * norm[i];
            mul(mid, hidden, hidden, x.data(), 0.f, y.data());
            for (uint32_t i = 0; i < hidden; i++) y[i] = x[i] + std::max(0.f, y[i] + mid_b[i]);
            mul(out, KEYS, hidden, y.data(), 0.f, z.data());
            for (uint32_t k = 0; k < KEYS; k++) z[k] += out_b[k] + gain[k] * h[k];
            const int count = (int)KEYS;
            vvexpf(z.data(), z.data(), &count);
            for (uint32_t k = 0; k < KEYS; k++) prob[k] /= 1.f + z[k];
        }
        for (float &p : prob) p = 1.f - p;
    }
};

struct EarlyReader {
    struct Job {
        int fd; uint8_t *dst; uint64_t off; size_t len;
        int layer; uint32_t exp, slot;
        std::atomic<int> state{0};  // 0 queued, 1 reading, 2 done, 3 failed
    };
    std::vector<std::shared_ptr<Job>> live;  // owned by the engine thread
    std::deque<std::shared_ptr<Job>> queue;
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable work, done;
    bool stop = false;

    explicit EarlyReader(int n) {
        for (int i = 0; i < n; i++) threads.emplace_back([this] {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            for (;;) {
                std::shared_ptr<Job> j;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    work.wait(lk, [&] { return stop || !queue.empty(); });
                    if (stop) return;
                    j = queue.front();
                    queue.pop_front();
                }
                run(*j);
            }
        });
    }
    ~EarlyReader() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        work.notify_all();
        for (auto &t : threads) t.join();
    }
    void run(Job &j) {
        int queued = 0;
        if (!j.state.compare_exchange_strong(queued, 1)) return;
        size_t at = 0;
        while (at < j.len) {
            const ssize_t r = pread(j.fd, j.dst + at, j.len - at, (off_t)(j.off + at));
            if (r <= 0) break;
            at += (size_t)r;
        }
        { std::lock_guard<std::mutex> lk(mu); j.state.store(at == j.len ? 2 : 3, std::memory_order_release); }
        done.notify_all();
    }
    void add(std::shared_ptr<Job> j) {
        live.push_back(j);
        { std::lock_guard<std::mutex> lk(mu); queue.push_back(std::move(j)); }
        work.notify_one();
    }
    void finish(Job &j) {  // read it here if no thread has started it
        run(j);
        std::unique_lock<std::mutex> lk(mu);
        done.wait(lk, [&] { return j.state.load(std::memory_order_acquire) >= 2; });
    }
};
