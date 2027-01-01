// Times prefill's fast attention kernels for one 512-token slice, on random data, and compares them with full precision (pf_attn2_f32).
//
//   cd tools/neo_kernel_probe && clang++ -O2 -std=c++17 -fobjc-arc -I ../../Sources/Ink -framework Metal -framework Foundation \
//     prefill_attention.mm -o /tmp/att-probe && /tmp/att-probe [rounds]
//
// To try a variant of pf_attn_fast_t, add its source to `extra` and its name to `names`. It gets the unpacked window if its name has "window" in it.
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>
using std::string;
static const char *source =
#include "ink_kernels_metal.h"
;
static const char *extra = "";
static const std::vector<string> names = {"pf_attn_window", "pf_attn_fast_q4"};
constexpr int PB = 512, CAP = 4096, HEADS = 24, PROJ = 8664, KV_BYTES = 80;   // KV_BYTES: one 4-bit key or value, kv_q4_head

int main(int argc, char **argv) { @autoreleasepool {
    const int rounds = argc > 1 ? atoi(argv[1]) : 9;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe; opt.languageVersion = MTLLanguageVersion4_1;
    opt.preprocessorMacros = @{@"INK_NEO_TQ15": @1, @"INK_TQ15_INTERLEAVED": @1};
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@((string(source) + extra).c_str()) options:opt error:&err];
    if (!lib) { puts(err.localizedDescription.UTF8String); return 1; }
    std::map<string, id<MTLComputePipelineState>> made;
    auto pso = [&](const string &n) {
        auto &p = made[n];
        if (!p) p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n.c_str())] error:&err];
        if (!p) { printf("%s: %s\n", n.c_str(), err.localizedDescription.UTF8String); exit(1); }
        return p;
    };
    auto buf = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::mt19937_64 rng(2);
    std::normal_distribution<float> normal;
    id<MTLBuffer> q = buf(PB * 3072 * 4), proj = buf(PB * PROJ * 4), qh = buf(PB * 3072 * 2), K = buf(8ul * CAP * KV_BYTES), V = buf(8ul * CAP * KV_BYTES);
    id<MTLBuffer> kw = buf(8ul * CAP * 256), vw = buf(8ul * CAP * 256), rel = buf(PB * 24576 * 4), relh = buf(PB * 24576 * 2), ref = buf(PB * 3072 * 4), out = buf(PB * 3072 * 4);
    for (int i = 0; i < PB * 3072; i++) ((float *)q.contents)[i] = normal(rng) * 1.6f;
    for (int i = 0; i < PB * PROJ; i++) ((float *)proj.contents)[i] = normal(rng);
    for (int t = 0; t < PB; t++) for (int h = 0; h < HEADS; h++) for (int d = 0; d < 1024; d++)   // the fast kernels want heads first
        ((__fp16 *)relh.contents)[(size_t(h) * PB + t) * 1024 + d] = ((float *)rel.contents)[(size_t(t) * HEADS + h) * 1024 + d] = (__fp16)normal(rng);
    for (id<MTLBuffer> b : {K, V}) for (size_t i = 0; i < 8ul * CAP; i++) {
        uint8_t *x = (uint8_t *)b.contents + i * KV_BYTES;
        for (int j = 0; j < 4; j++) { ((__fp16 *)x)[j] = 0.21; ((__fp16 *)x)[4 + j] = -1.6; }
        for (int j = 0; j < 64; j++) x[16 + j] = rng();
    }
    auto timed = [&](auto encode, int reps) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (int i = 0; i < reps; i++) encode(e);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { puts(cb.error.localizedDescription.UTF8String); exit(1); }
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
    };
    struct { uint32_t pos, L, mod, global, stride, pad; } ap;
    auto attend = [&](id<MTLComputeCommandEncoder> e, const string &n, id<MTLBuffer> to, uint32_t pos, bool global) {
        const bool full = n == "pf_attn2_f32_q4", window = n.find("window") != string::npos;
        ap = {pos, PB, global ? 0u : 1536u, global, CAP, full ? 0u : (uint32_t)PB};
        if (window) {
            const uint32_t first = global || pos < 1023 ? 0u : (pos - 1023) & ~127u;
            const struct { uint32_t first, last, mod, stride, out; } w = {first, pos + PB - 1, ap.mod, CAP, CAP};
            [e setComputePipelineState:pso("pf_kv_window_q4")];
            int k = 0; for (id<MTLBuffer> b : {K, V, kw, vw}) [e setBuffer:b offset:0 atIndex:k++];
            [e setBytes:&w length:sizeof w atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(16, pos + PB - first, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [e setComputePipelineState:pso(n)];
        int k = 0; for (id<MTLBuffer> b : {q, window ? kw : K, window ? vw : V, full ? rel : relh, proj, to}) [e setBuffer:b offset:0 atIndex:k++];
        [e setBytes:&ap length:sizeof ap atIndex:6]; [e setBuffer:qh offset:0 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(HEADS, full ? PB / 32 : PB / 64, 1) threadsPerThreadgroup:MTLSizeMake(full ? 128 : 256, 1, 1)];
    };
    for (auto [pos, global] : {std::pair{0u, false}, {1536u, false}, {1536u, true}, {3584u, true}}) {
        timed([&](id e) { attend(e, "pf_attn2_f32_q4", ref, pos, global); }, 1);
        std::vector<std::vector<double>> ms(names.size());
        std::vector<double> db(names.size());
        for (int r = -1; r < rounds; r++) for (size_t i = 0; i < names.size(); i++) {
            const double t = timed([&](id e) { attend(e, names[i], out, pos, global); }, r < 0 ? 1 : 3);
            if (r >= 0) { ms[i].push_back(t); continue; }
            double d = 0, s = 0;
            for (int j = 0; j < PB * 3072; j++) { double x = ((float *)ref.contents)[j], y = ((float *)out.contents)[j]; d += (x - y) * (x - y); s += x * x; }
            db[i] = 10 * log10(s / d);
        }
        for (size_t i = 0; i < names.size(); i++) {
            std::sort(ms[i].begin(), ms[i].end());
            printf("position %4u %-6s %-18s %6.2f ms, %.0f dB from full precision\n", pos, global ? "global" : "local", names[i].c_str(), ms[i][ms[i].size() / 2], db[i]);
        }
    }
}}
