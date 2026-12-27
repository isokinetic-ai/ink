// Standalone ANE prefill microbenchmark for Apple Silicon (M5 Max & MacBook Neo / A18 Pro).
// Tests static compiled 1x1 conv (FP16, INT8, INT4 pc/g64/g32, LUT4, LUT2 pc/g64) vs dynamic INT8 matmul,
// MoE batch scaling vs dense FFN, FP16 attention (explicit, SDPA, Inkling rel_bias+sink+gate),
// and end-to-end fused multi-layer transformer blocks (1L / 4L / 6L).
//
// Build:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation -framework IOSurface \
//     research/parked/tools/ane_prefill_probe.mm -o /tmp/ane-prefill-probe
//
// Run:
//   /tmp/ane-prefill-probe                 # N=512, all suites
//   /tmp/ane-prefill-probe --n 1024        # N=1024, all suites
//   /tmp/ane-prefill-probe --only linear   # linear | ffn | attn | block
//   /tmp/ane-prefill-probe --iters 15      # timed iterations per test

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mach/mach.h>
#include <objc/runtime.h>
#include <string>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <vector>

@protocol ProbeAneClient <NSObject>
+ (id)sharedConnection;
- (BOOL)compiledModelExistsFor:(id)model;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned int)qos error:(NSError **)error;
- (void)purgeCompiledModel:(id)model;
@end
@protocol ProbeAneModel <NSObject>
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol ProbeAneSurface <NSObject>
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol ProbeAneRequest <NSObject>
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices
                outputs:(NSArray *)outputs outputIndices:(NSArray *)outputIndices
          weightsBuffer:(id)weightsBuffer perfStats:(id)perfStats
         procedureIndex:(NSNumber *)procedureIndex sharedEvents:(id)sharedEvents transactionHandle:(id)transactionHandle;
@end

struct AneApi {
    bool ok = false;
    __strong id<ProbeAneClient> client = nil;
    Class<ProbeAneModel> cModel = nil;
    Class<ProbeAneSurface> cSurf = nil;
    Class<ProbeAneRequest> cReq = nil;
};

static const AneApi &get_ane_api() {
    static AneApi *api = []() {
        AneApi *a = new AneApi();
        @autoreleasepool {
            if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW))
                return a;
            Class cClient = NSClassFromString(@"_ANEClient");
            if (!cClient) return a;
            id shared = [(Class<ProbeAneClient>)cClient sharedConnection];
            if (!shared) return a;
            a->client = shared;
            a->cModel = (Class<ProbeAneModel>)NSClassFromString(@"_ANEModel");
            a->cSurf = (Class<ProbeAneSurface>)NSClassFromString(@"_ANEIOSurfaceObject");
            a->cReq = (Class<ProbeAneRequest>)NSClassFromString(@"_ANERequest");
            a->ok = (a->cModel && a->cSurf && a->cReq);
        }
        return a;
    }();
    return *api;
}

struct AneSurf {
    IOSurfaceRef ref = nullptr;
    id surf_obj = nil;
    uint32_t rows = 0, width = 0, eb = 0, stride_b = 0;
    uint64_t alloc_b = 0;

    bool create(Class<ProbeAneSurface> cSurf, uint32_t r, uint32_t w, bool is_int8) {
        release();
        rows = r; width = w; eb = is_int8 ? 1u : 2u;
        stride_b = ((w * eb + 63u) / 64u) * 64u;
        alloc_b = ((uint64_t)stride_b * r + 16383ull) & ~16383ull;
        NSDictionary *props = @{
            (id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(r),
            (id)kIOSurfaceBytesPerElement: @(eb), (id)kIOSurfaceBytesPerRow: @(stride_b),
            (id)kIOSurfaceAllocSize: @(alloc_b),
            (id)kIOSurfacePixelFormat: @(is_int8 ? 0x4c303038 : 0x4c303068),
        };
        ref = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!ref) return false;
        surf_obj = [cSurf objectWithIOSurface:ref];
        if (!surf_obj) { release(); return false; }
        // Fill with small non-zero deterministic values so ANE does real arithmetic (no zero-skipping / NaN)
        IOSurfaceLock(ref, 0, nullptr);
        uint8_t *base = (uint8_t *)IOSurfaceGetBaseAddress(ref);
        if (is_int8) {
            for (uint32_t y = 0; y < r; y++) {
                int8_t *row = (int8_t *)(base + (size_t)y * stride_b);
                for (uint32_t x = 0; x < w; x++) row[x] = (int8_t)(((x * 7 + y * 13) % 127) - 63);
            }
        } else {
            for (uint32_t y = 0; y < r; y++) {
                _Float16 *row = (_Float16 *)(base + (size_t)y * stride_b);
                for (uint32_t x = 0; x < w; x++) {
                    float v = 0.01f * (float)(((int)((x * 11 + y * 17) % 21)) - 10);
                    row[x] = (_Float16)v;
                }
            }
        }
        IOSurfaceUnlock(ref, 0, nullptr);
        return true;
    }

    std::string strides_str() const {
        uint64_t st = stride_b / eb, pl = (uint64_t)rows * st;
        return "[" + std::to_string(pl) + ", " + std::to_string(pl) + ", " + std::to_string(st) + ", 1]";
    }
    std::string buf_type() const {
        return std::string("tensor_buffer<") + (eb == 1u ? "int8" : "fp16") + ", shape=[1, 1, " +
               std::to_string(rows) + ", " + std::to_string(width) + "], strides=" + strides_str() +
               ", interleave_factors=[1, 1, 1, 1]>";
    }
    void release() {
        surf_obj = nil;
        if (ref) { CFRelease(ref); ref = nullptr; }
        rows = width = eb = stride_b = 0; alloc_b = 0;
    }
    ~AneSurf() { release(); }
};

// MILBlob writer matching CoreML MILBlob::BlobDataType:
//   1 = Float16, 2 = Float32, 3 = UInt8, 4 = Int8, 5 = BFloat16, 6 = Int16, 7 = UInt16,
//   8 = Int4, 9 = UInt4, 10 = UInt2, 11 = UInt1, 12 = UInt3, 13 = UInt6 (verified below!)
struct BlobWriter {
    std::vector<uint8_t> data;
    uint32_t count = 0;
    BlobWriter() { data.resize(64, 0); uint32_t v = 2; memcpy(&data[4], &v, 4); }
    uint64_t add(uint32_t dtype, const void *src, size_t nbytes) {
        while (data.size() & 63u) data.push_back(0);
        uint64_t hdr = data.size();
        data.resize(hdr + 64, 0);
        uint64_t pay = data.size();
        uint32_t sent = 0xDEADBEEFu;
        uint64_t sz = nbytes;
        memcpy(&data[hdr + 0], &sent, 4);
        memcpy(&data[hdr + 4], &dtype, 4);
        memcpy(&data[hdr + 8], &sz, 8);
        memcpy(&data[hdr + 16], &pay, 8);
        data.resize(pay + nbytes, 0);
        if (src && nbytes) memcpy(&data[pay], src, nbytes);
        count++;
        memcpy(&data[0], &count, 4);
        return hdr;
    }
    bool write(const std::string &path) const {
        FILE *fp = fopen(path.c_str(), "wb");
        if (!fp) return false;
        bool ok = fwrite(data.data(), 1, data.size(), fp) == data.size();
        if (fclose(fp) != 0) ok = false;
        return ok;
    }
};

static double get_phys_footprint_mb() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
        return (double)info.phys_footprint / (1024.0 * 1024.0);
    return 0.0;
}

static uint64_t fnv1a(const std::string &s) {
    uint64_t h = 14695981039346656037ull;
    for (char ch : s) { h ^= (uint8_t)ch; h *= 1099511628211ull; }
    return h;
}

// Fill pseudo-random deterministic bytes (nonzero, well-conditioned)
static void fill_pattern(std::vector<uint8_t> &v, uint32_t seed) {
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < v.size(); i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        v[i] = (uint8_t)(x & 0xFFu);
    }
}

static void fill_fp16(std::vector<_Float16> &v, float scale, uint32_t seed) {
    uint32_t x = seed * 2654435761u + 31u;
    for (size_t i = 0; i < v.size(); i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        float r = ((float)(x & 1023u) / 512.0f - 1.0f) * scale;
        v[i] = (_Float16)r;
    }
}

// Helper to emit static weight in various formats:
enum class WFmt {
    F16, W8_PC, W4_PC, W4_G64_OFF, W4_G32_OFF, W4_G128,
    LUT4_TENSOR, LUT4_G64, LUT4_PC,
    LUT3_TENSOR,
    LUT2_TENSOR, LUT2_TENSOR_SC, LUT2_G64, LUT2_G256, LUT2_PC
};

static std::string emit_weight(BlobWriter &bf, const std::string &name, uint32_t co, uint32_t ci,
                               WFmt fmt, uint32_t seed, uint64_t *out_weight_bytes = nullptr) {
    const std::string sco = std::to_string(co), sci = std::to_string(ci);
    if (fmt == WFmt::F16) {
        std::vector<_Float16> w((size_t)co * ci);
        fill_fp16(w, 0.02f, seed);
        uint64_t off = bf.add(1u, w.data(), w.size() * 2);
        if (out_weight_bytes) *out_weight_bytes += w.size() * 2;
        return "        tensor<fp16, [" + sco + ", " + sci + ", 1, 1]> " + name +
               " = const()[name = string(\"" + name + "\"), val = tensor<fp16, [" + sco + ", " + sci +
               ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
               std::to_string(off) + ")))];\n";
    }
    if (fmt == WFmt::W8_PC) {
        std::vector<uint8_t> q((size_t)co * ci);
        fill_pattern(q, seed);
        std::vector<_Float16> s(co, (_Float16)0.001f);
        uint64_t ow = bf.add(4u, q.data(), q.size());
        uint64_t os = bf.add(1u, s.data(), s.size() * 2);
        if (out_weight_bytes) *out_weight_bytes += q.size() + s.size() * 2;
        return "        tensor<fp16, [" + sco + ", " + sci + ", 1, 1]> " + name +
               " = constexpr_blockwise_shift_scale(data = tensor<int8, [" + sco + ", " + sci +
               ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ow) +
               "))), scale = tensor<fp16, [" + sco + ", 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
               std::to_string(os) + "))));\n";
    }
    if (fmt == WFmt::W4_PC || fmt == WFmt::W4_G128 || fmt == WFmt::W4_G64_OFF || fmt == WFmt::W4_G32_OFF) {
        uint32_t nb = (fmt == WFmt::W4_PC) ? 1u : (fmt == WFmt::W4_G128 ? (ci / 128u) : (fmt == WFmt::W4_G64_OFF ? (ci / 64u) : (ci / 32u)));
        bool with_off = (fmt == WFmt::W4_G64_OFF || fmt == WFmt::W4_G32_OFF);
        std::vector<uint8_t> q((size_t)co * (ci / 2u));
        fill_pattern(q, seed);
        std::vector<_Float16> s((size_t)co * nb, (_Float16)0.005f);
        uint64_t ow = bf.add(8u, q.data(), q.size());
        uint64_t os = bf.add(1u, s.data(), s.size() * 2);
        if (out_weight_bytes) *out_weight_bytes += q.size() + s.size() * 2;
        if (!with_off) {
            return "        tensor<fp16, [" + sco + ", " + sci + ", 1, 1]> " + name +
                   " = constexpr_blockwise_shift_scale(data = tensor<int4, [" + sco + ", " + sci +
                   ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ow) +
                   "))), scale = tensor<fp16, [" + sco + ", " + std::to_string(nb) +
                   ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
                   std::to_string(os) + "))));\n";
        }
        std::vector<uint8_t> zp(((size_t)co * nb + 1u) / 2u, 0);
        uint64_t oz = bf.add(8u, zp.data(), zp.size());
        if (out_weight_bytes) *out_weight_bytes += zp.size();
        return "        tensor<fp16, [" + sco + ", " + sci + ", 1, 1]> " + name +
               " = constexpr_blockwise_shift_scale(data = tensor<int4, [" + sco + ", " + sci +
               ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ow) +
               "))), scale = tensor<fp16, [" + sco + ", " + std::to_string(nb) +
               ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(os) +
               "))), offset = tensor<int4, [" + sco + ", " + std::to_string(nb) +
               ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(oz) + "))));\n";
    }
    if (fmt == WFmt::LUT4_TENSOR || fmt == WFmt::LUT4_G64 || fmt == WFmt::LUT4_PC) {
        uint32_t ng = (fmt == WFmt::LUT4_TENSOR) ? 1u : (fmt == WFmt::LUT4_PC ? co : (co / 64u));
        // ensure ng divides co cleanly
        while (co % ng != 0) ng--;
        std::vector<uint8_t> idx((size_t)co * (ci / 2u));
        fill_pattern(idx, seed);
        std::vector<_Float16> lut((size_t)ng * 16u);
        fill_fp16(lut, 0.02f, seed + 1);
        uint64_t oi = bf.add(9u, idx.data(), idx.size());
        uint64_t ol = bf.add(1u, lut.data(), lut.size() * 2);
        if (out_weight_bytes) *out_weight_bytes += idx.size() + lut.size() * 2;
        return "        tensor<fp16, [" + sco + ", " + sci + ", 1, 1]> " + name +
               " = constexpr_lut_to_dense(indices = tensor<uint4, [" + sco + ", " + sci +
               ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(oi) +
               "))), lut = tensor<fp16, [" + std::to_string(ng) + ", 1, 1, 1, 16, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
               std::to_string(ol) + "))));\n";
    }
    if (fmt == WFmt::LUT3_TENSOR) {
        // 3-bit packed uint3 indices (3 * co * ci / 8 bytes) + 8-entry FP16 LUT
        std::vector<uint8_t> idx(((size_t)co * ci * 3u + 7u) / 8u);
        fill_pattern(idx, seed);
        std::vector<_Float16> lut(8u);
        fill_fp16(lut, 0.02f, seed + 3);
        uint64_t oi = bf.add(12u, idx.data(), idx.size());
        uint64_t ol = bf.add(1u, lut.data(), lut.size() * 2);
        if (out_weight_bytes) *out_weight_bytes += idx.size() + lut.size() * 2;
        return "        tensor<fp16, [" + sco + ", " + sci + ", 1, 1]> " + name +
               " = constexpr_lut_to_dense(indices = tensor<uint3, [" + sco + ", " + sci +
               ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(oi) +
               "))), lut = tensor<fp16, [1, 1, 1, 1, 8, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
               std::to_string(ol) + "))));\n";
    }
    // LUT2 variants: per-tensor, per-tensor + per-row post-scale, grouped-channel (co/g), or per-channel
    uint32_t ng = 1u;
    if (fmt == WFmt::LUT2_PC) ng = co;
    else if (fmt == WFmt::LUT2_G64) ng = co / 64u;
    else if (fmt == WFmt::LUT2_G256) ng = co / 256u;
    while (ng > 1 && co % ng != 0) ng--;
    std::vector<uint8_t> idx((size_t)co * (ci / 4u));
    fill_pattern(idx, seed);
    std::vector<_Float16> lut((size_t)ng * 4u);
    fill_fp16(lut, 0.02f, seed + 2);
    uint64_t oi = bf.add(10u, idx.data(), idx.size());
    uint64_t ol = bf.add(1u, lut.data(), lut.size() * 2);
    if (out_weight_bytes) *out_weight_bytes += idx.size() + lut.size() * 2;
    return "        tensor<fp16, [" + sco + ", " + sci + ", 1, 1]> " + name +
           " = constexpr_lut_to_dense(indices = tensor<uint2, [" + sco + ", " + sci +
           ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(oi) +
           "))), lut = tensor<fp16, [" + std::to_string(ng) + ", 1, 1, 1, 4, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
           std::to_string(ol) + "))));\n";
}

static std::string emit_conv1x1(const std::string &out, const std::string &in, const std::string &w,
                                uint32_t co, uint32_t N) {
    return "        tensor<fp16, [1, " + std::to_string(co) + ", 1, " + std::to_string(N) + "]> " + out +
           " = conv(x = " + in + ", weight = " + w +
           ", strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), "
           "pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n";
}

static std::string emit_rmsnorm(BlobWriter &bf, const std::string &p, const std::string &in,
                                const std::string &out, uint32_t H, uint32_t N) {
    std::vector<_Float16> nw(H, (_Float16)1.0f);
    uint64_t onw = bf.add(1u, nw.data(), nw.size() * 2);
    std::string sH = std::to_string(H), sN = std::to_string(N);
    std::string s;
    s += "        tensor<fp16, [1, " + sH + ", 1, 1]> " + p + "_nw = const()[name = string(\"" + p +
         "_nw\"), val = tensor<fp16, [1, " + sH + ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
         std::to_string(onw) + ")))];\n";
    s += "        tensor<fp16, [1, " + sH + ", 1, " + sN + "]> " + p + "_xs = mul(x = " + in + ", y = fp16(0.0625));\n";
    s += "        tensor<fp16, [1, " + sH + ", 1, " + sN + "]> " + p + "_sq = mul(x = " + p + "_xs, y = " + p + "_xs);\n";
    s += "        tensor<fp16, [1, 1, 1, " + sN + "]> " + p + "_ms = reduce_mean(axes = tensor<int32, [1]>([1]), keep_dims = bool(true), x = " + p + "_sq);\n";
    s += "        tensor<fp16, [1, 1, 1, " + sN + "]> " + p + "_ep = add(x = " + p + "_ms, y = fp16(0.00001));\n";
    s += "        tensor<fp16, [1, 1, 1, " + sN + "]> " + p + "_iv = pow(x = " + p + "_ep, y = fp16(-0.5));\n";
    s += "        tensor<fp16, [1, " + sH + ", 1, " + sN + "]> " + p + "_n0 = mul(x = " + p + "_xs, y = " + p + "_iv);\n";
    s += "        tensor<fp16, [1, " + sH + ", 1, " + sN + "]> " + out + " = mul(x = " + p + "_n0, y = " + p + "_nw);\n";
    return s;
}

struct BenchResult {
    bool ok = false;
    double compile_ms = 0.0;
    double load_ms = 0.0;
    double min_ms = 0.0;
    double med_ms = 0.0;
    double tflops = 0.0;
    double gbps = 0.0;
    double weight_mb = 0.0;
    std::string err;
};

static void check_output_sanity(AneSurf *surf, bool &has_nan, bool &all_zero) {
    has_nan = false; all_zero = true;
    if (!surf || !surf->ref || surf->eb != 2u) return;
    IOSurfaceLock(surf->ref, kIOSurfaceLockReadOnly, nullptr);
    const uint8_t *base = (const uint8_t *)IOSurfaceGetBaseAddress(surf->ref);
    uint32_t check_r = std::min<uint32_t>(surf->rows, 64u);
    uint32_t check_w = std::min<uint32_t>(surf->width, 64u);
    for (uint32_t y = 0; y < check_r; y++) {
        const _Float16 *row = (const _Float16 *)(base + (size_t)y * surf->stride_b);
        for (uint32_t x = 0; x < check_w; x++) {
            float v = (float)row[x];
            if (std::isnan(v) || std::isinf(v)) has_nan = true;
            if (v != 0.0f) all_zero = false;
        }
    }
    IOSurfaceUnlock(surf->ref, kIOSurfaceLockReadOnly, nullptr);
}

static BenchResult run_mil_bench(const std::string &tag, const std::string &mil, const BlobWriter *bf,
                                 const std::vector<std::pair<std::string, AneSurf *>> &inputs,
                                 const std::vector<std::pair<std::string, AneSurf *>> &outputs,
                                 double flops, uint64_t weight_bytes, int warmup, int iters, bool keep_cache = false) {
    BenchResult res;
    res.weight_mb = (double)weight_bytes / (1024.0 * 1024.0);
    const AneApi &a = get_ane_api();
    if (!a.ok) { res.err = "ANE API unavailable"; return res; }

    uint64_t h = fnv1a(mil);
    if (bf) { h ^= bf->data.size(); h *= 1099511628211ull; }
    char keybuf[96];
    snprintf(keybuf, sizeof keybuf, "probe_%s_%016llx", tag.c_str(), (unsigned long long)h);
    std::string key(keybuf);
    std::string dir = std::string("/tmp/ink-ane-probe/") + key;

    @autoreleasepool {
        NSError *err = nil;
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:@((dir + "/weights").c_str()) withIntermediateDirectories:YES attributes:nil error:&err];
        std::string mil_path = dir + "/model.mil";
        FILE *fp = fopen(mil_path.c_str(), "wb");
        if (!fp || fwrite(mil.data(), 1, mil.size(), fp) != mil.size() || fclose(fp) != 0) {
            res.err = "failed to write model.mil";
            return res;
        }
        if (bf && !bf->write(dir + "/weights/weight.bin")) {
            res.err = "failed to write weight.bin";
            return res;
        }

        id model = nil;
        @try {
            model = [a.cModel modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
            if (!model) { res.err = "modelAtURL returned nil"; return res; }

            if (!keep_cache && [a.client compiledModelExistsFor:model]) {
                [a.client purgeCompiledModel:model];
            }
            NSDictionary *copts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
            double t0 = CFAbsoluteTimeGetCurrent();
            if (![a.client compiledModelExistsFor:model]) {
                if (![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    res.err = err ? (err.localizedDescription.UTF8String ?: "compile failed") : "compile failed";
                    return res;
                }
            }
            double t1 = CFAbsoluteTimeGetCurrent();
            res.compile_ms = (t1 - t0) * 1000.0;

            if (![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                res.err = err ? (err.localizedDescription.UTF8String ?: "load failed") : "load failed";
                return res;
            }
            double t2 = CFAbsoluteTimeGetCurrent();
            res.load_ms = (t2 - t1) * 1000.0;

            NSDictionary *attrs = [model modelAttributes];
            NSDictionary *desc = attrs[@"ANEFModelDescription"];
            NSArray *in_syms = desc[@"kANEFModelInputSymbolsArrayKey"];
            NSArray *out_syms = desc[@"kANEFModelOutputSymbolsArrayKey"];
            NSArray *procs = desc[@"ANEFModelProcedures"];
            if (!in_syms || !procs || procs.count == 0) {
                res.err = "missing ANEFModelDescription";
                [a.client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil];
                return res;
            }
            NSDictionary *p0 = procs[0];
            NSNumber *proc = p0[@"ANEFModelProcedureID"] ?: @(0);
            NSArray *in_idx = p0[@"ANEFModelInputSymbolIndexArray"];
            NSArray *out_idx = p0[@"ANEFModelOutputSymbolIndexArray"];

            NSMutableDictionary *imap = [NSMutableDictionary dictionary];
            for (const auto &kv : inputs) imap[@(kv.first.c_str())] = kv.second->surf_obj;
            NSMutableArray *in_objs = [NSMutableArray arrayWithCapacity:in_idx.count];
            for (NSNumber *si in in_idx) {
                NSString *nm = in_syms[si.unsignedIntegerValue];
                id obj = imap[nm];
                if (!obj) {
                    res.err = std::string("unmapped input symbol: ") + (nm.UTF8String ?: "?");
                    [a.client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil];
                    return res;
                }
                [in_objs addObject:obj];
            }

            NSMutableDictionary *omap = [NSMutableDictionary dictionary];
            for (const auto &kv : outputs) omap[@(kv.first.c_str())] = kv.second->surf_obj;
            NSMutableArray *out_objs = [NSMutableArray arrayWithCapacity:out_idx.count];
            for (NSNumber *si in out_idx) {
                NSString *nm = (out_syms && si.unsignedIntegerValue < out_syms.count) ? out_syms[si.unsignedIntegerValue] : nil;
                id obj = nm ? omap[nm] : outputs[0].second->surf_obj;
                if (!obj) obj = outputs[0].second->surf_obj;
                [out_objs addObject:obj];
            }

            id req = [a.cReq requestWithInputs:in_objs inputIndices:in_idx outputs:out_objs outputIndices:out_idx
                                 weightsBuffer:nil perfStats:nil procedureIndex:proc sharedEvents:nil transactionHandle:nil];
            for (int i = 0; i < warmup; i++) {
                if (![a.client evaluateWithModel:model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    res.err = err ? (err.localizedDescription.UTF8String ?: "warmup eval failed") : "warmup eval failed";
                    [a.client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil];
                    return res;
                }
            }
            std::vector<double> times;
            times.reserve(iters);
            for (int i = 0; i < iters; i++) {
                double s0 = CFAbsoluteTimeGetCurrent();
                if (![a.client evaluateWithModel:model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    res.err = err ? (err.localizedDescription.UTF8String ?: "eval failed") : "eval failed";
                    [a.client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil];
                    return res;
                }
                times.push_back((CFAbsoluteTimeGetCurrent() - s0) * 1000.0);
            }
            std::sort(times.begin(), times.end());
            res.min_ms = times.front();
            res.med_ms = times[times.size() / 2];
            res.tflops = (flops / 1e12) / (res.med_ms / 1000.0);
            res.gbps = ((double)weight_bytes / 1e9) / (res.med_ms / 1000.0);
            bool has_nan = false, all_zero = false;
            if (!outputs.empty()) check_output_sanity(outputs[0].second, has_nan, all_zero);
            if (has_nan || all_zero) {
                res.err = has_nan ? "output NaN/Inf" : "output all-zero";
                res.ok = false;
            } else {
                res.ok = true;
            }

            [a.client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil];
            if (!keep_cache) [a.client purgeCompiledModel:model];
        } @catch (NSException *ex) {
            res.err = ex.reason.UTF8String ?: "NSException";
            if (model) {
                @try { [a.client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil]; } @catch (NSException *) {}
            }
        }
        if (!keep_cache) [fm removeItemAtPath:@(dir.c_str()) error:nil];
    }
    if (!keep_cache && !res.ok) {
        @autoreleasepool { [[NSFileManager defaultManager] removeItemAtPath:@(dir.c_str()) error:nil]; }
    }
    return res;
}

static void print_row(const char *name, const BenchResult &r, const char *extra = "") {
    if (!r.ok) {
        printf("  %-30s  FAIL  (%s)\n", name, r.err.c_str());
        return;
    }
    printf("  %-30s  %6.2f ms (min %5.2f) | %5.2f TFLOPS | %5.1f GB/s | W=%5.1f MB | cmp=%5.0fms ld=%4.0fms %s\n",
           name, r.med_ms, r.min_ms, r.tflops, r.gbps, r.weight_mb, r.compile_ms, r.load_ms, extra);
    fflush(stdout);
}

// =========================================================================
// SUITE 1: Linear Projection [8664 x 2304] (Inkling QKV+Rel+Gate+Sink)
// =========================================================================
static void run_suite_linear(uint32_t N, int iters) {
    printf("\n=== Suite 1: Linear Projection [8664 x 2304] @ N=%u (%.2f GFLOPs) ===\n",
           N, (2.0 * 8664.0 * 2304.0 * N) / 1e9);
    const AneApi &a = get_ane_api();
    const double flops = 2.0 * 8664.0 * 2304.0 * (double)N;

    // 1a. Dynamic W8A16 matmul (current AneDenseCtx baseline!)
    {
        AneSurf w, sc, x, y;
        w.create(a.cSurf, 8664, 2304, true);
        sc.create(a.cSurf, 8664, 1, false);
        x.create(a.cSurf, 2304, N, false);
        y.create(a.cSurf, 8664, N, false);
        std::string sN = std::to_string(N);
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" +
            w.buf_type() + " w, " + sc.buf_type() + " s, " + x.buf_type() + " x) {\n"
            "        tensor<int8, [1, 1, 8664, 2304]> wt = tensor_buffer_to_tensor<ios17>(input = w);\n"
            "        tensor<fp16, [1, 1, 8664, 1]> st = tensor_buffer_to_tensor<ios17>(input = s);\n"
            "        tensor<fp16, [1, 1, 2304, " + sN + "]> xt = tensor_buffer_to_tensor<ios17>(input = x);\n"
            "        tensor<fp16, [1, 1, 8664, 2304]> wd = dequantize(input = wt, scale = fp16(0.015625));\n"
            "        tensor<fp16, [1, 1, 8664, " + sN + "]> mm = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd, y = xt);\n"
            "        tensor<fp16, [1, 1, 8664, " + sN + "]> yt = mul(x = mm, y = st);\n"
            "        " + y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides_str() + "));\n"
            "    } -> (y);\n}\n";
        auto r = run_mil_bench("dyn_w8_mm", mil, nullptr, {{"w", &w}, {"s", &sc}, {"x", &x}}, {{"y", &y}},
                               flops, (uint64_t)8664 * 2304, 3, iters);
        print_row("dyn_w8_matmul (current)", r);
    }

    // 1b. Static compiled 1x1 conv across weight formats
    struct Case { const char *name; WFmt fmt; bool post_row_scale; };
    Case cases[] = {
        {"static_f16_conv",        WFmt::F16,         false},
        {"static_w8_pc_conv",      WFmt::W8_PC,       false},
        {"static_w4_pc_conv",      WFmt::W4_PC,       false},
        {"static_w4_g128_conv",    WFmt::W4_G128,     false},
        {"static_w4_g64_off_conv", WFmt::W4_G64_OFF,  false},
        {"static_w4_g32_off_conv", WFmt::W4_G32_OFF,  false},
        {"static_lut4_tensor",     WFmt::LUT4_TENSOR, false},
        {"static_lut4_tensor_sc",  WFmt::LUT4_TENSOR, true},
        {"static_lut4_g64",        WFmt::LUT4_G64,    false},
        {"static_lut3_tensor_sc",  WFmt::LUT3_TENSOR, true},
        {"static_lut2_tensor",     WFmt::LUT2_TENSOR, false},
        {"static_lut2_tensor_sc",  WFmt::LUT2_TENSOR, true},
        {"static_lut2_g256",       WFmt::LUT2_G256,   false},
        {"static_lut2_g64",        WFmt::LUT2_G64,    false},
    };
    AneSurf x, y;
    x.create(a.cSurf, 2304, N, false);
    y.create(a.cSurf, 8664, N, false);
    std::string sN = std::to_string(N);
    for (int ci = 0; ci < (int)(sizeof(cases) / sizeof(cases[0])); ci++) {
        BlobWriter bf;
        uint64_t wbytes = 0;
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" + x.buf_type() + " x) {\n"
            "        tensor<fp16, [1, 1, 2304, " + sN + "]> x0 = tensor_buffer_to_tensor<ios17>(input = x);\n"
            "        tensor<fp16, [1, 2304, 1, " + sN + "]> xt = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sN + "]), x = x0);\n";
        mil += emit_weight(bf, "w", 8664, 2304, cases[ci].fmt, 100u + ci, &wbytes);
        if (cases[ci].post_row_scale) {
            std::vector<_Float16> rs(8664, (_Float16)0.5f);
            uint64_t ors = bf.add(1u, rs.data(), rs.size() * 2);
            wbytes += rs.size() * 2;
            mil += emit_conv1x1("yt0", "xt", "w", 8664, N);
            mil += "        tensor<fp16, [1, 8664, 1, 1]> rsc = const()[name = string(\"rsc\"), val = tensor<fp16, [1, 8664, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ors) + ")))];\n";
            mil += "        tensor<fp16, [1, 8664, 1, " + sN + "]> yt = mul(x = yt0, y = rsc);\n";
        } else {
            mil += emit_conv1x1("yt", "xt", "w", 8664, N);
        }
        mil += "        tensor<fp16, [1, 1, 8664, " + sN + "]> yr = reshape(shape = tensor<int32, [4]>([1, 1, 8664, " + sN + "]), x = yt);\n"
               "        " + y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides_str() + "));\n"
               "    } -> (y);\n}\n";
        auto r = run_mil_bench(cases[ci].name, mil, &bf, {{"x", &x}}, {{"y", &y}}, flops, wbytes, 3, iters);
        print_row(cases[ci].name, r);
    }
}

// =========================================================================
// SUITE 2: MoE Expert Batch Scaling vs Dense FFN (k=4 equivalent: FF=4608)
// =========================================================================
static std::string emit_softcapped_swiglu(const std::string &p, const std::string &gu, uint32_t ff, uint32_t N, bool softcap) {
    std::string sff = std::to_string(ff), sN = std::to_string(N);
    std::string s;
    s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_g = slice_by_size(x = " + gu +
         ", begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, " + sff + ", 1, " + sN + "]));\n";
    s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_u = slice_by_size(x = " + gu +
         ", begin = tensor<int32, [4]>([0, " + sff + ", 0, 0]), size = tensor<int32, [4]>([1, " + sff + ", 1, " + sN + "]));\n";
    if (softcap) {
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_gsc = mul(x = " + p + "_g, y = fp16(0.25));\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_gth = tanh(x = " + p + "_gsc);\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_gcap = mul(x = " + p + "_gth, y = fp16(4.0));\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_gsig = sigmoid(x = " + p + "_g);\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_ga = mul(x = " + p + "_gcap, y = " + p + "_gsig);\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_usc = mul(x = " + p + "_u, y = fp16(0.04));\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_uth = tanh(x = " + p + "_usc);\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_ucap = mul(x = " + p + "_uth, y = fp16(25.0));\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_h = mul(x = " + p + "_ga, y = " + p + "_ucap);\n";
    } else {
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_gsig = sigmoid(x = " + p + "_g);\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_ga = mul(x = " + p + "_g, y = " + p + "_gsig);\n";
        s += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_h = mul(x = " + p + "_ga, y = " + p + "_u);\n";
    }
    return s;
}

struct FfnCase { const char *name; WFmt fmt; bool softcap; };

static bool bench_dense_ffn(uint32_t N, int iters, uint32_t H, uint32_t F,
                            unsigned calls, const FfnCase *fcases, int count) {
    const AneApi &a = get_ane_api();
    const std::string sh = std::to_string(H);
    bool ok = true;
    AneSurf x, y;
    if (!x.create(a.cSurf, H, N, false) || !y.create(a.cSurf, H, N, false)) return false;
    std::string sN = std::to_string(N);
    double dflops = 2.0 * 3.0 * double(H) * double(F) * (double)N;
    for (int ci = 0; ci < count; ci++) {
        BlobWriter bf; uint64_t wb = 0;
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" + x.buf_type() + " x) {\n"
            "        tensor<fp16, [1, 1, " + sh + ", " + sN + "]> x0 = tensor_buffer_to_tensor<ios17>(input = x);\n"
            "        tensor<fp16, [1, " + sh + ", 1, " + sN + "]> xt = reshape(shape = tensor<int32, [4]>([1, " + sh + ", 1, " + sN + "]), x = x0);\n";
        mil += emit_weight(bf, "wgu", 2 * F, H, fcases[ci].fmt, 400u + ci, &wb);
        mil += emit_weight(bf, "wdn", H, F, fcases[ci].fmt, 500u + ci, &wb);
        auto project = [&](std::string out, std::string in, std::string w, uint32_t rows) {
            if (fcases[ci].fmt != WFmt::LUT2_TENSOR_SC)
                return emit_conv1x1(out, in, w, rows, N);
            std::vector<_Float16> rs(rows, (_Float16)0.5f);
            uint64_t off = bf.add(1u, rs.data(), rows * 2);
            wb += rows * 2;
            std::string r = std::to_string(rows);
            std::string ty = "tensor<fp16, [1, " + r + ", 1, 1]>";
            return emit_conv1x1(out+"0", in, w, rows, N) +
                "        " + ty + " " + w + "sc = const()[name = string(\"" + w + "sc\"), val = " + ty +
                "(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
                std::to_string(off) + ")))];\n" +
                "        tensor<fp16, [1, " + r + ", 1, " + sN + "]> " + out +
                " = mul(x = " + out + "0, y = " + w + "sc);\n";
        };
        mil += project("gu", "xt", "wgu", 2 * F);
        mil += emit_softcapped_swiglu("d", "gu", F, N, fcases[ci].softcap);
        mil += project("yt", "d_h", "wdn", H);
        mil += "        tensor<fp16, [1, 1, " + sh + ", " + sN + "]> yr = reshape(shape = tensor<int32, [4]>([1, 1, " + sh + ", " + sN + "]), x = yt);\n"
               "        " + y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides_str() + "));\n"
               "    } -> (y);\n}\n";
        char nm[64]; snprintf(nm, sizeof nm, "%s_N%u", fcases[ci].name, N);
        auto r = run_mil_bench(nm, mil, &bf, {{"x", &x}}, {{"y", &y}}, dflops, wb, 3, iters);
        ok &= r.ok;
        char extra[64];
        snprintf(extra, sizeof extra, "[%u calls=%.1fms]", calls, r.ok ? r.med_ms * calls : 0.0);
        print_row(nm, r, extra);
    }
    return ok;
}

static void run_suite_ffn(uint32_t N, int iters) {
    printf("\n=== Suite 2: MoE Expert (FF=1152) Scaling vs Dense FFN (FF=4608, k=4 equiv) ===\n");
    const AneApi &a = get_ane_api();

    // Dynamic W8A16 MoE expert (current AneMoeGraph baseline)
    uint32_t moe_ns[] = {64, 128, 256};
    for (uint32_t bn : moe_ns) {
        AneSurf wgu, sgu, wdn, sdn, x, y;
        wgu.create(a.cSurf, 2304, 2304, true); sgu.create(a.cSurf, 2304, 1, false);
        wdn.create(a.cSurf, 2304, 1152, true); sdn.create(a.cSurf, 2304, 1, false);
        x.create(a.cSurf, 2304, bn, false); y.create(a.cSurf, 2304, bn, false);
        std::string sN = std::to_string(bn);
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" +
            wgu.buf_type() + " wgu, " + sgu.buf_type() + " sgu, " +
            wdn.buf_type() + " wdn, " + sdn.buf_type() + " sdn, " + x.buf_type() + " x) {\n"
            "        tensor<int8, [1, 1, 2304, 2304]> wgut = tensor_buffer_to_tensor<ios17>(input = wgu);\n"
            "        tensor<fp16, [1, 1, 2304, 1]> sgut = tensor_buffer_to_tensor<ios17>(input = sgu);\n"
            "        tensor<int8, [1, 1, 2304, 1152]> wdnt = tensor_buffer_to_tensor<ios17>(input = wdn);\n"
            "        tensor<fp16, [1, 1, 2304, 1]> sdnt = tensor_buffer_to_tensor<ios17>(input = sdn);\n"
            "        tensor<fp16, [1, 1, 2304, " + sN + "]> xt = tensor_buffer_to_tensor<ios17>(input = x);\n"
            "        tensor<fp16, [1, 1, 2304, 2304]> wgud = dequantize(input = wgut, scale = fp16(0.015625));\n"
            "        tensor<fp16, [1, 1, 2304, " + sN + "]> gu0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wgud, y = xt);\n"
            "        tensor<fp16, [1, 1, 2304, " + sN + "]> gu = mul(x = gu0, y = sgut);\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> g = slice_by_size(x = gu, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 1, 1152, " + sN + "]));\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> u = slice_by_size(x = gu, begin = tensor<int32, [4]>([0, 0, 1152, 0]), size = tensor<int32, [4]>([1, 1, 1152, " + sN + "]));\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> gsc = mul(x = g, y = fp16(0.25));\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> gth = tanh(x = gsc);\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> gcap = mul(x = gth, y = fp16(4.0));\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> gsig = sigmoid(x = g);\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> ga = mul(x = gcap, y = gsig);\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> usc = mul(x = u, y = fp16(0.04));\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> uth = tanh(x = usc);\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> ucap = mul(x = uth, y = fp16(25.0));\n"
            "        tensor<fp16, [1, 1, 1152, " + sN + "]> h = mul(x = ga, y = ucap);\n"
            "        tensor<fp16, [1, 1, 2304, 1152]> wdnd = dequantize(input = wdnt, scale = fp16(0.015625));\n"
            "        tensor<fp16, [1, 1, 2304, " + sN + "]> d0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wdnd, y = h);\n"
            "        tensor<fp16, [1, 1, 2304, " + sN + "]> yt = mul(x = d0, y = sdnt);\n"
            "        " + y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides_str() + "));\n"
            "    } -> (y);\n}\n";
        double flops = 2.0 * 3.0 * 2304.0 * 1152.0 * (double)bn;
        char nm[64]; snprintf(nm, sizeof nm, "dyn_moe_w8_N%u", bn);
        auto r = run_mil_bench(nm, mil, nullptr, {{"wgu", &wgu}, {"sgu", &sgu}, {"wdn", &wdn}, {"sdn", &sdn}, {"x", &x}},
                               {{"y", &y}}, flops, 3ull * 2304 * 1152, 3, iters);
        print_row(nm, r);
    }

    // Static compiled W4 MoE expert (FF=1152) across batch sizes
    uint32_t smoe_ns[] = {64, 128, 256, 512};
    for (uint32_t bn : smoe_ns) {
        AneSurf x, y;
        x.create(a.cSurf, 2304, bn, false); y.create(a.cSurf, 2304, bn, false);
        BlobWriter bf; uint64_t wb = 0;
        std::string sN = std::to_string(bn);
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" + x.buf_type() + " x) {\n"
            "        tensor<fp16, [1, 1, 2304, " + sN + "]> x0 = tensor_buffer_to_tensor<ios17>(input = x);\n"
            "        tensor<fp16, [1, 2304, 1, " + sN + "]> xt = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sN + "]), x = x0);\n";
        mil += emit_weight(bf, "wgu", 2304, 2304, WFmt::W4_PC, 200u + bn, &wb);
        mil += emit_weight(bf, "wdn", 2304, 1152, WFmt::W4_PC, 300u + bn, &wb);
        mil += emit_conv1x1("gu", "xt", "wgu", 2304, bn);
        mil += emit_softcapped_swiglu("m", "gu", 1152, bn, true);
        mil += emit_conv1x1("yt", "m_h", "wdn", 2304, bn);
        mil += "        tensor<fp16, [1, 1, 2304, " + sN + "]> yr = reshape(shape = tensor<int32, [4]>([1, 1, 2304, " + sN + "]), x = yt);\n"
               "        " + y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides_str() + "));\n"
               "    } -> (y);\n}\n";
        double flops = 2.0 * 3.0 * 2304.0 * 1152.0 * (double)bn;
        char nm[64]; snprintf(nm, sizeof nm, "static_moe_w4_N%u", bn);
        auto r = run_mil_bench(nm, mil, &bf, {{"x", &x}}, {{"y", &y}}, flops, wb, 3, iters);
        print_row(nm, r);
    }

    // Static compiled Dense FFN (FF=4608 = exact k=4 active FLOPs!) at N
    FfnCase fcases[] = {
        {"dense_ff4608_w4_swiglu",  WFmt::W4_PC,   false},
        {"dense_ff4608_w4_softcap", WFmt::W4_PC,   true},
        {"dense_ff4608_lut2t_swiglu", WFmt::LUT2_TENSOR, false},
    };
    bench_dense_ffn(N, iters, 2304, 4608, 48, fcases, 3);
}

// =========================================================================
// SUITE 3: Attention on ANE (24 Q heads, 8 KV heads, D=128)
// =========================================================================
static std::string emit_gqa_attn_explicit(BlobWriter &bf, const std::string &p,
                                          const std::string &q_in, const std::string &k_in, const std::string &v_in,
                                          const std::string &out, uint32_t N,
                                          const std::string *rel_in = nullptr,
                                          const std::string *sink_in = nullptr,
                                          const std::string *gate_in = nullptr) {
    // q_in: [1, 3072, 1, N], k_in/v_in: [1, 1024, 1, N]
    // Reshape Q -> [1, 24, 128, N] -> transpose -> [1, 24, N, 128]
    // K -> [1, 8, 128, N] -> tile(3) -> [1, 24, 128, N] (already K^T for matmul(Q, K)!)
    // V -> [1, 8, 128, N] -> tile(3) -> [1, 24, 128, N] -> transpose -> [1, 24, N, 128]
    std::string sN = std::to_string(N);
    std::vector<_Float16> mask((size_t)N * N);
    for (uint32_t i = 0; i < N; i++)
        for (uint32_t j = 0; j < N; j++)
            mask[(size_t)i * N + j] = (j <= i) ? (_Float16)0.0f : (_Float16)(-10000.0f);
    uint64_t om = bf.add(1u, mask.data(), mask.size() * 2);

    std::string s;
    s += "        tensor<fp16, [1, 1, " + sN + ", " + sN + "]> " + p + "_cm = const()[name = string(\"" + p +
         "_cm\"), val = tensor<fp16, [1, 1, " + sN + ", " + sN + "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
         std::to_string(om) + ")))];\n";
    s += "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_q4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = " + q_in + ");\n";
    s += "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_qt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_q4);\n";
    s += "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> " + p + "_k5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = " + k_in + ");\n";
    s += "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> " + p + "_kt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = " + p + "_k5);\n";
    s += "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_k4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = " + p + "_kt5);\n";
    s += "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> " + p + "_v5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = " + v_in + ");\n";
    s += "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> " + p + "_vt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = " + p + "_v5);\n";
    s += "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_v4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = " + p + "_vt5);\n";
    s += "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_vt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_v4);\n";
    s += "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_sc0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + p + "_qt, y = " + p + "_k4);\n";
    s += "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_sc = mul(x = " + p + "_sc0, y = fp16(0.08838835));\n";
    std::string cur_sc = p + "_sc";
    if (rel_in) {
        // Inkling relative bias: rel [1, 384, 1, N] -> [1, 24, 16, N] -> transpose [1, 24, N, 16]
        // Multiply by pre-Toeplitz-indexed [16, N] bias (simplified cost-equivalent [1, 1, 16, N] matmul -> [1, 24, N, N])
        std::vector<_Float16> rb(16 * N);
        fill_fp16(rb, 0.05f, 701u);
        uint64_t orb = bf.add(1u, rb.data(), rb.size() * 2);
        s += "        tensor<fp16, [1, 1, 16, " + sN + "]> " + p + "_rbw = const()[name = string(\"" + p +
             "_rbw\"), val = tensor<fp16, [1, 1, 16, " + sN + "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
             std::to_string(orb) + ")))];\n";
        s += "        tensor<fp16, [1, 24, 16, " + sN + "]> " + p + "_r4 = reshape(shape = tensor<int32, [4]>([1, 24, 16, " + sN + "]), x = " + *rel_in + ");\n";
        s += "        tensor<fp16, [1, 24, " + sN + ", 16]> " + p + "_rt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_r4);\n";
        s += "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_radd = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + p + "_rt, y = " + p + "_rbw);\n";
        s += "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_scr = add(x = " + cur_sc + ", y = " + p + "_radd);\n";
        cur_sc = p + "_scr";
    }
    s += "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_scm = add(x = " + cur_sc + ", y = " + p + "_cm);\n";
    if (sink_in) {
        // Append sink column [1, 24, N, 1] to scores -> [1, 24, N, N+1], softmax, slice first N cols!
        std::string sN1 = std::to_string(N + 1);
        s += "        tensor<fp16, [1, 24, " + sN + ", 1]> " + p + "_sk = reshape(shape = tensor<int32, [4]>([1, 24, " + sN + ", 1]), x = " + *sink_in + ");\n";
        s += "        tensor<fp16, [1, 24, " + sN + ", " + sN1 + "]> " + p + "_scs = concat(axis = int32(3), interleave = bool(false), values = (" + p + "_scm, " + p + "_sk));\n";
        s += "        tensor<fp16, [1, 24, " + sN + ", " + sN1 + "]> " + p + "_pr1 = softmax(axis = int32(3), x = " + p + "_scs);\n";
        s += "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_pr = slice_by_size(x = " + p + "_pr1, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 24, " + sN + ", " + sN + "]));\n";
    } else {
        s += "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_pr = softmax(axis = int32(3), x = " + p + "_scm);\n";
    }
    s += "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_av = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + p + "_pr, y = " + p + "_vt);\n";
    s += "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_avt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_av);\n";
    if (gate_in) {
        s += "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + p + "_o0 = reshape(shape = tensor<int32, [4]>([1, 3072, 1, " + sN + "]), x = " + p + "_avt);\n";
        s += "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + p + "_gs = sigmoid(x = " + *gate_in + ");\n";
        s += "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + out + " = mul(x = " + p + "_o0, y = " + p + "_gs);\n";
    } else {
        s += "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + out + " = reshape(shape = tensor<int32, [4]>([1, 3072, 1, " + sN + "]), x = " + p + "_avt);\n";
    }
    return s;
}

static void run_suite_attn(uint32_t N, int iters) {
    printf("\n=== Suite 3: Attention on ANE (24Q/8KV, D=128) @ N=%u ===\n", N);
    const AneApi &a = get_ane_api();
    const double attn_flops = 4.0 * 24.0 * 128.0 * (double)N * (double)N; // full N*N QK+AV
    std::string sN = std::to_string(N);

    AneSurf sq, sk, sv, srel, ssink, sgate, sout;
    sq.create(a.cSurf, 3072, N, false);
    sk.create(a.cSurf, 1024, N, false);
    sv.create(a.cSurf, 1024, N, false);
    srel.create(a.cSurf, 384, N, false);
    ssink.create(a.cSurf, 24, N, false);
    sgate.create(a.cSurf, 3072, N, false);
    sout.create(a.cSurf, 3072, N, false);

    // 3a. Explicit causal GQA attention (matmul + softmax + matmul)
    {
        BlobWriter bf;
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" +
            sq.buf_type() + " q, " + sk.buf_type() + " k, " + sv.buf_type() + " v) {\n"
            "        tensor<fp16, [1, 1, 3072, " + sN + "]> q0 = tensor_buffer_to_tensor<ios17>(input = q);\n"
            "        tensor<fp16, [1, 3072, 1, " + sN + "]> qt = reshape(shape = tensor<int32, [4]>([1, 3072, 1, " + sN + "]), x = q0);\n"
            "        tensor<fp16, [1, 1, 1024, " + sN + "]> k0 = tensor_buffer_to_tensor<ios17>(input = k);\n"
            "        tensor<fp16, [1, 1024, 1, " + sN + "]> kt = reshape(shape = tensor<int32, [4]>([1, 1024, 1, " + sN + "]), x = k0);\n"
            "        tensor<fp16, [1, 1, 1024, " + sN + "]> v0 = tensor_buffer_to_tensor<ios17>(input = v);\n"
            "        tensor<fp16, [1, 1024, 1, " + sN + "]> vt = reshape(shape = tensor<int32, [4]>([1, 1024, 1, " + sN + "]), x = v0);\n";
        mil += emit_gqa_attn_explicit(bf, "a", "qt", "kt", "vt", "o", N);
        mil += "        tensor<fp16, [1, 1, 3072, " + sN + "]> or_ = reshape(shape = tensor<int32, [4]>([1, 1, 3072, " + sN + "]), x = o);\n"
               "        " + sout.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = or_, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + sout.strides_str() + "));\n"
               "    } -> (y);\n}\n";
        auto r = run_mil_bench("attn_explicit_gqa", mil, &bf, {{"q", &sq}, {"k", &sk}, {"v", &sv}}, {{"y", &sout}},
                               attn_flops, (uint64_t)N * N * 2, 3, iters);
        char extra[64]; snprintf(extra, sizeof extra, "[48v=%.0fms]", r.ok ? r.med_ms * 48.0 : 0.0);
        print_row("attn_explicit_gqa", r, extra);
    }

    // 3b. Native ios18 scaled_dot_product_attention (causal mask)
    {
        BlobWriter bf;
        std::vector<_Float16> mask((size_t)N * N);
        for (uint32_t i = 0; i < N; i++)
            for (uint32_t j = 0; j < N; j++)
                mask[(size_t)i * N + j] = (j <= i) ? (_Float16)0.0f : (_Float16)(-10000.0f);
        uint64_t om = bf.add(1u, mask.data(), mask.size() * 2);
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" +
            sq.buf_type() + " q, " + sk.buf_type() + " k, " + sv.buf_type() + " v) {\n"
            "        tensor<fp16, [1, 1, " + sN + ", " + sN + "]> cm = const()[name = string(\"cm\"), val = tensor<fp16, [1, 1, " + sN + ", " + sN + "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(om) + ")))];\n"
            "        tensor<fp16, [1, 1, 3072, " + sN + "]> q0 = tensor_buffer_to_tensor<ios17>(input = q);\n"
            "        tensor<fp16, [1, 24, 128, " + sN + "]> q4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = q0);\n"
            "        tensor<fp16, [1, 24, " + sN + ", 128]> qt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = q4);\n"
            "        tensor<fp16, [1, 1, 1024, " + sN + "]> k0 = tensor_buffer_to_tensor<ios17>(input = k);\n"
            "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> k5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = k0);\n"
            "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> kt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = k5);\n"
            "        tensor<fp16, [1, 24, 128, " + sN + "]> k4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = kt5);\n"
            "        tensor<fp16, [1, 24, " + sN + ", 128]> kt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = k4);\n"
            "        tensor<fp16, [1, 1, 1024, " + sN + "]> v0 = tensor_buffer_to_tensor<ios17>(input = v);\n"
            "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> v5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = v0);\n"
            "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> vt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = v5);\n"
            "        tensor<fp16, [1, 24, 128, " + sN + "]> v4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = vt5);\n"
            "        tensor<fp16, [1, 24, " + sN + ", 128]> vt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = v4);\n"
            "        tensor<fp16, [1, 24, " + sN + ", 128]> av = scaled_dot_product_attention(query = qt, key = kt, value = vt, attn_mask = cm);\n"
            "        tensor<fp16, [1, 24, 128, " + sN + "]> avt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = av);\n"
            "        tensor<fp16, [1, 1, 3072, " + sN + "]> or_ = reshape(shape = tensor<int32, [4]>([1, 1, 3072, " + sN + "]), x = avt);\n"
            "        " + sout.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = or_, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + sout.strides_str() + "));\n"
            "    } -> (y);\n}\n";
        auto r = run_mil_bench("attn_sdpa_ios18", mil, &bf, {{"q", &sq}, {"k", &sk}, {"v", &sv}}, {{"y", &sout}},
                               attn_flops, (uint64_t)N * N * 2, 3, iters);
        char extra[64]; snprintf(extra, sizeof extra, "[48v=%.0fms]", r.ok ? r.med_ms * 48.0 : 0.0);
        print_row("attn_sdpa_ios18", r, extra);
    }

    // 3c. Full Inkling attention (rel_bias + sink + gate)
    {
        BlobWriter bf;
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" +
            sq.buf_type() + " q, " + sk.buf_type() + " k, " + sv.buf_type() + " v, " +
            srel.buf_type() + " r, " + ssink.buf_type() + " sk, " + sgate.buf_type() + " gt) {\n"
            "        tensor<fp16, [1, 1, 3072, " + sN + "]> q0 = tensor_buffer_to_tensor<ios17>(input = q);\n"
            "        tensor<fp16, [1, 3072, 1, " + sN + "]> qt = reshape(shape = tensor<int32, [4]>([1, 3072, 1, " + sN + "]), x = q0);\n"
            "        tensor<fp16, [1, 1, 1024, " + sN + "]> k0 = tensor_buffer_to_tensor<ios17>(input = k);\n"
            "        tensor<fp16, [1, 1024, 1, " + sN + "]> kt = reshape(shape = tensor<int32, [4]>([1, 1024, 1, " + sN + "]), x = k0);\n"
            "        tensor<fp16, [1, 1, 1024, " + sN + "]> v0 = tensor_buffer_to_tensor<ios17>(input = v);\n"
            "        tensor<fp16, [1, 1024, 1, " + sN + "]> vt = reshape(shape = tensor<int32, [4]>([1, 1024, 1, " + sN + "]), x = v0);\n"
            "        tensor<fp16, [1, 1, 384, " + sN + "]> r0 = tensor_buffer_to_tensor<ios17>(input = r);\n"
            "        tensor<fp16, [1, 384, 1, " + sN + "]> rt = reshape(shape = tensor<int32, [4]>([1, 384, 1, " + sN + "]), x = r0);\n"
            "        tensor<fp16, [1, 1, 24, " + sN + "]> sk0 = tensor_buffer_to_tensor<ios17>(input = sk);\n"
            "        tensor<fp16, [1, 24, 1, " + sN + "]> skt = reshape(shape = tensor<int32, [4]>([1, 24, 1, " + sN + "]), x = sk0);\n"
            "        tensor<fp16, [1, 1, 3072, " + sN + "]> gt0 = tensor_buffer_to_tensor<ios17>(input = gt);\n"
            "        tensor<fp16, [1, 3072, 1, " + sN + "]> gtt = reshape(shape = tensor<int32, [4]>([1, 3072, 1, " + sN + "]), x = gt0);\n";
        std::string s_rt = "rt", s_skt = "skt", s_gtt = "gtt";
        mil += emit_gqa_attn_explicit(bf, "ai", "qt", "kt", "vt", "o", N, &s_rt, &s_skt, &s_gtt);
        mil += "        tensor<fp16, [1, 1, 3072, " + sN + "]> or_ = reshape(shape = tensor<int32, [4]>([1, 1, 3072, " + sN + "]), x = o);\n"
               "        " + sout.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = or_, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + sout.strides_str() + "));\n"
               "    } -> (y);\n}\n";
        auto r = run_mil_bench("attn_inkling_full", mil, &bf,
                               {{"q", &sq}, {"k", &sk}, {"v", &sv}, {"r", &srel}, {"sk", &ssink}, {"gt", &sgate}},
                               {{"y", &sout}}, attn_flops + 2.0 * 24.0 * 16.0 * N * N, (uint64_t)N * N * 2, 3, iters);
        char extra[64]; snprintf(extra, sizeof extra, "[48v=%.0fms]", r.ok ? r.med_ms * 48.0 : 0.0);
        print_row("attn_inkling_rel_sink_gate", r, extra);
    }
}

// =========================================================================
// SUITE 4: Full Multi-Layer Fused Transformer Blocks on ANE
// =========================================================================
static void run_block_case(const char *name, uint32_t n_layers, uint32_t N, WFmt fmt,
                           bool inkling_style, bool kv_share_half, bool use_sdpa, int iters) {
    const AneApi &a = get_ane_api();
    AneSurf x, y;
    x.create(a.cSurf, 2304, N, false);
    y.create(a.cSurf, 2304, N, false);
    BlobWriter bf;
    uint64_t wb = 0;
    std::string sN = std::to_string(N);

    // Pre-build shared causal mask once if needed
    uint64_t om = 0;
    {
        std::vector<_Float16> mask((size_t)N * N);
        for (uint32_t i = 0; i < N; i++)
            for (uint32_t j = 0; j < N; j++)
                mask[(size_t)i * N + j] = (j <= i) ? (_Float16)0.0f : (_Float16)(-10000.0f);
        om = bf.add(1u, mask.data(), mask.size() * 2);
    }

    std::string mil = "program(1.3)\n{\n    func main<ios18>(" + x.buf_type() + " x) {\n"
        "        tensor<fp16, [1, 1, " + sN + ", " + sN + "]> cm = const()[name = string(\"cm\"), val = tensor<fp16, [1, 1, " + sN + ", " + sN + "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(om) + ")))];\n"
        "        tensor<fp16, [1, 1, 2304, " + sN + "]> x0 = tensor_buffer_to_tensor<ios17>(input = x);\n"
        "        tensor<fp16, [1, 2304, 1, " + sN + "]> h0 = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sN + "]), x = x0);\n";

    double total_flops = 0.0;
    std::string cur_h = "h0";
    std::string shared_k, shared_v;

    for (uint32_t li = 0; li < n_layers; li++) {
        std::string p = "l" + std::to_string(li);
        bool reuse_kv = kv_share_half && (li >= n_layers / 2) && !shared_k.empty();
        mil += emit_rmsnorm(bf, p + "_an", cur_h, p + "_a", 2304, N);

        uint32_t qkv_rows = inkling_style ? (reuse_kv ? 6552u : 8600u) : (reuse_kv ? 3072u : 5120u);
        mil += emit_weight(bf, p + "_wqkv", qkv_rows, 2304, fmt, 1000u + li * 10u, &wb);
        mil += emit_conv1x1(p + "_qkv", p + "_a", p + "_wqkv", qkv_rows, N);
        total_flops += 2.0 * (double)qkv_rows * 2304.0 * (double)N;

        mil += "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + p + "_q = slice_by_size(x = " + p + "_qkv, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 3072, 1, " + sN + "]));\n";
        std::string k_var, v_var;
        if (!reuse_kv) {
            uint32_t k_off = inkling_style ? 6552u : 3072u;
            uint32_t v_off = k_off + 1024u;
            mil += "        tensor<fp16, [1, 1024, 1, " + sN + "]> " + p + "_k = slice_by_size(x = " + p + "_qkv, begin = tensor<int32, [4]>([0, " + std::to_string(k_off) + ", 0, 0]), size = tensor<int32, [4]>([1, 1024, 1, " + sN + "]));\n";
            mil += "        tensor<fp16, [1, 1024, 1, " + sN + "]> " + p + "_v = slice_by_size(x = " + p + "_qkv, begin = tensor<int32, [4]>([0, " + std::to_string(v_off) + ", 0, 0]), size = tensor<int32, [4]>([1, 1024, 1, " + sN + "]));\n";
            k_var = p + "_k"; v_var = p + "_v";
            shared_k = k_var; shared_v = v_var;
        } else {
            k_var = shared_k; v_var = shared_v;
        }

        if (inkling_style) {
            mil += "        tensor<fp16, [1, 384, 1, " + sN + "]> " + p + "_rel = slice_by_size(x = " + p + "_qkv, begin = tensor<int32, [4]>([0, 3072, 0, 0]), size = tensor<int32, [4]>([1, 384, 1, " + sN + "]));\n";
            mil += "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + p + "_gt = slice_by_size(x = " + p + "_qkv, begin = tensor<int32, [4]>([0, 3456, 0, 0]), size = tensor<int32, [4]>([1, 3072, 1, " + sN + "]));\n";
            mil += "        tensor<fp16, [1, 24, 1, " + sN + "]> " + p + "_sk = slice_by_size(x = " + p + "_qkv, begin = tensor<int32, [4]>([0, 6528, 0, 0]), size = tensor<int32, [4]>([1, 24, 1, " + sN + "]));\n";
            std::string s_rel = p + "_rel", s_sk = p + "_sk", s_gt = p + "_gt";
            mil += emit_gqa_attn_explicit(bf, p + "_at", p + "_q", k_var, v_var, p + "_ao", N, &s_rel, &s_sk, &s_gt);
            total_flops += 4.0 * 24.0 * 128.0 * (double)N * (double)N + 2.0 * 24.0 * 16.0 * N * N;
        } else if (use_sdpa) {
            mil += "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_q4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = " + p + "_q);\n";
            mil += "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_qt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_q4);\n";
            mil += "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> " + p + "_k5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = " + k_var + ");\n";
            mil += "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> " + p + "_kt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = " + p + "_k5);\n";
            mil += "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_k4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = " + p + "_kt5);\n";
            mil += "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_kt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_k4);\n";
            mil += "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> " + p + "_v5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = " + v_var + ");\n";
            mil += "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> " + p + "_vt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = " + p + "_v5);\n";
            mil += "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_v4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = " + p + "_vt5);\n";
            mil += "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_vt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_v4);\n";
            mil += "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_av = scaled_dot_product_attention(query = " + p + "_qt, key = " + p + "_kt, value = " + p + "_vt, attn_mask = cm);\n";
            mil += "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_avt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_av);\n";
            mil += "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + p + "_ao = reshape(shape = tensor<int32, [4]>([1, 3072, 1, " + sN + "]), x = " + p + "_avt);\n";
            total_flops += 4.0 * 24.0 * 128.0 * (double)N * (double)N;
        } else {
            mil += emit_gqa_attn_explicit(bf, p + "_at", p + "_q", k_var, v_var, p + "_ao", N);
            total_flops += 4.0 * 24.0 * 128.0 * (double)N * (double)N;
        }

        mil += emit_weight(bf, p + "_wo", 2304, 3072, fmt, 1001u + li * 10u, &wb);
        mil += emit_conv1x1(p + "_out", p + "_ao", p + "_wo", 2304, N);
        total_flops += 2.0 * 2304.0 * 3072.0 * (double)N;
        mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_h1 = add(x = " + cur_h + ", y = " + p + "_out);\n";

        mil += emit_rmsnorm(bf, p + "_fn", p + "_h1", p + "_f", 2304, N);
        mil += emit_weight(bf, p + "_wgu", 9216, 2304, fmt, 1002u + li * 10u, &wb);
        mil += emit_weight(bf, p + "_wdn", 2304, 4608, fmt, 1003u + li * 10u, &wb);
        mil += emit_conv1x1(p + "_gu", p + "_f", p + "_wgu", 9216, N);
        mil += emit_softcapped_swiglu(p + "_ff", p + "_gu", 4608, N, inkling_style);
        mil += emit_conv1x1(p + "_dn", p + "_ff_h", p + "_wdn", 2304, N);
        total_flops += 2.0 * 3.0 * 2304.0 * 4608.0 * (double)N;
        mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_h2 = add(x = " + p + "_h1, y = " + p + "_dn);\n";
        cur_h = p + "_h2";
    }

    mil += "        tensor<fp16, [1, 1, 2304, " + sN + "]> yr = reshape(shape = tensor<int32, [4]>([1, 1, 2304, " + sN + "]), x = " + cur_h + ");\n"
           "        " + y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides_str() + "));\n"
           "    } -> (y);\n}\n";

    auto r = run_mil_bench(name, mil, &bf, {{"x", &x}}, {{"y", &y}}, total_flops, wb, 2, iters);
    char extra[96] = "";
    if (r.ok) {
        double ms_per_layer = r.med_ms / (double)n_layers;
        double tps48 = (double)N / (ms_per_layer * 48.0 / 1000.0);
        double tps36 = (double)N / (ms_per_layer * 36.0 / 1000.0);
        snprintf(extra, sizeof extra, "[48v=%.0f t/s | 36v=%.0f t/s]", tps48, tps36);
    }
    print_row(name, r, extra);
}

static void run_suite_block(uint32_t N, int iters) {
    printf("\n=== Suite 4: End-to-End Fused Dense Transformer Blocks (H=2304, FF=4608) @ N=%u ===\n", N);
    run_block_case("std_w4_explicit_1L",   1, N, WFmt::W4_PC,   false, false, false, iters);
    run_block_case("std_w4_sdpa_1L",       1, N, WFmt::W4_PC,   false, false, true,  iters);
    run_block_case("std_w4_sdpa_4L",       4, N, WFmt::W4_PC,   false, false, true,  iters);
    run_block_case("std_w4_kvshare_4L",    4, N, WFmt::W4_PC,   false, true,  true,  iters);
    run_block_case("std_lut2t_sdpa_4L",    4, N, WFmt::LUT2_TENSOR, false, false, true, iters);
    run_block_case("inkling_dense_w4_1L",  1, N, WFmt::W4_PC,   true,  false, false, iters);
    run_block_case("inkling_dense_w4_4L",  4, N, WFmt::W4_PC,   true,  false, false, iters);
}

static void run_suite_ablate(uint32_t N, int iters) {
    printf("\n=== Suite 6: Inkling Fused ANE Bottleneck Ablation (H=2304, FF=4608) @ N=%u ===\n", N);
    // 1. 4L vs 6L chunk size (same inkling_dense_w4 graph)
    run_block_case("ab_inkling_4L", 4, N, WFmt::W4_PC, true, false, false, iters);
    run_block_case("ab_inkling_6L", 6, N, WFmt::W4_PC, true, false, false, iters);

    // 2. Micro-ablate each Inkling-only op added on top of 1L (baseline = 8.11 ms)
    const AneApi &a = get_ane_api();
    std::string sN = std::to_string(N), sN1 = std::to_string(N + 1);
    auto run_1l = [&](const char *nm, bool add_rel_shift, bool add_dconv, bool add_clip, bool add_kvout, bool add_ctrl) {
        AneSurf x, y, kv_s;
        x.create(a.cSurf, 2304, N, false);
        y.create(a.cSurf, 2304, N, false);
        if (add_kvout) kv_s.create(a.cSurf, 2048, N, false);
        BlobWriter bf; uint64_t wb = 0;
        std::vector<_Float16> mask((size_t)N * N);
        for (uint32_t i = 0; i < N; i++)
            for (uint32_t j = 0; j < N; j++)
                mask[(size_t)i * N + j] = (j <= i) ? (_Float16)0.0f : (_Float16)(-10000.0f);
        uint64_t om = bf.add(1u, mask.data(), mask.size() * 2);
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" + x.buf_type() + " x) {\n"
            "        tensor<fp16, [1, 1, " + sN + ", " + sN + "]> cm = const()[name = string(\"cm\"), val = tensor<fp16, [1, 1, " + sN + ", " + sN + "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(om) + ")))];\n"
            "        tensor<fp16, [1, 1, 2304, " + sN + "]> x0 = tensor_buffer_to_tensor<ios17>(input = x);\n"
            "        tensor<fp16, [1, 2304, 1, " + sN + "]> h0 = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sN + "]), x = x0);\n";
        std::string cur_h = "h0";
        if (add_ctrl) {
            for (int ci = 0; ci < 4; ci++) {
                std::string cp = "c" + std::to_string(ci);
                mil += emit_rmsnorm(bf, cp + "_u", cur_h, cp + "_xn", 2304, N);
                mil += "        tensor<fp16, [1, 4608, 1, " + sN + "]> " + cp + "_cat = concat(axis = int32(1), interleave = bool(false), values = (" + cp + "_xn, " + cp + "_xn));\n";
                mil += emit_weight(bf, cp + "_wd", 64, 4608, WFmt::W8_PC, 500u + ci * 3u, &wb);
                mil += emit_weight(bf, cp + "_wgf", 4608, 64, WFmt::W8_PC, 501u + ci * 3u, &wb);
                mil += emit_conv1x1(cp + "_lo", cp + "_cat", cp + "_wd", 64, N);
                mil += emit_conv1x1(cp + "_gf0", cp + "_lo", cp + "_wgf", 4608, N);
                mil += "        tensor<fp16, [1, 4608, 1, " + sN + "]> " + cp + "_gf = tanh(x = " + cp + "_gf0);\n"
                       "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + cp + "_g = slice_by_size(x = " + cp + "_gf, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 2304, 1, " + sN + "]));\n"
                       "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + cp + "_f = slice_by_size(x = " + cp + "_gf, begin = tensor<int32, [4]>([0, 2304, 0, 0]), size = tensor<int32, [4]>([1, 2304, 1, " + sN + "]));\n"
                       "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + cp + "_o = mul(x = " + cp + "_g, y = " + cp + "_f);\n"
                       "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + cp + "_h = add(x = " + cur_h + ", y = " + cp + "_o);\n";
                cur_h = cp + "_h";
            }
        }
        mil += emit_rmsnorm(bf, "l0_an", cur_h, "l0_a", 2304, N);
        mil += emit_weight(bf, "l0_wqkv", 8600, 2304, WFmt::W4_PC, 1000u, &wb);
        mil += emit_conv1x1("l0_qkv", "l0_a", "l0_wqkv", 8600, N);
        mil += "        tensor<fp16, [1, 3072, 1, " + sN + "]> l0_q = slice_by_size(x = l0_qkv, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 3072, 1, " + sN + "]));\n"
               "        tensor<fp16, [1, 384, 1, " + sN + "]> l0_rel = slice_by_size(x = l0_qkv, begin = tensor<int32, [4]>([0, 3072, 0, 0]), size = tensor<int32, [4]>([1, 384, 1, " + sN + "]));\n"
               "        tensor<fp16, [1, 3072, 1, " + sN + "]> l0_gt = slice_by_size(x = l0_qkv, begin = tensor<int32, [4]>([0, 3456, 0, 0]), size = tensor<int32, [4]>([1, 3072, 1, " + sN + "]));\n"
               "        tensor<fp16, [1, 24, 1, " + sN + "]> l0_sk = slice_by_size(x = l0_qkv, begin = tensor<int32, [4]>([0, 6528, 0, 0]), size = tensor<int32, [4]>([1, 24, 1, " + sN + "]));\n"
               "        tensor<fp16, [1, 1024, 1, " + sN + "]> l0_k0 = slice_by_size(x = l0_qkv, begin = tensor<int32, [4]>([0, 6552, 0, 0]), size = tensor<int32, [4]>([1, 1024, 1, " + sN + "]));\n"
               "        tensor<fp16, [1, 1024, 1, " + sN + "]> l0_v0 = slice_by_size(x = l0_qkv, begin = tensor<int32, [4]>([0, 7576, 0, 0]), size = tensor<int32, [4]>([1, 1024, 1, " + sN + "]));\n";
        std::string kv = "l0_k0", vv = "l0_v0", qv = "l0_q", rv = "l0_rel";
        if (add_dconv) {
            auto emit_dc = [&](const std::string &dn, const std::string &in, uint32_t C, const std::string &out) {
                std::vector<_Float16> cw(C * 4); fill_fp16(cw, 0.2f, 301u + C);
                uint64_t oc = bf.add(1u, cw.data(), cw.size() * 2);
                std::string sC = std::to_string(C);
                mil += "        tensor<fp16, [" + sC + ", 1, 1, 4]> " + dn + "_w = const()[name = string(\"" + dn + "_w\"), val = tensor<fp16, [" + sC + ", 1, 1, 4]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(oc) + ")))];\n"
                       "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + out + " = conv(x = " + in + ", weight = " + dn + "_w, strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"custom\"), pad = tensor<int32, [4]>([0, 0, 3, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(" + sC + "));\n";
            };
            emit_dc("dc_k", "l0_k0", 1024, "l0_kc"); emit_dc("dc_v", "l0_v0", 1024, "l0_vc");
            kv = "l0_kc"; vv = "l0_vc";
        }
        if (add_clip) {
            auto emit_cl = [&](const std::string &cn, const std::string &in, uint32_t nh, uint32_t hd, const std::string &out) {
                std::string snh = std::to_string(nh), shd = std::to_string(hd), sC = std::to_string(nh * hd);
                mil += "        tensor<fp16, [1, " + snh + ", " + shd + ", " + sN + "]> " + cn + "_r = reshape(shape = tensor<int32, [4]>([1, " + snh + ", " + shd + ", " + sN + "]), x = " + in + ");\n"
                       "        tensor<fp16, [1, " + snh + ", " + shd + ", " + sN + "]> " + cn + "_ps = mul(x = " + cn + "_r, y = fp16(0.125));\n"
                       "        tensor<fp16, [1, " + snh + ", " + shd + ", " + sN + "]> " + cn + "_sq = mul(x = " + cn + "_ps, y = " + cn + "_ps);\n"
                       "        tensor<fp16, [1, " + snh + ", 1, " + sN + "]> " + cn + "_s2 = reduce_sum(x = " + cn + "_sq, axes = tensor<int32, [1]>([2]), keep_dims = bool(true));\n"
                       "        tensor<fp16, [1, " + snh + ", 1, " + sN + "]> " + cn + "_ep = add(x = " + cn + "_s2, y = fp16(0.0001));\n"
                       "        tensor<fp16, [1, " + snh + ", 1, " + sN + "]> " + cn + "_iv = pow(x = " + cn + "_ep, y = fp16(-0.5));\n"
                       "        tensor<fp16, [1, " + snh + ", 1, " + sN + "]> " + cn + "_fc = minimum(x = " + cn + "_iv, y = fp16(1.0));\n"
                       "        tensor<fp16, [1, " + snh + ", " + shd + ", " + sN + "]> " + cn + "_m = mul(x = " + cn + "_r, y = " + cn + "_fc);\n"
                       "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + out + " = reshape(shape = tensor<int32, [4]>([1, " + sC + ", 1, " + sN + "]), x = " + cn + "_m);\n";
            };
            emit_cl("cl_q", qv, 24, 128, "l0_qc"); emit_cl("cl_k", kv, 8, 128, "l0_kcl");
            emit_cl("cl_v", vv, 8, 128, "l0_vcl"); emit_cl("cl_r", rv, 24, 16, "l0_rc");
            qv = "l0_qc"; kv = "l0_kcl"; vv = "l0_vcl"; rv = "l0_rc";
        }
        // Attention (with optional Toeplitz pad+reshape shift!)
        mil += "        tensor<fp16, [1, 24, 128, " + sN + "]> q4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = " + qv + ");\n"
               "        tensor<fp16, [1, 24, " + sN + ", 128]> qt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = q4);\n"
               "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> k5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = " + kv + ");\n"
               "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> kt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = k5);\n"
               "        tensor<fp16, [1, 24, 128, " + sN + "]> k4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = kt5);\n"
               "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> v5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = " + vv + ");\n"
               "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> vt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = v5);\n"
               "        tensor<fp16, [1, 24, 128, " + sN + "]> v4 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = vt5);\n"
               "        tensor<fp16, [1, 24, " + sN + ", 128]> vt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = v4);\n"
               "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> sc0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = qt, y = k4);\n"
               "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> sc = mul(x = sc0, y = fp16(0.08838835));\n";
        std::vector<_Float16> rb(16 * N); fill_fp16(rb, 0.05f, 701u);
        uint64_t orb = bf.add(1u, rb.data(), rb.size() * 2);
        mil += "        tensor<fp16, [1, 1, 16, " + sN + "]> rbw = const()[name = string(\"rbw\"), val = tensor<fp16, [1, 1, 16, " + sN + "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(orb) + ")))];\n"
               "        tensor<fp16, [1, 24, 16, " + sN + "]> r4 = reshape(shape = tensor<int32, [4]>([1, 24, 16, " + sN + "]), x = " + rv + ");\n"
               "        tensor<fp16, [1, 24, " + sN + ", 16]> rt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = r4);\n"
               "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> rb0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = rt, y = rbw);\n";
        std::string rb_use = "rb0";
        if (add_rel_shift) {
            mil += "        tensor<fp16, [1, 24, " + sN + ", " + sN1 + "]> rbp = pad(x = rb0, pad = tensor<int32, [8]>([0, 0, 0, 0, 0, 0, 1, 0]), mode = string(\"constant\"), constant_val = fp16(0.0));\n"
                   "        tensor<fp16, [1, 24, " + sN1 + ", " + sN + "]> rbs = reshape(shape = tensor<int32, [4]>([1, 24, " + sN1 + ", " + sN + "]), x = rbp);\n"
                   "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> rb1 = slice_by_size(x = rbs, begin = tensor<int32, [4]>([0, 0, 1, 0]), size = tensor<int32, [4]>([1, 24, " + sN + ", " + sN + "]));\n";
            rb_use = "rb1";
        }
        mil += "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> scr = add(x = sc, y = " + rb_use + ");\n"
               "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> scm = add(x = scr, y = cm);\n"
               "        tensor<fp16, [1, 24, " + sN + ", 1]> sk = reshape(shape = tensor<int32, [4]>([1, 24, " + sN + ", 1]), x = l0_sk);\n"
               "        tensor<fp16, [1, 24, " + sN + ", " + sN1 + "]> scs = concat(axis = int32(3), interleave = bool(false), values = (scm, sk));\n"
               "        tensor<fp16, [1, 24, " + sN + ", " + sN1 + "]> pr1 = softmax(axis = int32(3), x = scs);\n"
               "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> pr = slice_by_size(x = pr1, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 24, " + sN + ", " + sN + "]));\n"
               "        tensor<fp16, [1, 24, " + sN + ", 128]> av = matmul(transpose_x = bool(false), transpose_y = bool(false), x = pr, y = vt);\n"
               "        tensor<fp16, [1, 24, 128, " + sN + "]> avt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = av);\n"
               "        tensor<fp16, [1, 3072, 1, " + sN + "]> o0 = reshape(shape = tensor<int32, [4]>([1, 3072, 1, " + sN + "]), x = avt);\n"
               "        tensor<fp16, [1, 3072, 1, " + sN + "]> gs = sigmoid(x = l0_gt);\n"
               "        tensor<fp16, [1, 3072, 1, " + sN + "]> ao = mul(x = o0, y = gs);\n";
        mil += emit_weight(bf, "l0_wo", 2304, 3072, WFmt::W4_PC, 1001u, &wb);
        mil += emit_conv1x1("l0_out0", "ao", "l0_wo", 2304, N);
        std::string aout = "l0_out0";
        if (add_dconv) {
            std::vector<_Float16> cw(2304 * 4); fill_fp16(cw, 0.2f, 401u);
            uint64_t oc = bf.add(1u, cw.data(), cw.size() * 2);
            mil += "        tensor<fp16, [2304, 1, 1, 4]> dca_w = const()[name = string(\"dca_w\"), val = tensor<fp16, [2304, 1, 1, 4]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(oc) + ")))];\n"
                   "        tensor<fp16, [1, 2304, 1, " + sN + "]> l0_outc = conv(x = l0_out0, weight = dca_w, strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"custom\"), pad = tensor<int32, [4]>([0, 0, 3, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(2304));\n";
            aout = "l0_outc";
        }
        mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> l0_h1 = add(x = " + cur_h + ", y = " + aout + ");\n";
        mil += emit_rmsnorm(bf, "l0_fn", "l0_h1", "l0_f", 2304, N);
        mil += emit_weight(bf, "l0_wgu", 9216, 2304, WFmt::W4_PC, 1002u, &wb);
        mil += emit_weight(bf, "l0_wdn", 2304, 4608, WFmt::W4_PC, 1003u, &wb);
        mil += emit_conv1x1("l0_gu", "l0_f", "l0_wgu", 9216, N);
        mil += emit_softcapped_swiglu("l0_ff", "l0_gu", 4608, N, true);
        mil += emit_conv1x1("l0_dn0", "l0_ff_h", "l0_wdn", 2304, N);
        std::string mout = "l0_dn0";
        if (add_dconv) {
            std::vector<_Float16> cw(2304 * 4); fill_fp16(cw, 0.2f, 402u);
            uint64_t oc = bf.add(1u, cw.data(), cw.size() * 2);
            mil += "        tensor<fp16, [2304, 1, 1, 4]> dcm_w = const()[name = string(\"dcm_w\"), val = tensor<fp16, [2304, 1, 1, 4]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(oc) + ")))];\n"
                   "        tensor<fp16, [1, 2304, 1, " + sN + "]> l0_dnc = conv(x = l0_dn0, weight = dcm_w, strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"custom\"), pad = tensor<int32, [4]>([0, 0, 3, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(2304));\n";
            mout = "l0_dnc";
        }
        mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> l0_h2 = add(x = l0_h1, y = " + mout + ");\n"
               "        tensor<fp16, [1, 1, 2304, " + sN + "]> yr = reshape(shape = tensor<int32, [4]>([1, 1, 2304, " + sN + "]), x = l0_h2);\n"
               "        " + y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides_str() + "));\n";
        std::vector<std::pair<std::string, AneSurf *>> outs = {{"y", &y}};
        std::string rets = "y";
        if (add_kvout) {
            mil += "        tensor<fp16, [1, 2048, 1, " + sN + "]> kvc = concat(axis = int32(1), interleave = bool(false), values = (" + kv + ", " + vv + "));\n"
                   "        tensor<fp16, [1, 1, 2048, " + sN + "]> kvr = reshape(shape = tensor<int32, [4]>([1, 1, 2048, " + sN + "]), x = kvc);\n"
                   "        " + kv_s.buf_type() + " kvo = tensor_to_tensor_buffer<ios17>(input = kvr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + kv_s.strides_str() + "));\n";
            outs.push_back({"kvo", &kv_s});
            rets += ", kvo";
        }
        mil += "    } -> (" + rets + ");\n}\n";
        double flops = 2.0 * (8600.0 * 2304.0 + 2304.0 * 3072.0 + 3.0 * 2304.0 * 4608.0) * (double)N + 4.0 * 24.0 * 128.0 * N * N;
        auto r = run_mil_bench(nm, mil, &bf, {{"x", &x}}, outs, flops, wb, 2, iters);
        char extra[96] = "";
        if (r.ok) snprintf(extra, sizeof extra, "[48v=%.0fms (%.0f t/s)]", r.med_ms * 48.0, (double)N / (r.med_ms * 48.0 / 1000.0));
        print_row(nm, r, extra);
    };
    run_1l("ab1_base",           false, false, false, false, false);
    run_1l("ab1_plus_rel_shift", true,  false, false, false, false);
    run_1l("ab1_plus_dconv4",    false, true,  false, false, false);
    run_1l("ab1_plus_clip",      false, false, true,  false, false);
    run_1l("ab1_plus_kvout",     false, false, false, true,  false);
    run_1l("ab1_plus_ctrl",      false, false, false, false, true);
    run_1l("ab1_all_no_ctrl",    true,  true,  true,  true,  false);
    run_1l("ab1_all_with_ctrl",  true,  true,  true,  true,  true);
}

static void run_suite_decode(int iters) {
    printf("\n=== Suite 5: Decode / Verify Latency on ANE (4L Fused Linear+FFN Backbone, H=2304, FF=4608) ===\n");
    // Measures pure ANE linear+FFN decode cost (N=1 and N=8, excluding KV attention) for 4 fused layers
    // to check ANE decode bandwidth ceiling for W4 vs LUT2 on A18 Pro!
    const AneApi &a = get_ane_api();
    uint32_t ns[] = {1, 8};
    struct DCase { const char *name; WFmt fmt; };
    DCase dcases[] = {
        {"dec4L_w4_pc",       WFmt::W4_PC},
        {"dec4L_lut2_tensor", WFmt::LUT2_TENSOR},
    };
    for (uint32_t dn : ns) {
        AneSurf x, y;
        x.create(a.cSurf, 2304, dn, false);
        y.create(a.cSurf, 2304, dn, false);
        std::string sN = std::to_string(dn);
        for (int ci = 0; ci < 2; ci++) {
            BlobWriter bf; uint64_t wb = 0;
            std::string mil = "program(1.3)\n{\n    func main<ios18>(" + x.buf_type() + " x) {\n"
                "        tensor<fp16, [1, 1, 2304, " + sN + "]> x0 = tensor_buffer_to_tensor<ios17>(input = x);\n"
                "        tensor<fp16, [1, 2304, 1, " + sN + "]> h0 = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sN + "]), x = x0);\n";
            std::string cur = "h0";
            double flops = 0.0;
            for (uint32_t li = 0; li < 4; li++) {
                std::string p = "d" + std::to_string(li);
                mil += emit_rmsnorm(bf, p + "_an", cur, p + "_a", 2304, dn);
                mil += emit_weight(bf, p + "_wqkv", 5120, 2304, dcases[ci].fmt, 2000u + li * 10u, &wb);
                mil += emit_conv1x1(p + "_qkv", p + "_a", p + "_wqkv", 5120, dn);
                mil += "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + p + "_q = slice_by_size(x = " + p + "_qkv, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 3072, 1, " + sN + "]));\n";
                mil += emit_weight(bf, p + "_wo", 2304, 3072, dcases[ci].fmt, 2001u + li * 10u, &wb);
                mil += emit_conv1x1(p + "_out", p + "_q", p + "_wo", 2304, dn);
                mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_h1 = add(x = " + cur + ", y = " + p + "_out);\n";
                mil += emit_rmsnorm(bf, p + "_fn", p + "_h1", p + "_f", 2304, dn);
                mil += emit_weight(bf, p + "_wgu", 9216, 2304, dcases[ci].fmt, 2002u + li * 10u, &wb);
                mil += emit_weight(bf, p + "_wdn", 2304, 4608, dcases[ci].fmt, 2003u + li * 10u, &wb);
                mil += emit_conv1x1(p + "_gu", p + "_f", p + "_wgu", 9216, dn);
                mil += emit_softcapped_swiglu(p + "_ff", p + "_gu", 4608, dn, false);
                mil += emit_conv1x1(p + "_dn", p + "_ff_h", p + "_wdn", 2304, dn);
                mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_h2 = add(x = " + p + "_h1, y = " + p + "_dn);\n";
                cur = p + "_h2";
                flops += 2.0 * (5120.0 * 2304.0 + 2304.0 * 3072.0 + 3.0 * 2304.0 * 4608.0) * (double)dn;
            }
            mil += "        tensor<fp16, [1, 1, 2304, " + sN + "]> yr = reshape(shape = tensor<int32, [4]>([1, 1, 2304, " + sN + "]), x = " + cur + ");\n"
                   "        " + y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides_str() + "));\n"
                   "    } -> (y);\n}\n";
            char nm[64]; snprintf(nm, sizeof nm, "%s_N%u", dcases[ci].name, dn);
            auto r = run_mil_bench(nm, mil, &bf, {{"x", &x}}, {{"y", &y}}, flops, wb, 3, iters);
            char extra[96] = "";
            if (r.ok) {
                double ms48 = r.med_ms * 12.0;
                double ms36 = r.med_ms * 9.0;
                snprintf(extra, sizeof extra, "[48v=%.1fms (%.0f t/s) | 36v=%.1fms]", ms48, (double)dn / (ms48 / 1000.0), ms36);
            }
            print_row(nm, r, extra);
        }
    }
}

int main(int argc, char **argv) {
    uint32_t N = 512;
    int iters = 10;
    std::string only = "all";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--n") && i + 1 < argc) N = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    }

    if ((only == "glimmer" || only == "glimmer-full" || only == "glimmer-neo") && (!N || N > 2048 || iters < 1)) return 2;
    char brand[128] = "unknown";
    size_t blen = sizeof(brand);
    sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0);
    printf("ANE Prefill Probe | Host: %s | N=%u | iters=%d | proc_fp=%.1f MB\n",
           brand, N, iters, get_phys_footprint_mb());
    if (!get_ane_api().ok) {
        fprintf(stderr, "ERROR: AppleNeuralEngine private API unavailable.\n");
        return 1;
    }

    if (only == "glimmer-neo") {
        const FfnCase cases[] = {{"glimmer_ff3840_w4", WFmt::W4_PC, false},
                                 {"glimmer_ff3840_lut2_sc", WFmt::LUT2_TENSOR_SC, false}};
        return bench_dense_ffn(N, iters, 6656, 3840, 52, cases, 2) ? 0 : 1;
    }
    if (only == "glimmer-full") {
        const FfnCase cases[] = {{"glimmer_ff19968_w4", WFmt::W4_PC, false},
                                 {"glimmer_ff19968_lut2", WFmt::LUT2_TENSOR, false}};
        return bench_dense_ffn(N, iters, 6656, 19968, 52, cases, 2) ? 0 : 1;
    }
    if (only == "glimmer") {
        // Six independent channel slices. The full FFN sums their down projections.
        const FfnCase cases[] = {{"glimmer_ff3328_w4", WFmt::W4_PC, false},
                                 {"glimmer_ff3328_lut2", WFmt::LUT2_TENSOR, false}};
        return bench_dense_ffn(N, iters, 6656, 19968 / 6, 52 * 6, cases, 2) ? 0 : 1;
    }
    if (only == "all" || only == "linear") run_suite_linear(N, iters);
    if (only == "all" || only == "ffn")    run_suite_ffn(N, iters);
    if (only == "all" || only == "attn")   run_suite_attn(N, iters);
    if (only == "all" || only == "block")  run_suite_block(N, iters);
    if (only == "ablate")                  run_suite_ablate(N, iters);
    if (only == "all" || only == "decode") run_suite_decode(iters);

    printf("\nDone. Final proc_fp=%.1f MB\n", get_phys_footprint_mb());
    return 0;
}
