// Path B Probe: Static-Compiled Multi-Procedure ANE MoE Feasibility on Apple A18 Pro (MacBook Neo).
//
// Tests whether A18 Pro's `aned` cleanly compiles, loads, and executes 24 layers of statically compiled
// MoE experts as multi-procedure ANE 1x1 conv models — measuring:
//   1. Multi-procedure compile & load time (e.g. 24 experts/layer in lut3, or 50/32 experts/layer in lut2)
//   2. Real memory pressure across ALL 24 loaded layers simultaneously (both proc phys_footprint and
//      system `vm_stat` / `aned` RSS via `ps`)
//   3. Real end-to-end 48-visit prefill latency & tok/s (N=512 or N=1024):
//        - Compiled 24-layer dense attention (`w4_pc`, 48 visits) +
//        - Compiled static MoE experts (`0..E-1` procedures per layer at `N_exp=64` or `128`)
//
// Build:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation -framework IOSurface \
//     tools/ane_moe_static_probe.mm -o /tmp/ane-moe-static-probe
//
// Run:
//   /tmp/ane-moe-static-probe --mode 24e_lut3    # 24 layers x 24E lut3 (~1.72 GB experts + ~0.32 GB dense)
//   /tmp/ane-moe-static-probe --mode 50_32_lut2  # 24 layers x (50 core / 32 outer) lut2 (~1.96 GB + ~0.32 GB)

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
#include <sys/sysctl.h>
#include <unistd.h>
#include <vector>

@protocol MoeProbeAneClient <NSObject>
+ (id)sharedConnection;
- (BOOL)compiledModelExistsFor:(id)model;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned int)qos error:(NSError **)error;
- (void)purgeCompiledModel:(id)model;
@end
@protocol MoeProbeAneModel <NSObject>
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol MoeProbeAneSurface <NSObject>
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol MoeProbeAneRequest <NSObject>
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices
                outputs:(NSArray *)outputs outputIndices:(NSArray *)outputIndices
          weightsBuffer:(id)weightsBuffer perfStats:(id)perfStats
         procedureIndex:(NSNumber *)procedureIndex sharedEvents:(id)sharedEvents transactionHandle:(id)transactionHandle;
@end

struct AneApi {
    bool ok = false;
    __strong id<MoeProbeAneClient> client = nil;
    Class<MoeProbeAneModel> cModel = nil;
    Class<MoeProbeAneSurface> cSurf = nil;
    Class<MoeProbeAneRequest> cReq = nil;
};

static const AneApi &get_ane_api() {
    static AneApi *api = []() {
        AneApi *a = new AneApi();
        @autoreleasepool {
            if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW))
                return a;
            Class cClient = NSClassFromString(@"_ANEClient");
            if (!cClient) return a;
            id shared = [(Class<MoeProbeAneClient>)cClient sharedConnection];
            if (!shared) return a;
            a->client = shared;
            a->cModel = (Class<MoeProbeAneModel>)NSClassFromString(@"_ANEModel");
            a->cSurf = (Class<MoeProbeAneSurface>)NSClassFromString(@"_ANEIOSurfaceObject");
            a->cReq = (Class<MoeProbeAneRequest>)NSClassFromString(@"_ANERequest");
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

    bool create(Class<MoeProbeAneSurface> cSurf, uint32_t r, uint32_t w) {
        release();
        rows = r; width = w; eb = 2u;
        stride_b = ((w * eb + 63u) / 64u) * 64u;
        alloc_b = ((uint64_t)stride_b * r + 16383ull) & ~16383ull;
        NSDictionary *props = @{
            (id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(r),
            (id)kIOSurfaceBytesPerElement: @(eb), (id)kIOSurfaceBytesPerRow: @(stride_b),
            (id)kIOSurfaceAllocSize: @(alloc_b),
            (id)kIOSurfacePixelFormat: @(0x4c303068),
        };
        ref = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!ref) return false;
        surf_obj = [cSurf objectWithIOSurface:ref];
        if (!surf_obj) { release(); return false; }
        IOSurfaceLock(ref, 0, nullptr);
        uint8_t *base = (uint8_t *)IOSurfaceGetBaseAddress(ref);
        for (uint32_t y = 0; y < r; y++) {
            _Float16 *row = (_Float16 *)(base + (size_t)y * stride_b);
            for (uint32_t x = 0; x < w; x++)
                row[x] = (_Float16)(0.01f * (float)(((int)((x * 11 + y * 17) % 21)) - 10));
        }
        IOSurfaceUnlock(ref, 0, nullptr);
        return true;
    }
    std::string strides_str() const {
        uint64_t st = stride_b / eb, pl = (uint64_t)rows * st;
        return "[" + std::to_string(pl) + ", " + std::to_string(pl) + ", " + std::to_string(st) + ", 1]";
    }
    std::string buf_type() const {
        return "tensor_buffer<fp16, shape=[1, 1, " + std::to_string(rows) + ", " + std::to_string(width) +
               "], strides=" + strides_str() + ", interleave_factors=[1, 1, 1, 1]>";
    }
    void release() {
        surf_obj = nil;
        if (ref) { CFRelease(ref); ref = nullptr; }
    }
    ~AneSurf() { release(); }
};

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

static void print_sys_mem(const char *label) {
    // Report proc footprint + system free/wired/compressed + aned RSS
    double proc_mb = get_phys_footprint_mb();
    FILE *fp = popen("ps -axo rss,comm | grep -E 'aned|ANE' | grep -v grep | awk '{s+=$1} END {printf \"%.1f\", s/1024.0}'", "r");
    char aned_buf[64] = "0.0";
    if (fp) { if (fgets(aned_buf, sizeof aned_buf, fp)) {} pclose(fp); }
    vm_statistics64_data_t vm;
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    double free_mb = 0, wired_mb = 0, comp_mb = 0;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) == KERN_SUCCESS) {
        double ps = (double)vm_page_size / (1024.0 * 1024.0);
        free_mb = vm.free_count * ps;
        wired_mb = vm.wire_count * ps;
        comp_mb = vm.compressor_page_count * ps;
    }
    printf("  [mem %-18s] proc=%.1f MB | aned_rss=%s MB | sys_wired=%.0f MB | sys_comp=%.0f MB | sys_free=%.0f MB\n",
           label, proc_mb, aned_buf, wired_mb, comp_mb, free_mb);
    fflush(stdout);
}

static void fill_bytes(std::vector<uint8_t> &v, uint32_t seed) {
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < v.size(); i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        v[i] = (uint8_t)(x & 0xFFu);
    }
}

static std::string emit_lut_conv(BlobWriter &bf, const std::string &p, const std::string &in,
                                 const std::string &out, uint32_t co, uint32_t ci, uint32_t N,
                                 int bits, uint32_t seed, uint64_t *wbytes) {
    std::string sco = std::to_string(co), sci = std::to_string(ci), sN = std::to_string(N);
    uint32_t n_entries = 1u << bits;
    uint32_t dtype = (bits == 2) ? 10u : 12u;
    std::string tname = (bits == 2) ? "uint2" : "uint3";
    size_t idx_bytes = ((size_t)co * ci * (size_t)bits + 7u) / 8u;
    std::vector<uint8_t> idx(idx_bytes);
    fill_bytes(idx, seed);
    std::vector<_Float16> lut(n_entries);
    for (uint32_t i = 0; i < n_entries; i++) {
        float v = ((float)i / (float)(n_entries - 1) - 0.5f) * 0.04f;
        lut[i] = (_Float16)v;
    }
    std::vector<_Float16> rsc(co, (_Float16)0.5f);
    uint64_t oi = bf.add(dtype, idx.data(), idx.size());
    uint64_t ol = bf.add(1u, lut.data(), lut.size() * 2);
    uint64_t os = bf.add(1u, rsc.data(), rsc.size() * 2);
    if (wbytes) *wbytes += idx.size() + lut.size() * 2 + rsc.size() * 2;

    std::string s;
    s += "        tensor<fp16, [" + sco + ", " + sci + ", 1, 1]> " + p + "_w = constexpr_lut_to_dense(indices = tensor<" +
         tname + ", [" + sco + ", " + sci + ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
         std::to_string(oi) + "))), lut = tensor<fp16, [1, 1, 1, 1, " + std::to_string(n_entries) +
         ", 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ol) + "))));\n";
    s += "        tensor<fp16, [1, " + sco + ", 1, " + sN + "]> " + p + "_y0 = conv(x = " + in + ", weight = " + p +
         "_w, strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n";
    s += "        tensor<fp16, [1, " + sco + ", 1, 1]> " + p + "_sc = const()[name = string(\"" + p +
         "_sc\"), val = tensor<fp16, [1, " + sco + ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
         std::to_string(os) + ")))];\n";
    s += "        tensor<fp16, [1, " + sco + ", 1, " + sN + "]> " + out + " = mul(x = " + p + "_y0, y = " + p + "_sc);\n";
    return s;
}

static std::string emit_lut_conv_ref(const std::string &p, const std::string &in,
                                     const std::string &out, uint32_t co, uint32_t ci, uint32_t N,
                                     int bits, uint64_t oi, uint64_t ol, uint64_t os) {
    std::string sco = std::to_string(co), sci = std::to_string(ci), sN = std::to_string(N);
    uint32_t n_entries = 1u << bits;
    std::string tname = (bits == 2) ? "uint2" : "uint3";
    std::string s;
    s += "        tensor<fp16, [" + sco + ", " + sci + ", 1, 1]> " + p + "_w = constexpr_lut_to_dense(indices = tensor<" +
         tname + ", [" + sco + ", " + sci + ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
         std::to_string(oi) + "))), lut = tensor<fp16, [1, 1, 1, 1, " + std::to_string(n_entries) +
         ", 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ol) + "))));\n";
    s += "        tensor<fp16, [1, " + sco + ", 1, " + sN + "]> " + p + "_y0 = conv(x = " + in + ", weight = " + p +
         "_w, strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n";
    s += "        tensor<fp16, [1, " + sco + ", 1, 1]> " + p + "_sc = const()[name = string(\"" + p +
         "_sc\"), val = tensor<fp16, [1, " + sco + ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
         std::to_string(os) + ")))];\n";
    s += "        tensor<fp16, [1, " + sco + ", 1, " + sN + "]> " + out + " = mul(x = " + p + "_y0, y = " + p + "_sc);\n";
    return s;
}

static void add_lut_blobs(BlobWriter &bf, uint32_t co, uint32_t ci, int bits, uint32_t seed,
                          uint64_t &oi, uint64_t &ol, uint64_t &os, uint64_t *wbytes) {
    uint32_t n_entries = 1u << bits;
    uint32_t dtype = (bits == 2) ? 10u : 12u;
    size_t idx_bytes = ((size_t)co * ci * (size_t)bits + 7u) / 8u;
    std::vector<uint8_t> idx(idx_bytes);
    fill_bytes(idx, seed);
    std::vector<_Float16> lut(n_entries);
    for (uint32_t i = 0; i < n_entries; i++) lut[i] = (_Float16)(((float)i / (float)(n_entries - 1) - 0.5f) * 0.04f);
    std::vector<_Float16> rsc(co, (_Float16)0.5f);
    oi = bf.add(dtype, idx.data(), idx.size());
    ol = bf.add(1u, lut.data(), lut.size() * 2);
    os = bf.add(1u, rsc.data(), rsc.size() * 2);
    if (wbytes) *wbytes += idx.size() + lut.size() * 2 + rsc.size() * 2;
}

struct LoadedLayerMoE {
    id model = nil;
    std::string dir;
    std::vector<id> reqs; // one request per expert procedure e = 0..E-1
    uint32_t n_experts = 0;
    uint64_t weight_bytes = 0;
    double compile_ms = 0, load_ms = 0;
};

static bool build_layer_moe(int layer_idx, uint32_t n_experts, uint32_t N_exp, int bits, bool multi_width,
                            AneSurf &sx, AneSurf &sy, LoadedLayerMoE &out, std::string &err_str) {
    const AneApi &a = get_ane_api();
    BlobWriter bf;
    uint64_t wb = 0;
    std::vector<uint32_t> widths;
    if (multi_width) widths = {64u, 128u, 256u};
    else widths = {N_exp};
    std::vector<AneSurf> extra_sx(widths.size()), extra_sy(widths.size());
    for (size_t wi = 0; wi < widths.size(); wi++) {
        extra_sx[wi].create(a.cSurf, 2304, widths[wi]);
        extra_sy[wi].create(a.cSurf, 2304, widths[wi]);
    }
    std::string mil = "program(1.3)\n{\n";
    for (uint32_t e = 0; e < n_experts; e++) {
        uint64_t gu_oi, gu_ol, gu_os, dn_oi, dn_ol, dn_os;
        add_lut_blobs(bf, 2304, 2304, bits, (uint32_t)(layer_idx * 256 + e * 2), gu_oi, gu_ol, gu_os, &wb);
        add_lut_blobs(bf, 2304, 1152, bits, (uint32_t)(layer_idx * 256 + e * 2 + 1), dn_oi, dn_ol, dn_os, &wb);
        for (size_t wi = 0; wi < widths.size(); wi++) {
            uint32_t nw = widths[wi];
            std::string sN = std::to_string(nw);
            std::string ep = multi_width ? ("e" + std::to_string(e) + "_" + sN) : ("e" + std::to_string(e));
            AneSurf &wsx = (widths.size() == 1) ? sx : extra_sx[wi];
            AneSurf &wsy = (widths.size() == 1) ? sy : extra_sy[wi];
            mil += "    func " + ep + "<ios18>(" + wsx.buf_type() + " x) {\n";
            mil += "        tensor<fp16, [1, 1, 2304, " + sN + "]> x0 = tensor_buffer_to_tensor<ios17>(input = x);\n";
            mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> xt = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sN + "]), x = x0);\n";
            mil += emit_lut_conv_ref(ep + "_gu", "xt", ep + "_gu_o", 2304, 2304, nw, bits, gu_oi, gu_ol, gu_os);
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_g = slice_by_size(x = " + ep + "_gu_o, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 1152, 1, " + sN + "]));\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_u = slice_by_size(x = " + ep + "_gu_o, begin = tensor<int32, [4]>([0, 1152, 0, 0]), size = tensor<int32, [4]>([1, 1152, 1, " + sN + "]));\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_gsc = mul(x = " + ep + "_g, y = fp16(0.25));\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_gth = tanh(x = " + ep + "_gsc);\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_gcap = mul(x = " + ep + "_gth, y = fp16(4.0));\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_gsig = sigmoid(x = " + ep + "_g);\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_ga = mul(x = " + ep + "_gcap, y = " + ep + "_gsig);\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_usc = mul(x = " + ep + "_u, y = fp16(0.04));\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_uth = tanh(x = " + ep + "_usc);\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_ucap = mul(x = " + ep + "_uth, y = fp16(25.0));\n";
            mil += "        tensor<fp16, [1, 1152, 1, " + sN + "]> " + ep + "_h = mul(x = " + ep + "_ga, y = " + ep + "_ucap);\n";
            mil += emit_lut_conv_ref(ep + "_dn", ep + "_h", ep + "_yt", 2304, 1152, nw, bits, dn_oi, dn_ol, dn_os);
            mil += "        tensor<fp16, [1, 1, 2304, " + sN + "]> " + ep + "_yr = reshape(shape = tensor<int32, [4]>([1, 1, 2304, " + sN + "]), x = " + ep + "_yt);\n";
            mil += "        " + wsy.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = " + ep + "_yr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + wsy.strides_str() + "));\n";
            mil += "    } -> (y);\n";
        }
    }
    mil += "}\n";

    char keybuf[96];
    snprintf(keybuf, sizeof keybuf, "moe_static_L%02d_%uE_b%d_N%u%s", layer_idx, n_experts, bits, N_exp, multi_width ? "_mw" : "");
    std::string key(keybuf);
    std::string dir = std::string("/tmp/ink-ane-moe-probe/") + key;
    out.dir = dir;
    out.n_experts = n_experts;
    out.weight_bytes = wb;

    @autoreleasepool {
        NSError *err = nil;
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:@((dir + "/weights").c_str()) withIntermediateDirectories:YES attributes:nil error:&err];
        FILE *fp = fopen((dir + "/model.mil").c_str(), "wb");
        if (!fp || fwrite(mil.data(), 1, mil.size(), fp) != mil.size() || fclose(fp) != 0) {
            err_str = "write model.mil failed"; return false;
        }
        if (!bf.write(dir + "/weights/weight.bin")) { err_str = "write weight.bin failed"; return false; }

        id model = [a.cModel modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
        if (!model) { err_str = "modelAtURL nil"; return false; }
        if ([a.client compiledModelExistsFor:model]) [a.client purgeCompiledModel:model];
        NSDictionary *copts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
        double t0 = CFAbsoluteTimeGetCurrent();
        if (![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err]) {
            err_str = err ? (err.localizedDescription.UTF8String ?: "compile failed") : "compile failed";
            return false;
        }
        double t1 = CFAbsoluteTimeGetCurrent();
        out.compile_ms = (t1 - t0) * 1000.0;
        if (![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
            err_str = err ? (err.localizedDescription.UTF8String ?: "load failed") : "load failed";
            return false;
        }
        double t2 = CFAbsoluteTimeGetCurrent();
        out.load_ms = (t2 - t1) * 1000.0;
        out.model = model;

        NSDictionary *attrs = [model modelAttributes];
        NSDictionary *desc = attrs[@"ANEFModelDescription"];
        NSDictionary *pmap = desc[@"kANEFModelProcedureNameToIDMapKey"];
        NSArray *procs = desc[@"ANEFModelProcedures"];
        if (!pmap || !procs) { err_str = "missing model desc"; return false; }
        out.reqs.resize(n_experts, nil);
        for (uint32_t e = 0; e < n_experts; e++) {
            NSString *enm = multi_width ? [NSString stringWithFormat:@"e%u_%u", e, N_exp] : [NSString stringWithFormat:@"e%u", e];
            NSNumber *pid = pmap[enm];
            NSDictionary *pe = nil;
            for (NSDictionary *cand in procs) {
                if ([cand[@"ANEFModelProcedureID"] isEqualToNumber:pid]) { pe = cand; break; }
            }
            if (!pe) { err_str = "missing proc"; return false; }
            out.reqs[e] = [a.cReq requestWithInputs:@[sx.surf_obj]
                                       inputIndices:pe[@"ANEFModelInputSymbolIndexArray"]
                                            outputs:@[sy.surf_obj]
                                      outputIndices:pe[@"ANEFModelOutputSymbolIndexArray"]
                                      weightsBuffer:nil perfStats:nil procedureIndex:pid
                                       sharedEvents:nil transactionHandle:nil];
        }
        return true;
    }
}

int main(int argc, char **argv) {
    std::string mode = "24e_lut3";
    uint32_t n_layers = 24;
    uint32_t N_exp = 128;
    bool multi_width = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) n_layers = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n-exp") && i + 1 < argc) N_exp = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--multi-width")) multi_width = true;
    }

    char brand[128] = "unknown";
    size_t blen = sizeof(brand);
    sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0);
    int bits = (mode == "50_32_lut2") ? 2 : 3;
    printf("ANE Static Multi-Proc MoE Probe | Host: %s | mode=%s | layers=%u | N_exp=%u | bits=%d\n",
           brand, mode.c_str(), n_layers, N_exp, bits);
    const AneApi &a = get_ane_api();
    if (!a.ok) { fprintf(stderr, "ERROR: ANE API unavailable\n"); return 1; }
    print_sys_mem("baseline");

    AneSurf sx, sy;
    sx.create(a.cSurf, 2304, N_exp);
    sy.create(a.cSurf, 2304, N_exp);

    std::vector<LoadedLayerMoE> layers(n_layers);
    double tot_cmp = 0, tot_ld = 0;
    uint64_t tot_wb = 0;
    uint32_t tot_e = 0;
    for (uint32_t li = 0; li < n_layers; li++) {
        uint32_t ne = (mode == "50_32_lut2") ? ((li >= 6 && li < 18) ? 50u : 32u) : 24u;
        std::string err;
        if (!build_layer_moe((int)li, ne, N_exp, bits, multi_width, sx, sy, layers[li], err)) {
            printf("  FAIL at layer %u (%uE): %s\n", li, ne, err.c_str());
            break;
        }
        tot_cmp += layers[li].compile_ms;
        tot_ld += layers[li].load_ms;
        tot_wb += layers[li].weight_bytes;
        tot_e += ne;
        if (li == 0 || li == 5 || li == 11 || li == 17 || li + 1 == n_layers) {
            printf("  Loaded L00..L%02u (%4u experts, %6.1f MB W) | last cmp=%5.0fms ld=%3.0fms\n",
                   li, tot_e, tot_wb / (1024.0 * 1024.0), layers[li].compile_ms, layers[li].load_ms);
            print_sys_mem("loaded");
        }
    }

    // Benchmark full 48-visit schedule (0..5, 6..17 x 3, 18..23) executing ALL experts in each visit!
    // For N=512, k=4 -> 2,048 assignments/visit:
    //   24e_lut3: avg 85 tok/exp -> 24 calls at N_exp=128 (or 64+128)
    //   50_32_lut2: at N=1024, k=4 -> 4,096 assignments/visit -> avg 82-128 tok/exp -> 50/32 calls at N_exp=128
    std::vector<uint32_t> sched;
    for (uint32_t i = 0; i < std::min(6u, n_layers); i++) sched.push_back(i);
    if (n_layers >= 18) {
        for (int p = 0; p < 3; p++)
            for (uint32_t i = 6; i < 18; i++) sched.push_back(i);
    }
    for (uint32_t i = 18; i < n_layers; i++) sched.push_back(i);

    bool all_ok = true;
    for (auto &L : layers) if (!L.model) all_ok = false;
    if (all_ok) {
        // Warmup 1 pass
        NSError *err = nil;
        for (uint32_t li : sched) {
            for (uint32_t e = 0; e < layers[li].n_experts; e++) {
                [a.client evaluateWithModel:layers[li].model options:@{} request:layers[li].reqs[e]
                                        qos:QOS_CLASS_USER_INITIATED error:&err];
            }
        }
        // Timed 3 passes
        double times[3];
        uint32_t total_calls = 0;
        for (uint32_t li : sched) total_calls += layers[li].n_experts;
        for (int it = 0; it < 3; it++) {
            double t0 = CFAbsoluteTimeGetCurrent();
            for (uint32_t li : sched) {
                for (uint32_t e = 0; e < layers[li].n_experts; e++) {
                    if (![a.client evaluateWithModel:layers[li].model options:@{} request:layers[li].reqs[e]
                                                 qos:QOS_CLASS_USER_INITIATED error:&err]) {
                        printf("  EVAL FAIL L%u e%u: %s\n", li, e, err ? err.localizedDescription.UTF8String : "?");
                        all_ok = false; break;
                    }
                }
                if (!all_ok) break;
            }
            times[it] = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
        }
        std::sort(times, times + 3);
        double med = times[1];
        printf("\n=== 48-Visit Static ANE MoE Benchmark (%u expert evals @ N_exp=%u) ===\n", total_calls, N_exp);
        printf("  Total compile=%.1fs | Total load=%.2fs | Total W=%.2f GB\n",
               tot_cmp / 1000.0, tot_ld / 1000.0, tot_wb / (1024.0 * 1024.0 * 1024.0));
        printf("  Full 48v MoE time: %.1f ms (min %.1f ms) | %.3f ms/expert\n",
               med, times[0], med / (double)total_calls);
        // Project full prefill including ~240ms (N=512) or ~480ms (N=1024) compiled ANE dense+attn + ~100ms overhead
        uint32_t eff_toks = (mode == "50_32_lut2") ? 1024u : 512u;
        double dense_ms = (eff_toks == 1024u) ? 480.0 : 240.0;
        double est_total_ms = med + dense_ms + 100.0;
        printf("  Projected %u-tok prefill (MoE %.0fms + Dense/Attn %.0fms + ~100ms gather): %.0f ms -> %.0f tok/s!\n",
               eff_toks, med, dense_ms, est_total_ms, (double)eff_toks / (est_total_ms / 1000.0));
        print_sys_mem("after_eval");
    }

    // Cleanup
    @autoreleasepool {
        NSFileManager *fm = [NSFileManager defaultManager];
        for (auto &L : layers) {
            if (L.model) {
                [a.client unloadModel:L.model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil];
                [a.client purgeCompiledModel:L.model];
                L.model = nil;
            }
            if (!L.dir.empty()) [fm removeItemAtPath:@(L.dir.c_str()) error:nil];
        }
    }
    print_sys_mem("after_unload");
    return 0;
}
