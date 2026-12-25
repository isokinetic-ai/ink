// Load time, run time, memory and accuracy of MoE experts compiled into ANE programs with 2-bit weights.
// Takes directories written by tools/ane_expert_export.py; several are treated as layers and cycled.
//
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation -framework IOSurface \
//     tools/ane_expert_probe.mm -o /tmp/ane-expert-probe
//   /tmp/ane-expert-probe [--experts 64] [--width 256] [--cycles 2] [--keep] [--purge] DIR...
//
// --keep holds every layer loaded, otherwise one is loaded at a time. --ahead N instead loads the next N layers in the
// background and runs --runs batches per layer, as a streaming prefill would. --purge deletes the compiled copies at the end.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <dlfcn.h>
#include <future>
#include <mach/mach.h>
#include <string>
#include <sys/stat.h>
#include <vector>

@protocol Client <NSObject>
+ (id)sharedConnection;
- (BOOL)compiledModelExistsFor:(id)model;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned int)qos error:(NSError **)error;
- (void)purgeCompiledModel:(id)model;
@end
@protocol Model <NSObject>
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol Surface <NSObject>
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol Request <NSObject>
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices outputs:(NSArray *)outputs
          outputIndices:(NSArray *)outputIndices weightsBuffer:(id)weightsBuffer perfStats:(id)perfStats
         procedureIndex:(NSNumber *)procedureIndex sharedEvents:(id)sharedEvents transactionHandle:(id)transactionHandle;
@end

static const uint32_t H = 2304, QOS = QOS_CLASS_USER_INITIATED;
static id<Client> client;
static double now() { return CFAbsoluteTimeGetCurrent(); }

struct Surf {
    IOSurfaceRef ref = nullptr;
    id obj = nil;
    size_t stride = 0;
    void create(uint32_t width) {
        stride = (width * 2 + 63) / 64 * 64;
        ref = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth: @(width), (id)kIOSurfaceHeight: @(H), (id)kIOSurfaceBytesPerElement: @2,
            (id)kIOSurfaceBytesPerRow: @(stride), (id)kIOSurfaceAllocSize: @((stride * H + 16383) & ~16383ull),
            (id)kIOSurfacePixelFormat: @(0x4c303068)});
        obj = [(Class<Surface>)NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:ref];
    }
    _Float16 *row(uint32_t r) { return (_Float16 *)((char *)IOSurfaceGetBaseAddress(ref) + r * stride); }
};

struct Layer {
    std::string dir;
    id model = nil;
    NSMutableArray *requests = nil;   // per expert at the chosen width
    double compile_s = 0;
};

static void memory(const char *label) {
    vm_statistics64_data_t v; mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n);
    const double mb = vm_page_size / 1e6;
    printf("  memory %-14s wired %.0f, file-backed %.0f, compressed %.0f, free %.0f MB; swapped out so far %.0f MB\n", label,
           v.wire_count * mb, v.external_page_count * mb, v.compressor_page_count * mb, v.free_count * mb, v.swapouts * mb);
    fflush(stdout);
}

static bool load(Layer &l, uint32_t width, uint32_t experts, Surf &x, Surf &y, double &seconds) {
    NSError *err = nil;
    std::string key = "ink_expert_probe_" + l.dir.substr(l.dir.rfind('/') + 1);
    l.model = [(Class<Model>)NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:@(l.dir.c_str()) isDirectory:YES] key:@(key.c_str())];
    if (![client compiledModelExistsFor:l.model]) {
        double t = now();
        if (![client compileModel:l.model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"} qos:QOS error:&err]) {
            printf("compile failed: %s\n", err.description.UTF8String); return false;
        }
        l.compile_s = now() - t;
    }
    double t = now();
    if (![client loadModel:l.model options:@{} qos:QOS error:&err]) { printf("load failed: %s\n", err.description.UTF8String); return false; }
    seconds = now() - t;
    NSDictionary *desc = [l.model modelAttributes][@"ANEFModelDescription"];
    NSDictionary *ids = desc[@"kANEFModelProcedureNameToIDMapKey"];
    NSMutableDictionary *byid = [NSMutableDictionary dictionary];
    for (NSDictionary *p in desc[@"ANEFModelProcedures"]) byid[p[@"ANEFModelProcedureID"]] = p;
    l.requests = [NSMutableArray array];
    for (uint32_t e = 0; e < experts; e++) {
        NSNumber *pid = ids[[NSString stringWithFormat:@"e%u_%u", e, width]];
        if (!pid) { printf("no procedure e%u_%u\n", e, width); return false; }
        [l.requests addObject:[(Class<Request>)NSClassFromString(@"_ANERequest") requestWithInputs:@[x.obj]
            inputIndices:byid[pid][@"ANEFModelInputSymbolIndexArray"] outputs:@[y.obj]
            outputIndices:byid[pid][@"ANEFModelOutputSymbolIndexArray"] weightsBuffer:nil perfStats:nil
            procedureIndex:pid sharedEvents:nil transactionHandle:nil]];
    }
    return true;
}

static double run(Layer &l, uint32_t e) {
    NSError *err = nil;
    double t = now();
    if (![client evaluateWithModel:l.model options:@{} request:l.requests[e] qos:QOS error:&err]) {
        printf("run failed: %s\n", err.description.UTF8String); exit(1);
    }
    return now() - t;
}

static std::vector<_Float16> read_f16(const std::string &path) {
    std::vector<_Float16> v;
    if (FILE *f = fopen(path.c_str(), "rb")) {
        struct stat st; fstat(fileno(f), &st); v.resize(st.st_size / 2);
        if (fread(v.data(), 2, v.size(), f) != v.size()) v.clear();
        fclose(f);
    }
    return v;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        uint32_t width = 256, cycles = 2, experts = 64, ahead = 0, runs = 28;
        bool keep = false, purge = false;
        std::vector<Layer> layers;
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            if (a == "--width") width = atoi(argv[++i]);
            else if (a == "--cycles") cycles = atoi(argv[++i]);
            else if (a == "--experts") experts = atoi(argv[++i]);
            else if (a == "--ahead") ahead = atoi(argv[++i]);
            else if (a == "--runs") runs = atoi(argv[++i]);
            else if (a == "--keep") keep = true;
            else if (a == "--purge") purge = true;
            else { Layer l; l.dir = a; layers.push_back(l); }
        }
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        client = [(Class<Client>)NSClassFromString(@"_ANEClient") sharedConnection];
        if (!client || layers.empty()) { fprintf(stderr, "no ANE, or no directories given\n"); return 1; }
        Surf x, y; x.create(width); y.create(width);
        memory("at start");
        for (uint32_t c = 0; ahead && c < cycles; c++) {
            const double t0 = now();
            double waited = 0, busy = 0, loads = 0;
            std::vector<std::future<double>> pending(layers.size());
            auto start = [&](size_t i) {
                if (i < layers.size()) pending[i] = std::async(std::launch::async, [&, i] {
                    @autoreleasepool { double s = 0; if (!load(layers[i], width, experts, x, y, s)) exit(1); return s; }
                });
            };
            for (size_t i = 0; i < ahead; i++) start(i);
            for (size_t i = 0; i < layers.size(); i++) {
                double t = now();
                loads += pending[i].get();
                waited += now() - t;
                start(i + ahead);
                for (uint32_t k = 0; k < runs; k++) busy += run(layers[i], k % experts);
                t = now();
                [client unloadModel:layers[i].model options:@{} qos:QOS error:nil];   // queues behind a running load
                layers[i].model = nil; layers[i].requests = nil;
                waited += now() - t;
            }
            printf("cycle %u, %u loading ahead: %zu layers in %.2f s; ANE running %.2f s (%.3f ms per batch), waiting to load and unload %.2f s; load %.0f ms each\n",
                   c, ahead, layers.size(), now() - t0, busy, 1e3 * busy / (layers.size() * runs), waited, 1e3 * loads / layers.size());
        }
        for (uint32_t c = 0; !ahead && c < cycles; c++) {
            double t0 = now(), loads = 0, worst = 0, first = 0, again = 0;
            for (Layer &l : layers) {
                double s = 0;
                if (!l.model && !load(l, width, experts, x, y, s)) return 1;
                if (l.compile_s) { printf("  %s compiled in %.1f s\n", l.dir.c_str(), l.compile_s); t0 += l.compile_s; l.compile_s = 0; }
                loads += s; worst = std::max(worst, s);
                for (uint32_t e = 0; e < experts; e++) first += run(l, e);
                for (uint32_t e = 0; e < experts; e++) again += run(l, e);
                if (!keep) { if (&l == &layers.back()) memory("loaded"); [client unloadModel:l.model options:@{} qos:QOS error:nil]; l.model = nil; l.requests = nil; }
            }
            const double k = 1e3 / (layers.size() * experts);
            printf("cycle %u: %zu layers in %.2f s; load %.0f ms per layer (worst %.0f); per expert first run %.3f ms, repeat %.3f ms\n",
                   c, layers.size(), now() - t0, 1e3 * loads / layers.size(), 1e3 * worst, first * k, again * k);
            if (keep) memory("all loaded");
        }
        // Accuracy against float math on the same 2-bit weights, with real inputs.
        Layer &l = layers[0];
        double s;
        if (!l.model && !load(l, width, experts, x, y, s)) return 1;
        std::vector<_Float16> xs = read_f16(l.dir + "/x.f16"), ys = read_f16(l.dir + "/y.f16");
        const uint32_t checked = std::min(16u, experts);
        const size_t W = xs.size() / (checked * H);
        double lo = 1e9, sum = 0;
        for (uint32_t e = 0; W >= width && ys.size() == xs.size() && e < checked; e++) {
            for (uint32_t r = 0; r < H; r++) memcpy(x.row(r), &xs[(e * H + r) * W], width * 2);
            run(l, e);
            double sig = 0, noise = 0;
            for (uint32_t r = 0; r < H; r++) for (uint32_t t = 0; t < width; t++) {
                double ref = ys[(e * H + r) * W + t], d = (double)y.row(r)[t] - ref;
                sig += ref * ref; noise += d * d;
            }
            const double db = 10 * log10(sig / noise);
            lo = std::min(lo, db); sum += db / checked;
        }
        if (W >= width) printf("accuracy against float on the same weights: %.1f dB mean, %.1f dB worst of %u experts\n", sum, lo, checked);
        for (Layer &m : layers) if (m.model) {
            [client unloadModel:m.model options:@{} qos:QOS error:nil];
        }
        if (purge) for (Layer &m : layers) {
            id model = [(Class<Model>)NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:@(m.dir.c_str()) isDirectory:YES]
                key:@(("ink_expert_probe_" + m.dir.substr(m.dir.rfind('/') + 1)).c_str())];
            [client purgeCompiledModel:model];
        }
    }
}
