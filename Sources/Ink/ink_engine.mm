// ink engine: Inkling 2 Mini on Metal. Implements docs/INKLING.md for decode (one token
// per call), everything resident in RAM. The whole GGUF is one no-copy MTLBuffer; tensors
// are addressed by offset.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>

#include <dispatch/dispatch.h>
extern "C" void vvtanhf(float *, const float *, const int *);   // Accelerate; its umbrella header clashes with ours
#include <dlfcn.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <math.h>
#include <objc/runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <simd/simd.h>
#include <string>
#include <thread>
#include <map>
#include <array>
#include <vector>

#include "gguf.h"
#include "ink.h"
#include "ink_early_reads.h"

#if !__has_feature(objc_arc)
#error "ink_engine.mm must be compiled with ARC (-fobjc-arc)"
#endif

@protocol InkAneClient <NSObject>
+ (id)sharedConnection;
- (BOOL)compiledModelExistsFor:(id)model;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned int)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned int)qos error:(NSError **)error;
- (void)purgeCompiledModel:(id)model;
@end
@protocol InkAneModel <NSObject>
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol InkAneSurface <NSObject>
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol InkAneWaitEvent <NSObject>
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
@end
@protocol InkAneSignalEvent <NSObject>
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(uint32_t)idx eventType:(int64_t)type sharedEvent:(id)event;
@end
@protocol InkAneSharedEvents <NSObject>
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
@end
@protocol InkAneRequest <NSObject>
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices
                outputs:(NSArray *)outputs outputIndices:(NSArray *)outputIndices
          weightsBuffer:(id)weightsBuffer perfStats:(id)perfStats
         procedureIndex:(NSNumber *)procedureIndex sharedEvents:(id)sharedEvents transactionHandle:(id)transactionHandle;
- (void)setCompletionHandler:(void (^)(BOOL, NSError *))handler;
@end

static const char *kKernelSource =
#include "ink_kernels_metal.h"
#ifdef INK_HEAD_PROBE
R"INKMETAL(
kernel void probe_head(device float *x [[buffer(0)]], device const float *delta [[buffer(1)]],
                       constant float &scale [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    x[i] = x[i] * scale + delta[i];
}
)INKMETAL"
#endif
    ;

namespace {

constexpr int H = 2304, N_LAYERS = 24, N_HEAD = 24, HEAD_DIM = 128, KV_DIM = 1024;
constexpr int LOOP_START = 6, LOOP_END = 18, LOOP_PASSES = 3, BLOCK = 6;
constexpr int FF = 1152, TOP_K = 8, WINDOW = 1024, VOCAB_REAL = 200058;
// Batched passes take up to MAXB tokens, prefill passes up to PB. Sliding-window KV rings hold
// WINDOW + PB slots so a pass never overwrites keys still inside the window of any of its queries
// (or of an accepted position after a speculative rollback).
constexpr int MAXB = 16, PB = 512, RING = WINDOW + PB;   // PB: prefill chunk (tokens per pass)
constexpr int N_VISITS = LOOP_START + (LOOP_END - LOOP_START) * LOOP_PASSES + (N_LAYERS - LOOP_END);
constexpr size_t CONV_VISIT_FLOATS = 3 * (2 * KV_DIM + 2 * H);           // 19,968 floats (79,872 B, 256-aligned)
constexpr size_t HIST_VISIT_FLOATS = (3 + MAXB) * (2 * KV_DIM + 2 * H);  // 126,464 floats (505,856 B, 256-aligned)
constexpr float QK_CLIP = 22.627416997969522f, REL_CLIP = 8.0f, LOG_FLOOR = 8192.f, LOG_ALPHA = 0.1f;

inline bool is_global(int i) { return i == 5 || i == 11 || i == 17 || i == 23; }

struct T {                        // a tensor in the mapped file (or packed resident buffer)
    const gguf_tensor *t = nullptr;
    uint64_t res_off = 0;         // byte offset inside m->weights (equals t->offset when mmap-resident)
    uint64_t rp_off = UINT64_MAX; // byte offset inside m->repack_buf (INKX0002 kernel-order layout)
    uint8_t rp_scale = 0;         // T3 and S2: tensors of a layer with equal numbers share their input scales
    int16_t rbias_layer = -1;     // >= 0 for router_bias (routes to padded 128-entry router_bias_buf when pruned)
    uint64_t off() const { return res_off; }
    uint64_t file_off() const { return t->offset; }
    uint64_t rows() const { return t->ne[1]; }
    uint64_t cols() const { return t->ne[0]; }
    uint64_t row_bytes() const { return gguf_row_bytes(t->type, t->ne[0]); }
};

struct Layer {
    bool pinned = true;           // false when experts stream via MTLIOCommandBuffer
    uint64_t rp_exp_stride = 0;   // expert stride in m->repack_buf (INKX0002)
    T attn_res_query, attn_norm, q_inp_norm, k_inp_norm, v_inp_norm;
    T q, k, v, rel, gate, sink, k_conv, v_conv, k_conv_proj, v_conv_proj;
    T q_clip, rel_clip, rel_bias, out, attn_post_conv;
    T ffn_res_query, ffn_norm, router, router_bias, gate_up, down, ffn_post_conv;
    T dense_gate[LOOP_PASSES], dense_up[LOOP_PASSES], dense_down[LOOP_PASSES]; // Path A dense unrolled FFNs
    T loop_msg_query, ctrl_down[4], ctrl_gain[4], ctrl_forget[4];   // q, k, v, ffn
};

// Optional 16 KB-aligned contiguous expert sidecar (.inkx): one single NVMe read per expert.
struct InkxHeader {
    char magic[8];                // "INKX0001"
    uint64_t gguf_size;
    uint64_t dn_off;
    uint64_t blob_bytes[N_LAYERS];
    uint64_t layer_off[N_LAYERS];
    uint64_t expert_stride[N_LAYERS];
};
// Kernel-order repacked sidecar (.inkx v2/v3): repacked dense + repacked 16 KB-aligned MoE experts.
struct Inkx2Header {
    char magic[8];                // "INKX0002" to "INKX0006"
    uint64_t gguf_size;
    uint64_t dn_off;
    uint64_t blob_bytes[N_LAYERS];
    uint64_t layer_off[N_LAYERS];
    uint64_t expert_stride[N_LAYERS];
    uint64_t gu_bytes[N_LAYERS];
    uint64_t dn_bytes[N_LAYERS];
    uint64_t dense_off[N_LAYERS][9];   // q, k, v, rel, gate, sink, out, k_conv_proj, v_conv_proj
    uint64_t dense_bytes[N_LAYERS][9];
    uint32_t dense_fmt;                // 0 = Q8 (lossless), 1 = Q6 (6.5 bpw), 2 = Q4_1 (5.0 bpw), 3 = Q3_1 (4.0 bpw), 4 = T3 (3.125 bpw), 5 = S2 (2.125 bpw)
    uint32_t pad;
};
struct Inkx3Header {
    Inkx2Header v2;                    // magic = "INKX0003", "INKX0004" for expert_fmt 2 "INKX0005" for T3 dense or "INKX0006" for S2 dense, so older builds refuse them
    uint16_t n_experts[N_LAYERS];      // per-layer surviving expert count (<= 128)
    uint32_t top_k;                    // active experts per token (4, 6, or 8)
    uint32_t expert_fmt;               // 0 = standard repacked, 1 = TQ1_5 (FWHT-128 + trellis), 2 = TQ1_5 with rows interleaved
};
// Drafter kernel-order repacked sidecar (.inkx): contiguous [r32][st][8] backbone matrices (q8/q6/q4_step4).
// Selector codebooks and norms stay in the source GGUF so packing --dense q4 preserves Q8_0/Q6_K selector accuracy.
struct InkdHeader {
    char magic[8];                // "INKD0001"
    uint64_t gguf_size;
    uint32_t kind;                // 1 = DSpark (27 mats), 2 = DFlash 2 (47 mats)
    uint32_t dense_fmt;           // 0 = Q8, 1 = Q6, 2 = Q4_1
    uint32_t tile32;              // 1 = [r32][st][8] contiguous layout for d_rp_reg8
    uint32_t n_mats;
    uint64_t mat_off[64];
    uint64_t mat_bytes[64];
};
constexpr uint64_t INKX_ALIGN = 16384;
inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

// Persistent prefix/KV cache header (.inkkv): all GPU payload sections are 16 KB-aligned so
// ink_session_load streams directly into Private Metal buffers via MTLIOCommandBuffer (0 staging RAM).
struct InkkvHeader {
    char magic[8];           // "INKV0001"
    uint64_t gguf_size;
    uint64_t model_hash;
    uint32_t kv_fmt;
    uint32_t pos;
    uint32_t n_tokens;
    uint32_t slide_slots;    // min(pos, RING)
    uint32_t has_drafter;
    uint32_t d_slide_slots;  // min(pos, DRING) if has_drafter
    int32_t  last_argmax;
    uint32_t has_logits;
    uint64_t off_tokens;
    uint64_t off_logits;
    uint64_t off_conv;
    uint64_t off_slide;
    uint64_t off_global;
    uint64_t off_drafter;
    uint64_t total_bytes;
};
static_assert(sizeof(InkkvHeader) <= INKX_ALIGN, "InkkvHeader fits in 16 KB");

struct MixkParams { uint32_t nblk, nq, raw; int32_t write_slot; uint32_t has_norm, idx[11]; uint64_t norm_off[4]; uint32_t rinv_base, pad; };
struct NormsParams { uint64_t norm_off[4]; uint32_t row[4]; };
struct Seg { uint32_t row0, rows, in, out_off; uint64_t w_off; };
struct MvsParams { uint32_t nseg, cols, total_rows, ep; uint64_t row_bytes, ep_conv_off; float ep_scale; uint32_t pad; Seg seg[8]; };
struct CtrlParams { uint32_t nslot, pad; uint64_t down_off[4], gain_off[4], forget_off[4], norm_off[4]; uint32_t xrow[4], mrow[4], orow[4], xinv[4], minv[4]; };
// rinv slots: inverse RMS of mix outputs (mixed rows 0-3, msgs rows 4-7, ffn mix 8, final 9)
constexpr uint32_t RI_MIXED = 0, RI_MSGS = 4, RI_FFN = 8, RI_OUT = 9;
struct QkvParams { uint32_t pos, is_global, slot; float tau, conv_scale; uint32_t kv_stride; uint64_t qclip_off, relclip_off, relbias_off, kconv_off, vconv_off; };
struct Att2Params { uint32_t pos, slot_mod, lo, c0, chunk, nchunks, kv_stride, pad; };
struct KvBboxParams { uint32_t blk0, nblks, kv_stride, blk_stride; };
struct BboxSelParams { uint32_t recent_lo, last_blk, top_k, blk_stride, max_sel, q_stride, proj_stride, pad; };
constexpr uint32_t ATT_CHUNK = 64, ATT_CHUNK_GLOBAL = 256, ATT_BBOX_MAX_SEL = 256;
enum { KV_F32 = 0, KV_F16 = 1, KV_Q8 = 2, KV_Q4 = 3 };
inline size_t kv_head_bytes(int fmt) { return fmt == KV_F32 ? 512u : fmt == KV_F16 ? 256u : fmt == KV_Q8 ? 136u : 80u; }
inline size_t kv_slot_floats(int fmt) { return kv_head_bytes(fmt) * 8u / 4u; }
constexpr size_t DKV_SLOT_FLOATS = 272u;   // DSpark Q8 KV: 8 heads * 136 B / 4 = 272 floats (1088 B / slot)
struct MoeParams { uint32_t ff, cols; uint64_t row_bytes, expert_stride, conv_off; float conv_scale; uint32_t pad; };
struct ConvRbParams { uint32_t n_visits, L, conv_stride, hist_stride, hidx[3], pad; };
struct KvCompParams { uint32_t pos, slot_mod, kv_stride, n_keep, head_u2, pad, path[16]; };
struct MoecParams { uint32_t L, is_tree, anc[16]; };

struct MixbParams { uint32_t nblk, nq, raw; int32_t write_slot; uint32_t has_norm, idx[11]; uint64_t norm_off[4]; uint32_t rinv_base, B; };
struct NormsbParams { uint64_t norm_off[4]; uint32_t row[4]; uint32_t tstride, pad; };
struct CtrlbParams { uint32_t nslot, pad; uint64_t down_off[4], gain_off[4], forget_off[4], norm_off[4]; uint32_t xrow[4], mrow[4], orow[4], xinv[4], minv[4]; uint32_t xts, mts, ots, pad2; };
struct PfCtrlParams { uint32_t nslot, xts, mts, ots; uint32_t xrow[4], mrow[4], orow[4], xinv[4], minv[4]; uint64_t norm_off[4]; };
struct MvsbParams { uint32_t nseg, cols, total_rows, ep; uint64_t row_bytes, ep_conv_off; float ep_scale; uint32_t L; uint32_t xts[3]; uint32_t yts; uint32_t is_tree, pad, anc[16]; Seg seg[8]; };
struct QkvbParams { uint32_t pos, is_global, ring, L; float conv_scale; uint32_t kv_stride; uint64_t qclip_off, relclip_off, relbias_off, kconv_off, vconv_off; uint32_t is_tree, pad, depth[16], anc[16]; };
struct AttbParams { uint32_t pos, slot_mod, c0, chunk, nchunks, is_global, L, kv_stride, is_tree, pad, depth[16], mask[16]; };
struct PsegParams { uint32_t ntok, cols; uint64_t row_bytes; uint32_t xts[3], yts, nseg, ep; Seg seg[8]; };
struct PmoeParams { uint32_t ff, xts; uint64_t row_bytes, expert_stride; uint32_t cap, use_map; };
struct PconvParams { uint32_t L, C, xts, boundary; float scale; uint32_t pad; uint64_t conv_off; };
struct QkvpParams { uint32_t pos, is_global, ring, L; float conv_scale; uint32_t kv_stride; uint64_t qclip_off, relclip_off, relbias_off, kconv_off, vconv_off; };
struct AttpParams { uint32_t pos, L, slot_mod, is_global, kv_stride, pad; };
struct Cp1Params { uint64_t conv_off; float scale; uint32_t add_resid, pad; };
struct CpbParams { uint64_t conv_off; float scale; uint32_t add_resid, L, is_tree, xts, pad, anc[16]; };
struct LoraASeg { uint32_t r_off, r_pad4, in_idx, mid_off; uint64_t a_off; };
struct LoraAParams { uint32_t nseg, cols, nst, total_r, L, xts[3], mts, pad; LoraASeg seg[8]; };
struct LoraBSeg { uint32_t t32_0, n_t32, rows, r_off, r_blks, out_off; uint64_t b_off; };
struct LoraBParams { uint32_t nseg, total_t32, L, mts, yts; float scale; uint32_t add_mode, pad; LoraBSeg seg[8]; };
struct LoraMoeParams {
    uint32_t cols, nst, r_g, r_u, r_g_blks, r_u_blks, rows, L, xts, use_ids;
    float scale; uint32_t pad;
    uint64_t a_g_stride, a_u_stride, b_g_stride, b_u_stride;
    uint64_t a_g_off, a_u_off, b_g_off, b_u_off;
    uint64_t conv_off; float conv_scale; uint32_t pad2;
};
static_assert(sizeof(MvsbParams) == 128 + 8 * 24, "MvsbParams layout");
static_assert(sizeof(CpbParams) == 96, "CpbParams layout");
static_assert(sizeof(LoraAParams) == 40 + 8 * 24, "LoraAParams layout");
static_assert(sizeof(LoraBParams) == 32 + 8 * 32, "LoraBParams layout");
static_assert(sizeof(LoraMoeParams) == 128, "LoraMoeParams layout");

enum LoraProj {
    LP_Q = 0, LP_K = 1, LP_V = 2, LP_REL = 3, LP_GATE = 4, LP_SINK = 5,
    LP_K_CONV = 6, LP_V_CONV = 7, LP_OUT = 8, LP_COUNT = 9
};
struct LoraDenseEntry {
    uint32_t rank = 0, r_pad4 = 0, r_blks = 0, rows = 0, cols = 0;
    uint64_t a_off = 0, b_off = 0;
};
struct LoraMoeEntry {
    uint32_t rank = 0, r_pad4 = 0, r_blks = 0;
    uint64_t a_off = 0, b_off = 0, a_stride = 0, b_stride = 0;
};
struct LoraLayer {
    LoraDenseEntry d[LP_COUNT];
    bool has_attn_in = false;
    LoraMoeEntry gate, up, down;
};

// proj buffer layout (floats), shared with qkv_post / attn_decode
constexpr uint32_t P_Q = 0, P_REL = 3072, P_GATE = 3456, P_SINK = 6528, P_K = 6552, P_V = 7576, P_DK = 8600, P_DV = 8632, P_END = 8664;

struct Visit { int layer, pass; };

// DSpark drafter: taps (residual entering these visits, plus the final normed hidden state),
// sliding-layer K/V and f_rnn rings, block size.
constexpr int DTAP0 = 4, DTAP1 = 22, DTAP2 = 40;    // visit indices whose *output* is tapped (= input of 5, 23, 41)
constexpr uint32_t DRING = 2048, DBLOCK = 8, DPARTS = (VOCAB_REAL + 63) / 64;
struct DLayer { T attn_norm, q, k, v, out, k_ctx, v_ctx, q_norm, k_norm, k_ctx_norm, ctx_mix, ctx_norm, ffn_norm, gate, up, down; };
struct D2Layer {
    T attn_norm, attn_conv_base, attn_conv_proj, q, k, v, q_norm, k_norm, out;
    T ffn_norm, ffn_conv_base, ffn_conv_proj, gate, up, down;
};

}  // namespace

// Persistent 4-thread F_NOCACHE pread pool for zero-bloat direct-to-Shared-MTLBuffer expert streaming.
struct SsdPool {
    struct Piece { int fd; uint8_t *dst; uint64_t off; size_t len; };
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::vector<Piece> pieces;
    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> remaining{0};
    std::atomic<size_t> active_workers{0};
    std::atomic<bool> failed{false};
    std::atomic<uint64_t> done_val{0};
    bool stop = false;
    bool busy = false;
    uint64_t gen = 0;
    id<MTLSharedEvent> signal_ev = nil;
    uint64_t signal_val = 0;
    std::atomic<uint32_t> *spin_rel = nullptr;
    id<MTLSharedEvent> wait_gpu_ev = nil;
    uint64_t wait_gpu_val = 0;
    std::atomic<bool> gpu_ready{true};
    double batch_t0 = 0.0;
    double total_io_s = 0.0;
    uint64_t total_batches = 0;

    static double mono_s() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }

    explicit SsdPool(int nthreads = 4) {
        workers.reserve((size_t)nthreads);
        for (int t = 0; t < nthreads; t++) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }
    ~SsdPool() {
        wait_idle();
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto &w : workers) if (w.joinable()) w.join();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !busy; });
    }
    void wait_val(uint64_t v) {
        if (v == 0 || done_val.load(std::memory_order_acquire) >= v) return;
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !busy || done_val.load(std::memory_order_acquire) >= v; });
    }
    void submit(std::vector<Piece> &&job, id<MTLSharedEvent> sig_ev, uint64_t sig_val,
                id<MTLSharedEvent> wgpu_ev, uint64_t wgpu_val, std::atomic<uint32_t> *spin_ptr = nullptr) {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !busy; });
        pieces = std::move(job);
        next_idx.store(0, std::memory_order_relaxed);
        remaining.store(pieces.size(), std::memory_order_relaxed);
        active_workers.store(workers.size(), std::memory_order_relaxed);
        failed.store(false, std::memory_order_relaxed);
        signal_ev = sig_ev;
        signal_val = sig_val;
        spin_rel = spin_ptr;
        wait_gpu_ev = wgpu_ev;
        wait_gpu_val = wgpu_val;
        gpu_ready.store(!(wgpu_ev && wgpu_val > 0 && wgpu_ev.signaledValue < wgpu_val), std::memory_order_release);
        busy = true;
        batch_t0 = mono_s();
        total_batches++;
        gen++;
        lk.unlock();
        cv_work.notify_all();
    }
    void worker_loop() {
        uint64_t seen_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || (busy && gen != seen_gen); });
                if (stop) return;
                seen_gen = gen;
            }
            if (!gpu_ready.load(std::memory_order_acquire)) {
                while (wait_gpu_ev && wait_gpu_ev.signaledValue < wait_gpu_val) usleep(50);
                gpu_ready.store(true, std::memory_order_release);
            }
            const size_t n = pieces.size();
            for (;;) {
                size_t k = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (k >= n) break;
                const Piece &p = pieces[k];
                uint8_t *dst = p.dst;
                uint64_t off = p.off;
                size_t rem = p.len;
                while (rem > 0) {
                    ssize_t r = pread(p.fd, dst, rem, (off_t)off);
                    if (r <= 0) { failed.store(true, std::memory_order_relaxed); break; }
                    dst += r; off += (uint64_t)r; rem -= (size_t)r;
                }
                if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    if (signal_ev && signal_val > 0) signal_ev.signaledValue = signal_val;
                    if (spin_rel && signal_val > 0) spin_rel->store((uint32_t)signal_val, std::memory_order_release);
                    done_val.store(signal_val, std::memory_order_release);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        total_io_s += mono_s() - batch_t0;
                    }
                    cv_done.notify_all();
                }
            }
            if (active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    busy = false;
                }
                cv_done.notify_all();
            }
        }
    }
};

// O(1) scan-resistant Adaptive Replacement Cache (ARC: T1/T2 + ghost lists B1/B2) per expert cache pool.
struct ArcPool {
    struct DList { int32_t head = -1, tail = -1; uint32_t count = 0; };
    uint32_t cap = 0, target_t1 = 0;
    std::vector<uint8_t> s_list, s_scan, g_list;
    std::vector<uint16_t> s_key, g_key;
    std::vector<int32_t> s_prev, s_next, g_prev, g_next;
    std::vector<uint32_t> free_slots, free_ghosts;
    int32_t ghost_of[N_LAYERS * 128];
    DList t1, t2, b1, b2;

    void init(uint32_t slots) {
        cap = slots; target_t1 = 0;
        t1 = t2 = b1 = b2 = DList{};
        s_list.assign(slots, 0); s_scan.assign(slots, 0); s_key.assign(slots, 0xFFFFu);
        s_prev.assign(slots, -1); s_next.assign(slots, -1);
        g_list.assign(slots, 0); g_key.assign(slots, 0xFFFFu);
        g_prev.assign(slots, -1); g_next.assign(slots, -1);
        free_slots.resize(slots);
        free_ghosts.resize(slots);
        for (uint32_t i = 0; i < slots; i++) { free_slots[i] = slots - 1u - i; free_ghosts[i] = slots - 1u - i; }
        for (int i = 0; i < N_LAYERS * 128; i++) ghost_of[i] = -1;
    }
    static void unlink(DList &L, std::vector<int32_t> &pr, std::vector<int32_t> &nx, int32_t n) {
        int32_t p = pr[n], q = nx[n];
        if (p >= 0) nx[p] = q; else L.head = q;
        if (q >= 0) pr[q] = p; else L.tail = p;
        pr[n] = nx[n] = -1;
        L.count--;
    }
    static void append(DList &L, std::vector<int32_t> &pr, std::vector<int32_t> &nx, int32_t n) {
        pr[n] = L.tail; nx[n] = -1;
        if (L.tail >= 0) nx[L.tail] = n; else L.head = n;
        L.tail = n;
        L.count++;
    }
    static void prepend(DList &L, std::vector<int32_t> &pr, std::vector<int32_t> &nx, int32_t n) {
        pr[n] = -1; nx[n] = L.head;
        if (L.head >= 0) pr[L.head] = n; else L.tail = n;
        L.head = n;
        L.count++;
    }
    void drop_ghost(int32_t g) {
        uint8_t wl = g_list[g];
        if (wl == 1) unlink(b1, g_prev, g_next, g);
        else if (wl == 2) unlink(b2, g_prev, g_next, g);
        if (g_key[g] < N_LAYERS * 128) ghost_of[g_key[g]] = -1;
        g_list[g] = 0; g_key[g] = 0xFFFFu;
        free_ghosts.push_back((uint32_t)g);
    }
    void add_ghost(uint16_t key, uint8_t wl) {
        if (cap == 0 || key >= N_LAYERS * 128) return;
        if (ghost_of[key] >= 0) drop_ghost(ghost_of[key]);
        if (free_ghosts.empty()) {
            DList &victim_list = (wl == 1) ? (b1.count ? b1 : b2) : (b2.count ? b2 : b1);
            if (victim_list.head >= 0) drop_ghost(victim_list.head);
        }
        if (free_ghosts.empty()) return;
        uint32_t g = free_ghosts.back(); free_ghosts.pop_back();
        g_list[g] = wl; g_key[g] = key; ghost_of[key] = (int32_t)g;
        append(wl == 1 ? b1 : b2, g_prev, g_next, (int32_t)g);
    }
    void touch(uint32_t slot, bool is_scan) {
        if (is_scan || slot >= cap) return;
        uint8_t cur = s_list[slot];
        if (cur == 1) unlink(t1, s_prev, s_next, (int32_t)slot);
        else if (cur == 2) unlink(t2, s_prev, s_next, (int32_t)slot);
        else return;
        s_list[slot] = 2; s_scan[slot] = 0;
        append(t2, s_prev, s_next, (int32_t)slot);
    }
    void remove_slot(uint32_t slot, bool record_ghost) {
        uint8_t cur = s_list[slot];
        uint16_t k = s_key[slot];
        uint8_t sc = s_scan[slot];
        if (cur == 1) unlink(t1, s_prev, s_next, (int32_t)slot);
        else if (cur == 2) unlink(t2, s_prev, s_next, (int32_t)slot);
        if (record_ghost && !sc && k < N_LAYERS * 128 && (cur == 1 || cur == 2)) add_ghost(k, cur);
        s_list[slot] = 0; s_scan[slot] = 0; s_key[slot] = 0xFFFFu;
    }
    void insert_slot(uint32_t slot, uint16_t key, bool to_t2, bool is_scan) {
        s_key[slot] = key;
        s_scan[slot] = is_scan ? 1u : 0u;
        if (to_t2) {
            s_list[slot] = 2;
            append(t2, s_prev, s_next, (int32_t)slot);
        } else {
            s_list[slot] = 1;
            if (is_scan) prepend(t1, s_prev, s_next, (int32_t)slot);
            else append(t1, s_prev, s_next, (int32_t)slot);
        }
    }
};

// Save which experts replies used, so the next start can load them first. INKP0001 files may hold counts from random
// benchmark tokens, so they are ignored.
struct ExpertProfileFile { char magic[8]; uint64_t hash; uint64_t counts[N_LAYERS][128]; };
static const char EXPERT_PROFILE_MAGIC[] = "INKP0002";
constexpr uint64_t PROFILE_MIN_USES = 20000;         // about 100 tokens
constexpr uint64_t PROFILE_SAVE_EVERY = 200000;      // about 1,000 tokens
constexpr double PROFILE_MAX_USES = 4e6;             // older replies fade once there are about 20,000 tokens

struct ink_model {
    gguf_file f;
    uint64_t model_hash = 0;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> weights;
    id<MTLLibrary> lib = nil;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pso;
    // Metal 4 native command encoding (macOS 26+): zero hazard-tracking overhead, reusable allocators, residency sets.
    bool has_mtl4 = false;
    bool has_neural_accel = false;     // Apple10+ (M5+): dedicated in-GPU Neural Accelerators for matmul2d
    bool router_bf16 = false;          // routers were halved in place by halve_routers
    bool tq15_interleaved = false;     // sidecar expert_fmt 2: compile the TQ1_5 kernels for interleaved rows
    bool neo_tq15 = false;             // Apple A18 Pro with >= 30 KiB TG mem (INK_NEO_TQ15 compiled in)
    id q4 = nil, alloc4[2] = {nil, nil}, cb4[2] = {nil, nil}, at4 = nil, m_res4 = nil;
    dispatch_semaphore_t sem4 = nil;
    Layer L[N_LAYERS];
    uint32_t n_experts[N_LAYERS] = {128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128};
    uint32_t top_k = TOP_K;
    bool is_pruned = false;
    bool is_dense_unrolled = false;
    uint32_t dense_ff = 0;
    bool dense_ffn_softcap = true;
    uint32_t loop_passes = LOOP_PASSES;
    id<MTLBuffer> router_bias_buf = nil; // [N_LAYERS][128] FP32 router bias padded with -INFINITY for e >= n_experts[i]
    T embd, embd_norm, out_res_query, out_norm, lm_head;
    std::vector<Visit> schedule;
    // SSD streaming (active when INK_RAM_MB or INK_CACHE_MB triggers selective pinning)
    bool streaming = false;
    bool has_sidecar = false;
    // Kernel-order repacked weights: dense (from INKX0002 mmap or on-the-fly in RAM) and MoE (from INKX0002 mmap)
    bool has_repack_dense = false;
    bool has_repack_moe = false;
    bool dense_in_ram = false;
    uint64_t dense_hash = 0;           // of every repacked dense weight, for cached ANE graphs; 0 = not computed yet
    uint32_t repack_dense_fmt = 0;     // 0 = Q8, 1 = Q6, 2 = Q4_1, 3 = Q3_1, 4 = T3
    int repack_fd = -1;
    dispatch_group_t read_ahead = nullptr;
    dispatch_group_t shortlist_build = nullptr;
    id<MTLBuffer> pending_shortlist = nil;
    void *repack_base = nullptr;
    size_t repack_size = 0;
    id<MTLBuffer> repack_buf = nil;
    id<MTLBuffer> dense_repack_buf = nil;
    id<MTLBuffer> pinned_moe_buf = nil;  // pinned MoE experts in streaming mode (separate from weights to stay <= maxBufferLength)
    std::vector<float> lm_q2_scale;     // per row, |w|^2 / |w2|^2: rounding to 2 bits shrinks a row by about 1.2, a few by 1.7
    id<MTLBuffer> lm_q2_buf = nil;      // optional 2-bit/blk32 lm_head shortlist screen (138 MiB, lazy-built for greedy)
    id<MTLBuffer> lm_head_buf = nil;    // optional clean mmap slice of lm_head only (compact mmap resident mode)
    void *lm_head_mmap = nullptr;
    size_t lm_head_mmap_len = 0;
    id<MTLBuffer> lm_buf() const { return lm_head_buf ? lm_head_buf : weights; }
    int embd_fd = -1;                   // cached-I/O fd for on-demand token_embd & lm_head candidate streaming
    int lm_nocache_fd = -1;             // F_NOCACHE fd for chunked full lm_head streaming (eval / stochastic)
    bool stream_embd = false;           // true: token_embd omitted from weights and staged per pass
    bool stream_lm_head = false;        // true: lm_head omitted from weights; shortlist evals candidates via pread
    uint64_t embd_file_off = 0, embd_row_bytes = 0, pinned_moe_bytes = 0;
    uint64_t lm_head_file_off = 0, lm_head_row_bytes = 0;
    id<MTLIOFileHandle> io_file = nil;
    id<MTLIOCommandQueue> io_queue = nil;
    int io_fd = -1;                     // F_NOCACHE fd for SsdPool 4-thread pread streaming
    SsdPool *ssd_pool = nullptr;
    id<MTLComputePipelineState> spin_pso = nil; // 1-thread GPU keep-awake spin kernel (prevents DVFS clock drops on SSD wait)
    id<MTLBuffer> spin_buf = nil;       // Shared 256B release counter + diagnostics for spin_pso
    ArcPool arc[2];
    int cache_policy = 2;               // 0 = lru, 1 = lfu, 2 = arc (default)
    id<MTLBuffer> cache_buf = nil;
    // The single-pool cache lives in our own mapping, so it can shrink to a prefix and give the rest back to the system.
    uint8_t *cache_map = nullptr;
    size_t cache_map_len = 0;
    uint32_t cache_slots_full = 0;
    id<MTLBuffer> cache_buf_lg = nil;   // optional 2nd pool for larger experts (e.g. IQ4_NL vs Q2_0) to avoid 35% slot waste
    id<MTLBuffer> gpu_slot_of = nil;    // [N_LAYERS][128] int32 GPU mirror of local pool slot for zero-sync speculative streaming
    id<MTLSharedEvent> io_ev = nil;
    id<MTLSharedEvent> gpu_ev = nil;
    uint64_t io_ev_val = 0, gpu_ev_val = 0;
    uint64_t dn_off = 0, slot_stride = 0, resident_bytes = 0, cache_bytes_total = 0;
    uint32_t cache_slots = 0, n_pinned_layers = N_LAYERS;
    bool dual_cache = false;
    uint8_t layer_pool[N_LAYERS] = {0};
    uint64_t pool_stride[2] = {0, 0};
    uint32_t pool_base[2] = {0, 0}, pool_slots[2] = {0, 0};
    id<MTLBuffer> cache_buf_for(int layer) const { return (dual_cache && layer_pool[layer]) ? cache_buf_lg : cache_buf; }
    uint64_t cache_stride_for(int layer) const { return dual_cache ? pool_stride[layer_pool[layer]] : slot_stride; }
    uint64_t sidecar_layer_off[N_LAYERS] = {0}, sidecar_stride[N_LAYERS] = {0}, sidecar_blob[N_LAYERS] = {0};
    struct CacheSlot { int16_t layer; int16_t exp; uint64_t lru; uint64_t pin_gen; uint64_t gpu_done;
                       bool loading, early; };  // loading: an early read is still filling the slot
    int32_t slot_of[N_LAYERS][128];
    uint16_t exp_freq[N_LAYERS][128];
    uint64_t exp_total[N_LAYERS][128] = {{0}};
    uint64_t profile_decode_ops = 0, profile_saved_ops = 0;
    std::string profile_path;
    std::vector<CacheSlot> cache;
    uint64_t lru_clock = 0, pin_gen = 0, freq_ops = 0;
    uint64_t stat_hits = 0, stat_misses = 0, stat_io_bytes = 0, stat_early = 0, stat_early_used = 0;
    ExpertPredictor *predictor = nullptr;
    EarlyReader *early = nullptr;
    // Which experts the next reply will probably use, from what prompts routed to and what earlier replies used.
    bool keep_hot = false;
    id<MTLBuffer> heat_buf = nil;       // [N_LAYERS][128] uint32 tokens routed by the current prefill pass
    std::vector<float> heat;            // the same over earlier passes, halving every 2,048 tokens
    std::vector<double> reply_prior;    // decode counts loaded from the profile
    std::vector<float> reply_value;     // [N_LAYERS * 128] estimate, refreshed by update_reply_value
};

struct AneWSeg { uint64_t w_off; uint32_t row0; uint32_t rows; };
struct AneQuantWP {
    AneWSeg seg[8];
    uint32_t nseg;
    uint32_t cols;
    uint32_t w_stride_h;
    uint32_t s_stride_h;
    uint32_t total_rows;
    uint32_t pad1;
};
struct AneQuantXP { uint32_t L; uint32_t N; uint32_t K; uint32_t x_ts; uint32_t x_stride_h; uint32_t pad; };
struct AneScatterP { uint32_t M; uint32_t L; uint32_t y_stride_h; uint32_t y_ts; uint32_t mode; uint32_t pad; };
struct AneKvExpP { uint32_t row_off; uint32_t stride_h; uint32_t kv_stride; uint32_t pos; uint32_t ring; uint32_t is_global; };
struct AneMoePackWP { uint32_t eid; uint32_t use_map; uint32_t w_stride_b; uint32_t s_stride_h; uint64_t expert_stride; };
struct AneMoeXP { uint32_t eid; uint32_t s0; uint32_t cnt; uint32_t N; uint32_t B; uint32_t x_ts; uint32_t stride_h; uint32_t pad; };
struct AneDenseCtx;
struct AneMoeCtx;
struct AneStaticDenseCtx;
struct AneStaticMoeCtx;
struct AneDenseFFNCtx;
struct AneFusedDensePrefillCtx;

struct TailSkipPHost {
    uint32_t L;
    uint32_t layer;
    uint32_t min_rank;
    uint32_t cold_only;
    uint32_t renorm;
    uint32_t max_miss;
    float thr8;
    float hit_bias;
};

struct TailSkipCfg {
    bool enabled = false;
    uint32_t min_rank = 5;   // 0-based (rank=6 -> 5)
    uint32_t cold_only = 1;
    uint32_t renorm = 1;
    uint32_t max_miss = 0;
    uint32_t v_lo = 0, v_hi = N_VISITS - 1;
    float thr = 0.08f;
    float hit_bias = 0.0f;
};

static const TailSkipCfg &get_tail_skip_cfg() {
    static const TailSkipCfg cfg = []() {
        TailSkipCfg c;
        const char *env = getenv("INK_TAIL_SKIP");
        if (!env || !*env || !strcmp(env, "0") || !strcmp(env, "off") || !strcmp(env, "none")) return c;
        c.enabled = true;
        if (!strcmp(env, "cold")) {
            c.cold_only = 1; c.thr = 0.08f; c.min_rank = 5; c.renorm = 1; c.v_lo = 0; c.v_hi = N_VISITS - 1;
        } else if (!strcmp(env, "cold-agg") || !strcmp(env, "cold2")) {
            c.cold_only = 1; c.thr = 0.12f; c.min_rank = 4; c.renorm = 1; c.v_lo = 0; c.v_hi = N_VISITS - 1;
        } else if (!strcmp(env, "turbo")) {
            c.cold_only = 0; c.thr = 0.08f; c.min_rank = 6; c.renorm = 0; c.v_lo = 30; c.v_hi = 41;
        } else if (!strcmp(env, "turbo-max")) {
            c.cold_only = 0; c.thr = 0.08f; c.min_rank = 5; c.renorm = 1; c.v_lo = 0; c.v_hi = N_VISITS - 1;
        } else {
            // Custom key=value comma list: thr=0.08,rank=6,cold=1,renorm=1,visits=all|30-41,max_miss=2,bias=0.05
            std::string s(env);
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
                size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                    if (k == "thr") c.thr = std::max(0.0f, std::min(1.0f, (float)atof(v.c_str())));
                    else if (k == "rank") c.min_rank = (uint32_t)std::max(1, std::min(7, atoi(v.c_str()) - 1));
                    else if (k == "cold") c.cold_only = atoi(v.c_str()) ? 1u : 0u;
                    else if (k == "renorm") c.renorm = atoi(v.c_str()) ? 1u : 0u;
                    else if (k == "max_miss") c.max_miss = (uint32_t)std::max(0, std::min(16, atoi(v.c_str())));
                    else if (k == "bias") c.hit_bias = std::max(0.0f, (float)atof(v.c_str()));
                    else if (k == "visits") {
                        if (v == "all") { c.v_lo = 0; c.v_hi = N_VISITS - 1; }
                        else {
                            size_t dash = v.find('-');
                            if (dash != std::string::npos) {
                                c.v_lo = (uint32_t)std::max(0, atoi(v.substr(0, dash).c_str()));
                                c.v_hi = (uint32_t)std::min(N_VISITS - 1, atoi(v.substr(dash + 1).c_str()));
                            }
                        }
                    }
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        return c;
    }();
    return cfg;
}

struct ink_session {
#ifdef INK_HEAD_PROBE
    id<MTLBuffer> head_probe;
    bool capture_heads = false;
    int probe_visit = -1, probe_head = 0;
    float probe_scale = 1;
#endif
    ink_model *m;
    int max_ctx, pos, kv_fmt;
    uint32_t kv_cap = 0;                       // current allocated slot stride for global K/V visits
    uint32_t b_att_ch = 0, b_att_L = 0;        // current allocated (chunks, batch-L) capacity in s->b_att
    uint64_t prefix_epoch = 1;                 // incremented on reset/load to guard in-session checkpoints
    std::vector<int32_t> tok_hist;             // committed token IDs [0..pos)
    double gpu_seconds;
    id<MTLBuffer> hb[4];                       // rotating residual-stream buffers
    id<MTLBuffer> slots, mixed, msgs, xin, low, proj, qn, rel, o, resid, y, router, act, logits;
    id<MTLBuffer> rinv;
    // batched forward (up to MAXB tokens): per-token rows, conv history per visit for rollback
    id<MTLBuffer> b_tokens, b_hb[4], b_slots, b_mixed, b_msgs, b_xin, b_low, b_proj, b_qn, b_rel, b_o, b_resid, b_y;
    id<MTLBuffer> b_router, b_ids, b_wts, b_counts, b_lists, b_active, b_act, b_z, b_logits, b_rinv, b_att;
    id<MTLBuffer> b_xh = nil, b_xs = nil;      // batched dense half activations [3][16][3072] + 32-group sums [3][96][16]
    id<MTLBuffer> embd_tmp = nil, embd_seq = nil; // on-demand streamed token_embd staging + [0..cap-1] indices
    uint32_t embd_tmp_cap = 0;
    id<MTLBuffer> spec_grids = nil, spec_miss = nil, spec_hits = nil; // zero-sync speculative streaming scratch
    id<MTLBuffer> spec_hit_active = nil, spec_miss_active = nil;      // hit-overlap active expert lists [129]
    id<MTLBuffer> lm_part, argmax_tok;         // GPU-side argmax partials & output tokens [MAXB]
    id<MTLBuffer> lm_cand_buf = nil, lm_x_shared = nil; // Shared shortlist candidates + hidden rows for streamed lm_head
    std::vector<uint8_t> lm_row_scratch;       // host scratch for streamed lm_head candidate rows
    float screen_window = 0.f;                 // > 0: ink_logits need only be exact this close to the best token
    bool greedy_only = false;                  // skip softcap + logit writes inside ink_generate
    id<MTLBuffer> hist_buf;                    // contiguous Private [N_VISITS][HIST_VISIT_FLOATS]
    // prefill scratch: allocated transiently in ink_prefill (sized to min(n, PB)) and released after
    id<MTLBuffer> p_tokens, p_hb[4], p_slots, p_mixed, p_msgs, p_xin, p_low, p_proj, p_qn, p_rel, p_o, p_a, p_resid, p_y;
    id<MTLBuffer> p_router, p_ids, p_wts, p_counts, p_lists, p_tiles, p_args, p_act, p_z, p_m, p_rinv, p_logits, p_qh, p_dfeat;
    size_t p_cap = 0;
    AneDenseCtx *ane = nullptr;                // transient ANE dense prefill context (released after ink_prefill)
    AneMoeCtx *ane_moe = nullptr;              // transient ANE hybrid MoE prefill context (released after ink_prefill)
    AneStaticDenseCtx *ane_sdense = nullptr;   // static compiled W4A16 1x1 conv ANE dense prefill context
    AneStaticDenseCtx *ane_sdense_dec = nullptr; // static compiled W8/W4 ANE dense decode/verify context (N=8)
    AneStaticMoeCtx *ane_smoe = nullptr;       // static compiled 2-bit LUT multi-procedure ANE MoE prefill context
    AneDenseFFNCtx *ane_dffn = nullptr;        // static compiled W4/W8 dense unrolled SwiGLU FFN ANE prefill context
    AneDenseFFNCtx *ane_dffn_dec = nullptr;    // static compiled W4/W8 dense unrolled SwiGLU FFN ANE verify/decode context (N=8)
    AneFusedDensePrefillCtx *ane_fused = nullptr; // Path A 8x6-visit fully fused ANE prefill context (N=512)
    int last_L = 0, last_pos = 0;
    bool last_is_tree = false, last_sampled_gpu = false;
    int pending_rb_keep = 0, pending_rb_L = 0; // deferred GPU-side conv rollback
    uint32_t pending_rb_hidx[3] = {0, 0, 0};
    bool pending_kv_compact = false;
    uint32_t pending_kv_pos = 0, pending_kv_keep = 0, pending_kv_path[16] = {0};
    bool pending_d_inject = false;
    uint32_t pending_d_pos = 0, pending_d_keep = 0, pending_d_path[16] = {0};
    bool needs_conv_zero = true;               // deferred GPU-side conv_buf zeroing
    // DSpark drafter (when attached): taps and context of the latest pass, draft caches, block buffers
    ink_drafter *dr = nullptr;
    uint32_t d_slots = 0;
    id<MTLBuffer> d_feat, d_ctx, d_kvp, d_K, d_V, d_frnn;
    id<MTLBuffer> d_h, d_a, d_qkv, d_q, d_o, d_y, d_gu, d_act, d_hid, d_base, d_jconst, d_st, d_lat, d_lg, d_part, d_tok, d_conf;
    id<MTLBuffer> d_tpart, d_topk, d_tnodes, d_front;
    id<MTLBuffer> d_cand_meta, d_cand_raw, d_cand_rows, d_cand_base; // DSpark / DFlash 2 shortlist scratch (224 KB)
    id<MTLBuffer> d_d2_dyn, d_d2_live_K, d_d2_live_V, d_d2_gate, d_d2_cids, d_d2_cval; // DFlash 2 scratch (~110 KB)
    id<MTLBuffer> d_xh = nil; // [3][16][9216] half scratch for register-direct drafter matmul2d (864 KB)
    id<MTLBuffer> d_xs = nil; // [3][288][8] float per-32-group input sums for factored Q4 drafter matmul (27 KB)
    id<MTLBuffer> tap_out = nil; // transient Shared [n][4*H] float buffer for ink_extract_taps
    id<MTLBuffer> att_scratch;                 // split-K partials [24][chunks][132]
    id<MTLBuffer> debug;                       // INK_DEBUG=1: residual stream after each visit [48][H]
    id<MTLBuffer> conv_buf;                    // contiguous Private [N_VISITS][CONV_VISIT_FLOATS]
    int ane_failures = 0;                      // prefills replayed on the GPU; the ANE is left alone after three
    bool ane_skip = false;                     // prefill on the GPU only
    id<MTLBuffer> param4 = nil;                // Metal 4 Shared bump buffer for per-dispatch small params
    id s_res4 = nil;                           // Metal 4 MTLResidencySet for session buffers
    std::vector<id<MTLBuffer>> K, V;           // per visit
    std::vector<id<MTLBuffer>> K_bbox;         // global-visit per-64-key half4 [min,max] bboxes (when kv_sparse_k > 0)
    std::vector<uint32_t> kv_bbox_valid;       // watermark of valid 64-key bboxes per visit
    id<MTLBuffer> att_sel = nil;               // selected block IDs [MAXB][8][ATT_BBOX_MAX_SEL]
    uint32_t kv_sparse_k = 0;                  // top-K interior 64-key global KV blocks (0 = exact dense)
    // Dynamic Q8 t32 LoRA adapter (optional, hot-swappable per session)
    const ink_lora *lora = nullptr;
    float lora_scale = 1.f;
    id<MTLBuffer> lora_mid = nil;              // [MAXB][8][128] float scratch (lazy)
    id<MTLBuffer> lora_gu = nil;               // [MAXB][8][2*FF] float scratch (lazy, MoE only)
    id<MTLBuffer> p_lora_mid = nil;            // transient prefill LoRA scratch
    id<MTLBuffer> p_lora_gu = nil;
    // GPU stochastic sampling & ratio-verify scratch (lazy-allocated on first temperature > 0 call)
    id<MTLBuffer> samp_law = nil, d_samp_law = nil, samp_part = nil;
    id<MTLBuffer> samp_hist_cnt = nil, samp_hist_mass = nil;
    id<MTLBuffer> samp_cand_d = nil, samp_cand_id = nil, samp_cand_cnt = nil;
    id<MTLBuffer> samp_out = nil;
    // profiling (INK_PROFILE=1): GPU seconds and dispatch counts per kernel, summed over tokens
    NSMutableArray<id<MTLCounterSampleBuffer>> *samples;
    NSMutableDictionary<NSString *, NSNumber *> *prof_time, *prof_count;
    double prof_total;
};

struct ink_drafter {
    ink_model *m;
    gguf_file f;
    bool is_dflash2 = false;
    id<MTLBuffer> w;
    id<MTLBuffer> rp_buf = nil; // optional repacked dense backbone (q8_step4 / q6_step4 / q4_step4)
    void *rp_mmap = nullptr;    // mmap backing for INKD0001 sidecar (if loaded from .inkx)
    size_t rp_mmap_len = 0;
    uint32_t rp_fmt = 0;        // 0 = Q8, 1 = Q6, 2 = Q4_1
    bool rp_tile32 = false;     // true = [r32][st][8] contiguous layout for d_rp_reg8
    id<MTLBuffer> w2_q4;       // markov_w2 quantized from BF16 to 16B-aligned Q4_0 at open (28.8 MB)
    id<MTLBuffer> w2_q8;       // optional Q8_0 fallback (INK_DSPARK_W2_Q8=1)
    id<MTLBuffer> joint_small; // contiguous 768 x 512 BF16 [state | w1[prev]] slice of joint_proj (0.78 MB)
    bool use_q8_w2 = false;
    DLayer L[3];
    T tok_norm, mask, out_norm, mix, mix_norm, joint_w, joint_b, w1, w2, w2_b;
    // DFlash 2 (5 sliding-window layers, two-tap dynamic conv, rank-256 top-16 candidate path selector)
    D2Layer L2[5];
    uint32_t d2_n_layers = 5;
    T d2_fc, d2_enc_norm, d2_sel_hid, d2_sel_prev, d2_sel_next;
    uint32_t d2_mask_tok = 200056;
    uint32_t d2_sel_type = 0;  // 0 = Q8_0, 1 = Q4_K, 2 = Q6_K
    bool d2_softcap_post = true;
    float d2_softcap = 30.f;
    float d2_rope_theta = 10000.f;
    struct AneDFlash2Ctx *ane_d2 = nullptr;
};

struct ink_lora {
    ink_model *m = nullptr;
    id<MTLBuffer> buf = nil;
    size_t total_bytes = 0;
    uint32_t max_rank = 0, n_dense = 0, n_moe = 0;
    bool has_moe_gu = false, has_moe_dn = false;
    LoraLayer L[N_LAYERS];
};

// ------------------------------------------------------------------ model open

static bool want(ink_model *m, T &dst, const char *name, uint32_t type, std::vector<uint64_t> ne, char *err, size_t errlen) {
    const gguf_tensor *t = gguf_find(&m->f, name);
    if (!t) { snprintf(err, errlen, "missing tensor %s", name); return false; }
    if (type != UINT32_MAX && t->type != type) {
        snprintf(err, errlen, "%s: type %s, expected %s", name, gguf_type_name(t->type), gguf_type_name(type));
        return false;
    }
    for (size_t d = 0; d < ne.size(); d++) {
        if (t->ne[d] != ne[d]) { snprintf(err, errlen, "%s: unexpected shape", name); return false; }
    }
    if (!gguf_row_bytes(t->type, t->ne[0])) { snprintf(err, errlen, "%s: unsupported type %s", name, gguf_type_name(t->type)); return false; }
    dst.t = t;
    dst.res_off = t->offset;
    return true;
}

static bool load_layout(ink_model *m, char *err, size_t errlen) {
    const gguf_kv *arch = gguf_find_kv(&m->f, "general.architecture");
    if (!arch || arch->type != 8 || arch->str_len != 13 || strncmp(arch->str, "inkling2_loop", 13)) {
        snprintf(err, errlen, "not an Inkling 2 loop GGUF");
        return false;
    }
    const uint32_t F32 = GGUF_TYPE_F32, Q8 = GGUF_TYPE_Q8_0, ANY = UINT32_MAX;
    char n[128];
#define W(dst, type, ...) (snprintf(n, sizeof n, __VA_ARGS__), want(m, dst, n, type, {}, err, errlen))
    if (!want(m, m->embd, "token_embd.weight", ANY, {H, 201024}, err, errlen)) return false;
    if (m->embd.t->type != GGUF_TYPE_Q8_0 && m->embd.t->type != GGUF_TYPE_Q4_K) {
        snprintf(err, errlen, "token_embd.weight is %s; expected Q8_0 or Q4_K", gguf_type_name(m->embd.t->type));
        return false;
    }
    if (!want(m, m->lm_head, "output.weight", ANY, {H, 201024}, err, errlen)) return false;
    if (m->lm_head.t->type != GGUF_TYPE_Q8_0 && m->lm_head.t->type != GGUF_TYPE_Q6_K) {
        snprintf(err, errlen, "output.weight is %s; expected Q8_0 or Q6_K", gguf_type_name(m->lm_head.t->type));
        return false;
    }
    if (!W(m->embd_norm, F32, "token_embd_norm.weight") || !W(m->out_res_query, F32, "output_res_query.weight") ||
        !W(m->out_norm, F32, "output_norm.weight")) return false;
    if (const gguf_kv *duv = gguf_find_kv(&m->f, "inkling2_loop.dense_unrolled")) {
        uint32_t dv = (duv->type == 4 || duv->type == 10) ? (uint32_t)duv->v.u : (uint32_t)duv->v.i;
        if (dv) m->is_dense_unrolled = true;
    }
    if (m->is_dense_unrolled) {
        m->dense_ff = 4608;
        if (const gguf_kv *ffv = gguf_find_kv(&m->f, "inkling2_loop.dense_ff")) {
            m->dense_ff = (ffv->type == 4 || ffv->type == 10) ? (uint32_t)ffv->v.u : (uint32_t)ffv->v.i;
        }
        if (m->dense_ff < 64u || (m->dense_ff % 64u) != 0u) {
            snprintf(err, errlen, "invalid inkling2_loop.dense_ff=%u", m->dense_ff);
            return false;
        }
        if (const gguf_kv *scv = gguf_find_kv(&m->f, "inkling2_loop.dense_ffn_softcap")) {
            uint32_t sv = (scv->type == 4 || scv->type == 10) ? (uint32_t)scv->v.u : (uint32_t)scv->v.i;
            m->dense_ffn_softcap = (sv != 0u);
        }
        if (const gguf_kv *lpv = gguf_find_kv(&m->f, "inkling2_loop.loop_passes")) {
            uint32_t lp = (lpv->type == 4 || lpv->type == 10) ? (uint32_t)lpv->v.u : (uint32_t)lpv->v.i;
            if (lp >= 1u && lp <= (uint32_t)LOOP_PASSES) m->loop_passes = lp;
        }
    }
    static const char *ctrl[4] = {"q", "k", "v", "ffn"};
    for (int i = 0; i < N_LAYERS; i++) {
        Layer &l = m->L[i];
        bool ok = true;
        if (i > 0) ok &= W(l.attn_res_query, F32, "blk.%d.attn_res_query.weight", i);
        if (is_global(i)) {
            ok &= W(l.q_inp_norm, F32, "blk.%d.attn_q_inp_norm.weight", i) && W(l.k_inp_norm, F32, "blk.%d.attn_k_inp_norm.weight", i) &&
                  W(l.v_inp_norm, F32, "blk.%d.attn_v_inp_norm.weight", i) &&
                  W(l.k_conv_proj, Q8, "blk.%d.attn_k_conv_proj.weight", i) && W(l.v_conv_proj, Q8, "blk.%d.attn_v_conv_proj.weight", i);
        } else {
            ok &= W(l.attn_norm, F32, "blk.%d.attn_norm.weight", i);
        }
        ok &= W(l.q, Q8, "blk.%d.attn_q.weight", i) && W(l.k, Q8, "blk.%d.attn_k.weight", i) && W(l.v, Q8, "blk.%d.attn_v.weight", i) &&
              W(l.rel, Q8, "blk.%d.attn_rel.weight", i) && W(l.gate, Q8, "blk.%d.attn_gate.weight", i) &&
              W(l.sink, Q8, "blk.%d.attn_sink_proj.weight", i) && W(l.k_conv, F32, "blk.%d.attn_k_conv.weight", i) &&
              W(l.v_conv, F32, "blk.%d.attn_v_conv.weight", i) && W(l.q_clip, F32, "blk.%d.attn_q_clip.weight", i) &&
              W(l.rel_clip, F32, "blk.%d.attn_rel_clip.weight", i) && W(l.rel_bias, F32, "blk.%d.attn_rel_bias.weight", i) &&
              W(l.out, Q8, "blk.%d.attn_output.weight", i) && W(l.attn_post_conv, F32, "blk.%d.attn_post_conv.weight", i) &&
              W(l.ffn_res_query, F32, "blk.%d.ffn_res_query.weight", i) && W(l.ffn_norm, F32, "blk.%d.ffn_norm.weight", i) &&
              W(l.ffn_post_conv, F32, "blk.%d.ffn_post_conv.weight", i);
        if (m->is_dense_unrolled) {
            const uint32_t nv = (i >= LOOP_START && i < LOOP_END) ? m->loop_passes : 1u;
            for (uint32_t p = 0; p < nv; p++) {
                ok &= W(l.dense_gate[p], Q8, "blk.%d.v%u.ffn_gate.weight", i, p) &&
                      W(l.dense_up[p], Q8, "blk.%d.v%u.ffn_up.weight", i, p) &&
                      W(l.dense_down[p], Q8, "blk.%d.v%u.ffn_down.weight", i, p);
                if (!ok) return false;
                if (l.dense_gate[p].cols() != H || l.dense_gate[p].rows() != m->dense_ff ||
                    l.dense_up[p].cols() != H || l.dense_up[p].rows() != m->dense_ff ||
                    l.dense_down[p].cols() != m->dense_ff || l.dense_down[p].rows() != H) {
                    snprintf(err, errlen, "blk.%d.v%u dense FFN shape mismatch (expected FF=%u)", i, p, m->dense_ff);
                    return false;
                }
            }
            m->n_experts[i] = 0;
        } else {
            ok &= W(l.router, F32, "blk.%d.ffn_gate_inp.weight", i) && W(l.router_bias, F32, "blk.%d.exp_probs_b.bias", i) &&
                  W(l.gate_up, ANY, "blk.%d.ffn_gate_up_exps.weight", i) && W(l.down, ANY, "blk.%d.ffn_down_exps.weight", i);
            if (!ok) return false;
            const bool gu_ok = l.gate_up.t->type == GGUF_TYPE_Q4_K || l.gate_up.t->type == GGUF_TYPE_IQ2_XXS || l.gate_up.t->type == GGUF_TYPE_TQ1_5;
            const bool dn_ok = l.down.t->type == GGUF_TYPE_Q5_0 || l.down.t->type == GGUF_TYPE_Q2_0 || l.down.t->type == GGUF_TYPE_IQ4_NL || l.down.t->type == GGUF_TYPE_TQ1_5;
            if (!gu_ok || !dn_ok) {
                snprintf(err, errlen, "blk.%d experts are %s/%s; supported: Q4_K|IQ2_XXS|TQ1_5 / Q5_0|Q2_0|IQ4_NL|TQ1_5", i,
                         gguf_type_name(l.gate_up.t->type), gguf_type_name(l.down.t->type));
                return false;
            }
            uint64_t ne_exp = l.gate_up.t->ne[2];
            if (ne_exp < 1 || ne_exp > 128 || l.down.t->ne[2] != ne_exp || l.router.rows() != ne_exp || l.router_bias.t->ne[0] != ne_exp) {
                snprintf(err, errlen, "blk.%d inconsistent expert count (%llu/%llu/%llu/%llu)", i,
                         ne_exp, l.down.t->ne[2], l.router.rows(), l.router_bias.t->ne[0]);
                return false;
            }
            m->n_experts[i] = (uint32_t)ne_exp;
            l.router_bias.rbias_layer = (int16_t)i;
            if (ne_exp != 128) m->is_pruned = true;
        }
        if (i >= LOOP_START && i < LOOP_END) {
            ok &= W(l.loop_msg_query, F32, "blk.%d.loop_msg_query.weight", i);
            for (int c = 0; c < 4; c++)
                ok &= W(l.ctrl_down[c], Q8, "blk.%d.loop_%s_ctrl_down.weight", i, ctrl[c]) &&
                      W(l.ctrl_gain[c], Q8, "blk.%d.loop_%s_ctrl_gain.weight", i, ctrl[c]) &&
                      W(l.ctrl_forget[c], Q8, "blk.%d.loop_%s_ctrl_forget.weight", i, ctrl[c]);
            if (!ok) return false;
        }
    }
#undef W
    m->top_k = TOP_K;
    if (!m->is_dense_unrolled) {
        if (const gguf_kv *tkv = gguf_find_kv(&m->f, "inkling2_loop.expert_used_count")) {
            uint32_t tk = (tkv->type == 4 || tkv->type == 10) ? (uint32_t)tkv->v.u : (uint32_t)tkv->v.i;
            if (tk >= 1u && tk <= (uint32_t)TOP_K) m->top_k = tk;
        }
        if (m->top_k != (uint32_t)TOP_K) m->is_pruned = true;
    }
    for (int i = 0; i < LOOP_START; i++) m->schedule.push_back({i, 0});
    for (uint32_t p = 0; p < m->loop_passes; p++)
        for (int i = LOOP_START; i < LOOP_END; i++) m->schedule.push_back({i, (int)p});
    for (int i = LOOP_END; i < N_LAYERS; i++) m->schedule.push_back({i, 0});
    return true;
}

static bool neo_hybrid_model(const ink_model *m);

// Prefill GEMM mode (docs/INKLING.md, "Prefill"):
//   0 = f32   (exact FP32 simdgroup_float8x8 + pf_attn2_f32; default on M1-M4 where matmul2d lowers to shader ALUs)
//   1 = exact (hi/lo-split half matmul2d + pf_attn2; default on Apple10/M5+ with dedicated GPU Neural Accelerators)
//   2 = fast  (plain half matmul2d + 64x64 pf_attn2_fast; default on A18 Pro Neo hybrid)
static int pf_mode(const ink_model *m) {
    const char *v = getenv("INK_PF");
    if (v && !strcmp(v, "fast")) return 2;
    if (v && !strcmp(v, "exact")) return 1;
    if (v && !strcmp(v, "f32")) return 0;
    if (m && m->has_neural_accel) return 1;
    if (m && (neo_hybrid_model(m) || m->is_dense_unrolled)) return 2;
    return 0;
}
static NSString *pf_gemm(const ink_model *m, NSString *name) {
    int mode = pf_mode(m);
    if (mode == 2) return [name stringByAppendingString:@"_fast"];
    if (mode == 0) return [name stringByAppendingString:@"_f32"];
    return name;
}

static int select_kv_fmt(bool prefer_q4 = false) {
    const char *v = getenv("INK_KV");
    if (v && !strcmp(v, "f32")) return KV_F32;
    if (v && !strcmp(v, "f16")) return KV_F16;
    if (v && !strcmp(v, "q8")) return KV_Q8;
    if (v && !strcmp(v, "q4")) return KV_Q4;
    return prefer_q4 ? KV_Q4 : KV_Q8;
}
static NSString *k_kv(NSString *base, int fmt) {
    if (fmt == KV_F32) return base;
    if ([base isEqualToString:@"qkv_post"]) return fmt == KV_F16 ? @"qkv_post_f16" : fmt == KV_Q8 ? @"qkv_post_q8" : @"qkv_post_q4";
    if ([base isEqualToString:@"attn_split"]) return fmt == KV_F16 ? @"attn_split_f16" : fmt == KV_Q8 ? @"attn_split_q8" : @"attn_split_q4";
    if ([base isEqualToString:@"attn_split_sparse"]) return fmt == KV_F16 ? @"attn_split_sparse_f16" : fmt == KV_Q8 ? @"attn_split_sparse_q8" : @"attn_split_sparse_q4";
    if ([base isEqualToString:@"kv_bbox_build"]) return fmt == KV_F16 ? @"kv_bbox_build_f16" : fmt == KV_Q8 ? @"kv_bbox_build_q8" : @"kv_bbox_build_q4";
    if ([base isEqualToString:@"qkv_post_b"]) return fmt == KV_F16 ? @"qkv_post_b_f16" : fmt == KV_Q8 ? @"qkv_post_b_q8" : @"qkv_post_b_q4";
    if ([base isEqualToString:@"attn_split_b"]) return fmt == KV_F16 ? @"attn_split_b_f16" : fmt == KV_Q8 ? @"attn_split_b_q8" : @"attn_split_b_q4";
    if ([base isEqualToString:@"attn_split_b_sparse"]) return fmt == KV_F16 ? @"attn_split_b_sparse_f16" : fmt == KV_Q8 ? @"attn_split_b_sparse_q8" : @"attn_split_b_sparse_q4";
    if ([base isEqualToString:@"pf_qkv_post"]) return fmt == KV_F16 ? @"pf_qkv_post_f16" : fmt == KV_Q8 ? @"pf_qkv_post_q8" : @"pf_qkv_post_q4";
    if ([base isEqualToString:@"pf_attn"]) return fmt == KV_F16 ? @"pf_attn_f16" : fmt == KV_Q8 ? @"pf_attn_q8" : @"pf_attn_q4";
    if ([base isEqualToString:@"pf_attn2_f32"]) return fmt == KV_F16 ? @"pf_attn2_f32_f16" : fmt == KV_Q8 ? @"pf_attn2_f32_q8" : @"pf_attn2_f32_q4";
    if ([base isEqualToString:@"pf_attn2"]) return fmt == KV_F16 ? @"pf_attn2_f16" : fmt == KV_Q8 ? @"pf_attn2_q8" : @"pf_attn2_q4";
    if ([base isEqualToString:@"pf_attn2_fast"]) return fmt == KV_F16 ? @"pf_attn2_fast_f16" : fmt == KV_Q8 ? @"pf_attn2_fast_q8" : @"pf_attn2_fast_q4";
    return [base stringByAppendingString:fmt == KV_F16 ? @"_f16" : fmt == KV_Q8 ? @"_q8" : @"_q4"];
}
static inline id<MTLCommandBuffer> new_cb(ink_model *m) {
    static const bool retained = getenv("INK_RETAINED_CB") != nullptr;
    return retained ? [m->queue commandBuffer] : [m->queue commandBufferWithUnretainedReferences];
}
static inline int cb_split_visits() {
    static const int k = getenv("INK_CB_SPLIT") ? atoi(getenv("INK_CB_SPLIT")) : 4;
    return k;
}

static NSString *k_embed(uint32_t type, bool batched) {
    if (type == GGUF_TYPE_Q4_K) return batched ? @"embed_norm_q4_K_b" : @"embed_norm_q4_K";
    return batched ? @"embed_norm_b" : @"embed_norm";
}
static NSString *k_gate_up(uint32_t type, bool rp = false) {
    if (rp) {
        if (type == GGUF_TYPE_TQ1_5) return @"moe_gate_up_tq15_rp";
        return type == GGUF_TYPE_IQ2_XXS ? @"moe_gate_up_iq2_xxs_rp" : @"moe_gate_up_q4_K_rp";
    }
    return type == GGUF_TYPE_IQ2_XXS ? @"moe_gate_up_iq2_xxs" : @"moe_gate_up_q4_K";
}
static NSString *k_gate_up_b(uint32_t type, bool rp = false) {
    if (rp) {
        if (type == GGUF_TYPE_TQ1_5) return @"moe_gate_up_tq15_b_rp";
        return type == GGUF_TYPE_IQ2_XXS ? @"moe_gate_up_iq2_xxs_b_rp" : @"moe_gate_up_q4_K_b_rp";
    }
    return type == GGUF_TYPE_IQ2_XXS ? @"moe_gate_up_iq2_xxs_b" : @"moe_gate_up_b";
}
static uint32_t k_gate_up_b_y(uint32_t type, bool rp, uint32_t ff) {
    return (rp && (type == GGUF_TYPE_IQ2_XXS || type == GGUF_TYPE_TQ1_5)) ? (ff / 64) : (ff / 8);
}
static uint32_t k_gate_up_b_t(uint32_t type, bool rp) {
    return (rp && (type == GGUF_TYPE_IQ2_XXS || type == GGUF_TYPE_TQ1_5)) ? 256u : 128u;
}
static NSString *k_gate_up_pf(const ink_model *m, uint32_t type, bool rp = false) {
    if (rp) {
        if (type == GGUF_TYPE_TQ1_5) return pf_gemm(m, @"pf_gate_up_tq15_rp");
        if (type == GGUF_TYPE_IQ2_XXS) {
            int mode = pf_mode(m);
            if (mode == 2) return @"pf_gate_up_iq2_xxs_rp_fast";
            if (mode == 1) return @"pf_gate_up_iq2_xxs_rp";
            return @"pf_gate_up_iq2_xxs_rp_f32";
        }
        return pf_gemm(m, @"pf_gate_up_q4_K_rp");
    }
    return pf_gemm(m, type == GGUF_TYPE_IQ2_XXS ? @"pf_gate_up_iq2_xxs" : @"pf_gate_up");
}
static NSString *k_down(uint32_t type, bool rp = false) {
    if (rp) {
        if (type == GGUF_TYPE_TQ1_5) return @"moe_down_tq15_rp";
        if (type == GGUF_TYPE_Q2_0) return @"moe_down_q2_0_rp";
        if (type == GGUF_TYPE_IQ4_NL) return @"moe_down_iq4_nl_rp";
        return @"moe_down_q5_0_rp";
    }
    if (type == GGUF_TYPE_Q2_0) return @"moe_down_q2_0";
    if (type == GGUF_TYPE_IQ4_NL) return @"moe_down_iq4_nl";
    return @"moe_down_q5_0";
}
static NSString *k_down_b(uint32_t type, bool rp = false) {
    if (rp) {
        if (type == GGUF_TYPE_TQ1_5) return @"moe_down_tq15_b_rp";
        if (type == GGUF_TYPE_Q2_0) return @"moe_down_q2_0_b_rp";
        if (type == GGUF_TYPE_IQ4_NL) return @"moe_down_iq4_nl_b_rp";
        return @"moe_down_q5_0_b_rp";
    }
    if (type == GGUF_TYPE_Q2_0) return @"moe_down_q2_0_b";
    if (type == GGUF_TYPE_IQ4_NL) return @"moe_down_iq4_nl_b";
    return @"moe_down_b";
}
static uint32_t k_down_b_y(uint32_t type, bool rp, uint32_t h) {
    return (rp && (type == GGUF_TYPE_Q2_0 || type == GGUF_TYPE_IQ4_NL || type == GGUF_TYPE_TQ1_5)) ? (h / 64) : (h / 8);
}
static uint32_t k_down_b_thr(const ink_model *m, uint32_t type, bool rp) {
    (void)m; (void)type; (void)rp;
    return 128u;
}
static NSString *k_down_pf(const ink_model *m, uint32_t type, bool rp = false) {
    if (rp) {
        if (type == GGUF_TYPE_TQ1_5) return pf_gemm(m, @"pf_down_tq15_rp");
        if (type == GGUF_TYPE_Q2_0) return pf_gemm(m, @"pf_down_q2_0_rp");
        if (type == GGUF_TYPE_IQ4_NL) return pf_gemm(m, @"pf_down_iq4_nl_rp");
        return pf_gemm(m, @"pf_down_q5_0_rp");
    }
    if (type == GGUF_TYPE_Q2_0) return pf_gemm(m, @"pf_down_q2_0");
    if (type == GGUF_TYPE_IQ4_NL) return pf_gemm(m, @"pf_down_iq4_nl");
    return pf_gemm(m, @"pf_down");
}

// Keep only the top 16 bits of each router weight when every low half is zero (the published weights are bf16).
// Needs a private copy of the weights, so memory-mapped models keep their floats.
static void halve_routers(ink_model *m) {
    if (m->f.base || m->is_dense_unrolled || !m->weights) return;
    uint8_t *base = (uint8_t *)m->weights.contents;
    for (int i = 0; i < N_LAYERS; i++) {
        const T &r = m->L[i].router;
        const uint32_t *w = (const uint32_t *)(base + r.off());
        for (uint64_t k = 0; k < r.t->size / 4; k++) if (w[k] & 0xffffu) return;
    }
    for (int i = 0; i < N_LAYERS; i++) {
        const T &r = m->L[i].router;
        uint8_t *w = base + r.off();
        for (uint64_t k = 0; k < r.t->size / 4; k++) memmove(w + 2 * k, w + 4 * k + 2, 2);
    }
    m->router_bf16 = true;
}

static bool build_pipelines(ink_model *m, char *err, size_t errlen) {
    NSError *e = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    if (@available(macOS 27.0, *)) opts.languageVersion = MTLLanguageVersion4_1;     // persistent kernels + Metal 4.1 tensor ops
    else if (@available(macOS 26.0, *)) opts.languageVersion = MTLLanguageVersion4_0;
    else { snprintf(err, errlen, "ink needs macOS 26 (Metal 4 tensor ops)"); return false; }
    NSMutableDictionary *macros = [NSMutableDictionary new];
    // MacBook Neo: the larger L=1 table plus gate/up scratch needs just over 20.5 KiB.
    if ([m->dev.name isEqualToString:@"Apple A18 Pro"] && m->dev.maxThreadgroupMemoryLength >= 21 * 1024) {
        macros[@"INK_NEO_TQ15"] = @1;
        m->neo_tq15 = true;
    }
    if (m->tq15_interleaved) macros[@"INK_TQ15_INTERLEAVED"] = @1;
    if (m->router_bf16) macros[@"INK_ROUTER_BF16"] = @1;
    opts.preprocessorMacros = macros;
    id<MTLLibrary> lib = [m->dev newLibraryWithSource:@(kKernelSource) options:opts error:&e];
    if (!lib) { snprintf(err, errlen, "Metal compile failed: %s", e.localizedDescription.UTF8String); return false; }
    m->lib = lib;
    m->pso = [NSMutableDictionary new];
    for (NSString *name in lib.functionNames) {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fn;
        if (![name isEqualToString:@"d_tree_expand"])
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        id<MTLComputePipelineState> p = [m->dev newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&e];
        if (!p) { snprintf(err, errlen, "pipeline %s: %s", name.UTF8String, e.localizedDescription.UTF8String); return false; }
        m->pso[name] = p;
    }
    return true;
}

static void init_mtl4(ink_model *m) {
    if (getenv("INK_NO_MTL4")) return;
    if (@available(macOS 26.0, *)) {
        NSError *e = nil;
        MTL4CommandQueueDescriptor *qd = [MTL4CommandQueueDescriptor new];
        id<MTL4CommandQueue> q4 = [m->dev newMTL4CommandQueueWithDescriptor:qd error:&e];
        if (!q4) return;
        id<MTL4CommandAllocator> al0 = [m->dev newCommandAllocator], al1 = [m->dev newCommandAllocator];
        id<MTL4CommandBuffer> cb0 = [m->dev newCommandBuffer], cb1 = [m->dev newCommandBuffer];
        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        atd.maxTextureBindCount = 0;
        atd.maxSamplerStateBindCount = 0;
        id<MTL4ArgumentTable> at4 = [m->dev newArgumentTableWithDescriptor:atd error:&e];
        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [m->dev newResidencySetWithDescriptor:rsd error:&e];
        if (!al0 || !al1 || !cb0 || !cb1 || !at4 || !rset) return;
        if (m->weights) [rset addAllocation:m->weights];
        if (m->dense_repack_buf) [rset addAllocation:m->dense_repack_buf];
        if (m->repack_buf) [rset addAllocation:m->repack_buf];
        if (m->pinned_moe_buf) [rset addAllocation:m->pinned_moe_buf];
        if (m->lm_q2_buf) [rset addAllocation:m->lm_q2_buf];
        if (m->lm_head_buf) [rset addAllocation:m->lm_head_buf];
        if (m->cache_buf) [rset addAllocation:m->cache_buf];
        if (m->cache_buf_lg) [rset addAllocation:m->cache_buf_lg];
        if (m->gpu_slot_of) [rset addAllocation:m->gpu_slot_of];
        if (m->router_bias_buf) [rset addAllocation:m->router_bias_buf];
        [rset commit];
        [q4 addResidencySet:rset];
        m->q4 = q4; m->alloc4[0] = al0; m->alloc4[1] = al1; m->cb4[0] = cb0; m->cb4[1] = cb1;
        m->at4 = at4; m->m_res4 = rset;
        m->sem4 = dispatch_semaphore_create(0);
        m->has_mtl4 = true;
    }
}

static bool is_inkx3(const char *magic) {
    return memcmp(magic, "INKX0003", 8) == 0 || memcmp(magic, "INKX0004", 8) == 0 || memcmp(magic, "INKX0005", 8) == 0 ||
           memcmp(magic, "INKX0006", 8) == 0;
}
static void mark_dense_scales(ink_model *m);
constexpr uint32_t DENSE_T3 = 4;   // see T3_LUT_U16 in the kernels
constexpr uint32_t DENSE_S2 = 5;   // see s2_unit in the kernels
static bool dense_rotated(uint32_t fmt) { return fmt == DENSE_T3 || fmt == DENSE_S2; }   // column scales, then FWHT-128 blocks
static uint32_t dense_fmt_of(int bits) {
    return bits == INK_DENSE_T3 ? DENSE_T3 : bits == INK_DENSE_S2 ? DENSE_S2 : bits == 6 ? 1u : bits == 4 ? 2u : bits == 3 ? 3u : 0u;
}

static bool pread_all(int fd, void *dst, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < len) {
        size_t chunk = std::min<size_t>(len - done, 128u << 20);
        ssize_t r = pread(fd, p + done, chunk, (off_t)(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            fprintf(stderr, "ink: read of %zu bytes at %llu failed: %s\n", chunk, (unsigned long long)(off + done), r ? strerror(errno) : "end of file");
            return false;
        }
        done += (size_t)r;
    }
    return true;
}

static bool pwrite_all(int fd, const void *src, size_t len, uint64_t off) {
    const uint8_t *p = (const uint8_t *)src;
    size_t done = 0;
    while (done < len) {
        size_t chunk = std::min<size_t>(len - done, 128u << 20);
        ssize_t w = pwrite(fd, p + done, chunk, (off_t)(off + done));
        if (w <= 0) return false;
        done += (size_t)w;
    }
    return true;
}

static void collect_dense_tensors(ink_model *m, std::vector<T *> &out, bool skip_embd = false,
                                  bool skip_repack_dense = false, bool skip_lm_head = false) {
    auto add = [&](T &x) { if (x.t) out.push_back(&x); };
    auto add_d = [&](T &x) {
        if (!x.t) return;
        if (skip_repack_dense && x.t->type == GGUF_TYPE_Q8_0) return;
        out.push_back(&x);
    };
    if (!skip_embd) add(m->embd);
    add(m->embd_norm); add(m->out_res_query); add(m->out_norm);
    if (!skip_lm_head) add(m->lm_head);
    for (int i = 0; i < N_LAYERS; i++) {
        Layer &l = m->L[i];
        add(l.attn_res_query); add(l.attn_norm); add(l.q_inp_norm); add(l.k_inp_norm); add(l.v_inp_norm);
        add_d(l.q); add_d(l.k); add_d(l.v); add_d(l.rel); add_d(l.gate); add_d(l.sink);
        add(l.k_conv); add(l.v_conv); add_d(l.k_conv_proj); add_d(l.v_conv_proj);
        add(l.q_clip); add(l.rel_clip); add(l.rel_bias); add_d(l.out); add(l.attn_post_conv);
        add(l.ffn_res_query); add(l.ffn_norm); add(l.router); add(l.router_bias); add(l.ffn_post_conv);
        if (m->is_dense_unrolled) {
            const uint32_t nv = (i >= LOOP_START && i < LOOP_END) ? m->loop_passes : 1u;
            for (uint32_t p = 0; p < nv; p++) { add(l.dense_gate[p]); add(l.dense_up[p]); add(l.dense_down[p]); }
        }
        add(l.loop_msg_query);
        for (int c = 0; c < 4; c++) { add(l.ctrl_down[c]); add(l.ctrl_gain[c]); add(l.ctrl_forget[c]); }
    }
}

static uint64_t dense_repack_total_bytes(const ink_model *m, uint32_t dense_fmt);
static bool repack_dense_in_memory(ink_model *m, uint32_t dense_fmt, char *err, size_t errlen);
static void build_lm_q2_from_fd(ink_model *m, int fd, uint64_t file_off);

static bool setup_streaming(ink_model *m, const char *path, int ram_mb, int cache_mb, int dense_bits,
                            const char *sc_opt, bool no_sidecar, bool auto_pack, char *err, size_t errlen) {
    // Probe optional sidecar (.inkx): supports INKX0002 (repacked dense + 16 KB-aligned repacked MoE)
    // and legacy INKX0001 (16 KB-aligned raw MoE).
    std::string sc_path = (sc_opt && sc_opt[0]) ? std::string(sc_opt) : (std::string(path) + ".inkx");
    bool has_inkx2 = false, has_inkx1 = false;
    Inkx2Header hdr2{};
    InkxHeader hdr1{};
    auto probe_sidecar = [&]() {
        has_inkx2 = has_inkx1 = false;
        if (no_sidecar) return;
        int sfd = open(sc_path.c_str(), O_RDONLY);
        if (sfd < 0) return;
        if (pread_all(sfd, &hdr2, sizeof hdr2, 0) &&
            (memcmp(hdr2.magic, "INKX0002", 8) == 0 || is_inkx3(hdr2.magic)) &&
            hdr2.gguf_size == m->f.size) {
            bool tk_ok = true;
            uint32_t fmt = 0;
            if (is_inkx3(hdr2.magic)) {
                Inkx3Header hdr3{};
                if (!pread_all(sfd, &hdr3, sizeof hdr3, 0)) tk_ok = false;
                else if (hdr3.expert_fmt > 2u) tk_ok = false;
                else if (hdr3.top_k >= 1u && hdr3.top_k <= (uint32_t)TOP_K) {
                    if (hdr3.top_k != m->top_k) tk_ok = false;
                    else m->top_k = hdr3.top_k;
                }
                fmt = hdr3.expert_fmt;
            }
            if (tk_ok) { has_inkx2 = true; m->tq15_interleaved = fmt == 2u; }
        } else if (pread_all(sfd, &hdr1, sizeof hdr1, 0) &&
                   memcmp(hdr1.magic, "INKX0001", 8) == 0 && hdr1.gguf_size == m->f.size) {
            has_inkx1 = true;
        }
        close(sfd);
    };
    probe_sidecar();
    if (auto_pack && !no_sidecar) {
        uint32_t wfmt = dense_fmt_of(dense_bits);
        bool matched = has_inkx2 && (dense_bits == 0 || (hdr2.dense_fmt <= DENSE_S2 ? hdr2.dense_fmt : 0u) == wfmt);
        if (!matched) {
            int pack_bits = dense_bits > 0 ? dense_bits : 8;
            if (ink_pack_sidecar_ex(path, sc_path.c_str(), pack_bits, err, errlen) != 0) return false;
            probe_sidecar();
        }
    }

    // Decide whether repacked dense attention replaces raw Q8_0 dense tensors in m->weights.
    bool use_repack_dense = false;
    bool dense_from_inkx2 = false;
    uint32_t rp_dense_fmt = 0;
    if (has_inkx2 && dense_bits >= 0) {
        uint32_t hfmt = hdr2.dense_fmt <= DENSE_S2 ? hdr2.dense_fmt : 0u;
        uint32_t wfmt = dense_fmt_of(dense_bits);
        use_repack_dense = true;
        if (dense_bits == 0 || hfmt == wfmt) { rp_dense_fmt = hfmt; dense_from_inkx2 = true; }
        else { rp_dense_fmt = wfmt; dense_from_inkx2 = false; }
    } else if (dense_bits > 0) {
        use_repack_dense = true;
        rp_dense_fmt = dense_fmt_of(dense_bits);
    }
    const bool use_stream_embd = (getenv("INK_NO_STREAM_EMBD") == nullptr);
    const bool ok_lm_stream = (m->lm_head.t->type == GGUF_TYPE_Q6_K || m->lm_head.t->type == GGUF_TYPE_Q8_0) &&
                              ((size_t)m->lm_head.rows() % 4 == 0) && ((size_t)m->lm_head.cols() % 256 == 0);
    const bool use_stream_lm = ok_lm_stream && !getenv("INK_NO_STREAM_LM") && !getenv("INK_NO_LM_SHORTLIST");

    std::vector<T *> res;
    collect_dense_tensors(m, res, use_stream_embd, use_repack_dense, use_stream_lm);
    uint64_t dense_weights_bytes = 0;
    for (T *tp : res) dense_weights_bytes = align_up(dense_weights_bytes + tp->t->size, 64);
    dense_weights_bytes = align_up(dense_weights_bytes, 4096);
    uint64_t dense_rp_bytes = use_repack_dense ? dense_repack_total_bytes(m, rp_dense_fmt) : 0;
    uint64_t dense_bytes = dense_weights_bytes + dense_rp_bytes;

    uint64_t gu_max = 0, dn_max = 0;
    uint64_t layer_exp_bytes[N_LAYERS];
    uint64_t layer_pinned_stride[N_LAYERS];
    uint64_t layer_pinned_dn_off[N_LAYERS];
    uint64_t layer_dn_bytes[N_LAYERS];
    for (int i = 0; i < N_LAYERS; i++) {
        uint64_t gu = has_inkx2 ? hdr2.gu_bytes[i] : (m->L[i].gate_up.row_bytes() * m->L[i].gate_up.rows());
        uint64_t dn = has_inkx2 ? hdr2.dn_bytes[i] : (m->L[i].down.row_bytes() * m->L[i].down.rows());
        layer_dn_bytes[i] = dn;
        gu_max = std::max(gu_max, gu);
        dn_max = std::max(dn_max, dn);
        if (has_inkx2) {
            layer_pinned_dn_off[i] = align_up(gu, 64);
            layer_pinned_stride[i] = align_up(layer_pinned_dn_off[i] + dn, 64);
            layer_exp_bytes[i] = (uint64_t)m->n_experts[i] * layer_pinned_stride[i];
        } else {
            layer_pinned_dn_off[i] = 0;
            layer_pinned_stride[i] = 0;
            layer_exp_bytes[i] = align_up(m->L[i].gate_up.t->size, 64) + align_up(m->L[i].down.t->size, 64);
        }
    }
    m->dn_off = has_inkx2 ? hdr2.dn_off : align_up(gu_max, 4096);
    m->slot_stride = align_up(m->dn_off + dn_max, 4096);
    const uint64_t min_cache = 128ull * m->slot_stride;
    const uint64_t max_buf = (uint64_t)m->dev.maxBufferLength;
    const uint64_t max_pinned_moe_buf = max_buf > (32ull << 20) ? (max_buf - (32ull << 20)) : max_buf;

    // Decide per-layer pinning: always prioritize core loop (6..17, 3 visits/tok = 75% of MoE work),
    // sorted smallest-first so tight RAM budgets maximize pinned core visits, then smaller outer layers.
    for (int i = 0; i < N_LAYERS; i++) m->L[i].pinned = false;
    uint64_t cache_budget = 0;
    if (cache_mb > 0) {
        uint64_t pb = 0;
        std::vector<int> core;
        for (int i = LOOP_START; i < LOOP_END; i++) core.push_back(i);
        std::stable_sort(core.begin(), core.end(), [&](int a, int b) { return layer_exp_bytes[a] < layer_exp_bytes[b]; });
        for (int i : core) {
            if (pb + layer_exp_bytes[i] <= max_pinned_moe_buf) { m->L[i].pinned = true; pb += layer_exp_bytes[i]; }
        }
        cache_budget = std::max<uint64_t>((uint64_t)cache_mb << 20, min_cache);
    } else {
        const uint64_t budget = (uint64_t)ram_mb << 20;
        const bool want_lm_sl = !getenv("INK_NO_LM_SHORTLIST") &&
            (m->lm_head.t->type == GGUF_TYPE_Q6_K || m->lm_head.t->type == GGUF_TYPE_Q8_0);
        const uint64_t sl_reserve = want_lm_sl ? (144ull << 20) : 0ull;
        const uint64_t kv_headroom = ((ram_mb <= 2560) ? (224ull << 20) : (ram_mb <= 5400) ? (256ull << 20) : (384ull << 20)) + sl_reserve;
        uint64_t avail = budget > dense_bytes + kv_headroom ? budget - dense_bytes - kv_headroom : min_cache;
        uint64_t total_exp = 0;
        for (int i = 0; i < N_LAYERS; i++) total_exp += layer_exp_bytes[i];
        // Compact pruned models (e.g. Neo 2GB: ~1.52 GiB MoE + ~0.36 GiB dense + ~0.14 GiB lm_q2)
        // need zero cache/SsdPool staging when pinned 24/24, so pin all 24 layers whenever they fit!
        const bool compact_all_fit = m->is_pruned && (total_exp + dense_bytes + sl_reserve <= budget + (64ull << 20));
        if ((avail >= total_exp || compact_all_fit) && total_exp <= max_pinned_moe_buf) {
            for (int i = 0; i < N_LAYERS; i++) m->L[i].pinned = true;
            // If raw GGUF would exceed the RAM budget (e.g. Neo 2GB with streamed lm_head/embd + q3 dense),
            // stay in compact resident mode (24/24 layers pinned, 0 cache slots, 0 SSD streaming!).
            if (m->f.size <= budget && m->f.size <= max_buf && !use_stream_lm && !use_stream_embd) {
                return true;
            }
            cache_budget = 0;
        } else {
        std::vector<int> order;
        for (int i = LOOP_START; i < LOOP_END; i++) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return layer_exp_bytes[a] < layer_exp_bytes[b]; });
        std::vector<int> outer;
        for (int i = 0; i < LOOP_START; i++) outer.push_back(i);
        for (int i = LOOP_END; i < N_LAYERS; i++) outer.push_back(i);
        std::stable_sort(outer.begin(), outer.end(), [&](int a, int b) { return layer_exp_bytes[a] < layer_exp_bytes[b]; });
        order.insert(order.end(), outer.begin(), outer.end());

        // Keep at least min_cache (128 slots) for streamed layers, and once core is pinned leave ~1.5 GB
        // for the LRU cache before pinning additional outer layers. Also stay within maxBufferLength.
        // On tight-RAM Macs (<= 4600 MiB, e.g. 8 GB MacBook Neo), a unified LFU+LRU cache with zero-sync
        // speculative streaming outperforms whole-layer pinning (5x faster open, 40% less SSD I/O, >95% hit rate).
        const int max_pin_env = getenv("INK_MAX_PIN") ? atoi(getenv("INK_MAX_PIN"))
                                : ((ram_mb <= 4600 && !getenv("INK_NO_SPEC_STREAM")) ? 0 : -1);
        int n_pinned_so_far = 0;
        uint64_t pinned_bytes = 0;
        for (int idx = 0; idx < (int)order.size(); idx++) {
            if (max_pin_env >= 0 && n_pinned_so_far >= max_pin_env) break;
            int i = order[idx];
            bool is_core = i >= LOOP_START && i < LOOP_END;
            uint64_t reserve = is_core ? min_cache : std::max<uint64_t>(min_cache, 1536ull << 20);
            if (pinned_bytes + layer_exp_bytes[i] + reserve <= avail &&
                pinned_bytes + layer_exp_bytes[i] <= max_pinned_moe_buf) {
                m->L[i].pinned = true;
                pinned_bytes += layer_exp_bytes[i];
                n_pinned_so_far++;
            }
        }
        cache_budget = avail > pinned_bytes ? std::max<uint64_t>(avail - pinned_bytes, min_cache) : min_cache;
        cache_budget = std::min<uint64_t>(cache_budget, max_pinned_moe_buf);
        }
    }

    uint32_t n_streamed = 0;
    for (int i = 0; i < N_LAYERS; i++) if (!m->L[i].pinned) n_streamed++;
    if (n_streamed == 0 && m->f.size <= max_buf && !use_stream_lm && !use_stream_embd) return true;
    m->n_pinned_layers = N_LAYERS - n_streamed;
    m->streaming = true;
    // Check if streamed layers have significantly different expert sizes (e.g. IQ2_M: Q2_0 2.03 MiB vs IQ4_NL 2.74 MiB).
    // Splitting into two tightly sized cache pools adds ~29% more cached experts in the exact same RAM.
    uint64_t min_ss = UINT64_MAX, max_ss = 0;
    uint64_t layer_ss[N_LAYERS] = {0};
    for (int i = 0; i < N_LAYERS; i++) {
        if (m->L[i].pinned) continue;
        layer_ss[i] = align_up(m->dn_off + layer_dn_bytes[i], 4096);
        min_ss = std::min(min_ss, layer_ss[i]);
        max_ss = std::max(max_ss, layer_ss[i]);
    }
    if (n_streamed > 0 && min_ss < UINT64_MAX && max_ss > min_ss + (min_ss >> 3)) {
        m->dual_cache = true;
        m->pool_stride[0] = min_ss;
        m->pool_stride[1] = max_ss;
        uint32_t n_l[2] = {0, 0}, n_vis[2] = {0, 0};
        for (int i = 0; i < N_LAYERS; i++) {
            if (m->L[i].pinned) continue;
            uint8_t p = (layer_ss[i] <= min_ss) ? 0u : 1u;
            m->layer_pool[i] = p;
            n_l[p]++;
        }
        for (const auto &v : m->schedule) if (!m->L[v.layer].pinned) n_vis[m->layer_pool[v.layer]]++;
        double w0 = (double)n_vis[0] * sqrt((double)min_ss);
        double w1 = (double)n_vis[1] * sqrt((double)max_ss);
        double frac0 = (w0 + w1 > 0.0) ? (w0 / (w0 + w1)) : 0.5;
        uint64_t b0 = (uint64_t)((double)cache_budget * frac0);
        uint64_t min0 = 128ull * min_ss, min1 = 128ull * max_ss;
        if (b0 < min0) b0 = min0;
        uint64_t b1 = cache_budget > b0 ? cache_budget - b0 : min1;
        if (b1 < min1) { b1 = min1; b0 = cache_budget > b1 ? std::max(cache_budget - b1, min0) : min0; }
        uint32_t s0 = (uint32_t)std::min<uint64_t>(b0 / min_ss, (uint64_t)n_l[0] * 128ull);
        uint32_t s1 = (uint32_t)std::min<uint64_t>(b1 / max_ss, (uint64_t)n_l[1] * 128ull);
        // Reallocate any capped surplus to the other pool.
        uint64_t used = (uint64_t)s0 * min_ss + (uint64_t)s1 * max_ss;
        if (used < cache_budget) {
            uint64_t rem = cache_budget - used;
            uint32_t add0 = (uint32_t)std::min<uint64_t>(rem / min_ss, (uint64_t)n_l[0] * 128ull - s0);
            s0 += add0; rem -= (uint64_t)add0 * min_ss;
            uint32_t add1 = (uint32_t)std::min<uint64_t>(rem / max_ss, (uint64_t)n_l[1] * 128ull - s1);
            s1 += add1;
        }
        m->pool_slots[0] = std::max<uint32_t>(128u, s0);
        m->pool_slots[1] = std::max<uint32_t>(128u, s1);
        m->pool_base[0] = 0;
        m->pool_base[1] = m->pool_slots[0];
        m->cache_slots = m->pool_slots[0] + m->pool_slots[1];
        m->cache_bytes_total = (uint64_t)m->pool_slots[0] * min_ss + (uint64_t)m->pool_slots[1] * max_ss;
    } else {
        m->dual_cache = false;
        m->cache_slots = n_streamed > 0
            ? (uint32_t)std::min<uint64_t>(std::max<uint64_t>(128, cache_budget / m->slot_stride),
                                           (uint64_t)n_streamed * 128)
            : 0u;
        m->pool_base[0] = 0; m->pool_slots[0] = m->cache_slots; m->pool_stride[0] = m->slot_stride;
        m->cache_bytes_total = (uint64_t)m->cache_slots * m->slot_stride;
    }

    // 1. Open separate cached-I/O fd for on-demand token_embd / lm_head candidate streaming before F_NOCACHE on m->f.fd.
    if (use_stream_embd || use_stream_lm) {
        m->embd_fd = open(path, O_RDONLY);
        if (m->embd_fd >= 0) {
            if (use_stream_embd) {
                m->stream_embd = true;
                m->embd_file_off = m->embd.file_off();
                m->embd_row_bytes = m->embd.row_bytes();
            }
            if (use_stream_lm) {
                m->stream_lm_head = true;
                m->lm_head_file_off = m->lm_head.file_off();
                m->lm_head_row_bytes = m->lm_head.row_bytes();
                m->lm_nocache_fd = open(path, O_RDONLY);
                if (m->lm_nocache_fd >= 0) fcntl(m->lm_nocache_fd, F_NOCACHE, 1);
            }
        } else {
            if (use_stream_embd) res.push_back(&m->embd);
            if (use_stream_lm) res.push_back(&m->lm_head);
        }
    }

    // 2. Build dense_repack_buf (before munmap(m->f.base) if repacking on the fly, or read directly from INKX0002).
    if (use_repack_dense) {
        if (dense_from_inkx2) {
            int sfd = open(sc_path.c_str(), O_RDONLY);
            if (sfd < 0) { snprintf(err, errlen, "cannot open %s", sc_path.c_str()); return false; }
            fcntl(sfd, F_NOCACHE, 1);
            uint64_t cur = 0;
            for (int i = 0; i < N_LAYERS; i++) {
                Layer &l = m->L[i];
                T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
                for (int d = 0; d < 9; d++) {
                    if (!dptrs[d]->t || hdr2.dense_bytes[i][d] == 0) continue;
                    cur = align_up(cur, 64);
                    dptrs[d]->rp_off = cur;
                    cur += hdr2.dense_bytes[i][d];
                }
            }
            uint64_t total = align_up(cur, 4096);
            id<MTLBuffer> dbuf = [m->dev newBufferWithLength:(NSUInteger)total options:MTLResourceStorageModeShared];
            if (!dbuf) { close(sfd); snprintf(err, errlen, "cannot allocate %.2f GB repacked dense buffer", total / 1e9); return false; }
            uint8_t *dst = (uint8_t *)dbuf.contents;
            for (int i = 0; i < N_LAYERS; i++) {
                Layer &l = m->L[i];
                T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
                for (int d = 0; d < 9; d++) {
                    if (!dptrs[d]->t || hdr2.dense_bytes[i][d] == 0) continue;
                    if (!pread_all(sfd, dst + dptrs[d]->rp_off, (size_t)hdr2.dense_bytes[i][d], hdr2.dense_off[i][d])) {
                        close(sfd); snprintf(err, errlen, "pread failed reading dense %d/%d from inkx2", i, d); return false;
                    }
                }
            }
            close(sfd);
            m->dense_repack_buf = dbuf;
            m->has_repack_dense = true;
            m->dense_in_ram = false;
            m->repack_dense_fmt = rp_dense_fmt;
            mark_dense_scales(m);
            dense_rp_bytes = total;
        } else {
            // Repack directly from mmapped GGUF (m->f.base) before munmap.
            m->streaming = false;
            bool ok = repack_dense_in_memory(m, rp_dense_fmt, err, errlen);
            m->streaming = true;
            if (!ok) return false;
            dense_rp_bytes = (uint64_t)m->dense_repack_buf.length;
        }
    }

    // 3. Pack non-MoE dense tensors into m->weights (always small, <= 1.3 GiB) via F_NOCACHE pread.
    uint64_t cur_off = 0;
    for (T *tp : res) {
        cur_off = align_up(cur_off, 64);
        tp->res_off = cur_off;
        cur_off += tp->t->size;
    }
    uint64_t w_bytes = align_up(cur_off, 4096);
    m->weights = [m->dev newBufferWithLength:(NSUInteger)w_bytes options:MTLResourceStorageModeShared];
    if (!m->weights) { snprintf(err, errlen, "cannot allocate %.2f GB dense buffer", w_bytes / 1e9); return false; }
    fcntl(m->f.fd, F_NOCACHE, 1);
    uint8_t *dst = (uint8_t *)m->weights.contents;
    for (T *tp : res) {
        if (!pread_all(m->f.fd, dst + tp->res_off, (size_t)tp->t->size, tp->t->offset)) {
            snprintf(err, errlen, "pread failed for %s", tp->t->name);
            return false;
        }
    }

    // 4. Pack pinned MoE layers into a separate m->pinned_moe_buf (stays <= maxBufferLength even on 8 GB Neo).
    uint64_t pm_off = 0;
    for (int i = 0; i < N_LAYERS; i++) {
        if (!m->L[i].pinned) continue;
        Layer &l = m->L[i];
        if (has_inkx2) {
            pm_off = align_up(pm_off, 64);
            l.gate_up.rp_off = pm_off;
            l.down.rp_off = pm_off + layer_pinned_dn_off[i];
            l.rp_exp_stride = layer_pinned_stride[i];
            pm_off += layer_exp_bytes[i];
        } else {
            pm_off = align_up(pm_off, 64);
            l.gate_up.res_off = pm_off;
            pm_off += l.gate_up.t->size;
            pm_off = align_up(pm_off, 64);
            l.down.res_off = pm_off;
            pm_off += l.down.t->size;
        }
    }
    m->pinned_moe_bytes = align_up(pm_off, 4096);
    if (m->pinned_moe_bytes > 0) {
        m->pinned_moe_buf = [m->dev newBufferWithLength:(NSUInteger)m->pinned_moe_bytes options:MTLResourceStorageModeShared];
        if (!m->pinned_moe_buf) {
            snprintf(err, errlen, "cannot allocate %.2f GB pinned MoE buffer", m->pinned_moe_bytes / 1e9);
            return false;
        }
        uint8_t *pdst = (uint8_t *)m->pinned_moe_buf.contents;
        if (has_inkx2) {
            int sfd = open(sc_path.c_str(), O_RDONLY);
            if (sfd < 0) { snprintf(err, errlen, "cannot open %s", sc_path.c_str()); return false; }
            fcntl(sfd, F_NOCACHE, 1);
            std::vector<uint8_t> tmp_layer;
            for (int i = 0; i < N_LAYERS; i++) {
                if (!m->L[i].pinned) continue;
                const uint64_t ne_i = m->n_experts[i];
                const uint64_t lbytes = ne_i * hdr2.expert_stride[i];
                tmp_layer.resize((size_t)lbytes);
                if (!pread_all(sfd, tmp_layer.data(), (size_t)lbytes, hdr2.layer_off[i])) {
                    close(sfd); snprintf(err, errlen, "pread failed for inkx2 layer %d", i); return false;
                }
                const uint8_t *lsrc = tmp_layer.data();
                uint8_t *ldst = pdst + m->L[i].gate_up.rp_off;
                const uint64_t gu_b = hdr2.gu_bytes[i], dn_b = hdr2.dn_bytes[i];
                const uint64_t s_stride = hdr2.expert_stride[i], s_dnoff = hdr2.dn_off;
                const uint64_t d_stride = layer_pinned_stride[i], d_dnoff = layer_pinned_dn_off[i];
                for (uint64_t e = 0; e < ne_i; e++) {
                    memcpy(ldst + e * d_stride, lsrc + e * s_stride, (size_t)gu_b);
                    memcpy(ldst + e * d_stride + d_dnoff, lsrc + e * s_stride + s_dnoff, (size_t)dn_b);
                }
            }
            close(sfd);
            m->has_repack_moe = true;
        } else {
            for (int i = 0; i < N_LAYERS; i++) {
                if (!m->L[i].pinned) continue;
                Layer &l = m->L[i];
                if (!pread_all(m->f.fd, pdst + l.gate_up.res_off, (size_t)l.gate_up.t->size, l.gate_up.t->offset) ||
                    !pread_all(m->f.fd, pdst + l.down.res_off, (size_t)l.down.t->size, l.down.t->offset)) {
                    snprintf(err, errlen, "pread failed for pinned layer %d", i);
                    return false;
                }
            }
        }
    }
    m->resident_bytes = w_bytes + dense_rp_bytes + m->pinned_moe_bytes;
    if (m->stream_lm_head) {
        build_lm_q2_from_fd(m, m->f.fd, m->lm_head_file_off);
        if (m->lm_q2_buf) m->resident_bytes += (uint64_t)m->lm_q2_buf.length;
    }
    if (m->f.base) { munmap((void *)m->f.base, m->f.size); m->f.base = nullptr; }
    if (m->f.fd > 0) { close(m->f.fd); m->f.fd = -1; }

    // 5. Set up MTLIO streaming for unpinned outer layers (single 16 KB-aligned read from INKX0002/INKX0001).
    std::string io_path(path);
    if (has_inkx2) {
        m->has_sidecar = true;
        m->has_repack_moe = true;
        for (int i = 0; i < N_LAYERS; i++) {
            m->sidecar_blob[i] = hdr2.blob_bytes[i];
            m->sidecar_layer_off[i] = hdr2.layer_off[i];
            m->sidecar_stride[i] = hdr2.expert_stride[i];
        }
        io_path = sc_path;
    } else if (has_inkx1 && hdr1.dn_off == m->dn_off) {
        m->has_sidecar = true;
        for (int i = 0; i < N_LAYERS; i++) {
            m->sidecar_blob[i] = hdr1.blob_bytes[i];
            m->sidecar_layer_off[i] = hdr1.layer_off[i];
            m->sidecar_stride[i] = hdr1.expert_stride[i];
        }
        io_path = sc_path;
    }

    const bool use_mtlio = getenv("INK_USE_MTLIO") != nullptr;
    if (use_mtlio) {
        NSError *e = nil;
        NSURL *url = [NSURL fileURLWithPath:@(io_path.c_str())];
        m->io_file = [m->dev newIOFileHandleWithURL:url error:&e];
        if (!m->io_file) { snprintf(err, errlen, "MTLIOFileHandle failed: %s", e.localizedDescription.UTF8String); return false; }
        MTLIOCommandQueueDescriptor *qd = [MTLIOCommandQueueDescriptor new];
        qd.type = MTLIOCommandQueueTypeConcurrent;
        qd.priority = MTLIOPriorityHigh;
        m->io_queue = [m->dev newIOCommandQueueWithDescriptor:qd error:&e];
        if (!m->io_queue) { snprintf(err, errlen, "MTLIOCommandQueue failed: %s", e.localizedDescription.UTF8String); return false; }
    } else {
        m->io_fd = open(io_path.c_str(), O_RDONLY);
        if (m->io_fd < 0) { snprintf(err, errlen, "cannot open %s for pread streaming", io_path.c_str()); return false; }
        fcntl(m->io_fd, F_NOCACHE, 1);
        const int nthr = getenv("INK_IO_THREADS") ? std::max(1, std::min(8, atoi(getenv("INK_IO_THREADS")))) : 8;
        m->ssd_pool = new SsdPool(nthr);
        if (!getenv("INK_NO_GPU_AWAKE")) {
            static NSString *kSpinSrc =
                @"#pragma METAL internals : enable\n"
                 "#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "constexpr constant thread_scope kSysScope = static_cast<thread_scope>(3);\n"
                 "kernel void gpu_awake_wait(volatile coherent(system) device const uint *rel [[buffer(0)]],\n"
                 "                           constant uint2 &p [[buffer(1)]], device uint *seen [[buffer(2)]]) {\n"
                 "  for (uint n = 0; n < p.y; ++n) {\n"
                 "    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSysScope);\n"
                 "    if (as_type<int>(rel[0] - p.x) >= 0) { seen[1] = n; seen[0] = p.x; return; }\n"
                 "  }\n"
                 "}\n";
            NSError *se = nil;
            MTLCompileOptions *opts = [MTLCompileOptions new];
            id<MTLLibrary> slib = [m->dev newLibraryWithSource:kSpinSrc options:opts error:&se];
            id<MTLFunction> sfn = slib ? [slib newFunctionWithName:@"gpu_awake_wait"] : nil;
            if (sfn) m->spin_pso = [m->dev newComputePipelineStateWithFunction:sfn error:&se];
            if (m->spin_pso) {
                m->spin_buf = [m->dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
                if (m->spin_buf) memset(m->spin_buf.contents, 0, 256);
            }
        }
    }
    const MTLResourceOptions cache_opts = use_mtlio ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
    if (m->cache_slots > 0) {
        if (m->dual_cache) {
            m->cache_buf = [m->dev newBufferWithLength:(NSUInteger)((uint64_t)m->pool_slots[0] * m->pool_stride[0])
                                              options:cache_opts];
            m->cache_buf_lg = [m->dev newBufferWithLength:(NSUInteger)((uint64_t)m->pool_slots[1] * m->pool_stride[1])
                                                 options:cache_opts];
            if (!m->cache_buf || !m->cache_buf_lg) {
                snprintf(err, errlen, "cannot allocate %.2f GB dual expert cache", m->cache_bytes_total / 1e9);
                return false;
            }
        } else {
            if (!use_mtlio && !getenv("INK_NO_CACHE_RESIZE")) {
                const size_t len = (size_t)align_up((uint64_t)m->cache_slots * m->slot_stride, (uint64_t)getpagesize());
                void *map = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
                if (map != MAP_FAILED) {
                    m->cache_buf = [m->dev newBufferWithBytesNoCopy:map length:len options:cache_opts deallocator:nil];
                    if (m->cache_buf) { m->cache_map = (uint8_t *)map; m->cache_map_len = len; m->cache_slots_full = m->cache_slots; }
                    else munmap(map, len);
                }
            }
            if (!m->cache_buf) m->cache_buf = [m->dev newBufferWithLength:(NSUInteger)((uint64_t)m->cache_slots * m->slot_stride)
                                              options:cache_opts];
            if (!m->cache_buf) { snprintf(err, errlen, "cannot allocate %.2f GB expert cache", (m->cache_slots * m->slot_stride) / 1e9); return false; }
        }
    }
    m->io_ev = [m->dev newSharedEvent];
    m->gpu_ev = [m->dev newSharedEvent];
    m->gpu_slot_of = [m->dev newBufferWithLength:(NSUInteger)(N_LAYERS * 128 * sizeof(int32_t))
                                        options:MTLResourceStorageModeShared];
    if (m->gpu_slot_of) memset(m->gpu_slot_of.contents, 0xFF, N_LAYERS * 128 * sizeof(int32_t));
    for (int i = 0; i < N_LAYERS; i++) for (int j = 0; j < 128; j++) { m->slot_of[i][j] = -1; m->exp_freq[i][j] = 0; }
    m->cache.assign(m->cache_slots, ink_model::CacheSlot{-1, -1, 0, 0, 0, false, false});
    const char *cpol = getenv("INK_CACHE_POLICY");
    if (cpol && !strcmp(cpol, "lru")) m->cache_policy = 0;
    else if (cpol && !strcmp(cpol, "lfu")) m->cache_policy = 1;
    else m->cache_policy = 2; // default: scan-resistant ARC (best multi-turn/multi-domain hit rate + Belady prefill)
    m->arc[0].init(m->pool_slots[0]);
    if (m->dual_cache) m->arc[1].init(m->pool_slots[1]);

    // Optional hot-expert frequency profile (.inkp) pre-warming & auto-persistence:
    if (!getenv("INK_NO_PROFILE")) {
        const char *pe = getenv("INK_EXPERT_PROFILE");
        if (!pe) m->profile_path = std::string(path) + ".inkp";
        else if (*pe && strcmp(pe, "0") && strcmp(pe, "off") && strcmp(pe, "none")) m->profile_path = pe;
    }
    if (!m->profile_path.empty() && m->ssd_pool && m->cache_slots > 0 && !getenv("INK_NO_PREWARM")) {
        if (FILE *pf = fopen(m->profile_path.c_str(), "rb")) {
            ExpertProfileFile pdata{};
            bool ok = fread(&pdata, sizeof pdata, 1, pf) == 1 &&
                      memcmp(pdata.magic, EXPERT_PROFILE_MAGIC, 8) == 0 &&
                      pdata.hash == m->model_hash;
            fclose(pf);
            if (ok) {
                m->reply_prior.assign(&pdata.counts[0][0], &pdata.counts[0][0] + N_LAYERS * 128);
                int32_t *gso = m->gpu_slot_of ? (int32_t *)m->gpu_slot_of.contents : nullptr;
                const bool use_arc = (m->cache_policy == 2);
                const int npools = m->dual_cache ? 2 : 1;
                std::vector<SsdPool::Piece> job;
                uint32_t prewarmed = 0;
                uint64_t prewarm_bytes = 0;
                for (int pool = 0; pool < npools; pool++) {
                    struct Cand { uint64_t cnt; int layer; int exp; };
                    std::vector<Cand> cands;
                    for (int i = 0; i < N_LAYERS; i++) {
                        if (m->L[i].pinned) continue;
                        if (m->dual_cache && (int)m->layer_pool[i] != pool) continue;
                        for (int e = 0; e < 128; e++) {
                            if (pdata.counts[i][e] > 0) cands.push_back({pdata.counts[i][e], i, e});
                        }
                    }
                    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
                        return a.cnt != b.cnt ? a.cnt > b.cnt : (a.layer != b.layer ? a.layer < b.layer : a.exp < b.exp);
                    });
                    const uint32_t pbase = m->pool_base[pool];
                    const uint32_t take = (uint32_t)std::min<size_t>(cands.size(), m->pool_slots[pool]);
                    if (take == 0) continue;
                    const uint64_t pstride = m->dual_cache ? m->pool_stride[pool] : m->slot_stride;
                    uint8_t *buf_base = (uint8_t *)(pool ? m->cache_buf_lg.contents : m->cache_buf.contents);
                    if (use_arc) m->arc[pool].free_slots.clear();
                    for (uint32_t s = 0; s < take; s++) {
                        const int layer = cands[s].layer, e = cands[s].exp;
                        const uint32_t cs = pbase + s;
                        m->cache[cs] = ink_model::CacheSlot{(int16_t)layer, (int16_t)e, ++m->lru_clock, 0, 0};
                        m->slot_of[layer][e] = (int32_t)cs;
                        if (gso) gso[layer * 128 + e] = (int32_t)s;
                        // Seed LFU frequency smoothly (2..64) so globally hot experts survive initial cold misses.
                        uint16_t seed_f = (uint16_t)(2u + ((take - 1u - s) * 62u) / std::max<uint32_t>(1u, take));
                        m->exp_freq[layer][e] = seed_f;
                        if (use_arc) m->arc[pool].insert_slot(s, (uint16_t)(layer * 128 + e), /*to_t2=*/true, /*is_scan=*/false);
                        uint8_t *dst = buf_base + (uint64_t)s * pstride;
                        if (m->has_sidecar) {
                            const uint64_t src_off = m->sidecar_layer_off[layer] + (uint64_t)e * m->sidecar_stride[layer];
                            job.push_back(SsdPool::Piece{m->io_fd, dst, src_off, (size_t)m->sidecar_blob[layer]});
                            prewarm_bytes += m->sidecar_blob[layer];
                        } else {
                            const Layer &l = m->L[layer];
                            const uint64_t gu_b = l.gate_up.row_bytes() * l.gate_up.rows();
                            const uint64_t dn_b = l.down.row_bytes() * l.down.rows();
                            job.push_back(SsdPool::Piece{m->io_fd, dst, l.gate_up.file_off() + (uint64_t)e * gu_b, (size_t)gu_b});
                            job.push_back(SsdPool::Piece{m->io_fd, dst + m->dn_off, l.down.file_off() + (uint64_t)e * dn_b, (size_t)dn_b});
                            prewarm_bytes += gu_b + dn_b;
                        }
                        prewarmed++;
                    }
                    if (use_arc) {
                        for (uint32_t s = take; s < m->pool_slots[pool]; s++) m->arc[pool].free_slots.push_back(s);
                    }
                }
                if (!job.empty()) {
                    // Sort by file offset ascending for sequential NVMe read throughput.
                    std::sort(job.begin(), job.end(), [](const SsdPool::Piece &a, const SsdPool::Piece &b) {
                        return a.off < b.off;
                    });
                    double t0 = SsdPool::mono_s();
                    uint64_t sig = ++m->io_ev_val;
                    m->ssd_pool->submit(std::move(job), m->io_ev, sig, nil, 0, nullptr);
                    m->ssd_pool->wait_val(sig);
                    if (getenv("INK_PROFILE_LOG")) {
                        double dt = SsdPool::mono_s() - t0;
                        fprintf(stderr, "ink: prewarmed %u/%u hot experts (%.1f MB) in %.2fs (%.2f GB/s) from %s\n",
                                prewarmed, m->cache_slots, prewarm_bytes / 1e6, dt,
                                dt > 0 ? (prewarm_bytes / 1e9) / dt : 0.0, m->profile_path.c_str());
                    }
                }
            }
        }
    }
    const char *keep = getenv("INK_KEEP_HOT");
    m->keep_hot = m->cache_policy == 2 && m->ssd_pool && m->has_sidecar && !(keep && !strcmp(keep, "0"));
    if (m->keep_hot) {
        const size_t n = N_LAYERS * 128;
        m->heat_buf = [m->dev newBufferWithLength:n * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        memset(m->heat_buf.contents, 0, n * sizeof(uint32_t));
        m->heat.assign(n, 0.f);
        m->reply_value.assign(n, 0.f);
        m->reply_prior.resize(n, 0.0);
    }
    const char *early = getenv("INK_EARLY_READS");
    if (m->ssd_pool && m->has_sidecar && m->cache_slots > 0 && !(early && !strcmp(early, "0"))) {
        auto *pred = new ExpertPredictor;
        if (pred->load((std::string(path) + ".inkr").c_str())) { m->predictor = pred; m->early = new EarlyReader(4); }
        else delete pred;
    }
    return true;
}

// Make finished early reads visible to the GPU. Call only between command buffers: kernels bind the slot map as constant
// memory, so it must not change while one runs. With ids, first wait for any of those still loading.
static void publish_early_reads(ink_model *m, int layer = -1, const uint32_t *ids = nullptr, int n = 0) {
    if (!m->early || m->early->live.empty()) return;
    auto &live = m->early->live;
    for (size_t k = 0; k < live.size();) {
        EarlyReader::Job &j = *live[k];
        if (j.layer == layer && std::find(ids, ids + n, j.exp) != ids + n) m->early->finish(j);
        const int state = j.state.load(std::memory_order_acquire);
        if (state < 2) { k++; continue; }
        auto &sl = m->cache[j.slot];
        sl.loading = false;
        const uint8_t pool = m->dual_cache ? m->layer_pool[j.layer] : 0u;
        const uint32_t local = j.slot - m->pool_base[pool];
        if (state == 2) {
            ((int32_t *)m->gpu_slot_of.contents)[j.layer * 128 + (int)j.exp] = (int32_t)local;
        } else {  // failed: forget it, and let a miss read it again
            m->slot_of[j.layer][j.exp] = -1;
            sl.layer = sl.exp = -1;
            if (m->cache_policy == 2) { m->arc[pool].remove_slot(local, false); m->arc[pool].free_slots.push_back(local); }
        }
        live.erase(live.begin() + (long)k);
    }
}

static uint64_t ensure_experts(ink_model *m, int layer, const uint32_t *eids, int count, uint32_t slot_map[128],
                               uint64_t keep_pin1 = 0, uint64_t keep_pin2 = 0, uint64_t *out_pin_gen = nullptr,
                               __strong id<MTLIOCommandBuffer> *out_iocb = nullptr,
                               const int *belady_dist = nullptr, bool early = false) {
    if (!early) publish_early_reads(m, layer, eids, count);
    if (out_iocb) *out_iocb = nil;
    const bool use_arc = (m->cache_policy == 2);
    const bool pure_lru = (m->cache_policy == 0);
    const bool is_scan = (belady_dist != nullptr);
    ++m->pin_gen;
    if (out_pin_gen) *out_pin_gen = m->pin_gen;
    if (!is_scan && !use_arc && (++m->freq_ops & 4095u) == 0) {
        for (int i = 0; i < N_LAYERS; i++) for (int j = 0; j < 128; j++) m->exp_freq[i][j] >>= 1;
    }
    const uint8_t pool = m->dual_cache ? m->layer_pool[layer] : 0u;
    const uint32_t pbase = m->pool_base[pool];
    const uint32_t pend = pbase + m->pool_slots[pool];
    const uint64_t pstride = m->cache_stride_for(layer);
    id<MTLBuffer> pbuf_dst = m->cache_buf_for(layer);
    ArcPool &ap = m->arc[pool];
    uint32_t misses[128];
    int nmiss = 0;
    bool seen[128] = {false};
    for (int k = 0; k < count; k++) {
        uint32_t e = eids[k];
        if (e >= 128 || seen[e]) continue;
        seen[e] = true;
        if (m->predictor && !is_scan && !early) m->predictor->used[(size_t)layer * 128u + e] = 1;
        if (!is_scan && !early) {
            if (m->exp_freq[layer][e] < 65535u) m->exp_freq[layer][e]++;
            m->exp_total[layer][e]++;
            m->profile_decode_ops++;
        }
        int32_t cs = m->slot_of[layer][e];
        if (cs >= 0) {
            m->cache[cs].pin_gen = m->pin_gen;
            m->cache[cs].lru = ++m->lru_clock;
            uint32_t local_slot = (uint32_t)(cs - (int32_t)pbase);
            if (use_arc) ap.touch(local_slot, is_scan);
            slot_map[e] = local_slot;
            m->stat_hits++;
        } else {
            misses[nmiss++] = e;
        }
    }
    if (nmiss == 0) return 0;

    auto is_pinned_cs = [&](uint32_t cs) -> bool {
        uint64_t pg = m->cache[cs].pin_gen;
        return m->cache[cs].loading || pg == m->pin_gen || (keep_pin1 && pg == keep_pin1) || (keep_pin2 && pg == keep_pin2);
    };
    auto oldest_unpinned = [&](const ArcPool::DList &L) -> int32_t {
        for (int32_t n = L.head; n >= 0; n = ap.s_next[n]) {
            if (!is_pinned_cs(pbase + (uint32_t)n)) return n;
        }
        return -1;
    };

    const Layer &l = m->L[layer];
    const uint64_t gu_bytes = l.gate_up.row_bytes() * l.gate_up.rows();
    const uint64_t dn_bytes = l.down.row_bytes() * l.down.rows();
    uint32_t victims[128];
    uint64_t max_gpu_wait = 0;
    for (int k = 0; k < nmiss; k++) {
        uint32_t e = misses[k];
        const uint16_t key = (uint16_t)(layer * 128 + (int)e);
        uint32_t victim = pbase;
        if (use_arc) {
            bool to_t2 = false, from_b2 = false;
            if (!is_scan && ap.ghost_of[key] >= 0) {
                int32_t g = ap.ghost_of[key];
                uint8_t gl = ap.g_list[g];
                if (gl == 1) {
                    uint32_t delta = (ap.b1.count >= ap.b2.count) ? 1u : (ap.b2.count / std::max<uint32_t>(1u, ap.b1.count));
                    ap.target_t1 = std::min<uint32_t>(ap.cap, ap.target_t1 + delta);
                } else {
                    uint32_t delta = (ap.b2.count >= ap.b1.count) ? 1u : (ap.b1.count / std::max<uint32_t>(1u, ap.b2.count));
                    ap.target_t1 = ap.target_t1 > delta ? ap.target_t1 - delta : 0u;
                    from_b2 = true;
                }
                ap.drop_ghost(g);
                to_t2 = true;
            }
            if (!ap.free_slots.empty()) {
                uint32_t ls = ap.free_slots.back(); ap.free_slots.pop_back();
                victim = pbase + ls;
                ap.insert_slot(ls, key, to_t2, is_scan);
            } else if (is_scan) {
                // Belady optimal prefill eviction, tie-breaking to evict T1 scan slots before T2 hot decode slots.
                // With keep_hot, layers that tie give up the experts a reply needs least.
                int best_dist = -2000000000;
                uint32_t best_t = 3u;
                float best_v = INFINITY;
                uint64_t best_lru = UINT64_MAX;
                for (uint32_t cs = pbase; cs < pend; cs++) {
                    if (is_pinned_cs(cs)) continue;
                    const auto &c = m->cache[cs];
                    const uint64_t gpu_done_now = (c.gpu_done > 0 && m->gpu_ev) ? m->gpu_ev.signaledValue : UINT64_MAX;
                    const bool busy = (c.gpu_done > gpu_done_now);
                    int d = busy ? -2000000 + belady_dist[c.layer] : belady_dist[c.layer];
                    uint32_t ls = cs - pbase;
                    uint32_t tier = (ap.s_list[ls] == 1 && ap.s_scan[ls]) ? 0u : (ap.s_list[ls] == 1 ? 1u : 2u);
                    if (m->keep_hot) tier = 0u;
                    const float v = m->keep_hot && c.layer >= 0 ? m->reply_value[(size_t)c.layer * 128u + (size_t)c.exp] : 0.f;
                    if (d > best_dist || (d == best_dist && (tier < best_t || (tier == best_t &&
                        (v < best_v || (v == best_v && c.lru < best_lru)))))) {
                        best_dist = d; best_t = tier; best_v = v; best_lru = c.lru; victim = cs;
                    }
                }
                uint32_t ls = victim - pbase;
                ap.remove_slot(ls, /*record_ghost=*/false);
                ap.insert_slot(ls, key, /*to_t2=*/false, /*is_scan=*/true);
            } else {
                int32_t ls = -1;
                bool pick_t1 = (ap.t1.count > 0) && (ap.t1.count > ap.target_t1 || (from_b2 && ap.t1.count == ap.target_t1));
                if (pick_t1) { ls = oldest_unpinned(ap.t1); if (ls < 0) ls = oldest_unpinned(ap.t2); }
                else         { ls = oldest_unpinned(ap.t2); if (ls < 0) ls = oldest_unpinned(ap.t1); }
                if (ls < 0) ls = 0;
                victim = pbase + (uint32_t)ls;
                ap.remove_slot((uint32_t)ls, /*record_ghost=*/true);
                ap.insert_slot((uint32_t)ls, key, to_t2, /*is_scan=*/false);
            }
        } else {
            int best_dist = -2000000000;
            uint32_t best_freq = UINT32_MAX;
            uint64_t best_lru = UINT64_MAX;
            for (uint32_t cs = pbase; cs < pend; cs++) {
                const auto &c = m->cache[cs];
                if (is_pinned_cs(cs)) continue;
                if (c.layer < 0) { victim = cs; break; }
                if (belady_dist) {
                    const uint64_t gpu_done_now = (c.gpu_done > 0 && m->gpu_ev) ? m->gpu_ev.signaledValue : UINT64_MAX;
                    const bool busy = (c.gpu_done > gpu_done_now);
                    int d = busy ? -2000000 + belady_dist[c.layer] : belady_dist[c.layer];
                    uint32_t f = pure_lru ? 0u : (uint32_t)m->exp_freq[c.layer][c.exp];
                    if (d > best_dist || (d == best_dist && (f < best_freq || (f == best_freq && c.lru < best_lru)))) {
                        best_dist = d; best_freq = f; best_lru = c.lru; victim = cs;
                    }
                } else {
                    uint32_t f = pure_lru ? 0u : (uint32_t)m->exp_freq[c.layer][c.exp];
                    if (f < best_freq || (f == best_freq && c.lru < best_lru)) {
                        best_freq = f; best_lru = c.lru; victim = cs;
                    }
                }
            }
        }
        auto &sl = m->cache[victim];
        if (sl.gpu_done > max_gpu_wait) max_gpu_wait = sl.gpu_done;
        int32_t *gso = m->gpu_slot_of ? (int32_t *)m->gpu_slot_of.contents : nullptr;
        if (sl.layer >= 0) {
            m->slot_of[sl.layer][sl.exp] = -1;
            if (gso) gso[sl.layer * 128 + sl.exp] = -1;
        }
        sl.layer = (int16_t)layer; sl.exp = (int16_t)e; sl.lru = ++m->lru_clock; sl.pin_gen = m->pin_gen; sl.gpu_done = 0;
        sl.loading = sl.early = early;
        m->slot_of[layer][e] = (int32_t)victim;
        uint32_t local_slot = victim - pbase;
        slot_map[e] = local_slot;
        victims[k] = local_slot;
        if (early) {
            auto j = std::make_shared<EarlyReader::Job>();
            j->fd = m->io_fd; j->dst = (uint8_t *)pbuf_dst.contents + (uint64_t)local_slot * pstride;
            j->off = m->sidecar_layer_off[layer] + (uint64_t)e * m->sidecar_stride[layer]; j->len = (size_t)m->sidecar_blob[layer];
            j->layer = layer; j->exp = e; j->slot = victim;
            m->early->add(std::move(j));
            m->stat_early++;
            continue;
        }
        if (gso) gso[layer * 128 + e] = (int32_t)local_slot;
        m->stat_misses++;
    }
    if (early) return 0;
    uint64_t sig = ++m->io_ev_val;
    if (m->ssd_pool) {
        uint8_t *buf_base = (uint8_t *)pbuf_dst.contents;
        const size_t piece_sz = (nmiss >= 4) ? (2048ull << 10) : (512ull << 10);
        std::vector<SsdPool::Piece> job;
        job.reserve((size_t)nmiss * 6u);
        auto push_span = [&](uint8_t *dst, uint64_t off, uint64_t len) {
            for (uint64_t p = 0; p < len; p += piece_sz) {
                job.push_back(SsdPool::Piece{m->io_fd, dst + p, off + p, (size_t)std::min<uint64_t>(piece_sz, len - p)});
            }
            m->stat_io_bytes += len;
        };
        for (int k = 0; k < nmiss; k++) {
            uint32_t e = misses[k], local_slot = victims[k];
            uint8_t *dst = buf_base + (uint64_t)local_slot * pstride;
            if (m->has_sidecar) {
                const uint64_t src_off = m->sidecar_layer_off[layer] + (uint64_t)e * m->sidecar_stride[layer];
                push_span(dst, src_off, m->sidecar_blob[layer]);
            } else {
                push_span(dst, l.gate_up.file_off() + (uint64_t)e * gu_bytes, gu_bytes);
                push_span(dst + m->dn_off, l.down.file_off() + (uint64_t)e * dn_bytes, dn_bytes);
            }
        }
        std::atomic<uint32_t> *spin_ptr = m->spin_buf ? (std::atomic<uint32_t> *)m->spin_buf.contents : nullptr;
        m->ssd_pool->submit(std::move(job), m->io_ev, sig, m->gpu_ev, max_gpu_wait, spin_ptr);
        return sig;
    }
    id<MTLIOCommandBuffer> iocb = [m->io_queue commandBuffer];
    if (max_gpu_wait > 0 && m->gpu_ev) [iocb waitForEvent:m->gpu_ev value:max_gpu_wait];
    for (int k = 0; k < nmiss; k++) {
        uint32_t e = misses[k], local_slot = victims[k];
        const uint64_t dst_base = (uint64_t)local_slot * pstride;
        if (m->has_sidecar) {
            const uint64_t src_off = m->sidecar_layer_off[layer] + (uint64_t)e * m->sidecar_stride[layer];
            [iocb loadBuffer:pbuf_dst offset:(NSUInteger)dst_base size:(NSUInteger)m->sidecar_blob[layer]
                sourceHandle:m->io_file sourceHandleOffset:(NSUInteger)src_off];
            m->stat_io_bytes += m->sidecar_blob[layer];
        } else {
            [iocb loadBuffer:pbuf_dst offset:(NSUInteger)dst_base size:(NSUInteger)gu_bytes
                sourceHandle:m->io_file sourceHandleOffset:(NSUInteger)(l.gate_up.file_off() + (uint64_t)e * gu_bytes)];
            [iocb loadBuffer:pbuf_dst offset:(NSUInteger)(dst_base + m->dn_off) size:(NSUInteger)dn_bytes
                sourceHandle:m->io_file sourceHandleOffset:(NSUInteger)(l.down.file_off() + (uint64_t)e * dn_bytes)];
            m->stat_io_bytes += gu_bytes + dn_bytes;
        }
    }
    [iocb signalEvent:m->io_ev value:sig];
    [iocb commit];
    if (out_iocb) *out_iocb = iocb;
    return sig;
}

// Estimate each expert's share of the next reply's routing from recent prompt tokens, plus what replies used so far (this
// process and the saved profile). Replies count as much as the prompt once there are a few thousand tokens of them.
// The current pass may still be adding to heat_buf, which is fine for an estimate.
static void update_reply_value(ink_model *m) {
    const size_t n = N_LAYERS * 128;
    const uint32_t *now = (const uint32_t *)m->heat_buf.contents;
    const uint64_t *decoded = &m->exp_total[0][0];
    double prompt = 0, replies = 0;
    for (size_t k = 0; k < n; k++) { prompt += m->heat[k] + now[k]; replies += m->reply_prior[k] + (double)decoded[k]; }
    const double wp = 1.0 / std::max(prompt, 1.0), wr = 1.0 / (replies + 200000.0);   // about 200 uses per token
    for (size_t k = 0; k < n; k++)
        m->reply_value[k] = (float)((m->heat[k] + now[k]) * wp + (m->reply_prior[k] + (double)decoded[k]) * wr);
}

// Resize the expert cache between requests. Shrinking keeps the experts replies need most, moves them to the front of the
// mapping and gives the rest of its pages back; growing leaves the new slots empty for later passes to fill.
// Returns the bytes given back (negative when growing), or 0 if nothing changed.
int64_t ink_model_resize_cache(ink_model *m, uint64_t bytes) {
    if (!m || !m->cache_map || m->cache_policy != 2) return 0;
    const uint32_t old_n = m->cache_slots, full = m->cache_slots_full;
    // Passes load one layer ahead, so they need two layers' experts at once.
    const uint32_t n = (uint32_t)std::min<uint64_t>(full, std::max<uint64_t>(std::min<uint32_t>(256, full), bytes / m->slot_stride));
    if (n == old_n) return 0;
    if (m->early) for (auto &j : m->early->live) m->early->finish(*j);
    publish_early_reads(m);
    if (m->ssd_pool) m->ssd_pool->wait_val(m->io_ev_val);
    ArcPool &ap = m->arc[0];
    struct Kept { uint32_t slot; bool t2; };
    std::vector<Kept> kept;   // the next to evict comes first
    for (int32_t s = ap.t1.head; s >= 0; s = ap.s_next[s]) kept.push_back({(uint32_t)s, false});
    for (int32_t s = ap.t2.head; s >= 0; s = ap.s_next[s]) kept.push_back({(uint32_t)s, true});
    if (m->keep_hot) {
        update_reply_value(m);
        std::stable_sort(kept.begin(), kept.end(), [&](const Kept &a, const Kept &b) {
            const auto &x = m->cache[a.slot], &y = m->cache[b.slot];
            return m->reply_value[(size_t)x.layer * 128u + (size_t)x.exp] < m->reply_value[(size_t)y.layer * 128u + (size_t)y.exp];
        });
    }
    int32_t *gso = (int32_t *)m->gpu_slot_of.contents;
    const size_t drop = kept.size() > n ? kept.size() - n : 0;
    for (size_t k = 0; k < drop; k++) {
        auto &c = m->cache[kept[k].slot];
        m->slot_of[c.layer][c.exp] = -1;
        gso[c.layer * 128 + c.exp] = -1;
        c = ink_model::CacheSlot{-1, -1, 0, 0, 0, false, false};
    }
    kept.erase(kept.begin(), kept.begin() + (long)drop);
    std::vector<uint8_t> used(std::max(n, old_n), 0);
    for (const auto &k : kept) used[k.slot] = 1;
    uint32_t to = 0;
    for (auto &k : kept) {
        if (k.slot < n) continue;
        while (used[to]) to++;
        memcpy(m->cache_map + (uint64_t)to * m->slot_stride, m->cache_map + (uint64_t)k.slot * m->slot_stride, m->slot_stride);
        m->cache[to] = m->cache[k.slot];
        m->slot_of[m->cache[to].layer][m->cache[to].exp] = (int32_t)to;
        gso[m->cache[to].layer * 128 + m->cache[to].exp] = (int32_t)to;
        used[to] = 1; used[k.slot] = 0;
        k.slot = to;
    }
    const size_t len = (size_t)align_up((uint64_t)n * m->slot_stride, (uint64_t)getpagesize());
    const size_t old_len = m->cache_buf.length;
    @autoreleasepool {
        id<MTLBuffer> was = m->cache_buf;
        id<MTLBuffer> now = [m->dev newBufferWithBytesNoCopy:m->cache_map length:len options:MTLResourceStorageModeShared deallocator:nil];
        if (!now) { fprintf(stderr, "ink: cannot resize the expert cache\n"); abort(); }
        if (@available(macOS 26.0, *)) {
            if (m->m_res4) {
                id<MTLResidencySet> rs = m->m_res4;
                [rs removeAllocation:was];
                [rs addAllocation:now];
                [rs commit];
            }
        }
        m->cache_buf = now;
        was = nil;
    }
    if (len < old_len && mmap(m->cache_map + len, old_len - len, PROT_READ | PROT_WRITE,
                              MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED)
        perror("ink: giving back expert cache memory");
    m->cache.resize(n, ink_model::CacheSlot{-1, -1, 0, 0, 0, false, false});
    m->cache_slots = m->pool_slots[0] = n;
    m->cache_bytes_total = (uint64_t)n * m->slot_stride;
    ap.init(n);
    ap.free_slots.clear();
    for (uint32_t s = n; s-- > 0;) if (!used[s]) ap.free_slots.push_back(s);
    for (const auto &k : kept)
        ap.insert_slot(k.slot, (uint16_t)(m->cache[k.slot].layer * 128 + m->cache[k.slot].exp), k.t2, false);
    return (int64_t)old_len - (int64_t)len;
}

// Metal 4 queues refuse all further work after a GPU error, such as running out of memory. Start over with a new one.
void ink_model_recover_gpu(ink_model *m) {
    if (!m || !m->q4) return;
    if (m->early) for (auto &j : m->early->live) m->early->finish(*j);
    publish_early_reads(m);
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            if (m->m_res4) [(id<MTL4CommandQueue>)m->q4 removeResidencySet:(id<MTLResidencySet>)m->m_res4];
        }
        m->has_mtl4 = false;
        m->q4 = nil; m->m_res4 = nil; m->at4 = nil;
        m->cb4[0] = m->cb4[1] = m->alloc4[0] = m->alloc4[1] = nil;
        init_mtl4(m);
    }
}

uint64_t ink_model_cache_bytes(const ink_model *m, uint64_t *full) {
    if (full) *full = m && m->cache_map ? (uint64_t)m->cache_slots_full * m->slot_stride : 0;
    return m && m->cache_map ? m->cache_bytes_total : 0;
}

// Start a reply with the cache ordered by value: the least valuable tenth on probation (T1), the rest protected (T2).
static void order_cache_for_reply(ink_model *m) {
    for (int pool = 0; pool < (m->dual_cache ? 2 : 1); pool++) {
        ArcPool &ap = m->arc[pool];
        const uint32_t base = m->pool_base[pool];
        std::vector<std::pair<float, uint32_t>> order;
        for (uint32_t s = 0; s < m->pool_slots[pool]; s++) {
            const auto &c = m->cache[base + s];
            if (c.layer >= 0 && ap.s_list[s]) order.push_back({m->reply_value[(size_t)c.layer * 128u + (size_t)c.exp], s});
        }
        std::sort(order.begin(), order.end());
        const size_t probation = order.size() / 10;
        for (size_t i = 0; i < order.size(); i++) {
            const uint32_t s = order[i].second;
            const uint16_t key = ap.s_key[s];
            ap.remove_slot(s, /*record_ghost=*/false);
            ap.insert_slot(s, key, /*to_t2=*/i >= probation, /*is_scan=*/false);
        }
        ap.target_t1 = (uint32_t)probation;
    }
}

static uint64_t compute_model_hash(const gguf_file *f) {
    uint64_t h = 14695981039346656037ull;
    auto mix_bytes = [&](const void *p, size_t n) {
        const uint8_t *b = (const uint8_t *)p;
        for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    };
    mix_bytes(&f->size, sizeof f->size);
    mix_bytes(&f->n_tensors, sizeof f->n_tensors);
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        const gguf_tensor *t = &f->tensors[i];
        mix_bytes(t->name, strlen(t->name));
        mix_bytes(&t->type, sizeof t->type);
        mix_bytes(t->ne, sizeof t->ne);
        mix_bytes(&t->offset, sizeof t->offset);
        mix_bytes(&t->size, sizeof t->size);
    }
    return h;
}

static bool ensure_io_queue(ink_model *m, char *err, size_t errlen) {
    if (m->io_queue) return true;
    NSError *e = nil;
    MTLIOCommandQueueDescriptor *qd = [MTLIOCommandQueueDescriptor new];
    qd.type = MTLIOCommandQueueTypeConcurrent;
    qd.priority = MTLIOPriorityHigh;
    m->io_queue = [m->dev newIOCommandQueueWithDescriptor:qd error:&e];
    if (!m->io_queue) {
        if (err && errlen) snprintf(err, errlen, "MTLIOCommandQueue failed: %s", e.localizedDescription.UTF8String);
        return false;
    }
    return true;
}

static int parse_dense_env(void) {
    const char *e = getenv("INK_DENSE");
    if (!e || !e[0]) return 0;
    if (!strcmp(e, "off") || !strcmp(e, "none") || !strcmp(e, "raw") || !strcmp(e, "0")) return -1;
    if (!strcmp(e, "q8") || !strcmp(e, "8")) return 8;
    if (!strcmp(e, "q6") || !strcmp(e, "6")) return 6;
    if (!strcmp(e, "q4") || !strcmp(e, "4")) return 4;
    if (!strcmp(e, "q3") || !strcmp(e, "3")) return 3;
    if (!strcmp(e, "t3")) return INK_DENSE_T3;
    if (!strcmp(e, "s2")) return INK_DENSE_S2;
    return 0;
}

static bool map_repack_sidecar(ink_model *m, const std::string &sc_path, size_t page,
                               int want_dense_bits, bool *out_hdr_matched) {
    if (out_hdr_matched) *out_hdr_matched = false;
    int sfd = open(sc_path.c_str(), O_RDONLY);
    if (sfd < 0) return false;
    Inkx2Header hdr{};
    struct stat st{};
    bool ok = false;
    if (fstat(sfd, &st) == 0 && (size_t)st.st_size > sizeof hdr &&
        pread_all(sfd, &hdr, sizeof hdr, 0) &&
        (memcmp(hdr.magic, "INKX0002", 8) == 0 || is_inkx3(hdr.magic)) &&
        hdr.gguf_size == m->f.size) {
        if (is_inkx3(hdr.magic)) {
            Inkx3Header hdr3{};
            if (!pread_all(sfd, &hdr3, sizeof hdr3, 0) || hdr3.expert_fmt > 2u ||
                (hdr3.top_k >= 1u && hdr3.top_k <= (uint32_t)TOP_K && hdr3.top_k != m->top_k)) {
                close(sfd);
                return false;
            }
            m->tq15_interleaved = hdr3.expert_fmt == 2u;
        }
        uint32_t hfmt = hdr.dense_fmt <= DENSE_S2 ? hdr.dense_fmt : 0;
        uint32_t wfmt = dense_fmt_of(want_dense_bits);
        if (out_hdr_matched) *out_hdr_matched = (want_dense_bits == 0 || hfmt == wfmt);
        size_t rlen = ((size_t)st.st_size + page - 1) / page * page;
        void *base = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, sfd, 0);
        if (base != MAP_FAILED) {
            id<MTLBuffer> rbuf = [m->dev newBufferWithBytesNoCopy:base length:rlen
                                                          options:MTLResourceStorageModeShared deallocator:nil];
            if (rbuf) {
                m->repack_fd = sfd;
                m->repack_base = base;
                m->repack_size = (size_t)st.st_size;
                m->repack_buf = rbuf;
                m->has_repack_moe = true;
                m->has_sidecar = true;
                for (int i = 0; i < N_LAYERS; i++) {
                    Layer &l = m->L[i];
                    l.rp_exp_stride = hdr.expert_stride[i];
                    l.gate_up.rp_off = hdr.layer_off[i];
                    l.down.rp_off = hdr.layer_off[i] + hdr.dn_off;
                }
                if (want_dense_bits == 0 || hfmt == wfmt) {
                    m->dense_repack_buf = rbuf;
                    m->has_repack_dense = true;
                    m->dense_in_ram = false;
                    m->repack_dense_fmt = hfmt;
                    for (int i = 0; i < N_LAYERS; i++) {
                        Layer &l = m->L[i];
                        T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
                        for (int d = 0; d < 9; d++)
                            if (dptrs[d]->t && hdr.dense_bytes[i][d] > 0) dptrs[d]->rp_off = hdr.dense_off[i][d];
                    }
                    mark_dense_scales(m);
                }
                sfd = -1;
                ok = true;
            } else {
                munmap(base, (size_t)st.st_size);
            }
        }
    }
    if (sfd >= 0) close(sfd);
    return ok;
}

ink_model *ink_model_open_ex(const char *path, const ink_model_opts *opts, char *err, size_t errlen) {
    @autoreleasepool {
        int dense_bits = (opts && opts->dense_bits != 0) ? opts->dense_bits : parse_dense_env();
        if (dense_bits != 0 && dense_bits != -1 && dense_bits != 8 && dense_bits != 6 && dense_bits != 4 && dense_bits != 3 && dense_bits != INK_DENSE_T3 && dense_bits != INK_DENSE_S2) {
            snprintf(err, errlen, "unsupported dense_bits=%d (expected 0, -1, 8, 6, 4, 3, INK_DENSE_T3 or INK_DENSE_S2)", dense_bits);
            return nullptr;
        }
        const bool auto_pack = (opts && opts->auto_pack) || (getenv("INK_AUTO_PACK") && atoi(getenv("INK_AUTO_PACK")) != 0);
        const bool no_sidecar = (getenv("INK_NO_SIDECAR") != nullptr) || (dense_bits < 0);
        ink_model *m = new ink_model();
        if (gguf_open(&m->f, path, err, errlen) != 0) { delete m; return nullptr; }
        if (!load_layout(m, err, errlen)) { ink_model_close(m); return nullptr; }
        m->model_hash = compute_model_hash(&m->f);
        m->dev = MTLCreateSystemDefaultDevice();
        if (!m->dev) { snprintf(err, errlen, "no Metal device"); ink_model_close(m); return nullptr; }
        m->has_neural_accel = [m->dev supportsFamily:(MTLGPUFamily)1010]; // MTLGPUFamilyApple10 (M5+)
        int ram_mb = getenv("INK_RAM_MB") ? atoi(getenv("INK_RAM_MB")) : 0;
        const int cache_mb = getenv("INK_CACHE_MB") ? atoi(getenv("INK_CACHE_MB")) : 0;
        const char *sc_opt = (opts && opts->sidecar && opts->sidecar[0]) ? opts->sidecar : getenv("INK_SIDECAR");
        // Auto-enable SSD streaming when the GGUF exceeds Metal's maxBufferLength (e.g. 4 GiB on 8 GB MacBook Neo)
        // or 90% of recommendedMaxWorkingSetSize so ink works out of the box with zero env vars.
        if (ram_mb == 0 && cache_mb == 0) {
            const uint64_t max_buf = (uint64_t)m->dev.maxBufferLength;
            const uint64_t ws = (uint64_t)m->dev.recommendedMaxWorkingSetSize;
            if ((max_buf > 0 && m->f.size > max_buf) || (ws > 0 && m->f.size > ws * 9 / 10)) {
                // On 8 GB Macs (ws ~ 5.3 GiB), keep phys_footprint <= ~4.2 GiB to avoid macOS swap thrashing.
                uint64_t headroom = (ws <= (6144ull << 20)) ? (1312ull << 20) : (512ull << 20);
                uint64_t target = ws > headroom ? (ws - headroom) : (ws * 7 / 10);
                ram_mb = (int)std::max<uint64_t>(2048, target >> 20);
            }
        }
        if (ram_mb > 0 && opts && opts->reserve_mb > 0) {
            // A 4 GiB budget plus a 0.7 GiB drafter makes an 8 GB Mac swap, which costs far more than extra misses.
            const int half = (int)(NSProcessInfo.processInfo.physicalMemory >> 21);
            const int fit = std::max(half, ram_mb) - opts->reserve_mb;
            ram_mb = std::min(ram_mb, std::max(fit, 1));
        }
        if (ram_mb > 0 || cache_mb > 0) {
            if (!setup_streaming(m, path, ram_mb, cache_mb, dense_bits, sc_opt, no_sidecar, auto_pack, err, errlen)) {
                ink_model_close(m); return nullptr;
            }
        }
        if (!m->streaming) {
            size_t page = (size_t)getpagesize();
            size_t len = (m->f.size + page - 1) / page * page;
            m->resident_bytes = m->f.size;
            m->weights = [m->dev newBufferWithBytesNoCopy:(void *)m->f.base length:len
                                                  options:MTLResourceStorageModeShared deallocator:nil];
            if (!m->weights) { snprintf(err, errlen, "cannot wrap %zu-byte file as a Metal buffer", len); ink_model_close(m); return nullptr; }
            std::string sc_path = (sc_opt && sc_opt[0]) ? std::string(sc_opt) : (std::string(path) + ".inkx");
            if (!no_sidecar) {
                bool matched = false;
                bool mapped = map_repack_sidecar(m, sc_path, page, dense_bits, &matched);
                if (auto_pack && (!mapped || !matched)) {
                    // Release old mapping if dense_fmt changed, rebuild sidecar atomically, and remap.
                    m->dense_repack_buf = nil;
                    m->repack_buf = nil;
                    if (m->repack_base) { munmap(m->repack_base, m->repack_size); m->repack_base = nullptr; }
                    if (m->repack_fd >= 0) { close(m->repack_fd); m->repack_fd = -1; }
                    m->has_repack_moe = m->has_repack_dense = m->has_sidecar = false;
                    int pack_bits = dense_bits > 0 ? dense_bits : 8;
                    if (ink_pack_sidecar_ex(path, sc_path.c_str(), pack_bits, err, errlen) != 0) {
                        ink_model_close(m); return nullptr;
                    }
                    map_repack_sidecar(m, sc_path, page, dense_bits, &matched);
                }
            }
            // If explicit dense repacking was requested and not already satisfied by a matching sidecar,
            // repack dense on the fly in RAM (~190-330 ms parallelized across CPU cores, zero extra disk space).
            if (!m->has_repack_dense && dense_bits > 0) {
                uint32_t wfmt = dense_fmt_of(dense_bits);
                if (!repack_dense_in_memory(m, wfmt, err, errlen)) { ink_model_close(m); return nullptr; }
            }
            // Compact mmap-resident mode: when a sidecar already supplies all repacked dense + MoE weights,
            // drop the dead multi-GB raw GGUF Metal mapping (keeping only ~63 MiB of norms/convs/routers in
            // m->weights, a clean page-aligned mmap slice of Q6_K lm_head for zero-stall GPU shortlist, and
            // streaming token_embd from fd). Cuts Neo-2GB Metal working set from 4.78 GB -> ~2.1 GiB,
            // keeping Metal 4 active and leaving ample headroom for DFlash2-QAT on 8 GB Macs.
            const uint64_t ws = (uint64_t)m->dev.recommendedMaxWorkingSetSize;
            const bool want_compact = m->has_repack_moe && m->has_repack_dense && !getenv("INK_NO_COMPACT_GGUF") &&
                (m->is_pruned || (ws > 0 && (ws <= (6144ull << 20) || (m->f.size + m->repack_size) > ws * 6 / 10)));
            if (want_compact) {
                const bool use_stream_embd = (getenv("INK_NO_STREAM_EMBD") == nullptr);
                const bool ok_lm_stream = (m->lm_head.t->type == GGUF_TYPE_Q6_K || m->lm_head.t->type == GGUF_TYPE_Q8_0) &&
                                          ((size_t)m->lm_head.rows() % 4 == 0) && ((size_t)m->lm_head.cols() % 256 == 0);
                // Prefer a clean page-aligned mmap slice of lm_head (~380 MB Q6_K, 0 dirty RAM, 0.08 ms GPU cand)
                // over CPU pread streaming unless INK_STREAM_LM=1 is explicitly requested.
                bool mapped_lm_slice = false;
                if (m->lm_head.t->type == GGUF_TYPE_Q6_K && !getenv("INK_STREAM_LM")) {
                    size_t lm_p0 = (size_t)m->lm_head.file_off() & ~(page - 1);
                    size_t lm_delta = (size_t)m->lm_head.file_off() - lm_p0;
                    size_t lm_mlen = (lm_delta + (size_t)m->lm_head.t->size + page - 1) / page * page;
                    void *lbase = mmap(nullptr, lm_mlen, PROT_READ, MAP_PRIVATE, m->f.fd, (off_t)lm_p0);
                    if (lbase != MAP_FAILED) {
                        id<MTLBuffer> lbuf = [m->dev newBufferWithBytesNoCopy:lbase length:lm_mlen
                                                                      options:MTLResourceStorageModeShared deallocator:nil];
                        if (lbuf) {
                            m->lm_head_mmap = lbase;
                            m->lm_head_mmap_len = lm_mlen;
                            m->lm_head_buf = lbuf;
                            m->lm_head.res_off = lm_delta;
                            mapped_lm_slice = true;
                        } else {
                            munmap(lbase, lm_mlen);
                        }
                    }
                }
                const bool use_stream_lm = !mapped_lm_slice && ok_lm_stream && !getenv("INK_NO_STREAM_LM") && !getenv("INK_NO_LM_SHORTLIST");
                if (use_stream_embd || use_stream_lm) {
                    m->embd_fd = open(path, O_RDONLY);
                    if (m->embd_fd >= 0) {
                        if (use_stream_embd) {
                            m->stream_embd = true;
                            m->embd_file_off = m->embd.file_off();
                            m->embd_row_bytes = m->embd.row_bytes();
                        }
                        if (use_stream_lm) {
                            m->stream_lm_head = true;
                            m->lm_head_file_off = m->lm_head.file_off();
                            m->lm_head_row_bytes = m->lm_head.row_bytes();
                            m->lm_nocache_fd = open(path, O_RDONLY);
                            if (m->lm_nocache_fd >= 0) fcntl(m->lm_nocache_fd, F_NOCACHE, 1);
                        }
                    }
                }
                std::vector<T *> res;
                collect_dense_tensors(m, res, m->stream_embd, /*skip_repack_dense=*/true, m->stream_lm_head || mapped_lm_slice);
                uint64_t cur_off = 0;
                for (T *tp : res) {
                    cur_off = align_up(cur_off, 64);
                    tp->res_off = cur_off;
                    cur_off += tp->t->size;
                }
                uint64_t w_bytes = align_up(cur_off, 4096);
                id<MTLBuffer> cw = [m->dev newBufferWithLength:(NSUInteger)w_bytes options:MTLResourceStorageModeShared];
                if (cw) {
                    uint8_t *dst = (uint8_t *)cw.contents;
                    for (T *tp : res) memcpy(dst + tp->res_off, m->f.base + tp->t->offset, (size_t)tp->t->size);
                    if (m->stream_lm_head) {
                        build_lm_q2_from_fd(m, m->lm_nocache_fd >= 0 ? m->lm_nocache_fd : m->embd_fd, m->lm_head_file_off);
                    }
                    m->weights = cw;
                    m->resident_bytes = w_bytes + m->repack_size +
                        (m->dense_in_ram && m->dense_repack_buf ? (uint64_t)m->dense_repack_buf.length : 0ull) +
                        (m->lm_head_buf ? (uint64_t)m->lm_head_buf.length : 0ull) +
                        (m->lm_q2_buf ? (uint64_t)m->lm_q2_buf.length : 0ull);
                    if (m->f.base) { munmap((void *)m->f.base, m->f.size); m->f.base = nullptr; }
                    if (m->f.fd > 0) { close(m->f.fd); m->f.fd = -1; }
                } else {
                    for (T *tp : res) tp->res_off = tp->t->offset;
                    m->lm_head.res_off = m->lm_head.t->offset;
                    m->lm_head_buf = nil;
                    if (m->lm_head_mmap) { munmap(m->lm_head_mmap, m->lm_head_mmap_len); m->lm_head_mmap = nullptr; }
                    m->stream_embd = false;
                    m->stream_lm_head = false;
                    if (m->embd_fd >= 0) { close(m->embd_fd); m->embd_fd = -1; }
                    if (m->lm_nocache_fd >= 0) { close(m->lm_nocache_fd); m->lm_nocache_fd = -1; }
                }
            }
        }
        if (!m->is_dense_unrolled && m->L[0].gate_up.t->type == GGUF_TYPE_TQ1_5 && !m->has_repack_moe) {
            snprintf(err, errlen, "TQ1_5 model requires a packed .inkx sidecar (run: ink-tool pack %s --dense q3)", path);
            ink_model_close(m); return nullptr;
        }
        // Build 12 KB padded router_bias buffer ([N_LAYERS][128] FP32, -INFINITY for pruned slots e >= n_experts[i])
        if (m->is_pruned) {
            m->router_bias_buf = [m->dev newBufferWithLength:(NSUInteger)(N_LAYERS * 128 * sizeof(float))
                                                    options:MTLResourceStorageModeShared];
            if (m->router_bias_buf) {
                float *dst = (float *)m->router_bias_buf.contents;
                const uint8_t *wbase = (const uint8_t *)m->weights.contents;
                for (int i = 0; i < N_LAYERS; i++) {
                    const size_t boff = m->streaming ? (size_t)m->L[i].router_bias.res_off : (size_t)m->L[i].router_bias.off();
                    const float *src = (const float *)(wbase + boff);
                    uint32_t ne = m->n_experts[i];
                    for (uint32_t e = 0; e < 128; e++)
                        dst[i * 128 + e] = (e < ne) ? src[e] : -1e30f;
                }
            }
        }
        m->queue = [m->dev newCommandQueue];
        halve_routers(m);
        if (!build_pipelines(m, err, errlen)) { ink_model_close(m); return nullptr; }
        init_mtl4(m);
        return m;
    }
}

ink_model *ink_model_open(const char *path, char *err, size_t errlen) {
    return ink_model_open_ex(path, nullptr, err, errlen);
}

static void save_expert_profile(ink_model *m) {
    if (!m->streaming || m->profile_path.empty() || m->profile_decode_ops < PROFILE_MIN_USES ||
        m->profile_decode_ops == m->profile_saved_ops || getenv("INK_PROFILE_READONLY")) return;
    ExpertProfileFile out{};
    memcpy(out.magic, EXPERT_PROFILE_MAGIC, 8);
    out.hash = m->model_hash;
    double prior = 0;
    for (double v : m->reply_prior) prior += v;
    const double room = std::max(0.0, PROFILE_MAX_USES - (double)m->profile_decode_ops);
    const double keep = prior > room ? room / prior : 1.0;
    for (size_t k = 0; k < N_LAYERS * 128; k++)
        (&out.counts[0][0])[k] = (&m->exp_total[0][0])[k] + (m->reply_prior.empty() ? 0u : (uint64_t)(m->reply_prior[k] * keep));
    const std::string tmp = m->profile_path + "." + std::to_string(getpid()) + ".tmp";
    FILE *wf = fopen(tmp.c_str(), "wb");
    if (!wf) return;
    const bool wrote = fwrite(&out, sizeof out, 1, wf) == 1;
    if (fclose(wf) == 0 && wrote && rename(tmp.c_str(), m->profile_path.c_str()) == 0) m->profile_saved_ops = m->profile_decode_ops;
    else unlink(tmp.c_str());
}

void ink_model_close(ink_model *m) {
    if (!m) return;
    // Both background jobs read mappings owned by this model.
    if (m->read_ahead) dispatch_group_wait(m->read_ahead, DISPATCH_TIME_FOREVER);
    if (m->shortlist_build) dispatch_group_wait(m->shortlist_build, DISPATCH_TIME_FOREVER);
    save_expert_profile(m);
    if (@available(macOS 26.0, *)) {
        if (m->m_res4) {
            id<MTLResidencySet> rs = m->m_res4;
            if (m->q4) [(id<MTL4CommandQueue>)m->q4 removeResidencySet:rs];
        }
    }
    m->m_res4 = nil; m->at4 = nil; m->cb4[0] = m->cb4[1] = nil; m->alloc4[0] = m->alloc4[1] = nil; m->q4 = nil;
    m->sem4 = nil; m->has_mtl4 = false;
    m->lib = nil;
    delete m->early; m->early = nullptr;  // before the buffers it writes to
    delete m->predictor; m->predictor = nullptr;
    m->cache_buf = nil;
    m->cache_buf_lg = nil;
    if (m->cache_map) { munmap(m->cache_map, m->cache_map_len); m->cache_map = nullptr; }
    m->gpu_slot_of = nil;
    m->gpu_ev = nil;
    m->io_ev = nil;
    delete m->ssd_pool; m->ssd_pool = nullptr;
    m->spin_pso = nil; m->spin_buf = nil;
    if (m->io_fd >= 0) { close(m->io_fd); m->io_fd = -1; }
    m->io_queue = nil;
    m->io_file = nil;
    m->dense_repack_buf = nil;
    m->repack_buf = nil;
    m->pinned_moe_buf = nil;
    m->lm_q2_buf = nil;
    m->lm_head_buf = nil;
    if (m->lm_head_mmap) { munmap(m->lm_head_mmap, m->lm_head_mmap_len); m->lm_head_mmap = nullptr; }
    m->router_bias_buf = nil;
    if (m->embd_fd >= 0) { close(m->embd_fd); m->embd_fd = -1; }
    if (m->lm_nocache_fd >= 0) { close(m->lm_nocache_fd); m->lm_nocache_fd = -1; }
    if (m->repack_base) { munmap(m->repack_base, m->repack_size); m->repack_base = nullptr; }
    if (m->repack_fd >= 0) { close(m->repack_fd); m->repack_fd = -1; }
    m->weights = nil;
    gguf_close(&m->f);
    delete m;
}

static const char *dense_fmt_name(uint32_t f) { return f == 1 ? "q6" : f == 2 ? "q4" : f == 3 ? "q3" : f == DENSE_T3 ? "t3" : f == DENSE_S2 ? "s2" : "q8"; }
static NSString *k_mvs_rp(uint32_t f) { return f == 1 ? @"mvs_q6_rp" : f == 2 ? @"mvs_q4_rp" : f == 3 ? @"mvs_q3_rp" : @"mvs_q8_rp"; }
static NSString *k_mvs_b_rp(uint32_t f, uint32_t L) {
    if (f == 1) return L <= 4 ? @"mvs_b_q6_rp_4" : L <= 8 ? @"mvs_b_q6_rp_8" : @"mvs_b_q6_rp_16";
    if (f == 2) return L <= 4 ? @"mvs_b_q4_rp_4" : L <= 8 ? @"mvs_b_q4_rp_8" : @"mvs_b_q4_rp_16";
    if (f == 3) return L <= 4 ? @"mvs_b_q3_rp_4" : L <= 8 ? @"mvs_b_q3_rp_8" : @"mvs_b_q3_rp_16";
    return L <= 4 ? @"mvs_b_rp_4" : L <= 8 ? @"mvs_b_rp_8" : @"mvs_b_rp_16";
}

int ink_model_has_neural_accel(const ink_model *m) { return (m && m->has_neural_accel) ? 1 : 0; }

size_t ink_model_describe(const ink_model *m, char *out, size_t outlen) {
    uint64_t by_type[64] = {0};
    for (uint64_t i = 0; i < m->f.n_tensors; i++) {
        const gguf_tensor *t = &m->f.tensors[i];
        if (t->type < 64) by_type[t->type] += t->size;
    }
    char rptag[112] = "";
    if (m->is_dense_unrolled)
        snprintf(rptag, sizeof rptag, " (dense unrolled FF=%u%s)", m->dense_ff, m->dense_ffn_softcap ? ", softcap" : "");
    else if (m->has_repack_moe && m->has_repack_dense && !m->dense_in_ram)
        snprintf(rptag, sizeof rptag, " (repacked inkx2, dense=%s)", dense_fmt_name(m->repack_dense_fmt));
    else if (m->has_repack_moe && m->has_repack_dense)
        snprintf(rptag, sizeof rptag, " (repacked inkx2+in-ram dense=%s)", dense_fmt_name(m->repack_dense_fmt));
    else if (m->has_repack_dense)
        snprintf(rptag, sizeof rptag, " (in-ram dense=%s)", dense_fmt_name(m->repack_dense_fmt));
    int n = snprintf(out, outlen, "inkling2_loop: %llu tensors, %.2f GB file, %d layer visits, device %s%s\n",
                     (unsigned long long)m->f.n_tensors, m->f.size / 1e9, (int)m->schedule.size(), m->dev.name.UTF8String, rptag);
    for (int t = 0; t < 64 && n > 0 && (size_t)n < outlen; t++)
        if (by_type[t]) n += snprintf(out + n, outlen - n, "  %-8s %6.2f GB\n", gguf_type_name(t), by_type[t] / 1e9);
    if (m->streaming && n > 0 && (size_t)n < outlen) {
        n += snprintf(out + n, outlen - n, "  streaming: %u/24 layers pinned (%.2f GB) + %u-slot%s LRU cache (%.2f GB), source=%s%s%s\n",
                      m->n_pinned_layers, m->resident_bytes / 1e9, m->cache_slots,
                      m->dual_cache ? " dual" : "",
                      m->cache_bytes_total / 1e9,
                      m->has_repack_moe ? "inkx2 sidecar" : m->has_sidecar ? "inkx sidecar" : "gguf",
                      m->stream_embd ? ", embd=streamed" : "",
                      m->stream_lm_head ? ", lm=streamed" : "");
    }
    return n > 0 ? (size_t)n : 0;
}

size_t ink_memory_report(const ink_model *m, char *out, size_t outlen) {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    double phys_gb = 0.0;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) == KERN_SUCCESS)
        phys_gb = (double)vm.phys_footprint / (1024.0 * 1024.0 * 1024.0);
    int n = 0;
    if (m && m->streaming) {
        uint64_t tot = m->stat_hits + m->stat_misses;
        double hr = tot ? 100.0 * (double)m->stat_hits / (double)tot : 0.0;
        char dtag[32] = "";
        if (m->has_repack_dense) snprintf(dtag, sizeof dtag, ", dense=%s", dense_fmt_name(m->repack_dense_fmt));
        n = snprintf(out, outlen,
                     "memory: %.2f GiB phys_footprint (%.2f GB pinned + %.2f GB cache, %u/24 layers pinned, %s%s); "
                     "cache hits %llu/%llu (%.1f%%), SSD read %.1f MB\n",
                     phys_gb, m->resident_bytes / 1e9, m->cache_bytes_total / 1e9, m->n_pinned_layers,
                     m->has_sidecar ? "inkx" : "gguf", dtag,
                     (unsigned long long)m->stat_hits, (unsigned long long)tot, hr, m->stat_io_bytes / 1e6);
    } else {
        char rptag[64] = "";
        if (m && m->has_repack_moe && m->has_repack_dense && !m->dense_in_ram)
            snprintf(rptag, sizeof rptag, ", inkx2 dense=%s", dense_fmt_name(m->repack_dense_fmt));
        else if (m && m->has_repack_moe && m->has_repack_dense)
            snprintf(rptag, sizeof rptag, ", inkx2 + in-ram dense=%s", dense_fmt_name(m->repack_dense_fmt));
        else if (m && m->has_repack_dense)
            snprintf(rptag, sizeof rptag, ", in-ram dense=%s", dense_fmt_name(m->repack_dense_fmt));
        char tktag[24] = "";
        if (m && m->top_k != (uint32_t)TOP_K) snprintf(tktag, sizeof tktag, ", top_k=%u", m->top_k);
        n = snprintf(out, outlen, "memory: %.2f GiB phys_footprint (%s mmap resident%s%s%s%s)\n",
                     phys_gb, (m && !m->f.base) ? "compact" : "full", rptag, tktag,
                     (m && m->stream_embd) ? ", embd=streamed" : "",
                     (m && m->stream_lm_head) ? ", lm=streamed" : (m && m->lm_head_buf) ? ", lm=mmap" : "");
    }
    return n > 0 ? (size_t)n : 0;
}

// ---- INKX0002 kernel-order repacking helpers ----
namespace {
struct q8_step4_h    { _Float16 d[4][8]; uint32_t q[4][32][2]; };
struct q6_step4_h    { _Float16 d[4][8]; uint32_t qlo[4][32]; uint16_t qhi[4][32]; };
struct q4_step4_h    { _Float16 d[4][8]; _Float16 m[4][8]; uint32_t q[4][32]; };
struct q3_step4_h    { _Float16 d[4][8]; _Float16 m[4][8]; uint16_t ql[4][32]; uint8_t qh[4][32]; };
struct t3_unit_h     { _Float16 d[4]; uint16_t b[24][4]; };
struct s2_unit_h     { _Float16 d[4]; uint16_t b[16][4]; };
struct iq2_unit4_h   { _Float16 d[9][4]; uint32_t pad[2]; uint32_t q[9][4][8][2]; };
struct q2_unit2_h    { _Float16 d[9][4]; uint32_t pad[2]; uint32_t q[9][16]; };
struct iq4nl_unit2_h { _Float16 d[36][2]; uint32_t q[36][4][2]; };
struct q4k_sb4_h     { uint32_t hd[4][4]; uint32_t qs[4][16][2]; };
struct q5_unit2_h    { _Float16 d[36][2]; uint32_t qh[36][2]; uint32_t q[36][4][2]; };
struct tq15_gu_unit4_h { _Float16 d[18][4]; uint16_t b[18][12][4]; };
struct tq15_dn_unit4_h { _Float16 d[9][4]; uint32_t pad[2]; uint16_t b[9][12][4]; };
static_assert(sizeof(q8_step4_h) == 1088 && sizeof(q6_step4_h) == 832 && sizeof(q4_step4_h) == 640 &&
              sizeof(q3_step4_h) == 512 && sizeof(t3_unit_h) == 200 && sizeof(s2_unit_h) == 136 &&
              sizeof(iq2_unit4_h) == 2384 && sizeof(q2_unit2_h) == 656 &&
              sizeof(iq4nl_unit2_h) == 1296 && sizeof(q4k_sb4_h) == 576 && sizeof(q5_unit2_h) == 1584 &&
              sizeof(tq15_gu_unit4_h) == 1872 && sizeof(tq15_dn_unit4_h) == 944, "repack layout sizes");

uint64_t dense_tile_bytes(uint32_t dense_fmt) {
    return dense_fmt == DENSE_T3 ? 2 * sizeof(t3_unit_h) : dense_fmt == DENSE_S2 ? 2 * sizeof(s2_unit_h) : dense_fmt == 1 ? sizeof(q6_step4_h) : dense_fmt == 2 ? sizeof(q4_step4_h) : dense_fmt == 3 ? sizeof(q3_step4_h) : sizeof(q8_step4_h);
}

uint64_t dense_tensor_bytes(uint32_t dense_fmt, uint64_t rows, uint64_t cols) {
    return (rows / 4) * (cols / 256) * dense_tile_bytes(dense_fmt) + (dense_rotated(dense_fmt) ? cols * sizeof(float) : 0);
}

uint64_t repacked_expert_bytes(uint32_t qtype, bool down) {
    if (!down) {
        if (qtype == GGUF_TYPE_TQ1_5) return (uint64_t)(FF / 2) * sizeof(tq15_gu_unit4_h);
        return qtype == GGUF_TYPE_IQ2_XXS ? (uint64_t)(FF / 2) * sizeof(iq2_unit4_h)
                                          : (uint64_t)(FF / 2) * 9ull * sizeof(q4k_sb4_h);
    }
    if (qtype == GGUF_TYPE_TQ1_5) return (uint64_t)(H / 4) * sizeof(tq15_dn_unit4_h);
    if (qtype == GGUF_TYPE_Q2_0) return (uint64_t)(H / 2) * sizeof(q2_unit2_h);
    if (qtype == GGUF_TYPE_IQ4_NL) return (uint64_t)(H / 2) * sizeof(iq4nl_unit2_h);
    return (uint64_t)(H / 2) * sizeof(q5_unit2_h);
}

void repack_q8_0(const uint8_t *src, uint8_t *dst, uint64_t rows, uint64_t cols, bool tile32 = false) {
    const uint64_t rb = (cols / 32) * 34, nst = cols / 256, nr4 = rows / 4;
    q8_step4_h *out = (q8_step4_h *)dst;
    for (uint64_t r4 = 0; r4 < nr4; r4++) {
        for (uint64_t st = 0; st < nst; st++) {
            uint64_t ti = tile32 ? (((r4 >> 3) * nst + st) * 8u + (r4 & 7u)) : (r4 * nst + st);
            q8_step4_h &tl = out[ti];
            for (uint64_t r = 0; r < 4; r++) {
                for (uint64_t b = 0; b < 8; b++) {
                    const uint8_t *bk = src + (r4 * 4 + r) * rb + (st * 8 + b) * 34;
                    memcpy(&tl.d[r][b], bk, 2);
                    for (uint64_t part = 0; part < 4; part++)
                        memcpy(tl.q[r][b * 4 + part], bk + 2 + part * 8, 8);
                }
            }
        }
    }
}

void repack_q8_to_q6(const uint8_t *src, uint8_t *dst, uint64_t rows, uint64_t cols, bool tile32 = false) {
    const uint64_t rb = (cols / 32) * 34, nst = cols / 256, nr4 = rows / 4;
    q6_step4_h *out = (q6_step4_h *)dst;
    for (uint64_t r4 = 0; r4 < nr4; r4++) {
        for (uint64_t st = 0; st < nst; st++) {
            uint64_t ti = tile32 ? (((r4 >> 3) * nst + st) * 8u + (r4 & 7u)) : (r4 * nst + st);
            q6_step4_h &tl = out[ti];
            for (uint64_t r = 0; r < 4; r++) {
                for (uint64_t b = 0; b < 8; b++) {
                    const uint8_t *bk = src + (r4 * 4 + r) * rb + (st * 8 + b) * 34;
                    _Float16 d8h; memcpy(&d8h, bk, 2);
                    float d8 = (float)d8h, w[32], amax = 0.f;
                    const int8_t *qs = (const int8_t *)(bk + 2);
                    for (int i = 0; i < 32; i++) { w[i] = d8 * (float)qs[i]; float a = fabsf(w[i]); if (a > amax) amax = a; }
                    float d = amax / 31.f;
                    int q[32];
                    for (int it = 0; it < 2; it++) {
                        float inv = d > 0.f ? 1.f / d : 0.f;
                        float num = 0.f, den = 0.f;
                        for (int i = 0; i < 32; i++) {
                            int v = (int)lrintf(w[i] * inv);
                            if (v < -31) v = -31; else if (v > 31) v = 31;
                            q[i] = v;
                            num += (float)v * w[i]; den += (float)(v * v);
                        }
                        if (den > 0.f) d = num / den;
                    }
                    _Float16 dh = (_Float16)d;
                    tl.d[r][b] = dh;
                    float inv = (float)dh > 0.f ? 1.f / (float)dh : 0.f;
                    for (uint64_t part = 0; part < 4; part++) {
                        uint32_t ql = 0; uint16_t qh = 0;
                        for (int k = 0; k < 8; k++) {
                            int v = (int)lrintf(w[part * 8 + k] * inv);
                            if (v < -31) v = -31; else if (v > 31) v = 31;
                            uint32_t u = (uint32_t)(v + 32);
                            ql |= (u & 0xFu) << (4 * k);
                            qh |= (uint16_t)(((u >> 4) & 3u) << (2 * k));
                        }
                        tl.qlo[r][b * 4 + part] = ql;
                        tl.qhi[r][b * 4 + part] = qh;
                    }
                }
            }
        }
    }
}

void repack_q8_to_q4(const uint8_t *src, uint8_t *dst, uint64_t rows, uint64_t cols, bool tile32 = false) {
    const uint64_t rb = (cols / 32) * 34, nst = cols / 256, nr4 = rows / 4;
    q4_step4_h *out = (q4_step4_h *)dst;
    for (uint64_t r4 = 0; r4 < nr4; r4++) {
        for (uint64_t st = 0; st < nst; st++) {
            uint64_t ti = tile32 ? (((r4 >> 3) * nst + st) * 8u + (r4 & 7u)) : (r4 * nst + st);
            q4_step4_h &tl = out[ti];
            for (uint64_t r = 0; r < 4; r++) {
                for (uint64_t b = 0; b < 8; b++) {
                    const uint8_t *bk = src + (r4 * 4 + r) * rb + (st * 8 + b) * 34;
                    _Float16 d8h; memcpy(&d8h, bk, 2);
                    float d8 = (float)d8h, w[32], wmin = 1e30f, wmax = -1e30f;
                    const int8_t *qs = (const int8_t *)(bk + 2);
                    for (int i = 0; i < 32; i++) {
                        w[i] = d8 * (float)qs[i];
                        if (w[i] < wmin) wmin = w[i];
                        if (w[i] > wmax) wmax = w[i];
                    }
                    float mn = wmin, d = (wmax - wmin) / 15.f;
                    for (int it = 0; it < 3; it++) {
                        float inv = d > 0.f ? 1.f / d : 0.f;
                        float sq = 0.f, sw = 0.f;
                        int q[32];
                        for (int i = 0; i < 32; i++) {
                            int v = (int)lrintf((w[i] - mn) * inv);
                            if (v < 0) v = 0; else if (v > 15) v = 15;
                            q[i] = v; sq += (float)v; sw += w[i];
                        }
                        float qm = sq * (1.f / 32.f), wm = sw * (1.f / 32.f);
                        float num = 0.f, den = 0.f;
                        for (int i = 0; i < 32; i++) {
                            float dq = (float)q[i] - qm;
                            num += dq * (w[i] - wm); den += dq * dq;
                        }
                        if (den > 0.f) { d = num / den; mn = wm - d * qm; }
                    }
                    _Float16 dh = (_Float16)d, mh = (_Float16)mn;
                    tl.d[r][b] = dh; tl.m[r][b] = mh;
                    float sc = (float)dh, m0 = (float)mh, inv = sc > 0.f ? 1.f / sc : 0.f;
                    for (uint64_t part = 0; part < 4; part++) {
                        uint32_t qp = 0;
                        for (int k = 0; k < 8; k++) {
                            int v = (int)lrintf((w[part * 8 + k] - m0) * inv);
                            if (v < 0) v = 0; else if (v > 15) v = 15;
                            qp |= (uint32_t)v << (4 * k);
                        }
                        tl.q[r][b * 4 + part] = qp;
                    }
                }
            }
        }
    }
}

void repack_q8_to_q3(const uint8_t *src, uint8_t *dst, uint64_t rows, uint64_t cols, bool tile32 = false) {
    const uint64_t rb = (cols / 32) * 34, nst = cols / 256, nr4 = rows / 4;
    q3_step4_h *out = (q3_step4_h *)dst;
    for (uint64_t r4 = 0; r4 < nr4; r4++) {
        for (uint64_t st = 0; st < nst; st++) {
            uint64_t ti = tile32 ? (((r4 >> 3) * nst + st) * 8u + (r4 & 7u)) : (r4 * nst + st);
            q3_step4_h &tl = out[ti];
            for (uint64_t r = 0; r < 4; r++) {
                for (uint64_t b = 0; b < 8; b++) {
                    const uint8_t *bk = src + (r4 * 4 + r) * rb + (st * 8 + b) * 34;
                    _Float16 d8h; memcpy(&d8h, bk, 2);
                    float d8 = (float)d8h, w[32], wmin = 1e30f, wmax = -1e30f;
                    const int8_t *qs = (const int8_t *)(bk + 2);
                    for (int i = 0; i < 32; i++) {
                        w[i] = d8 * (float)qs[i];
                        if (w[i] < wmin) wmin = w[i];
                        if (w[i] > wmax) wmax = w[i];
                    }
                    float mn = wmin, d = (wmax - wmin) / 7.f;
                    for (int it = 0; it < 3; it++) {
                        float inv = d > 0.f ? 1.f / d : 0.f;
                        float sq = 0.f, sw = 0.f;
                        int q[32];
                        for (int i = 0; i < 32; i++) {
                            int v = (int)lrintf((w[i] - mn) * inv);
                            if (v < 0) v = 0; else if (v > 7) v = 7;
                            q[i] = v; sq += (float)v; sw += w[i];
                        }
                        float qm = sq * (1.f / 32.f), wm = sw * (1.f / 32.f);
                        float num = 0.f, den = 0.f;
                        for (int i = 0; i < 32; i++) {
                            float dq = (float)q[i] - qm;
                            num += dq * (w[i] - wm); den += dq * dq;
                        }
                        if (den > 0.f) { d = num / den; mn = wm - d * qm; }
                    }
                    _Float16 dh = (_Float16)d, mh = (_Float16)mn;
                    tl.d[r][b] = dh; tl.m[r][b] = mh;
                    float sc = (float)dh, m0 = (float)mh, inv = sc > 0.f ? 1.f / sc : 0.f;
                    for (uint64_t part = 0; part < 4; part++) {
                        uint16_t lo = 0; uint8_t hi = 0;
                        for (int k = 0; k < 8; k++) {
                            int v = (int)lrintf((w[part * 8 + k] - m0) * inv);
                            if (v < 0) v = 0; else if (v > 7) v = 7;
                            lo |= (uint16_t)((v & 3) << (2 * k));
                            hi |= (uint8_t)(((v >> 2) & 1) << k);
                        }
                        tl.ql[r][b * 4 + part] = lo;
                        tl.qh[r][b * 4 + part] = hi;
                    }
                }
            }
        }
    }
}

static void dequant_q6k_256(const uint8_t *bk, float out[256]) {
    const uint8_t *ql = bk;
    const uint8_t *qh = bk + 128;
    const int8_t *sc = (const int8_t *)(bk + 192);
    _Float16 dh; memcpy(&dh, bk + 208, 2);
    float d = (float)dh;
    for (int n = 0; n < 2; n++) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = (int)((ql[n * 64 + l] & 0xFu) | (((qh[n * 32 + l] >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql[n * 64 + 32 + l] & 0xFu) | (((qh[n * 32 + l] >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql[n * 64 + 32 + l] >> 4) | (((qh[n * 32 + l] >> 6) & 3u) << 4)) - 32;
            out[n * 128 + l +  0] = d * (float)sc[n * 8 + is + 0] * (float)q1;
            out[n * 128 + l + 32] = d * (float)sc[n * 8 + is + 2] * (float)q2;
            out[n * 128 + l + 64] = d * (float)sc[n * 8 + is + 4] * (float)q3;
            out[n * 128 + l + 96] = d * (float)sc[n * 8 + is + 6] * (float)q4;
        }
    }
}

static void repack_q6k_to_dense(const uint8_t *src, uint8_t *dst, uint64_t rows, uint64_t cols, uint32_t dense_fmt, bool tile32) {
    const uint64_t nst = cols / 256, nr4 = rows / 4, rb = nst * 210;
    for (uint64_t r4 = 0; r4 < nr4; r4++) {
        for (uint64_t st = 0; st < nst; st++) {
            uint64_t ti = tile32 ? (((r4 >> 3) * nst + st) * 8u + (r4 & 7u)) : (r4 * nst + st);
            for (uint64_t r = 0; r < 4; r++) {
                float w256[256];
                dequant_q6k_256(src + (r4 * 4 + r) * rb + st * 210, w256);
                for (uint64_t b = 0; b < 8; b++) {
                    const float *w = w256 + b * 32;
                    if (dense_fmt == 0) {
                        q8_step4_h &tl = ((q8_step4_h *)dst)[ti];
                        float amax = 0.f;
                        for (int i = 0; i < 32; i++) { float a = fabsf(w[i]); if (a > amax) amax = a; }
                        _Float16 dh = (_Float16)(amax / 127.f);
                        tl.d[r][b] = dh;
                        float inv = (float)dh > 0.f ? 1.f / (float)dh : 0.f;
                        for (uint64_t part = 0; part < 4; part++) {
                            for (int k = 0; k < 8; k++) {
                                int v = (int)lrintf(w[part * 8 + k] * inv);
                                if (v < -127) v = -127; else if (v > 127) v = 127;
                                tl.q[r][b * 4 + part][k] = (int8_t)v;
                            }
                        }
                    } else if (dense_fmt == 1) {
                        q6_step4_h &tl = ((q6_step4_h *)dst)[ti];
                        float amax = 0.f;
                        for (int i = 0; i < 32; i++) { float a = fabsf(w[i]); if (a > amax) amax = a; }
                        float d = amax / 31.f;
                        for (int it = 0; it < 2; it++) {
                            float inv = d > 0.f ? 1.f / d : 0.f, num = 0.f, den = 0.f;
                            for (int i = 0; i < 32; i++) {
                                int v = (int)lrintf(w[i] * inv);
                                if (v < -31) v = -31; else if (v > 31) v = 31;
                                num += (float)v * w[i]; den += (float)(v * v);
                            }
                            if (den > 0.f) d = num / den;
                        }
                        _Float16 dh = (_Float16)d;
                        tl.d[r][b] = dh;
                        float inv = (float)dh > 0.f ? 1.f / (float)dh : 0.f;
                        for (uint64_t part = 0; part < 4; part++) {
                            uint32_t ql = 0; uint16_t qh = 0;
                            for (int k = 0; k < 8; k++) {
                                int v = (int)lrintf(w[part * 8 + k] * inv);
                                if (v < -31) v = -31; else if (v > 31) v = 31;
                                uint32_t u = (uint32_t)(v + 32);
                                ql |= (u & 0xFu) << (4 * k);
                                qh |= (uint16_t)(((u >> 4) & 3u) << (2 * k));
                            }
                            tl.qlo[r][b * 4 + part] = ql;
                            tl.qhi[r][b * 4 + part] = qh;
                        }
                    } else {
                        q4_step4_h &tl = ((q4_step4_h *)dst)[ti];
                        float wmin = 1e30f, wmax = -1e30f;
                        for (int i = 0; i < 32; i++) { if (w[i] < wmin) wmin = w[i]; if (w[i] > wmax) wmax = w[i]; }
                        float mn = wmin, d = (wmax - wmin) / 15.f;
                        for (int it = 0; it < 3; it++) {
                            float inv = d > 0.f ? 1.f / d : 0.f, sq = 0.f, sw = 0.f;
                            int q[32];
                            for (int i = 0; i < 32; i++) {
                                int v = (int)lrintf((w[i] - mn) * inv);
                                if (v < 0) v = 0; else if (v > 15) v = 15;
                                q[i] = v; sq += (float)v; sw += w[i];
                            }
                            float qm = sq * (1.f / 32.f), wm = sw * (1.f / 32.f), num = 0.f, den = 0.f;
                            for (int i = 0; i < 32; i++) { float dq = (float)q[i] - qm; num += dq * (w[i] - wm); den += dq * dq; }
                            if (den > 0.f) { d = num / den; mn = wm - d * qm; }
                        }
                        _Float16 dh = (_Float16)d, mh = (_Float16)mn;
                        tl.d[r][b] = dh; tl.m[r][b] = mh;
                        float sc = (float)dh, m0 = (float)mh, inv = sc > 0.f ? 1.f / sc : 0.f;
                        for (uint64_t part = 0; part < 4; part++) {
                            uint32_t qp = 0;
                            for (int k = 0; k < 8; k++) {
                                int v = (int)lrintf((w[part * 8 + k] - m0) * inv);
                                if (v < 0) v = 0; else if (v > 15) v = 15;
                                qp |= (uint32_t)v << (4 * k);
                            }
                            tl.q[r][b * 4 + part] = qp;
                        }
                    }
                }
            }
        }
    }
}

static void repack_dense_any(uint32_t src_type, const uint8_t *src, uint8_t *dst, uint64_t rows, uint64_t cols, uint32_t dense_fmt, bool tile32) {
    if (src_type == GGUF_TYPE_Q6_K) {
        repack_q6k_to_dense(src, dst, rows, cols, dense_fmt, tile32);
    } else if (dense_fmt == 1) {
        repack_q8_to_q6(src, dst, rows, cols, tile32);
    } else if (dense_fmt == 2) {
        repack_q8_to_q4(src, dst, rows, cols, tile32);
    } else if (dense_fmt == 3) {
        repack_q8_to_q3(src, dst, rows, cols, tile32);
    } else {
        repack_q8_0(src, dst, rows, cols, tile32);
    }
}

void repack_gate_up_expert(uint32_t qtype, const uint8_t *src, uint8_t *dst) {
    if (qtype == GGUF_TYPE_TQ1_5) {
        const uint64_t rb = 18 * 26;
        tq15_gu_unit4_h *out = (tq15_gu_unit4_h *)dst;
        for (uint64_t u = 0; u < FF / 2; u++) {
            uint64_t j = u * 2;
            uint64_t rows[4] = {j, j + 1, FF + j, FF + j + 1};
            tq15_gu_unit4_h &un = out[u];
            for (uint64_t sb = 0; sb < 18; sb++) {
                for (uint64_t r = 0; r < 4; r++) {
                    const uint8_t *bk = src + rows[r] * rb + sb * 26;
                    memcpy(&un.d[sb][r], bk, 2);
                    for (uint64_t h = 0; h < 12; h++) memcpy(&un.b[sb][h][r], bk + 2 + 2 * h, 2);
                }
            }
        }
        return;
    }
    if (qtype == GGUF_TYPE_IQ2_XXS) {
        const uint64_t rb = 9 * 66;
        iq2_unit4_h *out = (iq2_unit4_h *)dst;
        for (uint64_t u = 0; u < FF / 2; u++) {
            uint64_t j = u * 2;
            uint64_t rows[4] = {j, j + 1, FF + j, FF + j + 1};
            iq2_unit4_h &un = out[u];
            un.pad[0] = un.pad[1] = 0;
            for (uint64_t sb = 0; sb < 9; sb++) {
                for (uint64_t r = 0; r < 4; r++) {
                    const uint8_t *bk = src + rows[r] * rb + sb * 66;
                    memcpy(&un.d[sb][r], bk, 2);
                    for (uint64_t ib32 = 0; ib32 < 8; ib32++)
                        memcpy(un.q[sb][r][ib32], bk + 2 + ib32 * 8, 8);
                }
            }
        }
    } else {
        const uint64_t rb = 9 * 144;
        q4k_sb4_h *out = (q4k_sb4_h *)dst;
        for (uint64_t u = 0; u < FF / 2; u++) {
            uint64_t j = u * 2;
            uint64_t rows[4] = {j, j + 1, FF + j, FF + j + 1};
            for (uint64_t sb = 0; sb < 9; sb++) {
                q4k_sb4_h &sbh = out[u * 9 + sb];
                for (uint64_t r = 0; r < 4; r++) {
                    const uint8_t *bk = src + rows[r] * rb + sb * 144;
                    memcpy(sbh.hd[r], bk, 16);
                    for (uint64_t idx16 = 0; idx16 < 16; idx16++) {
                        uint64_t g = idx16 >> 2, l0 = (idx16 & 3) * 8;
                        memcpy(sbh.qs[r][idx16], bk + 16 + g * 32 + l0, 8);
                    }
                }
            }
        }
    }
}

void repack_down_expert(uint32_t qtype, const uint8_t *src, uint8_t *dst) {
    if (qtype == GGUF_TYPE_TQ1_5) {
        const uint64_t rb = 9 * 26;
        tq15_dn_unit4_h *out = (tq15_dn_unit4_h *)dst;
        for (uint64_t u = 0; u < H / 4; u++) {
            uint64_t r0 = u * 4;
            tq15_dn_unit4_h &un = out[u];
            un.pad[0] = un.pad[1] = 0;
            for (uint64_t sb = 0; sb < 9; sb++) {
                for (uint64_t r = 0; r < 4; r++) {
                    const uint8_t *bk = src + (r0 + r) * rb + sb * 26;
                    memcpy(&un.d[sb][r], bk, 2);
                    for (uint64_t h = 0; h < 12; h++) memcpy(&un.b[sb][h][r], bk + 2 + 2 * h, 2);
                }
            }
        }
        return;
    }
    if (qtype == GGUF_TYPE_Q2_0) {
        const uint64_t rb = 18 * 18;
        q2_unit2_h *out = (q2_unit2_h *)dst;
        for (uint64_t u = 0; u < H / 2; u++) {
            uint64_t r0 = u * 2;
            q2_unit2_h &un = out[u];
            un.pad[0] = un.pad[1] = 0;
            for (uint64_t pp = 0; pp < 9; pp++) {
                const uint8_t *b0a = src + r0 * rb + (2 * pp) * 18, *b1a = src + (r0 + 1) * rb + (2 * pp) * 18;
                const uint8_t *b0b = src + r0 * rb + (2 * pp + 1) * 18, *b1b = src + (r0 + 1) * rb + (2 * pp + 1) * 18;
                memcpy(&un.d[pp][0], b0a, 2); memcpy(&un.d[pp][1], b1a, 2);
                memcpy(&un.d[pp][2], b0b, 2); memcpy(&un.d[pp][3], b1b, 2);
                for (uint64_t b = 0; b < 16; b++)
                    un.q[pp][b] = (uint32_t)b0a[2 + b] | ((uint32_t)b1a[2 + b] << 8) |
                                  ((uint32_t)b0b[2 + b] << 16) | ((uint32_t)b1b[2 + b] << 24);
            }
        }
    } else if (qtype == GGUF_TYPE_IQ4_NL) {
        const uint64_t rb = 36 * 18;
        iq4nl_unit2_h *out = (iq4nl_unit2_h *)dst;
        for (uint64_t u = 0; u < H / 2; u++) {
            uint64_t r0 = u * 2;
            iq4nl_unit2_h &un = out[u];
            for (uint64_t ib = 0; ib < 36; ib++) {
                const uint8_t *b0 = src + r0 * rb + ib * 18, *b1 = src + (r0 + 1) * rb + ib * 18;
                memcpy(&un.d[ib][0], b0, 2); memcpy(&un.d[ib][1], b1, 2);
                for (uint64_t part = 0; part < 4; part++) {
                    memcpy(&un.q[ib][part][0], b0 + 2 + part * 4, 4);
                    memcpy(&un.q[ib][part][1], b1 + 2 + part * 4, 4);
                }
            }
        }
    } else {
        const uint64_t rb = 36 * 22;
        q5_unit2_h *out = (q5_unit2_h *)dst;
        for (uint64_t u = 0; u < H / 2; u++) {
            uint64_t r0 = u * 2;
            q5_unit2_h &un = out[u];
            for (uint64_t ib = 0; ib < 36; ib++) {
                const uint8_t *b0 = src + r0 * rb + ib * 22, *b1 = src + (r0 + 1) * rb + ib * 22;
                memcpy(&un.d[ib][0], b0, 2); memcpy(&un.d[ib][1], b1, 2);
                memcpy(&un.qh[ib][0], b0 + 2, 4); memcpy(&un.qh[ib][1], b1 + 2, 4);
                for (uint64_t part = 0; part < 4; part++) {
                    memcpy(&un.q[ib][part][0], b0 + 6 + part * 4, 4);
                    memcpy(&un.q[ib][part][1], b1 + 6 + part * 4, 4);
                }
            }
        }
    }
}
}  // namespace

static uint64_t dense_repack_total_bytes(const ink_model *m, uint32_t dense_fmt) {
    uint64_t cur = 0;
    auto add_t = [&](const T *tp) {
        if (!tp->t || tp->t->type != GGUF_TYPE_Q8_0) return;
        if (tp->rows() % 4 != 0 || tp->cols() % 256 != 0) return;
        cur = align_up(cur, 64);
        cur += dense_tensor_bytes(dense_fmt, tp->rows(), tp->cols());
    };
    for (int i = 0; i < N_LAYERS; i++) {
        const Layer &l = m->L[i];
        const T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
        for (int d = 0; d < 9; d++) add_t(dptrs[d]);
        if (m->is_dense_unrolled) {
            const uint32_t nv = (i >= LOOP_START && i < LOOP_END) ? m->loop_passes : 1u;
            for (uint32_t p = 0; p < nv; p++) { add_t(&l.dense_gate[p]); add_t(&l.dense_up[p]); add_t(&l.dense_down[p]); }
        }
    }
    return align_up(cur, 4096);
}

static bool repack_dense_in_memory(ink_model *m, uint32_t dense_fmt, char *err, size_t errlen) {
    if (dense_rotated(dense_fmt)) {
        const char *n = dense_fmt_name(dense_fmt);
        snprintf(err, errlen, "dense %s needs a sidecar packed with it: ink-tool pack MODEL.gguf --dense %s", n, n);
        return false;
    }
    const uint64_t tbytes = dense_tile_bytes(dense_fmt);
    uint64_t cur = 0;
    auto assign_t = [&](T *tp) {
        if (!tp->t || tp->t->type != GGUF_TYPE_Q8_0) return;
        if (tp->rows() % 4 != 0 || tp->cols() % 256 != 0) return;
        cur = align_up(cur, 64);
        tp->rp_off = cur;
        cur += (tp->rows() / 4) * (tp->cols() / 256) * tbytes;
    };
    for (int i = 0; i < N_LAYERS; i++) {
        Layer &l = m->L[i];
        T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
        for (int d = 0; d < 9; d++) assign_t(dptrs[d]);
        if (m->is_dense_unrolled) {
            const uint32_t nv = (i >= LOOP_START && i < LOOP_END) ? m->loop_passes : 1u;
            for (uint32_t p = 0; p < nv; p++) { assign_t(&l.dense_gate[p]); assign_t(&l.dense_up[p]); assign_t(&l.dense_down[p]); }
        }
    }
    uint64_t total = align_up(cur, 4096);
    id<MTLBuffer> dbuf = [m->dev newBufferWithLength:(NSUInteger)total options:MTLResourceStorageModeShared];
    if (!dbuf) { snprintf(err, errlen, "cannot allocate %.2f GB repacked dense buffer", total / 1e9); return false; }
    uint8_t *dst_base = (uint8_t *)dbuf.contents;
    const uint8_t *src_base = m->streaming ? (const uint8_t *)m->weights.contents : m->f.base;
    const bool streamed = m->streaming;
    dispatch_apply(N_LAYERS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const Layer &l = m->L[i];
        auto pack_t = [&](const T *tp) {
            if (!tp->t || tp->t->type != GGUF_TYPE_Q8_0 || tp->rp_off == UINT64_MAX) return;
            const uint8_t *src = src_base + (streamed ? tp->res_off : tp->file_off());
            uint8_t *dst = dst_base + tp->rp_off;
            if (dense_fmt == 1) repack_q8_to_q6(src, dst, tp->rows(), tp->cols());
            else if (dense_fmt == 2) repack_q8_to_q4(src, dst, tp->rows(), tp->cols());
            else if (dense_fmt == 3) repack_q8_to_q3(src, dst, tp->rows(), tp->cols());
            else repack_q8_0(src, dst, tp->rows(), tp->cols());
        };
        const T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
        for (int d = 0; d < 9; d++) pack_t(dptrs[d]);
        if (m->is_dense_unrolled) {
            const uint32_t nv = (i >= LOOP_START && i < LOOP_END) ? m->loop_passes : 1u;
            for (uint32_t p = 0; p < nv; p++) { pack_t(&l.dense_gate[p]); pack_t(&l.dense_up[p]); pack_t(&l.dense_down[p]); }
        }
    });
    m->dense_repack_buf = dbuf;
    m->has_repack_dense = true;
    m->dense_in_ram = true;
    m->repack_dense_fmt = dense_fmt;
    return true;
}

static inline void fwht128_cpu(float v[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    for (int i = 0; i < 128; i++) v[i] *= inv_sqrt128;
}

static void dequant_q8_0_row(const uint8_t *wbase, uint64_t off, uint64_t row, uint32_t cols, float *out) {
    const uint32_t nb = cols >> 5u;
    const uint8_t *src = wbase + off + row * (uint64_t)nb * 34ull;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * 34u;
        _Float16 dh;
        memcpy(&dh, blk, 2);
        const float d = (float)dh;
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *dst = out + (size_t)b * 32u;
        for (int k = 0; k < 32; k++) dst[k] = (float)qs[k] * d;
    }
}

// ---- T3 dense packing (format: T3_LUT_U16 in the kernels) ----
static const float (*get_t3_lut_f32())[2] {
    static float lut[1024][2];
    static bool inited = []() {
        const char *p = strstr(kKernelSource, "constant ushort2 T3_LUT_U16[512] = {");
        for (int i = 0; i < 512; i++) {
            unsigned h[2] = {};
            p = p ? strstr(p + 1, "{0x") : nullptr;
            if (!p || sscanf(p, "{0x%xu,0x%xu}", &h[0], &h[1]) != 2) abort();
            for (int k = 0; k < 2; k++) {
                uint16_t u = (uint16_t)h[k];
                _Float16 f;
                memcpy(&f, &u, 2);
                lut[i][k] = (float)f; lut[i + 512][k] = -(float)f;
            }
        }
        return true;
    }();
    (void)inited;
    return lut;
}

// Viterbi search over the 16-state trellis. Candidates for new state n are ordered [upper input bits][old state].
struct T3Encoder {
    float l0[16][4][16], l1[16][4][16], nl[16][4][16];
    T3Encoder() {
        const float (*lut)[2] = get_t3_lut_f32();
        for (uint32_t n = 0; n < 16; n++) for (uint32_t u = 0; u < 4; u++) for (uint32_t st = 0; st < 16; st++) {
            const float *w = lut[st << 6 | u << 4 | n];
            l0[n][u][st] = 2.f * w[0]; l1[n][u][st] = 2.f * w[1]; nl[n][u][st] = w[0] * w[0] + w[1] * w[1];
        }
    }
    void step(float cost[16], const float *x, uint8_t back[16]) const {
        const simd_float4 x0 = x[0], x1 = x[1];
        const simd_float4 *c = (const simd_float4 *)cost;
        alignas(16) float next[16];
        for (uint32_t n = 0; n < 16; n++) {
            simd_float4 best = INFINITY;
            simd_int4 arg = 0;
            for (uint32_t u = 0; u < 4; u++) for (uint32_t v = 0; v < 4; v++) {
                simd_float4 a, b, d;
                memcpy(&a, &l0[n][u][v * 4], 16); memcpy(&b, &l1[n][u][v * 4], 16); memcpy(&d, &nl[n][u][v * 4], 16);
                const simd_float4 t = c[v] + d - x0 * a - x1 * b;
                const simd_int4 lt = t < best;
                best = simd_select(best, t, lt);
                arg = simd_bitselect(arg, simd_int4(u * 16 + v * 4) + simd_make_int4(0, 1, 2, 3), lt);
            }
            int k = 0;
            for (int j = 1; j < 4; j++) if (best[j] < best[k]) k = j;
            next[n] = best[k]; back[n] = (uint8_t)arg[k];
        }
        memcpy(cost, next, sizeof next);
    }
    // x: 64 pairs of unit variance. in: the six input bits of each step. The path starts and ends in the same state.
    void encode(const float x[128], uint8_t in[64]) const {
        uint8_t back[64][16];
        alignas(16) float cost[16] = {};
        for (uint32_t i = 0; i < 32; i++) step(cost, x + 2 * ((48 + i) & 63), back[i]);
        uint32_t cur = 0;
        for (uint32_t i = 1; i < 16; i++) if (cost[i] < cost[cur]) cur = i;
        for (int i = 31; i >= 16; i--) cur = back[i][cur] & 15u;
        for (uint32_t i = 0; i < 16; i++) cost[i] = i == cur ? 0.f : 1e20f;
        for (uint32_t i = 0; i < 64; i++) step(cost, x + 2 * i, back[i]);
        for (int i = 63; i >= 0; i--) {
            const uint8_t b = back[i][cur];
            in[i] = (uint8_t)((b >> 4) << 4 | cur);
            cur = b & 15u;
        }
    }
};

static inline void t3_expand(const t3_unit_h &u, uint32_t r, float out[128]) {
    const float (*lut)[2] = get_t3_lut_f32();
    const float d = (float)u.d[r];
    for (uint32_t t = 0; t < 64; t++) {
        const uint32_t bit = 6u * (63u - t), h = bit >> 4;
        const uint32_t c = (u.b[h][r] | (uint32_t)u.b[(h + 1u) % 24u][r] << 16) >> (bit & 15u);
        out[2 * t] = lut[c & 1023u][0] * d; out[2 * t + 1] = lut[c & 1023u][1] * d;
    }
}

// Root mean square of every attention input, as half floats per layer: [q, k, v, out] for layers with separate
// projection inputs and [in, out] for the others (tools/dense_trellis.py writes it).
static bool read_dense_rms(const char *path, std::vector<_Float16> &rms, char *err, size_t errlen) {
    size_t want = 0;
    for (int i = 0; i < N_LAYERS; i++) want += (is_global(i) ? 3u : 1u) * (size_t)H + 3072u;
    rms.resize(want);
    int fd = path ? open(path, O_RDONLY) : -1;
    struct stat st{};
    const bool ok = fd >= 0 && fstat(fd, &st) == 0 && (size_t)st.st_size == want * 2 && pread_all(fd, rms.data(), want * 2, 0);
    if (fd >= 0) close(fd);
    if (!ok) snprintf(err, errlen, "dense t3 needs the activation file (ink-tool pack --dense t3 --act-rms tools/luts/dense_act_rms.f16)");
    return ok;
}

// Tensors reading the same input share one scale vector, so the engine prepares that input once.
static void pack_dense_t3(const ink_model *m, const Inkx2Header &hdr, const _Float16 *rms, uint8_t *dbase) {
    static const T3Encoder enc;
    const T3Encoder *ep = &enc;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int i = 0; i < N_LAYERS; i++) {
        const Layer &l = m->L[i];
        const T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
        std::vector<std::vector<int>> groups;
        if (is_global(i)) groups = {{0, 3, 4, 5}, {1, 7}, {2, 8}, {6}};
        else groups = {{0, 1, 2, 3, 4, 5}, {6}};
        for (const auto &g : groups) {
            const uint32_t cols = (uint32_t)dptrs[g[0]]->cols();
            std::vector<double> e(cols, 0.0);
            std::vector<float> row(cols), sv(cols), iv(cols);
            uint64_t rows = 0;
            for (int d : g) {
                rows += dptrs[d]->rows();
                for (uint64_t r = 0; r < dptrs[d]->rows(); r++) {
                    dequant_q8_0_row(m->f.base, dptrs[d]->file_off(), r, cols, row.data());
                    for (uint32_t c = 0; c < cols; c++) e[c] += (double)row[c] * row[c];
                }
            }
            double lg = 0;
            for (uint32_t c = 0; c < cols; c++) {
                e[c] = 0.5 * log((double)rms[c] / sqrt(e[c] / (double)rows + 1e-12));
                lg += e[c] / cols;
            }
            for (uint32_t c = 0; c < cols; c++) { iv[c] = (float)exp(lg - e[c]); sv[c] = 1.f / iv[c]; }
            rms += cols;
            for (int d : g) {
                uint8_t *dst = dbase + (hdr.dense_off[i][d] - INKX_ALIGN);
                memcpy(dst, iv.data(), cols * sizeof(float));
                t3_unit_h *units = (t3_unit_h *)(dst + cols * sizeof(float));
                const uint32_t nb = cols / 128u;
                const uint64_t off = dptrs[d]->file_off();
                const float *sp = sv.data();
                dispatch_apply((size_t)dptrs[d]->rows(), q, ^(size_t r) {
                    const float (*lut)[2] = get_t3_lut_f32();
                    float w[3072], nx[128];
                    uint8_t in[64];
                    dequant_q8_0_row(m->f.base, off, r, cols, w);
                    for (uint32_t c = 0; c < cols; c++) w[c] *= sp[c];
                    for (uint32_t b = 0; b < nb; b++) {
                        float *x = w + b * 128u;
                        fwht128_cpu(x);
                        float ss = 0;
                        for (uint32_t c = 0; c < 128; c++) ss += x[c] * x[c];
                        const float inv = ss > 0 ? 1.f / sqrtf(ss / 128.f) : 0.f;
                        for (uint32_t c = 0; c < 128; c++) nx[c] = x[c] * inv;
                        ep->encode(nx, in);
                        float xq = 0, qq = 0;
                        uint32_t words[24] = {};
                        for (uint32_t t = 0; t < 64; t++) {
                            const float *p = lut[(uint32_t)(in[(t + 63u) & 63u] & 15u) << 6 | in[t]];
                            xq += x[2 * t] * p[0] + x[2 * t + 1] * p[1]; qq += p[0] * p[0] + p[1] * p[1];
                            const uint32_t bit = 6u * (63u - t), v = (uint32_t)in[t] << (bit & 15u);
                            words[bit >> 4] |= v & 0xffffu;
                            if (v >> 16) words[(bit >> 4) + 1u] |= v >> 16;
                        }
                        // Four rows share a unit, but every thread writes only its own row's fields.
                        t3_unit_h &u = units[(r >> 2) * nb + b];
                        u.d[r & 3u] = (_Float16)(xq / qq);
                        for (uint32_t h = 0; h < 24; h++) u.b[h][r & 3u] = (uint16_t)words[h];
                    }
                });
            }
        }
    }
}

// Trained S2 weights: "INKS2W01", then every dense tensor in sidecar order as column scales and s2 units
// (tools/train_dense_2bit.py export writes it).
static bool pack_dense_s2(const Inkx2Header &hdr, const char *path, uint8_t *dbase, char *err, size_t errlen) {
    uint64_t want = 8;
    for (int i = 0; i < N_LAYERS; i++) for (int d = 0; d < 9; d++) want += hdr.dense_bytes[i][d];
    int fd = path ? open(path, O_RDONLY) : -1;
    struct stat st{};
    char magic[8];
    bool ok = fd >= 0 && fstat(fd, &st) == 0 && (uint64_t)st.st_size == want && pread_all(fd, magic, 8, 0) && !memcmp(magic, "INKS2W01", 8);
    uint64_t at = 8;
    for (int i = 0; i < N_LAYERS; i++)
        for (int d = 0; d < 9; d++) {
            if (!hdr.dense_bytes[i][d]) continue;
            ok = ok && pread_all(fd, dbase + (hdr.dense_off[i][d] - INKX_ALIGN), hdr.dense_bytes[i][d], at);
            at += hdr.dense_bytes[i][d];
        }
    if (fd >= 0) close(fd);
    if (!ok) snprintf(err, errlen, "dense s2 needs trained weights for this model (ink-tool pack --dense s2 --dense-weights FILE)");
    return ok;
}

// Number each layer's distinct scale vectors, so an input is prepared once for all tensors that share one.
static void mark_dense_scales(ink_model *m) {
    if (!dense_rotated(m->repack_dense_fmt)) return;
    const uint8_t *base = (const uint8_t *)m->dense_repack_buf.contents;
    for (int i = 0; i < N_LAYERS; i++) {
        Layer &l = m->L[i];
        T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
        for (int d = 0; d < 9; d++) {
            if (!dptrs[d]->t || dptrs[d]->rp_off == UINT64_MAX) continue;
            dptrs[d]->rp_scale = (uint8_t)d;
            for (int k = 0; k < d; k++)
                if (dptrs[k]->t && dptrs[k]->rp_off != UINT64_MAX && dptrs[k]->cols() == dptrs[d]->cols() &&
                    !memcmp(base + dptrs[k]->rp_off, base + dptrs[d]->rp_off, dptrs[d]->cols() * sizeof(float))) {
                    dptrs[d]->rp_scale = dptrs[k]->rp_scale;
                    break;
                }
        }
    }
}

// Inkling numbers inputs to unrolled visits, plus the normalized final
// residual. A different capture contract can have an identical fc shape.
static bool validate_dflash2_taps(const gguf_file *f, char *err, size_t errlen) {
    const gguf_kv *kv = gguf_find_kv(f, "dflash.target_layers");
    if (!kv) return true; // Legacy drafts use the fixed Inkling layout.
    constexpr uint32_t expected[] = {DTAP0 + 1, DTAP1 + 1, DTAP2 + 1, N_VISITS};
    if (kv->type != 9 || kv->arr_len != 4 ||
        (kv->arr_type != 4 && kv->arr_type != 5 && kv->arr_type != 10 && kv->arr_type != 11)) {
        snprintf(err, errlen, "DFlash 2: dflash.target_layers must contain four 32- or 64-bit integers");
        return false;
    }
    const size_t width = kv->arr_type >= 10 ? 8 : 4;
    for (size_t i = 0; i < 4; ++i) {
        uint64_t id = 0;
        memcpy(&id, kv->arr_data + i * width, width); // GGUF metadata may be unaligned.
        if (id != expected[i]) {
            snprintf(err, errlen, "DFlash 2: dflash.target_layers[%zu] is %llu, expected %u for Inkling",
                     i, (unsigned long long)id, expected[i]);
            return false;
        }
    }
    return true;
}

static int pack_drafter_sidecar(gguf_file *f, const char *gguf_path, const char *out_path,
                                uint32_t dense_fmt, char *err, size_t errlen) {
    const gguf_kv *bc = gguf_find_kv(f, "dflash.block_count");
    const gguf_kv *bs = gguf_find_kv(f, "dflash.block_size");
    const bool is_dflash2 = gguf_find(f, "selector_hidden.weight") != nullptr;
    if (is_dflash2) {
        if (!validate_dflash2_taps(f, err, errlen)) return -1;
        if (!bc || bc->v.u < 1 || bc->v.u > 5 || !bs || bs->v.u != DBLOCK) {
            snprintf(err, errlen, "unexpected DFlash 2 drafter shape"); return -1;
        }
    } else {
        if (!bc || bc->v.u != 3 || !bs || bs->v.u != DBLOCK) {
            snprintf(err, errlen, "unexpected DSpark drafter shape"); return -1;
        }
    }
    std::vector<const gguf_tensor *> mats;
    auto push = [&](const char *name) -> bool {
        const gguf_tensor *t = gguf_find(f, name);
        if (!t) { snprintf(err, errlen, "Drafter pack: missing tensor %s", name); return false; }
        if (t->type != GGUF_TYPE_Q8_0 && t->type != GGUF_TYPE_Q6_K) {
            snprintf(err, errlen, "Drafter pack: %s must be Q8_0 or Q6_K (got type %u)", name, t->type);
            return false;
        }
        if ((t->ne[1] % 32u) != 0u || (t->ne[0] % 256u) != 0u) {
            snprintf(err, errlen, "Drafter pack: %s shape (%llu x %llu) not aligned to 32x256",
                     name, (unsigned long long)t->ne[1], (unsigned long long)t->ne[0]);
            return false;
        }
        mats.push_back(t);
        return true;
    };
    char nm[96];
    if (is_dflash2) {
        if (!push("fc.weight") || !push("selector_hidden.weight")) return -1;
        const char *lns[9] = {"attn_conv_proj", "attn_q", "attn_k", "attn_v", "attn_output",
                              "ffn_conv_proj", "ffn_gate", "ffn_up", "ffn_down"};
        for (uint64_t i = 0; i < bc->v.u; i++) {
            for (const char *ln : lns) {
                snprintf(nm, sizeof nm, "blk.%llu.%s.weight", (unsigned long long)i, ln);
                if (!push(nm)) return -1;
            }
        }
    } else {
        const char *lns[9] = {"attn_q", "attn_k", "attn_v", "attn_output",
                              "attn_k_ctx", "attn_v_ctx", "ffn_gate", "ffn_up", "ffn_down"};
        for (int i = 0; i < 3; i++) {
            for (const char *ln : lns) {
                snprintf(nm, sizeof nm, "blk.%d.%s.weight", i, ln);
                if (!push(nm)) return -1;
            }
        }
    }
    InkdHeader hdr{};
    memcpy(hdr.magic, "INKD0001", 8);
    hdr.gguf_size = f->size;
    hdr.kind = is_dflash2 ? 2u : 1u;
    hdr.dense_fmt = dense_fmt;
    hdr.tile32 = 1u;
    hdr.n_mats = (uint32_t)mats.size();
    const uint64_t tbytes = dense_tile_bytes(dense_fmt);
    uint64_t cur = INKX_ALIGN;
    for (size_t i = 0; i < mats.size(); i++) {
        uint64_t bytes = (mats[i]->ne[1] / 4u) * (mats[i]->ne[0] / 256u) * tbytes;
        cur = align_up(cur, 64);
        hdr.mat_off[i] = cur;
        hdr.mat_bytes[i] = bytes;
        cur += bytes;
    }
    std::string dst_path = out_path ? std::string(out_path) : (std::string(gguf_path) + ".inkx");
    std::string tmp_path = dst_path + ".tmp." + std::to_string((long long)getpid());
    int ofd = open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (ofd < 0) { snprintf(err, errlen, "cannot create %s", tmp_path.c_str()); return -1; }
    fcntl(ofd, F_NOCACHE, 1);
    auto fail = [&](const char *msg) {
        snprintf(err, errlen, "%s", msg);
        close(ofd); unlink(tmp_path.c_str());
        return -1;
    };
    std::vector<uint8_t> hbuf(INKX_ALIGN, 0);
    memcpy(hbuf.data(), &hdr, sizeof hdr);
    if (!pwrite_all(ofd, hbuf.data(), INKX_ALIGN, 0)) return fail("drafter sidecar header write failed");
    std::vector<uint8_t> payload((size_t)(cur - INKX_ALIGN), 0);
    uint8_t *pbase = payload.data();
    const uint8_t *fbase = f->base;
    const InkdHeader *hp = &hdr;
    const auto *mp = mats.data();
    dispatch_apply(mats.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
        const gguf_tensor *t = mp[idx];
        const uint8_t *src = fbase + t->offset;
        uint8_t *dst = pbase + (hp->mat_off[idx] - INKX_ALIGN);
        repack_dense_any(t->type, src, dst, t->ne[1], t->ne[0], dense_fmt, true);
    });
    if (!pwrite_all(ofd, payload.data(), payload.size(), INKX_ALIGN)) return fail("drafter sidecar payload write failed");
    close(ofd);
    if (rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        snprintf(err, errlen, "cannot rename %s -> %s", tmp_path.c_str(), dst_path.c_str());
        return -1;
    }
    return 0;
}

int ink_pack_sidecar_ex(const char *gguf_path, const char *out_path, int dense_bits, char *err, size_t errlen) {
    return ink_pack_sidecar_rms(gguf_path, out_path, dense_bits, nullptr, err, errlen);
}

int ink_pack_sidecar_rms(const char *gguf_path, const char *out_path, int dense_bits, const char *side_path, char *err, size_t errlen) {
    uint32_t dense_fmt = 0;
    if (dense_bits == 8) dense_fmt = 0;
    else if (dense_bits == 6) dense_fmt = 1;
    else if (dense_bits == 4) dense_fmt = 2;
    else if (dense_bits == 3) dense_fmt = 3;
    else if (dense_bits == INK_DENSE_T3) dense_fmt = DENSE_T3;
    else if (dense_bits == INK_DENSE_S2) dense_fmt = DENSE_S2;
    else { snprintf(err, errlen, "unsupported --dense %d (expected 8, 6, 4, 3, t3 or s2)", dense_bits); return -1; }
    std::vector<_Float16> rms;
    if (dense_fmt == DENSE_T3 && !read_dense_rms(side_path, rms, err, errlen)) return -1;
    ink_model *m = new ink_model();
    if (gguf_open(&m->f, gguf_path, err, errlen) != 0) { delete m; return -1; }
    const gguf_kv *arch = gguf_find_kv(&m->f, "general.architecture");
    if (arch && arch->type == 8 && arch->str_len == 6 && memcmp(arch->str, "dflash", 6) == 0) {
        if (dense_rotated(dense_fmt)) { snprintf(err, errlen, "drafters have no %s format, use q3", dense_fmt_name(dense_fmt)); gguf_close(&m->f); delete m; return -1; }
        int rc = pack_drafter_sidecar(&m->f, gguf_path, out_path, dense_fmt, err, errlen);
        gguf_close(&m->f); delete m;
        return rc;
    }
    if (!load_layout(m, err, errlen)) { gguf_close(&m->f); delete m; return -1; }
    if (dense_rotated(dense_fmt) && (m->is_dense_unrolled || m->L[0].q.t->type != GGUF_TYPE_Q8_0)) {
        snprintf(err, errlen, "dense %s needs a mixture-of-experts model with Q8_0 attention weights", dense_fmt_name(dense_fmt));
        gguf_close(&m->f); delete m; return -1;
    }
    std::string dst_path = out_path ? std::string(out_path) : (std::string(gguf_path) + ".inkx");
    std::string tmp_path = dst_path + ".tmp." + std::to_string((long long)getpid());
    int ofd = open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (ofd < 0) { snprintf(err, errlen, "cannot create %s", tmp_path.c_str()); gguf_close(&m->f); delete m; return -1; }
    fcntl(ofd, F_NOCACHE, 1);
    uint64_t gu_max = 0;
    for (int i = 0; i < N_LAYERS; i++) gu_max = std::max(gu_max, repacked_expert_bytes(m->L[i].gate_up.t->type, false));
    Inkx3Header hdr3{};
    Inkx2Header &hdr = hdr3.v2;
    const bool tq15 = m->L[0].gate_up.t->type == GGUF_TYPE_TQ1_5, v3 = m->is_pruned || tq15 || dense_rotated(dense_fmt);  // v3 records the expert format
    memcpy(hdr.magic, dense_fmt == DENSE_S2 ? "INKX0006" : dense_fmt == DENSE_T3 ? "INKX0005" : tq15 ? "INKX0004" : v3 ? "INKX0003" : "INKX0002", 8);
    hdr.gguf_size = m->f.size;
    hdr.dn_off = align_up(gu_max, 4096);
    hdr.dense_fmt = dense_fmt;
    for (int i = 0; i < N_LAYERS; i++) hdr3.n_experts[i] = (uint16_t)m->n_experts[i];
    hdr3.top_k = m->top_k;
    hdr3.expert_fmt = tq15 ? 2u : 0u;
    uint64_t cur = INKX_ALIGN;
    // Section 1: repacked dense attention projections (q8_step4 / q6_step4 / q4_step4 / q3_step4 / t3_unit / s2_unit).
    for (int i = 0; i < N_LAYERS; i++) {
        Layer &l = m->L[i];
        T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
        for (int d = 0; d < 9; d++) {
            if (!dptrs[d]->t || dptrs[d]->t->type != GGUF_TYPE_Q8_0) continue;
            uint64_t bytes = dense_tensor_bytes(dense_fmt, dptrs[d]->rows(), dptrs[d]->cols());
            cur = align_up(cur, 64);
            hdr.dense_off[i][d] = cur;
            hdr.dense_bytes[i][d] = bytes;
            cur += bytes;
        }
    }
    const uint64_t dense_end = cur;
    cur = align_up(cur, INKX_ALIGN);
    // Section 2: 16 KB-aligned repacked (gate_up + down) expert blobs.
    for (int i = 0; i < N_LAYERS; i++) {
        hdr.gu_bytes[i] = repacked_expert_bytes(m->L[i].gate_up.t->type, false);
        hdr.dn_bytes[i] = repacked_expert_bytes(m->L[i].down.t->type, true);
        hdr.blob_bytes[i] = hdr.dn_off + hdr.dn_bytes[i];
        hdr.expert_stride[i] = align_up(hdr.blob_bytes[i], INKX_ALIGN);
        hdr.layer_off[i] = cur;
        cur += (uint64_t)m->n_experts[i] * hdr.expert_stride[i];
    }
    auto fail = [&](const char *msg) {
        snprintf(err, errlen, "%s", msg);
        close(ofd); unlink(tmp_path.c_str()); gguf_close(&m->f); delete m;
        return -1;
    };
    std::vector<uint8_t> hbuf(INKX_ALIGN, 0);
    if (v3) memcpy(hbuf.data(), &hdr3, sizeof hdr3);
    else memcpy(hbuf.data(), &hdr, sizeof hdr);
    if (!pwrite_all(ofd, hbuf.data(), INKX_ALIGN, 0)) return fail("header write failed");

    // Repack all 24 layers' dense attention tensors in parallel, then write sequentially in one pass.
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    if (dense_end > INKX_ALIGN) {
        std::vector<uint8_t> dense_buf((size_t)(dense_end - INKX_ALIGN), 0);
        uint8_t *dbase = dense_buf.data();
        const uint8_t *fbase = m->f.base;
        const Inkx2Header *hp = &hdr;
        if (dense_fmt == DENSE_S2) {
            if (!pack_dense_s2(hdr, side_path, dbase, err, errlen)) return fail(std::string(err).c_str());
        } else if (dense_fmt == DENSE_T3) pack_dense_t3(m, hdr, rms.data(), dbase);
        else dispatch_apply(N_LAYERS, q, ^(size_t i) {
            const Layer &l = m->L[i];
            const T *dptrs[9] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink, &l.out, &l.k_conv_proj, &l.v_conv_proj};
            for (int d = 0; d < 9; d++) {
                if (!hp->dense_bytes[i][d]) continue;
                const uint8_t *src = fbase + dptrs[d]->file_off();
                uint8_t *dst = dbase + (hp->dense_off[i][d] - INKX_ALIGN);
                if (dense_fmt == 1) repack_q8_to_q6(src, dst, dptrs[d]->rows(), dptrs[d]->cols());
                else if (dense_fmt == 2) repack_q8_to_q4(src, dst, dptrs[d]->rows(), dptrs[d]->cols());
                else if (dense_fmt == 3) repack_q8_to_q3(src, dst, dptrs[d]->rows(), dptrs[d]->cols());
                else repack_q8_0(src, dst, dptrs[d]->rows(), dptrs[d]->cols());
            }
        });
        if (!pwrite_all(ofd, dense_buf.data(), dense_buf.size(), INKX_ALIGN)) return fail("dense write failed");
    }

    // Repack each layer's surviving experts in parallel into a single layer buffer, then write sequentially.
    std::vector<uint8_t> layer_buf;
    const uint8_t *fbase = m->f.base;
    for (int i = 0; i < N_LAYERS; i++) {
        const Layer &l = m->L[i];
        const uint64_t ne_i = m->n_experts[i];
        const uint64_t gu_b = l.gate_up.row_bytes() * l.gate_up.rows();
        const uint64_t dn_b = l.down.row_bytes() * l.down.rows();
        const uint64_t stride = hdr.expert_stride[i];
        const uint64_t dn_off = hdr.dn_off;
        const uint32_t gu_type = l.gate_up.t->type, dn_type = l.down.t->type;
        const uint8_t *gu_base = fbase + l.gate_up.file_off();
        const uint8_t *dn_base = fbase + l.down.file_off();
        layer_buf.assign((size_t)(ne_i * stride), 0);
        uint8_t *lbase = layer_buf.data();
        dispatch_apply((size_t)ne_i, q, ^(size_t e) {
            uint8_t *eb = lbase + (uint64_t)e * stride;
            repack_gate_up_expert(gu_type, gu_base + (uint64_t)e * gu_b, eb);
            repack_down_expert(dn_type, dn_base + (uint64_t)e * dn_b, eb + dn_off);
        });
        if (!pwrite_all(ofd, layer_buf.data(), layer_buf.size(), hdr.layer_off[i])) return fail("expert write failed");
    }
    close(ofd);
    if (rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        snprintf(err, errlen, "cannot rename %s -> %s", tmp_path.c_str(), dst_path.c_str());
        gguf_close(&m->f); delete m; return -1;
    }
    gguf_close(&m->f);
    delete m;
    return 0;
}

int ink_pack_sidecar(const char *gguf_path, const char *out_path, char *err, size_t errlen) {
    return ink_pack_sidecar_ex(gguf_path, out_path, 8, err, errlen);
}

// ------------------------------------------------------------------ session

static id<MTLBuffer> buf(ink_model *m, size_t floats) {
    id<MTLBuffer> b = [m->dev newBufferWithLength:floats * 4 options:MTLResourceStorageModeShared];
    memset(b.contents, 0, floats * 4);
    return b;
}
static id<MTLBuffer> pbuf(ink_model *m, size_t floats) {
    static const bool keep_shared = getenv("INK_DEBUG") != nullptr || getenv("INK_DEBUG_DIR") != nullptr;
    if (keep_shared) return buf(m, floats);
    return [m->dev newBufferWithLength:floats * 4 options:MTLResourceStorageModePrivate];
}

constexpr uint32_t ANE_WIDE = 2 * PB;
constexpr uint32_t PF_WIDE_MAX = 4 * ANE_WIDE;   // widest streamed prefill pass, see prefill_group
// TQ1_5 on the Neo, resident or streamed: exact tree verification, and ANE dense + MoE prefill in 1024-token passes.
// Streamed models gain twice, since each pass sweeps every layer's experts through the cache once.
static bool neo_tq15_model(const ink_model *m) {
    return m->is_pruned && m->has_repack_moe && m->has_repack_dense &&
           m->L[0].gate_up.t->type == GGUF_TYPE_TQ1_5 &&
           [m->dev.name isEqualToString:@"Apple A18 Pro"];
}
static bool neo_hybrid_model(const ink_model *m) { return !m->streaming && neo_tq15_model(m); }

// Selects the server's Neo draft scheduler. Its cost curves were measured on resident models, and
// using them for streamed ones was no faster, so those keep the generic curves.
int ink_model_is_neo_hybrid(const ink_model *m) { return m && neo_hybrid_model(m); }
int ink_model_top_k(const ink_model *m) { return m ? (int)m->top_k : TOP_K; }

// A streamed pass reads every expert once however many tokens it has, but scratch for all of them doesn't fit in the
// Neo's memory. Wide passes therefore take their tokens through each layer in groups, while its experts are loaded.
// Shortest streamed prompt that runs on the ANE, padded to the 1,024-token graph. The GPU is as fast near 250 tokens.
static int streamed_ane_min() {
    static const int v = getenv("INK_PF_ANE_FROM") ? std::max(64, std::min(atoi(getenv("INK_PF_ANE_FROM")), (int)ANE_WIDE)) : 320;
    return v;
}
static uint32_t prefill_group(const ink_model *m, uint32_t tokens) {
    return tokens > ANE_WIDE && m->streaming && neo_tq15_model(m) ? ANE_WIDE : tokens;
}

// Attention's precision mode. On the Neo the fast attention kernel is quicker, but the fast expert kernels are slower
// than their f32 versions, so streamed models use fast attention only. INK_PF sets both.
static int pf_attn_mode(const ink_model *m) {
    static const char *v = getenv("INK_PF_ATTN");
    if (v) return !strcmp(v, "fast") ? 2 : !strcmp(v, "exact") ? 1 : 0;
    return !getenv("INK_PF") && neo_tq15_model(m) ? 2 : pf_mode(m);
}

static void ensure_prefill_scratch(ink_session *s, size_t P) {
    ink_model *m = s->m;
    if (s->p_cap >= P) {
        if (s->dr && P > (size_t)PB && !s->p_dfeat) s->p_dfeat = pbuf(m, P * 4 * H);
        return;
    }
    const size_t P_attn = std::min<size_t>(P, PB);
    s->p_cap = P;
    s->p_tokens = buf(m, P);
    for (int k = 0; k < 4; k++) s->p_hb[k] = pbuf(m, P * H);
    s->p_slots = pbuf(m, 8 * P * H);
    if (s->dr && P > (size_t)PB) s->p_dfeat = pbuf(m, P * 4 * H);
    s->p_lists = P > PB && neo_tq15_model(m) ? buf(m, 128 * P) : pbuf(m, 128 * P);   // the hybrid planner edits these on the CPU
    P = prefill_group(m, (uint32_t)P);   // the rest is scratch for one group
    s->p_mixed = pbuf(m, P * 4 * H); s->p_msgs = pbuf(m, P * 4 * H); s->p_xin = pbuf(m, P * 4 * H);
    s->p_low = pbuf(m, P * 4 * 64); s->p_proj = pbuf(m, P * P_END);
    s->p_qn = pbuf(m, P_attn * 3072); s->p_rel = pbuf(m, P_attn * 24 * 1024);
    s->p_o = pbuf(m, P * 3072); s->p_a = pbuf(m, P * H); s->p_resid = pbuf(m, P * H); s->p_y = pbuf(m, P * 4 * H);
    s->p_router = pbuf(m, P * 128); s->p_ids = pbuf(m, P * 8); s->p_wts = pbuf(m, P * 8); s->p_counts = buf(m, 128);
    s->p_tiles = buf(m, 2 * (P * 8 / 32 + 128)); s->p_args = pbuf(m, 8);
    const size_t pf_act_w = std::max<size_t>(8u * FF, 2u * (size_t)m->dense_ff);
    const size_t pf_z_w = std::max<size_t>(8u * H, (size_t)m->dense_ff);
    s->p_act = pbuf(m, P * pf_act_w); s->p_z = pbuf(m, P * pf_z_w); s->p_m = pbuf(m, P * H); s->p_rinv = pbuf(m, P * 16);
    s->p_qh = pbuf(m, align_up(P_attn, 64) * 3072 / 2);   // head-major half Q staging for 64x64 pf_attn2_fast (<= 3 MB)
    if (s->lora) {
        s->p_lora_mid = buf(m, P * 8 * 128);
        if (s->lora->has_moe_gu) s->p_lora_gu = pbuf(m, P * 8 * 2 * FF);
    }
}

// ------------------------------------------------------------------ ANE Prefill Runtime (W8A8 dynamic-weight matmul)
struct AneApi {
    bool ok = false;
    __strong id<InkAneClient> client = nil;
    Class<InkAneModel> cModel = nil;
    Class<InkAneSurface> cSurf = nil;
    Class<InkAneWaitEvent> cWait = nil;
    Class<InkAneSignalEvent> cSig = nil;
    Class<InkAneSharedEvents> cEvs = nil;
    Class<InkAneRequest> cReq = nil;
};

// Testing: INK_DEBUG_ANE_FAIL=n reports the nth prefill request as failed.
static bool ane_debug_fail() {
    static const int at = getenv("INK_DEBUG_ANE_FAIL") ? atoi(getenv("INK_DEBUG_ANE_FAIL")) : 0;
    static std::atomic<int> count{0};
    return at > 0 && ++count == at;
}

static const AneApi &get_ane_api() {
    static const AneApi *api = []() {
        AneApi *a = new AneApi();
        @autoreleasepool {
            @try {
                if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW))
                    return a;
                struct Sig { const char *cls; char kind; const char *sel; const char *types; };
                static const Sig kSigs[] = {
                    {"_ANEClient", '+', "sharedConnection", "@@:"},
                    {"_ANEClient", '-', "compiledModelExistsFor:", "B@:@"},
                    {"_ANEClient", '-', "compileModel:options:qos:error:", "B@:@@I^@"},
                    {"_ANEClient", '-', "loadModel:options:qos:error:", "B@:@@I^@"},
                    {"_ANEClient", '-', "unloadModel:options:qos:error:", "B@:@@I^@"},
                    {"_ANEClient", '-', "purgeCompiledModel:", "v@:@"},
                    {"_ANEClient", '-', "evaluateWithModel:options:request:qos:error:", "B@:@@@I^@"},
                    {"_ANEModel", '+', "modelAtURL:key:", "@@:@@"},
                    {"_ANEModel", '-', "modelAttributes", "@@:"},
                    {"_ANEIOSurfaceObject", '+', "objectWithIOSurface:", "@@:^{__IOSurface=}"},
                    {"_ANESharedWaitEvent", '+', "waitEventWithValue:sharedEvent:eventType:", "@@:Q@Q"},
                    {"_ANESharedSignalEvent", '+', "signalEventWithValue:symbolIndex:eventType:sharedEvent:", "@@:QIq@"},
                    {"_ANESharedEvents", '+', "sharedEventsWithSignalEvents:waitEvents:", "@@:@@"},
                    {"_ANERequest", '+', "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:", "@@:@@@@@@@@@"},
                    {"_ANERequest", '-', "setCompletionHandler:", "v@:@?"},
                };
                for (const auto &s : kSigs) {
                    Class c = NSClassFromString(@(s.cls));
                    if (!c) return a;
                    SEL sel = sel_registerName(s.sel);
                    Method mt = (s.kind == '+') ? class_getClassMethod(c, sel) : class_getInstanceMethod(c, sel);
                    if (!mt) return a;
                    const char *enc = method_getTypeEncoding(mt);
                    if (!enc) return a;
                    std::string stripped;
                    for (const char *p = enc; *p; p++) if (*p < '0' || *p > '9') stripped.push_back(*p);
                    if (stripped != s.types) return a;
                }
                Class cClient = NSClassFromString(@"_ANEClient");
                id shared = [(Class<InkAneClient>)cClient sharedConnection];
                if (!shared || ![shared isKindOfClass:cClient]) return a;
                a->client = shared;
                a->cModel = (Class<InkAneModel>)NSClassFromString(@"_ANEModel");
                a->cSurf = (Class<InkAneSurface>)NSClassFromString(@"_ANEIOSurfaceObject");
                a->cWait = (Class<InkAneWaitEvent>)NSClassFromString(@"_ANESharedWaitEvent");
                a->cSig = (Class<InkAneSignalEvent>)NSClassFromString(@"_ANESharedSignalEvent");
                a->cEvs = (Class<InkAneSharedEvents>)NSClassFromString(@"_ANESharedEvents");
                a->cReq = (Class<InkAneRequest>)NSClassFromString(@"_ANERequest");
                a->ok = true;
            } @catch (NSException *) {
                a->ok = false;
            }
        }
        return a;
    }();
    return *api;
}

struct AneSurf {
    IOSurfaceRef ref = nullptr;
    id<MTLBuffer> buf = nil;
    id surf_obj = nil;
    uint32_t rows = 0, width = 0, eb = 0, stride_b = 0;
    uint64_t alloc_b = 0;

    bool create(id<MTLDevice> dev, Class<InkAneSurface> cSurf, uint32_t r, uint32_t w, bool is_int8) {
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
        if (IOSurfaceGetBytesPerRow(ref) != stride_b || IOSurfaceGetAllocSize(ref) != alloc_b) { release(); return false; }
        void *ptr = IOSurfaceGetBaseAddress(ref);
        buf = [dev newBufferWithBytesNoCopy:ptr length:alloc_b options:MTLResourceStorageModeShared deallocator:nil];
        if (!buf) { release(); return false; }
        surf_obj = [cSurf objectWithIOSurface:ref];
        if (!surf_obj) { release(); return false; }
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
        buf = nil;
        if (ref) { CFRelease(ref); ref = nullptr; }
        rows = width = eb = stride_b = 0; alloc_b = 0;
    }
};

struct AneDenseCtx {
    uint32_t N = 0;
    bool w8a16 = true;
    bool ready = false;
    std::atomic<bool> failed{false};
    id model = nil;
    id<MTLSharedEvent> ev = nil;
    uint64_t ev_val = 0;
    std::mutex mu;
    std::condition_variable cv;
    int inflight = 0;
    // QKV + Out surfaces (W8A16: int8 weights + fp16 per-row scales; FP16: fp16 weights; transient -> 0 MB steady-state)
    AneSurf w0, w1, w2, s0, s1, s2, x0, x1, x2, y_qkv;
    AneSurf w_out, s_out, x_out, y_out;
    // Pre-bound procedure arguments
    NSNumber *qkv_proc = nil, *out_proc = nil;
    NSArray *qkv_in_sep = nil, *qkv_in_shared = nil, *qkv_in_idx = nil, *qkv_out = nil, *qkv_out_idx = nil;
    NSArray *out_in = nil, *out_in_idx = nil, *out_out = nil, *out_out_idx = nil;

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return inflight == 0; });
    }

    void release() {
        wait_idle();
        const AneApi &a = get_ane_api();
        if (model && a.ok) {
            @try { [a.client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil]; } @catch (NSException *) {}
        }
        model = nil;
        qkv_proc = out_proc = nil;
        qkv_in_sep = qkv_in_shared = qkv_in_idx = qkv_out = qkv_out_idx = nil;
        out_in = out_in_idx = out_out = out_out_idx = nil;
        w0.release(); w1.release(); w2.release();
        s0.release(); s1.release(); s2.release();
        x0.release(); x1.release(); x2.release();
        y_qkv.release();
        w_out.release(); s_out.release(); x_out.release(); y_out.release();
        ev = nil;
        ev_val = 0;
        N = 0;
        ready = false;
        failed.store(false, std::memory_order_relaxed);
    }

    ~AneDenseCtx() { release(); }

    bool init(id<MTLDevice> dev, uint32_t n_bucket, bool use_w8a16) {
        if (ready && N == n_bucket && w8a16 == use_w8a16 && !failed.load(std::memory_order_acquire)) return true;
        release();
        const AneApi &a = get_ane_api();
        if (!a.ok) return false;
        ev = [dev newSharedEvent];
        if (!ev || ![(id)ev respondsToSelector:NSSelectorFromString(@"eventPort")]) { release(); return false; }
        ev_val = 0;
        N = n_bucket;
        w8a16 = use_w8a16;
        if (!w0.create(dev, a.cSurf, 6552, 2304, w8a16) || !w1.create(dev, a.cSurf, 1056, 2304, w8a16) ||
            !w2.create(dev, a.cSurf, 1056, 2304, w8a16) ||
            (w8a16 && (!s0.create(dev, a.cSurf, 6552, 1, false) || !s1.create(dev, a.cSurf, 1056, 1, false) ||
                       !s2.create(dev, a.cSurf, 1056, 1, false) || !s_out.create(dev, a.cSurf, 2304, 1, false))) ||
            !x0.create(dev, a.cSurf, 2304, N, false) || !x1.create(dev, a.cSurf, 2304, N, false) ||
            !x2.create(dev, a.cSurf, 2304, N, false) ||
            !y_qkv.create(dev, a.cSurf, 8664, N, false) ||
            !w_out.create(dev, a.cSurf, 2304, 3072, w8a16) ||
            !x_out.create(dev, a.cSurf, 3072, N, false) ||
            !y_out.create(dev, a.cSurf, 2304, N, false)) {
            release();
            return false;
        }

        const std::string sn = std::to_string(N);
        std::string mil = "program(1.3)\n{\n";
        if (w8a16) {
            mil += "    func qkv<ios18>(" +
                   w0.buf_type() + " w0, " + w1.buf_type() + " w1, " + w2.buf_type() + " w2, " +
                   s0.buf_type() + " s0, " + s1.buf_type() + " s1, " + s2.buf_type() + " s2, " +
                   x0.buf_type() + " x0, " + x1.buf_type() + " x1, " + x2.buf_type() + " x2) {\n";
        } else {
            mil += "    func qkv<ios18>(" +
                   w0.buf_type() + " w0, " + w1.buf_type() + " w1, " + w2.buf_type() + " w2, " +
                   x0.buf_type() + " x0, " + x1.buf_type() + " x1, " + x2.buf_type() + " x2) {\n";
        }
        auto emit_proj = [&](const char *idx, const char *rows_s) {
            std::string s(idx), r(rows_s);
            mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> x" + s + "t = tensor_buffer_to_tensor<ios17>(input = x" + s + ");\n";
            if (w8a16) {
                mil += "        tensor<int8, [1, 1, " + r + ", 2304]> w" + s + "t = tensor_buffer_to_tensor<ios17>(input = w" + s + ");\n";
                mil += "        tensor<fp16, [1, 1, " + r + ", 1]> s" + s + "t = tensor_buffer_to_tensor<ios17>(input = s" + s + ");\n";
                mil += "        tensor<fp16, [1, 1, " + r + ", 2304]> w" + s + "d = dequantize(input = w" + s + "t, scale = fp16(0.015625));\n";
                mil += "        tensor<fp16, [1, 1, " + r + ", " + sn + "]> m" + s + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w" + s + "d, y = x" + s + "t);\n";
                mil += "        tensor<fp16, [1, 1, " + r + ", " + sn + "]> y" + s + " = mul(x = m" + s + ", y = s" + s + "t);\n";
            } else {
                mil += "        tensor<fp16, [1, 1, " + r + ", 2304]> w" + s + "t = tensor_buffer_to_tensor<ios17>(input = w" + s + ");\n";
                mil += "        tensor<fp16, [1, 1, " + r + ", " + sn + "]> y" + s + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w" + s + "t, y = x" + s + "t);\n";
            }
        };
        emit_proj("0", "6552");
        emit_proj("1", "1056");
        emit_proj("2", "1056");
        mil += "        tensor<fp16, [1, 1, 8664, " + sn + "]> yt = concat(axis = int32(2), interleave = bool(false), values = (y0, y1, y2));\n";
        mil += "        " + y_qkv.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y_qkv.strides_str() + "));\n";
        mil += "    } -> (y);\n";
        if (w8a16) {
            mil += "    func out<ios18>(" + w_out.buf_type() + " w, " + s_out.buf_type() + " s, " + x_out.buf_type() + " x) {\n";
            mil += "        tensor<int8, [1, 1, 2304, 3072]> wt = tensor_buffer_to_tensor<ios17>(input = w);\n";
            mil += "        tensor<fp16, [1, 1, 2304, 1]> st = tensor_buffer_to_tensor<ios17>(input = s);\n";
            mil += "        tensor<fp16, [1, 1, 3072, " + sn + "]> xt = tensor_buffer_to_tensor<ios17>(input = x);\n";
            mil += "        tensor<fp16, [1, 1, 2304, 3072]> wd = dequantize(input = wt, scale = fp16(0.015625));\n";
            mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> mm = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd, y = xt);\n";
            mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> yt = mul(x = mm, y = st);\n";
        } else {
            mil += "    func out<ios18>(" + w_out.buf_type() + " w, " + x_out.buf_type() + " x) {\n";
            mil += "        tensor<fp16, [1, 1, 2304, 3072]> wt = tensor_buffer_to_tensor<ios17>(input = w);\n";
            mil += "        tensor<fp16, [1, 1, 3072, " + sn + "]> xt = tensor_buffer_to_tensor<ios17>(input = x);\n";
            mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wt, y = xt);\n";
        }
        mil += "        " + y_out.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y_out.strides_str() + "));\n";
        mil += "    } -> (y);\n}\n";

        uint64_t h = 14695981039346656037ull;
        for (char ch : mil) { h ^= (uint8_t)ch; h *= 1099511628211ull; }
        char keybuf[64];
        snprintf(keybuf, sizeof keybuf, "ink_dense_%s_%u_%016llx", w8a16 ? "w8a16" : "f16", N, (unsigned long long)h);
        std::string key(keybuf);

        char cdir[PATH_MAX];
        std::string base_dir = (confstr(_CS_DARWIN_USER_CACHE_DIR, cdir, sizeof cdir) > 0)
                             ? (std::string(cdir) + "/ink-ane") : std::string("/tmp/ink-ane");
        std::string dir = base_dir + "/" + key;
        @autoreleasepool {
            NSError *fm_err = nil;
            if (![[NSFileManager defaultManager] createDirectoryAtPath:@(dir.c_str()) withIntermediateDirectories:YES attributes:nil error:&fm_err]) {
                release(); return false;
            }
        }
        std::string mil_path = dir + "/model.mil";
        bool need_write = true;
        if (FILE *fp = fopen(mil_path.c_str(), "rb")) {
            fseek(fp, 0, SEEK_END);
            long sz = ftell(fp);
            if (sz == (long)mil.size()) {
                fseek(fp, 0, SEEK_SET);
                std::string cur(mil.size(), '\0');
                if (fread(&cur[0], 1, mil.size(), fp) == mil.size() && cur == mil) need_write = false;
            }
            fclose(fp);
        }
        if (need_write) {
            std::string tmp = mil_path + "." + std::to_string(getpid()) + ".tmp";
            FILE *fp = fopen(tmp.c_str(), "wb");
            if (!fp || fwrite(mil.data(), 1, mil.size(), fp) != mil.size() || fclose(fp) != 0) {
                if (fp) fclose(fp);
                unlink(tmp.c_str());
                release(); return false;
            }
            if (rename(tmp.c_str(), mil_path.c_str()) != 0) {
                unlink(tmp.c_str());
                release(); return false;
            }
        }

        @autoreleasepool {
            @try {
                model = [a.cModel modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
                if (!model) { release(); return false; }
                NSError *err = nil;
                BOOL compiled = [a.client compiledModelExistsFor:model];
                NSDictionary *copts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
                if (!compiled) {
                    if (![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err]) {
                        release(); return false;
                    }
                }
                if (![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    if (compiled) {
                        [a.client purgeCompiledModel:model];
                        err = nil;
                        if (![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err] ||
                            ![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                            model = nil; release(); return false;
                        }
                    } else {
                        model = nil; release(); return false;
                    }
                }
                NSDictionary *attrs = [model modelAttributes];
                NSDictionary *desc = [attrs isKindOfClass:NSDictionary.class] ? attrs[@"ANEFModelDescription"] : nil;
                NSArray *syms = [desc isKindOfClass:NSDictionary.class] ? desc[@"kANEFModelInputSymbolsArrayKey"] : nil;
                NSDictionary *pmap = [desc isKindOfClass:NSDictionary.class] ? desc[@"kANEFModelProcedureNameToIDMapKey"] : nil;
                NSArray *procs = [desc isKindOfClass:NSDictionary.class] ? desc[@"ANEFModelProcedures"] : nil;
                if (!syms || !pmap || !procs) { release(); return false; }
                NSNumber *qid = pmap[@"qkv"], *oid = pmap[@"out"];
                if (!qid || !oid) { release(); return false; }
                NSDictionary *qp = nil, *op = nil;
                for (NSDictionary *pe in procs) {
                    NSNumber *pid = pe[@"ANEFModelProcedureID"];
                    if ([pid isEqualToNumber:qid]) qp = pe;
                    if ([pid isEqualToNumber:oid]) op = pe;
                }
                if (!qp || !op) { release(); return false; }
                NSMutableDictionary *qmap_sep = [@{
                    @"w0": w0.surf_obj, @"w1": w1.surf_obj, @"w2": w2.surf_obj,
                    @"x0": x0.surf_obj, @"x1": x1.surf_obj, @"x2": x2.surf_obj,
                } mutableCopy];
                NSMutableDictionary *qmap_sh = [@{
                    @"w0": w0.surf_obj, @"w1": w1.surf_obj, @"w2": w2.surf_obj,
                    @"x0": x0.surf_obj, @"x1": x0.surf_obj, @"x2": x0.surf_obj,
                } mutableCopy];
                if (w8a16) {
                    qmap_sep[@"s0"] = s0.surf_obj; qmap_sep[@"s1"] = s1.surf_obj; qmap_sep[@"s2"] = s2.surf_obj;
                    qmap_sh[@"s0"] = s0.surf_obj;  qmap_sh[@"s1"] = s1.surf_obj;  qmap_sh[@"s2"] = s2.surf_obj;
                }
                NSArray *qi = qp[@"ANEFModelInputSymbolIndexArray"];
                NSMutableArray *qs = [NSMutableArray arrayWithCapacity:qi.count];
                NSMutableArray *qsh = [NSMutableArray arrayWithCapacity:qi.count];
                for (NSNumber *si in qi) {
                    NSString *sn2 = syms[si.unsignedIntegerValue];
                    id o1 = qmap_sep[sn2], o2 = qmap_sh[sn2];
                    if (!o1 || !o2) { release(); return false; }
                    [qs addObject:o1]; [qsh addObject:o2];
                }
                qkv_proc = qid;
                qkv_in_sep = [qs copy];
                qkv_in_shared = [qsh copy];
                qkv_in_idx = [qi copy];
                qkv_out = @[y_qkv.surf_obj];
                qkv_out_idx = [qp[@"ANEFModelOutputSymbolIndexArray"] copy];

                NSMutableDictionary *omap = [@{@"w": w_out.surf_obj, @"x": x_out.surf_obj} mutableCopy];
                if (w8a16) omap[@"s"] = s_out.surf_obj;
                NSArray *oi = op[@"ANEFModelInputSymbolIndexArray"];
                NSMutableArray *os = [NSMutableArray arrayWithCapacity:oi.count];
                for (NSNumber *si in oi) {
                    id o1 = omap[syms[si.unsignedIntegerValue]];
                    if (!o1) { release(); return false; }
                    [os addObject:o1];
                }
                out_proc = oid;
                out_in = [os copy];
                out_in_idx = [oi copy];
                out_out = @[y_out.surf_obj];
                out_out_idx = [op[@"ANEFModelOutputSymbolIndexArray"] copy];
                ready = true;
                if (getenv("INK_ANE_LOG")) {
                    auto timed_sync = [&](NSArray *inO, NSArray *inI, NSArray *outO, NSArray *outI, NSNumber *proc) -> double {
                        id req = [a.cReq requestWithInputs:inO inputIndices:inI outputs:outO outputIndices:outI
                                             weightsBuffer:nil perfStats:nil procedureIndex:proc sharedEvents:nil transactionHandle:nil];
                        double t0 = CFAbsoluteTimeGetCurrent();
                        [a.client evaluateWithModel:model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:nil];
                        double t1 = CFAbsoluteTimeGetCurrent();
                        [a.client evaluateWithModel:model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:nil];
                        return (CFAbsoluteTimeGetCurrent() - t1) * 1000.0 + 0.0 * (t1 - t0);
                    };
                    double qms = timed_sync(qkv_in_sep, qkv_in_idx, qkv_out, qkv_out_idx, qkv_proc);
                    double oms = timed_sync(out_in, out_in_idx, out_out, out_out_idx, out_proc);
                    fprintf(stderr, "ink: ANE dense prefill ready (%s, N=%u, key=%s, qkv=%.2fms, out=%.2fms)\n",
                            w8a16 ? "W8A16" : "FP16", N, key.c_str(), qms, oms);
                }
                return true;
            } @catch (NSException *ex) {
                if (getenv("INK_ANE_LOG"))
                    fprintf(stderr, "ink: ANE dense init exception: %s\n", ex.reason.UTF8String ?: "");
                release();
                return false;
            }
        }
    }

    bool enqueue(NSArray *inObjs, NSArray *inIdx, NSArray *outObjs, NSArray *outIdx, NSNumber *proc,
                 uint64_t wait_v, uint64_t sig_v) {
        if (!ready || failed.load(std::memory_order_acquire)) return false;
        const AneApi &a = get_ane_api();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return inflight < 8; });
            inflight++;
        }
        @autoreleasepool {
            @try {
                uint32_t sig_sym = [outIdx[0] unsignedIntValue];
                id we = [a.cWait waitEventWithValue:wait_v sharedEvent:ev eventType:0];
                id se = [a.cSig signalEventWithValue:sig_v symbolIndex:sig_sym eventType:0 sharedEvent:ev];
                id evs = [a.cEvs sharedEventsWithSignalEvents:@[se] waitEvents:@[we]];
                id req = [a.cReq requestWithInputs:inObjs inputIndices:inIdx outputs:outObjs outputIndices:outIdx
                                     weightsBuffer:nil perfStats:nil procedureIndex:proc sharedEvents:evs transactionHandle:nil];
                if (!req) {
                    std::lock_guard<std::mutex> lk(mu);
                    inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release);
                    return false;
                }
                AneDenseCtx *self_ptr = this;
                id<MTLSharedEvent> ev_ref = ev;
                [req setCompletionHandler:^(BOOL success, NSError *) {
                    if (!success) {
                        self_ptr->failed.store(true, std::memory_order_release);
                        if (ev_ref.signaledValue < sig_v) ev_ref.signaledValue = sig_v;
                    }
                    std::lock_guard<std::mutex> lk(self_ptr->mu);
                    self_ptr->inflight--;
                    self_ptr->cv.notify_all();
                }];
                NSError *err = nil;
                if (![a.client evaluateWithModel:model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    std::lock_guard<std::mutex> lk(mu);
                    inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            } @catch (NSException *) {
                std::lock_guard<std::mutex> lk(mu);
                inflight--; cv.notify_all();
                failed.store(true, std::memory_order_release);
                return false;
            }
        }
    }
};

// Separate ANE graphs share the eight packed weight slots. Only the
// activation surfaces and request bindings depend on the batch width.
struct AneMoeGraph {
    static constexpr uint32_t SLOTS = 8;
    struct Weights {
        AneSurf wgu, sgu, wdn, sdn;
        void release() { wgu.release(); sgu.release(); wdn.release(); sdn.release(); }
    };
    struct Slot {
        AneSurf x, y;
        NSArray *in_objs = nil, *out_objs = nil;
        void release() {
            in_objs = out_objs = nil;
            x.release(); y.release();
        }
    };
    uint32_t N = 0;
    bool ready = false;
    id model = nil;
    Slot slots[SLOTS];
    NSNumber *proc = nil;
    NSArray *in_idx = nil, *out_idx = nil;

    void release() {
        const AneApi &a = get_ane_api();
        if (model && a.ok) {
            @try { [a.client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil]; } @catch (NSException *) {}
        }
        model = nil; proc = nil; in_idx = out_idx = nil;
        for (uint32_t k = 0; k < SLOTS; k++) slots[k].release();
        N = 0; ready = false;
    }

    bool init(id<MTLDevice> dev, uint32_t n_bucket, Weights *weights) {
        const AneApi &a = get_ane_api();
        N = n_bucket;
        for (uint32_t k = 0; k < SLOTS; k++) {
            auto &sl = slots[k];
            if (!sl.x.create(dev, a.cSurf, 2304, N, false) || !sl.y.create(dev, a.cSurf, 2304, N, false)) {
                release(); return false;
            }
        }
        const std::string sn = std::to_string(N);
        auto &s0 = slots[0];
        std::string mil = "program(1.3)\n{\n    func main<ios18>(" +
                          weights[0].wgu.buf_type() + " wgu, " + weights[0].sgu.buf_type() + " sgu, " +
                          weights[0].wdn.buf_type() + " wdn, " + weights[0].sdn.buf_type() + " sdn, " + s0.x.buf_type() + " x) {\n";
        mil += "        tensor<int8, [1, 1, 2304, 2304]> wgut = tensor_buffer_to_tensor<ios17>(input = wgu);\n";
        mil += "        tensor<fp16, [1, 1, 2304, 1]> sgut = tensor_buffer_to_tensor<ios17>(input = sgu);\n";
        mil += "        tensor<int8, [1, 1, 2304, 1152]> wdnt = tensor_buffer_to_tensor<ios17>(input = wdn);\n";
        mil += "        tensor<fp16, [1, 1, 2304, 1]> sdnt = tensor_buffer_to_tensor<ios17>(input = sdn);\n";
        mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> xt = tensor_buffer_to_tensor<ios17>(input = x);\n";
        mil += "        tensor<fp16, [1, 1, 2304, 2304]> wgud = dequantize(input = wgut, scale = fp16(0.015625));\n";
        mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> gu0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wgud, y = xt);\n";
        mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> gu = mul(x = gu0, y = sgut);\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> g = slice_by_size(x = gu, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 1, 1152, " + sn + "]));\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> u = slice_by_size(x = gu, begin = tensor<int32, [4]>([0, 0, 1152, 0]), size = tensor<int32, [4]>([1, 1, 1152, " + sn + "]));\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> gsc = mul(x = g, y = fp16(0.25));\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> gth = tanh(x = gsc);\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> gcap = mul(x = gth, y = fp16(4.0));\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> gsig = sigmoid(x = g);\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> ga = mul(x = gcap, y = gsig);\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> usc = mul(x = u, y = fp16(0.04));\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> uth = tanh(x = usc);\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> ucap = mul(x = uth, y = fp16(25.0));\n";
        mil += "        tensor<fp16, [1, 1, 1152, " + sn + "]> h = mul(x = ga, y = ucap);\n";
        mil += "        tensor<fp16, [1, 1, 2304, 1152]> wdnd = dequantize(input = wdnt, scale = fp16(0.015625));\n";
        mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> d0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wdnd, y = h);\n";
        mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> yt = mul(x = d0, y = sdnt);\n";
        mil += "        " + s0.y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + s0.y.strides_str() + "));\n";
        mil += "    } -> (y);\n}\n";

        uint64_t h = 14695981039346656037ull;
        for (char ch : mil) { h ^= (uint8_t)ch; h *= 1099511628211ull; }
        char keybuf[64];
        snprintf(keybuf, sizeof keybuf, "ink_moe_w8a16_%u_%016llx", N, (unsigned long long)h);
        std::string key(keybuf);
        char cdir[PATH_MAX];
        std::string base_dir = (confstr(_CS_DARWIN_USER_CACHE_DIR, cdir, sizeof cdir) > 0)
                             ? (std::string(cdir) + "/ink-ane") : std::string("/tmp/ink-ane");
        std::string dir = base_dir + "/" + key;
        @autoreleasepool {
            NSError *fm_err = nil;
            if (![[NSFileManager defaultManager] createDirectoryAtPath:@(dir.c_str()) withIntermediateDirectories:YES attributes:nil error:&fm_err]) {
                release(); return false;
            }
        }
        std::string mil_path = dir + "/model.mil";
        bool need_write = true;
        if (FILE *fp = fopen(mil_path.c_str(), "rb")) {
            fseek(fp, 0, SEEK_END);
            long sz = ftell(fp);
            if (sz == (long)mil.size()) {
                fseek(fp, 0, SEEK_SET);
                std::string cur(mil.size(), '\0');
                if (fread(&cur[0], 1, mil.size(), fp) == mil.size() && cur == mil) need_write = false;
            }
            fclose(fp);
        }
        if (need_write) {
            std::string tmp = mil_path + "." + std::to_string(getpid()) + ".tmp";
            FILE *fp = fopen(tmp.c_str(), "wb");
            if (!fp || fwrite(mil.data(), 1, mil.size(), fp) != mil.size() || fclose(fp) != 0) {
                if (fp) fclose(fp); unlink(tmp.c_str()); release(); return false;
            }
            if (rename(tmp.c_str(), mil_path.c_str()) != 0) { unlink(tmp.c_str()); release(); return false; }
        }
        @autoreleasepool {
            @try {
                model = [a.cModel modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
                if (!model) { release(); return false; }
                NSError *err = nil;
                BOOL compiled = [a.client compiledModelExistsFor:model];
                NSDictionary *copts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
                if (!compiled && ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    release(); return false;
                }
                if (![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    if (compiled) {
                        [a.client purgeCompiledModel:model];
                        err = nil;
                        if (![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err] ||
                            ![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                            model = nil; release(); return false;
                        }
                    } else { model = nil; release(); return false; }
                }
                NSDictionary *attrs = [model modelAttributes];
                NSDictionary *desc = [attrs isKindOfClass:NSDictionary.class] ? attrs[@"ANEFModelDescription"] : nil;
                NSArray *syms = [desc isKindOfClass:NSDictionary.class] ? desc[@"kANEFModelInputSymbolsArrayKey"] : nil;
                NSArray *procs = [desc isKindOfClass:NSDictionary.class] ? desc[@"ANEFModelProcedures"] : nil;
                if (!syms || !procs || procs.count == 0) { release(); return false; }
                NSDictionary *p0 = procs[0];
                proc = p0[@"ANEFModelProcedureID"] ?: @(0);
                in_idx = [p0[@"ANEFModelInputSymbolIndexArray"] copy];
                out_idx = [p0[@"ANEFModelOutputSymbolIndexArray"] copy];
                for (uint32_t k = 0; k < SLOTS; k++) {
                    auto &sl = slots[k];
                    NSDictionary *mp = @{@"wgu": weights[k].wgu.surf_obj, @"sgu": weights[k].sgu.surf_obj,
                                         @"wdn": weights[k].wdn.surf_obj, @"sdn": weights[k].sdn.surf_obj, @"x": sl.x.surf_obj};
                    NSMutableArray *arr = [NSMutableArray arrayWithCapacity:in_idx.count];
                    for (NSNumber *si in in_idx) {
                        id o1 = mp[syms[si.unsignedIntegerValue]];
                        if (!o1) { release(); return false; }
                        [arr addObject:o1];
                    }
                    sl.in_objs = [arr copy];
                    sl.out_objs = @[sl.y.surf_obj];
                }
                ready = true;
                if (getenv("INK_ANE_LOG")) {
                    id req = [a.cReq requestWithInputs:slots[0].in_objs inputIndices:in_idx outputs:slots[0].out_objs outputIndices:out_idx
                                         weightsBuffer:nil perfStats:nil procedureIndex:proc sharedEvents:nil transactionHandle:nil];
                    [a.client evaluateWithModel:model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:nil];
                    double t1 = CFAbsoluteTimeGetCurrent();
                    [a.client evaluateWithModel:model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:nil];
                    fprintf(stderr, "ink: ANE fused MoE prefill ready (W8A16, N=%u, key=%s, expert=%.2fms)\n",
                            N, key.c_str(), (CFAbsoluteTimeGetCurrent() - t1) * 1000.0);
                }
                return true;
            } @catch (NSException *ex) {
                if (getenv("INK_ANE_LOG"))
                    fprintf(stderr, "ink: ANE MoE init exception: %s\n", ex.reason.UTF8String ?: "");
                release();
                return false;
            }
        }
    }

};

struct AneMoeCtx {
    static constexpr uint32_t SLOTS = AneMoeGraph::SLOTS;
    static constexpr uint32_t WAVE = SLOTS / 2;
    AneMoeGraph::Weights weights[SLOTS];
    AneMoeGraph primary, medium, small;
    std::atomic<bool> failed{false};
    id<MTLSharedEvent> ev = nil;       // ANE -> ANE / ANE -> GPU completion event
    id<MTLSharedEvent> ev_pack = nil;  // GPU -> ANE wave-pack ready event (eliminates inter-wave ANE bubbles)
    uint64_t ev_val = 0;
    uint64_t pack_val = 0;
    std::mutex mu;
    std::condition_variable cv;
    int inflight = 0;

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return inflight == 0; });
    }
    void release() {
        wait_idle();
        small.release(); medium.release(); primary.release();
        for (auto &w : weights) w.release();
        ev = nil; ev_pack = nil; ev_val = 0; pack_val = 0;
        failed.store(false, std::memory_order_relaxed);
    }
    ~AneMoeCtx() { release(); }

    bool init(id<MTLDevice> dev, uint32_t n_bucket, bool adaptive) {
        if (primary.ready && primary.N == n_bucket && !failed.load(std::memory_order_acquire)) return true;
        release();
        const AneApi &a = get_ane_api();
        if (!a.ok) return false;
        ev = [dev newSharedEvent];
        ev_pack = [dev newSharedEvent];
        if (!ev || !ev_pack || ![(id)ev respondsToSelector:NSSelectorFromString(@"eventPort")]) { release(); return false; }
        for (auto &sl : weights) {
            if (!sl.wgu.create(dev, a.cSurf, 2304, 2304, true) || !sl.sgu.create(dev, a.cSurf, 2304, 1, false) ||
                !sl.wdn.create(dev, a.cSurf, 2304, 1152, true) || !sl.sdn.create(dev, a.cSurf, 2304, 1, false)) {
                release(); return false;
            }
        }
        if (!primary.init(dev, n_bucket, weights)) { release(); return false; }
        // Smaller graphs are optional. A failed load leaves ready false,
        // so graph_for falls back to the next available width.
        if (adaptive) {
            medium.init(dev, 128, weights);
            small.init(dev, 64, weights);
        }
        return true;
    }

    AneMoeGraph *graph_for(uint32_t rows) {
        if (small.ready && rows <= small.N) return &small;
        if (medium.ready && rows <= medium.N) return &medium;
        return &primary;
    }

    bool enqueue_slot(AneMoeGraph &graph, uint32_t si, uint64_t pack_wait_v, uint64_t ane_wait_v, uint64_t sig_v) {
        if (!graph.ready || si >= SLOTS || failed.load(std::memory_order_acquire)) return false;
        const AneApi &a = get_ane_api();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return inflight < 12; });
            inflight++;
        }
        @autoreleasepool {
            @try {
                NSMutableArray *waits = [NSMutableArray arrayWithCapacity:2];
                if (pack_wait_v > 0) [waits addObject:[a.cWait waitEventWithValue:pack_wait_v sharedEvent:ev_pack eventType:0]];
                if (ane_wait_v > 0)  [waits addObject:[a.cWait waitEventWithValue:ane_wait_v  sharedEvent:ev      eventType:0]];
                id se = [a.cSig signalEventWithValue:sig_v symbolIndex:0 eventType:0 sharedEvent:ev];
                id evs = [a.cEvs sharedEventsWithSignalEvents:@[se] waitEvents:waits];
                id req = [a.cReq requestWithInputs:graph.slots[si].in_objs inputIndices:graph.in_idx outputs:graph.slots[si].out_objs outputIndices:graph.out_idx
                                     weightsBuffer:nil perfStats:nil procedureIndex:graph.proc sharedEvents:evs transactionHandle:nil];
                if (!req) {
                    std::lock_guard<std::mutex> lk(mu);
                    inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release);
                    return false;
                }
                AneMoeCtx *self_ptr = this;
                id<MTLSharedEvent> ev_ref = ev;
                [req setCompletionHandler:^(BOOL success, NSError *) {
                    if (!success || ane_debug_fail()) {
                        self_ptr->failed.store(true, std::memory_order_release);
                        if (ev_ref.signaledValue < sig_v) ev_ref.signaledValue = sig_v;
                    }
                    std::lock_guard<std::mutex> lk(self_ptr->mu);
                    self_ptr->inflight--;
                    self_ptr->cv.notify_all();
                }];
                NSError *err = nil;
                if (![a.client evaluateWithModel:graph.model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    std::lock_guard<std::mutex> lk(mu);
                    inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            } @catch (NSException *) {
                std::lock_guard<std::mutex> lk(mu);
                inflight--; cv.notify_all();
                failed.store(true, std::memory_order_release);
                return false;
            }
        }
    }
};

struct AneDFlash2Ctx {
    struct Proc {
        NSNumber *pid = nil;
        NSArray *in_objs = nil, *in_idx = nil, *out_objs = nil, *out_idx = nil;
        uint32_t sig_sym = 0; // strictly-last data-dependent output symbol index (qkv or gate)
    };
    uint32_t n_layers = 0;
    bool ready = false;
    std::atomic<bool> failed{false};
    id model = nil;
    id<MTLSharedEvent> ev = nil;
    uint64_t ev_val = 0;
    std::mutex mu;
    std::condition_variable cv;
    int inflight = 0;
    AneSurf s_h[2], s_dyn[2], s_qkv, s_ao, s_hid, s_gate;
    std::vector<Proc> procs;

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return inflight == 0; });
    }

    void release() {
        wait_idle();
        const AneApi &a = get_ane_api();
        if (model && a.ok) {
            @try { [a.client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil]; } @catch (NSException *) {}
        }
        model = nil;
        procs.clear();
        for (int i = 0; i < 2; i++) { s_h[i].release(); s_dyn[i].release(); }
        s_qkv.release(); s_ao.release(); s_hid.release(); s_gate.release();
        ev = nil; ev_val = 0;
        n_layers = 0; ready = false;
        failed.store(false, std::memory_order_relaxed);
    }

    ~AneDFlash2Ctx() { release(); }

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

    static void dequant_row_f32(const uint8_t *base, const T &t, uint64_t row, float *out) {
        const uint64_t cols = t.cols(), rb = t.row_bytes();
        const uint8_t *rp = base + t.off() + row * rb;
        if (t.t->type == GGUF_TYPE_Q8_0) {
            const uint64_t nb = cols / 32u;
            for (uint64_t b = 0; b < nb; b++) {
                _Float16 dh; memcpy(&dh, rp + b * 34u, 2);
                float d = (float)dh;
                const int8_t *q = (const int8_t *)(rp + b * 34u + 2u);
                for (int j = 0; j < 32; j++) out[b * 32u + j] = (float)q[j] * d;
            }
        } else if (t.t->type == GGUF_TYPE_Q6_K) {
            const uint64_t nst = cols / 256u;
            for (uint64_t st = 0; st < nst; st++) dequant_q6k_256(rp + st * 210u, out + st * 256u);
        } else if (t.t->type == GGUF_TYPE_Q4_K) {
            const uint64_t nst = cols / 256u;
            for (uint64_t st = 0; st < nst; st++) {
                const uint8_t *bk = rp + st * 144u;
                _Float16 dh, mh; memcpy(&dh, bk, 2); memcpy(&mh, bk + 2, 2);
                float d = (float)dh, mn = (float)mh;
                const uint8_t *sc = bk + 4, *qs = bk + 16;
                float *dst = out + st * 256u;
                for (int j = 0; j < 8; j += 2) {
                    uint8_t s0, m0, s1, m1;
                    if (j < 4) {
                        s0 = sc[j] & 63u; m0 = sc[j + 4] & 63u;
                        s1 = sc[j + 1] & 63u; m1 = sc[j + 5] & 63u;
                    } else {
                        s0 = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4);
                        m0 = (sc[j + 4] >> 4)   | ((sc[j] >> 6) << 4);
                        s1 = (sc[j + 5] & 0xFu) | ((sc[j - 3] >> 6) << 4);
                        m1 = (sc[j + 5] >> 4)   | ((sc[j + 1] >> 6) << 4);
                    }
                    float d0 = d * (float)s0, b0 = mn * (float)m0;
                    float d1 = d * (float)s1, b1 = mn * (float)m1;
                    const uint8_t *q = qs + (j / 2) * 32;
                    for (int l = 0; l < 32; l++) {
                        dst[j * 32 + l]      = d0 * (float)(q[l] & 0xFu) - b0;
                        dst[(j + 1) * 32 + l] = d1 * (float)(q[l] >> 4) - b1;
                    }
                }
            }
        } else if (t.t->type == GGUF_TYPE_F32) {
            memcpy(out, rp, cols * sizeof(float));
        } else {
            memset(out, 0, cols * sizeof(float));
        }
    }

    static std::string emit_quant_mat(BlobWriter &bf, const uint8_t *base, const std::string &name,
                                      const std::vector<const T *> &mats, bool use_int8) {
        uint64_t total_rows = 0, cols = mats[0]->cols();
        for (const T *t : mats) total_rows += t->rows();
        std::vector<uint8_t> qbuf(use_int8 ? (size_t)total_rows * cols : (size_t)total_rows * (cols / 2u));
        std::vector<_Float16> sbuf((size_t)total_rows);

        struct Slice { const T *t; uint64_t r0, nr; };
        std::vector<Slice> slices;
        uint64_t rcur = 0;
        for (const T *t : mats) { slices.push_back({t, rcur, t->rows()}); rcur += t->rows(); }

        for (const auto &sl : slices) {
            const T *tp = sl.t;
            const uint64_t r0 = sl.r0, nr = sl.nr;
            uint8_t *qdst = qbuf.data();
            _Float16 *sdst = sbuf.data();
            dispatch_apply((size_t)nr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ri) {
                std::vector<float> row((size_t)cols);
                dequant_row_f32(base, *tp, (uint64_t)ri, row.data());
                float am = 0.f;
                for (uint64_t c = 0; c < cols; c++) { float a = fabsf(row[c]); if (a > am) am = a; }
                const uint64_t gr = r0 + (uint64_t)ri;
                if (use_int8) {
                    _Float16 sh = (_Float16)std::max(am / 127.f, 1e-7f);
                    sdst[gr] = sh;
                    float inv = 1.f / (float)sh;
                    int8_t *dst = (int8_t *)(qdst + gr * cols);
                    for (uint64_t c = 0; c < cols; c++) {
                        int q = (int)lrintf(row[c] * inv);
                        dst[c] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
                    }
                } else {
                    float best_err = 1e30f, best_sc = std::max(am / 7.5f, 1e-7f);
                    for (int k = 0; k <= 12; k++) {
                        float alpha = 1.f - 0.04f * (float)k;
                        float sc = std::max(am * alpha / 7.5f, 1e-7f);
                        float inv = 1.f / sc, err = 0.f;
                        for (uint64_t c = 0; c < cols; c++) {
                            float v = row[c];
                            int q = (int)lrintf(v * inv);
                            q = q < -8 ? -8 : q > 7 ? 7 : q;
                            float e = v - (float)q * sc;
                            err += e * e;
                        }
                        if (err < best_err) { best_err = err; best_sc = sc; }
                    }
                    _Float16 sh = (_Float16)best_sc;
                    sdst[gr] = sh;
                    float inv = (float)sh > 0.f ? (1.f / (float)sh) : 0.f;
                    uint8_t *dst = qdst + gr * (cols / 2u);
                    for (uint64_t c = 0; c < cols; c += 2u) {
                        int q0 = (int)lrintf(row[c] * inv);
                        int q1 = (int)lrintf(row[c + 1u] * inv);
                        q0 = q0 < -8 ? -8 : q0 > 7 ? 7 : q0;
                        q1 = q1 < -8 ? -8 : q1 > 7 ? 7 : q1;
                        dst[c >> 1] = (uint8_t)((q0 & 0xFu) | ((q1 & 0xFu) << 4u));
                    }
                }
            });
        }
        uint64_t ow = bf.add(use_int8 ? 4u : 8u, qbuf.data(), qbuf.size());
        uint64_t os = bf.add(1u, sbuf.data(), sbuf.size() * sizeof(_Float16));
        std::string dt = use_int8 ? "int8" : "int4";
        std::string rstr = std::to_string(total_rows), cstr = std::to_string(cols);
        return "        tensor<fp16, [" + rstr + ", " + cstr + ", 1, 1]> " + name +
               " = constexpr_blockwise_shift_scale(data = tensor<" + dt + ", [" + rstr + ", " + cstr +
               ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ow) +
               "))), scale = tensor<fp16, [" + rstr + ", 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
               std::to_string(os) + "))));\n";
    }

    static std::string emit_conv(const std::string &out, const std::string &in, const std::string &w, uint32_t co) {
        return "        tensor<fp16, [1, " + std::to_string(co) + ", 1, 8]> " + out +
               " = conv(x = " + in + ", weight = " + w +
               ", strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n";
    }

    static std::string emit_rmsnorm(BlobWriter &bf, const uint8_t *base, const T &nw,
                                    const std::string &p, const std::string &in, const std::string &out) {
        const float *src = (const float *)(base + nw.off());
        std::vector<_Float16> h(H);
        for (int i = 0; i < H; i++) h[i] = (_Float16)src[i];
        uint64_t onw = bf.add(1u, h.data(), h.size() * sizeof(_Float16));
        std::string s;
        s += "        tensor<fp16, [1, 2304, 1, 1]> " + p + "_nw = const()[name = string(\"" + p + "_nw\"), val = tensor<fp16, [1, 2304, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(onw) + ")))];\n";
        // Overflow- and FTZ-proof FP16 RMSNorm: pre-scale by 1/16 so max(|x_s|) <= 4094 and 1/max >= 2.44e-4 (never subnormal!).
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_xs = mul(x = " + in + ", y = fp16(0.0625));\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_ax = abs(x = " + p + "_xs);\n";
        s += "        tensor<fp16, [1, 1, 1, 8]> " + p + "_mx = reduce_max(axes = tensor<int32, [1]>([1]), keep_dims = bool(true), x = " + p + "_ax);\n";
        s += "        tensor<fp16, [1, 1, 1, 8]> " + p + "_ms0 = add(x = " + p + "_mx, y = fp16(0.0001));\n";
        s += "        tensor<fp16, [1, 1, 1, 8]> " + p + "_im = pow(x = " + p + "_ms0, y = fp16(-1.0));\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_u = mul(x = " + p + "_xs, y = " + p + "_im);\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_sq = mul(x = " + p + "_u, y = " + p + "_u);\n";
        s += "        tensor<fp16, [1, 1, 1, 8]> " + p + "_ms = reduce_mean(axes = tensor<int32, [1]>([1]), keep_dims = bool(true), x = " + p + "_sq);\n";
        s += "        tensor<fp16, [1, 1, 1, 8]> " + p + "_ep = add(x = " + p + "_ms, y = fp16(0.00001));\n";
        s += "        tensor<fp16, [1, 1, 1, 8]> " + p + "_iv = pow(x = " + p + "_ep, y = fp16(-0.5));\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_n0 = mul(x = " + p + "_u, y = " + p + "_iv);\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + out + " = mul(x = " + p + "_n0, y = " + p + "_nw);\n";
        return s;
    }

    static std::string emit_d2_conv(BlobWriter &bf, const uint8_t *base, const T &cbase, int side,
                                    const std::string &p, const std::string &in, const std::string &dyn, const std::string &out) {
        const float *src = (const float *)(base + cbase.off()) + (side == 0 ? 0 : 4608);
        std::vector<_Float16> hb0(H), hb1(H);
        for (int i = 0; i < H; i++) { hb0[i] = (_Float16)src[i]; hb1[i] = (_Float16)src[H + i]; }
        uint64_t ob0 = bf.add(1u, hb0.data(), hb0.size() * sizeof(_Float16));
        uint64_t ob1 = bf.add(1u, hb1.data(), hb1.size() * sizeof(_Float16));
        int d0 = side == 0 ? 0 : 288;
        int d1 = side == 0 ? 144 : 432;
        std::string s;
        s += "        tensor<fp16, [1, 2304, 1, 1]> " + p + "_b0 = const()[name = string(\"" + p + "_b0\"), val = tensor<fp16, [1, 2304, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ob0) + ")))];\n";
        s += "        tensor<fp16, [1, 2304, 1, 1]> " + p + "_b1 = const()[name = string(\"" + p + "_b1\"), val = tensor<fp16, [1, 2304, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ob1) + ")))];\n";
        s += "        tensor<fp16, [1, 144, 1, 8]> " + p + "_d0 = slice_by_size(x = " + dyn + ", begin = tensor<int32, [4]>([0, " + std::to_string(d0) + ", 0, 0]), size = tensor<int32, [4]>([1, 144, 1, 8]));\n";
        s += "        tensor<fp16, [1, 144, 1, 8]> " + p + "_d1 = slice_by_size(x = " + dyn + ", begin = tensor<int32, [4]>([0, " + std::to_string(d1) + ", 0, 0]), size = tensor<int32, [4]>([1, 144, 1, 8]));\n";
        s += "        tensor<fp16, [1, 144, 16, 8]> " + p + "_t0 = tile(reps = tensor<int32, [4]>([1, 1, 16, 1]), x = " + p + "_d0);\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_e0 = reshape(shape = tensor<int32, [4]>([1, 2304, 1, 8]), x = " + p + "_t0);\n";
        s += "        tensor<fp16, [1, 144, 16, 8]> " + p + "_t1 = tile(reps = tensor<int32, [4]>([1, 1, 16, 1]), x = " + p + "_d1);\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_e1 = reshape(shape = tensor<int32, [4]>([1, 2304, 1, 8]), x = " + p + "_t1);\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_w0 = add(x = " + p + "_b0, y = " + p + "_e0);\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_w1 = add(x = " + p + "_b1, y = " + p + "_e1);\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_m0 = mul(x = " + p + "_w0, y = " + in + ");\n";
        s += "        tensor<fp16, [1, 2304, 1, 7]> " + p + "_sl = slice_by_size(x = " + in + ", begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 2304, 1, 7]));\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_xp = pad(constant_val = fp16(0.0), mode = string(\"constant\"), pad = tensor<int32, [8]>([0, 0, 0, 0, 0, 0, 1, 0]), x = " + p + "_sl);\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + p + "_m1 = mul(x = " + p + "_w1, y = " + p + "_xp);\n";
        s += "        tensor<fp16, [1, 2304, 1, 8]> " + out + " = add(x = " + p + "_m0, y = " + p + "_m1);\n";
        return s;
    }

    bool init(ink_drafter *d) {
        release();
        if (!d || !d->is_dflash2 || d->d2_n_layers < 1u || d->d2_n_layers > 5u) return false;
        const AneApi &a = get_ane_api();
        if (!a.ok) return false;
        id<MTLDevice> dev = d->m->dev;
        ev = [dev newSharedEvent];
        if (!ev || ![(id)ev respondsToSelector:NSSelectorFromString(@"eventPort")]) { release(); return false; }
        ev_val = 0;
        n_layers = d->d2_n_layers;
        for (int i = 0; i < 2; i++) {
            if (!s_h[i].create(dev, a.cSurf, H, DBLOCK, false) ||
                !s_dyn[i].create(dev, a.cSurf, 576u, DBLOCK, false)) { release(); return false; }
        }
        if (!s_qkv.create(dev, a.cSurf, 6144u, DBLOCK, false) ||
            !s_ao.create(dev, a.cSurf, 4096u, DBLOCK, false) ||
            !s_hid.create(dev, a.cSurf, H, DBLOCK, false) ||
            !s_gate.create(dev, a.cSurf, 256u, DBLOCK, false)) { release(); return false; }

        const bool use_w8 = getenv("INK_ANE_D2_W8") != nullptr;
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](const void *p, size_t n) {
            const uint8_t *b = (const uint8_t *)p;
            for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
        };
        const char *ver = use_w8 ? "ink_d2_ane_w8_v4" : "ink_d2_ane_w4_v4";
        mix(ver, strlen(ver));
        mix(&d->f.size, sizeof d->f.size);
        mix(&n_layers, sizeof n_layers);
        for (uint32_t li = 0; li < n_layers; li++) {
            mix(d->f.base + d->L2[li].q.off(), std::min<size_t>(256, d->L2[li].q.t->size));
            mix(d->f.base + d->L2[li].down.off(), std::min<size_t>(256, d->L2[li].down.t->size));
        }
        mix(d->f.base + d->d2_sel_hid.off(), std::min<size_t>(256, d->d2_sel_hid.t->size));
        char keybuf[64];
        snprintf(keybuf, sizeof keybuf, "ink_d2_%s_%u_%016llx", use_w8 ? "w8" : "w4", n_layers, (unsigned long long)h);
        std::string key(keybuf);

        char cdir[PATH_MAX];
        std::string base_dir = (confstr(_CS_DARWIN_USER_CACHE_DIR, cdir, sizeof cdir) > 0)
                             ? (std::string(cdir) + "/ink-ane") : std::string("/tmp/ink-ane");
        std::string dir = base_dir + "/" + key;
        @autoreleasepool {
            NSError *fm_err = nil;
            if (![[NSFileManager defaultManager] createDirectoryAtPath:@((dir + "/weights").c_str()) withIntermediateDirectories:YES attributes:nil error:&fm_err]) {
                release(); return false;
            }
        }

        auto write_mil_and_weights = [&]() -> bool {
            const uint8_t *base = d->f.base;
            BlobWriter bf;
            std::string mil = "program(1.3)\n{\n";
            // pre0(h) -> (qkv, dyn)
            {
                const D2Layer &l0 = d->L2[0];
                mil += "    func pre0<ios18>(" + s_h[0].buf_type() + " h) {\n"
                       "        tensor<fp16, [1, 1, 2304, 8]> h0 = tensor_buffer_to_tensor<ios17>(input = h);\n"
                       "        tensor<fp16, [1, 2304, 1, 8]> ht = reshape(shape = tensor<int32, [4]>([1, 2304, 1, 8]), x = h0);\n";
                mil += emit_rmsnorm(bf, base, l0.attn_norm, "p0_an", "ht", "a0");
                mil += emit_quant_mat(bf, base, "p0_wcp", {&l0.attn_conv_proj}, true);
                mil += emit_conv("dyn0", "a0", "p0_wcp", 576u);
                mil += emit_d2_conv(bf, base, l0.attn_conv_base, 0, "p0_c0", "a0", "dyn0", "c0");
                mil += emit_quant_mat(bf, base, "p0_wqkv", {&l0.q, &l0.k, &l0.v}, use_w8);
                mil += emit_conv("qkv0", "c0", "p0_wqkv", 6144u);
                mil += "        tensor<fp16, [1, 1, 6144, 8]> qkv_r = reshape(shape = tensor<int32, [4]>([1, 1, 6144, 8]), x = qkv0);\n"
                       "        tensor<fp16, [1, 1, 576, 8]> dyn_r = reshape(shape = tensor<int32, [4]>([1, 1, 576, 8]), x = dyn0);\n"
                       "        " + s_qkv.buf_type() + " qkv = tensor_to_tensor_buffer<ios17>(input = qkv_r, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + s_qkv.strides_str() + "));\n"
                       "        " + s_dyn[0].buf_type() + " dyn = tensor_to_tensor_buffer<ios17>(input = dyn_r, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + s_dyn[0].strides_str() + "));\n"
                       "    } -> (qkv, dyn);\n";
            }
            // mid1..mid(nl-1)
            for (uint32_t li = 0; li + 1u < n_layers; li++) {
                const D2Layer &lc = d->L2[li], &ln = d->L2[li + 1u];
                std::string ls = std::to_string(li), nm = "mid" + std::to_string(li + 1u);
                mil += "    func " + nm + "<ios18>(" + s_h[0].buf_type() + " h_in, " + s_ao.buf_type() + " ao, " + s_dyn[0].buf_type() + " dyn_in) {\n"
                       "        tensor<fp16, [1, 1, 2304, 8]> h0 = tensor_buffer_to_tensor<ios17>(input = h_in);\n"
                       "        tensor<fp16, [1, 2304, 1, 8]> ht = reshape(shape = tensor<int32, [4]>([1, 2304, 1, 8]), x = h0);\n"
                       "        tensor<fp16, [1, 1, 4096, 8]> ao0 = tensor_buffer_to_tensor<ios17>(input = ao);\n"
                       "        tensor<fp16, [1, 4096, 1, 8]> aot = reshape(shape = tensor<int32, [4]>([1, 4096, 1, 8]), x = ao0);\n"
                       "        tensor<fp16, [1, 1, 576, 8]> d0 = tensor_buffer_to_tensor<ios17>(input = dyn_in);\n"
                       "        tensor<fp16, [1, 576, 1, 8]> dt = reshape(shape = tensor<int32, [4]>([1, 576, 1, 8]), x = d0);\n";
                mil += emit_quant_mat(bf, base, "m" + ls + "_wo", {&lc.out}, use_w8);
                mil += emit_conv("oy", "aot", "m" + ls + "_wo", 2304u);
                mil += emit_d2_conv(bf, base, lc.attn_conv_base, 1, "m" + ls + "_ac1", "oy", "dt", "oc1");
                mil += "        tensor<fp16, [1, 2304, 1, 8]> h1 = add(x = ht, y = oc1);\n";
                mil += emit_rmsnorm(bf, base, lc.ffn_norm, "m" + ls + "_fn", "h1", "fa");
                mil += emit_quant_mat(bf, base, "m" + ls + "_fcp", {&lc.ffn_conv_proj}, true);
                mil += emit_conv("fdyn", "fa", "m" + ls + "_fcp", 576u);
                mil += emit_d2_conv(bf, base, lc.ffn_conv_base, 0, "m" + ls + "_fc0", "fa", "fdyn", "fc0");
                mil += emit_quant_mat(bf, base, "m" + ls + "_wg", {&lc.gate}, use_w8);
                mil += emit_quant_mat(bf, base, "m" + ls + "_wu", {&lc.up}, use_w8);
                mil += emit_quant_mat(bf, base, "m" + ls + "_wd", {&lc.down}, use_w8);
                mil += emit_conv("g", "fc0", "m" + ls + "_wg", 6912u);
                mil += emit_conv("u", "fc0", "m" + ls + "_wu", 6912u);
                mil += "        tensor<fp16, [1, 6912, 1, 8]> gs = sigmoid(x = g);\n"
                       "        tensor<fp16, [1, 6912, 1, 8]> ga = mul(x = g, y = gs);\n"
                       "        tensor<fp16, [1, 6912, 1, 8]> ff = mul(x = ga, y = u);\n";
                mil += emit_conv("dn", "ff", "m" + ls + "_wd", 2304u);
                mil += emit_d2_conv(bf, base, lc.ffn_conv_base, 1, "m" + ls + "_fc1", "dn", "fdyn", "fc1");
                mil += "        tensor<fp16, [1, 2304, 1, 8]> h2 = add(x = h1, y = fc1);\n";
                mil += emit_rmsnorm(bf, base, ln.attn_norm, "m" + ls + "_nan", "h2", "na");
                mil += emit_quant_mat(bf, base, "m" + ls + "_ncp", {&ln.attn_conv_proj}, true);
                mil += emit_conv("ndyn", "na", "m" + ls + "_ncp", 576u);
                mil += emit_d2_conv(bf, base, ln.attn_conv_base, 0, "m" + ls + "_nc0", "na", "ndyn", "nc0");
                mil += emit_quant_mat(bf, base, "m" + ls + "_nqkv", {&ln.q, &ln.k, &ln.v}, use_w8);
                mil += emit_conv("nqkv", "nc0", "m" + ls + "_nqkv", 6144u);
                mil += "        tensor<fp16, [1, 1, 2304, 8]> h2_r = reshape(shape = tensor<int32, [4]>([1, 1, 2304, 8]), x = h2);\n"
                       "        tensor<fp16, [1, 1, 6144, 8]> qkv_r = reshape(shape = tensor<int32, [4]>([1, 1, 6144, 8]), x = nqkv);\n"
                       "        tensor<fp16, [1, 1, 576, 8]> dyn_r = reshape(shape = tensor<int32, [4]>([1, 1, 576, 8]), x = ndyn);\n"
                       "        " + s_h[0].buf_type() + " h_out = tensor_to_tensor_buffer<ios17>(input = h2_r, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + s_h[0].strides_str() + "));\n"
                       "        " + s_qkv.buf_type() + " qkv = tensor_to_tensor_buffer<ios17>(input = qkv_r, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + s_qkv.strides_str() + "));\n"
                       "        " + s_dyn[0].buf_type() + " dyn_out = tensor_to_tensor_buffer<ios17>(input = dyn_r, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + s_dyn[0].strides_str() + "));\n"
                       "    } -> (h_out, qkv, dyn_out);\n";
            }
            // post_last(h_in, ao, dyn_in) -> (hid, gate)
            {
                const D2Layer &ll = d->L2[n_layers - 1u];
                mil += "    func post_last<ios18>(" + s_h[0].buf_type() + " h_in, " + s_ao.buf_type() + " ao, " + s_dyn[0].buf_type() + " dyn_in) {\n"
                       "        tensor<fp16, [1, 1, 2304, 8]> h0 = tensor_buffer_to_tensor<ios17>(input = h_in);\n"
                       "        tensor<fp16, [1, 2304, 1, 8]> ht = reshape(shape = tensor<int32, [4]>([1, 2304, 1, 8]), x = h0);\n"
                       "        tensor<fp16, [1, 1, 4096, 8]> ao0 = tensor_buffer_to_tensor<ios17>(input = ao);\n"
                       "        tensor<fp16, [1, 4096, 1, 8]> aot = reshape(shape = tensor<int32, [4]>([1, 4096, 1, 8]), x = ao0);\n"
                       "        tensor<fp16, [1, 1, 576, 8]> d0 = tensor_buffer_to_tensor<ios17>(input = dyn_in);\n"
                       "        tensor<fp16, [1, 576, 1, 8]> dt = reshape(shape = tensor<int32, [4]>([1, 576, 1, 8]), x = d0);\n";
                mil += emit_quant_mat(bf, base, "pl_wo", {&ll.out}, use_w8);
                mil += emit_conv("oy", "aot", "pl_wo", 2304u);
                mil += emit_d2_conv(bf, base, ll.attn_conv_base, 1, "pl_ac1", "oy", "dt", "oc1");
                mil += "        tensor<fp16, [1, 2304, 1, 8]> h1 = add(x = ht, y = oc1);\n";
                mil += emit_rmsnorm(bf, base, ll.ffn_norm, "pl_fn", "h1", "fa");
                mil += emit_quant_mat(bf, base, "pl_fcp", {&ll.ffn_conv_proj}, true);
                mil += emit_conv("fdyn", "fa", "pl_fcp", 576u);
                mil += emit_d2_conv(bf, base, ll.ffn_conv_base, 0, "pl_fc0", "fa", "fdyn", "fc0");
                mil += emit_quant_mat(bf, base, "pl_wg", {&ll.gate}, use_w8);
                mil += emit_quant_mat(bf, base, "pl_wu", {&ll.up}, use_w8);
                mil += emit_quant_mat(bf, base, "pl_wd", {&ll.down}, use_w8);
                mil += emit_conv("g", "fc0", "pl_wg", 6912u);
                mil += emit_conv("u", "fc0", "pl_wu", 6912u);
                mil += "        tensor<fp16, [1, 6912, 1, 8]> gs = sigmoid(x = g);\n"
                       "        tensor<fp16, [1, 6912, 1, 8]> ga = mul(x = g, y = gs);\n"
                       "        tensor<fp16, [1, 6912, 1, 8]> ff = mul(x = ga, y = u);\n";
                mil += emit_conv("dn", "ff", "pl_wd", 2304u);
                mil += emit_d2_conv(bf, base, ll.ffn_conv_base, 1, "pl_fc1", "dn", "fdyn", "fc1");
                mil += "        tensor<fp16, [1, 2304, 1, 8]> h2 = add(x = h1, y = fc1);\n";
                mil += emit_rmsnorm(bf, base, d->out_norm, "pl_on", "h2", "hid_t");
                mil += emit_quant_mat(bf, base, "pl_sel", {&d->d2_sel_hid}, true);
                mil += emit_conv("gate_raw", "hid_t", "pl_sel", 256u);
                // Shift gate left by 1 so cols 0..6 hold d2_sel_hid(hid[1..7]) matching s->d_d2_gate!
                mil += "        tensor<fp16, [1, 256, 1, 7]> gate_sl = slice_by_size(x = gate_raw, begin = tensor<int32, [4]>([0, 0, 0, 1]), size = tensor<int32, [4]>([1, 256, 1, 7]));\n"
                       "        tensor<fp16, [1, 256, 1, 8]> gate_t = pad(constant_val = fp16(0.0), mode = string(\"constant\"), pad = tensor<int32, [8]>([0, 0, 0, 0, 0, 0, 0, 1]), x = gate_sl);\n"
                       "        tensor<fp16, [1, 1, 2304, 8]> hid_r = reshape(shape = tensor<int32, [4]>([1, 1, 2304, 8]), x = hid_t);\n"
                       "        tensor<fp16, [1, 1, 256, 8]> gate_r = reshape(shape = tensor<int32, [4]>([1, 1, 256, 8]), x = gate_t);\n"
                       "        " + s_hid.buf_type() + " hid = tensor_to_tensor_buffer<ios17>(input = hid_r, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + s_hid.strides_str() + "));\n"
                       "        " + s_gate.buf_type() + " gate = tensor_to_tensor_buffer<ios17>(input = gate_r, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + s_gate.strides_str() + "));\n"
                       "    } -> (hid, gate);\n}\n";
            }
            if (!bf.write(dir + "/weights/weight.bin")) return false;
            std::string mil_path = dir + "/model.mil";
            FILE *fp = fopen(mil_path.c_str(), "wb");
            if (!fp || fwrite(mil.data(), 1, mil.size(), fp) != mil.size() || fclose(fp) != 0) {
                if (fp) fclose(fp);
                return false;
            }
            return true;
        };

        @autoreleasepool {
            @try {
                model = [a.cModel modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
                if (!model) { release(); return false; }
                NSError *err = nil;
                BOOL compiled = [a.client compiledModelExistsFor:model];
                NSDictionary *copts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
                if (!compiled) {
                    if (!write_mil_and_weights() ||
                        ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err]) {
                        release(); return false;
                    }
                }
                if (![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    if (compiled) {
                        [a.client purgeCompiledModel:model];
                        err = nil;
                        if (!write_mil_and_weights() ||
                            ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err] ||
                            ![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                            model = nil; release(); return false;
                        }
                    } else {
                        model = nil; release(); return false;
                    }
                }
                NSDictionary *attrs = [model modelAttributes];
                NSDictionary *desc = [attrs isKindOfClass:NSDictionary.class] ? attrs[@"ANEFModelDescription"] : nil;
                NSArray *isyms = [desc isKindOfClass:NSDictionary.class] ? desc[@"kANEFModelInputSymbolsArrayKey"] : nil;
                NSArray *osyms = [desc isKindOfClass:NSDictionary.class] ? desc[@"kANEFModelOutputSymbolsArrayKey"] : nil;
                NSDictionary *pmap = [desc isKindOfClass:NSDictionary.class] ? desc[@"kANEFModelProcedureNameToIDMapKey"] : nil;
                NSArray *pdesc = [desc isKindOfClass:NSDictionary.class] ? desc[@"ANEFModelProcedures"] : nil;
                if (!isyms || !osyms || !pmap || !pdesc) { release(); return false; }

                auto bind_proc = [&](NSString *pname, NSDictionary *imap, NSDictionary *omap, NSString *sig_name, Proc &out) -> bool {
                    NSNumber *pid = pmap[pname];
                    if (!pid) return false;
                    NSDictionary *pe = nil;
                    for (NSDictionary *p in pdesc) if ([p[@"ANEFModelProcedureID"] isEqualToNumber:pid]) pe = p;
                    if (!pe) return false;
                    NSArray *qi = pe[@"ANEFModelInputSymbolIndexArray"];
                    NSArray *qo = pe[@"ANEFModelOutputSymbolIndexArray"];
                    NSMutableArray *ins = [NSMutableArray arrayWithCapacity:qi.count];
                    NSMutableArray *outs = [NSMutableArray arrayWithCapacity:qo.count];
                    for (NSNumber *ix in qi) {
                        NSString *sn = isyms[ix.unsignedIntegerValue];
                        id o = imap[sn];
                        if (!o) for (NSString *k in imap) if ([sn hasPrefix:[k stringByAppendingString:@"@"]]) { o = imap[k]; break; }
                        if (!o) return false;
                        [ins addObject:o];
                    }
                    bool found_sig = false;
                    for (NSNumber *ix in qo) {
                        NSString *sn = osyms[ix.unsignedIntegerValue];
                        id o = omap[sn];
                        if (!o) for (NSString *k in omap) if ([sn hasPrefix:[k stringByAppendingString:@"@"]]) { o = omap[k]; break; }
                        if (!o) return false;
                        if ([sn isEqualToString:sig_name] || [sn hasPrefix:[sig_name stringByAppendingString:@"@"]]) {
                            out.sig_sym = ix.unsignedIntValue;
                            found_sig = true;
                        }
                        [outs addObject:o];
                    }
                    if (!found_sig) return false;
                    out.pid = pid;
                    out.in_objs = [ins copy]; out.in_idx = [qi copy];
                    out.out_objs = [outs copy]; out.out_idx = [qo copy];
                    return true;
                };

                procs.resize(n_layers + 1u);
                if (!bind_proc(@"pre0", @{@"h": s_h[0].surf_obj}, @{@"qkv": s_qkv.surf_obj, @"dyn": s_dyn[0].surf_obj}, @"qkv", procs[0])) {
                    release(); return false;
                }
                for (uint32_t li = 0; li + 1u < n_layers; li++) {
                    uint32_t cur = li & 1u, nxt = cur ^ 1u;
                    NSString *nm = [NSString stringWithFormat:@"mid%u", li + 1u];
                    if (!bind_proc(nm,
                                   @{@"h_in": s_h[cur].surf_obj, @"ao": s_ao.surf_obj, @"dyn_in": s_dyn[cur].surf_obj},
                                   @{@"h_out": s_h[nxt].surf_obj, @"qkv": s_qkv.surf_obj, @"dyn_out": s_dyn[nxt].surf_obj},
                                   @"qkv", procs[li + 1u])) {
                        release(); return false;
                    }
                }
                {
                    uint32_t cur = (n_layers - 1u) & 1u;
                    if (!bind_proc(@"post_last",
                                   @{@"h_in": s_h[cur].surf_obj, @"ao": s_ao.surf_obj, @"dyn_in": s_dyn[cur].surf_obj},
                                   @{@"hid": s_hid.surf_obj, @"gate": s_gate.surf_obj},
                                   @"gate", procs[n_layers])) {
                        release(); return false;
                    }
                }
                ready = true;
                if (getenv("INK_ANE_LOG")) {
                    fprintf(stderr, "ink: ANE DFlash2 ready (%s, %u layers, key=%s, cached=%d)\n",
                            use_w8 ? "W8A16" : "W4A16", n_layers, key.c_str(), (int)compiled);
                }
                return true;
            } @catch (NSException *ex) {
                if (getenv("INK_ANE_LOG"))
                    fprintf(stderr, "ink: ANE DFlash2 init exception: %s\n", ex.reason.UTF8String ?: "");
                release();
                return false;
            }
        }
    }

    bool enqueue(uint32_t proc_idx, uint64_t wait_v, uint64_t sig_v) {
        if (!ready || proc_idx >= procs.size() || failed.load(std::memory_order_acquire)) return false;
        const AneApi &a = get_ane_api();
        const Proc &p = procs[proc_idx];
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return inflight < 8; });
            inflight++;
        }
        @autoreleasepool {
            @try {
                id we = [a.cWait waitEventWithValue:wait_v sharedEvent:ev eventType:0];
                id se = [a.cSig signalEventWithValue:sig_v symbolIndex:p.sig_sym eventType:0 sharedEvent:ev];
                id evs = [a.cEvs sharedEventsWithSignalEvents:@[se] waitEvents:@[we]];
                id req = [a.cReq requestWithInputs:p.in_objs inputIndices:p.in_idx outputs:p.out_objs outputIndices:p.out_idx
                                     weightsBuffer:nil perfStats:nil procedureIndex:p.pid sharedEvents:evs transactionHandle:nil];
                if (!req) {
                    std::lock_guard<std::mutex> lk(mu);
                    inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release);
                    return false;
                }
                AneDFlash2Ctx *self_ptr = this;
                id<MTLSharedEvent> ev_ref = ev;
                [req setCompletionHandler:^(BOOL success, NSError *cerr) {
                    if (!success) {
                        if (getenv("INK_ANE_LOG"))
                            fprintf(stderr, "ink: ANE DFlash2 proc %u completion failed: %s\n", proc_idx, cerr ? cerr.description.UTF8String : "null");
                        self_ptr->failed.store(true, std::memory_order_release);
                        if (ev_ref.signaledValue < sig_v) ev_ref.signaledValue = sig_v;
                    }
                    std::lock_guard<std::mutex> lk(self_ptr->mu);
                    self_ptr->inflight--;
                    self_ptr->cv.notify_all();
                }];
                NSError *err = nil;
                if (![a.client evaluateWithModel:model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    if (getenv("INK_ANE_LOG"))
                        fprintf(stderr, "ink: ANE DFlash2 proc %u evaluate failed: %s\n", proc_idx, err ? err.description.UTF8String : "null");
                    std::lock_guard<std::mutex> lk(mu);
                    inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            } @catch (NSException *) {
                std::lock_guard<std::mutex> lk(mu);
                inflight--; cv.notify_all();
                failed.store(true, std::memory_order_release);
                return false;
            }
        }
    }
};

// ------------------------------------------------------------------ Static Compiled ANE Prefill (Path B: W4 Dense + LUT2 MoE)
static const float (*get_tq15_lut_f32())[2] {
    static float lut[512][2];
    static bool inited = []() {
        const char *p = strstr(kKernelSource, "constant ushort2 TQ15_LUT_U16[256] = {");
        if (!p) return false;
        for (int i = 0; i < 256; i++) {
            p = strstr(p + 1, "{0x");
            unsigned a = 0, b = 0;
            if (!p || sscanf(p, "{0x%xu,0x%xu}", &a, &b) != 2) return false;
            uint16_t ha = (uint16_t)a, hb = (uint16_t)b;
            _Float16 fa, fb;
            memcpy(&fa, &ha, 2); memcpy(&fb, &hb, 2);
            lut[i][0] = (float)fa;        lut[i][1] = (float)fb;
            lut[i + 256][0] = -(float)fa; lut[i + 256][1] = -(float)fb;
        }
        return true;
    }();
    (void)inited;
    return lut;
}

static void dequant_repacked_dense_row(const uint8_t *rp_base, uint32_t fmt, uint64_t rp_off,
                                       uint64_t row, uint32_t cols, float *out) {
    if (dense_rotated(fmt)) {
        const float *inv = (const float *)(rp_base + rp_off);
        const uint64_t u0 = (row >> 2) * (cols / 128u);
        const uint32_t rr = (uint32_t)(row & 3u);
        const t3_unit_h *t3 = (const t3_unit_h *)(inv + cols) + u0;
        const s2_unit_h *s2 = (const s2_unit_h *)(inv + cols) + u0;
        for (uint32_t b = 0; b < cols / 128u; b++, out += 128, inv += 128) {
            if (fmt == DENSE_T3) t3_expand(t3[b], rr, out);
            else for (uint32_t c = 0; c < 128; c++) out[c] = (float)s2[b].d[rr] * (float)(2 * ((s2[b].b[c >> 3][rr] >> (2u * (c & 7u))) & 3) - 3);
            fwht128_cpu(out);
            for (uint32_t c = 0; c < 128; c++) out[c] *= inv[c];
        }
        return;
    }
    const uint32_t nst = cols >> 8u;
    const uint64_t rt = row >> 2u;
    const uint32_t rr = (uint32_t)(row & 3u);
    for (uint32_t st = 0; st < nst; st++) {
        for (uint32_t ln = 0; ln < 32u; ln++) {
            const uint32_t bl = ln >> 2u;
            const uint32_t c0 = st * 256u + ln * 8u;
            if (fmt == 0u) {
                const q8_step4_h *tl = (const q8_step4_h *)(rp_base + rp_off) + rt * nst + st;
                float d = (float)tl->d[rr][bl];
                const int8_t *q = (const int8_t *)tl->q[rr][ln];
                for (int k = 0; k < 8; k++) out[c0 + k] = (float)q[k] * d;
            } else if (fmt == 1u) {
                const q6_step4_h *tl = (const q6_step4_h *)(rp_base + rp_off) + rt * nst + st;
                float d = (float)tl->d[rr][bl];
                uint32_t ql = tl->qlo[rr][ln];
                uint32_t qh = tl->qhi[rr][ln];
                for (int k = 0; k < 8; k++) {
                    int q = (int)(((ql >> (4 * k)) & 0xFu) | (((qh >> (2 * k)) & 3u) << 4u)) - 32;
                    out[c0 + k] = (float)q * d;
                }
            } else if (fmt == 2u) {
                const q4_step4_h *tl = (const q4_step4_h *)(rp_base + rp_off) + rt * nst + st;
                float d = (float)tl->d[rr][bl], mn = (float)tl->m[rr][bl];
                uint32_t qa = tl->q[rr][ln];
                for (int k = 0; k < 8; k++) out[c0 + k] = (float)((qa >> (4 * k)) & 0xFu) * d + mn;
            } else {
                const q3_step4_h *tl = (const q3_step4_h *)(rp_base + rp_off) + rt * nst + st;
                float d = (float)tl->d[rr][bl], mn = (float)tl->m[rr][bl];
                uint32_t lo = tl->ql[rr][ln], hi = tl->qh[rr][ln];
                for (int k = 0; k < 8; k++) {
                    uint32_t q = ((lo >> (2 * k)) & 3u) | (((hi >> k) & 1u) << 2u);
                    out[c0 + k] = (float)q * d + mn;
                }
            }
        }
    }
}

static void dequant_tq15_gu_row(const uint8_t *exp_base, uint32_t tg, bool interleaved, float *out) {
    const float (*lut)[2] = get_tq15_lut_f32();
    const uint32_t j2 = (tg >= 1152u ? (tg - 1152u) : tg) >> 1u;
    const uint32_t r = (tg >= 1152u ? 2u : 0u) + (tg & 1u);
    const tq15_gu_unit4_h *u4 = (const tq15_gu_unit4_h *)exp_base + j2;
    for (uint32_t sb = 0; sb < 18u; sb++) {
        const float d = (float)u4->d[sb][r];
        const uint16_t *b = &u4->b[sb][0][0];
        uint32_t bp[6];
        for (uint32_t w = 0; w < 6u; w++)
            bp[w] = interleaved ? b[8u * w + r] | (uint32_t)b[8u * w + 4u + r] << 16 : b[12u * r + 2u * w] | (uint32_t)b[12u * r + 2u * w + 1u] << 16;
        float *dst = out + sb * 128u;
        for (uint32_t lane = 0; lane < 32u; lane++) {
            const uint32_t bit_pos = 186u - 6u * lane;
            const uint32_t w0 = bit_pos >> 5u, sh = bit_pos & 31u;
            const uint32_t w1 = (w0 == 5u) ? 0u : (w0 + 1u);
            uint32_t win12 = bp[w0] >> sh;
            if (sh > 20u) win12 |= bp[w1] << ((32u - sh) & 31u);
            win12 &= 0xFFFu;
            const uint32_t hi = win12 >> 3u, lo = win12 & 0x1FFu;
            dst[lane * 4u + 0u] = lut[hi][0] * d;
            dst[lane * 4u + 1u] = lut[hi][1] * d;
            dst[lane * 4u + 2u] = lut[lo][0] * d;
            dst[lane * 4u + 3u] = lut[lo][1] * d;
        }
    }
}

static void dequant_tq15_dn_row(const uint8_t *exp_base, uint32_t tg, bool interleaved, float *out) {
    const float (*lut)[2] = get_tq15_lut_f32();
    const uint32_t r = tg & 3u;
    const tq15_dn_unit4_h *u4 = (const tq15_dn_unit4_h *)exp_base + (tg >> 2u);
    for (uint32_t sb = 0; sb < 9u; sb++) {
        const float d = (float)u4->d[sb][r];
        const uint16_t *b = &u4->b[sb][0][0];
        uint32_t bp[6];
        for (uint32_t w = 0; w < 6u; w++)
            bp[w] = interleaved ? b[8u * w + r] | (uint32_t)b[8u * w + 4u + r] << 16 : b[12u * r + 2u * w] | (uint32_t)b[12u * r + 2u * w + 1u] << 16;
        float block[128];
        for (uint32_t lane = 0; lane < 32u; lane++) {
            const uint32_t bit_pos = 186u - 6u * lane;
            const uint32_t w0 = bit_pos >> 5u, sh = bit_pos & 31u;
            const uint32_t w1 = (w0 == 5u) ? 0u : (w0 + 1u);
            uint32_t win12 = bp[w0] >> sh;
            if (sh > 20u) win12 |= bp[w1] << ((32u - sh) & 31u);
            win12 &= 0xFFFu;
            const uint32_t hi = win12 >> 3u, lo = win12 & 0x1FFu;
            block[lane * 4u + 0u] = lut[hi][0] * d;
            block[lane * 4u + 1u] = lut[hi][1] * d;
            block[lane * 4u + 2u] = lut[lo][0] * d;
            block[lane * 4u + 3u] = lut[lo][1] * d;
        }
        fwht128_cpu(block);
        memcpy(out + sb * 128u, block, sizeof block);
    }
}

static void quant_row_int4_pc(const float *row, uint32_t cols, uint8_t *qdst, _Float16 &sdst) {
    float am = 0.f;
    for (uint32_t c = 0; c < cols; c++) { float a = fabsf(row[c]); if (a > am) am = a; }
    if (am < 1e-12f) {
        sdst = (_Float16)0.f;
        memset(qdst, 0, cols / 2u);
        return;
    }
    float best_err = 1e30f, best_sc = std::max(am / 7.5f, 1e-7f);
    for (int k = 0; k <= 6; k++) {
        float alpha = 1.f - 0.05f * (float)k;
        float sc = std::max(am * alpha / 7.5f, 1e-7f);
        float inv = 1.f / sc, err = 0.f;
        for (uint32_t c = 0; c < cols; c++) {
            float v = row[c];
            int q = (int)lrintf(v * inv);
            q = q < -8 ? -8 : q > 7 ? 7 : q;
            float e = v - (float)q * sc;
            err += e * e;
        }
        if (err < best_err) { best_err = err; best_sc = sc; }
    }
    _Float16 sh = (_Float16)best_sc;
    sdst = sh;
    float inv = (float)sh > 0.f ? (1.f / (float)sh) : 0.f;
    for (uint32_t c = 0; c < cols; c += 2u) {
        int q0 = (int)lrintf(row[c] * inv);
        int q1 = (int)lrintf(row[c + 1u] * inv);
        q0 = q0 < -8 ? -8 : q0 > 7 ? 7 : q0;
        q1 = q1 < -8 ? -8 : q1 > 7 ? 7 : q1;
        qdst[c >> 1] = (uint8_t)((q0 & 0xFu) | ((q1 & 0xFu) << 4u));
    }
}

static void quant_row_lut2_sc(const float *row, uint32_t cols, uint8_t *idst, _Float16 &sdst) {
    static constexpr float C[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
    static constexpr float M0 = -0.9816f, M1 = 0.0f, M2 = 0.9816f;
    static constexpr float MULTS[5] = {0.90f, 0.96f, 1.00f, 1.05f, 1.12f};
    double s2 = 0.0;
    for (uint32_t c = 0; c < cols; c++) s2 += (double)row[c] * (double)row[c];
    float rms = sqrtf((float)(s2 / (double)cols) + 1e-12f);
    if (rms < 1e-8f) {
        sdst = (_Float16)0.f;
        memset(idst, 0, cols / 4u);
        return;
    }
    float best_err = 1e30f;
    _Float16 best_sh = (_Float16)rms;
    for (int mi = 0; mi < 5; mi++) {
        _Float16 sh = (_Float16)std::max(rms * MULTS[mi], 1e-7f);
        float sc = (float)sh, inv = 1.f / sc, err = 0.f;
        for (uint32_t c = 0; c < cols; c++) {
            float v = row[c], vn = v * inv;
            uint32_t q = (vn > M0) + (vn > M1) + (vn > M2);
            float e = v - C[q] * sc;
            err += e * e;
        }
        if (err < best_err) { best_err = err; best_sh = sh; }
    }
    sdst = best_sh;
    float inv = 1.f / (float)best_sh;
    for (uint32_t c = 0; c < cols; c += 4u) {
        uint8_t b = 0;
        for (uint32_t k = 0; k < 4u; k++) {
            float vn = row[c + k] * inv;
            uint32_t q = (vn > M0) + (vn > M1) + (vn > M2);
            b |= (uint8_t)(q << (2u * k));
        }
        idst[c >> 2u] = b;
    }
}

static void quant_row_lut3_sc(const float *row, uint32_t cols, uint8_t *idst, _Float16 &sdst) {
    static constexpr float C[8] = {-2.1520f, -1.3440f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3440f, 2.1520f};
    static constexpr float M[7] = {-1.7480f, -1.0500f, -0.5006f, 0.0f, 0.5006f, 1.0500f, 1.7480f};
    static constexpr float MULTS[5] = {0.90f, 0.96f, 1.00f, 1.05f, 1.12f};
    double s2 = 0.0;
    for (uint32_t c = 0; c < cols; c++) s2 += (double)row[c] * (double)row[c];
    float rms = sqrtf((float)(s2 / (double)cols) + 1e-12f);
    if (rms < 1e-8f) {
        sdst = (_Float16)0.f;
        memset(idst, 0, (size_t)cols * 3u / 8u);
        return;
    }
    float best_err = 1e30f;
    _Float16 best_sh = (_Float16)rms;
    for (int mi = 0; mi < 5; mi++) {
        _Float16 sh = (_Float16)std::max(rms * MULTS[mi], 1e-7f);
        float sc = (float)sh, inv = 1.f / sc, err = 0.f;
        for (uint32_t c = 0; c < cols; c++) {
            float v = row[c], vn = v * inv;
            uint32_t q = (vn > M[0]) + (vn > M[1]) + (vn > M[2]) + (vn > M[3]) + (vn > M[4]) + (vn > M[5]) + (vn > M[6]);
            float e = v - C[q] * sc;
            err += e * e;
        }
        if (err < best_err) { best_err = err; best_sh = sh; }
    }
    sdst = best_sh;
    float inv = 1.f / (float)best_sh;
    for (uint32_t c = 0; c < cols; c += 8u) {
        uint32_t bits = 0;
        for (uint32_t k = 0; k < 8u; k++) {
            float vn = row[c + k] * inv;
            uint32_t q = (vn > M[0]) + (vn > M[1]) + (vn > M[2]) + (vn > M[3]) + (vn > M[4]) + (vn > M[5]) + (vn > M[6]);
            bits |= (q << (3u * k));
        }
        uint8_t *p = idst + ((size_t)(c >> 3u) * 3u);
        p[0] = (uint8_t)(bits & 0xFFu);
        p[1] = (uint8_t)((bits >> 8u) & 0xFFu);
        p[2] = (uint8_t)((bits >> 16u) & 0xFFu);
    }
}

static uint64_t dense_weights_hash(ink_model *m) {
    if (m->dense_hash) return m->dense_hash;
    const uint8_t *base = (const uint8_t *)m->dense_repack_buf.contents;
    uint64_t hs[N_LAYERS], *hp = hs;
    dispatch_apply(N_LAYERS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        uint64_t h = 14695981039346656037ull;
        const Layer &l = m->L[i];
        for (const T *t : {&l.q, &l.rel, &l.gate, &l.sink, &l.k, &l.k_conv_proj, &l.v, &l.v_conv_proj, &l.out}) {
            if (!t->t || t->rp_off == UINT64_MAX) continue;
            const size_t n = dense_tensor_bytes(m->repack_dense_fmt, t->rows(), t->cols()) / 8;
            const uint8_t *w = base + t->rp_off;
            for (size_t k = 0; k < n; k++) {
                uint64_t v;
                memcpy(&v, w + 8 * k, 8);
                h = (h ^ v) * 1099511628211ull;
                h ^= h >> 29;
            }
        }
        hp[i] = h;
    });
    uint64_t h = 14695981039346656037ull;
    for (uint64_t v : hs) { h = (h ^ v) * 1099511628211ull; h ^= h >> 29; }
    return m->dense_hash = h ? h : 1;
}

struct AneStaticDenseCtx {
    static constexpr int N_CHUNKS = 4;
    static constexpr int LAYERS_PER_CHUNK = N_LAYERS / N_CHUNKS; // 6 layers/chunk (~78 MB each)
    struct LayerProcs {
        int chunk = 0;
        NSNumber *qkv_proc = nil, *out_proc = nil;
        NSArray *qkv_in_sep = nil, *qkv_in_shared = nil, *qkv_in_idx = nil, *qkv_out = nil, *qkv_out_idx = nil;
        NSArray *out_in = nil, *out_in_idx = nil, *out_out = nil, *out_out_idx = nil;
        void clear() {
            qkv_proc = out_proc = nil;
            qkv_in_sep = qkv_in_shared = qkv_in_idx = qkv_out = qkv_out_idx = nil;
            out_in = out_in_idx = out_out = out_out_idx = nil;
        }
    };
    uint32_t N = 0;
    bool ready = false;
    std::atomic<bool> failed{false};
    id models[N_CHUNKS] = {nil, nil, nil, nil};
    LayerProcs lp[N_LAYERS];
    id<MTLSharedEvent> ev = nil;
    uint64_t ev_val = 0;
    std::mutex mu;
    std::condition_variable cv;
    int inflight = 0;
    AneSurf x0, x1, x2, y_qkv, x_out, y_out;

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return inflight == 0; });
    }
    void release() {
        wait_idle();
        const AneApi &a = get_ane_api();
        for (int c = 0; c < N_CHUNKS; c++) {
            if (models[c] && a.ok) {
                @try { [a.client unloadModel:models[c] options:@{} qos:QOS_CLASS_USER_INITIATED error:nil]; } @catch (NSException *) {}
            }
            models[c] = nil;
        }
        for (int i = 0; i < N_LAYERS; i++) lp[i].clear();
        x0.release(); x1.release(); x2.release(); y_qkv.release();
        x_out.release(); y_out.release();
        ev = nil; ev_val = 0; N = 0; ready = false;
        failed.store(false, std::memory_order_relaxed);
    }
    ~AneStaticDenseCtx() { release(); }

    bool init(ink_model *m, uint32_t n_bucket) {
        if (ready && N == n_bucket && !failed.load(std::memory_order_acquire)) return true;
        release();
        const bool from_rp = (m && m->has_repack_dense && m->dense_repack_buf != nil);
        const bool from_q8 = (!from_rp && m && m->is_dense_unrolled && m->weights != nil);
        if (!from_rp && !from_q8) return false;
        const AneApi &a = get_ane_api();
        if (!a.ok) return false;
        id<MTLDevice> dev = m->dev;
        ev = [dev newSharedEvent];
        if (!ev || ![(id)ev respondsToSelector:NSSelectorFromString(@"eventPort")]) { release(); return false; }
        ev_val = 0;
        N = n_bucket;
        if (!x0.create(dev, a.cSurf, H, N, false) || !x1.create(dev, a.cSurf, H, N, false) ||
            !x2.create(dev, a.cSurf, H, N, false) || !y_qkv.create(dev, a.cSurf, 8664, N, false) ||
            !x_out.create(dev, a.cSurf, 3072, N, false) || !y_out.create(dev, a.cSurf, H, N, false)) {
            release(); return false;
        }

        const bool use_w8 = !(getenv("INK_ANE_SDENSE_W4") != nullptr && strcmp(getenv("INK_ANE_SDENSE_W4"), "0") != 0);
        const uint8_t *src_base = from_rp ? (const uint8_t *)m->dense_repack_buf.contents : (const uint8_t *)m->weights.contents;
        const uint32_t dfmt = from_rp ? m->repack_dense_fmt : 99u;
        auto seg_off = [&](const T &t) -> uint64_t {
            if (!t.t) return UINT64_MAX;
            return from_rp ? t.rp_off : t.off();
        };
        uint64_t mhash = 14695981039346656037ull;
        auto mix = [&](const void *p, size_t n) {
            const uint8_t *b = (const uint8_t *)p;
            for (size_t i = 0; i < n; i++) { mhash ^= b[i]; mhash *= 1099511628211ull; }
        };
        const char *ver = use_w8 ? "ink_sdense_w8_v1" : "ink_sdense_w4_v1";
        mix(ver, strlen(ver));
        mix(&dfmt, sizeof dfmt);
        mix(&N, sizeof N);
        if (from_rp) {
            const uint64_t dh = dense_weights_hash(m);
            mix(&dh, sizeof dh);
        } else for (int i = 0; i < N_LAYERS; i++) {
            uint64_t qo = seg_off(m->L[i].q), oo = seg_off(m->L[i].out);
            if (qo != UINT64_MAX) mix(src_base + qo, 128);
            if (oo != UINT64_MAX) mix(src_base + oo, 128);
        }

        char cdir[PATH_MAX];
        std::string base_dir = (confstr(_CS_DARWIN_USER_CACHE_DIR, cdir, sizeof cdir) > 0)
                             ? (std::string(cdir) + "/ink-ane") : std::string("/tmp/ink-ane");
        const std::string sn = std::to_string(N);
        double t_init0 = CFAbsoluteTimeGetCurrent();

        for (int c = 0; c < N_CHUNKS; c++) {
            char keybuf[96];
            snprintf(keybuf, sizeof keybuf, "ink_sdense_%s_N%u_c%d_%016llx", use_w8 ? "w8" : "w4", N, c, (unsigned long long)mhash);
            std::string key(keybuf);
            std::string dir = base_dir + "/" + key;
            @autoreleasepool {
                NSError *fm_err = nil;
                if (![[NSFileManager defaultManager] createDirectoryAtPath:@((dir + "/weights").c_str())
                                               withIntermediateDirectories:YES attributes:nil error:&fm_err]) {
                    release(); return false;
                }
                @try {
                    id model = [a.cModel modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
                    if (!model) { release(); return false; }
                    NSError *err = nil;
                    BOOL compiled = [a.client compiledModelExistsFor:model];
                    auto write_chunk_mil = [&]() -> bool {
                        AneDFlash2Ctx::BlobWriter bf;
                        std::string mil = "program(1.3)\n{\n";
                        auto emit_w4_segs = [&](const std::string &wname, uint32_t total_rows, uint32_t cols,
                                                const std::vector<std::pair<uint64_t, uint32_t>> &segs) -> std::string {
                            std::vector<uint8_t> qbuf((size_t)total_rows * (use_w8 ? cols : (cols / 2u)), 0);
                            std::vector<_Float16> sbuf(total_rows, (_Float16)0.f);
                            uint32_t r0 = 0;
                            for (const auto &sg : segs) {
                                uint64_t off = sg.first;
                                uint32_t nr = sg.second;
                                if (off != UINT64_MAX) {
                                    uint8_t *qdst = qbuf.data();
                                    _Float16 *sdst = sbuf.data();
                                    dispatch_apply((size_t)nr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ri) {
                                        float row[3072];
                                        if (from_rp) dequant_repacked_dense_row(src_base, dfmt, off, (uint64_t)ri, cols, row);
                                        else dequant_q8_0_row(src_base, off, (uint64_t)ri, cols, row);
                                        if (use_w8) {
                                            float am = 0.f;
                                            for (uint32_t ci = 0; ci < cols; ci++) { float a = fabsf(row[ci]); if (a > am) am = a; }
                                            _Float16 sh = (_Float16)(am > 1e-12f ? (am / 127.f) : 0.f);
                                            sdst[r0 + ri] = sh;
                                            float inv = (float)sh > 0.f ? (1.f / (float)sh) : 0.f;
                                            int8_t *dst = (int8_t *)(qdst + (size_t)(r0 + ri) * cols);
                                            for (uint32_t ci = 0; ci < cols; ci++) {
                                                int q = (int)lrintf(row[ci] * inv);
                                                dst[ci] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
                                            }
                                        } else {
                                            quant_row_int4_pc(row, cols, qdst + (size_t)(r0 + ri) * (cols / 2u), sdst[r0 + ri]);
                                        }
                                    });
                                }
                                r0 += nr;
                            }
                            uint64_t ow = bf.add(use_w8 ? 4u : 8u, qbuf.data(), qbuf.size());
                            uint64_t os = bf.add(1u, sbuf.data(), sbuf.size() * sizeof(_Float16));
                            std::string rs = std::to_string(total_rows), cs = std::to_string(cols);
                            std::string dt = use_w8 ? "int8" : "int4";
                            return "        tensor<fp16, [" + rs + ", " + cs + ", 1, 1]> " + wname +
                                   " = constexpr_blockwise_shift_scale(data = tensor<" + dt + ", [" + rs + ", " + cs +
                                   ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ow) +
                                   "))), scale = tensor<fp16, [" + rs + ", 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
                                   std::to_string(os) + "))));\n";
                        };
                        auto emit_conv = [&](const std::string &out, const std::string &in, const std::string &w, uint32_t co) {
                            return "        tensor<fp16, [1, " + std::to_string(co) + ", 1, " + sn + "]> " + out +
                                   " = conv(x = " + in + ", weight = " + w +
                                   ", strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n";
                        };
                        for (int li = c * LAYERS_PER_CHUNK; li < (c + 1) * LAYERS_PER_CHUNK; li++) {
                            const Layer &l = m->L[li];
                            const bool global = is_global(li);
                            std::string ls = std::to_string(li);
                            mil += "    func qkv" + ls + "<ios18>(" + x0.buf_type() + " x0, " + x1.buf_type() + " x1, " + x2.buf_type() + " x2) {\n"
                                   "        tensor<fp16, [1, 1, 2304, " + sn + "]> x0r = tensor_buffer_to_tensor<ios17>(input = x0);\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sn + "]> x0t = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sn + "]), x = x0r);\n"
                                   "        tensor<fp16, [1, 1, 2304, " + sn + "]> x1r = tensor_buffer_to_tensor<ios17>(input = x1);\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sn + "]> x1t = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sn + "]), x = x1r);\n"
                                   "        tensor<fp16, [1, 1, 2304, " + sn + "]> x2r = tensor_buffer_to_tensor<ios17>(input = x2);\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sn + "]> x2t = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sn + "]), x = x2r);\n";
                            mil += emit_w4_segs("w0", 6552, H, {
                                {seg_off(l.q), (uint32_t)l.q.rows()}, {seg_off(l.rel), (uint32_t)l.rel.rows()},
                                {seg_off(l.gate), (uint32_t)l.gate.rows()}, {seg_off(l.sink), (uint32_t)l.sink.rows()},
                            });
                            mil += emit_w4_segs("w1", 1056, H, {
                                {seg_off(l.k), (uint32_t)l.k.rows()},
                                {global ? seg_off(l.k_conv_proj) : UINT64_MAX, 32u},
                            });
                            mil += emit_w4_segs("w2", 1056, H, {
                                {seg_off(l.v), (uint32_t)l.v.rows()},
                                {global ? seg_off(l.v_conv_proj) : UINT64_MAX, 32u},
                            });
                            mil += emit_conv("y0", "x0t", "w0", 6552);
                            mil += emit_conv("y1", "x1t", "w1", 1056);
                            mil += emit_conv("y2", "x2t", "w2", 1056);
                            mil += "        tensor<fp16, [1, 8664, 1, " + sn + "]> yc = concat(axis = int32(1), interleave = bool(false), values = (y0, y1, y2));\n"
                                   "        tensor<fp16, [1, 1, 8664, " + sn + "]> yt = reshape(shape = tensor<int32, [4]>([1, 1, 8664, " + sn + "]), x = yc);\n"
                                   "        " + y_qkv.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y_qkv.strides_str() + "));\n"
                                   "    } -> (y);\n";
                            mil += "    func out" + ls + "<ios18>(" + x_out.buf_type() + " x) {\n"
                                   "        tensor<fp16, [1, 1, 3072, " + sn + "]> xr = tensor_buffer_to_tensor<ios17>(input = x);\n"
                                   "        tensor<fp16, [1, 3072, 1, " + sn + "]> xt = reshape(shape = tensor<int32, [4]>([1, 3072, 1, " + sn + "]), x = xr);\n";
                            mil += emit_w4_segs("wo", H, 3072, {{seg_off(l.out), (uint32_t)l.out.rows()}});
                            mil += emit_conv("yo", "xt", "wo", H);
                            mil += "        tensor<fp16, [1, 1, 2304, " + sn + "]> yt = reshape(shape = tensor<int32, [4]>([1, 1, 2304, " + sn + "]), x = yo);\n"
                                   "        " + y_out.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y_out.strides_str() + "));\n"
                                   "    } -> (y);\n";
                        }
                        mil += "}\n";
                        std::string mil_path = dir + "/model.mil";
                        std::string tmp = mil_path + "." + std::to_string(getpid()) + ".tmp";
                        FILE *fp = fopen(tmp.c_str(), "wb");
                        if (!fp || fwrite(mil.data(), 1, mil.size(), fp) != mil.size() || fclose(fp) != 0) {
                            if (fp) fclose(fp); unlink(tmp.c_str()); return false;
                        }
                        if (rename(tmp.c_str(), mil_path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
                        std::string wpath = dir + "/weights/weight.bin";
                        std::string wtmp = wpath + "." + std::to_string(getpid()) + ".tmp";
                        if (!bf.write(wtmp) || rename(wtmp.c_str(), wpath.c_str()) != 0) { unlink(wtmp.c_str()); return false; }
                        return true;
                    };

                    NSDictionary *copts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
                    if (!compiled) {
                        if (!write_chunk_mil() || ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err]) {
                            release(); return false;
                        }
                    }
                    if (![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                        if (compiled) {
                            [a.client purgeCompiledModel:model];
                            err = nil;
                            if (!write_chunk_mil() ||
                                ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err] ||
                                ![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                                release(); return false;
                            }
                        } else { release(); return false; }
                    }
                    models[c] = model;
                    NSDictionary *attrs = [model modelAttributes];
                    NSDictionary *desc = attrs[@"ANEFModelDescription"];
                    NSArray *syms = desc[@"kANEFModelInputSymbolsArrayKey"];
                    NSDictionary *pmap = desc[@"kANEFModelProcedureNameToIDMapKey"];
                    NSArray *procs = desc[@"ANEFModelProcedures"];
                    if (!syms || !pmap || !procs) { release(); return false; }
                    NSDictionary *qmap_sep = @{@"x0": x0.surf_obj, @"x1": x1.surf_obj, @"x2": x2.surf_obj};
                    NSDictionary *qmap_sh  = @{@"x0": x0.surf_obj, @"x1": x0.surf_obj, @"x2": x0.surf_obj};
                    for (int li = c * LAYERS_PER_CHUNK; li < (c + 1) * LAYERS_PER_CHUNK; li++) {
                        NSNumber *qid = pmap[[NSString stringWithFormat:@"qkv%d", li]];
                        NSNumber *oid = pmap[[NSString stringWithFormat:@"out%d", li]];
                        if (!qid || !oid) { release(); return false; }
                        NSDictionary *qp = nil, *op = nil;
                        for (NSDictionary *pe in procs) {
                            NSNumber *pid = pe[@"ANEFModelProcedureID"];
                            if ([pid isEqualToNumber:qid]) qp = pe;
                            if ([pid isEqualToNumber:oid]) op = pe;
                        }
                        if (!qp || !op) { release(); return false; }
                        NSArray *qi = qp[@"ANEFModelInputSymbolIndexArray"];
                        NSMutableArray *qs = [NSMutableArray arrayWithCapacity:qi.count];
                        NSMutableArray *qsh = [NSMutableArray arrayWithCapacity:qi.count];
                        for (NSNumber *si in qi) {
                            NSString *sn2 = syms[si.unsignedIntegerValue];
                            id o1 = qmap_sep[sn2], o2 = qmap_sh[sn2];
                            if (!o1 || !o2) { release(); return false; }
                            [qs addObject:o1]; [qsh addObject:o2];
                        }
                        lp[li].chunk = c;
                        lp[li].qkv_proc = qid;
                        lp[li].qkv_in_sep = [qs copy];
                        lp[li].qkv_in_shared = [qsh copy];
                        lp[li].qkv_in_idx = [qi copy];
                        lp[li].qkv_out = @[y_qkv.surf_obj];
                        lp[li].qkv_out_idx = [qp[@"ANEFModelOutputSymbolIndexArray"] copy];
                        lp[li].out_proc = oid;
                        lp[li].out_in = @[x_out.surf_obj];
                        lp[li].out_in_idx = [op[@"ANEFModelInputSymbolIndexArray"] copy];
                        lp[li].out_out = @[y_out.surf_obj];
                        lp[li].out_out_idx = [op[@"ANEFModelOutputSymbolIndexArray"] copy];
                    }
                } @catch (NSException *) {
                    release(); return false;
                }
            }
        }
        ready = true;
        if (getenv("INK_ANE_LOG")) {
            fprintf(stderr, "ink: ANE static %s dense prefill ready (N=%u, 4x6L, %.2fs)\n",
                    use_w8 ? "W8" : "W4", N, CFAbsoluteTimeGetCurrent() - t_init0);
        }
        return true;
    }

    bool enqueue_proc(int chunk, NSArray *inObjs, NSArray *inIdx, NSArray *outObjs, NSArray *outIdx,
                      NSNumber *proc, uint64_t wait_v, uint64_t sig_v) {
        if (!ready || failed.load(std::memory_order_acquire)) return false;
        const AneApi &a = get_ane_api();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return inflight < 8; });
            inflight++;
        }
        @autoreleasepool {
            @try {
                uint32_t sig_sym = [outIdx[0] unsignedIntValue];
                id we = [a.cWait waitEventWithValue:wait_v sharedEvent:ev eventType:0];
                id se = [a.cSig signalEventWithValue:sig_v symbolIndex:sig_sym eventType:0 sharedEvent:ev];
                id evs = [a.cEvs sharedEventsWithSignalEvents:@[se] waitEvents:@[we]];
                id req = [a.cReq requestWithInputs:inObjs inputIndices:inIdx outputs:outObjs outputIndices:outIdx
                                     weightsBuffer:nil perfStats:nil procedureIndex:proc sharedEvents:evs transactionHandle:nil];
                if (!req) {
                    std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release); return false;
                }
                AneStaticDenseCtx *self_ptr = this;
                id<MTLSharedEvent> ev_ref = ev;
                [req setCompletionHandler:^(BOOL success, NSError *cerr) {
                    if (!success || ane_debug_fail()) {
                        if (getenv("INK_ANE_LOG"))
                            fprintf(stderr, "ink: ANE static dense proc %u failed: %s\n", proc.unsignedIntValue, cerr ? cerr.description.UTF8String : "null");
                        self_ptr->failed.store(true, std::memory_order_release);
                        if (ev_ref.signaledValue < sig_v) ev_ref.signaledValue = sig_v;
                    }
                    std::lock_guard<std::mutex> lk(self_ptr->mu);
                    self_ptr->inflight--; self_ptr->cv.notify_all();
                }];
                NSError *err = nil;
                if (![a.client evaluateWithModel:models[chunk] options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release); return false;
                }
                return true;
            } @catch (NSException *) {
                std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                failed.store(true, std::memory_order_release); return false;
            }
        }
    }
    bool enqueue_qkv(int li, bool shared_x, uint64_t wait_v, uint64_t sig_v) {
        const auto &p = lp[li];
        return enqueue_proc(p.chunk, shared_x ? p.qkv_in_shared : p.qkv_in_sep, p.qkv_in_idx,
                            p.qkv_out, p.qkv_out_idx, p.qkv_proc, wait_v, sig_v);
    }
    bool enqueue_out(int li, uint64_t wait_v, uint64_t sig_v) {
        const auto &p = lp[li];
        return enqueue_proc(p.chunk, p.out_in, p.out_in_idx, p.out_out, p.out_out_idx, p.out_proc, wait_v, sig_v);
    }
};

struct AneStaticMoeCtx {
    static constexpr uint32_t SLOTS = 8;
    static constexpr uint32_t WAVE = 4;
    struct ExpProc {
        NSNumber *pid = nil;
        NSArray *in_idx = nil, *out_idx = nil;
    };
    struct LayerModel {
        id model = nil;
        std::vector<ExpProc> procs;
    };
    struct Slot {
        AneSurf x, y;
        NSArray *in_objs = nil, *out_objs = nil;
        void release() { in_objs = out_objs = nil; x.release(); y.release(); }
    };
    uint32_t N = 0;
    bool ready = false;
    std::atomic<bool> failed{false};
    LayerModel layers[N_LAYERS];
    Slot slots[SLOTS];
    id<MTLSharedEvent> ev = nil;
    id<MTLSharedEvent> ev_pack = nil;
    uint64_t ev_val = 0, pack_val = 0;
    std::mutex mu;
    std::condition_variable cv;
    int inflight = 0;

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return inflight == 0; });
    }
    void release() {
        wait_idle();
        const AneApi &a = get_ane_api();
        for (int i = 0; i < N_LAYERS; i++) {
            if (layers[i].model && a.ok) {
                @try { [a.client unloadModel:layers[i].model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil]; } @catch (NSException *) {}
            }
            layers[i].model = nil;
            layers[i].procs.clear();
        }
        for (uint32_t k = 0; k < SLOTS; k++) slots[k].release();
        ev = nil; ev_pack = nil; ev_val = 0; pack_val = 0; N = 0; ready = false;
        failed.store(false, std::memory_order_relaxed);
    }
    ~AneStaticMoeCtx() { release(); }

    bool init(ink_model *m, uint32_t n_bucket) {
        if (ready && N == n_bucket && !failed.load(std::memory_order_acquire)) return true;
        release();
        if (!m || !m->has_repack_moe || m->streaming || !m->repack_buf) return false;
        if (m->L[0].gate_up.t->type != GGUF_TYPE_TQ1_5 || m->L[0].down.t->type != GGUF_TYPE_TQ1_5) return false;
        const AneApi &a = get_ane_api();
        if (!a.ok) return false;
        id<MTLDevice> dev = m->dev;
        ev = [dev newSharedEvent];
        ev_pack = [dev newSharedEvent];
        if (!ev || !ev_pack || ![(id)ev respondsToSelector:NSSelectorFromString(@"eventPort")]) { release(); return false; }
        N = n_bucket;
        for (uint32_t k = 0; k < SLOTS; k++) {
            if (!slots[k].x.create(dev, a.cSurf, H, N, false) || !slots[k].y.create(dev, a.cSurf, H, N, false)) {
                release(); return false;
            }
            slots[k].in_objs = @[slots[k].x.surf_obj];
            slots[k].out_objs = @[slots[k].y.surf_obj];
        }

        const char *bits_env = getenv("INK_ANE_SMOE_BITS");
        // Modes: "3" (default: pure LUT3), "23" (LUT2 gu + LUT3 down), "32" (LUT3 core + LUT2 outer), "2" (pure LUT2)
        const std::string bits_mode = (bits_env && *bits_env) ? std::string(bits_env) : std::string("3");
        const uint8_t *rp_base = (const uint8_t *)m->repack_buf.contents;
        uint64_t mhash = 14695981039346656037ull;
        auto mix = [&](const void *p, size_t n) {
            const uint8_t *b = (const uint8_t *)p;
            for (size_t i = 0; i < n; i++) { mhash ^= b[i]; mhash *= 1099511628211ull; }
        };
        const std::string ver = "ink_smoe_lut" + bits_mode + "_v1";
        mix(ver.data(), ver.size());
        mix(&N, sizeof N);
        for (int i = 0; i < N_LAYERS; i++) {
            mix(&m->n_experts[i], sizeof m->n_experts[i]);
            mix(rp_base + m->L[i].gate_up.rp_off, 128);
            mix(rp_base + m->L[i].down.rp_off, 128);
        }

        char cdir[PATH_MAX];
        std::string base_dir = (confstr(_CS_DARWIN_USER_CACHE_DIR, cdir, sizeof cdir) > 0)
                             ? (std::string(cdir) + "/ink-ane") : std::string("/tmp/ink-ane");
        const std::string sn = std::to_string(N);
        static const _Float16 kLut2[4] = {(_Float16)-1.5104f, (_Float16)-0.4528f, (_Float16)0.4528f, (_Float16)1.5104f};
        static const _Float16 kLut3[8] = {(_Float16)-2.1520f, (_Float16)-1.3440f, (_Float16)-0.7560f, (_Float16)-0.2451f,
                                          (_Float16) 0.2451f, (_Float16) 0.7560f, (_Float16) 1.3440f, (_Float16) 2.1520f};
        double t_init0 = CFAbsoluteTimeGetCurrent();

        for (int li = 0; li < N_LAYERS; li++) {
            const uint32_t ne = m->n_experts[li];
            const Layer &l = m->L[li];
            const bool is_core = (li >= LOOP_START && li < LOOP_END);
            const bool gu_lut3 = (bits_mode == "3") || (bits_mode == "32" && is_core);
            const bool dn_lut3 = (bits_mode == "3") || (bits_mode == "23") || (bits_mode == "32" && is_core);
            char keybuf[96];
            snprintf(keybuf, sizeof keybuf, "ink_smoe_l%d%d_N%u_L%02d_%uE_%016llx",
                     gu_lut3 ? 3 : 2, dn_lut3 ? 3 : 2, N, li, ne, (unsigned long long)mhash);
            std::string key(keybuf);
            std::string dir = base_dir + "/" + key;
            @autoreleasepool {
                NSError *fm_err = nil;
                if (![[NSFileManager defaultManager] createDirectoryAtPath:@((dir + "/weights").c_str())
                                               withIntermediateDirectories:YES attributes:nil error:&fm_err]) {
                    release(); return false;
                }
                @try {
                    id model = [a.cModel modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
                    if (!model) { release(); return false; }
                    NSError *err = nil;
                    BOOL compiled = [a.client compiledModelExistsFor:model];
                    auto write_layer_mil = [&]() -> bool {
                        const size_t gu_row_b = gu_lut3 ? ((size_t)H * 3u / 8u) : ((size_t)H / 4u);
                        const size_t dn_row_b = dn_lut3 ? ((size_t)FF * 3u / 8u) : ((size_t)FF / 4u);
                        std::vector<std::vector<uint8_t>> gu_idx(ne), dn_idx(ne);
                        std::vector<std::vector<_Float16>> gu_sc(ne), dn_sc(ne);
                        for (uint32_t e = 0; e < ne; e++) {
                            gu_idx[e].resize((size_t)(2 * FF) * gu_row_b);
                            gu_sc[e].resize(2 * FF);
                            dn_idx[e].resize((size_t)H * dn_row_b);
                            dn_sc[e].resize(H);
                        }
                        const uint8_t *gu_base = rp_base + l.gate_up.rp_off;
                        const uint8_t *dn_base = rp_base + l.down.rp_off;
                        const uint64_t estride = l.rp_exp_stride;
                        auto *gu_idx_p = gu_idx.data(); auto *gu_sc_p = gu_sc.data();
                        auto *dn_idx_p = dn_idx.data(); auto *dn_sc_p = dn_sc.data();
                        dispatch_apply((size_t)ne, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t e) {
                            const uint8_t *ge = gu_base + (uint64_t)e * estride;
                            const uint8_t *de = dn_base + (uint64_t)e * estride;
                            float row[2304];
                            for (uint32_t r = 0; r < 2u * FF; r++) {
                                dequant_tq15_gu_row(ge, r, m->tq15_interleaved, row);
                                if (gu_lut3) quant_row_lut3_sc(row, H, gu_idx_p[e].data() + (size_t)r * gu_row_b, gu_sc_p[e][r]);
                                else         quant_row_lut2_sc(row, H, gu_idx_p[e].data() + (size_t)r * gu_row_b, gu_sc_p[e][r]);
                            }
                            for (uint32_t r = 0; r < (uint32_t)H; r++) {
                                dequant_tq15_dn_row(de, r, m->tq15_interleaved, row);
                                if (dn_lut3) quant_row_lut3_sc(row, FF, dn_idx_p[e].data() + (size_t)r * dn_row_b, dn_sc_p[e][r]);
                                else         quant_row_lut2_sc(row, FF, dn_idx_p[e].data() + (size_t)r * dn_row_b, dn_sc_p[e][r]);
                            }
                        });

                        AneDFlash2Ctx::BlobWriter bf;
                        uint64_t olut2 = bf.add(1u, kLut2, sizeof kLut2);
                        uint64_t olut3 = bf.add(1u, kLut3, sizeof kLut3);
                        std::string gu_slut = std::to_string(gu_lut3 ? olut3 : olut2);
                        std::string dn_slut = std::to_string(dn_lut3 ? olut3 : olut2);
                        std::string gu_dt = gu_lut3 ? "uint3" : "uint2";
                        std::string dn_dt = dn_lut3 ? "uint3" : "uint2";
                        std::string gu_k  = gu_lut3 ? "8" : "4";
                        std::string dn_k  = dn_lut3 ? "8" : "4";
                        uint32_t gu_bdt = gu_lut3 ? 12u : 10u;
                        uint32_t dn_bdt = dn_lut3 ? 12u : 10u;
                        std::string mil = "program(1.3)\n{\n";
                        for (uint32_t e = 0; e < ne; e++) {
                            uint64_t o_gui = bf.add(gu_bdt, gu_idx[e].data(), gu_idx[e].size());
                            uint64_t o_gus = bf.add(1u, gu_sc[e].data(), gu_sc[e].size() * 2u);
                            uint64_t o_dni = bf.add(dn_bdt, dn_idx[e].data(), dn_idx[e].size());
                            uint64_t o_dns = bf.add(1u, dn_sc[e].data(), dn_sc[e].size() * 2u);
                            std::string ep = "e" + std::to_string(e);
                            mil += "    func " + ep + "<ios18>(" + slots[0].x.buf_type() + " x) {\n"
                                   "        tensor<fp16, [1, 1, 2304, " + sn + "]> x0 = tensor_buffer_to_tensor<ios17>(input = x);\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sn + "]> xt = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sn + "]), x = x0);\n"
                                   "        tensor<fp16, [2304, 2304, 1, 1]> wgu = constexpr_lut_to_dense(indices = tensor<" + gu_dt + ", [2304, 2304, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(o_gui) + "))), lut = tensor<fp16, [1, 1, 1, 1, " + gu_k + ", 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + gu_slut + "))));\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sn + "]> gu0 = conv(x = xt, weight = wgu, strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n"
                                   "        tensor<fp16, [1, 2304, 1, 1]> sgu = const()[name = string(\"" + ep + "_sgu\"), val = tensor<fp16, [1, 2304, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(o_gus) + ")))];\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sn + "]> gu = mul(x = gu0, y = sgu);\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> g = slice_by_size(x = gu, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 1152, 1, " + sn + "]));\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> u = slice_by_size(x = gu, begin = tensor<int32, [4]>([0, 1152, 0, 0]), size = tensor<int32, [4]>([1, 1152, 1, " + sn + "]));\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> gsc = mul(x = g, y = fp16(0.25));\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> gth = tanh(x = gsc);\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> gcap = mul(x = gth, y = fp16(4.0));\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> gsig = sigmoid(x = g);\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> ga = mul(x = gcap, y = gsig);\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> usc = mul(x = u, y = fp16(0.04));\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> uth = tanh(x = usc);\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> ucap = mul(x = uth, y = fp16(25.0));\n"
                                   "        tensor<fp16, [1, 1152, 1, " + sn + "]> h = mul(x = ga, y = ucap);\n"
                                   "        tensor<fp16, [2304, 1152, 1, 1]> wdn = constexpr_lut_to_dense(indices = tensor<" + dn_dt + ", [2304, 1152, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(o_dni) + "))), lut = tensor<fp16, [1, 1, 1, 1, " + dn_k + ", 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + dn_slut + "))));\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sn + "]> d0 = conv(x = h, weight = wdn, strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n"
                                   "        tensor<fp16, [1, 2304, 1, 1]> sdn = const()[name = string(\"" + ep + "_sdn\"), val = tensor<fp16, [1, 2304, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(o_dns) + ")))];\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sn + "]> yt = mul(x = d0, y = sdn);\n"
                                   "        tensor<fp16, [1, 1, 2304, " + sn + "]> yr = reshape(shape = tensor<int32, [4]>([1, 1, 2304, " + sn + "]), x = yt);\n"
                                   "        " + slots[0].y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yr, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + slots[0].y.strides_str() + "));\n"
                                   "    } -> (y);\n";
                        }
                        mil += "}\n";
                        std::string mil_path = dir + "/model.mil";
                        std::string tmp = mil_path + "." + std::to_string(getpid()) + ".tmp";
                        FILE *fp = fopen(tmp.c_str(), "wb");
                        if (!fp || fwrite(mil.data(), 1, mil.size(), fp) != mil.size() || fclose(fp) != 0) {
                            if (fp) fclose(fp); unlink(tmp.c_str()); return false;
                        }
                        if (rename(tmp.c_str(), mil_path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
                        std::string wpath = dir + "/weights/weight.bin";
                        std::string wtmp = wpath + "." + std::to_string(getpid()) + ".tmp";
                        if (!bf.write(wtmp) || rename(wtmp.c_str(), wpath.c_str()) != 0) { unlink(wtmp.c_str()); return false; }
                        return true;
                    };

                    NSDictionary *copts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
                    if (!compiled) {
                        if (!write_layer_mil() || ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err]) {
                            release(); return false;
                        }
                    }
                    if (![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                        if (compiled) {
                            [a.client purgeCompiledModel:model];
                            err = nil;
                            if (!write_layer_mil() ||
                                ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err] ||
                                ![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                                release(); return false;
                            }
                        } else { release(); return false; }
                    }
                    layers[li].model = model;
                    layers[li].procs.resize(ne);
                    NSDictionary *attrs = [model modelAttributes];
                    NSDictionary *desc = attrs[@"ANEFModelDescription"];
                    NSDictionary *pmap = desc[@"kANEFModelProcedureNameToIDMapKey"];
                    NSArray *procs = desc[@"ANEFModelProcedures"];
                    if (!pmap || !procs) { release(); return false; }
                    for (uint32_t e = 0; e < ne; e++) {
                        NSNumber *pid = pmap[[NSString stringWithFormat:@"e%u", e]];
                        if (!pid) { release(); return false; }
                        NSDictionary *pe = nil;
                        for (NSDictionary *cand in procs) {
                            if ([cand[@"ANEFModelProcedureID"] isEqualToNumber:pid]) { pe = cand; break; }
                        }
                        if (!pe) { release(); return false; }
                        layers[li].procs[e].pid = pid;
                        layers[li].procs[e].in_idx = [pe[@"ANEFModelInputSymbolIndexArray"] copy];
                        layers[li].procs[e].out_idx = [pe[@"ANEFModelOutputSymbolIndexArray"] copy];
                    }
                } @catch (NSException *) {
                    release(); return false;
                }
            }
        }
        ready = true;
        if (getenv("INK_ANE_LOG")) {
            fprintf(stderr, "ink: ANE static LUT%s MoE prefill ready (N=%u, 24L, %.2fs)\n",
                    bits_mode.c_str(), N, CFAbsoluteTimeGetCurrent() - t_init0);
        }
        return true;
    }

    bool enqueue_slot(int layer_idx, uint32_t eid, uint32_t si, uint64_t pack_wait_v, uint64_t ane_wait_v, uint64_t sig_v) {
        if (!ready || layer_idx < 0 || layer_idx >= N_LAYERS || eid >= layers[layer_idx].procs.size() ||
            si >= SLOTS || failed.load(std::memory_order_acquire)) return false;
        const AneApi &a = get_ane_api();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return inflight < 12; });
            inflight++;
        }
        @autoreleasepool {
            @try {
                NSMutableArray *waits = [NSMutableArray arrayWithCapacity:2];
                if (pack_wait_v > 0) [waits addObject:[a.cWait waitEventWithValue:pack_wait_v sharedEvent:ev_pack eventType:0]];
                if (ane_wait_v > 0)  [waits addObject:[a.cWait waitEventWithValue:ane_wait_v  sharedEvent:ev      eventType:0]];
                const auto &ep = layers[layer_idx].procs[eid];
                uint32_t sig_sym = [ep.out_idx[0] unsignedIntValue];
                id se = [a.cSig signalEventWithValue:sig_v symbolIndex:sig_sym eventType:0 sharedEvent:ev];
                id evs = [a.cEvs sharedEventsWithSignalEvents:@[se] waitEvents:waits];
                id req = [a.cReq requestWithInputs:slots[si].in_objs inputIndices:ep.in_idx
                                           outputs:slots[si].out_objs outputIndices:ep.out_idx
                                     weightsBuffer:nil perfStats:nil procedureIndex:ep.pid sharedEvents:evs transactionHandle:nil];
                if (!req) {
                    std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release); return false;
                }
                AneStaticMoeCtx *self_ptr = this;
                id<MTLSharedEvent> ev_ref = ev;
                [req setCompletionHandler:^(BOOL success, NSError *cerr) {
                    if (!success) {
                        if (getenv("INK_ANE_LOG"))
                            fprintf(stderr, "ink: ANE static MoE L%d e%u failed: %s\n", layer_idx, eid, cerr ? cerr.description.UTF8String : "null");
                        self_ptr->failed.store(true, std::memory_order_release);
                        if (ev_ref.signaledValue < sig_v) ev_ref.signaledValue = sig_v;
                    }
                    std::lock_guard<std::mutex> lk(self_ptr->mu);
                    self_ptr->inflight--; self_ptr->cv.notify_all();
                }];
                NSError *err = nil;
                if (![a.client evaluateWithModel:layers[layer_idx].model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release); return false;
                }
                return true;
            } @catch (NSException *) {
                std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                failed.store(true, std::memory_order_release); return false;
            }
        }
    }
};

struct AneDenseFFNCtx {
    static constexpr int N_CHUNKS = 8; // 6 visits/chunk for 48 visits (~95 MB W4 per chunk -> 0.76 GB total)
    struct VisitProc {
        int chunk = 0;
        NSNumber *proc = nil;
        NSArray *in_objs = nil, *in_idx = nil, *out_objs = nil, *out_idx = nil;
        void clear() { proc = nil; in_objs = in_idx = out_objs = out_idx = nil; }
    };
    uint32_t N = 0;
    uint32_t DFF = 0;
    bool use_w8 = false;
    bool ready = false;
    std::atomic<bool> failed{false};
    id models[N_CHUNKS] = {nil, nil, nil, nil, nil, nil, nil, nil};
    std::vector<VisitProc> vp;
    id<MTLSharedEvent> ev = nil;
    uint64_t ev_val = 0;
    std::mutex mu;
    std::condition_variable cv;
    int inflight = 0;
    AneSurf x, y;

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return inflight == 0; });
    }
    void release() {
        wait_idle();
        const AneApi &a = get_ane_api();
        for (int c = 0; c < N_CHUNKS; c++) {
            if (models[c] && a.ok) {
                @try { [a.client unloadModel:models[c] options:@{} qos:QOS_CLASS_USER_INITIATED error:nil]; } @catch (NSException *) {}
            }
            models[c] = nil;
        }
        for (auto &v : vp) v.clear();
        vp.clear();
        x.release(); y.release();
        ev = nil; ev_val = 0; N = 0; DFF = 0; ready = false;
        failed.store(false, std::memory_order_relaxed);
    }
    ~AneDenseFFNCtx() { release(); }

    bool init(ink_model *m, uint32_t n_bucket) {
        if (ready && N == n_bucket && !failed.load(std::memory_order_acquire)) return true;
        release();
        if (!m || !m->is_dense_unrolled || !m->weights || m->dense_ff < 64u) return false;
        const AneApi &a = get_ane_api();
        if (!a.ok) return false;
        id<MTLDevice> dev = m->dev;
        ev = [dev newSharedEvent];
        if (!ev || ![(id)ev respondsToSelector:NSSelectorFromString(@"eventPort")]) { release(); return false; }
        ev_val = 0;
        N = n_bucket;
        DFF = m->dense_ff;
        use_w8 = (getenv("INK_ANE_DFFN_W8") != nullptr && strcmp(getenv("INK_ANE_DFFN_W8"), "0") != 0);
        const bool softcap = m->dense_ffn_softcap;
        const size_t n_visits = m->schedule.size();
        vp.resize(n_visits);
        if (!x.create(dev, a.cSurf, H, N, false) || !y.create(dev, a.cSurf, H, N, false)) {
            release(); return false;
        }

        const uint8_t *wbase = (const uint8_t *)m->weights.contents;
        uint64_t mhash = 14695981039346656037ull;
        auto mix = [&](const void *p, size_t n) {
            const uint8_t *b = (const uint8_t *)p;
            for (size_t i = 0; i < n; i++) { mhash ^= b[i]; mhash *= 1099511628211ull; }
        };
        const char *ver = use_w8 ? "ink_dffn_w8_v1" : "ink_dffn_w4_v1";
        mix(ver, strlen(ver));
        mix(&DFF, sizeof DFF);
        mix(&N, sizeof N);
        uint32_t sc_u = softcap ? 1u : 0u;
        mix(&sc_u, sizeof sc_u);
        for (size_t vi = 0; vi < n_visits; vi++) {
            const Visit &vis = m->schedule[vi];
            const Layer &l = m->L[vis.layer];
            const int p_idx = (vis.layer >= LOOP_START && vis.layer < LOOP_END) ? vis.pass : 0;
            mix(wbase + l.dense_gate[p_idx].off(), 128);
            mix(wbase + l.dense_down[p_idx].off(), 128);
        }

        char cdir[PATH_MAX];
        std::string base_dir = (confstr(_CS_DARWIN_USER_CACHE_DIR, cdir, sizeof cdir) > 0)
                             ? (std::string(cdir) + "/ink-ane") : std::string("/tmp/ink-ane");
        const std::string sn = std::to_string(N);
        const std::string sff = std::to_string(DFF);
        const std::string s2ff = std::to_string(2u * DFF);
        const int visits_per_chunk = (int)((n_visits + N_CHUNKS - 1) / N_CHUNKS);
        double t_init0 = CFAbsoluteTimeGetCurrent();

        for (int c = 0; c < N_CHUNKS; c++) {
            const size_t v0 = (size_t)c * (size_t)visits_per_chunk;
            if (v0 >= n_visits) break;
            const size_t v1 = std::min<size_t>(n_visits, v0 + (size_t)visits_per_chunk);
            char keybuf[128];
            snprintf(keybuf, sizeof keybuf, "ink_dffn_%s_%s_FF%u_N%u_c%d_%016llx",
                     use_w8 ? "w8" : "w4", softcap ? "sc" : "pl", DFF, N, c, (unsigned long long)mhash);
            std::string key(keybuf);
            std::string dir = base_dir + "/" + key;
            @autoreleasepool {
                NSError *fm_err = nil;
                if (![[NSFileManager defaultManager] createDirectoryAtPath:@((dir + "/weights").c_str())
                                               withIntermediateDirectories:YES attributes:nil error:&fm_err]) {
                    release(); return false;
                }
                @try {
                    id model = [a.cModel modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
                    if (!model) { release(); return false; }
                    NSError *err = nil;
                    BOOL compiled = [a.client compiledModelExistsFor:model];
                    auto write_chunk_mil = [&]() -> bool {
                        AneDFlash2Ctx::BlobWriter bf;
                        std::string mil = "program(1.3)\n{\n";
                        auto emit_w_mat = [&](const std::string &wname, uint32_t total_rows, uint32_t cols,
                                              const std::vector<std::pair<uint64_t, uint32_t>> &segs) -> std::string {
                            std::vector<uint8_t> qbuf((size_t)total_rows * (use_w8 ? cols : (cols / 2u)), 0);
                            std::vector<_Float16> sbuf(total_rows, (_Float16)0.f);
                            uint32_t r0 = 0;
                            for (const auto &sg : segs) {
                                uint64_t off = sg.first;
                                uint32_t nr = sg.second;
                                uint8_t *qdst = qbuf.data();
                                _Float16 *sdst = sbuf.data();
                                dispatch_apply((size_t)nr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ri) {
                                    std::vector<float> row(cols);
                                    dequant_q8_0_row(wbase, off, (uint64_t)ri, cols, row.data());
                                    if (use_w8) {
                                        float am = 0.f;
                                        for (uint32_t ci = 0; ci < cols; ci++) { float av = fabsf(row[ci]); if (av > am) am = av; }
                                        _Float16 sh = (_Float16)(am > 1e-12f ? (am / 127.f) : 0.f);
                                        sdst[r0 + ri] = sh;
                                        float inv = (float)sh > 0.f ? (1.f / (float)sh) : 0.f;
                                        int8_t *dst = (int8_t *)(qdst + (size_t)(r0 + ri) * cols);
                                        for (uint32_t ci = 0; ci < cols; ci++) {
                                            int q = (int)lrintf(row[ci] * inv);
                                            dst[ci] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
                                        }
                                    } else {
                                        quant_row_int4_pc(row.data(), cols, qdst + (size_t)(r0 + ri) * (cols / 2u), sdst[r0 + ri]);
                                    }
                                });
                                r0 += nr;
                            }
                            uint64_t ow = bf.add(use_w8 ? 4u : 8u, qbuf.data(), qbuf.size());
                            uint64_t os = bf.add(1u, sbuf.data(), sbuf.size() * sizeof(_Float16));
                            std::string rs = std::to_string(total_rows), cs = std::to_string(cols);
                            std::string dt = use_w8 ? "int8" : "int4";
                            return "        tensor<fp16, [" + rs + ", " + cs + ", 1, 1]> " + wname +
                                   " = constexpr_blockwise_shift_scale(data = tensor<" + dt + ", [" + rs + ", " + cs +
                                   ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ow) +
                                   "))), scale = tensor<fp16, [" + rs + ", 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
                                   std::to_string(os) + "))));\n";
                        };
                        for (size_t vi = v0; vi < v1; vi++) {
                            const Visit &vis = m->schedule[vi];
                            const Layer &l = m->L[vis.layer];
                            const int p_idx = (vis.layer >= LOOP_START && vis.layer < LOOP_END) ? vis.pass : 0;
                            std::string vs = std::to_string(vi);
                            mil += "    func ffn" + vs + "<ios18>(" + x.buf_type() + " x) {\n"
                                   "        tensor<fp16, [1, 1, 2304, " + sn + "]> xr = tensor_buffer_to_tensor<ios17>(input = x);\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sn + "]> xt = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sn + "]), x = xr);\n";
                            mil += emit_w_mat("wgu", 2u * DFF, H, {
                                {l.dense_gate[p_idx].off(), DFF},
                                {l.dense_up[p_idx].off(), DFF},
                            });
                            mil += emit_w_mat("wdn", H, DFF, {{l.dense_down[p_idx].off(), (uint32_t)H}});
                            mil += "        tensor<fp16, [1, " + s2ff + ", 1, " + sn + "]> gu = conv(x = xt, weight = wgu, "
                                   "strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n"
                                   "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> g = slice_by_size(x = gu, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, " + sff + ", 1, " + sn + "]));\n"
                                   "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> u = slice_by_size(x = gu, begin = tensor<int32, [4]>([0, " + sff + ", 0, 0]), size = tensor<int32, [4]>([1, " + sff + ", 1, " + sn + "]));\n";
                            if (softcap) {
                                mil += "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> gsc = mul(x = g, y = fp16(0.25));\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> gth = tanh(x = gsc);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> gcap = mul(x = gth, y = fp16(4.0));\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> gsig = sigmoid(x = g);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> ga = mul(x = gcap, y = gsig);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> usc = mul(x = u, y = fp16(0.04));\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> uth = tanh(x = usc);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> ucap = mul(x = uth, y = fp16(25.0));\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> act = mul(x = ga, y = ucap);\n";
                            } else {
                                mil += "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> gsig = sigmoid(x = g);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> ga = mul(x = g, y = gsig);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sn + "]> act = mul(x = ga, y = u);\n";
                            }
                            mil += "        tensor<fp16, [1, 2304, 1, " + sn + "]> yo = conv(x = act, weight = wdn, "
                                   "strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n"
                                   "        tensor<fp16, [1, 1, 2304, " + sn + "]> yt = reshape(shape = tensor<int32, [4]>([1, 1, 2304, " + sn + "]), x = yo);\n"
                                   "        " + y.buf_type() + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides_str() + "));\n"
                                   "    } -> (y);\n";
                        }
                        mil += "}\n";
                        std::string mil_path = dir + "/model.mil";
                        std::string tmp = mil_path + "." + std::to_string(getpid()) + ".tmp";
                        FILE *fp = fopen(tmp.c_str(), "wb");
                        if (!fp || fwrite(mil.data(), 1, mil.size(), fp) != mil.size() || fclose(fp) != 0) {
                            if (fp) fclose(fp); unlink(tmp.c_str()); return false;
                        }
                        if (rename(tmp.c_str(), mil_path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
                        std::string wpath = dir + "/weights/weight.bin";
                        std::string wtmp = wpath + "." + std::to_string(getpid()) + ".tmp";
                        if (!bf.write(wtmp) || rename(wtmp.c_str(), wpath.c_str()) != 0) { unlink(wtmp.c_str()); return false; }
                        return true;
                    };

                    NSDictionary *copts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
                    if (!compiled) {
                        if (!write_chunk_mil() || ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err]) {
                            release(); return false;
                        }
                    }
                    if (![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                        if (compiled) {
                            [a.client purgeCompiledModel:model];
                            err = nil;
                            if (!write_chunk_mil() ||
                                ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err] ||
                                ![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                                release(); return false;
                            }
                        } else { release(); return false; }
                    }
                    models[c] = model;
                    NSDictionary *attrs = [model modelAttributes];
                    NSDictionary *desc = attrs[@"ANEFModelDescription"];
                    NSDictionary *pmap = desc[@"kANEFModelProcedureNameToIDMapKey"];
                    NSArray *procs = desc[@"ANEFModelProcedures"];
                    if (!pmap || !procs) { release(); return false; }
                    for (size_t vi = v0; vi < v1; vi++) {
                        NSNumber *pid = pmap[[NSString stringWithFormat:@"ffn%zu", vi]];
                        if (!pid) { release(); return false; }
                        NSDictionary *pe_match = nil;
                        for (NSDictionary *pe in procs) {
                            if ([pe[@"ANEFModelProcedureID"] isEqualToNumber:pid]) { pe_match = pe; break; }
                        }
                        if (!pe_match) { release(); return false; }
                        vp[vi].chunk = c;
                        vp[vi].proc = pid;
                        vp[vi].in_objs = @[x.surf_obj];
                        vp[vi].in_idx = [pe_match[@"ANEFModelInputSymbolIndexArray"] copy];
                        vp[vi].out_objs = @[y.surf_obj];
                        vp[vi].out_idx = [pe_match[@"ANEFModelOutputSymbolIndexArray"] copy];
                    }
                } @catch (NSException *) {
                    release(); return false;
                }
            }
        }
        ready = true;
        if (getenv("INK_ANE_LOG")) {
            fprintf(stderr, "ink: ANE static %s dense FFN ready (FF=%u, N=%u, %zu visits in %d chunks, %.2fs)\n",
                    use_w8 ? "W8" : "W4", DFF, N, n_visits, N_CHUNKS, CFAbsoluteTimeGetCurrent() - t_init0);
        }
        return true;
    }

    bool enqueue_visit(size_t vi, uint64_t wait_v, uint64_t sig_v) {
        if (!ready || vi >= vp.size() || failed.load(std::memory_order_acquire)) return false;
        const AneApi &a = get_ane_api();
        const VisitProc &v = vp[vi];
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return inflight < 8; });
            inflight++;
        }
        @autoreleasepool {
            @try {
                uint32_t sig_sym = [v.out_idx[0] unsignedIntValue];
                id we = [a.cWait waitEventWithValue:wait_v sharedEvent:ev eventType:0];
                id se = [a.cSig signalEventWithValue:sig_v symbolIndex:sig_sym eventType:0 sharedEvent:ev];
                id evs = [a.cEvs sharedEventsWithSignalEvents:@[se] waitEvents:@[we]];
                id req = [a.cReq requestWithInputs:v.in_objs inputIndices:v.in_idx outputs:v.out_objs outputIndices:v.out_idx
                                     weightsBuffer:nil perfStats:nil procedureIndex:v.proc sharedEvents:evs transactionHandle:nil];
                if (!req) {
                    std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release); return false;
                }
                AneDenseFFNCtx *self_ptr = this;
                id<MTLSharedEvent> ev_ref = ev;
                NSNumber *proc_ref = v.proc;
                [req setCompletionHandler:^(BOOL success, NSError *cerr) {
                    if (!success) {
                        if (getenv("INK_ANE_LOG"))
                            fprintf(stderr, "ink: ANE dense FFN proc %u failed: %s\n", proc_ref.unsignedIntValue, cerr ? cerr.description.UTF8String : "null");
                        self_ptr->failed.store(true, std::memory_order_release);
                        if (ev_ref.signaledValue < sig_v) ev_ref.signaledValue = sig_v;
                    }
                    std::lock_guard<std::mutex> lk(self_ptr->mu);
                    self_ptr->inflight--; self_ptr->cv.notify_all();
                }];
                NSError *err = nil;
                if (![a.client evaluateWithModel:models[v.chunk] options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release); return false;
                }
                return true;
            } @catch (NSException *) {
                std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                failed.store(true, std::memory_order_release); return false;
            }
        }
    }
};

struct AneFusedDensePrefillCtx {
    static constexpr int N_CHUNKS = 8; // 8 chunks x 6 visits = 48 visits (exact Inkling residual-block boundaries!)
    static constexpr uint32_t N = 512;
    struct ChunkModel {
        id model = nil;
        NSNumber *proc = nil;
        NSArray *in_objs = nil, *in_idx = nil, *out_objs = nil, *out_idx = nil;
        void clear() { model = nil; proc = nil; in_objs = in_idx = out_objs = out_idx = nil; }
    };
    bool ready = false;
    bool attn_w8 = false;
    bool ffn_w8 = false;
    bool ctrl_w4 = false;
    bool shift_conv = false;
    std::atomic<bool> failed{false};
    ChunkModel chunks[N_CHUNKS];
    id<MTLSharedEvent> ev_ane = nil, ev_exp = nil;
    uint64_t ane_val = 0, exp_val = 0;
    std::mutex mu;
    std::condition_variable cv;
    int inflight = 0;
    double prof_t0 = 0.0;
    double prof_done[N_CHUNKS] = {};
    // Inter-chunk residual stream, block slots, loop bank, conv selector, and ping-pong KV/conv export surfaces
    AneSurf s_h0, s_hpre, s_ha, s_hb, s_yfin, s_csel;
    AneSurf s_b0, s_b1, s_b2[2], s_bank1[2];
    AneSurf s_kv[2], s_ckv[2], s_ca[2], s_cm[2];

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return inflight == 0; });
    }
    void release() {
        wait_idle();
        const AneApi &a = get_ane_api();
        for (int c = 0; c < N_CHUNKS; c++) {
            if (chunks[c].model && a.ok) {
                @try { [a.client unloadModel:chunks[c].model options:@{} qos:QOS_CLASS_USER_INITIATED error:nil]; } @catch (NSException *) {}
            }
            chunks[c].clear();
        }
        s_h0.release(); s_hpre.release(); s_ha.release(); s_hb.release(); s_yfin.release(); s_csel.release();
        s_b0.release(); s_b1.release();
        for (int b = 0; b < 2; b++) {
            s_b2[b].release(); s_bank1[b].release();
            s_kv[b].release(); s_ckv[b].release(); s_ca[b].release(); s_cm[b].release();
        }
        ev_ane = nil; ev_exp = nil; ane_val = 0; exp_val = 0; ready = false;
        failed.store(false, std::memory_order_relaxed);
    }
    ~AneFusedDensePrefillCtx() { release(); }

    bool init(ink_model *m) {
        if (ready && !failed.load(std::memory_order_acquire)) return true;
        release();
        if (!m || !m->is_dense_unrolled || !m->weights || m->schedule.size() != 48u || m->loop_passes != 3u) return false;
        const AneApi &a = get_ane_api();
        if (!a.ok) return false;
        id<MTLDevice> dev = m->dev;
        ev_ane = [dev newSharedEvent];
        ev_exp = [dev newSharedEvent];
        if (!ev_ane || !ev_exp || ![(id)ev_ane respondsToSelector:NSSelectorFromString(@"eventPort")]) { release(); return false; }
        ane_val = 0; exp_val = 0;

        bool sok = s_h0.create(dev, a.cSurf, H, N, false) && s_hpre.create(dev, a.cSurf, H, N, false) &&
                   s_ha.create(dev, a.cSurf, H, N, false) && s_hb.create(dev, a.cSurf, H, N, false) &&
                   s_yfin.create(dev, a.cSurf, H, N, false) && s_csel.create(dev, a.cSurf, N, 32, false) &&
                   s_b0.create(dev, a.cSurf, H, N, false) && s_b1.create(dev, a.cSurf, H, N, false);
        for (int b = 0; b < 2 && sok; b++) {
            sok &= s_b2[b].create(dev, a.cSurf, H, N, false) && s_bank1[b].create(dev, a.cSurf, H, N, false) &&
                   s_kv[b].create(dev, a.cSurf, 12288, N, false) && s_ckv[b].create(dev, a.cSurf, 12288, 32, false) &&
                   s_ca[b].create(dev, a.cSurf, 13824, 32, false) && s_cm[b].create(dev, a.cSurf, 13824, 32, false);
        }
        if (!sok) { release(); return false; }

        attn_w8 = (getenv("INK_ANE_FUSED_ATTN_W8") != nullptr && strcmp(getenv("INK_ANE_FUSED_ATTN_W8"), "0") != 0);
        ffn_w8 = (getenv("INK_ANE_DFFN_W8") != nullptr && strcmp(getenv("INK_ANE_DFFN_W8"), "0") != 0);
        ctrl_w4 = (getenv("INK_ANE_CTRL_W4") != nullptr && strcmp(getenv("INK_ANE_CTRL_W4"), "0") != 0);
        shift_conv = (getenv("INK_ANE_SHIFT_CONV") != nullptr && strcmp(getenv("INK_ANE_SHIFT_CONV"), "0") != 0);
        const bool softcap = m->dense_ffn_softcap;
        const uint32_t DFF = m->dense_ff;
        const uint8_t *wbase = (const uint8_t *)m->weights.contents;

        uint64_t mhash = 14695981039346656037ull;
        auto mix = [&](const void *p, size_t n) {
            const uint8_t *b = (const uint8_t *)p;
            for (size_t i = 0; i < n; i++) { mhash ^= b[i]; mhash *= 1099511628211ull; }
        };
        const char *ver = "ink_fused6_v6";
        mix(ver, strlen(ver));
        mix(&DFF, sizeof DFF);
        uint32_t flags = (attn_w8 ? 1u : 0u) | (ffn_w8 ? 2u : 0u) | (softcap ? 4u : 0u) |
                         (ctrl_w4 ? 8u : 0u) | (shift_conv ? 16u : 0u);
        mix(&flags, sizeof flags);
        for (size_t vi = 0; vi < m->schedule.size(); vi++) {
            const Visit &vis = m->schedule[vi];
            const Layer &l = m->L[vis.layer];
            const int p_idx = (vis.layer >= LOOP_START && vis.layer < LOOP_END) ? vis.pass : 0;
            mix(wbase + l.q.off(), 64);
            mix(wbase + l.dense_gate[p_idx].off(), 64);
            mix(wbase + l.dense_down[p_idx].off(), 64);
        }

        char cdir[PATH_MAX];
        std::string base_dir = (confstr(_CS_DARWIN_USER_CACHE_DIR, cdir, sizeof cdir) > 0)
                             ? (std::string(cdir) + "/ink-ane") : std::string("/tmp/ink-ane");
        const std::string sN = std::to_string(N);
        const std::string sN1 = std::to_string(N + 1);
        const std::string sN3 = std::to_string(N + 3);
        const std::string sff = std::to_string(DFF);
        const std::string s2ff = std::to_string(2u * DFF);
        double t_init0 = CFAbsoluteTimeGetCurrent();

        for (int c = 0; c < N_CHUNKS; c++) {
            const int bank = c & 1;
            const bool has_bank = (c >= 3 && c <= 6);
            const bool emit_hn_out = (c == 2 || c == 4);
            const bool is_last = (c == 7);
            const int n_in_blks = (c == 0) ? 0 : (c == 1 || c == 3 || c == 5) ? 1 : (c == 2 || c == 4 || c == 6) ? 2 : 3;

            char keybuf[128];
            snprintf(keybuf, sizeof keybuf, "ink_fused6_%s%s_%s_FF%u_N%u_c%d_%016llx",
                     attn_w8 ? "a8" : "a4", ffn_w8 ? "f8" : "f4", softcap ? "sc" : "pl",
                     DFF, N, c, (unsigned long long)mhash);
            std::string key(keybuf);
            std::string dir = base_dir + "/" + key;
            @autoreleasepool {
                NSError *fm_err = nil;
                if (![[NSFileManager defaultManager] createDirectoryAtPath:@((dir + "/weights").c_str())
                                               withIntermediateDirectories:YES attributes:nil error:&fm_err]) {
                    release(); return false;
                }
                @try {
                    id model = [a.cModel modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
                    if (!model) { release(); return false; }
                    NSError *err = nil;
                    BOOL compiled = [a.client compiledModelExistsFor:model];

                    auto write_chunk = [&]() -> bool {
                        AneDFlash2Ctx::BlobWriter bf;
                        auto add_fp16 = [&](const std::vector<_Float16> &v) -> uint64_t {
                            return bf.add(1u, v.data(), v.size() * sizeof(_Float16));
                        };
                        auto emit_const = [&](const std::string &nm, const std::string &shape, const std::vector<_Float16> &v) -> std::string {
                            uint64_t off = add_fp16(v);
                            return "        tensor<fp16, " + shape + "> " + nm + " = const()[name = string(\"" + nm +
                                   "\"), val = tensor<fp16, " + shape + ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
                                   std::to_string(off) + ")))];\n";
                        };
                        auto emit_q_mat = [&](const std::string &wname, uint32_t total_rows, uint32_t cols, bool use_w8,
                                              const std::vector<std::pair<uint64_t, uint32_t>> &segs) -> std::string {
                            std::vector<uint8_t> qbuf((size_t)total_rows * (use_w8 ? cols : (cols / 2u)), 0);
                            std::vector<_Float16> sbuf(total_rows, (_Float16)0.f);
                            uint32_t r0 = 0;
                            for (const auto &sg : segs) {
                                uint64_t off = sg.first; uint32_t nr = sg.second;
                                uint8_t *qdst = qbuf.data(); _Float16 *sdst = sbuf.data();
                                dispatch_apply((size_t)nr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ri) {
                                    std::vector<float> row(cols);
                                    dequant_q8_0_row(wbase, off, (uint64_t)ri, cols, row.data());
                                    if (use_w8) {
                                        float am = 0.f;
                                        for (uint32_t ci = 0; ci < cols; ci++) { float av = fabsf(row[ci]); if (av > am) am = av; }
                                        _Float16 sh = (_Float16)(am > 1e-12f ? (am / 127.f) : 0.f);
                                        sdst[r0 + ri] = sh;
                                        float inv = (float)sh > 0.f ? (1.f / (float)sh) : 0.f;
                                        int8_t *dst = (int8_t *)(qdst + (size_t)(r0 + ri) * cols);
                                        for (uint32_t ci = 0; ci < cols; ci++) {
                                            int q = (int)lrintf(row[ci] * inv);
                                            dst[ci] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
                                        }
                                    } else {
                                        quant_row_int4_pc(row.data(), cols, qdst + (size_t)(r0 + ri) * (cols / 2u), sdst[r0 + ri]);
                                    }
                                });
                                r0 += nr;
                            }
                            uint64_t ow = bf.add(use_w8 ? 4u : 8u, qbuf.data(), qbuf.size());
                            uint64_t os = bf.add(1u, sbuf.data(), sbuf.size() * sizeof(_Float16));
                            std::string rs = std::to_string(total_rows), cs = std::to_string(cols);
                            std::string dt = use_w8 ? "int8" : "int4";
                            return "        tensor<fp16, [" + rs + ", " + cs + ", 1, 1]> " + wname +
                                   " = constexpr_blockwise_shift_scale(data = tensor<" + dt + ", [" + rs + ", " + cs +
                                   ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(ow) +
                                   "))), scale = tensor<fp16, [" + rs + ", 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
                                   std::to_string(os) + "))));\n";
                        };
                        auto emit_conv1x1 = [&](const std::string &out, const std::string &in, const std::string &w, uint32_t co) -> std::string {
                            return "        tensor<fp16, [1, " + std::to_string(co) + ", 1, " + sN + "]> " + out +
                                   " = conv(x = " + in + ", weight = " + w +
                                   ", strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"valid\"), pad = tensor<int32, [4]>([0, 0, 0, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(1));\n";
                        };
                        auto emit_unit_rms = [&](const std::string &p, const std::string &in, const std::string &out) -> std::string {
                            return "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_s = mul(x = " + in + ", y = fp16(0.25));\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_sq = mul(x = " + p + "_s, y = " + p + "_s);\n"
                                   "        tensor<fp16, [1, 1, 1, " + sN + "]> " + p + "_ms = reduce_mean(x = " + p + "_sq, axes = tensor<int32, [1]>([1]), keep_dims = bool(true));\n"
                                   "        tensor<fp16, [1, 1, 1, " + sN + "]> " + p + "_ep = add(x = " + p + "_ms, y = fp16(0.000062));\n"
                                   "        tensor<fp16, [1, 1, 1, " + sN + "]> " + p + "_iv = pow(x = " + p + "_ep, y = fp16(-0.5));\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + out + " = mul(x = " + p + "_s, y = " + p + "_iv);\n";
                        };
                        auto emit_rms_norm = [&](const std::string &p, const std::string &in, const T &nw, const std::string &out) -> std::string {
                            std::vector<_Float16> wv(H);
                            const float *fp = (const float *)(wbase + nw.off());
                            for (int j = 0; j < H; j++) wv[j] = (_Float16)fp[j];
                            std::string s = emit_unit_rms(p + "_u", in, p + "_un");
                            s += emit_const(p + "_nw", "[1, 2304, 1, 1]", wv);
                            s += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + out + " = mul(x = " + p + "_un, y = " + p + "_nw);\n";
                            return s;
                        };
                        auto emit_res_mix = [&](const std::string &p, const std::vector<std::string> &srcs,
                                                const std::vector<std::string> &pre_lg, uint32_t q_off,
                                                const T &q_t, uint32_t nq,
                                                std::vector<std::string> &outs) -> std::string {
                            const uint32_t ns = (uint32_t)srcs.size();
                            if (ns == 1u) {
                                outs.clear();
                                for (uint32_t qi = 0; qi < nq; qi++) outs.push_back(srcs[0]);
                                return "";
                            }
                            std::vector<_Float16> qv((size_t)nq * H);
                            const float *qp = (const float *)(wbase + q_t.off());
                            const float rsc = 1.f / sqrtf((float)H);
                            for (size_t j = 0; j < (size_t)nq * H; j++) qv[j] = (_Float16)(qp[j] * rsc);
                            std::string snq = std::to_string(nq), sns = std::to_string(ns);
                            std::string s;
                            bool emitted_qw = false;
                            std::vector<std::string> lgs(ns);
                            for (uint32_t si = 0; si < ns; si++) {
                                std::string ln = p + "_lg" + std::to_string(si);
                                if (si < pre_lg.size() && !pre_lg[si].empty()) {
                                    s += "        tensor<fp16, [1, " + snq + ", 1, " + sN + "]> " + ln +
                                         " = slice_by_size(x = " + pre_lg[si] + ", begin = tensor<int32, [4]>([0, " +
                                         std::to_string(q_off) + ", 0, 0]), size = tensor<int32, [4]>([1, " + snq + ", 1, " + sN + "]));\n";
                                } else {
                                    if (!emitted_qw) {
                                        s += emit_const(p + "_qw", "[" + snq + ", 2304, 1, 1]", qv);
                                        emitted_qw = true;
                                    }
                                    s += emit_conv1x1(ln, srcs[si], p + "_qw", nq);
                                }
                                lgs[si] = ln;
                            }
                            outs.clear();
                            if (ns == 2u) {
                                s += "        tensor<fp16, [1, " + snq + ", 1, " + sN + "]> " + p + "_df = sub(x = " + lgs[1] + ", y = " + lgs[0] + ");\n"
                                     "        tensor<fp16, [1, " + snq + ", 1, " + sN + "]> " + p + "_w1 = sigmoid(x = " + p + "_df);\n"
                                     "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_sd = sub(x = " + srcs[1] + ", y = " + srcs[0] + ");\n";
                                for (uint32_t qi = 0; qi < nq; qi++) {
                                    std::string wn = (nq == 1u) ? (p + "_w1") : (p + "_w1_" + std::to_string(qi));
                                    if (nq > 1u) {
                                        s += "        tensor<fp16, [1, 1, 1, " + sN + "]> " + wn + " = slice_by_size(x = " + p + "_w1, begin = tensor<int32, [4]>([0, " +
                                             std::to_string(qi) + ", 0, 0]), size = tensor<int32, [4]>([1, 1, 1, " + sN + "]));\n";
                                    }
                                    std::string mn = p + "_m_" + std::to_string(qi);
                                    std::string an = p + "_a_" + std::to_string(qi);
                                    s += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + mn + " = mul(x = " + p + "_sd, y = " + wn + ");\n"
                                         "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + an + " = add(x = " + srcs[0] + ", y = " + mn + ");\n";
                                    outs.push_back(an);
                                }
                                return s;
                            }
                            std::string lvals;
                            for (uint32_t si = 0; si < ns; si++) { if (si) lvals += ", "; lvals += lgs[si]; }
                            s += "        tensor<fp16, [1, " + snq + ", " + sns + ", " + sN + "]> " + p + "_lc = concat(axis = int32(2), interleave = bool(false), values = (" + lvals + "));\n"
                                 "        tensor<fp16, [1, " + snq + ", " + sns + ", " + sN + "]> " + p + "_w = softmax(axis = int32(2), x = " + p + "_lc);\n";
                            for (uint32_t qi = 0; qi < nq; qi++) {
                                std::string acc;
                                for (uint32_t si = 0; si < ns; si++) {
                                    std::string wn = p + "_w_" + std::to_string(qi) + "_" + std::to_string(si);
                                    std::string tn = p + "_t_" + std::to_string(qi) + "_" + std::to_string(si);
                                    s += "        tensor<fp16, [1, 1, 1, " + sN + "]> " + wn + " = slice_by_size(x = " + p + "_w, begin = tensor<int32, [4]>([0, " +
                                         std::to_string(qi) + ", " + std::to_string(si) + ", 0]), size = tensor<int32, [4]>([1, 1, 1, " + sN + "]));\n";
                                    s += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + tn + " = mul(x = " + srcs[si] + ", y = " + wn + ");\n";
                                    if (si == 0u) {
                                        acc = tn;
                                    } else {
                                        std::string an = p + "_a_" + std::to_string(qi) + "_" + std::to_string(si);
                                        s += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + an + " = add(x = " + acc + ", y = " + tn + ");\n";
                                        acc = an;
                                    }
                                }
                                outs.push_back(acc);
                            }
                            return s;
                        };
                        auto emit_loop_ctrl = [&](const std::string &p, const Layer &l, int ci,
                                                  const std::string &xin, const std::string &msgin, const std::string &out,
                                                  const std::string *shared_xn = nullptr) -> std::string {
                            std::string s;
                            std::string xn = shared_xn ? *shared_xn : (p + "_xn");
                            if (!shared_xn) s += emit_unit_rms(p + "_ux", xin, xn);
                            s += emit_unit_rms(p + "_um", msgin, p + "_mn");
                            s += "        tensor<fp16, [1, 4608, 1, " + sN + "]> " + p + "_cat = concat(axis = int32(1), interleave = bool(false), values = (" + xn + ", " + p + "_mn));\n";
                            s += emit_q_mat(p + "_wd", 64, 2 * H, !ctrl_w4, {{l.ctrl_down[ci].off(), 64u}});
                            s += emit_q_mat(p + "_wgf", 2 * H, 64, !ctrl_w4, {{l.ctrl_gain[ci].off(), (uint32_t)H}, {l.ctrl_forget[ci].off(), (uint32_t)H}});
                            s += emit_conv1x1(p + "_lo", p + "_cat", p + "_wd", 64);
                            s += emit_conv1x1(p + "_gf0", p + "_lo", p + "_wgf", 2 * H);
                            s += "        tensor<fp16, [1, 4608, 1, " + sN + "]> " + p + "_gf = tanh(x = " + p + "_gf0);\n"
                                 "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_g = slice_by_size(x = " + p + "_gf, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 2304, 1, " + sN + "]));\n"
                                 "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_f = slice_by_size(x = " + p + "_gf, begin = tensor<int32, [4]>([0, 2304, 0, 0]), size = tensor<int32, [4]>([1, 2304, 1, " + sN + "]));\n"
                                 "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_1mf = sub(x = fp16(1.0), y = " + p + "_f);\n"
                                 "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_tx = mul(x = " + p + "_1mf, y = " + xin + ");\n"
                                 "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_tm = mul(x = " + p + "_g, y = " + msgin + ");\n"
                                 "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + out + " = add(x = " + p + "_tx, y = " + p + "_tm);\n";
                            return s;
                        };
                        auto emit_dconv4 = [&](const std::string &p, const std::string &in, const T &cw_t, uint32_t C,
                                               float scale, const std::string &out, const std::string *dyn_in = nullptr) -> std::string {
                            const float *fp = (const float *)(wbase + cw_t.off());
                            std::string sC = std::to_string(C);
                            const float mul_s = dyn_in ? 1.0f : scale;
                            std::string s;
                            std::string sum_v;
                            if (shift_conv) {
                                s += "        tensor<fp16, [1, " + sC + ", 1, " + sN3 + "]> " + p + "_xp = pad(x = " + in +
                                     ", pad = tensor<int32, [8]>([0, 0, 0, 0, 0, 0, 3, 0]), mode = string(\"constant\"), constant_val = fp16(0.0));\n";
                                for (int k = 0; k < 4; k++) {
                                    std::vector<_Float16> tap(C);
                                    for (uint32_t ci = 0; ci < C; ci++)
                                        tap[ci] = (_Float16)((fp[(size_t)ci * 4u + (size_t)k] + (k == 3 ? 1.0f : 0.0f)) * mul_s);
                                    std::string sk = std::to_string(k);
                                    s += emit_const(p + "_w" + sk, "[1, " + sC + ", 1, 1]", tap);
                                    std::string xk_v = (k == 3) ? in : (p + "_x" + sk);
                                    if (k < 3) {
                                        s += "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + xk_v +
                                             " = slice_by_size(x = " + p + "_xp, begin = tensor<int32, [4]>([0, 0, 0, " + sk +
                                             "]), size = tensor<int32, [4]>([1, " + sC + ", 1, " + sN + "]));\n";
                                    }
                                    s += "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + p + "_m" + sk +
                                         " = mul(x = " + xk_v + ", y = " + p + "_w" + sk + ");\n";
                                    if (k == 0) {
                                        sum_v = p + "_m0";
                                    } else {
                                        std::string an = (!dyn_in && k == 3) ? out : (p + "_sa" + sk);
                                        s += "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + an +
                                             " = add(x = " + sum_v + ", y = " + p + "_m" + sk + ");\n";
                                        sum_v = an;
                                    }
                                }
                            } else {
                                std::vector<_Float16> wv((size_t)C * 4u);
                                for (uint32_t ci = 0; ci < C; ci++)
                                    for (int k = 0; k < 4; k++)
                                        wv[(size_t)ci * 4u + (size_t)k] = (_Float16)((fp[(size_t)ci * 4u + (size_t)k] + (k == 3 ? 1.0f : 0.0f)) * mul_s);
                                s += emit_const(p + "_cw", "[" + sC + ", 1, 1, 4]", wv);
                                std::string c0_nm = dyn_in ? (p + "_c0") : out;
                                s += "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + c0_nm + " = conv(x = " + in + ", weight = " + p + "_cw"
                                     ", strides = tensor<int32, [2]>([1, 1]), pad_type = string(\"custom\"), pad = tensor<int32, [4]>([0, 0, 3, 0]), dilations = tensor<int32, [2]>([1, 1]), groups = int32(" + sC + "));\n";
                                sum_v = c0_nm;
                            }
                            if (dyn_in) {
                                if (!shift_conv) {
                                    s += "        tensor<fp16, [1, " + sC + ", 1, " + sN3 + "]> " + p + "_xp = pad(x = " + in +
                                         ", pad = tensor<int32, [8]>([0, 0, 0, 0, 0, 0, 3, 0]), mode = string(\"constant\"), constant_val = fp16(0.0));\n";
                                }
                                s += "        tensor<fp16, [1, 8, 4, " + sN + "]> " + p + "_d4 = reshape(shape = tensor<int32, [4]>([1, 8, 4, " + sN + "]), x = " + *dyn_in + ");\n";
                                for (int lag = 0; lag < 4; lag++) {
                                    std::string sl = std::to_string(lag);
                                    int start = 3 - lag;
                                    std::string xsrc = (lag == 0) ? in : (p + "_xs" + sl);
                                    if (lag > 0) {
                                        s += "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + xsrc + " = slice_by_size(x = " + p + "_xp, begin = tensor<int32, [4]>([0, 0, 0, " +
                                             std::to_string(start) + "]), size = tensor<int32, [4]>([1, " + sC + ", 1, " + sN + "]));\n";
                                    }
                                    s += "        tensor<fp16, [1, 8, 128, " + sN + "]> " + p + "_xh" + sl + " = reshape(shape = tensor<int32, [4]>([1, 8, 128, " + sN + "]), x = " + xsrc + ");\n"
                                         "        tensor<fp16, [1, 8, 1, " + sN + "]> " + p + "_dl" + sl + " = slice_by_size(x = " + p + "_d4, begin = tensor<int32, [4]>([0, 0, " + sl +
                                         ", 0]), size = tensor<int32, [4]>([1, 8, 1, " + sN + "]));\n"
                                         "        tensor<fp16, [1, 8, 128, " + sN + "]> " + p + "_dm" + sl + " = mul(x = " + p + "_xh" + sl + ", y = " + p + "_dl" + sl + ");\n"
                                         "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + p + "_dr" + sl + " = reshape(shape = tensor<int32, [4]>([1, " + sC + ", 1, " + sN + "]), x = " + p + "_dm" + sl + ");\n"
                                         "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + p + "_da" + sl + " = add(x = " + sum_v + ", y = " + p + "_dr" + sl + ");\n";
                                    sum_v = p + "_da" + sl;
                                }
                                char scb[32]; snprintf(scb, sizeof scb, "%.7f", scale);
                                s += "        tensor<fp16, [1, " + sC + ", 1, " + sN + "]> " + out + " = mul(x = " + sum_v + ", y = fp16(" + std::string(scb) + "));\n";
                            }
                            return s;
                        };
                        auto emit_l2_clip = [&](const std::string &p, const std::string &in, uint32_t nh, uint32_t hd,
                                                const T *scale_t, float thresh, float pre_sc, const std::string &out) -> std::string {
                            std::string snh = std::to_string(nh), shd = std::to_string(hd);
                            std::string s = "        tensor<fp16, [1, " + snh + ", " + shd + ", " + sN + "]> " + p + "_r = reshape(shape = tensor<int32, [4]>([1, " + snh + ", " + shd + ", " + sN + "]), x = " + in + ");\n";
                            std::string cur = p + "_r";
                            if (scale_t) {
                                std::vector<_Float16> sv((size_t)nh * hd);
                                const float *fp = (const float *)(wbase + scale_t->off());
                                for (size_t j = 0; j < (size_t)nh * hd; j++) sv[j] = (_Float16)fp[j];
                                s += emit_const(p + "_g", "[1, " + snh + ", " + shd + ", 1]", sv);
                                s += "        tensor<fp16, [1, " + snh + ", " + shd + ", " + sN + "]> " + p + "_sc = mul(x = " + cur + ", y = " + p + "_g);\n";
                                cur = p + "_sc";
                            }
                            char pb[32], tb[32];
                            snprintf(pb, sizeof pb, "%.6f", pre_sc);
                            snprintf(tb, sizeof tb, "%.6f", thresh * pre_sc);
                            s += "        tensor<fp16, [1, " + snh + ", " + shd + ", " + sN + "]> " + p + "_ps = mul(x = " + cur + ", y = fp16(" + std::string(pb) + "));\n"
                                 "        tensor<fp16, [1, " + snh + ", " + shd + ", " + sN + "]> " + p + "_sq = mul(x = " + p + "_ps, y = " + p + "_ps);\n"
                                 "        tensor<fp16, [1, " + snh + ", 1, " + sN + "]> " + p + "_s2 = reduce_sum(x = " + p + "_sq, axes = tensor<int32, [1]>([2]), keep_dims = bool(true));\n"
                                 "        tensor<fp16, [1, " + snh + ", 1, " + sN + "]> " + p + "_ep = add(x = " + p + "_s2, y = fp16(0.0001));\n"
                                 "        tensor<fp16, [1, " + snh + ", 1, " + sN + "]> " + p + "_iv = pow(x = " + p + "_ep, y = fp16(-0.5));\n"
                                 "        tensor<fp16, [1, " + snh + ", 1, " + sN + "]> " + p + "_rt = mul(x = " + p + "_iv, y = fp16(" + std::string(tb) + "));\n"
                                 "        tensor<fp16, [1, " + snh + ", 1, " + sN + "]> " + p + "_fc = minimum(x = " + p + "_rt, y = fp16(1.0));\n"
                                 "        tensor<fp16, [1, " + snh + ", " + shd + ", " + sN + "]> " + out + " = mul(x = " + cur + ", y = " + p + "_fc);\n";
                            return s;
                        };

                        // Build function signature
                        std::string sig = s_h0.buf_type() + " h_in, " + s_csel.buf_type() + " csel";
                        for (int bi = 0; bi < n_in_blks; bi++) sig += ", " + s_b0.buf_type() + " b" + std::to_string(bi);
                        if (has_bank) sig += ", " + s_b2[0].buf_type() + " bank0, " + s_bank1[0].buf_type() + " bank1";

                        std::string mil = "program(1.3)\n{\n    func main<ios18>(" + sig + ") {\n";
                        // Shared causal mask [1, 1, N, N]
                        std::vector<_Float16> cm((size_t)N * N);
                        for (uint32_t r = 0; r < N; r++)
                            for (uint32_t col = 0; col < N; col++)
                                cm[(size_t)r * N + col] = (col <= r) ? (_Float16)0.0f : (_Float16)(-10000.0f);
                        mil += emit_const("cm", "[1, 1, " + sN + ", " + sN + "]", cm);
                        mil += "        tensor<fp16, [1, 1, " + sN + ", 32]> csel_r = tensor_buffer_to_tensor<ios17>(input = csel);\n"
                               "        tensor<fp16, [1, 1, " + sN + ", 3]> csel3 = slice_by_size(x = csel_r, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 1, " + sN + ", 3]));\n";
                        auto emit_csel = [&](const std::string &p, const std::string &src, uint32_t C, const std::string &dst) -> std::string {
                            std::string sC = std::to_string(C);
                            return "        tensor<fp16, [1, 1, " + sC + ", " + sN + "]> " + p + "_cr = reshape(shape = tensor<int32, [4]>([1, 1, " + sC + ", " + sN + "]), x = " + src + ");\n"
                                   "        tensor<fp16, [1, 1, " + sC + ", 3]> " + dst + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + p + "_cr, y = csel3);\n";
                        };

                        auto unpack_in = [&](const std::string &nm, const std::string &dst) {
                            mil += "        tensor<fp16, [1, 1, 2304, " + sN + "]> " + nm + "_r = tensor_buffer_to_tensor<ios17>(input = " + nm + ");\n"
                                   "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + dst + " = reshape(shape = tensor<int32, [4]>([1, 2304, 1, " + sN + "]), x = " + nm + "_r);\n";
                        };
                        // Pre-stack all chunk-level residual queries for constant blocks (b0..b2, v0_h_n) into ONE conv per block!
                        const float rsc_h = 1.f / sqrtf((float)H);
                        uint32_t q_off_attn[6] = {}, q_off_ffn[6] = {}, q_off_out = 0, q_tot = 0;
                        std::vector<_Float16> blk_qw_all;
                        auto append_q = [&](const T &qt, uint32_t nq) -> uint32_t {
                            uint32_t off = q_tot;
                            const float *qp = (const float *)(wbase + qt.off());
                            blk_qw_all.reserve((size_t)(q_tot + nq) * H);
                            for (size_t j = 0; j < (size_t)nq * H; j++) blk_qw_all.push_back((_Float16)(qp[j] * rsc_h));
                            q_tot += nq;
                            return off;
                        };
                        for (int lv = 0; lv < 6; lv++) {
                            const int li = m->schedule[(size_t)c * 6u + (size_t)lv].layer;
                            const Layer &l = m->L[li];
                            if (li != 0) q_off_attn[lv] = append_q(l.attn_res_query, is_global(li) ? 3u : 1u);
                            q_off_ffn[lv] = append_q(l.ffn_res_query, 1u);
                        }
                        if (is_last) q_off_out = append_q(m->out_res_query, 1u);
                        mil += emit_const("blk_qw_all", "[" + std::to_string(q_tot) + ", 2304, 1, 1]", blk_qw_all);

                        unpack_in("h_in", "h_cur0");
                        std::vector<std::string> blks, blk_lgs;
                        for (int bi = 0; bi < n_in_blks; bi++) {
                            std::string bn = "b" + std::to_string(bi);
                            unpack_in(bn, bn + "_t");
                            blks.push_back(bn + "_t");
                            mil += emit_conv1x1(bn + "_lg_all", bn + "_t", "blk_qw_all", q_tot);
                            blk_lgs.push_back(bn + "_lg_all");
                        }
                        if (has_bank) {
                            unpack_in("bank0", "bank0_t");
                            unpack_in("bank1", "bank1_t");
                            // Exact algebraic fusion of 6 visits x 4 loop_msg_query softmax([q·b0, q·b1]):
                            // w1 = sigmoid(q · (bank1 - bank0)), msg = bank0 + w1 * (bank1 - bank0)
                            std::vector<_Float16> lm_qw((size_t)24u * H);
                            for (int lv = 0; lv < 6; lv++) {
                                const Layer &l = m->L[m->schedule[(size_t)c * 6u + (size_t)lv].layer];
                                const float *qp = (const float *)(wbase + l.loop_msg_query.off());
                                for (size_t j = 0; j < 4u * H; j++) lm_qw[(size_t)lv * 4u * H + j] = (_Float16)(qp[j] * rsc_h);
                            }
                            mil += emit_const("lm_qw_all", "[24, 2304, 1, 1]", lm_qw);
                            mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> bank_diff = sub(x = bank1_t, y = bank0_t);\n";
                            mil += emit_conv1x1("lm_d_all", "bank_diff", "lm_qw_all", 24);
                            mil += "        tensor<fp16, [1, 24, 1, " + sN + "]> lm_w1_all = sigmoid(x = lm_d_all);\n";
                        }

                        std::string h_cur = "h_cur0";
                        std::string b_out_var;
                        std::string kv_k_list, kv_v_list, ck_list, cv_list, ca_list, cm_list;
                        const float sconv = 1.f / sqrtf(5.f), dconv = 1.f / 3.f;

                        for (int lv = 0; lv < 6; lv++) {
                            const size_t vi = (size_t)c * 6u + (size_t)lv;
                            const Visit &vis = m->schedule[vi];
                            const int li = vis.layer;
                            const int p_idx = (li >= LOOP_START && li < LOOP_END) ? vis.pass : 0;
                            const Layer &l = m->L[li];
                            const bool global = is_global(li);
                            const bool is_bnd = (li % BLOCK == 0);
                            std::string p = "v" + std::to_string(lv);

                            mil += emit_unit_rms(p + "_hn", h_cur, p + "_h_n");
                            if (is_bnd) b_out_var = p + "_h_n";

                            std::vector<std::string> msgs;
                            if (has_bank) {
                                for (int qi = 0; qi < 4; qi++) {
                                    std::string sq = std::to_string(qi);
                                    std::string wn = p + "_lmw_" + sq;
                                    std::string mn = p + "_lmm_" + sq;
                                    std::string on = p + "_msg_" + sq;
                                    mil += "        tensor<fp16, [1, 1, 1, " + sN + "]> " + wn + " = slice_by_size(x = lm_w1_all, begin = tensor<int32, [4]>([0, " +
                                           std::to_string(lv * 4 + qi) + ", 0, 0]), size = tensor<int32, [4]>([1, 1, 1, " + sN + "]));\n"
                                           "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + mn + " = mul(x = bank_diff, y = " + wn + ");\n"
                                           "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + on + " = add(x = bank0_t, y = " + mn + ");\n";
                                    msgs.push_back(on);
                                }
                            }

                            std::string xq, xk, xv;
                            if (li == 0) {
                                xq = xk = xv = h_cur;
                            } else {
                                std::vector<std::string> msrcs = blks;
                                msrcs.push_back(p + "_h_n");
                                std::vector<std::string> mixed;
                                mil += emit_res_mix(p + "_am", msrcs, blk_lgs, q_off_attn[lv], l.attn_res_query, global ? 3u : 1u, mixed);
                                if (global) { xq = mixed[0]; xk = mixed[1]; xv = mixed[2]; }
                                else { xq = xk = xv = mixed[0]; }
                            }
                            if (has_bank) {
                                if (!global) {
                                    std::string sxn = p + "_cxn";
                                    mil += emit_unit_rms(p + "_cux", xq, sxn);
                                    mil += emit_loop_ctrl(p + "_cq", l, 0, xq, msgs[0], p + "_xq_c", &sxn);
                                    mil += emit_loop_ctrl(p + "_ck", l, 1, xk, msgs[1], p + "_xk_c", &sxn);
                                    mil += emit_loop_ctrl(p + "_cv", l, 2, xv, msgs[2], p + "_xv_c", &sxn);
                                } else {
                                    mil += emit_loop_ctrl(p + "_cq", l, 0, xq, msgs[0], p + "_xq_c");
                                    mil += emit_loop_ctrl(p + "_ck", l, 1, xk, msgs[1], p + "_xk_c");
                                    mil += emit_loop_ctrl(p + "_cv", l, 2, xv, msgs[2], p + "_xv_c");
                                }
                                xq = p + "_xq_c"; xk = p + "_xk_c"; xv = p + "_xv_c";
                            }

                            std::string q_raw, rel_raw, gate_raw, sink_raw, k_raw, v_raw, dk_raw, dv_raw;
                            if (!global) {
                                mil += emit_rms_norm(p + "_nq", xq, l.attn_norm, p + "_xqn");
                                if (!has_bank) {
                                    mil += emit_q_mat(p + "_win", 8600, H, attn_w8, {
                                        {l.q.off(), 3072u}, {l.k.off(), 1024u}, {l.v.off(), 1024u},
                                        {l.rel.off(), 384u}, {l.gate.off(), 3072u}, {l.sink.off(), 24u},
                                    });
                                    mil += emit_conv1x1(p + "_pin", p + "_xqn", p + "_win", 8600);
                                    auto sl = [&](const std::string &dst, uint32_t b0, uint32_t sz) {
                                        mil += "        tensor<fp16, [1, " + std::to_string(sz) + ", 1, " + sN + "]> " + dst +
                                               " = slice_by_size(x = " + p + "_pin, begin = tensor<int32, [4]>([0, " + std::to_string(b0) +
                                               ", 0, 0]), size = tensor<int32, [4]>([1, " + std::to_string(sz) + ", 1, " + sN + "]));\n";
                                    };
                                    sl(p + "_qr", 0, 3072); sl(p + "_kr", 3072, 1024); sl(p + "_vr", 4096, 1024);
                                    sl(p + "_rr", 5120, 384); sl(p + "_gr", 5504, 3072); sl(p + "_sr", 8576, 24);
                                } else {
                                    mil += emit_rms_norm(p + "_nk", xk, l.attn_norm, p + "_xkn");
                                    mil += emit_rms_norm(p + "_nv", xv, l.attn_norm, p + "_xvn");
                                    mil += emit_q_mat(p + "_wq", 6552, H, attn_w8, {
                                        {l.q.off(), 3072u}, {l.rel.off(), 384u}, {l.gate.off(), 3072u}, {l.sink.off(), 24u},
                                    });
                                    mil += emit_q_mat(p + "_wk", 1024, H, attn_w8, {{l.k.off(), 1024u}});
                                    mil += emit_q_mat(p + "_wv", 1024, H, attn_w8, {{l.v.off(), 1024u}});
                                    mil += emit_conv1x1(p + "_pq", p + "_xqn", p + "_wq", 6552);
                                    mil += emit_conv1x1(p + "_kr", p + "_xkn", p + "_wk", 1024);
                                    mil += emit_conv1x1(p + "_vr", p + "_xvn", p + "_wv", 1024);
                                    auto sl = [&](const std::string &dst, uint32_t b0, uint32_t sz) {
                                        mil += "        tensor<fp16, [1, " + std::to_string(sz) + ", 1, " + sN + "]> " + dst +
                                               " = slice_by_size(x = " + p + "_pq, begin = tensor<int32, [4]>([0, " + std::to_string(b0) +
                                               ", 0, 0]), size = tensor<int32, [4]>([1, " + std::to_string(sz) + ", 1, " + sN + "]));\n";
                                    };
                                    sl(p + "_qr", 0, 3072); sl(p + "_rr", 3072, 384); sl(p + "_gr", 3456, 3072); sl(p + "_sr", 6528, 24);
                                }
                            } else {
                                mil += emit_rms_norm(p + "_nq", xq, l.q_inp_norm, p + "_xqn");
                                mil += emit_rms_norm(p + "_nk", xk, l.k_inp_norm, p + "_xkn");
                                mil += emit_rms_norm(p + "_nv", xv, l.v_inp_norm, p + "_xvn");
                                mil += emit_q_mat(p + "_wq", 6552, H, attn_w8, {
                                    {l.q.off(), 3072u}, {l.rel.off(), 384u}, {l.gate.off(), 3072u}, {l.sink.off(), 24u},
                                });
                                mil += emit_q_mat(p + "_wk", 1056, H, attn_w8, {{l.k.off(), 1024u}, {l.k_conv_proj.off(), 32u}});
                                mil += emit_q_mat(p + "_wv", 1056, H, attn_w8, {{l.v.off(), 1024u}, {l.v_conv_proj.off(), 32u}});
                                mil += emit_conv1x1(p + "_pq", p + "_xqn", p + "_wq", 6552);
                                mil += emit_conv1x1(p + "_pk", p + "_xkn", p + "_wk", 1056);
                                mil += emit_conv1x1(p + "_pv", p + "_xvn", p + "_wv", 1056);
                                auto slq = [&](const std::string &dst, uint32_t b0, uint32_t sz) {
                                    mil += "        tensor<fp16, [1, " + std::to_string(sz) + ", 1, " + sN + "]> " + dst +
                                           " = slice_by_size(x = " + p + "_pq, begin = tensor<int32, [4]>([0, " + std::to_string(b0) +
                                           ", 0, 0]), size = tensor<int32, [4]>([1, " + std::to_string(sz) + ", 1, " + sN + "]));\n";
                                };
                                slq(p + "_qr", 0, 3072); slq(p + "_rr", 3072, 384); slq(p + "_gr", 3456, 3072); slq(p + "_sr", 6528, 24);
                                mil += "        tensor<fp16, [1, 1024, 1, " + sN + "]> " + p + "_kr = slice_by_size(x = " + p + "_pk, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 1024, 1, " + sN + "]));\n"
                                       "        tensor<fp16, [1, 32, 1, " + sN + "]> " + p + "_dk = slice_by_size(x = " + p + "_pk, begin = tensor<int32, [4]>([0, 1024, 0, 0]), size = tensor<int32, [4]>([1, 32, 1, " + sN + "]));\n"
                                       "        tensor<fp16, [1, 1024, 1, " + sN + "]> " + p + "_vr = slice_by_size(x = " + p + "_pv, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 1024, 1, " + sN + "]));\n"
                                       "        tensor<fp16, [1, 32, 1, " + sN + "]> " + p + "_dv = slice_by_size(x = " + p + "_pv, begin = tensor<int32, [4]>([0, 1024, 0, 0]), size = tensor<int32, [4]>([1, 32, 1, " + sN + "]));\n";
                                dk_raw = p + "_dk"; dv_raw = p + "_dv";
                            }
                            q_raw = p + "_qr"; k_raw = p + "_kr"; v_raw = p + "_vr";
                            rel_raw = p + "_rr"; gate_raw = p + "_gr"; sink_raw = p + "_sr";

                            mil += emit_csel(p + "_ck3", k_raw, 1024, p + "_ck3o");
                            mil += emit_csel(p + "_cv3", v_raw, 1024, p + "_cv3o");
                            if (lv) { ck_list += ", "; cv_list += ", "; }
                            ck_list += p + "_ck3o"; cv_list += p + "_cv3o";

                            // K/V causal conv -> K L2 clip & V unit-RMS
                            mil += emit_dconv4(p + "_kcv", k_raw, l.k_conv, 1024, global ? dconv : sconv, p + "_kc", global ? &dk_raw : nullptr);
                            mil += emit_dconv4(p + "_vcv", v_raw, l.v_conv, 1024, global ? dconv : sconv, p + "_vc", global ? &dv_raw : nullptr);
                            mil += emit_l2_clip(p + "_qn", q_raw, 24, 128, &l.q_clip, QK_CLIP, 0.125f, p + "_q4");
                            mil += emit_l2_clip(p + "_kn", p + "_kc", 8, 128, nullptr, QK_CLIP, 0.125f, p + "_k4h");
                            // Unit RMS on V per KV head [1, 8, 128, N]
                            mil += "        tensor<fp16, [1, 8, 128, " + sN + "]> " + p + "_vr4 = reshape(shape = tensor<int32, [4]>([1, 8, 128, " + sN + "]), x = " + p + "_vc);\n"
                                   "        tensor<fp16, [1, 8, 128, " + sN + "]> " + p + "_vs = mul(x = " + p + "_vr4, y = fp16(0.25));\n"
                                   "        tensor<fp16, [1, 8, 128, " + sN + "]> " + p + "_vsq = mul(x = " + p + "_vs, y = " + p + "_vs);\n"
                                   "        tensor<fp16, [1, 8, 1, " + sN + "]> " + p + "_vms = reduce_mean(x = " + p + "_vsq, axes = tensor<int32, [1]>([2]), keep_dims = bool(true));\n"
                                   "        tensor<fp16, [1, 8, 1, " + sN + "]> " + p + "_vep = add(x = " + p + "_vms, y = fp16(0.000062));\n"
                                   "        tensor<fp16, [1, 8, 1, " + sN + "]> " + p + "_viv = pow(x = " + p + "_vep, y = fp16(-0.5));\n"
                                   "        tensor<fp16, [1, 8, 128, " + sN + "]> " + p + "_v4h = mul(x = " + p + "_vs, y = " + p + "_viv);\n"
                                   "        tensor<fp16, [1, 1024, 1, " + sN + "]> " + p + "_kexp = reshape(shape = tensor<int32, [4]>([1, 1024, 1, " + sN + "]), x = " + p + "_k4h);\n"
                                   "        tensor<fp16, [1, 1024, 1, " + sN + "]> " + p + "_vexp = reshape(shape = tensor<int32, [4]>([1, 1024, 1, " + sN + "]), x = " + p + "_v4h);\n";
                            if (lv) { kv_k_list += ", "; kv_v_list += ", "; }
                            kv_k_list += p + "_kexp"; kv_v_list += p + "_vexp";

                            // Rel L2 clip + exact Transformer-XL Toeplitz shift for relative bias
                            mil += emit_l2_clip(p + "_rn", rel_raw, 24, 16, &l.rel_clip, REL_CLIP, 0.25f, p + "_r4");
                            std::vector<_Float16> rb_rev(16u * N);
                            const float *rbp = (const float *)(wbase + l.rel_bias.off()); // [1024, 16]
                            for (uint32_t k = 0; k < 16u; k++)
                                for (uint32_t col = 0; col < N; col++)
                                    rb_rev[(size_t)k * N + col] = (_Float16)rbp[(size_t)(N - 1u - col) * 16u + k];
                            mil += emit_const(p + "_rbr", "[1, 1, 16, " + sN + "]", rb_rev);

                            // Exact Inkling GQA attention with banded relative bias, per-query zero-value sink, and sigmoid gate
                            mil += "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_qt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_q4);\n"
                                   "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> " + p + "_k5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = " + p + "_k4h);\n"
                                   "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> " + p + "_kt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = " + p + "_k5);\n"
                                   "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_k24 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = " + p + "_kt5);\n"
                                   "        tensor<fp16, [1, 8, 1, 128, " + sN + "]> " + p + "_v5 = reshape(shape = tensor<int32, [5]>([1, 8, 1, 128, " + sN + "]), x = " + p + "_v4h);\n"
                                   "        tensor<fp16, [1, 8, 3, 128, " + sN + "]> " + p + "_vt5 = tile(reps = tensor<int32, [5]>([1, 1, 3, 1, 1]), x = " + p + "_v5);\n"
                                   "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_v24 = reshape(shape = tensor<int32, [4]>([1, 24, 128, " + sN + "]), x = " + p + "_vt5);\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_vt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_v24);\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_sc0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + p + "_qt, y = " + p + "_k24);\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_sc = mul(x = " + p + "_sc0, y = fp16(0.08838835));\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", 16]> " + p + "_rt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_r4);\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_rb0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + p + "_rt, y = " + p + "_rbr);\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN1 + "]> " + p + "_rbp = pad(x = " + p + "_rb0, pad = tensor<int32, [8]>([0, 0, 0, 0, 0, 0, 1, 0]), mode = string(\"constant\"), constant_val = fp16(0.0));\n"
                                   "        tensor<fp16, [1, 24, " + sN1 + ", " + sN + "]> " + p + "_rbs = reshape(shape = tensor<int32, [4]>([1, 24, " + sN1 + ", " + sN + "]), x = " + p + "_rbp);\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_rb = slice_by_size(x = " + p + "_rbs, begin = tensor<int32, [4]>([0, 0, 1, 0]), size = tensor<int32, [4]>([1, 24, " + sN + ", " + sN + "]));\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_scr = add(x = " + p + "_sc, y = " + p + "_rb);\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_scm = add(x = " + p + "_scr, y = cm);\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", 1]> " + p + "_sk = reshape(shape = tensor<int32, [4]>([1, 24, " + sN + ", 1]), x = " + sink_raw + ");\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN1 + "]> " + p + "_scs = concat(axis = int32(3), interleave = bool(false), values = (" + p + "_scm, " + p + "_sk));\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN1 + "]> " + p + "_pr1 = softmax(axis = int32(3), x = " + p + "_scs);\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", " + sN + "]> " + p + "_pr = slice_by_size(x = " + p + "_pr1, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 24, " + sN + ", " + sN + "]));\n"
                                   "        tensor<fp16, [1, 24, " + sN + ", 128]> " + p + "_av = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + p + "_pr, y = " + p + "_vt);\n"
                                   "        tensor<fp16, [1, 24, 128, " + sN + "]> " + p + "_avt = transpose(perm = tensor<int32, [4]>([0, 1, 3, 2]), x = " + p + "_av);\n"
                                   "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + p + "_o0 = reshape(shape = tensor<int32, [4]>([1, 3072, 1, " + sN + "]), x = " + p + "_avt);\n"
                                   "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + p + "_gs = sigmoid(x = " + gate_raw + ");\n"
                                   "        tensor<fp16, [1, 3072, 1, " + sN + "]> " + p + "_o = mul(x = " + p + "_o0, y = " + p + "_gs);\n";

                            // Out proj + post conv + residual
                            mil += emit_q_mat(p + "_wo", H, 3072, attn_w8, {{l.out.off(), (uint32_t)H}});
                            mil += emit_conv1x1(p + "_ar", p + "_o", p + "_wo", H);
                            mil += emit_csel(p + "_ca3", p + "_ar", H, p + "_ca3o");
                            if (lv) ca_list += ", ";
                            ca_list += p + "_ca3o";
                            mil += emit_dconv4(p + "_acv", p + "_ar", l.attn_post_conv, H, sconv, p + "_ap");
                            std::string resid_v;
                            if (is_bnd) {
                                blks.push_back(p + "_h_n");
                                mil += emit_conv1x1(p + "_bout_lg_all", p + "_h_n", "blk_qw_all", q_tot);
                                blk_lgs.push_back(p + "_bout_lg_all");
                                resid_v = p + "_ap";
                            } else {
                                mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_res = add(x = " + h_cur + ", y = " + p + "_ap);\n";
                                resid_v = p + "_res";
                            }

                            // FFN mix + optional loop controller + norm + SwiGLU FFN + post conv + residual
                            mil += emit_unit_rms(p + "_rn2", resid_v, p + "_res_n");
                            std::vector<std::string> fsrcs = blks;
                            fsrcs.push_back(p + "_res_n");
                            std::vector<std::string> fmixed;
                            mil += emit_res_mix(p + "_fm", fsrcs, blk_lgs, q_off_ffn[lv], l.ffn_res_query, 1, fmixed);
                            std::string y_ffn = fmixed[0];
                            if (has_bank) {
                                mil += emit_loop_ctrl(p + "_cf", l, 3, y_ffn, msgs[3], p + "_yf_c");
                                y_ffn = p + "_yf_c";
                            }
                            mil += emit_rms_norm(p + "_fn", y_ffn, l.ffn_norm, p + "_yn");
                            mil += emit_q_mat(p + "_wgu", 2u * DFF, H, ffn_w8, {{l.dense_gate[p_idx].off(), DFF}, {l.dense_up[p_idx].off(), DFF}});
                            mil += emit_q_mat(p + "_wdn", H, DFF, ffn_w8, {{l.dense_down[p_idx].off(), (uint32_t)H}});
                            mil += emit_conv1x1(p + "_gu", p + "_yn", p + "_wgu", 2u * DFF);
                            mil += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fg = slice_by_size(x = " + p + "_gu, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, " + sff + ", 1, " + sN + "]));\n"
                                   "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fu = slice_by_size(x = " + p + "_gu, begin = tensor<int32, [4]>([0, " + sff + ", 0, 0]), size = tensor<int32, [4]>([1, " + sff + ", 1, " + sN + "]));\n";
                            if (softcap) {
                                mil += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fg1 = mul(x = " + p + "_fg, y = fp16(0.25));\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fg2 = tanh(x = " + p + "_fg1);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fg3 = mul(x = " + p + "_fg2, y = fp16(4.0));\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fg4 = sigmoid(x = " + p + "_fg);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fga = mul(x = " + p + "_fg3, y = " + p + "_fg4);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fu1 = mul(x = " + p + "_fu, y = fp16(0.04));\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fu2 = tanh(x = " + p + "_fu1);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fu3 = mul(x = " + p + "_fu2, y = fp16(25.0));\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fact = mul(x = " + p + "_fga, y = " + p + "_fu3);\n";
                            } else {
                                mil += "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fg4 = sigmoid(x = " + p + "_fg);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fga = mul(x = " + p + "_fg, y = " + p + "_fg4);\n"
                                       "        tensor<fp16, [1, " + sff + ", 1, " + sN + "]> " + p + "_fact = mul(x = " + p + "_fga, y = " + p + "_fu);\n";
                            }
                            mil += emit_conv1x1(p + "_mr", p + "_fact", p + "_wdn", H);
                            mil += emit_csel(p + "_cm3", p + "_mr", H, p + "_cm3o");
                            if (lv) cm_list += ", ";
                            cm_list += p + "_cm3o";
                            mil += emit_dconv4(p + "_mcv", p + "_mr", l.ffn_post_conv, H, sconv, p + "_mp");
                            mil += "        tensor<fp16, [1, 2304, 1, " + sN + "]> " + p + "_ho = add(x = " + resid_v + ", y = " + p + "_mp);\n";
                            h_cur = p + "_ho";
                        }

                        std::string h_final_var = h_cur;
                        if (is_last) {
                            mil += emit_unit_rms("fin_u", h_cur, "fin_hn");
                            std::vector<std::string> osrcs = blks;
                            osrcs.push_back("fin_hn");
                            std::vector<std::string> omix;
                            mil += emit_res_mix("fin_m", osrcs, blk_lgs, q_off_out, m->out_res_query, 1, omix);
                            mil += emit_rms_norm("fin_n", omix[0], m->out_norm, "fin_y");
                            h_final_var = "fin_y";
                        } else if (emit_hn_out) {
                            mil += emit_unit_rms("b1_u", h_cur, "h_n_end");
                        }

                        // Pack outputs to tensor_buffers
                        auto pack_out = [&](const std::string &src, uint32_t C, const AneSurf &surf, const std::string &nm) {
                            std::string sC = std::to_string(C);
                            mil += "        tensor<fp16, [1, 1, " + sC + ", " + sN + "]> " + nm + "_r = reshape(shape = tensor<int32, [4]>([1, 1, " + sC + ", " + sN + "]), x = " + src + ");\n"
                                   "        " + surf.buf_type() + " " + nm + " = tensor_to_tensor_buffer<ios17>(input = " + nm + "_r, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + surf.strides_str() + "));\n";
                        };
                        auto pack_conv_out = [&](const std::string &src, uint32_t C, const AneSurf &surf, const std::string &nm) {
                            std::string sC = std::to_string(C);
                            mil += "        tensor<fp16, [1, 1, " + sC + ", 32]> " + nm + "_p = pad(x = " + src +
                                   ", pad = tensor<int32, [8]>([0, 0, 0, 0, 0, 0, 0, 29]), mode = string(\"constant\"), constant_val = fp16(0.0));\n"
                                   "        " + surf.buf_type() + " " + nm + " = tensor_to_tensor_buffer<ios17>(input = " + nm + "_p, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + surf.strides_str() + "));\n";
                        };
                        mil += "        tensor<fp16, [1, 12288, 1, " + sN + "]> kv_cat = concat(axis = int32(1), interleave = bool(false), values = (" + kv_k_list + ", " + kv_v_list + "));\n"
                               "        tensor<fp16, [1, 1, 12288, 3]> ckv_cat = concat(axis = int32(2), interleave = bool(false), values = (" + ck_list + ", " + cv_list + "));\n"
                               "        tensor<fp16, [1, 1, 13824, 3]> ca_cat = concat(axis = int32(2), interleave = bool(false), values = (" + ca_list + "));\n"
                               "        tensor<fp16, [1, 1, 13824, 3]> cm_cat = concat(axis = int32(2), interleave = bool(false), values = (" + cm_list + "));\n";

                        pack_out(h_final_var, H, s_h0, "h_out");
                        if (!is_last) pack_out(b_out_var, H, s_b0, "b_out");
                        if (emit_hn_out) pack_out("h_n_end", H, s_bank1[0], "hn_out");
                        pack_out("kv_cat", 12288, s_kv[bank], "kv_out");
                        pack_conv_out("ckv_cat", 12288, s_ckv[bank], "ckv_out");
                        pack_conv_out("ca_cat", 13824, s_ca[bank], "ca_out");
                        pack_conv_out("cm_cat", 13824, s_cm[bank], "cm_out");

                        std::string rets = "h_out";
                        if (!is_last) rets += ", b_out";
                        if (emit_hn_out) rets += ", hn_out";
                        rets += ", kv_out, ckv_out, ca_out, cm_out";
                        mil += "    } -> (" + rets + ");\n}\n";

                        std::string mil_path = dir + "/model.mil";
                        std::string tmp = mil_path + "." + std::to_string(getpid()) + ".tmp";
                        FILE *fp = fopen(tmp.c_str(), "wb");
                        if (!fp || fwrite(mil.data(), 1, mil.size(), fp) != mil.size() || fclose(fp) != 0) {
                            if (fp) fclose(fp); unlink(tmp.c_str()); return false;
                        }
                        if (rename(tmp.c_str(), mil_path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
                        std::string wpath = dir + "/weights/weight.bin";
                        std::string wtmp = wpath + "." + std::to_string(getpid()) + ".tmp";
                        if (!bf.write(wtmp) || rename(wtmp.c_str(), wpath.c_str()) != 0) { unlink(wtmp.c_str()); return false; }
                        return true;
                    };

                    NSDictionary *copts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
                    if (!compiled) {
                        if (!write_chunk() || ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err]) {
                            if (getenv("INK_ANE_LOG"))
                                fprintf(stderr, "ink: ANE fused chunk %d compile failed: %s\n", c, err ? err.description.UTF8String : "null");
                            release(); return false;
                        }
                    }
                    if (![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                        if (compiled) {
                            [a.client purgeCompiledModel:model];
                            err = nil;
                            if (!write_chunk() ||
                                ![a.client compileModel:model options:copts qos:QOS_CLASS_USER_INITIATED error:&err] ||
                                ![a.client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
                                release(); return false;
                            }
                        } else { release(); return false; }
                    }

                    // Bind exact IOSurface objects by symbol name
                    NSDictionary *attrs = [model modelAttributes];
                    NSDictionary *desc = attrs[@"ANEFModelDescription"];
                    NSArray *inSyms = desc[@"kANEFModelInputSymbolsArrayKey"];
                    NSArray *outSyms = desc[@"kANEFModelOutputSymbolsArrayKey"];
                    NSArray *procs = desc[@"ANEFModelProcedures"];
                    if (!inSyms || !outSyms || !procs || procs.count == 0) { release(); return false; }
                    NSDictionary *pe = procs[0];
                    NSNumber *pid = pe[@"ANEFModelProcedureID"];
                    NSArray *inIdx = pe[@"ANEFModelInputSymbolIndexArray"];
                    NSArray *outIdx = pe[@"ANEFModelOutputSymbolIndexArray"];

                    id h_in_obj = (c == 0) ? s_h0.surf_obj : (c == 1 || c == 3 || c == 5) ? s_hpre.surf_obj : (c == 7) ? s_hb.surf_obj : s_ha.surf_obj;
                    id h_out_obj = (c == 0) ? s_hpre.surf_obj : (c == 1 || c == 3 || c == 5) ? s_ha.surf_obj : (c == 7) ? s_yfin.surf_obj : s_hb.surf_obj;
                    id b_out_obj = (c == 0) ? s_b0.surf_obj : (c == 1 || c == 3 || c == 5) ? s_b1.surf_obj : (c == 4) ? s_b2[1].surf_obj : s_b2[0].surf_obj;
                    id hn_out_obj = (c == 2) ? s_bank1[0].surf_obj : s_bank1[1].surf_obj;
                    id bank0_obj = (c == 3 || c == 4) ? s_b2[0].surf_obj : s_b2[1].surf_obj;
                    id bank1_obj = (c == 3 || c == 4) ? s_bank1[0].surf_obj : s_bank1[1].surf_obj;

                    NSMutableDictionary *imap = [NSMutableDictionary dictionary];
                    imap[@"h_in"] = h_in_obj;
                    imap[@"csel"] = s_csel.surf_obj;
                    imap[@"b0"] = s_b0.surf_obj;
                    imap[@"b1"] = s_b1.surf_obj;
                    imap[@"b2"] = s_b2[0].surf_obj;
                    imap[@"bank0"] = bank0_obj;
                    imap[@"bank1"] = bank1_obj;

                    NSMutableDictionary *omap = [NSMutableDictionary dictionary];
                    omap[@"h_out"] = h_out_obj;
                    omap[@"b_out"] = b_out_obj;
                    omap[@"hn_out"] = hn_out_obj;
                    omap[@"kv_out"] = s_kv[bank].surf_obj;
                    omap[@"ckv_out"] = s_ckv[bank].surf_obj;
                    omap[@"ca_out"] = s_ca[bank].surf_obj;
                    omap[@"cm_out"] = s_cm[bank].surf_obj;

                    NSMutableArray *iobjs = [NSMutableArray arrayWithCapacity:inIdx.count];
                    for (NSNumber *si in inIdx) {
                        NSString *sn = inSyms[si.unsignedIntegerValue];
                        id o = imap[sn];
                        if (!o) for (NSString *k in imap) if ([sn hasPrefix:[k stringByAppendingString:@"@"]]) { o = imap[k]; break; }
                        if (!o) {
                            if (getenv("INK_ANE_LOG")) fprintf(stderr, "ink: ANE fused chunk %d missing inSym %s\n", c, sn.UTF8String);
                            release(); return false;
                        }
                        [iobjs addObject:o];
                    }
                    NSMutableArray *oobjs = [NSMutableArray arrayWithCapacity:outIdx.count];
                    for (NSNumber *si in outIdx) {
                        NSString *sn = outSyms[si.unsignedIntegerValue];
                        id o = omap[sn];
                        if (!o) for (NSString *k in omap) if ([sn hasPrefix:[k stringByAppendingString:@"@"]]) { o = omap[k]; break; }
                        if (!o) {
                            if (getenv("INK_ANE_LOG")) fprintf(stderr, "ink: ANE fused chunk %d missing outSym %s\n", c, sn.UTF8String);
                            release(); return false;
                        }
                        [oobjs addObject:o];
                    }
                    chunks[c].model = model;
                    chunks[c].proc = pid;
                    chunks[c].in_objs = [iobjs copy];
                    chunks[c].in_idx = [inIdx copy];
                    chunks[c].out_objs = [oobjs copy];
                    chunks[c].out_idx = [outIdx copy];
                } @catch (NSException *) {
                    release(); return false;
                }
            }
        }
        ready = true;
        if (getenv("INK_ANE_LOG")) {
            fprintf(stderr, "ink: ANE fused 8x6-visit dense prefill ready (%s/%s, FF=%u, N=%u, %.2fs)\n",
                    attn_w8 ? "attn=W8" : "attn=W4", ffn_w8 ? "ffn=W8" : "ffn=W4", DFF, N, CFAbsoluteTimeGetCurrent() - t_init0);
        }
        return true;
    }

    bool enqueue_chunk(int c, uint64_t wait_ane_v, uint64_t wait_exp_v, uint64_t sig_ane_v) {
        if (!ready || c < 0 || c >= N_CHUNKS || failed.load(std::memory_order_acquire)) return false;
        const AneApi &a = get_ane_api();
        const ChunkModel &cm = chunks[c];
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return inflight < 8; });
            inflight++;
        }
        @autoreleasepool {
            @try {
                NSMutableArray *waits = [NSMutableArray arrayWithCapacity:2];
                if (wait_ane_v > 0) [waits addObject:[a.cWait waitEventWithValue:wait_ane_v sharedEvent:ev_ane eventType:0]];
                if (wait_exp_v > 0) [waits addObject:[a.cWait waitEventWithValue:wait_exp_v sharedEvent:ev_exp eventType:0]];
                uint32_t sig_sym = [cm.out_idx[0] unsignedIntValue];
                id se = [a.cSig signalEventWithValue:sig_ane_v symbolIndex:sig_sym eventType:0 sharedEvent:ev_ane];
                id evs = [a.cEvs sharedEventsWithSignalEvents:@[se] waitEvents:waits];
                id req = [a.cReq requestWithInputs:cm.in_objs inputIndices:cm.in_idx outputs:cm.out_objs outputIndices:cm.out_idx
                                     weightsBuffer:nil perfStats:nil procedureIndex:cm.proc sharedEvents:evs transactionHandle:nil];
                if (!req) {
                    std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release); return false;
                }
                AneFusedDensePrefillCtx *self_ptr = this;
                id<MTLSharedEvent> ev_ref = ev_ane;
                [req setCompletionHandler:^(BOOL success, NSError *cerr) {
                    self_ptr->prof_done[c] = CFAbsoluteTimeGetCurrent();
                    if (!success) {
                        if (getenv("INK_ANE_LOG"))
                            fprintf(stderr, "ink: ANE fused chunk %d failed: %s\n", c, cerr ? cerr.description.UTF8String : "null");
                        self_ptr->failed.store(true, std::memory_order_release);
                        if (ev_ref.signaledValue < sig_ane_v) ev_ref.signaledValue = sig_ane_v;
                    }
                    std::lock_guard<std::mutex> lk(self_ptr->mu);
                    self_ptr->inflight--; self_ptr->cv.notify_all();
                }];
                NSError *err = nil;
                if (![a.client evaluateWithModel:cm.model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err]) {
                    std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                    failed.store(true, std::memory_order_release); return false;
                }
                return true;
            } @catch (NSException *) {
                std::lock_guard<std::mutex> lk(mu); inflight--; cv.notify_all();
                failed.store(true, std::memory_order_release); return false;
            }
        }
    }
};

static bool tight_ane_ram(const ink_model *m) {
    if (!m || !m->dev) return false;
    uint64_t ws = (uint64_t)m->dev.recommendedMaxWorkingSetSize;
    return (ws > 0 && ws <= (6144ull << 20)) || getenv("INK_ANE_TRANSIENT") != nullptr;
}

static void release_ane_dec(ink_session *s) {
    if (s->ane_sdense_dec) { delete s->ane_sdense_dec; s->ane_sdense_dec = nullptr; }
    if (s->ane_dffn_dec) { delete s->ane_dffn_dec; s->ane_dffn_dec = nullptr; }
}

static void release_ane_dense(ink_session *s, bool include_dec = true) {
    if (s->ane) {
        delete s->ane;
        s->ane = nullptr;
    }
    if (s->ane_moe) {
        delete s->ane_moe;
        s->ane_moe = nullptr;
    }
    if (s->ane_sdense) {
        delete s->ane_sdense;
        s->ane_sdense = nullptr;
    }
    if (s->ane_smoe) {
        delete s->ane_smoe;
        s->ane_smoe = nullptr;
    }
    if (s->ane_dffn) {
        delete s->ane_dffn;
        s->ane_dffn = nullptr;
    }
    if (s->ane_fused) {
        delete s->ane_fused;
        s->ane_fused = nullptr;
    }
    if (include_dec) release_ane_dec(s);
}

static bool ensure_ane_fused_prefill(ink_session *s) {
    if (!s || !s->m || !s->m->is_dense_unrolled) return false;
    if (tight_ane_ram(s->m)) release_ane_dec(s);
    if (!s->ane_fused) s->ane_fused = new AneFusedDensePrefillCtx();
    if (!s->ane_fused->init(s->m)) {
        delete s->ane_fused;
        s->ane_fused = nullptr;
        return false;
    }
    return true;
}

static bool ensure_ane_dense_ffn(ink_session *s, uint32_t L) {
    if (tight_ane_ram(s->m)) release_ane_dec(s);
    const uint32_t bucket = L <= 512u ? 512u : ANE_WIDE;
    if (!s->ane_dffn) s->ane_dffn = new AneDenseFFNCtx();
    if (!s->ane_dffn->init(s->m, bucket)) {
        delete s->ane_dffn;
        s->ane_dffn = nullptr;
        return false;
    }
    return true;
}

static bool ensure_ane_static_dense(ink_session *s, uint32_t L) {
    if (tight_ane_ram(s->m)) release_ane_dec(s);
    // A loaded wide graph also takes short prompts, padded. That beats compiling and loading a second one.
    const bool wide_loaded = s->ane_sdense && s->ane_sdense->N == ANE_WIDE && s->m->streaming;
    const uint32_t bucket = L <= 512u && !wide_loaded ? 512u : ANE_WIDE;
    if (!s->ane_sdense) s->ane_sdense = new AneStaticDenseCtx();
    if (!s->ane_sdense->init(s->m, bucket)) {
        delete s->ane_sdense;
        s->ane_sdense = nullptr;
        return false;
    }
    return true;
}

static bool ensure_ane_decode_dense(ink_session *s, uint32_t L) {
    if (!s || !s->m || !s->m->is_dense_unrolled) return false;
    if (tight_ane_ram(s->m)) release_ane_dense(s, /*include_dec=*/false);
    const uint32_t bucket = L <= 8u ? 8u : 16u;
    if (!s->ane_sdense_dec) s->ane_sdense_dec = new AneStaticDenseCtx();
    if (!s->ane_sdense_dec->init(s->m, bucket)) {
        delete s->ane_sdense_dec;
        s->ane_sdense_dec = nullptr;
        return false;
    }
    if (!s->ane_dffn_dec) s->ane_dffn_dec = new AneDenseFFNCtx();
    if (!s->ane_dffn_dec->init(s->m, bucket)) {
        delete s->ane_dffn_dec;
        s->ane_dffn_dec = nullptr;
        return false;
    }
    return true;
}

static bool ensure_ane_static_moe(ink_session *s, uint32_t n_bucket) {
    if (!s->ane_smoe) s->ane_smoe = new AneStaticMoeCtx();
    if (!s->ane_smoe->init(s->m, n_bucket)) {
        delete s->ane_smoe;
        s->ane_smoe = nullptr;
        return false;
    }
    return true;
}

// Wide hybrid prefill still slices attention at PB to protect the sliding KV ring.
static bool ensure_ane_dense(ink_session *s, uint32_t L, bool use_w8a16) {
    const uint32_t bucket = L <= 256u ? 256u : (L <= 512u ? 512u : ANE_WIDE);
    if (!s->ane) s->ane = new AneDenseCtx();
    if (!s->ane->init(s->m->dev, bucket, use_w8a16)) {
        delete s->ane;
        s->ane = nullptr;
        return false;
    }
    return true;
}

static bool ensure_ane_moe(ink_session *s, uint32_t n_bucket) {
    if (!s->ane_moe) s->ane_moe = new AneMoeCtx();
    const char *adapt = getenv("INK_ANE_ADAPT");
    const bool adaptive = n_bucket == 256 && neo_tq15_model(s->m) &&
                          !getenv("INK_ANE_MOE_N") && (!adapt || strcmp(adapt, "0") != 0);
    if (!s->ane_moe->init(s->m->dev, n_bucket, adaptive)) {
        delete s->ane_moe;
        s->ane_moe = nullptr;
        return false;
    }
    return true;
}

static void release_prefill_scratch(ink_session *s) {
    if (s->m->streaming || getenv("INK_ANE_TRANSIENT") != nullptr ||
        (tight_ane_ram(s->m) && !s->m->is_dense_unrolled))
        release_ane_dense(s, /*include_dec=*/false);
    if (getenv("INK_DEBUG_DIR")) return;
    s->p_cap = 0;
    s->p_tokens = nil;
    for (int k = 0; k < 4; k++) s->p_hb[k] = nil;
    s->p_slots = s->p_mixed = s->p_msgs = s->p_xin = s->p_low = s->p_proj = s->p_qn = s->p_rel = nil;
    s->p_o = s->p_a = s->p_resid = s->p_y = s->p_router = s->p_ids = s->p_wts = s->p_counts = nil;
    s->p_lists = s->p_tiles = s->p_args = s->p_act = s->p_z = s->p_m = s->p_rinv = s->p_qh = s->p_dfeat = nil;
    s->p_lora_mid = s->p_lora_gu = nil;
}

static void refresh_res4(ink_session *s) {
    if (!s || !s->m->has_mtl4) return;
    if (@available(macOS 26.0, *)) {
        if (!s->param4) s->param4 = [s->m->dev newBufferWithLength:(2u << 20) options:MTLResourceStorageModeShared];
        id<MTLResidencySet> rs = s->s_res4;
        if (!rs) {
            MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
            rsd.initialCapacity = 192;
            NSError *e = nil;
            rs = [s->m->dev newResidencySetWithDescriptor:rsd error:&e];
            if (!rs) return;
            s->s_res4 = rs;
        } else {
            [rs removeAllAllocations];
        }
        auto add = [&](id<MTLBuffer> b) { if (b) [rs addAllocation:b]; };
        add(s->param4);
        add(s->embd_tmp); add(s->embd_seq);
        add(s->spec_grids); add(s->spec_miss); add(s->spec_hits);
        add(s->b_tokens);
        for (int k = 0; k < 4; k++) add(s->b_hb[k]);
        add(s->b_slots); add(s->b_mixed); add(s->b_msgs); add(s->b_xin); add(s->b_low);
        add(s->b_proj); add(s->b_qn); add(s->b_rel); add(s->b_o); add(s->b_resid); add(s->b_y);
        add(s->b_xh); add(s->b_xs);
        add(s->b_router); add(s->b_ids); add(s->b_wts); add(s->b_counts); add(s->b_lists);
        add(s->b_active); add(s->b_act); add(s->b_z); add(s->b_logits); add(s->b_rinv); add(s->b_att);
        add(s->lm_part); add(s->argmax_tok); add(s->lm_cand_buf); add(s->lm_x_shared);
#ifdef INK_HEAD_PROBE
        add(s->head_probe);
#endif
        add(s->conv_buf); add(s->hist_buf); add(s->debug);
        for (id<MTLBuffer> b : s->K) add(b);
        for (id<MTLBuffer> b : s->V) add(b);
        for (id<MTLBuffer> b : s->K_bbox) add(b);
        add(s->att_sel);
        add(s->lora_mid); add(s->lora_gu);
        if (s->lora) add(s->lora->buf);
        add(s->samp_law); add(s->d_samp_law); add(s->samp_part);
        add(s->samp_hist_cnt); add(s->samp_hist_mass);
        add(s->samp_cand_d); add(s->samp_cand_id); add(s->samp_cand_cnt); add(s->samp_out);
        if (s->dr) {
            add(s->dr->w); add(s->dr->rp_buf); add(s->dr->w2_q4); add(s->dr->w2_q8); add(s->dr->joint_small);
            add(s->d_feat); add(s->d_ctx); add(s->d_kvp); add(s->d_K); add(s->d_V); add(s->d_frnn);
            add(s->d_h); add(s->d_a); add(s->d_qkv); add(s->d_q); add(s->d_o); add(s->d_y);
            add(s->d_gu); add(s->d_act); add(s->d_hid); add(s->d_base); add(s->d_jconst);
            add(s->d_st); add(s->d_lat); add(s->d_lg); add(s->d_part); add(s->d_tok); add(s->d_conf);
            add(s->d_tpart); add(s->d_topk); add(s->d_tnodes); add(s->d_front);
            add(s->d_cand_meta); add(s->d_cand_raw); add(s->d_cand_rows); add(s->d_cand_base);
            add(s->d_d2_dyn); add(s->d_d2_live_K); add(s->d_d2_live_V);
            add(s->d_d2_gate); add(s->d_d2_cids); add(s->d_d2_cval); add(s->d_xh); add(s->d_xs);
        }
        [rs commit];
        [rs requestResidency];
    }
}

static bool ensure_kv_cap(ink_session *s, uint32_t needed_end, uint32_t want_L, char *err, size_t errlen) {
    ink_model *m = s->m;
    const bool tight_mem = m->streaming || m->stream_lm_head || m->lm_head_buf != nil;
    const uint32_t align_step = tight_mem ? 512u : 1024u;
    const uint32_t max_cap = (uint32_t)align_up((uint64_t)s->max_ctx, align_step);
    const bool need_kv = needed_end > s->kv_cap;
    const bool need_d = s->dr != nullptr && (s->dr->is_dflash2 ? (!s->d_K || !s->d_V) : (needed_end + DBLOCK + MAXB > s->d_slots));
    const uint32_t eff_end = std::max<uint32_t>(needed_end, s->kv_cap);
    const uint32_t want_ch = std::max<uint32_t>({
        (eff_end + ATT_CHUNK_GLOBAL - 1u) / ATT_CHUNK_GLOBAL + 2u,
        (WINDOW + MAXB + ATT_CHUNK - 1u) / ATT_CHUNK + 2u,
        s->dr ? 128u : 32u
    });
    const uint32_t eff_L = std::max<uint32_t>(want_L, s->dr ? DBLOCK : 1u);
    const bool need_att = want_ch > s->b_att_ch || eff_L > s->b_att_L;
    if (!need_kv && !need_d && !need_att) return true;

    @autoreleasepool {
        id<MTLCommandBuffer> blit_cb = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        auto get_blit = [&]() -> id<MTLBlitCommandEncoder> {
            if (!blit) {
                blit_cb = [m->queue commandBuffer];
                blit = [blit_cb blitCommandEncoder];
            }
            return blit;
        };

        if (need_kv) {
            const uint32_t init_cap = tight_mem ? 512u : 4096u;
            uint32_t target = s->kv_cap == 0
                ? std::max<uint32_t>(std::min<uint32_t>((uint32_t)s->max_ctx, init_cap), needed_end)
                : std::max<uint32_t>(s->kv_cap * 2u, needed_end);
            uint32_t new_cap = (uint32_t)std::min<uint64_t>(align_up(target, align_step), std::max<uint64_t>(max_cap, align_up(needed_end, align_step)));
            if (new_cap < needed_end) new_cap = needed_end;
            const size_t hb = kv_head_bytes(s->kv_fmt);
            const size_t old_head_stride = (size_t)s->kv_cap * hb;
            const size_t new_head_stride = (size_t)new_cap * hb;
            const size_t copy_bytes = (size_t)s->pos * hb;
            // Resize one global visit at a time so peak memory overhead during growth is 1/8th (1 visit)
            // instead of keeping all 8 old + all 8 new global KV caches resident simultaneously.
            for (size_t v = 0; v < m->schedule.size(); v++) {
                if (!is_global(m->schedule[v].layer)) continue;
                @autoreleasepool {
                    id<MTLBuffer> nK = pbuf(m, (size_t)new_cap * kv_slot_floats(s->kv_fmt));
                    id<MTLBuffer> nV = pbuf(m, (size_t)new_cap * kv_slot_floats(s->kv_fmt));
                    if (!nK || !nV) {
                        if (err && errlen) snprintf(err, errlen, "cannot grow global KV cache to %u tokens", new_cap);
                        return false;
                    }
                    if (copy_bytes > 0 && s->K[v] && s->V[v]) {
                        id<MTLCommandBuffer> bcb = [m->queue commandBuffer];
                        id<MTLBlitCommandEncoder> be = [bcb blitCommandEncoder];
                        for (uint32_t hk = 0; hk < 8; hk++) {
                            [be copyFromBuffer:s->K[v] sourceOffset:hk * old_head_stride toBuffer:nK destinationOffset:hk * new_head_stride size:copy_bytes];
                            [be copyFromBuffer:s->V[v] sourceOffset:hk * old_head_stride toBuffer:nV destinationOffset:hk * new_head_stride size:copy_bytes];
                        }
                        [be endEncoding];
                        [bcb commit];
                        [bcb waitUntilCompleted];
                    }
                    s->K[v] = nK;
                    s->V[v] = nV;
                    if (s->kv_sparse_k > 0) {
                        uint32_t nb = (new_cap + 63u) / 64u;
                        s->K_bbox[v] = pbuf(m, (size_t)nb * 8u * 128u);
                        s->kv_bbox_valid[v] = 0;
                    }
                }
            }
            s->kv_cap = new_cap;
        }

        if (need_d) {
            if (s->dr->is_dflash2) {
                // DFlash 2: all 5 layers are 2048-slot sliding rings (fixed 22.3 MiB, never needs growth)
                s->d_K = pbuf(m, (size_t)(s->dr->d2_n_layers * DRING) * DKV_SLOT_FLOATS);
                s->d_V = pbuf(m, (size_t)(s->dr->d2_n_layers * DRING) * DKV_SLOT_FLOATS);
                if (!s->d_K || !s->d_V) {
                    if (err && errlen) snprintf(err, errlen, "cannot allocate DFlash 2 KV cache");
                    return false;
                }
                s->d_slots = (uint32_t)s->max_ctx + DBLOCK + MAXB;
            } else {
                uint32_t want_d = needed_end + DBLOCK + MAXB;
                uint32_t target = s->d_slots == 0
                    ? std::max<uint32_t>(s->kv_cap + DBLOCK + MAXB, want_d)
                    : std::max<uint32_t>(s->d_slots * 2u, want_d);
                uint32_t new_slots = (uint32_t)align_up(target, 1024u);
                const size_t d_row_bytes = DKV_SLOT_FLOATS * 4u;
                id<MTLBuffer> newDK = pbuf(m, (size_t)(2 * DRING + new_slots) * DKV_SLOT_FLOATS);
                id<MTLBuffer> newDV = pbuf(m, (size_t)(2 * DRING + new_slots) * DKV_SLOT_FLOATS);
                if (!newDK || !newDV) {
                    if (err && errlen) snprintf(err, errlen, "cannot grow DSpark KV cache to %u tokens", new_slots);
                    return false;
                }
                if (s->pos > 0 && s->d_K && s->d_V) {
                    id<MTLBlitCommandEncoder> be = get_blit();
                    const size_t ring_bytes = (size_t)DRING * d_row_bytes;
                    const size_t g_bytes = (size_t)s->pos * d_row_bytes;
                    const size_t old_l2 = (size_t)(DRING + s->d_slots) * d_row_bytes;
                    const size_t new_l2 = (size_t)(DRING + new_slots) * d_row_bytes;
                    [be copyFromBuffer:s->d_K sourceOffset:0 toBuffer:newDK destinationOffset:0 size:ring_bytes];
                    [be copyFromBuffer:s->d_V sourceOffset:0 toBuffer:newDV destinationOffset:0 size:ring_bytes];
                    [be copyFromBuffer:s->d_K sourceOffset:ring_bytes toBuffer:newDK destinationOffset:ring_bytes size:g_bytes];
                    [be copyFromBuffer:s->d_V sourceOffset:ring_bytes toBuffer:newDV destinationOffset:ring_bytes size:g_bytes];
                    [be copyFromBuffer:s->d_K sourceOffset:old_l2 toBuffer:newDK destinationOffset:new_l2 size:ring_bytes];
                    [be copyFromBuffer:s->d_V sourceOffset:old_l2 toBuffer:newDV destinationOffset:new_l2 size:ring_bytes];
                    [be endEncoding]; [blit_cb commit]; [blit_cb waitUntilCompleted]; blit = nil; blit_cb = nil;
                }
                s->d_K = newDK; s->d_V = newDV; s->d_slots = new_slots;
            }
        }

        if (need_att) {
            // Grow only the dimension that is short: drafts lengthen a token at a time, and doubling the chunks for each
            // of those steps once took this buffer past 1 GB.
            const uint32_t new_ch = want_ch > s->b_att_ch ? std::max<uint32_t>(want_ch, s->b_att_ch * 2u) : s->b_att_ch;
            const uint32_t new_L = eff_L > s->b_att_L ? (eff_L > 1 ? (uint32_t)align_up(eff_L, 8) : 1u) : s->b_att_L;
            s->b_att = pbuf(m, (size_t)new_L * N_HEAD * new_ch * 132);
            if (!s->b_att) {
                if (err && errlen) snprintf(err, errlen, "cannot allocate attention scratch (%u x %u)", new_L, new_ch);
                return false;
            }
            s->att_scratch = s->b_att;
            s->b_att_ch = new_ch;
            s->b_att_L = new_L;
        }
        refresh_res4(s);
    }
    return true;
}

ink_session *ink_session_new(ink_model *m, int max_ctx, char *err, size_t errlen) {
    if (max_ctx < 1) { snprintf(err, errlen, "max_ctx must be positive"); return nullptr; }
    ink_session *s = new ink_session();
    s->m = m;
    s->max_ctx = max_ctx;
    const bool tight_mem = m->streaming || m->stream_lm_head || m->lm_head_buf != nil;
    s->kv_fmt = select_kv_fmt(tight_mem && max_ctx >= 512);
    if (const char *sp = getenv("INK_KV_SPARSE")) {
        int k = atoi(sp);
        if (k > 0) s->kv_sparse_k = (uint32_t)std::min(k, 200);
    }
    const size_t B = MAXB;
    s->b_tokens = buf(m, B);
    for (int k = 0; k < 4; k++) s->b_hb[k] = pbuf(m, B * H);
    s->b_slots = pbuf(m, 8 * B * H); s->b_mixed = pbuf(m, B * 4 * H); s->b_msgs = pbuf(m, B * 4 * H);
    s->b_xin = pbuf(m, B * 4 * H); s->b_low = pbuf(m, B * 4 * 64); s->b_proj = pbuf(m, B * P_END);
    s->b_qn = pbuf(m, B * 3072); s->b_rel = pbuf(m, B * 24 * 1024); s->b_o = pbuf(m, B * 3072);
    s->b_resid = pbuf(m, B * H); s->b_y = pbuf(m, B * 4 * H); s->b_router = buf(m, B * 128);
    s->b_ids = buf(m, B * 8); s->b_wts = pbuf(m, B * 8); s->b_counts = pbuf(m, 128); s->b_lists = pbuf(m, 128 * 128);
    const size_t b_act_w = std::max<size_t>(8u * FF, 2u * (size_t)m->dense_ff);
    const size_t b_z_w = std::max<size_t>(8u * H, (size_t)m->dense_ff);
    const size_t b_xh_cols = std::max<size_t>(3072u, (size_t)m->dense_ff);
    s->b_active = buf(m, 129); s->b_act = pbuf(m, B * b_act_w); s->b_z = pbuf(m, B * b_z_w);
    s->b_logits = buf(m, B * INK_VOCAB); s->b_rinv = pbuf(m, B * 16);
    s->b_xh = pbuf(m, (3u * B * b_xh_cols) / 2u);
    s->b_xs = pbuf(m, 3u * (b_xh_cols / 32u) * B);
    s->lm_part = pbuf(m, B * ((INK_VOCAB + 7) / 8) * 2);
    s->argmax_tok = buf(m, B);
    // Alias decode scratch onto batched scratch (decode and batched never run concurrently).
    for (int k = 0; k < 4; k++) s->hb[k] = s->b_hb[k];
    s->slots = s->b_slots; s->mixed = s->b_mixed; s->msgs = s->b_msgs; s->xin = s->b_xin;
    s->low = s->b_low; s->proj = s->b_proj; s->qn = s->b_qn; s->rel = s->b_rel;
    s->o = s->b_o; s->resid = s->b_resid; s->y = s->b_y; s->router = s->b_router;
    s->act = s->b_act; s->logits = s->b_logits; s->rinv = s->b_rinv;
    s->conv_buf = pbuf(m, m->schedule.size() * CONV_VISIT_FLOATS);
    s->hist_buf = pbuf(m, m->schedule.size() * HIST_VISIT_FLOATS);
    s->needs_conv_zero = true;
#ifdef INK_HEAD_PROBE
    s->head_probe = buf(m, (m->schedule.size() + 1) * N_HEAD * HEAD_DIM);
#endif
    if (getenv("INK_DEBUG")) s->debug = buf(m, m->schedule.size() * H);
    const size_t kv_sf = kv_slot_floats(s->kv_fmt);
    s->K.resize(m->schedule.size(), nil);
    s->V.resize(m->schedule.size(), nil);
    s->K_bbox.resize(m->schedule.size(), nil);
    s->kv_bbox_valid.assign(m->schedule.size(), 0u);
    if (s->kv_sparse_k > 0) s->att_sel = pbuf(m, (size_t)MAXB * 8u * ATT_BBOX_MAX_SEL);
    for (size_t v = 0; v < m->schedule.size(); v++) {
        if (!is_global(m->schedule[v].layer)) {
            s->K[v] = pbuf(m, (size_t)RING * kv_sf);
            s->V[v] = pbuf(m, (size_t)RING * kv_sf);
        }
    }
    if (m->stream_embd) {
        s->embd_tmp_cap = (uint32_t)MAXB;
        s->embd_tmp = [m->dev newBufferWithLength:(NSUInteger)((uint64_t)MAXB * m->embd_row_bytes)
                                         options:MTLResourceStorageModeShared];
        s->embd_seq = [m->dev newBufferWithLength:(NSUInteger)(MAXB * sizeof(uint32_t))
                                         options:MTLResourceStorageModeShared];
        if (!s->embd_tmp || !s->embd_seq) { snprintf(err, errlen, "cannot allocate embd staging buffer"); delete s; return nullptr; }
        uint32_t *seq = (uint32_t *)s->embd_seq.contents;
        for (uint32_t k = 0; k < (uint32_t)MAXB; k++) seq[k] = k;
    }
    if (m->streaming) {
        s->spec_grids = [m->dev newBufferWithLength:(NSUInteger)(2048u * 3u * sizeof(uint32_t))
                                           options:MTLResourceStorageModeShared];
        s->spec_miss = [m->dev newBufferWithLength:(NSUInteger)64u options:MTLResourceStorageModeShared];
        s->spec_hits = [m->dev newBufferWithLength:(NSUInteger)(N_VISITS * 4u * sizeof(uint32_t))
                                          options:MTLResourceStorageModeShared];
        s->spec_hit_active = [m->dev newBufferWithLength:(NSUInteger)(129u * sizeof(uint32_t))
                                                options:MTLResourceStorageModeShared];
        s->spec_miss_active = [m->dev newBufferWithLength:(NSUInteger)(129u * sizeof(uint32_t))
                                                 options:MTLResourceStorageModeShared];
    }
    if (m->stream_lm_head) {
        s->lm_cand_buf = buf(m, (size_t)MAXB * (32768u / 4u));
        s->lm_x_shared = buf(m, (size_t)MAXB * H);
        if (!s->lm_cand_buf || !s->lm_x_shared) { snprintf(err, errlen, "cannot allocate streamed lm_head buffers"); delete s; return nullptr; }
    }
    if (!ensure_kv_cap(s, (uint32_t)std::min(max_ctx, tight_mem ? 512 : 4096), 1u, err, errlen)) { delete s; return nullptr; }
    refresh_res4(s);
    return s;
}

static bool stage_embd(ink_session *s, const int32_t *toks, uint32_t n) {
    ink_model *m = s->m;
    if (!m->stream_embd || n == 0) return true;
    const uint64_t rb = m->embd_row_bytes;
    if (n > s->embd_tmp_cap) {
        uint32_t new_cap = std::max<uint32_t>(n, (uint32_t)MAXB);
        id<MTLBuffer> nb = [m->dev newBufferWithLength:(NSUInteger)((uint64_t)new_cap * rb)
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> ns = [m->dev newBufferWithLength:(NSUInteger)((uint64_t)new_cap * sizeof(uint32_t))
                                              options:MTLResourceStorageModeShared];
        if (!nb || !ns) return false;
        uint32_t *seq = (uint32_t *)ns.contents;
        for (uint32_t k = 0; k < new_cap; k++) seq[k] = k;
        s->embd_tmp = nb;
        s->embd_seq = ns;
        s->embd_tmp_cap = new_cap;
        refresh_res4(s);
    }
    uint8_t *dst = (uint8_t *)s->embd_tmp.contents;
    const uint64_t vocab_rows = (uint64_t)m->embd.rows();
    for (uint32_t k = 0; k < n; k++) {
        if (k > 0 && toks[k] == toks[k - 1]) {
            memcpy(dst + (uint64_t)k * rb, dst + (uint64_t)(k - 1) * rb, (size_t)rb);
            continue;
        }
        uint64_t tid = (uint64_t)(uint32_t)toks[k];
        if (tid >= vocab_rows) tid = 0;
        if (!pread_all(m->embd_fd, dst + (uint64_t)k * rb, (size_t)rb, m->embd_file_off + tid * rb)) return false;
    }
    return true;
}

void ink_session_free(ink_session *s) {
    if (!s) return;
    release_ane_dense(s);
    if (@available(macOS 26.0, *)) {
        if (s->s_res4) [(id<MTLResidencySet>)s->s_res4 endResidency];
    }
    s->s_res4 = nil;
    s->param4 = nil;
    delete s;
}

void ink_session_reset(ink_session *s) {
    s->pos = 0;
    s->last_L = 0;
    s->last_is_tree = false;
    s->pending_rb_keep = 0;
    s->pending_rb_L = 0;
    s->pending_kv_compact = false;
    s->pending_d_inject = false;
    s->needs_conv_zero = true;
    std::fill(s->kv_bbox_valid.begin(), s->kv_bbox_valid.end(), 0u);
    s->tok_hist.clear();
    s->prefix_epoch++;
}

int ink_session_pos(const ink_session *s) { return s->pos; }
const float *ink_logits(const ink_session *s) { return (const float *)s->logits.contents; }
int32_t ink_argmax(const ink_session *s) { return ((const int32_t *)s->argmax_tok.contents)[0]; }
const int32_t *ink_batch_argmax(const ink_session *s) { return (const int32_t *)s->argmax_tok.contents; }
void ink_session_set_screened(ink_session *s, float window) { if (s) s->screen_window = window; }
void ink_session_set_greedy(ink_session *s, int greedy_only) { if (s) s->greedy_only = greedy_only != 0; }
double ink_last_gpu_seconds(const ink_session *s) { return s->gpu_seconds; }
const float *ink_debug_buffer(const ink_session *s, const char *name, size_t *floats) {
    id<MTLBuffer> b = nil;
    NSString *n = @(name);
    if ([n isEqualToString:@"mixed"]) b = s->mixed; else if ([n isEqualToString:@"proj"]) b = s->proj;
    else if ([n isEqualToString:@"qn"]) b = s->qn; else if ([n isEqualToString:@"rel"]) b = s->rel;
    else if ([n isEqualToString:@"o"]) b = s->o; else if ([n isEqualToString:@"resid"]) b = s->resid;
    else if ([n isEqualToString:@"y"]) b = s->y; else if ([n isEqualToString:@"router"]) b = s->router;
    else if ([n isEqualToString:@"act"]) b = s->act; else if ([n isEqualToString:@"slots"]) b = s->slots;
    else if ([n hasPrefix:@"hb"]) b = s->hb[[n substringFromIndex:2].intValue & 3];
    else if ([n isEqualToString:@"K0"]) b = s->K[0]; else if ([n isEqualToString:@"V0"]) b = s->V[0];
    else if ([n isEqualToString:@"lm_x"]) b = s->lm_x_shared;  // final hidden rows, streamed lm_head only
    else if ([n isEqualToString:@"p_o"]) b = s->p_o; else if ([n isEqualToString:@"p_qn"]) b = s->p_qn;
    if (!b) return nullptr;
    if (floats) *floats = b.length / 4;
    return (const float *)b.contents;
}
const float *ink_debug_visits(const ink_session *s) { return s->debug ? (const float *)s->debug.contents : nullptr; }

size_t ink_profile_report(const ink_session *s, char *out, size_t outlen) {
    if (!s->prof_time || outlen == 0) { if (outlen) out[0] = 0; return 0; }
    NSArray<NSString *> *keys = [s->prof_time keysSortedByValueUsingComparator:^(NSNumber *a, NSNumber *b) { return [b compare:a]; }];
    int n = snprintf(out, outlen, "%-16s %10s %8s %10s\n", "kernel", "ms total", "share", "dispatches");
    for (NSString *k in keys) {
        if (n < 0 || (size_t)n >= outlen) break;
        double t = s->prof_time[k].doubleValue;
        n += snprintf(out + n, outlen - n, "%-16s %10.2f %7.1f%% %10ld\n", k.UTF8String, t * 1000, 100 * t / s->prof_total, (long)s->prof_count[k].integerValue);
    }
    return n > 0 ? (size_t)n : 0;
}

// ------------------------------------------------------------------ encoding helpers

namespace {

// With a profiler attached, every dispatch gets its own encoder with GPU timestamps at its
// boundaries, so per-kernel time can be attributed (at the cost of extra encoder overhead).
struct Profiler {
    NSArray<id<MTLCounterSampleBuffer>> *samples;   // 2048 dispatches each
    std::vector<NSString *> names;
};

struct Enc {
    ink_model *m;
    id<MTLComputeCommandEncoder> e;
    id<MTLCommandBuffer> cb = nil;
    Profiler *prof = nullptr;
    bool auto_barrier = false;
    // Metal 4 native encoding (macOS 26+): active when e4 != nil
    id e4 = nil;
    id at4 = nil;
    uint8_t *p4_ptr = nullptr;
    uint64_t p4_gpu = 0;
    size_t p4_off = 0;
    uint64_t w_gpu = 0;
    int cb4_idx = 0;
    double gpu4_kicked = 0.0;
    bool kicked4 = false;

    id extra_res4[MAXB] = {nil};
    int n_extra_res4 = 0;
    // Optional zero-sync indirect dispatch gate (when gate_buf != nil, disp() writes {gx,gy,gz} and dispatches indirectly)
    id<MTLBuffer> gate_buf = nil;
    uint32_t *gate_ptr = nullptr;
    uint32_t gate_count = 0, gate_cap = 0;

    void begin_mtl4(ink_session *s, const id *more_res = nullptr, int n_more = 0) {
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandAllocator> al0 = m->alloc4[0], al1 = m->alloc4[1];
            id<MTL4CommandBuffer> c4 = m->cb4[0];
            id<MTL4ArgumentTable> at = m->at4;
            [al0 reset]; [al1 reset];
            [c4 beginCommandBufferWithAllocator:al0];
            n_extra_res4 = 0;
            if (s->s_res4) [c4 useResidencySet:(id<MTLResidencySet>)s->s_res4];
            for (int i = 0; i < n_more && i < MAXB; i++) {
                if (more_res[i]) {
                    extra_res4[n_extra_res4++] = more_res[i];
                    [c4 useResidencySet:(id<MTLResidencySet>)more_res[i]];
                }
            }
            id<MTL4ComputeCommandEncoder> enc = [c4 computeCommandEncoder];
            [enc setArgumentTable:at];
            e4 = enc; at4 = at;
            p4_ptr = (uint8_t *)s->param4.contents;
            p4_gpu = s->param4.gpuAddress;
            p4_off = 0;
            w_gpu = m->weights.gpuAddress;
            cb4_idx = 0; gpu4_kicked = 0.0; kicked4 = false;
            auto_barrier = true;
        }
    }
    void kick_mtl4(ink_session *s) {
        if (@available(macOS 26.0, *)) {
            if (kicked4) return;
            id<MTL4ComputeCommandEncoder> enc = e4;
            if (enc) { [enc endEncoding]; e4 = nil; }
            id<MTL4CommandBuffer> c0 = m->cb4[0];
            [c0 endCommandBuffer];
            id<MTL4CommandQueue> q4 = m->q4;
            double *gptr = &gpu4_kicked;
            dispatch_semaphore_t sem = m->sem4;
            MTL4CommitOptions *copts = [MTL4CommitOptions new];
            [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                *gptr = fb.GPUEndTime - fb.GPUStartTime;
                dispatch_semaphore_signal(sem);
            }];
            [q4 commit:&c0 count:1 options:copts];
            kicked4 = true;
            cb4_idx = 1;
            id<MTL4CommandBuffer> c1 = m->cb4[1];
            [c1 beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)m->alloc4[1]];
            if (s->s_res4) [c1 useResidencySet:(id<MTLResidencySet>)s->s_res4];
            for (int i = 0; i < n_extra_res4; i++) [c1 useResidencySet:(id<MTLResidencySet>)extra_res4[i]];
            id<MTL4ComputeCommandEncoder> enc1 = [c1 computeCommandEncoder];
            [enc1 setArgumentTable:(id<MTL4ArgumentTable>)at4];
            [enc1 barrierAfterQueueStages:MTLStageDispatch
                             beforeStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
            e4 = enc1;
        }
    }
    bool commit_mtl4(double *gpu_sec, char *err, size_t errlen) {
        if (@available(macOS 26.0, *)) {
            id<MTL4ComputeCommandEncoder> enc = e4;
            if (enc) { [enc endEncoding]; e4 = nil; }
            id<MTL4CommandBuffer> c4 = m->cb4[cb4_idx];
            [c4 endCommandBuffer];
            id<MTL4CommandQueue> q4 = m->q4;
            __block double gsec = 0.0;
            __block NSError *ferr = nil;
            dispatch_semaphore_t sem = m->sem4;
            MTL4CommitOptions *copts = [MTL4CommitOptions new];
            [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                gsec = fb.GPUEndTime - fb.GPUStartTime;
                ferr = fb.error;
                dispatch_semaphore_signal(sem);
            }];
            [q4 commit:&c4 count:1 options:copts];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            if (kicked4) dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            if (ferr) {
                if (err && errlen) snprintf(err, errlen, "GPU error: %s", ferr.localizedDescription.UTF8String ?: "unknown");
                return false;
            }
            if (gpu_sec) *gpu_sec = gsec + gpu4_kicked;
            return true;
        }
        return false;
    }
    void barrier() {
        if (e4) {
            if (@available(macOS 26.0, *))
                [(id<MTL4ComputeCommandEncoder>)e4 barrierAfterEncoderStages:MTLStageDispatch
                                                         beforeEncoderStages:MTLStageDispatch
                                                           visibilityOptions:MTL4VisibilityOptionDevice];
        } else {
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    void use(NSString *k) {
        if (e4) {
            if (@available(macOS 26.0, *)) [(id<MTL4ComputeCommandEncoder>)e4 setComputePipelineState:m->pso[k]];
            return;
        }
        if (prof) {
            if (e) [e endEncoding];
            MTLComputePassDescriptor *d = [MTLComputePassDescriptor computePassDescriptor];
            NSUInteger n = prof->names.size();
            d.sampleBufferAttachments[0].sampleBuffer = prof->samples[n / 2048];
            d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * (n % 2048);
            d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * (n % 2048) + 1;
            e = [cb computeCommandEncoderWithDescriptor:d];
            prof->names.push_back(k);
        }
        [e setComputePipelineState:m->pso[k]];
    }
    void disp(MTLSize grid, MTLSize tg, bool bar = true) {
        if (gate_buf && gate_count < gate_cap) {
            uint32_t *g = gate_ptr + gate_count * 3u;
            g[0] = (uint32_t)grid.width; g[1] = (uint32_t)grid.height; g[2] = (uint32_t)grid.depth;
            size_t off = (size_t)gate_count * 12u;
            gate_count++;
            if (e4) {
                if (@available(macOS 26.0, *))
                    [(id<MTL4ComputeCommandEncoder>)e4 dispatchThreadgroupsWithIndirectBuffer:gate_buf.gpuAddress + off
                                                                        threadsPerThreadgroup:tg];
            } else {
                [e dispatchThreadgroupsWithIndirectBuffer:gate_buf indirectBufferOffset:off threadsPerThreadgroup:tg];
            }
            if (bar && auto_barrier) barrier();
            return;
        }
        if (e4) {
            if (@available(macOS 26.0, *)) [(id<MTL4ComputeCommandEncoder>)e4 dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        } else {
            [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        if (bar && auto_barrier) barrier();
    }
    void grid1(NSUInteger n, NSUInteger tg = 256, bool bar = true) {
        disp(MTLSizeMake((n + tg - 1) / tg, 1, 1), MTLSizeMake(tg, 1, 1), bar);
    }
    void tgs(NSUInteger groups, NSUInteger threads, bool bar = true) {
        disp(MTLSizeMake(groups, 1, 1), MTLSizeMake(threads, 1, 1), bar);
    }
    void tgs2(NSUInteger gx, NSUInteger gy, NSUInteger tx, bool bar = true) {
        disp(MTLSizeMake(gx, gy, 1), MTLSizeMake(tx, 1, 1), bar);
    }
    void tgs3(NSUInteger gx, NSUInteger gy, NSUInteger gz, NSUInteger tx, bool bar = true) {
        disp(MTLSizeMake(gx, gy, gz), MTLSizeMake(tx, 1, 1), bar);
    }
    void tgs_indirect(id<MTLBuffer> ind, size_t byte_off, NSUInteger tx, bool bar = true) {
        if (e4) {
            if (@available(macOS 26.0, *))
                [(id<MTL4ComputeCommandEncoder>)e4 dispatchThreadgroupsWithIndirectBuffer:ind.gpuAddress + byte_off
                                                                    threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
        } else {
            [e dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:byte_off threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
        }
        if (bar && auto_barrier) barrier();
    }
    void buf(id<MTLBuffer> x, size_t byte_off, int idx) {
        if (e4) {
            if (@available(macOS 26.0, *)) [(id<MTL4ArgumentTable>)at4 setAddress:x.gpuAddress + byte_off atIndex:idx];
        } else {
            [e setBuffer:x offset:byte_off atIndex:idx];
        }
    }
    void w(const T &t, int idx) {
        if (t.rbias_layer >= 0 && m->router_bias_buf) {
            buf(m->router_bias_buf, (size_t)t.rbias_layer * 128u * sizeof(float), idx);
            return;
        }
        if (e4) {
            if (@available(macOS 26.0, *)) [(id<MTL4ArgumentTable>)at4 setAddress:w_gpu + t.off() atIndex:idx];
        } else {
            [e setBuffer:m->weights offset:t.off() atIndex:idx];
        }
    }
    void b(id<MTLBuffer> x, int idx, size_t off_floats = 0) { buf(x, off_floats * 4, idx); }
    void bytes(const void *src, size_t len, int idx) {
        if (e4) {
            if (@available(macOS 26.0, *)) {
                memcpy(p4_ptr + p4_off, src, len);
                [(id<MTL4ArgumentTable>)at4 setAddress:p4_gpu + p4_off atIndex:idx];
                p4_off = (p4_off + len + 15u) & ~size_t(15u);
            }
        } else {
            [e setBytes:src length:len atIndex:idx];
        }
    }
    template <class P> void p(const P &v, int idx) { bytes(&v, sizeof v, idx); }

    // Prepare the distinct (input, scales) pairs of a T3 or S2 matmul in one dispatch, replacing each segment's input number
    // by its slot. Slots hold halfs, or floats if wide, and are `slot` bytes apart. Inputs are {buffer, float offset, token stride}.
    struct RotIn { id<MTLBuffer> b; size_t off; uint32_t ts; };
    void rot_prepare(bool wide, const T *const *segs, uint32_t nseg, Seg *out, const RotIn x[3], uint32_t L, id<MTLBuffer> dst, size_t slot) {
        const T *owner[3];
        uint32_t from[3], n = 0;
        for (uint32_t k = 0; k < nseg; k++) {
            const RotIn &in = x[out[k].in];
            uint32_t j = 0;
            while (j < n && !(x[from[j]].b == in.b && x[from[j]].off == in.off && x[from[j]].ts == in.ts && owner[j]->rp_scale == segs[k]->rp_scale)) j++;
            if (j == n) {
                if (n == 3) abort();   // no layer has more than three
                owner[n] = segs[k]; from[n++] = out[k].in;
            }
            out[k].in = j;
            out[k].w_off = segs[k]->rp_off + segs[k]->cols() * sizeof(float);
        }
        const uint32_t cols = (uint32_t)segs[0]->cols();
        struct { uint32_t stride[3], cols, slot; } pp{{}, cols, (uint32_t)(slot / (wide ? 16 : 8))};
        use(wide ? @"t3_prepare_f32" : @"t3_prepare");
        for (uint32_t j = 0; j < 3; j++) {
            const uint32_t i = j < n ? j : 0;
            pp.stride[j] = x[from[i]].ts;
            b(x[from[i]].b, (int)j, x[from[i]].off); buf(m->dense_repack_buf, owner[i]->rp_off, 4 + (int)j);
        }
        buf(dst, 0, 3); p(pp, 7);
        tgs3(cols / 128u, L, n, 32);
    }
    // T3 or S2 matmul for up to 16 tokens. xh holds the prepared inputs: 3 slots of 16 x 3072 halfs.
    // The epilogue (ep 2 or 3) handles at most 8 tokens; hist is nil for plain decoding.
    id<MTLBuffer> xh = nil;
    void rot_mv(const T *const *segs, MvsbParams &pr, const RotIn x[3], id<MTLBuffer> y, size_t yoff, id<MTLBuffer> state, size_t soff,
               id<MTLBuffer> resid, id<MTLBuffer> yout, id<MTLBuffer> hist, size_t hoff) {
        static NSString *const names[2][8] = {
            {@"t3_mv_1", @"t3_mv_2", @"t3_mv_3", @"t3_mv_4", @"t3_mv_5", @"t3_mv_6", @"t3_mv_7", @"t3_mv_8"},
            {@"s2_mv_1", @"s2_mv_2", @"s2_mv_3", @"s2_mv_4", @"s2_mv_5", @"s2_mv_6", @"s2_mv_7", @"s2_mv_8"}};
        uint32_t row = 0;
        for (uint32_t k = 0; k < pr.nseg; k++) { pr.seg[k].row0 = row; row += pr.seg[k].rows; }
        pr.total_rows = row; pr.pad = hist ? 1u : 0u;
        rot_prepare(false, segs, pr.nseg, pr.seg, x, pr.L, xh, 16u * 3072u * 2u);
        const uint32_t L = pr.L;
        for (uint32_t t = 0; t < L; t += 8) {
            pr.L = std::min(L - t, 8u);
            use(names[m->repack_dense_fmt == DENSE_S2][pr.L - 1]);
            buf(m->dense_repack_buf, 0, 0); buf(xh, (size_t)t * pr.cols * 2u, 1);
            b(y, 4, yoff + (size_t)t * pr.yts); b(state ? state : y, 5, soff); b(resid ? resid : y, 6); b(yout ? yout : y, 7);
            p(pr, 8); b(hist ? hist : y, 9, hoff); buf(m->weights, 0, 10);
            tgs((row / (pr.L <= 2 ? 8u : 4u) + 7u) / 8u, 256);
        }
        pr.L = L;
    }

    // Segmented Q8_0 matvec (see mvs_q8_0 / mvs_q8_rp). Inputs x[0..2]; epilogue buffers optional.
    void mvs(std::initializer_list<std::pair<const T *, std::pair<uint32_t, uint32_t>>> segs,   // tensor, (input, out_off)
             id<MTLBuffer> const x[3], const size_t xoff[3], id<MTLBuffer> y, size_t yoff, uint32_t ep = 0,
             const T *conv = nullptr, float scale = 0, id<MTLBuffer> state = nil, size_t soff = 0,
             id<MTLBuffer> resid = nil, id<MTLBuffer> yout = nil) {
        MvsParams pr{};
        uint32_t row = 0;
        bool use_rp = m->has_repack_dense && (ep == 0 || ep == 2 || ep == 3);
        for (auto &sg : segs) {
            const T &t = *sg.first;
            if (t.rp_off == UINT64_MAX || t.rows() % 4 != 0 || t.cols() % 256 != 0) use_rp = false;
        }
        for (auto &sg : segs) {
            const T &t = *sg.first;
            pr.seg[pr.nseg++] = Seg{row, (uint32_t)t.rows(), sg.second.first, sg.second.second, use_rp ? t.rp_off : t.off()};
            row += (uint32_t)t.rows();
            pr.cols = (uint32_t)t.cols();
            pr.row_bytes = t.row_bytes();
        }
        pr.total_rows = row; pr.ep = ep; pr.ep_scale = scale;
        pr.ep_conv_off = conv ? conv->off() : 0;
        if (use_rp && dense_rotated(m->repack_dense_fmt)) {
            MvsbParams bp{};
            const T *ts[8] = {};
            for (auto &sg : segs) ts[bp.nseg++] = sg.first;
            memcpy(bp.seg, pr.seg, sizeof bp.seg);
            bp.cols = pr.cols; bp.ep = ep; bp.ep_conv_off = pr.ep_conv_off; bp.ep_scale = scale; bp.L = 1;
            const RotIn in[3] = {{x[0], xoff[0], 0}, {x[1], xoff[1], 0}, {x[2], xoff[2], 0}};
            rot_mv(ts, bp, in, y, yoff, state, soff, resid, yout, nil, 0);
            return;
        }
        if (use_rp) {
            use(k_mvs_rp(m->repack_dense_fmt));
            buf(m->dense_repack_buf, 0, 0);
            for (int k = 0; k < 3; k++) b(x[k] ? x[k] : y, 1 + k, x[k] ? xoff[k] : 0);
            b(y, 4, yoff);
            b(state ? state : y, 5, soff); b(resid ? resid : y, 6); b(yout ? yout : y, 7);
            p(pr, 8);
            buf(m->weights, 0, 9);
            tgs((row / 4 + 3) / 4, 128);
            return;
        }
        bool r4 = true;
        for (uint32_t k = 0; k < pr.nseg; k++) r4 &= pr.seg[k].rows % 4 == 0;
        use(r4 ? @"mvs_q8_0_r4" : @"mvs_q8_0_r1");
        buf(m->weights, 0, 0);
        for (int k = 0; k < 3; k++) b(x[k] ? x[k] : y, 1 + k, x[k] ? xoff[k] : 0);
        b(y, 4, yoff);
        b(state ? state : y, 5, soff); b(resid ? resid : y, 6); b(yout ? yout : y, 7);
        p(pr, 8);
        tgs((row / (r4 ? 4 : 1) + 3) / 4, 128);
    }
    // Single-token lm_head (Q8_0 or Q6_K) + per-TG argmax -> part. Returns number of per-TG partials.
    uint32_t lm_head_decode(id<MTLBuffer> x, size_t xoff, id<MTLBuffer> logits, id<MTLBuffer> part, uint32_t ep) {
        if (m->lm_head.t->type == GGUF_TYPE_Q6_K) {
            MvsParams pr{};
            pr.nseg = 1;
            pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
            pr.cols = (uint32_t)m->lm_head.cols();
            pr.total_rows = (uint32_t)m->lm_head.rows();
            pr.row_bytes = m->lm_head.row_bytes();
            pr.ep = ep;
            uint32_t nparts = (pr.total_rows / 4 + 3) / 4;
            use(@"lm_head_q6_K");
            buf(m->lm_buf(), 0, 0);
            b(x, 1, xoff); b(logits, 2); b(part, 3); p(pr, 4);
            tgs(nparts, 128);
            return nparts;
        }
        id<MTLBuffer> xo[3] = {x, nil, nil};
        size_t xz[3] = {xoff, 0, 0};
        mvs({{&m->lm_head, {0, 0}}}, xo, xz, logits, 0, ep, nullptr, 0, nil, 0, nil, part);
        return ((uint32_t)m->lm_head.rows() / 4 + 3) / 4;
    }
    // Two-stage 2-bit shortlist lm_head (138 MiB screen + exact Q6_K/Q8_0 on candidates -> out_tok[0]).
    // When m->stream_lm_head is active, stops after lm_q2_plan into Shared scratch + copies hidden row into x_shared.
    void lm_head_shortlist_decode(id<MTLBuffer> x, size_t xoff, id<MTLBuffer> scores, id<MTLBuffer> part,
                                  id<MTLBuffer> scratch, id<MTLBuffer> argmax_tok, id<MTLBuffer> x_shared = nil) {
        constexpr size_t META_OFF = 0u;
        constexpr size_t CAND_OFF = 64u;
        constexpr size_t CPART_OFF = 16384u;
        const uint32_t rows = (uint32_t)m->lm_head.rows();
        const uint32_t cols = (uint32_t)m->lm_head.cols();
        const uint32_t nparts = (rows / 4 + 3) / 4;
        uint32_t sp[2] = {rows, cols};
        use(@"lm_head_q2_screen");
        buf(m->lm_q2_buf, 0, 0); b(x, 1, xoff); b(scores, 2); buf(part, 0, 3); bytes(sp, sizeof sp, 4);
        tgs(nparts, 128);
        use(@"lm_q2_max");
        buf(part, 0, 0); buf(scratch, META_OFF, 1); p(nparts, 2);
        tgs(1, 1024);
        float margin = 12.5f;
        use(@"lm_q2_filter");
        b(scores, 0); buf(scratch, META_OFF, 1); buf(scratch, CAND_OFF, 2); p(margin, 3);
        tgs(256, 256);
        use(@"lm_q2_plan");
        buf(scratch, META_OFF, 0); buf(scratch, CAND_OFF, 1);
        tgs(1, 32);
        if (m->stream_lm_head && x_shared) {
            uint32_t cp[2] = {1u, (uint32_t)H};
            use(@"lm_copy_x");
            b(x, 0, xoff); b(x_shared, 1); bytes(cp, sizeof cp, 2);
            tgs((H + 255u) / 256u, 256);
            return;
        }
        MvsParams pr{};
        pr.nseg = 1;
        pr.seg[0] = Seg{0, rows, 0, 0, m->lm_head.off()};
        pr.cols = cols; pr.total_rows = rows; pr.row_bytes = m->lm_head.row_bytes(); pr.ep = 4u;
        use(m->lm_head.t->type == GGUF_TYPE_Q6_K ? @"lm_head_q6_K_cand" : @"lm_head_q8_0_cand");
        buf(m->lm_buf(), 0, 0); b(x, 1, xoff); buf(scratch, META_OFF, 2); buf(scratch, CAND_OFF, 3);
        buf(scratch, CPART_OFF, 4); p(pr, 5);
        tgs_indirect(scratch, META_OFF + 12u, 128);
        use(@"lm_argmax_cand");
        buf(scratch, CPART_OFF, 0); buf(scratch, META_OFF, 1); b(argmax_tok, 2);
        tgs(1, 1024);
    }
    // Batched two-stage 2-bit shortlist lm_head for L <= 16 greedy verify tokens (reads 138 MiB once).
    // When m->stream_lm_head is active, stops after lm_q2_plan into Shared scratch + copies L hidden rows into x_shared.
    void lm_head_shortlist_batch(id<MTLBuffer> x, uint32_t xts, uint32_t L, id<MTLBuffer> scores, id<MTLBuffer> part,
                                 id<MTLBuffer> scratch, id<MTLBuffer> argmax_tok, id<MTLBuffer> x_shared = nil) {
        static const bool no_q2_tc = getenv("INK_NO_Q2_TC") != nullptr;
        const uint32_t rows = (uint32_t)m->lm_head.rows();
        const uint32_t cols = (uint32_t)m->lm_head.cols();
        const bool use_tc = !no_q2_tc && (L >= 4);
        uint32_t sp[4] = {rows, cols, L, xts};
        uint32_t nparts;
        if (use_tc) {
            nparts = (rows + 63u) / 64u;
            use(L <= 8 ? @"lm_head_q2_tc_b_8" : @"lm_head_q2_tc_b_16");
        } else {
            const uint32_t tg_rows = L <= 4 ? 16u : 8u;
            nparts = ((rows + 15u) / 16u * 16u) / tg_rows;
            use(L <= 4 ? @"lm_head_q2_screen_b_4" : L <= 8 ? @"lm_head_q2_screen_b_8" : @"lm_head_q2_screen_b_16");
        }
        buf(m->lm_q2_buf, 0, 0); b(x, 1); b(scores, 2); buf(part, 0, 3); bytes(sp, sizeof sp, 4);
        tgs(nparts, 128);
        // Run per-token max/filter/plan/exact-cand/argmax across L tokens concurrently per stage on MTL4.
        const bool old_bar = auto_barrier;
        auto_barrier = false;
        for (uint32_t t = 0; t < L; t++) {
            size_t soff = (size_t)t * 32768u;
            use(@"lm_q2_max");
            buf(part, (size_t)t * nparts * 8u, 0); buf(scratch, soff, 1); p(nparts, 2);
            tgs(1, 1024, false);
        }
        if (old_bar) barrier();
        float margin = 12.5f;
        for (uint32_t t = 0; t < L; t++) {
            size_t soff = (size_t)t * 32768u;
            use(@"lm_q2_filter");
            b(scores, 0, (size_t)t * INK_VOCAB); buf(scratch, soff, 1); buf(scratch, soff + 64u, 2); p(margin, 3);
            tgs(256, 256, false);
        }
        if (old_bar) barrier();
        for (uint32_t t = 0; t < L; t++) {
            size_t soff = (size_t)t * 32768u;
            use(@"lm_q2_plan");
            buf(scratch, soff, 0); buf(scratch, soff + 64u, 1);
            tgs(1, 32, false);
        }
        if (m->stream_lm_head && x_shared) {
            uint32_t cp[2] = {L, xts};
            use(@"lm_copy_x");
            b(x, 0); b(x_shared, 1); bytes(cp, sizeof cp, 2);
            tgs((L * H + 255u) / 256u, 256, false);
            auto_barrier = old_bar;
            if (old_bar) barrier();
            return;
        }
        if (old_bar) barrier();
        MvsParams pr{};
        pr.nseg = 1; pr.seg[0] = Seg{0, rows, 0, 0, m->lm_head.off()};
        pr.cols = cols; pr.total_rows = rows; pr.row_bytes = m->lm_head.row_bytes(); pr.ep = 4u;
        NSString *ck = m->lm_head.t->type == GGUF_TYPE_Q6_K ? @"lm_head_q6_K_cand" : @"lm_head_q8_0_cand";
        for (uint32_t t = 0; t < L; t++) {
            size_t soff = (size_t)t * 32768u;
            use(ck);
            buf(m->lm_buf(), 0, 0); b(x, 1, (size_t)t * xts); buf(scratch, soff, 2); buf(scratch, soff + 64u, 3);
            buf(scratch, soff + 16384u, 4); p(pr, 5);
            tgs_indirect(scratch, soff + 12u, 128, false);
        }
        if (old_bar) barrier();
        for (uint32_t t = 0; t < L; t++) {
            size_t soff = (size_t)t * 32768u;
            use(@"lm_argmax_cand");
            buf(scratch, soff + 16384u, 0); buf(scratch, soff, 1); b(argmax_tok, 2, t);
            tgs(1, 1024, false);
        }
        auto_barrier = old_bar;
        if (old_bar) barrier();
    }
    id<MTLBuffer> rinv = nil;
    void mixk(id<MTLBuffer> slots, const std::vector<int> &idx, id<MTLBuffer> partial, const T *query, uint32_t nq,
              id<MTLBuffer> out, bool raw, int write_slot, std::initializer_list<const T *> norms, uint32_t rinv_base = 15, bool bar = true) {
        MixkParams pr{(uint32_t)idx.size(), nq, raw ? 1u : 0u, write_slot, norms.size() ? 1u : 0u, {0}, {0}, rinv_base, 0};
        for (size_t k = 0; k < idx.size(); k++) pr.idx[k] = (uint32_t)idx[k];
        int k = 0;
        for (const T *n : norms) pr.norm_off[k++] = n->off();
        use(@"mixk");
        b(slots, 0); b(partial, 1);
        if (query) w(*query, 2); else b(partial, 2);
        b(out, 3); p(pr, 4);
        buf(m->weights, 0, 5);
        b(rinv, 6);
        tgs(nq, 576, bar);
    }
    void norm_rows(id<MTLBuffer> x, std::initializer_list<std::pair<uint32_t, const T *>> rows) {
        NormsParams pr{};
        int k = 0;
        for (auto &r : rows) { pr.row[k] = r.first; pr.norm_off[k] = r.second->off(); k++; }
        use(@"norm_rows");
        b(x, 0); buf(m->weights, 0, 1); p(pr, 2);
        tgs(k, 576);
    }
    void ctrl(const Layer &l, std::initializer_list<int> which, id<MTLBuffer> X, std::initializer_list<uint32_t> xrows,
              id<MTLBuffer> M, std::initializer_list<uint32_t> mrows, id<MTLBuffer> out, std::initializer_list<uint32_t> orows,
              id<MTLBuffer> low, std::initializer_list<uint32_t> xinv, std::initializer_list<uint32_t> minv,
              std::initializer_list<const T *> norms) {
        CtrlParams pr{};
        for (int c : which) {
            pr.down_off[pr.nslot] = l.ctrl_down[c].off();
            pr.gain_off[pr.nslot] = l.ctrl_gain[c].off();
            pr.forget_off[pr.nslot] = l.ctrl_forget[c].off();
            pr.nslot++;
        }
        int k = 0; for (uint32_t r : xrows) pr.xrow[k++] = r;
        k = 0; for (uint32_t r : mrows) pr.mrow[k++] = r;
        k = 0; for (uint32_t r : orows) pr.orow[k++] = r;
        k = 0; for (uint32_t r : xinv) pr.xinv[k++] = r;
        k = 0; for (uint32_t r : minv) pr.minv[k++] = r;
        k = 0; for (const T *nw : norms) pr.norm_off[k++] = nw->off();
        use(@"ctrl_down");
        buf(m->weights, 0, 0); b(X, 1); b(M, 2); b(low, 3); p(pr, 4); b(rinv, 5);
        tgs(pr.nslot * 64, 32);
        use(@"ctrl_up");
        buf(m->weights, 0, 0); b(X, 1); b(M, 2); b(low, 3); b(out, 4); p(pr, 5);
        tgs2((H + 63) / 64, pr.nslot, 128);
        NormsParams np{};
        for (uint32_t j = 0; j < pr.nslot; j++) { np.row[j] = pr.orow[j]; np.norm_off[j] = pr.norm_off[j]; }
        use(@"norm_rows");
        b(out, 0); buf(m->weights, 0, 1); p(np, 2);
        tgs(pr.nslot, 576);
    }
    void lora_attn_in(const ink_lora *lo, float scale, int layer, bool global,
                      id<MTLBuffer> const x[3], const size_t xoff[3], const uint32_t xts[3],
                      id<MTLBuffer> y, size_t yoff, uint32_t yts, id<MTLBuffer> mid, uint32_t L) {
        if (!lo || scale == 0.f) return;
        const LoraLayer &ll = lo->L[layer];
        if (!ll.has_attn_in) return;
        static const uint32_t kIn[8]  = {0, 1, 2, 0, 0, 0, 1, 2};
        static const uint32_t kOut[8] = {P_Q, P_K, P_V, P_REL, P_GATE, P_SINK, P_DK, P_DV};
        const int ncand = global ? 8 : 6;
        LoraAParams ap{}; LoraBParams bp{};
        ap.cols = H; ap.nst = (H + 255u) / 256u; ap.L = L; ap.mts = 512u;
        for (int k = 0; k < 3; k++) ap.xts[k] = xts[k];
        bp.L = L; bp.mts = 512u; bp.yts = yts; bp.scale = scale; bp.add_mode = 1u;
        uint32_t r_disp = 0, mid_cur = 0, t32_cur = 0;
        for (int p = 0; p < ncand; p++) {
            const LoraDenseEntry &de = ll.d[p];
            if (!de.rank) continue;
            ap.seg[ap.nseg++] = LoraASeg{r_disp, de.r_pad4, kIn[p], mid_cur, de.a_off};
            const uint32_t nt = (de.rows + 31u) / 32u;
            bp.seg[bp.nseg++] = LoraBSeg{t32_cur, nt, de.rows, mid_cur, de.r_blks, kOut[p], de.b_off};
            r_disp += de.r_pad4;
            mid_cur += de.r_blks * 32u;
            t32_cur += nt;
        }
        if (!ap.nseg) return;
        ap.total_r = r_disp; bp.total_t32 = t32_cur;
        use(@"lora_a_q8_seg");
        buf(lo->buf, 0, 0);
        for (int k = 0; k < 3; k++) b(x[k] ? x[k] : y, 1 + k, x[k] ? xoff[k] : 0);
        b(mid, 4); p(ap, 5);
        tgs2((ap.total_r + 15u) / 16u, (L + 3u) / 4u, 128);
        use(@"lora_b_q8_seg");
        buf(lo->buf, 0, 0); b(mid, 1); b(y, 2, yoff); p(bp, 3);
        tgs2((bp.total_t32 + 3u) / 4u, (L + 7u) / 8u, 128);
    }
    void lora_out(const ink_lora *lo, float scale, int layer,
                  id<MTLBuffer> x, size_t xoff, uint32_t xts,
                  id<MTLBuffer> y, size_t yoff, uint32_t yts, id<MTLBuffer> mid, uint32_t L) {
        if (!lo || scale == 0.f) return;
        const LoraDenseEntry &de = lo->L[layer].d[LP_OUT];
        if (!de.rank) return;
        LoraAParams ap{}; LoraBParams bp{};
        ap.nseg = 1; ap.cols = de.cols; ap.nst = (de.cols + 255u) / 256u;
        ap.total_r = de.r_pad4; ap.L = L; ap.xts[0] = xts; ap.mts = 512u;
        ap.seg[0] = LoraASeg{0, de.r_pad4, 0, 0, de.a_off};
        const uint32_t nt = (de.rows + 31u) / 32u;
        bp.nseg = 1; bp.total_t32 = nt; bp.L = L; bp.mts = 512u; bp.yts = yts; bp.scale = scale; bp.add_mode = 1u;
        bp.seg[0] = LoraBSeg{0, nt, de.rows, 0, de.r_blks, 0, de.b_off};
        use(@"lora_a_q8_seg");
        buf(lo->buf, 0, 0); b(x, 1, xoff); b(x, 2, xoff); b(x, 3, xoff); b(mid, 4); p(ap, 5);
        tgs2((ap.total_r + 15u) / 16u, (L + 3u) / 4u, 128);
        use(@"lora_b_q8_seg");
        buf(lo->buf, 0, 0); b(mid, 1); b(y, 2, yoff); p(bp, 3);
        tgs2((bp.total_t32 + 3u) / 4u, (L + 7u) / 8u, 128);
    }
    void lora_moe_gu(const ink_lora *lo, float scale, int layer,
                     id<MTLBuffer> x, size_t xoff, uint32_t xts,
                     id<MTLBuffer> mid, id<MTLBuffer> lora_gu, size_t gu_off,
                     id<MTLBuffer> logits, const T &bias, id<MTLBuffer> ids, size_t ids_off,
                     bool use_ids, uint32_t L, bool zero_if_none = false) {
        const bool active = lo && scale != 0.f && (lo->L[layer].gate.rank || lo->L[layer].up.rank);
        if (!active && !zero_if_none) return;
        LoraMoeParams mp{};
        mp.cols = H; mp.nst = (H + 255u) / 256u; mp.rows = FF; mp.L = L; mp.xts = xts;
        mp.use_ids = use_ids ? 1u : 0u; mp.scale = scale;
        id<MTLBuffer> wbuf = active ? lo->buf : lora_gu;
        if (active) {
            const LoraLayer &ll = lo->L[layer];
            mp.r_g = ll.gate.r_pad4; mp.r_u = ll.up.r_pad4;
            mp.r_g_blks = ll.gate.r_blks; mp.r_u_blks = ll.up.r_blks;
            mp.a_g_stride = ll.gate.a_stride; mp.a_u_stride = ll.up.a_stride;
            mp.b_g_stride = ll.gate.b_stride; mp.b_u_stride = ll.up.b_stride;
            mp.a_g_off = ll.gate.a_off; mp.a_u_off = ll.up.a_off;
            mp.b_g_off = ll.gate.b_off; mp.b_u_off = ll.up.b_off;
            uint32_t tgs_a = (mp.r_g + mp.r_u + 15u) / 16u;
            use(@"lora_moe_gu_a_q8");
            buf(wbuf, 0, 0); b(x, 1, xoff); b(mid, 2);
            b(logits ? logits : mid, 3); w(bias, 4); b(ids ? ids : mid, 5, ids_off); p(mp, 6);
            tgs2(8u * tgs_a, L, 128);
        }
        uint32_t n_t32_one = (FF + 31u) / 32u;
        uint32_t tgs_b = (2u * n_t32_one + 3u) / 4u;
        use(@"lora_moe_gu_b_q8");
        buf(wbuf, 0, 0); b(mid, 1); b(lora_gu, 2, gu_off);
        b(logits ? logits : mid, 3); w(bias, 4); b(ids ? ids : mid, 5, ids_off); p(mp, 6);
        tgs2(8u * tgs_b, L, 128);
    }
    void lora_moe_dn_dec(const ink_lora *lo, float scale, int layer,
                         id<MTLBuffer> act, id<MTLBuffer> mid, id<MTLBuffer> hout,
                         id<MTLBuffer> state, size_t soff, id<MTLBuffer> logits, const T &bias,
                         uint64_t conv_off, float conv_scale) {
        if (!lo || scale == 0.f) return;
        const LoraMoeEntry &dn = lo->L[layer].down;
        if (!dn.rank) return;
        LoraMoeParams mp{};
        mp.cols = FF; mp.nst = (FF + 255u) / 256u; mp.r_g = dn.r_pad4; mp.r_g_blks = dn.r_blks;
        mp.rows = H; mp.L = 1; mp.scale = scale;
        mp.a_g_stride = dn.a_stride; mp.b_g_stride = dn.b_stride;
        mp.a_g_off = dn.a_off; mp.b_g_off = dn.b_off;
        mp.conv_off = conv_off; mp.conv_scale = conv_scale;
        uint32_t tgs_a = (mp.r_g + 15u) / 16u;
        use(@"lora_moe_dn_a_q8");
        buf(lo->buf, 0, 0); b(act, 1); b(mid, 2); b(logits, 3); w(bias, 4); b(mid, 5); p(mp, 6);
        tgs2(8u * tgs_a, 1u, 128);
        uint32_t n_t32 = (H + 31u) / 32u;
        use(@"lora_moe_dn_b_dec_q8");
        buf(lo->buf, 0, 0); b(mid, 1); b(hout, 2); b(state, 3, soff); b(logits, 4); w(bias, 5);
        buf(m->weights, 0, 6); p(mp, 7);
        tgs((n_t32 + 3u) / 4u, 128);
    }
    void lora_moe_dn_b(const ink_lora *lo, float scale, int layer,
                       id<MTLBuffer> act, size_t act_off, id<MTLBuffer> mid,
                       id<MTLBuffer> z, size_t z_off, id<MTLBuffer> ids, size_t ids_off,
                       const T &bias, uint32_t L) {
        if (!lo || scale == 0.f) return;
        const LoraMoeEntry &dn = lo->L[layer].down;
        if (!dn.rank) return;
        LoraMoeParams mp{};
        mp.cols = FF; mp.nst = (FF + 255u) / 256u; mp.r_g = dn.r_pad4; mp.r_g_blks = dn.r_blks;
        mp.rows = H; mp.L = L; mp.use_ids = 1u; mp.scale = scale;
        mp.a_g_stride = dn.a_stride; mp.b_g_stride = dn.b_stride;
        mp.a_g_off = dn.a_off; mp.b_g_off = dn.b_off;
        uint32_t tgs_a = (mp.r_g + 15u) / 16u;
        use(@"lora_moe_dn_a_q8");
        buf(lo->buf, 0, 0); b(act, 1, act_off); b(mid, 2); b(mid, 3); w(bias, 4); b(ids, 5, ids_off); p(mp, 6);
        tgs2(8u * tgs_a, L, 128);
        uint32_t n_t32 = (H + 31u) / 32u;
        uint32_t tgs_b = (n_t32 + 3u) / 4u;
        use(@"lora_moe_dn_b_q8");
        buf(lo->buf, 0, 0); b(mid, 1); b(z, 2, z_off); b(ids, 3, ids_off); p(mp, 4);
        tgs2(8u * tgs_b, L, 128);
    }
};

}  // namespace

static bool ensure_profiler(ink_session *s, char *err, size_t errlen) {
    if (s->samples) return true;
    id<MTLCounterSet> ts = nil;
    for (id<MTLCounterSet> c in s->m->dev.counterSets) if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = c;
    MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = ts; d.storageMode = MTLStorageModeShared; d.sampleCount = 4096;
    NSError *e = nil;
    s->samples = [NSMutableArray new];
    for (int k = 0; k < 4; k++) {
        id<MTLCounterSampleBuffer> sb = [s->m->dev newCounterSampleBufferWithDescriptor:d error:&e];
        if (!sb) { snprintf(err, errlen, "no GPU timestamp counters: %s", e.localizedDescription.UTF8String); return false; }
        [s->samples addObject:sb];
    }
    s->prof_time = [NSMutableDictionary new]; s->prof_count = [NSMutableDictionary new];
    return true;
}

static void record_profile(ink_session *s, const Profiler &prof, double cb_sec = -1.0) {
    if (prof.names.empty()) return;
    double use_sec = cb_sec >= 0.0 ? cb_sec : s->gpu_seconds;
    double ticks = 0;
    std::vector<double> dt(prof.names.size());
    for (size_t base = 0; base < prof.names.size(); base += 2048) {
        size_t cnt = std::min((size_t)2048, prof.names.size() - base);
        NSData *d = [s->samples[base / 2048] resolveCounterRange:NSMakeRange(0, 2 * cnt)];
        const MTLCounterResultTimestamp *t = (const MTLCounterResultTimestamp *)d.bytes;
        for (size_t k = 0; k < cnt; k++) { dt[base + k] = (double)(t[2 * k + 1].timestamp - t[2 * k].timestamp); ticks += dt[base + k]; }
    }
    for (size_t k = 0; k < prof.names.size(); k++) {
        NSString *n = prof.names[k];
        double sec = ticks > 0 ? dt[k] / ticks * use_sec : 0;
        s->prof_time[n] = @(s->prof_time[n].doubleValue + sec);
        s->prof_count[n] = @(s->prof_count[n].integerValue + 1);
    }
    s->prof_total += use_sec;
}

static void dspark_tap(Enc &E, ink_session *s, id<MTLBuffer> x, uint32_t ts, uint32_t j, uint32_t L, size_t x_off = 0, id<MTLBuffer> feat_override = nil, uint32_t row = 0);
static void dspark_inject(Enc &E, ink_session *s, uint32_t L, uint32_t pos, const uint32_t *path = nullptr, id<MTLBuffer> feat_override = nil);

static void flush_pending_dspark(Enc &E, ink_session *s) {
    if (!s->pending_d_inject) return;
    if (s->dr && s->pending_d_keep > 0) {
        dspark_inject(E, s, s->pending_d_keep, s->pending_d_pos, s->pending_d_path);
    }
    s->pending_d_inject = false;
}

static void flush_pending_conv(Enc &E, ink_session *s) {
    const uint32_t nv = (uint32_t)s->m->schedule.size();
    if (s->needs_conv_zero) {
        uint32_t total_f4 = nv * (uint32_t)(CONV_VISIT_FLOATS / 4);
        E.use(@"conv_zero");
        E.b(s->conv_buf, 0); E.p(total_f4, 1);
        E.grid1(total_f4, 256);
        s->needs_conv_zero = false;
        s->pending_rb_keep = 0;
        s->pending_kv_compact = false;
        s->pending_d_inject = false;
    } else {
        if (s->pending_rb_keep > 0) {
            ConvRbParams pr{nv, (uint32_t)s->pending_rb_L, (uint32_t)CONV_VISIT_FLOATS, (uint32_t)HIST_VISIT_FLOATS,
                            {s->pending_rb_hidx[0], s->pending_rb_hidx[1], s->pending_rb_hidx[2]}, 0};
            E.use(@"conv_rollback");
            E.b(s->conv_buf, 0); E.b(s->hist_buf, 1); E.p(pr, 2);
            E.tgs(nv, 256);
            s->pending_rb_keep = 0;
        }
        if (s->pending_kv_compact) {
            uint32_t head_u2 = (uint32_t)(kv_head_bytes(s->kv_fmt) / 8);
            E.use(@"kv_compact_visit");
            for (size_t vi = 0; vi < s->m->schedule.size(); vi++) {
                const bool global = is_global(s->m->schedule[vi].layer);
                KvCompParams kp{s->pending_kv_pos, global ? 0u : (uint32_t)RING,
                                global ? s->kv_cap : (uint32_t)RING, s->pending_kv_keep, head_u2, 0u, {0}};
                for (uint32_t k = 0; k < s->pending_kv_keep; k++) kp.path[k] = s->pending_kv_path[k];
                E.b(s->K[vi], 0); E.b(s->V[vi], 1); E.p(kp, 2);
                E.tgs(8, 64, vi + 1 == s->m->schedule.size());
            }
            s->pending_kv_compact = false;
        }
        flush_pending_dspark(E, s);
    }
}

// Lazy-build compact 2-bit/blk32 lm_head shortlist screen (138 MiB vs 380 MiB Q6_K, ~80 ms parallel).
struct Q2LmStep4Host { __fp16 d[4][8]; uint16_t q[4][32]; };
static_assert(sizeof(Q2LmStep4Host) == 320, "Q2LmStep4Host size");
struct Q6KBlockHost { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; __fp16 d; };
static_assert(sizeof(Q6KBlockHost) == 210, "Q6KBlockHost size");

static void quantize_lm_q2_rows(Q2LmStep4Host *dst, const uint8_t *wbase, size_t row0, size_t nrows,
                                size_t cols, size_t rb, bool is_q6, float *scale = nullptr) {
    const size_t ng4 = nrows / 4, nsb = cols / 256;
    dispatch_apply(ng4, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t g4) {
        Q2LmStep4Host *out = dst + g4 * nsb;
        double full[4] = {0}, kept[4] = {0};
        for (size_t sb = 0; sb < nsb; sb++) {
            Q2LmStep4Host &tile = out[sb];
            for (int r = 0; r < 4; r++) {
                size_t lrow = g4 * 4 + (size_t)r;
                size_t grow = row0 + lrow;
                if (grow >= (size_t)VOCAB_REAL) {
                    for (int ib = 0; ib < 8; ib++) tile.d[r][ib] = (__fp16)0.f;
                    for (int l = 0; l < 32; l++) tile.q[r][l] = 0;
                    continue;
                }
                float w[256];
                if (is_q6) {
                    const Q6KBlockHost &bk = ((const Q6KBlockHost *)(wbase + lrow * rb))[sb];
                    float d6 = (float)bk.d;
                    for (int n = 0; n < 2; n++) {
                        const uint8_t *qln = bk.ql + 64 * n, *qhn = bk.qh + 32 * n;
                        const int8_t *scn = bk.scales + 8 * n;
                        float *yn = w + 128 * n;
                        for (int l = 0; l < 32; l++) {
                            int is = l >> 4;
                            int q1 = (int)((qln[l +  0] & 0xF) | (((qhn[l] >> 0) & 3) << 4)) - 32;
                            int q2 = (int)((qln[l + 32] & 0xF) | (((qhn[l] >> 2) & 3) << 4)) - 32;
                            int q3 = (int)((qln[l +  0] >>  4) | (((qhn[l] >> 4) & 3) << 4)) - 32;
                            int q4 = (int)((qln[l + 32] >>  4) | (((qhn[l] >> 6) & 3) << 4)) - 32;
                            yn[l +  0] = d6 * scn[is + 0] * q1;
                            yn[l + 32] = d6 * scn[is + 2] * q2;
                            yn[l + 64] = d6 * scn[is + 4] * q3;
                            yn[l + 96] = d6 * scn[is + 6] * q4;
                        }
                    }
                } else {
                    const uint8_t *rp = wbase + lrow * rb + sb * 8 * 34;
                    for (int ib = 0; ib < 8; ib++) {
                        __fp16 dh; memcpy(&dh, rp + ib * 34, 2);
                        float d8 = (float)dh;
                        const int8_t *qs = (const int8_t *)(rp + ib * 34 + 2);
                        for (int j = 0; j < 32; j++) w[ib * 32 + j] = d8 * (float)qs[j];
                    }
                }
                for (int ib = 0; ib < 8; ib++) {
                    const float *wb = w + ib * 32;
                    float am = 0.f;
                    for (int j = 0; j < 32; j++) { float a = fabsf(wb[j]); if (a > am) am = a; }
                    float d2 = am / 3.f, id2 = d2 > 0.f ? 1.f / d2 : 0.f;
                    uint8_t codes[32];
                    float num = 0.f, den = 0.f;
                    for (int j = 0; j < 32; j++) {
                        float q = wb[j] * id2;
                        uint8_t c = q < -2.f ? 0u : q < 0.f ? 1u : q < 2.f ? 2u : 3u;
                        codes[j] = c;
                        float lv = (float)((int)c * 2 - 3);
                        num += wb[j] * lv;
                        den += lv * lv;
                        full[r] += wb[j] * wb[j];
                    }
                    if (den > 0.f) kept[r] += num * num / den;
                    tile.d[r][ib] = (__fp16)(den > 0.f ? num / den : 0.f);
                    for (int p = 0; p < 4; p++) {
                        uint16_t pk = 0;
                        for (int k = 0; k < 8; k++) pk |= (uint16_t)(codes[p * 8 + k] << (2 * k));
                        tile.q[r][ib * 4 + p] = pk;
                    }
                }
            }
        }
        if (scale) for (int r = 0; r < 4; r++) scale[row0 + g4 * 4 + (size_t)r] = kept[r] > 0 ? (float)(full[r] / kept[r]) : 1.f;
    });
}

static void build_lm_q2_from_fd(ink_model *m, int fd, uint64_t file_off) {
    const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
    const bool is_q8 = m->lm_head.t->type == GGUF_TYPE_Q8_0;
    if (m->lm_q2_buf || fd < 0 || (!is_q6 && !is_q8)) return;
    if (getenv("INK_NO_LM_SHORTLIST")) return;
    const size_t rows = (size_t)m->lm_head.rows(), cols = (size_t)m->lm_head.cols();
    if (rows % 4 != 0 || cols % 256 != 0) return;
    const size_t ng4 = rows / 4, nsb = cols / 256;
    const size_t nbytes = ng4 * nsb * sizeof(Q2LmStep4Host);
    id<MTLBuffer> b = [m->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    if (!b) return;
    Q2LmStep4Host *dst = (Q2LmStep4Host *)b.contents;
    const size_t rb = m->lm_head.row_bytes();
    constexpr size_t CHUNK_ROWS = 16384; // multiple of 4 (~30 MiB transient heap, zero page-cache bloat via F_NOCACHE)
    std::vector<uint8_t> tmp(CHUNK_ROWS * rb);
    std::vector<float> scale(rows, 1.f);
    for (size_t r0 = 0; r0 < rows; r0 += CHUNK_ROWS) {
        const size_t nr = std::min(CHUNK_ROWS, rows - r0);
        if (!pread_all(fd, tmp.data(), nr * rb, file_off + (uint64_t)r0 * rb)) return;
        quantize_lm_q2_rows(dst + (r0 / 4) * nsb, tmp.data(), r0, nr, cols, rb, is_q6, scale.data());
    }
    m->lm_q2_scale = std::move(scale);
    m->lm_q2_buf = b;
    if (@available(macOS 26.0, *)) {
        if (m->m_res4) {
            id<MTLResidencySet> rs = m->m_res4;
            [rs addAllocation:b];
            [rs commit];
        }
    }
}

static id<MTLBuffer> build_resident_shortlist(ink_model *m) {
    const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
    const bool is_q8 = m->lm_head.t->type == GGUF_TYPE_Q8_0;
    if (!is_q6 && !is_q8) return nil;
    if (getenv("INK_NO_LM_SHORTLIST")) return nil;
    const size_t rows = (size_t)m->lm_head.rows(), cols = (size_t)m->lm_head.cols();
    if (rows % 4 != 0 || cols % 256 != 0) return nil;
    const size_t ng4 = rows / 4, nsb = cols / 256;
    const size_t nbytes = ng4 * nsb * sizeof(Q2LmStep4Host);
    id<MTLBuffer> b = [m->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    if (!b) return nil;
    quantize_lm_q2_rows((Q2LmStep4Host *)b.contents, (const uint8_t *)m->lm_buf().contents + m->lm_head.off(),
                        0, rows, cols, m->lm_head.row_bytes(), is_q6);
    return b;
}

void ink_model_prepare_server(ink_model *m, int draft) {
    if (!m || !neo_hybrid_model(m) || !m->repack_base || m->read_ahead || getenv("INK_NO_READ_AHEAD")) return;
    // Fault in clean sidecar pages concurrently with drafter and cache setup.
    // Requests can run immediately. Only model teardown waits for these reads.
    m->read_ahead = dispatch_group_create();
    auto queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_group_async(m->read_ahead, queue, ^{
        const size_t page = getpagesize(), chunk = 4u << 20;
        const size_t len = m->repack_size;
        auto base = (const volatile uint8_t *)m->repack_base;
        dispatch_apply((len + chunk - 1) / chunk, queue, ^(size_t i) {
            for (size_t j = i * chunk; j < std::min(len, (i + 1) * chunk); j += page) (void)base[j];
        });
    });
    if (draft && m->lm_head_mmap && !getenv("INK_NO_DSPARK_SHORTLIST")) {
        // Keep the result private until the inference thread needs the first
        // shortlist. Only that thread updates the live Metal residency set.
        m->shortlist_build = dispatch_group_create();
        dispatch_group_async(m->shortlist_build, queue, ^{
            @autoreleasepool { m->pending_shortlist = build_resident_shortlist(m); }
        });
    }
}

static void ensure_lm_q2(ink_model *m) {
    if (m->stream_lm_head) {
        if (!m->lm_q2_buf) build_lm_q2_from_fd(m, m->lm_nocache_fd >= 0 ? m->lm_nocache_fd : m->embd_fd, m->lm_head_file_off);
        return;
    }
    if (m->lm_q2_buf) return;
    if (m->shortlist_build) {
        dispatch_group_wait(m->shortlist_build, DISPATCH_TIME_FOREVER);
        m->shortlist_build = nullptr;
    }
    id<MTLBuffer> b = m->pending_shortlist ?: build_resident_shortlist(m);
    m->pending_shortlist = nil;
    if (!b) return;
    m->lm_q2_buf = b;
    if (@available(macOS 26.0, *)) {
        if (m->m_res4) {
            id<MTLResidencySet> rs = m->m_res4;
            [rs addAllocation:b];
            [rs commit];
        }
    }
}

// Exact Q6_K / Q8_0 row dot product on CPU for streamed lm_head shortlist candidates (~10-80 rows/tok).
static inline float dot_lm_row_cpu(const uint8_t *row_buf, const float *x, size_t cols, bool is_q6) {
    if (is_q6) {
        float acc = 0.f;
        const size_t nsb = cols / 256;
        const Q6KBlockHost *bks = (const Q6KBlockHost *)row_buf;
        for (size_t sb = 0; sb < nsb; sb++) {
            const Q6KBlockHost &bk = bks[sb];
            const float d = (float)bk.d;
            const float *xb = x + sb * 256;
            for (int n = 0; n < 2; n++) {
                const uint8_t *qln = bk.ql + 64 * n, *qhn = bk.qh + 32 * n;
                const int8_t *scn = bk.scales + 8 * n;
                const float *xn = xb + 128 * n;
                for (int l = 0; l < 32; l++) {
                    const int is = l >> 4;
                    const int q1 = (int)((qln[l +  0] & 0xF) | (((qhn[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int)((qln[l + 32] & 0xF) | (((qhn[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int)((qln[l +  0] >>  4) | (((qhn[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int)((qln[l + 32] >>  4) | (((qhn[l] >> 6) & 3) << 4)) - 32;
                    acc += (d * (float)scn[is + 0] * (float)q1) * xn[l +  0]
                         + (d * (float)scn[is + 2] * (float)q2) * xn[l + 32]
                         + (d * (float)scn[is + 4] * (float)q3) * xn[l + 64]
                         + (d * (float)scn[is + 6] * (float)q4) * xn[l + 96];
                }
            }
        }
        return acc;
    } else {
        float acc = 0.f;
        const size_t nb = cols / 32;
        for (size_t ib = 0; ib < nb; ib++) {
            const uint8_t *bp = row_buf + ib * 34;
            __fp16 dh; memcpy(&dh, bp, 2);
            const int8_t *qs = (const int8_t *)(bp + 2);
            const float *xb = x + ib * 32;
            float s = 0.f;
            for (int j = 0; j < 32; j++) s += (float)qs[j] * xb[j];
            acc += (float)dh * s;
        }
        return acc;
    }
}

static bool finish_streamed_lm_argmax(ink_session *s, uint32_t L) {
    ink_model *m = s->m;
    const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
    const size_t cols = (size_t)m->lm_head.cols();
    const size_t rb = (size_t)m->lm_head_row_bytes;
    const uint8_t *cand_base = (const uint8_t *)s->lm_cand_buf.contents;
    const float *x_all = (const float *)s->lm_x_shared.contents;
    int32_t *out_tok = (int32_t *)s->argmax_tok.contents;

    std::vector<uint32_t> uniq;
    uniq.reserve(L * 64u);
    for (uint32_t t = 0; t < L; t++) {
        const uint8_t *base = cand_base + (size_t)t * 32768u;
        const uint32_t *meta = (const uint32_t *)base;
        const uint32_t *cids = (const uint32_t *)(base + 64u);
        uint32_t c0 = meta[2], c1 = meta[6], c2 = meta[7];
        uint32_t tot = c0 + c1 + c2;
        for (uint32_t ci = 0; ci < tot; ci++) {
            uint32_t row = ci < c0 ? cids[ci] : ci < c0 + c1 ? cids[512u + (ci - c0)] : cids[1536u + (ci - c0 - c1)];
            uniq.push_back(row);
        }
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    const size_t nu = uniq.size();
    s->lm_row_scratch.resize(nu * rb);
    uint8_t *rbuf = s->lm_row_scratch.data();
    if (nu >= 24) {
        std::atomic<bool> io_err{false};
        std::atomic<bool> *io_err_p = &io_err;
        const uint32_t *up = uniq.data();
        const int efd = m->embd_fd;
        const uint64_t lm_off = m->lm_head_file_off;
        dispatch_apply(nu, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            if (!pread_all(efd, rbuf + i * rb, rb, lm_off + (uint64_t)up[i] * rb))
                io_err_p->store(true, std::memory_order_relaxed);
        });
        if (io_err.load(std::memory_order_relaxed)) return false;
    } else {
        for (size_t i = 0; i < nu; i++) {
            if (!pread_all(m->embd_fd, rbuf + i * rb, rb, m->lm_head_file_off + (uint64_t)uniq[i] * rb)) return false;
        }
    }
    auto eval_tok = [&](uint32_t t) {
        const uint8_t *base = cand_base + (size_t)t * 32768u;
        const uint32_t *meta = (const uint32_t *)base;
        const uint32_t *cids = (const uint32_t *)(base + 64u);
        const uint32_t c0 = meta[2], c1 = meta[6], c2 = meta[7];
        const uint32_t tot = c0 + c1 + c2;
        const float *xt = x_all + (size_t)t * H;
        float best = -INFINITY;
        uint32_t bidx = 0xFFFFFFFFu;
        for (uint32_t ci = 0; ci < tot; ci++) {
            uint32_t row = ci < c0 ? cids[ci] : ci < c0 + c1 ? cids[512u + (ci - c0)] : cids[1536u + (ci - c0 - c1)];
            auto it = std::lower_bound(uniq.begin(), uniq.end(), row);
            const uint8_t *rp = rbuf + (size_t)(it - uniq.begin()) * rb;
            float v = dot_lm_row_cpu(rp, xt, cols, is_q6);
            if (v > best || (v == best && row < bidx)) { best = v; bidx = row; }
        }
        out_tok[t] = (int32_t)bidx;
    };
    if (L > 1 && nu >= 48) {
        dispatch_apply(L, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) { eval_tok((uint32_t)t); });
    } else {
        for (uint32_t t = 0; t < L; t++) eval_tok(t);
    }
    return true;
}

static inline float softcap_cpu(float x) { return tanhf(x / 30.f) * 30.f; }

static bool finish_streamed_d_cand(ink_session *s, uint32_t n, const float *w2_b) {
    ink_model *m = s->m;
    const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
    const size_t cols = (size_t)m->lm_head.cols();
    const size_t rb = (size_t)m->lm_head_row_bytes;
    const uint32_t *meta_all = (const uint32_t *)s->d_cand_meta.contents;
    const uint32_t *raw_all = (const uint32_t *)s->d_cand_raw.contents;
    const float *x_all = (const float *)s->d_hid.contents + H;
    uint32_t *out_rows = (uint32_t *)s->d_cand_rows.contents;
    float *out_base = (float *)s->d_cand_base.contents;

    std::vector<uint32_t> uniq;
    uniq.reserve(n * 128u);
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t *meta = meta_all + (size_t)t * 8u;
        const uint32_t c0 = meta[1], n1 = meta[2], tot = meta[4];
        const uint32_t *rids = raw_all + (size_t)t * 4096u;
        for (uint32_t ci = 0; ci < tot; ci++) {
            uint32_t row = ci < c0 ? rids[ci] : ci < c0 + n1 ? rids[512u + (ci - c0)] : rids[1536u + (ci - c0 - n1)];
            uniq.push_back(row);
        }
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    const size_t nu = uniq.size();
    s->lm_row_scratch.resize(nu * rb);
    uint8_t *rbuf = s->lm_row_scratch.data();
    if (nu >= 24) {
        std::atomic<bool> io_err{false};
        std::atomic<bool> *io_err_p = &io_err;
        const uint32_t *up = uniq.data();
        const int efd = m->embd_fd;
        const uint64_t lm_off = m->lm_head_file_off;
        dispatch_apply(nu, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            if (!pread_all(efd, rbuf + i * rb, rb, lm_off + (uint64_t)up[i] * rb))
                io_err_p->store(true, std::memory_order_relaxed);
        });
        if (io_err.load(std::memory_order_relaxed)) return false;
    } else {
        for (size_t i = 0; i < nu; i++) {
            if (!pread_all(m->embd_fd, rbuf + i * rb, rb, m->lm_head_file_off + (uint64_t)uniq[i] * rb)) return false;
        }
    }
    auto eval_row = [&](uint32_t t) {
        const uint32_t *meta = meta_all + (size_t)t * 8u;
        const uint32_t c0 = meta[1], n1 = meta[2], tot = meta[4];
        const uint32_t *rids = raw_all + (size_t)t * 4096u;
        const float *xt = x_all + (size_t)t * H;
        uint32_t *orows = out_rows + (size_t)t * 2048u;
        float *obase = out_base + (size_t)t * 2048u;
        for (uint32_t ci = 0; ci < tot; ci++) {
            uint32_t row = ci < c0 ? rids[ci] : ci < c0 + n1 ? rids[512u + (ci - c0)] : rids[1536u + (ci - c0 - n1)];
            auto it = std::lower_bound(uniq.begin(), uniq.end(), row);
            const uint8_t *rp = rbuf + (size_t)(it - uniq.begin()) * rb;
            float v = dot_lm_row_cpu(rp, xt, cols, is_q6);
            if (w2_b) v += w2_b[row];
            orows[ci] = row;
            obase[ci] = v;
        }
    };
    if (n > 1 && nu >= 32) {
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) { eval_row((uint32_t)t); });
    } else {
        for (uint32_t t = 0; t < n; t++) eval_row(t);
    }
    return true;
}

// Double-buffered 8192-row (~15 MiB transient) GPU chunked full lm_head for decode (L=1), batch (L<=16), and prefill (eval).
static bool run_streamed_lm_head_full_decode(ink_session *s, id<MTLBuffer> x, size_t xoff, id<MTLBuffer> logits,
                                             uint32_t ep, double *gpu_acc, char *err, size_t errlen) {
    ink_model *m = s->m;
    const int fd = m->lm_nocache_fd >= 0 ? m->lm_nocache_fd : m->embd_fd;
    const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
    const uint32_t rows = (uint32_t)m->lm_head.rows(), cols = (uint32_t)m->lm_head.cols();
    const uint64_t rb = m->lm_head_row_bytes;
    constexpr uint32_t CHUNK = 8192u;
    @autoreleasepool {
        id<MTLBuffer> cbuf[2] = {
            [m->dev newBufferWithLength:(NSUInteger)((uint64_t)CHUNK * rb) options:MTLResourceStorageModeShared],
            [m->dev newBufferWithLength:(NSUInteger)((uint64_t)CHUNK * rb) options:MTLResourceStorageModeShared]
        };
        id<MTLBuffer> pbuf_sh[2] = {
            [m->dev newBufferWithLength:(NSUInteger)((CHUNK / 16u) * 8u) options:MTLResourceStorageModeShared],
            [m->dev newBufferWithLength:(NSUInteger)((CHUNK / 16u) * 8u) options:MTLResourceStorageModeShared]
        };
        if (!cbuf[0] || !cbuf[1] || !pbuf_sh[0] || !pbuf_sh[1]) {
            snprintf(err, errlen, "cannot allocate streamed lm_head chunk buffers"); return false;
        }
        float best = -INFINITY; uint32_t bidx = 0xFFFFFFFFu;
        id<MTLCommandBuffer> prev_cb = nil;
        uint32_t prev_nparts = 0;
        int prev_slot = 0;
        int cur_slot = 0;
        for (uint32_t r0 = 0; r0 < rows; r0 += CHUNK) {
            const uint32_t nr = std::min(CHUNK, rows - r0);
            if (!pread_all(fd, cbuf[cur_slot].contents, (size_t)nr * (size_t)rb, m->lm_head_file_off + (uint64_t)r0 * rb)) {
                snprintf(err, errlen, "pread failed streaming lm_head decode"); return false;
            }
            if (prev_cb) {
                [prev_cb waitUntilCompleted];
                if (prev_cb.status != MTLCommandBufferStatusCompleted) { snprintf(err, errlen, "GPU error in streamed lm_head"); return false; }
                if (gpu_acc) *gpu_acc += prev_cb.GPUEndTime - prev_cb.GPUStartTime;
                const float *pt = (const float *)pbuf_sh[prev_slot].contents;
                for (uint32_t k = 0; k < prev_nparts; k++) {
                    float v = pt[k * 2]; uint32_t idx; memcpy(&idx, &pt[k * 2 + 1], 4);
                    if (v > best || (v == best && idx < bidx)) { best = v; bidx = idx; }
                }
            }
            id<MTLCommandBuffer> cb = new_cb(m);
            Enc E{m, [cb computeCommandEncoder], cb, nullptr};
            MvsParams pr{};
            pr.nseg = 1; pr.seg[0] = Seg{0, nr, 0, r0, 0};
            pr.cols = cols; pr.total_rows = nr; pr.row_bytes = rb; pr.ep = ep;
            uint32_t nparts = (nr / 4u + 3u) / 4u;
            if (is_q6) {
                E.use(@"lm_head_q6_K");
                E.buf(cbuf[cur_slot], 0, 0); E.b(x, 1, xoff); E.b(logits, 2); E.buf(pbuf_sh[cur_slot], 0, 3); E.p(pr, 4);
                E.tgs(nparts, 128);
            } else {
                E.use(@"mvs_q8_0_r4");
                E.buf(cbuf[cur_slot], 0, 0); E.b(x, 1, xoff); E.b(x, 2, xoff); E.b(x, 3, xoff);
                E.b(logits, 4); E.b(logits, 5); E.b(logits, 6); E.buf(pbuf_sh[cur_slot], 0, 7); E.p(pr, 8);
                E.tgs(nparts, 128);
            }
            [E.e endEncoding];
            [cb commit];
            prev_cb = cb; prev_nparts = nparts; prev_slot = cur_slot;
            cur_slot ^= 1;
        }
        if (prev_cb) {
            [prev_cb waitUntilCompleted];
            if (prev_cb.status != MTLCommandBufferStatusCompleted) { snprintf(err, errlen, "GPU error in streamed lm_head"); return false; }
            if (gpu_acc) *gpu_acc += prev_cb.GPUEndTime - prev_cb.GPUStartTime;
            const float *pt = (const float *)pbuf_sh[prev_slot].contents;
            for (uint32_t k = 0; k < prev_nparts; k++) {
                float v = pt[k * 2]; uint32_t idx; memcpy(&idx, &pt[k * 2 + 1], 4);
                if (v > best || (v == best && idx < bidx)) { best = v; bidx = idx; }
            }
        }
        ((int32_t *)s->argmax_tok.contents)[0] = (int32_t)bidx;
    }
    return true;
}

static bool run_streamed_lm_head_full_batch(ink_session *s, id<MTLBuffer> x, size_t xoff, uint32_t xts, uint32_t L,
                                            id<MTLBuffer> logits, uint32_t ep, double *gpu_acc, char *err, size_t errlen) {
    ink_model *m = s->m;
    const int fd = m->lm_nocache_fd >= 0 ? m->lm_nocache_fd : m->embd_fd;
    const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
    const uint32_t rows = (uint32_t)m->lm_head.rows(), cols = (uint32_t)m->lm_head.cols();
    const uint64_t rb = m->lm_head_row_bytes;
    const uint32_t tg_rows = L <= 4 ? 16u : 8u;
    constexpr uint32_t CHUNK = 8192u;
    @autoreleasepool {
        id<MTLBuffer> cbuf[2] = {
            [m->dev newBufferWithLength:(NSUInteger)((uint64_t)CHUNK * rb) options:MTLResourceStorageModeShared],
            [m->dev newBufferWithLength:(NSUInteger)((uint64_t)CHUNK * rb) options:MTLResourceStorageModeShared]
        };
        id<MTLBuffer> pbuf_sh[2] = {
            [m->dev newBufferWithLength:(NSUInteger)((size_t)L * (CHUNK / tg_rows) * 8u) options:MTLResourceStorageModeShared],
            [m->dev newBufferWithLength:(NSUInteger)((size_t)L * (CHUNK / tg_rows) * 8u) options:MTLResourceStorageModeShared]
        };
        if (!cbuf[0] || !cbuf[1] || !pbuf_sh[0] || !pbuf_sh[1]) {
            snprintf(err, errlen, "cannot allocate streamed lm_head batch chunk buffers"); return false;
        }
        float best[MAXB]; uint32_t bidx[MAXB];
        for (uint32_t t = 0; t < L; t++) { best[t] = -INFINITY; bidx[t] = 0xFFFFFFFFu; }
        id<MTLCommandBuffer> prev_cb = nil;
        uint32_t prev_nparts = 0;
        int prev_slot = 0, cur_slot = 0;
        auto finish_prev = [&]() -> bool {
            if (!prev_cb) return true;
            [prev_cb waitUntilCompleted];
            if (prev_cb.status != MTLCommandBufferStatusCompleted) { snprintf(err, errlen, "GPU error in streamed lm_head batch"); return false; }
            if (gpu_acc) *gpu_acc += prev_cb.GPUEndTime - prev_cb.GPUStartTime;
            if (ep == 1u || ep == 4u) {
                const float *pt = (const float *)pbuf_sh[prev_slot].contents;
                for (uint32_t t = 0; t < L; t++) {
                    const float *rowp = pt + (size_t)t * prev_nparts * 2u;
                    for (uint32_t k = 0; k < prev_nparts; k++) {
                        float v = rowp[k * 2]; uint32_t idx; memcpy(&idx, &rowp[k * 2 + 1], 4);
                        if (v > best[t] || (v == best[t] && idx < bidx[t])) { best[t] = v; bidx[t] = idx; }
                    }
                }
            }
            return true;
        };
        for (uint32_t r0 = 0; r0 < rows; r0 += CHUNK) {
            const uint32_t nr = std::min(CHUNK, rows - r0);
            if (!pread_all(fd, cbuf[cur_slot].contents, (size_t)nr * (size_t)rb, m->lm_head_file_off + (uint64_t)r0 * rb)) {
                snprintf(err, errlen, "pread failed streaming lm_head batch"); return false;
            }
            if (!finish_prev()) return false;
            id<MTLCommandBuffer> cb = new_cb(m);
            Enc E{m, [cb computeCommandEncoder], cb, nullptr};
            MvsbParams pr{};
            pr.nseg = 1; pr.seg[0] = Seg{0, nr, 0, r0, 0};
            pr.cols = cols; pr.row_bytes = rb; pr.total_rows = nr;
            pr.ep = ep; pr.L = L; pr.xts[0] = xts; pr.yts = INK_VOCAB;
            uint32_t nparts = nr / tg_rows;
            if (is_q6) {
                E.use(L <= 4 ? @"lm_head_q6_K_b_4" : L <= 8 ? @"lm_head_q6_K_b_8" : @"lm_head_q6_K_b_16");
                E.buf(cbuf[cur_slot], 0, 0); E.b(x, 1, xoff); E.b(logits, 2); E.buf(pbuf_sh[cur_slot], 0, 3); E.p(pr, 4);
                E.tgs(nparts, 128);
            } else {
                E.use(L <= 4 ? @"mvs_b_4" : L <= 8 ? @"mvs_b_8" : @"mvs_b_16");
                E.buf(cbuf[cur_slot], 0, 0); E.b(x, 1, xoff); E.b(x, 2, xoff); E.b(x, 3, xoff);
                E.b(logits, 4); E.b(logits, 5); E.b(logits, 6); E.buf(pbuf_sh[cur_slot], 0, 7); E.p(pr, 8); E.b(logits, 9);
                E.tgs(nparts, 128);
            }
            [E.e endEncoding];
            [cb commit];
            prev_cb = cb; prev_nparts = nparts; prev_slot = cur_slot;
            cur_slot ^= 1;
        }
        if (!finish_prev()) return false;
        if (ep == 1u || ep == 4u) {
            int32_t *am = (int32_t *)s->argmax_tok.contents;
            for (uint32_t t = 0; t < L; t++) am[t] = (int32_t)bidx[t];
        }
    }
    return true;
}

static bool run_streamed_lm_head_full_prefill(ink_session *s, id<MTLBuffer> x, uint32_t xts, uint32_t L,
                                              id<MTLBuffer> logits, double *gpu_acc, char *err, size_t errlen) {
    ink_model *m = s->m;
    const int fd = m->lm_nocache_fd >= 0 ? m->lm_nocache_fd : m->embd_fd;
    const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
    const uint32_t rows = (uint32_t)m->lm_head.rows(), cols = (uint32_t)m->lm_head.cols();
    const uint64_t rb = m->lm_head_row_bytes;
    const uint32_t ttiles = (L + 31u) / 32u;
    constexpr uint32_t CHUNK = 8192u;
    @autoreleasepool {
        id<MTLBuffer> cbuf[2] = {
            [m->dev newBufferWithLength:(NSUInteger)((uint64_t)CHUNK * rb) options:MTLResourceStorageModeShared],
            [m->dev newBufferWithLength:(NSUInteger)((uint64_t)CHUNK * rb) options:MTLResourceStorageModeShared]
        };
        if (!cbuf[0] || !cbuf[1]) { snprintf(err, errlen, "cannot allocate streamed lm_head prefill chunk buffers"); return false; }
        id<MTLCommandBuffer> prev_cb = nil;
        int cur_slot = 0;
        for (uint32_t r0 = 0; r0 < rows; r0 += CHUNK) {
            const uint32_t nr = std::min(CHUNK, rows - r0);
            if (!pread_all(fd, cbuf[cur_slot].contents, (size_t)nr * (size_t)rb, m->lm_head_file_off + (uint64_t)r0 * rb)) {
                snprintf(err, errlen, "pread failed streaming lm_head prefill"); return false;
            }
            if (prev_cb) {
                [prev_cb waitUntilCompleted];
                if (prev_cb.status != MTLCommandBufferStatusCompleted) { snprintf(err, errlen, "GPU error in streamed lm_head prefill"); return false; }
                if (gpu_acc) *gpu_acc += prev_cb.GPUEndTime - prev_cb.GPUStartTime;
            }
            id<MTLCommandBuffer> cb = new_cb(m);
            Enc E{m, [cb computeCommandEncoder], cb, nullptr};
            PsegParams pr{};
            pr.nseg = 1; pr.seg[0] = Seg{0, nr, 0, r0, 0};
            pr.cols = cols; pr.row_bytes = rb; pr.ntok = L; pr.yts = INK_VOCAB; pr.ep = 1u; pr.xts[0] = xts;
            E.use(pf_gemm(m, is_q6 ? @"pf_q6_K" : @"pf_q8"));
            E.buf(cbuf[cur_slot], 0, 0); E.b(x, 1); E.b(x, 2); E.b(x, 3); E.b(logits, 4); E.p(pr, 5);
            E.tgs2((nr + 63u) / 64u, ttiles, 128);
            [E.e endEncoding];
            [cb commit];
            prev_cb = cb;
            cur_slot ^= 1;
        }
        if (prev_cb) {
            [prev_cb waitUntilCompleted];
            if (prev_cb.status != MTLCommandBufferStatusCompleted) { snprintf(err, errlen, "GPU error in streamed lm_head prefill"); return false; }
            if (gpu_acc) *gpu_acc += prev_cb.GPUEndTime - prev_cb.GPUStartTime;
        }
    }
    return true;
}

// Finishes a streamed lm_head whose scores came from the 2-bit screen, for sampling. Every token within `window` logits
// of the best one gets its exact logit. The rest keep corrected screen scores. Returns 1 on success, 0 if too many
// tokens are in reach (the caller must then read the whole lm_head), or -1 on a read error.
//
// The window is measured after the softcap, which flattens the top: two tokens 1.5 apart there can be 20 apart before.
static int finish_streamed_lm_screened(ink_session *s, uint32_t L, float window) {
    ink_model *m = s->m;
    const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
    const size_t cols = (size_t)m->lm_head.cols(), rb = (size_t)m->lm_head_row_bytes;
    // The corrected screen misses a token's raw logit by about 2 (standard deviation). 8 left no misses in tests.
    constexpr float SLACK = 8.f;
    constexpr size_t MAX_ROWS = 2048;
    std::atomic<int> rc{1};
    std::atomic<int> *rcp = &rc;
    float *all = (float *)s->b_logits.contents;
    const float *x_all = (const float *)s->lm_x_shared.contents;
    const uint8_t *cand = (const uint8_t *)s->lm_cand_buf.contents;
    const float *scale = m->lm_q2_scale.data();
    int32_t *out_tok = (int32_t *)s->argmax_tok.contents;
    auto queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    auto one = ^(size_t t) {
        float *q = all + t * INK_VOCAB;
        const float *x = x_all + t * H;
        // Exact logits for `ids`, read in parallel because an uncached row costs a trip to the SSD.
        auto exact = [&](const std::vector<uint32_t> &ids, std::vector<float> &out) {
            out.resize(ids.size());
            const uint32_t *ip = ids.data();
            float *op = out.data();
            auto range = ^(size_t k) {
                uint8_t row[8192];
                for (size_t i = k * 8; i < std::min(ids.size(), (k + 1) * 8); i++) {
                    if (!pread_all(m->embd_fd, row, rb, m->lm_head_file_off + (uint64_t)ip[i] * rb)) { rcp->store(-1); return; }
                    op[i] = dot_lm_row_cpu(row, x, cols, is_q6);
                }
            };
            const size_t parts = (ids.size() + 7) / 8;
            if (parts <= 1) range(0);
            else dispatch_apply(parts, queue, range);
        };
        uint32_t top;
        memcpy(&top, cand + t * 32768u + 4u, sizeof top);   // the screen's favourite
        std::vector<uint32_t> ids{top};
        std::vector<float> val;
        exact(ids, val);
        if (rcp->load() < 0) return;
        const float reach = softcap_cpu(val[0]) - window;
        const float cut = (reach > -29.99f ? atanhf(reach / 30.f) * 30.f : -INFINITY) - SLACK;
        ids.clear();
        for (uint32_t i = 0; i < (uint32_t)VOCAB_REAL; i++) {
            q[i] *= scale[i];
            if (q[i] >= cut && ids.size() <= MAX_ROWS) ids.push_back(i);
        }
        if (ids.size() > MAX_ROWS) { int one_ = 1; rcp->compare_exchange_strong(one_, 0); return; }
        if (std::find(ids.begin(), ids.end(), top) == ids.end()) ids.push_back(top);
        exact(ids, val);
        if (rcp->load() < 0) return;
        uint32_t best = 0;
        for (uint32_t i = 0; i < ids.size(); i++) {
            q[ids[i]] = val[i];
            if (val[i] > val[best] || (val[i] == val[best] && ids[i] < ids[best])) best = i;
        }
        out_tok[t] = (int32_t)ids[best];
        const int n = VOCAB_REAL;
        for (int i = 0; i < n; i++) q[i] *= 1.f / 30.f;
        vvtanhf(q, q, &n);
        for (int i = 0; i < n; i++) q[i] *= 30.f;
        for (int i = n; i < INK_VOCAB; i++) q[i] = -INFINITY;
    };
    if (rb > 8192 || m->lm_q2_scale.empty()) return 0;
    if (L == 1) one(0);
    else dispatch_apply(L, queue, one);
    return rc.load();
}

// How far below the best token sampling can still reach, in logits. Without min-p that is the whole vocabulary, and many
// tiny screen errors add up. Past 11 nats (1/60000 as likely as the best token) they no longer matter.
static float sampling_window(const ink_sample_cfg *cfg) {
    const float nats = cfg->min_p > 0.f && cfg->min_p < 1.f ? std::min(-logf(cfg->min_p), 11.f) : 11.f;
    return nats * std::max(cfg->temperature, 0.f);
}

// INK_LM_CHECK=1: compare a screened row with the whole lm_head. Prints the total variation distance between the two
// sampling distributions, for the common settings whose tokens all lie inside `window`.
static void check_screened_logits(ink_session *s, uint32_t L, float window, const std::vector<float> &screened) {
    static uint64_t rows = 0, wrong_best = 0, n[4] = {0};
    static double worst[4] = {0}, sum[4] = {0};
    static const float set[4][3] = {{0.6f, 0.95f, 0.02f}, {1.f, 0.95f, 0.f}, {1.f, 1.f, 0.f}, {0.6f, 1.f, 0.f}};
    auto law = [](const float *w, const float *c, std::vector<double> &p) {
        const float mx = *std::max_element(w, w + VOCAB_REAL);
        p.assign(VOCAB_REAL, 0.0);
        std::vector<int> id;
        double tot = 0;
        for (int i = 0; i < VOCAB_REAL; i++) {
            const double q = exp((double)(w[i] - mx) / c[0]);
            if (q < c[2]) continue;
            p[i] = q; tot += q;
            if (q > 1e-7) id.push_back(i);
        }
        if (c[1] < 1.f) {
            std::sort(id.begin(), id.end(), [&](int a, int b) { return p[a] > p[b]; });
            std::vector<double> kept(VOCAB_REAL, 0.0);
            double acc = 0;
            for (int i : id) { kept[i] = p[i]; acc += p[i]; if (acc >= c[1] * tot) break; }
            p.swap(kept); tot = acc;
        }
        for (double &q : p) q /= tot;
    };
    const float *full = (const float *)s->b_logits.contents;
    std::vector<double> a, b;
    for (uint32_t t = 0; t < L; t++, rows++) {
        const float *f = full + (size_t)t * INK_VOCAB, *g = screened.data() + (size_t)t * INK_VOCAB;
        wrong_best += std::max_element(f, f + VOCAB_REAL) - f != std::max_element(g, g + VOCAB_REAL) - g;
        for (int k = 0; k < 4; k++) {
            const ink_sample_cfg cfg = {set[k][0], set[k][1], set[k][2], 0, 0};
            if (sampling_window(&cfg) > window + 0.01f) continue;
            law(f, set[k], a); law(g, set[k], b);
            double tv = 0;
            for (int i = 0; i < VOCAB_REAL; i++) tv += fabs(a[i] - b[i]);
            worst[k] = std::max(worst[k], tv / 2); sum[k] += tv / 2; n[k]++;
        }
        if ((rows + 1) % 50) continue;
        fprintf(stderr, "[lm check] %llu rows, %llu wrong best; distance mean/worst:", (unsigned long long)rows + 1, (unsigned long long)wrong_best);
        for (int k = 0; k < 4; k++)
            fprintf(stderr, " t%.1f p%.2f m%.2f %.1e/%.1e (%llu)", set[k][0], set[k][1], set[k][2], n[k] ? sum[k] / n[k] : 0.0, worst[k], (unsigned long long)n[k]);
        fprintf(stderr, "\n");
    }
}

// Logits for sampling from a streamed lm_head: the 2-bit screen where it is good enough, otherwise the whole layer.
static bool streamed_lm_sampling_logits(ink_session *s, id<MTLBuffer> x, uint32_t xts, uint32_t L, bool screened,
                                        float window, double *gpu_acc, char *err, size_t errlen) {
    static const bool check = getenv("INK_LM_CHECK") != nullptr;
    static std::atomic<uint64_t> n_rows{0}, n_full{0};
    std::vector<float> kept;
    if (screened) {
        const int rc = finish_streamed_lm_screened(s, L, window);
        if (rc < 0) { snprintf(err, errlen, "pread failed in streamed lm_head"); return false; }
        if (check) {
            const uint64_t nr = n_rows += L, nf = rc ? n_full.load() : (n_full += L);
            if (nr % 100 < L) fprintf(stderr, "[lm check] whole lm_head needed for %llu of %llu rows\n", (unsigned long long)nf, (unsigned long long)nr);
        }
        if (rc && !check) return true;
        if (rc) kept.assign((const float *)s->b_logits.contents, (const float *)s->b_logits.contents + (size_t)L * INK_VOCAB);
    }
    const bool ok = L == 1 ? run_streamed_lm_head_full_decode(s, x, 0, s->logits, 1u, gpu_acc, err, errlen)
                           : run_streamed_lm_head_full_batch(s, x, 0, xts, L, s->b_logits, 1u, gpu_acc, err, errlen);
    if (ok && !kept.empty()) {
        check_screened_logits(s, L, window, kept);
        memcpy(s->b_logits.contents, kept.data(), kept.size() * sizeof(float));
    }
    return ok;
}

static void ensure_lora_scratch(ink_session *s, bool need_gu) {
    bool changed = false;
    if (!s->lora_mid) { s->lora_mid = buf(s->m, (size_t)MAXB * 8u * 128u); changed = true; }
    if (need_gu && !s->lora_gu) { s->lora_gu = pbuf(s->m, (size_t)MAXB * 8u * 2u * FF); changed = true; }
    if (changed) refresh_res4(s);
}

struct SampP {
    uint32_t nrows, row_stride, L, top_k;
    float inv_t, top_p, min_p_cut;
    uint32_t do_sample, seed_lo, seed_hi, pos_base, purpose, out_off, law_off, ratio_mode, nd;
};

static bool ensure_samp_bufs(ink_session *s, char *err, size_t errlen) {
    if (s->samp_out) return true;
    ink_model *m = s->m;
    s->samp_law       = pbuf(m, (size_t)MAXB * 8u);                // 32 B/row
    s->d_samp_law     = pbuf(m, (size_t)DBLOCK * 8u);              // 32 B/row
    s->samp_part      = pbuf(m, (size_t)MAXB * 64u * 4u);          // float4[MAXB][64]
    s->samp_hist_cnt  = pbuf(m, (size_t)MAXB * 64u * 256u);        // 1 MiB
    s->samp_hist_mass = pbuf(m, (size_t)MAXB * 64u * 256u);        // 1 MiB
    s->samp_cand_d    = pbuf(m, (size_t)MAXB * 2048u);             // 128 KiB
    s->samp_cand_id   = pbuf(m, (size_t)MAXB * 2048u);             // 128 KiB
    s->samp_cand_cnt  = pbuf(m, (size_t)MAXB);                     // 64 B
    s->samp_out       = buf(m, (size_t)MAXB * 4u);                 // Shared output packet
    if (!s->samp_law || !s->d_samp_law || !s->samp_part || !s->samp_hist_cnt || !s->samp_hist_mass ||
        !s->samp_cand_d || !s->samp_cand_id || !s->samp_cand_cnt || !s->samp_out) {
        if (err && errlen) snprintf(err, errlen, "OOM allocating GPU sampling buffers");
        return false;
    }
    refresh_res4(s);
    return true;
}

static SampP make_samp_p(const ink_sample_cfg *cfg, uint32_t row_stride, uint32_t L, uint32_t pos_base,
                         uint32_t purpose, uint32_t law_off, uint32_t out_off, bool do_sample,
                         uint32_t ratio_mode = 0, uint32_t nd = 0) {
    SampP p{};
    p.nrows = VOCAB_REAL;
    p.row_stride = row_stride;
    p.L = L;
    p.top_k = cfg->top_k > 0 ? (uint32_t)cfg->top_k : 0u;
    float temp = cfg->temperature > 1e-6f ? cfg->temperature : 1e-6f;
    p.inv_t = 1.0f / temp;
    p.top_p = (cfg->top_p > 0.0f && cfg->top_p < 1.0f) ? cfg->top_p : 1.0f;
    p.min_p_cut = (cfg->min_p > 0.0f && cfg->min_p < 1.0f) ? -logf(cfg->min_p) : 1e30f;
    p.do_sample = do_sample ? 1u : 0u;
    p.seed_lo = (uint32_t)(cfg->seed & 0xFFFFFFFFull);
    p.seed_hi = (uint32_t)(cfg->seed >> 32);
    p.pos_base = pos_base;
    p.purpose = purpose;
    p.out_off = out_off;
    p.law_off = law_off;
    p.ratio_mode = ratio_mode;
    p.nd = nd;
    return p;
}

static void encode_samp_laws(Enc &E, ink_session *s, id<MTLBuffer> logits, size_t logits_off_floats,
                             uint32_t row_stride, uint32_t L, id<MTLBuffer> dst_law, uint32_t law_off,
                             const ink_sample_cfg *cfg, uint32_t pos_base, uint32_t purpose,
                             id<MTLBuffer> out_tok, uint32_t out_off, bool do_sample) {
    SampP p = make_samp_p(cfg, row_stride, L, pos_base, purpose, law_off, out_off, do_sample);
    E.use(@"samp_max_part");
    E.b(logits, 0, logits_off_floats); E.b(s->samp_part, 1); E.p(p, 2);
    E.tgs2(64, L, 256);
    E.use(@"samp_max_reduce");
    E.b(s->samp_part, 0); E.b(dst_law, 1); E.p(p, 2);
    E.tgs2(1, L, 64);
    const bool trunc = (p.top_k > 0u) || (p.top_p < 1.0f);
    if (trunc) {
        E.use(@"samp_hist_part");
        E.b(logits, 0, logits_off_floats); E.b(dst_law, 1); E.b(s->samp_hist_cnt, 2); E.b(s->samp_hist_mass, 3); E.p(p, 4);
        E.tgs2(64, L, 256);
        E.use(@"samp_hist_cut");
        E.b(s->samp_hist_cnt, 0); E.b(s->samp_hist_mass, 1); E.b(dst_law, 2); E.b(s->samp_cand_cnt, 3); E.p(p, 4);
        E.tgs2(1, L, 256);
        E.use(@"samp_gather_part");
        E.b(logits, 0, logits_off_floats); E.b(dst_law, 1); E.b(s->samp_cand_cnt, 2);
        E.b(s->samp_cand_d, 3); E.b(s->samp_cand_id, 4); E.p(p, 5);
        E.tgs2(64, L, 256);
        E.use(@"samp_gather_cut");
        E.b(dst_law, 0); E.b(s->samp_cand_cnt, 1); E.b(s->samp_cand_d, 2); E.b(s->samp_cand_id, 3);
        E.b(out_tok, 4); E.p(p, 5);
        E.tgs2(1, L, 1024);
    }
    E.use(@"samp_z_race_part");
    E.b(logits, 0, logits_off_floats); E.b(dst_law, 1); E.b(s->samp_part, 2); E.p(p, 3);
    E.tgs2(64, L, 256);
    E.use(@"samp_z_race_reduce");
    E.b(s->samp_part, 0); E.b(dst_law, 1); E.b(out_tok, 2); E.p(p, 3);
    E.tgs2(1, L, 64);
}

struct SpecMissHost {
    uint32_t missed;
    uint32_t visit;
    uint32_t layer;
    uint32_t total_disps;
    uint32_t n_ids;
    uint32_t pad[3];
    uint32_t ids[8];
};
struct SpecCheckPHost { uint32_t visit, layer, gate_from, pad; };

static void apply_spec_hits(ink_model *m, size_t v0, size_t v1, const uint32_t *hit_mask) {
    const bool use_arc = (m->cache_policy == 2);
    for (size_t vi = v0; vi < v1; vi++) {
        const uint32_t *hm = hit_mask + vi * 4u;
        if ((hm[0] | hm[1] | hm[2] | hm[3]) == 0u) continue;
        if (!use_arc && (++m->freq_ops & 4095u) == 0u) {
            for (int i = 0; i < N_LAYERS; i++) for (int j = 0; j < 128; j++) m->exp_freq[i][j] >>= 1;
        }
        const int layer = m->schedule[vi].layer;
        const uint8_t pool = m->dual_cache ? m->layer_pool[layer] : 0u;
        const uint32_t pbase = m->pool_base[pool];
        for (uint32_t w = 0u; w < 4u; w++) {
            uint32_t bits = hm[w];
            while (bits) {
                uint32_t b = (uint32_t)__builtin_ctz(bits);
                bits &= bits - 1u;
                uint32_t e = w * 32u + b;
                if (m->exp_freq[layer][e] < 65535u) m->exp_freq[layer][e]++;
                m->exp_total[layer][e]++;
                m->profile_decode_ops++;
                int32_t cs = m->slot_of[layer][e];
                if (m->predictor) m->predictor->used[(size_t)layer * 128u + e] = 1;
                if (cs >= 0) {
                    if (m->cache[cs].early) { m->cache[cs].early = false; m->stat_early_used++; }
                    m->cache[cs].lru = ++m->lru_clock;
                    if (use_arc) m->arc[pool].touch((uint32_t)(cs - (int32_t)pbase), /*is_scan=*/false);
                }
                m->stat_hits++;
            }
        }
    }
}

// Predict the experts of a pass that is about to start and begin loading the uncached ones.
static void start_early_reads(ink_session *s, const int32_t *tokens, const int32_t *parent, int n) {
    ink_model *m = s->m;
    if (!m->predictor) return;
    // Wide passes need many more experts, so weak guesses there evict useful ones and compete with demand reads.
    const float floor_p = n == 1 ? 0.1f : 0.35f;
    const size_t limit = 16;
    publish_early_reads(m);
    m->predictor->advance(s, s->pos);
    m->predictor->predict(tokens, parent, n, s->tok_hist);
    const float *p = m->predictor->prob.data();
    std::vector<int> pick;
    for (int k = 0; k < N_LAYERS * 128; k++)
        if (p[k] > floor_p && m->slot_of[k / 128][k % 128] < 0 && !m->L[k / 128].pinned) pick.push_back(k);
    if (pick.size() > limit) {
        std::nth_element(pick.begin(), pick.begin() + (long)limit, pick.end(), [&](int a, int b) { return p[a] > p[b]; });
        pick.resize(limit);
        std::sort(pick.begin(), pick.end());  // earliest layers first
    }
    uint32_t map[128];
    for (int k : pick) {
        const uint32_t e = (uint32_t)(k % 128);
        ensure_experts(m, k / 128, &e, 1, map, 0, 0, nullptr, nullptr, nullptr, true);
    }
}

static int decode_impl(ink_session *s, int32_t token, const ink_sample_cfg *samp_cfg, int32_t *out_tok,
                       char *err, size_t errlen) {
    ink_model *m = s->m;
    if (token < 0 || token >= VOCAB_REAL) { snprintf(err, errlen, "token %d out of range", token); return -1; }
    if (s->pos >= s->max_ctx) { snprintf(err, errlen, "context full (%d)", s->max_ctx); return -1; }
    if (!ensure_kv_cap(s, (uint32_t)s->pos + 1u, 1u, err, errlen)) return -1;
    if (samp_cfg && !ensure_samp_bufs(s, err, errlen)) return -1;
    static const bool force_shortlist = getenv("INK_LM_SHORTLIST") != nullptr;
    const bool ok_lm = m->lm_head.t->type == GGUF_TYPE_Q6_K || m->lm_head.t->type == GGUF_TYPE_Q8_0;
    const bool use_shortlist = !samp_cfg && (s->greedy_only || force_shortlist) && ok_lm && !getenv("INK_NO_LM_SHORTLIST");
    // Sampling from a streamed lm_head: reading all of it takes longer than the rest of the model.
    const bool screen_samp = !use_shortlist && m->stream_lm_head && ok_lm && (samp_cfg || s->screen_window > 0.f) && !getenv("INK_NO_LM_SHORTLIST");
    if ((use_shortlist || screen_samp) && !m->lm_q2_buf) ensure_lm_q2(m);
    @autoreleasepool {
        static const bool profiling = getenv("INK_PROFILE") != nullptr;
        static const bool no_spec_stream = getenv("INK_NO_SPEC_STREAM") != nullptr;
        const bool spec_stream = m->streaming && !profiling && !no_spec_stream &&
                                 m->gpu_slot_of && s->spec_grids && s->spec_miss && s->spec_hits;
        const char *ane_dec_env = getenv("INK_ANE_DECODE");
        const bool ane_dec_want = m->is_dense_unrolled && !profiling && !m->streaming &&
                                  (ane_dec_env != nullptr && strcmp(ane_dec_env, "0") != 0);
        const bool use_ane_dec = ane_dec_want && ensure_ane_decode_dense(s, 1u);
        const bool use_mtl4 = m->has_mtl4 && !m->streaming && !profiling && !use_ane_dec;
        id<MTLCommandBuffer> cb = (use_mtl4 || spec_stream) ? nil : new_cb(m);
        Profiler prof;
        Enc E{m, nil, cb, nullptr};
        if (use_mtl4 && !spec_stream) {
            E.begin_mtl4(s);
        } else if (profiling) {
            if (!ensure_profiler(s, err, errlen)) return -1;
            prof.samples = s->samples;
            E.prof = &prof;
        } else if (!spec_stream) {
            E.e = [cb computeCommandEncoder];
        }
        E.rinv = s->rinv; E.xh = s->b_xh;
        const uint32_t pos = (uint32_t)s->pos;
        const float sconv = 1.f / sqrtf(5.f), dconv = 1.f / sqrtf(9.f);

        // Residual-stream buffers rotate; the prelude output and the loop bank stay pinned.
        int cur = 0, prelude = -1, bankb = -1;
        auto next_h = [&]() { for (int k = 0; k < 4; k++) if (k != cur && k != prelude && k != bankb) return k; return -1; };

        double gpu_total = 0.0;
        std::vector<id<MTLCommandBuffer>> inflight_cbs;
        int visits_in_cb = 0;
        bool kicked_run = false;
        const int split_k = cb_split_visits();
        auto kick_cb = [&]() {
            if (use_mtl4) { E.kick_mtl4(s); visits_in_cb = 0; kicked_run = true; return; }
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            inflight_cbs.push_back(cb);
            cb = new_cb(m);
            E.cb = cb;
            if (!E.prof) E.e = [cb computeCommandEncoder];
            visits_in_cb = 0;
            kicked_run = true;
        };
        auto flush_cb = [&](uint64_t wait_val) -> bool {
            if (use_mtl4) {
                double fg = 0.0;
                if (!E.commit_mtl4(&fg, err, errlen)) return false;
                gpu_total += fg;
                s->gpu_seconds = gpu_total;
                for (auto &cs_slot : m->cache) cs_slot.gpu_done = 0;
                visits_in_cb = 0;
                kicked_run = false;
                return true;
            }
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            [cb waitUntilCompleted];
            inflight_cbs.push_back(cb);
            double flush_gpu = 0.0;
            for (id<MTLCommandBuffer> c : inflight_cbs) {
                if (c.status != MTLCommandBufferStatusCompleted) {
                    snprintf(err, errlen, "GPU error: %s", c.error.localizedDescription.UTF8String ?: "unknown");
                    return false;
                }
                flush_gpu += c.GPUEndTime - c.GPUStartTime;
            }
            gpu_total += flush_gpu;
            s->gpu_seconds = gpu_total;
            inflight_cbs.clear();
            if (s->ane_sdense_dec) s->ane_sdense_dec->wait_idle();
            if (s->ane_dffn_dec) s->ane_dffn_dec->wait_idle();
            for (auto &cs_slot : m->cache) cs_slot.gpu_done = 0;
            visits_in_cb = 0;
            kicked_run = false;
            if (E.prof) { record_profile(s, prof, flush_gpu); prof.names.clear(); }
            if (wait_val != UINT64_MAX) {
                cb = new_cb(m);
                if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                E.cb = cb;
                if (!E.prof) E.e = [cb computeCommandEncoder];
            }
            return true;
        };
        const uint32_t dummy_slot = 0;
        if (m->stream_embd && !stage_embd(s, &token, 1)) { snprintf(err, errlen, "token_embd pread failed"); return -1; }

        static const bool timing = getenv("INK_STREAM_TIMING") != nullptr;
        static const bool no_hit_overlap = getenv("INK_NO_HIT_OVERLAP") != nullptr;
        const TailSkipCfg &ts = get_tail_skip_cfg();
        static double st_enc = 0, st_wait = 0, st_ens = 0, st_lm = 0, st_gpu = 0;
        static uint64_t st_toks = 0, st_restarts = 0, st_misses = 0, st_early = 0;
        const uint64_t miss0 = m->stat_misses, early0 = m->stat_early;
        size_t start_vi = 0;
        bool resume_moe = false;
        uint64_t pending_io_wait = 0;
        uint32_t pending_hit_mask = 0, pending_miss_mask = 0;
        uint32_t pending_nhit = 0, pending_nmiss = 0;
        std::vector<std::pair<size_t, uint32_t>> bbox_updates;
        if (spec_stream) start_early_reads(s, &token, nullptr, 1);

        while (true) {
            if (spec_stream) publish_early_reads(m);
            double t_iter0 = timing ? SsdPool::mono_s() : 0.0;
            SpecMissHost *sm_hdr = spec_stream ? (SpecMissHost *)s->spec_miss.contents : nullptr;
            static const bool cpu_io_wait = getenv("INK_CPU_IO_WAIT") != nullptr;
            const bool start_is_ts = ts.enabled && m->gpu_slot_of != nil && start_vi >= ts.v_lo && start_vi <= ts.v_hi;
            const bool has_hit_miss = start_is_ts ? (pending_nhit > 0 && pending_nmiss > 0 && s->spec_hit_active && s->spec_miss_active)
                                                  : (pending_hit_mask != 0u && pending_miss_mask != 0u);
            const bool do_hit_overlap = spec_stream && resume_moe && pending_io_wait > 0 && !use_mtl4 && !cpu_io_wait &&
                                        !no_hit_overlap && has_hit_miss;
            if (spec_stream) {
                if (use_mtl4) {
                    pending_io_wait = 0;
                    E.begin_mtl4(s);
                } else {
                    if (!do_hit_overlap && pending_io_wait > 0 && !cpu_io_wait && m->spin_pso && m->spin_buf) {
                        id<MTLCommandBuffer> spin_cb = new_cb(m);
                        id<MTLComputeCommandEncoder> se = [spin_cb computeCommandEncoder];
                        uint32_t sp[2] = {(uint32_t)pending_io_wait, 4000000u};
                        [se setComputePipelineState:m->spin_pso];
                        [se setBuffer:m->spin_buf offset:0 atIndex:0];
                        [se setBytes:sp length:sizeof sp atIndex:1];
                        [se setBuffer:m->spin_buf offset:128 atIndex:2];
                        [se dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        [se endEncoding];
                        [spin_cb commit];
                    }
                    cb = new_cb(m);
                    if (pending_io_wait > 0 && !cpu_io_wait) [cb encodeWaitForEvent:m->io_ev value:pending_io_wait];
                    E.cb = cb;
                    E.e = [cb computeCommandEncoder];
                }
                E.gate_buf = nil;
                sm_hdr->missed = 0; sm_hdr->visit = 0; sm_hdr->layer = 0; sm_hdr->total_disps = 0; sm_hdr->n_ids = 0;
                memset(s->spec_hits.contents, 0, N_VISITS * 4u * sizeof(uint32_t));
            }

            if (start_vi == 0 && !resume_moe) {
                flush_pending_conv(E, s);
                E.use(k_embed(m->embd.t->type, false));
                uint32_t tok = (uint32_t)token;
                if (m->stream_embd) {
                    uint32_t zero_tok = 0;
                    E.b(s->embd_tmp, 0); E.b(s->hb[0], 1); E.p(zero_tok, 2); E.w(m->embd_norm, 3);
                } else {
                    E.w(m->embd, 0); E.b(s->hb[0], 1); E.p(tok, 2); E.w(m->embd_norm, 3);
                }
                E.tgs(1, 192);
            }

            if (spec_stream) {
                E.gate_buf = s->spec_grids;
                E.gate_ptr = (uint32_t *)s->spec_grids.contents;
                E.gate_count = 0;
                E.gate_cap = 2048u;
            }

            cur = 0; prelude = -1; bankb = -1;
            std::vector<int> blocks, prelude_blocks, bank_blocks;
            int next_slot = 0;
            bbox_updates.clear();

            for (size_t vi = 0; vi < m->schedule.size(); vi++) {
                const int i = m->schedule[vi].layer, pass = m->schedule[vi].pass;
                const Layer &l = m->L[i];
                const bool global = is_global(i), bank = pass > 0;
                id<MTLBuffer> cs = s->conv_buf;
                const size_t cs_base = vi * CONV_VISIT_FLOATS;
                const size_t s_a = cs_base + 6 * KV_DIM, s_f = cs_base + 6 * KV_DIM + 3 * H;

                if (i == LOOP_START && prelude < 0) {
                    prelude = cur;
                    prelude_blocks = blocks;
                } else if (i == LOOP_START) {
                    bank_blocks.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                    bankb = cur;
                    cur = prelude;
                    blocks = prelude_blocks;
                }
                id<MTLBuffer> h = s->hb[cur];

                // attention inputs: mix (+ block append), then either the input norms or the loop controllers
                const int write_slot = i % BLOCK == 0 ? next_slot++ : -1;
                if (vi < start_vi) {
                    if (write_slot >= 0) blocks.push_back(write_slot);
                    cur = next_h();
                    continue;
                }
                const bool run_attn = (!resume_moe || vi > start_vi);
                const T *nq = global ? &l.q_inp_norm : &l.attn_norm, *nk = global ? &l.k_inp_norm : &l.attn_norm,
                        *nv = global ? &l.v_inp_norm : &l.attn_norm;
                if (run_attn) {
                    if (bank) E.mixk(s->slots, blocks, h, i ? &l.attn_res_query : nullptr, global ? 3 : 1, s->mixed, i == 0, write_slot, {}, RI_MIXED, false);
                    else if (global) E.mixk(s->slots, blocks, h, &l.attn_res_query, 3, s->mixed, false, write_slot, {nq, nk, nv}, RI_MIXED);
                    else E.mixk(s->slots, blocks, h, i ? &l.attn_res_query : nullptr, 1, s->mixed, i == 0, write_slot, {nq}, RI_MIXED);
                }
                if (write_slot >= 0) blocks.push_back(write_slot);

                id<MTLBuffer> ffn_in = s->y;
                size_t ffn_off = bank ? H : 0;
                uint32_t slot_map[128] = {0};
                const bool streamed = !l.pinned;
                if (run_attn) {
                    id<MTLBuffer> xin[3];
                    size_t xoff[3];
                    if (bank) {
                        E.mixk(s->slots, bank_blocks, s->hb[bankb], &l.loop_msg_query, 4, s->msgs, false, -1, {}, RI_MSGS);
                        const uint32_t r1 = global ? 1u : 0u, r2 = global ? 2u : 0u;
                        E.ctrl(l, {0, 1, 2}, s->mixed, {0, r1, r2}, s->msgs, {0, 1, 2}, s->xin, {0, 1, 2}, s->low,
                               {RI_MIXED, RI_MIXED + r1, RI_MIXED + r2}, {RI_MSGS, RI_MSGS + 1, RI_MSGS + 2}, {nq, nk, nv});
                        for (int k = 0; k < 3; k++) { xin[k] = s->xin; xoff[k] = (size_t)k * H; }
                    } else {
                        for (int k = 0; k < 3; k++) { xin[k] = s->mixed; xoff[k] = global ? (size_t)k * H : 0; }
                    }

                    // projections, one dispatch (or ANE static dense N=8 for Path A dense unrolled)
                    bool ran_ane_qkv = false;
                    if (use_ane_dec && s->ane_sdense_dec && !s->ane_sdense_dec->failed.load(std::memory_order_acquire)) {
                        AneStaticDenseCtx *sd = s->ane_sdense_dec;
                        const bool shared_x = !global && !bank;
                        auto pack1 = [&](id<MTLBuffer> xb, size_t xoff_f, AneSurf &surf, uint32_t K) {
                            AneQuantXP xp{1u, sd->N, K, K, surf.stride_b / 2u, 0};
                            E.use(@"ane_pack_x_fp16_t");
                            E.b(xb, 0, xoff_f); E.buf(surf.buf, 0, 1); E.p(xp, 2);
                            E.disp(MTLSizeMake((sd->N + 31u) / 32u, (K + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                        };
                        pack1(xin[0], xoff[0], sd->x0, H);
                        if (!shared_x) { pack1(xin[1], xoff[1], sd->x1, H); pack1(xin[2], xoff[2], sd->x2, H); }
                        if (E.e) { [E.e endEncoding]; E.e = nil; }
                        const uint64_t wv = ++sd->ev_val, sv = ++sd->ev_val;
                        [cb encodeSignalEvent:sd->ev value:wv];
                        [cb commit]; inflight_cbs.push_back(cb);
                        bool ok = sd->enqueue_qkv(i, shared_x, wv, sv);
                        cb = new_cb(m);
                        if (ok) [cb encodeWaitForEvent:sd->ev value:sv];
                        E.cb = cb; E.e = [cb computeCommandEncoder];
                        visits_in_cb = 0; kicked_run = false;
                        if (ok) {
                            AneScatterP sp{8664, 1u, sd->y_qkv.stride_b / 2u, P_END, global ? 2u : 1u, 0};
                            E.use(@"ane_scatter_y");
                            E.buf(sd->y_qkv.buf, 0, 0); E.b(s->proj, 1); E.p(sp, 2);
                            E.disp(MTLSizeMake((8664u + 31u) / 32u, 1, 1), MTLSizeMake(32, 8, 1));
                            ran_ane_qkv = true;
                        }
                    }
                    if (!ran_ane_qkv) {
                    if (global)
                        E.mvs({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                               {&l.k, {1, P_K}}, {&l.v, {2, P_V}}, {&l.k_conv_proj, {1, P_DK}}, {&l.v_conv_proj, {2, P_DV}}},
                              xin, xoff, s->proj, 0);
                    else
                        E.mvs({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                               {&l.k, {1, P_K}}, {&l.v, {2, P_V}}}, xin, xoff, s->proj, 0);
                    }
                    if (s->lora && s->lora_scale != 0.f && s->lora->L[i].has_attn_in) {
                        const uint32_t xts0[3] = {0, 0, 0};
                        E.lora_attn_in(s->lora, s->lora_scale, i, global, xin, xoff, xts0, s->proj, 0, P_END, s->lora_mid, 1);
                    }

                    // per-head norms, k/v convs, KV store, relative-bias table
                    const uint32_t kv_stride = global ? s->kv_cap : (uint32_t)RING;
                    const float tau = global ? 1.f + LOG_ALPHA * logf(fmaxf((pos + 1) / LOG_FLOOR, 1.f)) : 1.f;
                    QkvParams qp{pos, global ? 1u : 0u, global ? pos : pos % RING, tau, global ? dconv : sconv, kv_stride,
                                 l.q_clip.off(), l.rel_clip.off(), l.rel_bias.off(), l.k_conv.off(), l.v_conv.off()};
                    E.use(k_kv(@"qkv_post", s->kv_fmt));
                    E.buf(m->weights, 0, 0);
                    E.b(s->proj, 1); E.b(cs, 2, cs_base); E.b(s->K[vi], 3); E.b(s->V[vi], 4); E.b(s->qn, 5); E.b(s->rel, 6); E.p(qp, 7);
                    E.tgs(136, 32);

                    // attention (coalesced GQA split-K over key-aligned chunks, then combine with sink + gate)
                    {
                        const uint32_t recent_lo = (pos + 1u > 1024u) ? ((pos + 1u - 1024u) / 64u) : 1u;
                        const uint32_t n_int = recent_lo > 1u ? (recent_lo - 1u) : 0u;
                        const bool use_sparse = global && s->kv_sparse_k > 0 && s->K_bbox[vi] && n_int > s->kv_sparse_k && n_int <= 2048u;
                        if (use_sparse) {
                            const uint32_t blk_stride = (s->kv_cap + 63u) / 64u;
                            const uint32_t want_blks = recent_lo;
                            if (s->kv_bbox_valid[vi] < want_blks) {
                                KvBboxParams bp{s->kv_bbox_valid[vi], want_blks - s->kv_bbox_valid[vi], kv_stride, blk_stride};
                                E.use(k_kv(@"kv_bbox_build", s->kv_fmt));
                                E.b(s->K[vi], 0); E.b(s->K_bbox[vi], 1); E.p(bp, 2);
                                E.tgs2(8, bp.nblks, 32);
                                if (spec_stream) bbox_updates.push_back({vi, want_blks});
                                else s->kv_bbox_valid[vi] = want_blks;
                            }
                            const uint32_t last_blk = pos / 64u;
                            const uint32_t K_sel = std::min<uint32_t>(s->kv_sparse_k, 200u);
                            const uint32_t n_sel = 1u + K_sel + (last_blk - recent_lo + 1u);
                            const uint32_t nch = (n_sel + 3u) / 4u;
                            BboxSelParams sp{recent_lo, last_blk, K_sel, blk_stride, ATT_BBOX_MAX_SEL, 3072u, P_END, 0u};
                            E.use(@"attn_bbox_select");
                            E.b(s->qn, 0); E.b(s->K_bbox[vi], 1); E.b(s->proj, 2); E.b(s->att_sel, 3); E.p(sp, 4);
                            E.tgs2(8, 1, 384);
                            Att2Params ap{pos, 0u, n_sel, ATT_BBOX_MAX_SEL, ATT_CHUNK_GLOBAL, nch, kv_stride, 0u};
                            E.use(k_kv(@"attn_split_sparse", s->kv_fmt));
                            E.b(s->qn, 0); E.b(s->K[vi], 1); E.b(s->V[vi], 2); E.b(s->rel, 3); E.b(s->att_scratch, 4);
                            E.b(s->proj, 5); E.b(s->o, 6); E.p(ap, 7); E.b(s->att_sel, 8);
                            E.tgs2(8, nch, 96);
                            E.use(@"attn_combine");
                            E.b(s->att_scratch, 0); E.b(s->proj, 1); E.b(s->o, 2); E.p(ap, 3);
                            E.tgs(N_HEAD, 128);
                        } else {
                            const uint32_t lo = global ? 0u : (pos >= (uint32_t)WINDOW ? pos - WINDOW + 1 : 0u);
                            const uint32_t ch = global ? ATT_CHUNK_GLOBAL : ATT_CHUNK;
                            const uint32_t c0 = lo / ch, c1 = pos / ch, nch = c1 - c0 + 1u;
                            Att2Params ap{pos, global ? 0u : (uint32_t)RING, lo, c0, ch, nch, kv_stride, 0};
                            E.use(k_kv(@"attn_split", s->kv_fmt));
                            E.b(s->qn, 0); E.b(s->K[vi], 1); E.b(s->V[vi], 2); E.b(s->rel, 3); E.b(s->att_scratch, 4);
                            E.b(s->proj, 5); E.b(s->o, 6); E.p(ap, 7);
                            E.tgs2(8, nch, 96);
                            if (nch > 1) {
                                E.use(@"attn_combine");
                                E.b(s->att_scratch, 0); E.b(s->proj, 1); E.b(s->o, 2); E.p(ap, 3);
                                E.tgs(N_HEAD, 128);
                            }
                        }
                    }

#ifdef INK_HEAD_PROBE
                    if (s->capture_heads) {
                        uint32_t n = N_HEAD * HEAD_DIM;
                        E.use(@"copy_f32");
                        E.b(s->o, 0); E.b(s->head_probe, 1, (vi + 1) * n); E.p(n, 2); E.grid1(n);
                    }
                    if (s->probe_visit == -2) {
                        // Replay a sparse contrast vector in the capture buffer.
                        E.use(@"probe_head");
                        E.b(s->o, 0); E.b(s->head_probe, 1, (vi + 1) * N_HEAD * HEAD_DIM);
                        E.p(s->probe_scale, 2); E.grid1(N_HEAD * HEAD_DIM);
                    } else if (s->probe_visit == (int)vi) {
                        E.use(@"probe_head");
                        E.b(s->o, 0, s->probe_head * HEAD_DIM); E.b(s->head_probe, 1);
                        E.p(s->probe_scale, 2); E.grid1(HEAD_DIM, HEAD_DIM);
                    }
#endif
                    // output projection + post conv + residual (a block boundary starts a new partial sum)
                    {
                        bool ran_ane_out = false;
                        if (use_ane_dec && !(s->lora && s->lora_scale != 0.f && s->lora->L[i].d[LP_OUT].rank) &&
                            s->ane_sdense_dec && !s->ane_sdense_dec->failed.load(std::memory_order_acquire)) {
                            AneStaticDenseCtx *sd = s->ane_sdense_dec;
                            AneQuantXP xp{1u, sd->N, 3072u, 3072u, sd->x_out.stride_b / 2u, 0};
                            E.use(@"ane_pack_x_fp16_t");
                            E.b(s->o, 0); E.buf(sd->x_out.buf, 0, 1); E.p(xp, 2);
                            E.disp(MTLSizeMake((sd->N + 31u) / 32u, (3072u + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                            if (E.e) { [E.e endEncoding]; E.e = nil; }
                            const uint64_t wv = ++sd->ev_val, sv = ++sd->ev_val;
                            [cb encodeSignalEvent:sd->ev value:wv];
                            [cb commit]; inflight_cbs.push_back(cb);
                            bool ok = sd->enqueue_out(i, wv, sv);
                            cb = new_cb(m);
                            if (ok) [cb encodeWaitForEvent:sd->ev value:sv];
                            E.cb = cb; E.e = [cb computeCommandEncoder];
                            visits_in_cb = 0; kicked_run = false;
                            if (ok) {
                                AneScatterP sp{H, 1u, sd->y_out.stride_b / 2u, H, 0u, 0};
                                E.use(@"ane_scatter_y");
                                E.buf(sd->y_out.buf, 0, 0); E.b(s->y, 1); E.p(sp, 2);
                                E.disp(MTLSizeMake((H + 31u) / 32u, 1, 1), MTLSizeMake(32, 8, 1));
                                Cp1Params cp{l.attn_post_conv.off(), sconv, write_slot >= 0 ? 0u : 1u, 0};
                                E.use(@"conv_post_1");
                                E.b(s->y, 0); E.b(cs, 1, s_a); E.b(h, 2); E.b(s->resid, 3); E.buf(m->weights, 0, 4); E.p(cp, 5);
                                E.grid1(H);
                                ran_ane_out = true;
                            }
                        }
                        if (!ran_ane_out) {
                        id<MTLBuffer> xo[3] = {s->o, nil, nil};
                        size_t xz[3] = {0, 0, 0};
                        if (s->lora && s->lora_scale != 0.f && s->lora->L[i].d[LP_OUT].rank) {
                            E.mvs({{&l.out, {0, 0}}}, xo, xz, s->y, 0, 0);
                            E.lora_out(s->lora, s->lora_scale, i, s->o, 0, 3072, s->y, 0, H, s->lora_mid, 1);
                            Cp1Params cp{l.attn_post_conv.off(), sconv, write_slot >= 0 ? 0u : 1u, 0};
                            E.use(@"conv_post_1");
                            E.b(s->y, 0); E.b(cs, 1, s_a); E.b(h, 2); E.b(s->resid, 3); E.buf(m->weights, 0, 4); E.p(cp, 5);
                            E.grid1(H);
                        } else {
                            E.mvs({{&l.out, {0, 0}}}, xo, xz, s->resid, 0, write_slot >= 0 ? 3 : 2, &l.attn_post_conv, sconv,
                                  cs, s_a, h, s->resid);
                        }
                        }
                    }

                    // FFN input: mix (+ norm), or mix + loop controller + norm
                    if (bank) {
                        E.mixk(s->slots, blocks, s->resid, &l.ffn_res_query, 1, s->y, false, -1, {}, RI_FFN);
                        E.ctrl(l, {3}, s->y, {0}, s->msgs, {3}, s->y, {1}, s->low, {RI_FFN}, {RI_MSGS + 3}, {&l.ffn_norm});
                    } else {
                        E.mixk(s->slots, blocks, s->resid, &l.ffn_res_query, 1, s->y, false, -1, {&l.ffn_norm});
                    }

                    // MoE router
                    if (!m->is_dense_unrolled) {
                    E.use(@"mv_f32");
                    uint32_t rc[2] = {m->n_experts[i], (uint32_t)H};
                    E.w(l.router, 0); E.b(ffn_in, 1, ffn_off); E.b(s->router, 2); E.bytes(rc, sizeof rc, 3);
                    E.tgs(64, 64);

                    const uint32_t tk_bits = m->top_k << 16;
                    const bool ts_here = ts.enabled && streamed && m->gpu_slot_of != nil && vi >= ts.v_lo && vi <= ts.v_hi;
                    if (ts_here) {
                        TailSkipPHost tsp{1u | tk_bits, (uint32_t)i, ts.min_rank, ts.cold_only, ts.renorm, ts.max_miss, ts.thr * 8.f, ts.hit_bias};
                        E.use(@"route_group_b_ts");
                        E.b(s->router, 0); E.w(l.router_bias, 1); E.buf(m->gpu_slot_of, 0, 2);
                        E.b(s->b_ids, 3); E.b(s->b_wts, 4); E.b(s->b_counts, 5);
                        E.b(s->b_lists, 6); E.b(s->b_active, 7); E.p(tsp, 8);
                        E.tgs(1, 128);
                        if (spec_stream) {
                            SpecCheckPHost scp{(uint32_t)vi, (uint32_t)i, E.gate_count + 1u, m->top_k};
                            E.use(@"spec_check_cache_b");
                            E.b(s->b_active, 0); E.buf(m->gpu_slot_of, 0, 1);
                            E.b(s->spec_miss, 2); E.b(s->spec_grids, 3); E.b(s->spec_hits, 4); E.p(scp, 5);
                            E.tgs(1, 256);
                        } else {
                            if (!flush_cb(UINT64_MAX)) return -1;
                            const uint32_t *act_ptr = (const uint32_t *)s->b_active.contents;
                            uint64_t wait_val = ensure_experts(m, i, act_ptr, (int)act_ptr[128], slot_map);
                            cb = new_cb(m);
                            if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                            E.cb = cb;
                            if (!E.prof) E.e = [cb computeCommandEncoder];
                        }
                    } else if (streamed) {
                        if (spec_stream) {
                            SpecCheckPHost scp{(uint32_t)vi, (uint32_t)i, E.gate_count + 1u, m->top_k};
                            E.use(@"spec_check_cache");
                            E.b(s->router, 0); E.w(l.router_bias, 1); E.buf(m->gpu_slot_of, 0, 2);
                            E.b(s->spec_miss, 3); E.b(s->spec_grids, 4); E.b(s->spec_hits, 5); E.p(scp, 6);
                            E.tgs(1, 256);
                        } else {
                            uint32_t one = 1u | tk_bits;
                            E.use(@"route_group_b");
                            E.b(s->router, 0); E.w(l.router_bias, 1); E.b(s->b_ids, 2); E.b(s->b_wts, 3); E.b(s->b_counts, 4);
                            E.b(s->b_lists, 5); E.b(s->b_active, 6); E.p(one, 7);
                            E.tgs(1, 128);
                            if (!flush_cb(UINT64_MAX)) return -1;
                            uint64_t wait_val = ensure_experts(m, i, (const uint32_t *)s->b_ids.contents, (int)m->top_k, slot_map);
                            cb = new_cb(m);
                            if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                            E.cb = cb;
                            if (!E.prof) E.e = [cb computeCommandEncoder];
                        }
                    }
                    }
                }
                const int nh = next_h();
                if (m->is_dense_unrolled) {
                    bool ran_ane_ffn = false;
                    if (use_ane_dec && s->ane_dffn_dec && !s->ane_dffn_dec->failed.load(std::memory_order_acquire)) {
                        AneDenseFFNCtx *df = s->ane_dffn_dec;
                        AneQuantXP xp{1u, df->N, H, H, df->x.stride_b / 2u, 0};
                        E.use(@"ane_pack_x_fp16_t");
                        E.b(ffn_in, 0, ffn_off); E.buf(df->x.buf, 0, 1); E.p(xp, 2);
                        E.disp(MTLSizeMake((df->N + 31u) / 32u, (H + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                        if (E.e) { [E.e endEncoding]; E.e = nil; }
                        const uint64_t wv = ++df->ev_val, sv = ++df->ev_val;
                        [cb encodeSignalEvent:df->ev value:wv];
                        [cb commit]; inflight_cbs.push_back(cb);
                        bool ok = df->enqueue_visit(vi, wv, sv);
                        cb = new_cb(m);
                        if (ok) [cb encodeWaitForEvent:df->ev value:sv];
                        E.cb = cb; E.e = [cb computeCommandEncoder];
                        visits_in_cb = 0; kicked_run = false;
                        if (ok) {
                            AneScatterP sp{H, 1u, df->y.stride_b / 2u, H, 0u, 0};
                            E.use(@"ane_scatter_y");
                            E.buf(df->y.buf, 0, 0); E.b(s->y, 1); E.p(sp, 2);
                            E.disp(MTLSizeMake((H + 31u) / 32u, 1, 1), MTLSizeMake(32, 8, 1));
                            Cp1Params cp{l.ffn_post_conv.off(), sconv, 1u, 0};
                            E.use(@"conv_post_1");
                            E.b(s->y, 0); E.b(cs, 1, s_f); E.b(s->resid, 2); E.b(s->hb[nh], 3); E.buf(m->weights, 0, 4); E.p(cp, 5);
                            E.grid1(H);
                            ran_ane_ffn = true;
                        }
                    }
                    if (!ran_ane_ffn) {
                        const uint32_t dff = m->dense_ff;
                        const int p_idx = (i >= LOOP_START && i < LOOP_END) ? m->schedule[vi].pass : 0;
                        id<MTLBuffer> fx[3] = {ffn_in, nil, nil};
                        size_t fxo[3] = {ffn_off, 0, 0};
                        E.mvs({{&l.dense_gate[p_idx], {0, 0}}, {&l.dense_up[p_idx], {0, dff}}}, fx, fxo, s->act, 0);
                        uint32_t swp[4] = {dff, 1u, 2u * dff, m->dense_ffn_softcap ? 1u : 0u};
                        E.use(@"dense_swiglu");
                        E.b(s->act, 0); E.b(s->b_z, 1); E.bytes(swp, sizeof swp, 2);
                        E.disp(MTLSizeMake((dff + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                        id<MTLBuffer> dx[3] = {s->b_z, nil, nil};
                        size_t dxo[3] = {0, 0, 0};
                        E.mvs({{&l.dense_down[p_idx], {0, 0}}}, dx, dxo, s->y, 0, 2, &l.ffn_post_conv, sconv, cs, s_f, s->resid, s->hb[nh]);
                    }
                } else {
                const bool ts_here = ts.enabled && streamed && m->gpu_slot_of != nil && vi >= ts.v_lo && vi <= ts.v_hi;
                const bool rp_moe = m->has_repack_moe;
                const bool has_gu_lora = s->lora && s->lora_scale != 0.f && (s->lora->L[i].gate.rank || s->lora->L[i].up.rank);
                const bool overlap_here = do_hit_overlap && vi == start_vi && streamed && !has_gu_lora;
                if (ts_here) {
                    const uint32_t xts1 = (uint32_t)H;
                    if (overlap_here) {
                        id<MTLCommandBuffer> hit_cb = new_cb(m);
                        Enc HE{m, [hit_cb computeCommandEncoder], hit_cb, nullptr};
                        MoeParams hgp{FF, H, l.gate_up.row_bytes(), m->cache_stride_for(i), 0, 0, 1u};
                        HE.use(k_gate_up_b(l.gate_up.t->type, rp_moe));
                        HE.buf(m->cache_buf_for(i), 0, 0);
                        HE.b(ffn_in, 1, ffn_off); HE.b(s->b_act, 2); HE.p(hgp, 3); HE.b(s->b_counts, 4);
                        HE.b(s->b_lists, 5); HE.b(s->spec_hit_active, 6); HE.p(xts1, 7);
                        HE.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 8);
                        HE.b(s->b_act, 9);
                        HE.tgs2(pending_nhit, k_gate_up_b_y(l.gate_up.t->type, rp_moe, FF), k_gate_up_b_t(l.gate_up.t->type, rp_moe));
                        MoeParams hdp{FF, FF, l.down.row_bytes(), m->cache_stride_for(i), l.ffn_post_conv.off(), sconv, 1u};
                        HE.use(k_down_b(l.down.t->type, rp_moe));
                        HE.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
                        HE.b(s->b_act, 1); HE.b(s->b_z, 2); HE.p(hdp, 3); HE.b(s->b_counts, 4); HE.b(s->b_lists, 5);
                        HE.b(s->spec_hit_active, 6);
                        HE.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 7);
                        HE.tgs2(pending_nhit, k_down_b_y(l.down.t->type, rp_moe, H), k_down_b_thr(m, l.down.t->type, rp_moe));
                        [HE.e endEncoding];
                        [hit_cb commit];
                        inflight_cbs.push_back(hit_cb);
                        if (m->spin_pso && m->spin_buf) {
                            id<MTLCommandBuffer> spin_cb = new_cb(m);
                            id<MTLComputeCommandEncoder> se = [spin_cb computeCommandEncoder];
                            uint32_t sp[2] = {(uint32_t)pending_io_wait, 4000000u};
                            [se setComputePipelineState:m->spin_pso];
                            [se setBuffer:m->spin_buf offset:0 atIndex:0];
                            [se setBytes:sp length:sizeof sp atIndex:1];
                            [se setBuffer:m->spin_buf offset:128 atIndex:2];
                            [se dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                            [se endEncoding];
                            [spin_cb commit];
                        }
                    }
                    id<MTLBuffer> act_list_buf = overlap_here ? s->spec_miss_active : s->b_active;
                    const uint32_t dispatch_act = overlap_here ? pending_nmiss : m->top_k;
                    MoeParams gp{FF, H, l.gate_up.row_bytes(), m->cache_stride_for(i), 0, 0, 1u | (m->top_k << 16)};
                    E.use(k_gate_up_b(l.gate_up.t->type, rp_moe));
                    E.buf(m->cache_buf_for(i), 0, 0);
                    E.b(ffn_in, 1, ffn_off); E.b(s->b_act, 2); E.p(gp, 3); E.b(s->b_counts, 4);
                    E.b(s->b_lists, 5); E.b(act_list_buf, 6); E.p(xts1, 7);
                    if (spec_stream) E.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 8);
                    else E.bytes(slot_map, sizeof slot_map, 8);
                    E.b(s->b_act, 9);
                    E.tgs2(dispatch_act, k_gate_up_b_y(l.gate_up.t->type, rp_moe, FF), k_gate_up_b_t(l.gate_up.t->type, rp_moe));
                    MoeParams dp{FF, FF, l.down.row_bytes(), m->cache_stride_for(i), l.ffn_post_conv.off(), sconv, 1u};
                    E.use(k_down_b(l.down.t->type, rp_moe));
                    E.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
                    E.b(s->b_act, 1); E.b(s->b_z, 2); E.p(dp, 3); E.b(s->b_counts, 4); E.b(s->b_lists, 5); E.b(act_list_buf, 6);
                    if (spec_stream) E.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 7);
                    else E.bytes(slot_map, sizeof slot_map, 7);
                    E.tgs2(dispatch_act, k_down_b_y(l.down.t->type, rp_moe, H), k_down_b_thr(m, l.down.t->type, rp_moe));
                    E.use(@"moe_combine_1");
                    E.b(s->b_z, 0); E.b(s->b_wts, 1); E.b(s->hb[nh], 2); E.p(dp, 3); E.b(cs, 4, s_f); E.b(s->resid, 5);
                    E.buf(m->weights, 0, 6);
                    E.grid1(H);
                } else {
                const bool has_dn_lora = s->lora && s->lora_scale != 0.f && s->lora->L[i].down.rank;
                const bool dn_ov_here = overlap_here && rp_moe && !has_dn_lora &&
                                        pending_hit_mask != 0u && pending_miss_mask != 0u &&
                                        (l.down.t->type == GGUF_TYPE_Q2_0 || l.down.t->type == GGUF_TYPE_IQ4_NL);
                const bool gu_wide = rp_moe && (l.gate_up.t->type == GGUF_TYPE_IQ2_XXS || l.gate_up.t->type == GGUF_TYPE_TQ1_5);
                if (overlap_here) {
                    // Run resident HIT experts immediately in parallel with SsdPool pread of missed experts,
                    // then keep GPU clocks awake until SsdPool finishes.
                    id<MTLCommandBuffer> hit_cb = new_cb(m);
                    Enc HE{m, [hit_cb computeCommandEncoder], hit_cb, nullptr};
                    MoeParams hgp{FF, H, l.gate_up.row_bytes(), m->cache_stride_for(i),
                                  0, 0, 1u | (pending_hit_mask << 8) | (m->top_k << 16)};
                    HE.use(k_gate_up(l.gate_up.t->type, rp_moe));
                    HE.buf(m->cache_buf_for(i), 0, 0);
                    HE.b(ffn_in, 1, ffn_off); HE.b(s->act, 2); HE.p(hgp, 3); HE.b(s->router, 4); HE.w(l.router_bias, 5);
                    HE.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 6);
                    HE.b(s->act, 7);
                    if (gu_wide) HE.tgs2(m->top_k, FF / 64, 256);
                    else HE.tgs(m->top_k * FF / 8, 128);
                    if (dn_ov_here) {
                        MoeParams hdp{FF, FF, l.down.row_bytes(), m->cache_stride_for(i),
                                      l.ffn_post_conv.off(), sconv, 1u | (pending_hit_mask << 8) | (m->top_k << 16)};
                        HE.use(l.down.t->type == GGUF_TYPE_Q2_0 ? @"moe_down_q2_0_rp_z" : @"moe_down_iq4_nl_rp_z");
                        HE.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
                        HE.b(s->act, 1); HE.b(s->b_z, 2); HE.p(hdp, 3); HE.b(s->router, 4); HE.w(l.router_bias, 5);
                        HE.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 6);
                        HE.tgs(H / 8, 128);
                    }
                    [HE.e endEncoding];
                    [hit_cb commit];
                    inflight_cbs.push_back(hit_cb);
                    if (m->spin_pso && m->spin_buf) {
                        id<MTLCommandBuffer> spin_cb = new_cb(m);
                        id<MTLComputeCommandEncoder> se = [spin_cb computeCommandEncoder];
                        uint32_t sp[2] = {(uint32_t)pending_io_wait, 4000000u};
                        [se setComputePipelineState:m->spin_pso];
                        [se setBuffer:m->spin_buf offset:0 atIndex:0];
                        [se setBytes:sp length:sizeof sp atIndex:1];
                        [se setBuffer:m->spin_buf offset:128 atIndex:2];
                        [se dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        [se endEncoding];
                        [spin_cb commit];
                    }
                }
                if (has_gu_lora)
                    E.lora_moe_gu(s->lora, s->lora_scale, i, ffn_in, ffn_off, 0, s->lora_mid, s->lora_gu, 0, s->router, l.router_bias, nil, 0, false, 1);
                MoeParams gp{FF, H, l.gate_up.row_bytes(),
                             streamed ? m->cache_stride_for(i) : (rp_moe ? l.rp_exp_stride : l.gate_up.row_bytes() * l.gate_up.rows()),
                             0, 0, (streamed ? 1u : 0u) | (has_gu_lora ? 2u : 0u) | (overlap_here ? (pending_miss_mask << 8) : 0u) | (m->top_k << 16)};
                E.use(k_gate_up(l.gate_up.t->type, rp_moe));
                if (streamed) E.buf(m->cache_buf_for(i), 0, 0);
                else if (rp_moe) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.gate_up.rp_off, 0);
                else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.gate_up.res_off, 0);
                else E.w(l.gate_up, 0);
                E.b(ffn_in, 1, ffn_off); E.b(s->act, 2); E.p(gp, 3); E.b(s->router, 4); E.w(l.router_bias, 5);
                if (streamed && spec_stream) E.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 6);
                else if (streamed) E.bytes(slot_map, sizeof slot_map, 6);
                else E.p(dummy_slot, 6);
                E.b(has_gu_lora ? s->lora_gu : s->act, 7);
                if (gu_wide) E.tgs2(m->top_k, FF / 64, 256);
                else E.tgs(m->top_k * FF / 8, 128);
                if (dn_ov_here) {
                    MoeParams dp{FF, FF, l.down.row_bytes(), m->cache_stride_for(i),
                                 l.ffn_post_conv.off(), sconv, 1u | (pending_miss_mask << 8) | (m->top_k << 16)};
                    E.use(l.down.t->type == GGUF_TYPE_Q2_0 ? @"moe_down_q2_0_rp_z" : @"moe_down_iq4_nl_rp_z");
                    E.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
                    E.b(s->act, 1); E.b(s->b_z, 2); E.p(dp, 3); E.b(s->router, 4); E.w(l.router_bias, 5);
                    if (spec_stream) E.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 6);
                    else E.bytes(slot_map, sizeof slot_map, 6);
                    const bool dn_wide = rp_moe && (l.down.t->type == GGUF_TYPE_TQ1_5);
                if (dn_wide) E.tgs(H / 32, 256);
                else E.tgs(H / 8, 128);
                    E.use(@"moe_combine_1_r");
                    E.b(s->b_z, 0); E.b(s->router, 1); E.w(l.router_bias, 2); E.b(s->hb[nh], 3);
                    E.p(dp, 4); E.b(cs, 5, s_f); E.b(s->resid, 6); E.buf(m->weights, 0, 7);
                    E.tgs((H + 127u) / 128u, 128);
                } else if (rp_moe && l.down.t->type == GGUF_TYPE_TQ1_5) {
                    MoeParams dp{FF, FF, l.down.row_bytes(),
                                 streamed ? m->cache_stride_for(i) : l.rp_exp_stride,
                                 l.ffn_post_conv.off(), sconv, (streamed ? 1u : 0u) | (m->top_k << 16)};
                    E.use(@"moe_down_tq15_rp_z");
                    if (streamed) E.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
                    else E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.down.rp_off, 0);
                    E.b(s->act, 1); E.b(s->b_z, 2); E.p(dp, 3); E.b(s->router, 4); E.w(l.router_bias, 5);
                    if (streamed && spec_stream) E.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 6);
                    else if (streamed) E.bytes(slot_map, sizeof slot_map, 6);
                    else E.p(dummy_slot, 6);
                    E.tgs2(m->top_k, H / 64, 256);
                    E.use(@"moe_combine_1_r");
                    E.b(s->b_z, 0); E.b(s->router, 1); E.w(l.router_bias, 2); E.b(s->hb[nh], 3);
                    E.p(dp, 4); E.b(cs, 5, s_f); E.b(s->resid, 6); E.buf(m->weights, 0, 7);
                    E.tgs((H + 127u) / 128u, 128);
                    if (has_dn_lora)
                        E.lora_moe_dn_dec(s->lora, s->lora_scale, i, s->act, s->lora_mid, s->hb[nh], cs, s_f, s->router, l.router_bias, l.ffn_post_conv.off(), sconv);
                } else {
                MoeParams dp{FF, FF, l.down.row_bytes(),
                             streamed ? m->cache_stride_for(i) : (rp_moe ? l.rp_exp_stride : l.down.row_bytes() * l.down.rows()),
                             l.ffn_post_conv.off(), sconv, (streamed ? 1u : 0u) | (m->top_k << 16)};
                E.use(k_down(l.down.t->type, rp_moe));
                if (streamed) E.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
                else if (rp_moe) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.down.rp_off, 0);
                else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.down.res_off, 0);
                else E.w(l.down, 0);
                E.b(s->act, 1); E.b(s->hb[nh], 2); E.p(dp, 3); E.b(s->router, 4); E.w(l.router_bias, 5);
                E.b(cs, 6, s_f); E.b(s->resid, 7);
                E.buf(m->weights, 0, 8);
                if (streamed && spec_stream) E.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 9);
                else if (streamed) E.bytes(slot_map, sizeof slot_map, 9);
                else E.p(dummy_slot, 9);
                E.tgs(H / 8, 128);
                if (has_dn_lora)
                    E.lora_moe_dn_dec(s->lora, s->lora_scale, i, s->act, s->lora_mid, s->hb[nh], cs, s_f, s->router, l.router_bias, l.ffn_post_conv.off(), sconv);
                }
                }
                }
                cur = nh;
                if (s->dr && (vi == DTAP0 || vi == DTAP1 || vi == DTAP2)) dspark_tap(E, s, s->hb[cur], H, vi == DTAP0 ? 0 : vi == DTAP1 ? 1 : 2, 1);
                static const int stop_after = getenv("INK_DEBUG_STOP") ? atoi(getenv("INK_DEBUG_STOP")) : -1;
                if (stop_after >= 0 && (int)vi == stop_after) break;
                if (s->debug) {
                    E.use(@"copy_f32");
                    uint32_t n = H;
                    E.b(s->hb[cur], 0); E.b(s->debug, 1, vi * H); E.p(n, 2); E.grid1(H);
                }
                visits_in_cb++;
                if (!spec_stream && !E.prof && split_k > 0 && !kicked_run && visits_in_cb >= split_k &&
                    vi + 4 < m->schedule.size() && m->L[m->schedule[vi + 1].layer].pinned)
                    kick_cb();
            }

            // output: mix + norm, lm_head + softcap (or greedy-only argmax / 2-bit shortlist)
            E.mixk(s->slots, blocks, s->hb[cur], &m->out_res_query, 1, s->y, false, -1, {&m->out_norm});
            if ((use_shortlist || screen_samp) && m->lm_q2_buf) {
                if (m->stream_lm_head) {
                    E.lm_head_shortlist_decode(s->y, 0, s->logits, s->lm_part, s->lm_cand_buf, s->argmax_tok, s->lm_x_shared);
                } else {
                    if (spec_stream) {
                        id<MTLBuffer> saved_gate = E.gate_buf; E.gate_buf = nil;
                        uint32_t one_L = 1u;
                        E.use(@"spec_zero_u3_if_miss");
                        E.b(s->b_z, 0); E.b(s->spec_miss, 1); E.p(one_L, 2);
                        E.tgs(1, 32);
                        E.gate_buf = saved_gate;
                    }
                    E.lm_head_shortlist_decode(s->y, 0, s->logits, s->lm_part, s->b_z, s->argmax_tok);
                }
            } else if (!m->stream_lm_head) {
                uint32_t nparts = E.lm_head_decode(s->y, 0, s->logits, s->lm_part, (!samp_cfg && s->greedy_only) ? 4u : 1u);
                E.use(@"lm_argmax");
                E.b(s->lm_part, 0); E.b(s->argmax_tok, 1); E.p(nparts, 2);
                E.tgs(1, 1024);
            }
            if (samp_cfg && !m->stream_lm_head) {
                encode_samp_laws(E, s, s->logits, 0, INK_VOCAB, 1, s->samp_law, 0, samp_cfg, pos + 1u, 10u, s->samp_out, 0, true);
            }
            if (s->dr) { dspark_tap(E, s, s->y, H, 3, 1); dspark_inject(E, s, 1, pos); }

            if (spec_stream) {
                sm_hdr->total_disps = E.gate_count;
                E.gate_buf = nil;
                if (pending_io_wait > 0 && cpu_io_wait && m->ssd_pool) {
                    m->ssd_pool->wait_val(pending_io_wait);
                }
                pending_io_wait = 0;
            }
            double t_enc_done = timing ? SsdPool::mono_s() : 0.0;
            if (!flush_cb(UINT64_MAX)) return -1;
            double t_wait_done = timing ? SsdPool::mono_s() : 0.0;
            if (timing) { st_enc += t_enc_done - t_iter0; st_wait += t_wait_done - t_enc_done; }
            if (!spec_stream) break;

            const size_t done_vi = sm_hdr->missed ? (size_t)sm_hdr->visit : m->schedule.size();
            for (const auto &bu : bbox_updates) if (bu.first <= done_vi) s->kv_bbox_valid[bu.first] = bu.second;
            apply_spec_hits(m, start_vi, done_vi, (const uint32_t *)s->spec_hits.contents);
            if (!sm_hdr->missed) break;
            st_restarts++;
            double t_ens0 = timing ? SsdPool::mono_s() : 0.0;
            const bool miss_was_ts = ts.enabled && m->gpu_slot_of != nil && sm_hdr->visit >= ts.v_lo && sm_hdr->visit <= ts.v_hi;
            pending_hit_mask = 0u; pending_miss_mask = 0u;
            publish_early_reads(m, (int)sm_hdr->layer, miss_was_ts ? (const uint32_t *)s->b_active.contents : sm_hdr->ids,
                                miss_was_ts ? (int)sm_hdr->n_ids : (int)std::min<uint32_t>(sm_hdr->n_ids, 8u));
            pending_nhit = 0u; pending_nmiss = 0u;
            uint32_t dummy_sm[128];
            if (miss_was_ts) {
                const uint32_t *act_ptr = (const uint32_t *)s->b_active.contents;
                if (s->spec_hit_active && s->spec_miss_active) {
                    uint32_t *h_dst = (uint32_t *)s->spec_hit_active.contents;
                    uint32_t *m_dst = (uint32_t *)s->spec_miss_active.contents;
                    for (uint32_t k = 0; k < sm_hdr->n_ids; k++) {
                        uint32_t eid = act_ptr[k];
                        if (eid < 128u && m->slot_of[sm_hdr->layer][eid] >= 0) h_dst[pending_nhit++] = eid;
                        else m_dst[pending_nmiss++] = eid;
                    }
                    h_dst[128] = pending_nhit;
                    m_dst[128] = pending_nmiss;
                }
                pending_io_wait = ensure_experts(m, (int)sm_hdr->layer, act_ptr, (int)sm_hdr->n_ids, dummy_sm);
            } else {
                // spec_check_cache writes only the routed IDs, so entries past top_k are stale.
                const uint32_t routed = std::min<uint32_t>(sm_hdr->n_ids, 8u);
                for (uint32_t k = 0; k < routed; k++) {
                    uint32_t eid = sm_hdr->ids[k];
                    if (eid < 128u && m->slot_of[sm_hdr->layer][eid] >= 0) pending_hit_mask |= (1u << k);
                    else pending_miss_mask |= (1u << k);
                }
                pending_io_wait = ensure_experts(m, (int)sm_hdr->layer, sm_hdr->ids, (int)routed, dummy_sm);
            }
            if (timing) st_ens += SsdPool::mono_s() - t_ens0;
            start_vi = (size_t)sm_hdr->visit;
            resume_moe = true;
        }
        double t_lm0 = timing ? SsdPool::mono_s() : 0.0;
        if (m->stream_lm_head) {
            if (use_shortlist && m->lm_q2_buf) {
                if (!finish_streamed_lm_argmax(s, 1u)) { snprintf(err, errlen, "pread failed in streamed lm_head decode"); return -1; }
            } else {
                const bool ok = !samp_cfg && s->greedy_only
                    ? run_streamed_lm_head_full_decode(s, s->y, 0, s->logits, 4u, &gpu_total, err, errlen)
                    : streamed_lm_sampling_logits(s, s->y, H, 1u, screen_samp && m->lm_q2_buf, samp_cfg ? sampling_window(samp_cfg) : s->screen_window, &gpu_total, err, errlen);
                if (!ok) return -1;
                if (samp_cfg) {
                    id<MTLCommandBuffer> scb = new_cb(m);
                    Enc SE{m, [scb computeCommandEncoder], scb, nullptr};
                    encode_samp_laws(SE, s, s->logits, 0, INK_VOCAB, 1, s->samp_law, 0, samp_cfg, pos + 1u, 10u, s->samp_out, 0, true);
                    [SE.e endEncoding]; [scb commit]; [scb waitUntilCompleted];
                    if (scb.status != MTLCommandBufferStatusCompleted) { snprintf(err, errlen, "GPU error in streamed decode sample"); return -1; }
                    gpu_total += scb.GPUEndTime - scb.GPUStartTime;
                }
            }
        }
        if (timing) {
            st_lm += SsdPool::mono_s() - t_lm0;
            st_gpu += gpu_total;
            st_misses += m->stat_misses - miss0; st_early += m->stat_early - early0;
            st_toks++;
            if (st_toks % 64 == 0) {
                double io_s = m->ssd_pool ? m->ssd_pool->total_io_s : 0.0;
                uint64_t io_b = m->ssd_pool ? m->ssd_pool->total_batches : 0;
                fprintf(stderr, "[timing %llu tok] restarts=%.1f/tok enc=%.2fms wait=%.2fms gpu=%.2fms ssd_io=%.2fms (%llu batches) ens=%.2fms lm_cpu=%.2fms misses=%.1f/tok early=%.1f/tok\n",
                        (unsigned long long)st_toks, (double)st_restarts / st_toks,
                        st_enc * 1e3 / st_toks, st_wait * 1e3 / st_toks, st_gpu * 1e3 / st_toks,
                        io_s * 1e3 / st_toks, (unsigned long long)io_b, st_ens * 1e3 / st_toks, st_lm * 1e3 / st_toks,
                        (double)st_misses / st_toks, (double)st_early / st_toks);
            }
        }
        s->gpu_seconds = gpu_total;
        s->pos++;
        s->tok_hist.push_back(token);
        if (samp_cfg && out_tok) *out_tok = ((const int32_t *)s->samp_out.contents)[0];
    }
    return 0;
}

int ink_decode(ink_session *s, int32_t token, char *err, size_t errlen) {
    return decode_impl(s, token, nullptr, nullptr, err, errlen);
}

int ink_decode_sample(ink_session *s, int32_t token, const ink_sample_cfg *cfg, int32_t *out_tok,
                      char *err, size_t errlen) {
    if (!cfg || !out_tok) { snprintf(err, errlen, "null sample cfg or out_tok"); return -1; }
    return decode_impl(s, token, cfg, out_tok, err, errlen);
}

int ink_sample_last(ink_session *s, const ink_sample_cfg *cfg, int32_t *out_tok, char *err, size_t errlen) {
    if (!s || !cfg || !out_tok) { snprintf(err, errlen, "null session/cfg/out_tok"); return -1; }
    if (!ensure_samp_bufs(s, err, errlen)) return -1;
    ink_model *m = s->m;
    @autoreleasepool {
        static const bool profiling = getenv("INK_PROFILE") != nullptr;
        const bool use_mtl4 = m->has_mtl4 && !profiling;
        id<MTLCommandBuffer> cb = use_mtl4 ? nil : new_cb(m);
        Enc E{m, nil, cb, nullptr};
        if (use_mtl4) E.begin_mtl4(s);
        else E.e = [cb computeCommandEncoder];
        encode_samp_laws(E, s, s->logits, 0, INK_VOCAB, 1, s->samp_law, 0, cfg, (uint32_t)s->pos, 10u, s->samp_out, 0, true);
        if (use_mtl4) {
            if (!E.commit_mtl4(nullptr, err, errlen)) return -1;
        } else {
            [E.e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                snprintf(err, errlen, "GPU error in ink_sample_last");
                return -1;
            }
        }
        *out_tok = ((const int32_t *)s->samp_out.contents)[0];
    }
    return 0;
}

// ------------------------------------------------------------------ batched forward

// Runs up to MAXB tokens through the model in one pass, starting at the session position.
// When `parent != nullptr`, tokens form a rooted tree (`parent[0] == -1`, `0 <= parent[t] < t`).
static int forward_impl(ink_session *s, const int32_t *tokens, const int32_t *parent, int n,
                        const ink_sample_cfg *samp_cfg, int ratio_mode, int32_t *out_accepted, int32_t *out_next_tok,
                        char *err, size_t errlen) {
    ink_model *m = s->m;
    if (n < 1 || n > MAXB) { snprintf(err, errlen, "batch of %d tokens (1..%d)", n, MAXB); return -1; }
    if (s->pos + n > s->max_ctx) { snprintf(err, errlen, "context full (%d)", s->max_ctx); return -1; }
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= VOCAB_REAL) { snprintf(err, errlen, "token %d out of range", tokens[i]); return -1; }
    const bool is_tree = parent != nullptr;
    // Wide SG projections round differently from single-token decode. Avoid
    // changing the greedy target when a Neo verification tree reaches six rows.
    // Streamed models need this too, or drafting changes their greedy output.
    const bool neo_verify = is_tree && s->greedy_only && neo_tq15_model(m);
    // Only specialize widths with repeatable savings on the A18 Pro. Pipeline
    // availability also covers devices with a smaller threadgroup memory limit.
    NSString *q3_tree = nil;
    if (neo_verify && m->repack_dense_fmt == 3 && s->b_xh && m->pso[@"q3_prepare_tree"]) {
        if (n == 2) q3_tree = @"q3_tree_2";
        if (n == 3) q3_tree = @"q3_tree_3";
        if (n == 4) q3_tree = @"q3_tree_4";
        if (n == 5) q3_tree = @"q3_tree_5";
        if (n == 6) q3_tree = @"q3_tree_6";
        if (n == 7) q3_tree = @"q3_tree_7";
        if (n == 8) q3_tree = @"q3_tree_8";
    }
    uint32_t t_depth[16] = {0}, t_mask[16] = {0}, t_anc[16] = {0};
    if (is_tree) {
        if (parent[0] != -1) { snprintf(err, errlen, "tree root parent[0] must be -1"); return -1; }
        t_depth[0] = 0; t_mask[0] = 1u; t_anc[0] = 0u | (1u << 8) | (2u << 16);
        for (int t = 1; t < n; t++) {
            int p = parent[t];
            if (p < 0 || p >= t) { snprintf(err, errlen, "invalid tree parent[%d]=%d", t, p); return -1; }
            t_depth[t] = t_depth[p] + 1u;
            t_mask[t] = t_mask[p] | (1u << (uint32_t)t);
            uint32_t i1 = 3u + (uint32_t)p;
            uint32_t i2 = (parent[p] >= 0) ? (3u + (uint32_t)parent[p]) : 2u;
            uint32_t i3 = (i2 >= 3u) ? ((parent[i2 - 3u] >= 0) ? (3u + (uint32_t)parent[i2 - 3u]) : 2u) : (i2 - 1u);
            t_anc[t] = i3 | (i2 << 8) | (i1 << 16);
        }
    }
    if (!ensure_kv_cap(s, (uint32_t)(s->pos + n), (uint32_t)n, err, errlen)) return -1;
    if (samp_cfg && !ensure_samp_bufs(s, err, errlen)) return -1;
    if (samp_cfg && ratio_mode && (!s->dr || !s->d_lg)) {
        snprintf(err, errlen, "ratio_mode verification requires an attached drafter");
        return -1;
    }
    static const bool force_shortlist_b = getenv("INK_LM_SHORTLIST") != nullptr;
    const bool ok_lm_b = m->lm_head.t->type == GGUF_TYPE_Q6_K || m->lm_head.t->type == GGUF_TYPE_Q8_0;
    const bool use_shortlist_b = !samp_cfg && n <= MAXB && (s->greedy_only || force_shortlist_b) && ok_lm_b && !getenv("INK_NO_LM_SHORTLIST");
    const bool screen_samp = !use_shortlist_b && m->stream_lm_head && ok_lm_b && (samp_cfg || s->screen_window > 0.f) && !getenv("INK_NO_LM_SHORTLIST");
    if ((use_shortlist_b || screen_samp) && !m->lm_q2_buf) ensure_lm_q2(m);
    @autoreleasepool {
        const uint32_t L = (uint32_t)n, pos = (uint32_t)s->pos, B = MAXB;
        memcpy(s->b_tokens.contents, tokens, n * sizeof(int32_t));
        static const bool profiling = getenv("INK_PROFILE") != nullptr;
        static const bool no_spec_stream = getenv("INK_NO_SPEC_STREAM") != nullptr;
        const bool spec_stream = m->streaming && !profiling && !no_spec_stream &&
                                 m->gpu_slot_of && s->spec_grids && s->spec_miss && s->spec_hits;
        const char *ane_dec_env = getenv("INK_ANE_DECODE");
        const bool ane_dec_want = m->is_dense_unrolled && !profiling && !m->streaming && L <= 16u &&
                                  (ane_dec_env != nullptr && strcmp(ane_dec_env, "0") != 0);
        const bool use_ane_dec = ane_dec_want && ensure_ane_decode_dense(s, L);
        const bool use_mtl4 = m->has_mtl4 && !m->streaming && !profiling && !use_ane_dec;
        id<MTLCommandBuffer> cb = (use_mtl4 || spec_stream) ? nil : new_cb(m);
        Profiler prof;
        Enc E{m, nil, cb, nullptr};
        if (use_mtl4 && !spec_stream) {
            E.begin_mtl4(s);
        } else if (profiling) {
            if (!ensure_profiler(s, err, errlen)) return -1;
            prof.samples = s->samples;
            E.prof = &prof;
        } else if (!spec_stream) {
            E.e = [cb computeCommandEncoder];
        }
        E.rinv = s->b_rinv; E.xh = s->b_xh;
        auto W0 = [&](int idx) { E.buf(m->weights, 0, idx); };
        const float sconv = 1.f / sqrtf(5.f), dconv = 1.f / sqrtf(9.f);
        const uint32_t S4 = 4 * H;    // token stride of the [L][4][H] buffers

        auto mixb = [&](const std::vector<int> &idx, id<MTLBuffer> partial, const T *query, uint32_t nq, id<MTLBuffer> out,
                        bool raw, int write_slot, std::initializer_list<const T *> norms, uint32_t rbase, bool bar = true) {
            MixbParams pr{(uint32_t)idx.size(), nq, raw ? 1u : 0u, write_slot, norms.size() ? 1u : 0u, {0}, {0}, rbase, B};
            for (size_t k = 0; k < idx.size(); k++) pr.idx[k] = (uint32_t)idx[k];
            int k = 0;
            for (const T *nw : norms) pr.norm_off[k++] = nw->off();
            E.use(@"mixk_b");
            E.b(s->b_slots, 0); E.b(partial, 1);
            if (query) E.w(*query, 2); else E.b(partial, 2);
            E.b(out, 3); E.p(pr, 4); W0(5); E.b(s->b_rinv, 6);
            E.tgs2(nq, L, 576, bar);
        };
        auto ctrlb = [&](const Layer &l, std::initializer_list<int> which, id<MTLBuffer> X, std::initializer_list<uint32_t> xrows,
                         std::initializer_list<uint32_t> mrows, id<MTLBuffer> out, std::initializer_list<uint32_t> orows,
                         std::initializer_list<uint32_t> xinv, std::initializer_list<uint32_t> minv,
                         std::initializer_list<const T *> norms) {
            CtrlbParams pr{};
            for (int c : which) {
                pr.down_off[pr.nslot] = l.ctrl_down[c].off(); pr.gain_off[pr.nslot] = l.ctrl_gain[c].off();
                pr.forget_off[pr.nslot] = l.ctrl_forget[c].off(); pr.nslot++;
            }
            int k = 0; for (uint32_t r : xrows) pr.xrow[k++] = r;
            k = 0; for (uint32_t r : mrows) pr.mrow[k++] = r;
            k = 0; for (uint32_t r : orows) pr.orow[k++] = r;
            k = 0; for (uint32_t r : xinv) pr.xinv[k++] = r;
            k = 0; for (uint32_t r : minv) pr.minv[k++] = r;
            k = 0; for (const T *nw : norms) pr.norm_off[k++] = nw->off();
            pr.xts = S4; pr.mts = S4; pr.ots = S4;
            E.use(@"ctrl_down_b");
            W0(0); E.b(X, 1); E.b(s->b_msgs, 2); E.b(s->b_low, 3); E.p(pr, 4); E.b(s->b_rinv, 5);
            E.tgs2(pr.nslot * 64, L, 32);
            E.use(@"ctrl_up_b");
            W0(0); E.b(X, 1); E.b(s->b_msgs, 2); E.b(s->b_low, 3); E.b(out, 4); E.p(pr, 5);
            E.tgs3((H + 63) / 64, pr.nslot, L, 128);
            NormsbParams np{};
            for (uint32_t j = 0; j < pr.nslot; j++) { np.row[j] = pr.orow[j]; np.norm_off[j] = pr.norm_off[j]; }
            np.tstride = S4;
            E.use(@"norm_rows_b");
            E.b(out, 0); W0(1); E.p(np, 2);
            E.tgs2(pr.nslot, L, 576);
        };
        // segmented matmul over the batch; inputs (buffer, float offset, token stride)
        struct In { id<MTLBuffer> b; size_t off; uint32_t ts; };
        auto mvsb = [&](std::initializer_list<std::pair<const T *, std::pair<uint32_t, uint32_t>>> segs, const In (&x)[3],
                        id<MTLBuffer> y, uint32_t yts, uint32_t ep, const T *conv = nullptr, float scale = 0,
                        id<MTLBuffer> state = nil, size_t soff = 0, id<MTLBuffer> resid = nil, id<MTLBuffer> yout = nil,
                        id<MTLBuffer> hist = nil, size_t hoff = 0) {
            MvsbParams pr{};
            uint32_t row = 0;
            bool use_rp = m->has_repack_dense && (ep == 0 || ep == 2 || ep == 3);
            for (auto &sg : segs) {
                const T &tt = *sg.first;
                if (tt.rp_off == UINT64_MAX || tt.rows() % 4 != 0 || tt.cols() % 256 != 0) use_rp = false;
            }
            for (auto &sg : segs) {           // segments start on 16-row boundaries (one input per threadgroup)
                const T &tt = *sg.first;
                pr.seg[pr.nseg++] = Seg{row, (uint32_t)tt.rows(), sg.second.first, sg.second.second, use_rp ? tt.rp_off : tt.off()};
                row += ((uint32_t)tt.rows() + 15) / 16 * 16;
                pr.cols = (uint32_t)tt.cols(); pr.row_bytes = tt.row_bytes();
            }
            pr.total_rows = row; pr.ep = ep; pr.ep_scale = scale; pr.ep_conv_off = conv ? conv->off() : 0; pr.L = L;
            for (int k = 0; k < 3; k++) pr.xts[k] = x[k].ts;
            pr.yts = yts;
            if (is_tree) { pr.is_tree = 1u; memcpy(pr.anc, t_anc, sizeof t_anc); }
            if (use_rp && dense_rotated(m->repack_dense_fmt)) {
                const T *ts[8] = {};
                uint32_t k = 0;
                for (auto &sg : segs) ts[k++] = sg.first;
                const Enc::RotIn in[3] = {{x[0].b, x[0].off, x[0].ts}, {x[1].b, x[1].off, x[1].ts}, {x[2].b, x[2].off, x[2].ts}};
                if (ep == 0 || L <= 8) {
                    E.rot_mv(ts, pr, in, y, 0, state, soff, resid, yout, hist, hoff);
                } else {
                    pr.ep = 0; pr.yts = H;
                    E.rot_mv(ts, pr, in, s->b_y, 0, nil, 0, nil, nil, nil, 0);
                    CpbParams cp{conv->off(), scale, ep == 3 ? 0u : 1u, L, is_tree ? 1u : 0u, H, 0u, {0}};
                    if (is_tree) memcpy(cp.anc, t_anc, sizeof t_anc);
                    E.use(@"conv_post_b");
                    E.b(s->b_y, 0); E.b(state, 1, soff); E.b(resid, 2); E.b(yout, 3); W0(4); E.b(hist, 5, hoff); E.p(cp, 6);
                    E.grid1(H);
                }
                return;
            }
            const uint32_t tg_rows = L <= 4 ? 16 : 8;
            static const bool no_target_tf = getenv("INK_NO_TARGET_TF") != nullptr;
            const bool use_sg_gemm = !m->has_neural_accel;
            static const int tf_min_l_env = getenv("INK_TARGET_TF_MINL") ? atoi(getenv("INK_TARGET_TF_MINL")) : 0;
            const int tf_min_l = tf_min_l_env > 0 ? tf_min_l_env : (use_sg_gemm ? 6 : 4);
            if (use_rp && !no_target_tf && (!neo_verify || tf_min_l_env > 0) &&
                (int)L >= tf_min_l && L <= 16u && s->b_xh && s->b_xs) {
                // Deduplicate up to 3 input slots and convert to half + per-32-group sum concurrently.
                uint32_t slot_map[3] = {0, 0, 0};
                bool used_in[3] = {false, false, false};
                for (auto &sg : segs) used_in[sg.second.first] = true;
                uint32_t n_prep = 0;
                uint32_t cols = pr.cols;
                const bool old_bar = E.auto_barrier;
                E.auto_barrier = false;
                for (uint32_t k = 0; k < 3; k++) {
                    if (!used_in[k] || !x[k].b) continue;
                    int dup = -1;
                    for (uint32_t j = 0; j < k; j++) {
                        if (used_in[j] && x[j].b == x[k].b && x[j].off == x[k].off && x[j].ts == x[k].ts) { dup = (int)slot_map[j]; break; }
                    }
                    if (dup >= 0) { slot_map[k] = (uint32_t)dup; continue; }
                    slot_map[k] = n_prep;
                    uint32_t pp[4] = {cols, L, x[k].ts, 0u};
                    E.use(@"mvsb_prep_xh");
                    E.b(x[k].b, 0, x[k].off);
                    E.buf(s->b_xh, (size_t)n_prep * 16u * 3072u * 2u, 1);
                    E.b(s->b_xs, 2, (size_t)n_prep * 96u * 16u);
                    E.bytes(pp, sizeof pp, 3);
                    E.tgs2(cols / 32u, L, 32, false);
                    n_prep++;
                }
                E.auto_barrier = old_bar;
                if (old_bar) E.barrier();

                PsegParams tp{};
                tp.ntok = L; tp.cols = cols; tp.yts = (ep == 0) ? yts : H;
                uint32_t row32 = 0;
                for (auto &sg : segs) {
                    const T &tt = *sg.first;
                    tp.seg[tp.nseg++] = Seg{row32, (uint32_t)tt.rows(), slot_map[sg.second.first], sg.second.second, tt.rp_off};
                    row32 += ((uint32_t)tt.rows() + 31u) / 32u * 32u;
                }
                id<MTLBuffer> dst_y = (ep == 0) ? y : s->b_y;
                if (use_sg_gemm) {
                    E.use(m->repack_dense_fmt == 3 ? @"mvs_b_sg_q3" : m->repack_dense_fmt == 2 ? @"mvs_b_sg_q4" : m->repack_dense_fmt == 1 ? @"mvs_b_sg_q6" : @"mvs_b_sg_q8");
                } else {
                    E.use(m->repack_dense_fmt == 3 ? @"mvs_b_tf_q3" : m->repack_dense_fmt == 2 ? @"mvs_b_tf_q4" : m->repack_dense_fmt == 1 ? @"mvs_b_tf_q6" : @"mvs_b_tf_q8");
                }
                E.buf(m->dense_repack_buf, 0, 0);
                for (uint32_t k = 0; k < 3; k++) {
                    uint32_t sk = k < n_prep ? k : 0u;
                    E.buf(s->b_xh, (size_t)sk * 16u * 3072u * 2u, 1 + k);
                    E.b(s->b_xs, 6 + k, (size_t)sk * 96u * 16u);
                }
                E.b(dst_y, 4); E.p(tp, 5);
                E.tgs2(row32 / 32u, use_sg_gemm ? ((L + 7u) / 8u) : 1u, use_sg_gemm ? 128u : 256u);
                if (ep == 2 || ep == 3) {
                    CpbParams cp{conv->off(), scale, ep == 3 ? 0u : 1u, L, is_tree ? 1u : 0u, H, 0u, {0}};
                    if (is_tree) memcpy(cp.anc, t_anc, sizeof t_anc);
                    E.use(@"conv_post_b");
                    E.b(s->b_y, 0); E.b(state, 1, soff); E.b(resid, 2); E.b(yout, 3); W0(4); E.b(hist, 5, hoff); E.p(cp, 6);
                    E.grid1(H);
                }
                return;
            }
            if (use_rp) {
                // Reuse the dense scratch buffer for Q3Input blocks (two half4s
                // and one float per lane). Each used input is prepared once.
                const size_t slot_bytes = (pr.cols / 256u) * L * 32u * (8u * sizeof(uint16_t) + sizeof(float));
                const bool prepare = q3_tree && 3 * slot_bytes <= s->b_xh.length;
                size_t offsets[3] = {};
                if (prepare) {
                    for (uint32_t k = 0; k < 3; ++k) {
                        if (!x[k].b) continue;
                        if (k && x[k].b == x[0].b && x[k].off == x[0].off && x[k].ts == x[0].ts) continue;
                        offsets[k] = slot_bytes * k;
                        E.use(@"q3_prepare_tree");
                        E.b(x[k].b, 0, x[k].off); E.buf(s->b_xh, offsets[k], 1); E.p(x[k].ts, 2);
                        E.tgs2(pr.cols / 256u, L, 32);
                    }
                }
                E.use(prepare ? q3_tree : k_mvs_b_rp(m->repack_dense_fmt, L));
                E.buf(m->dense_repack_buf, 0, 0);
                for (int k = 0; k < 3; k++) {
                    if (prepare) E.buf(s->b_xh, offsets[k], 1 + k);
                    else E.b(x[k].b ? x[k].b : y, 1 + k, x[k].off);
                }
                E.b(y, 4); E.b(state ? state : y, 5, soff); E.b(resid ? resid : y, 6); E.b(yout ? yout : y, 7);
                E.p(pr, 8); E.b(hist ? hist : y, 9, hoff);
                W0(10);
                // Four SIMD groups per threadgroup. Match the rows per group in Q3_TREE.
                E.tgs(row / (prepare && (L == 7 || L == 8) ? 4u : tg_rows), 128);
                return;
            }
            E.use(L <= 4 ? @"mvs_b_4" : L <= 8 ? @"mvs_b_8" : @"mvs_b_16");
            W0(0);
            for (int k = 0; k < 3; k++) E.b(x[k].b ? x[k].b : y, 1 + k, x[k].off);
            E.b(y, 4); E.b(state ? state : y, 5, soff); E.b(resid ? resid : y, 6); E.b(yout ? yout : y, 7);
            E.p(pr, 8); E.b(hist ? hist : y, 9, hoff);
            E.tgs(row / tg_rows, 128);
        };

        int cur = 0, prelude = -1, bankb = -1;
        auto next_h = [&]() { for (int k = 0; k < 4; k++) if (k != cur && k != prelude && k != bankb) return k; return -1; };

        double gpu_total = 0.0;
        std::vector<id<MTLCommandBuffer>> inflight_cbs;
        int visits_in_cb = 0;
        bool kicked_run = false;
        const int split_k = cb_split_visits();
        auto kick_cb = [&]() {
            if (use_mtl4) { E.kick_mtl4(s); visits_in_cb = 0; kicked_run = true; return; }
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            inflight_cbs.push_back(cb);
            cb = new_cb(m);
            E.cb = cb;
            if (!E.prof) E.e = [cb computeCommandEncoder];
            visits_in_cb = 0;
            kicked_run = true;
        };
        auto flush_cb = [&](uint64_t wait_val) -> bool {
            if (use_mtl4) {
                double fg = 0.0;
                if (!E.commit_mtl4(&fg, err, errlen)) return false;
                gpu_total += fg;
                s->gpu_seconds = gpu_total;
                for (auto &cs_slot : m->cache) cs_slot.gpu_done = 0;
                visits_in_cb = 0;
                kicked_run = false;
                return true;
            }
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            [cb waitUntilCompleted];
            inflight_cbs.push_back(cb);
            double flush_gpu = 0.0;
            for (id<MTLCommandBuffer> c : inflight_cbs) {
                if (c.status != MTLCommandBufferStatusCompleted) {
                    snprintf(err, errlen, "GPU error: %s", c.error.localizedDescription.UTF8String ?: "unknown");
                    return false;
                }
                flush_gpu += c.GPUEndTime - c.GPUStartTime;
            }
            gpu_total += flush_gpu;
            s->gpu_seconds = gpu_total;
            inflight_cbs.clear();
            if (s->ane_sdense_dec) s->ane_sdense_dec->wait_idle();
            if (s->ane_dffn_dec) s->ane_dffn_dec->wait_idle();
            for (auto &cs_slot : m->cache) cs_slot.gpu_done = 0;
            visits_in_cb = 0;
            kicked_run = false;
            if (E.prof) { record_profile(s, prof, flush_gpu); prof.names.clear(); }
            if (wait_val != UINT64_MAX) {
                cb = new_cb(m);
                if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                E.cb = cb;
                if (!E.prof) E.e = [cb computeCommandEncoder];
            }
            return true;
        };
        const uint32_t dummy_slot = 0;
        if (m->stream_embd && !stage_embd(s, (const int32_t *)s->b_tokens.contents, L)) {
            snprintf(err, errlen, "token_embd pread failed"); return -1;
        }

        static const bool timing = getenv("INK_STREAM_TIMING") != nullptr;
        static const bool no_hit_overlap_b = getenv("INK_NO_HIT_OVERLAP") != nullptr;
        static double st_enc = 0, st_wait = 0, st_ens = 0, st_lm = 0, st_gpu = 0;
        static uint64_t st_toks = 0, st_restarts = 0;
        size_t start_vi = 0;
        bool resume_moe = false;
        uint64_t pending_io_wait = 0;
        uint32_t pending_nhit = 0, pending_nmiss = 0;
        std::vector<std::pair<size_t, uint32_t>> bbox_updates;
        if (spec_stream) start_early_reads(s, tokens, parent, n);

        while (true) {
            if (spec_stream) publish_early_reads(m);
            double t_iter0 = timing ? SsdPool::mono_s() : 0.0;
            SpecMissHost *sm_hdr = spec_stream ? (SpecMissHost *)s->spec_miss.contents : nullptr;
            static const bool cpu_io_wait = getenv("INK_CPU_IO_WAIT") != nullptr;
            const bool do_hit_overlap = spec_stream && resume_moe && pending_io_wait > 0 && !use_mtl4 && !cpu_io_wait &&
                                        !no_hit_overlap_b && pending_nhit > 0u && pending_nmiss > 0u &&
                                        s->spec_hit_active && s->spec_miss_active;
            if (spec_stream) {
                if (use_mtl4) {
                    pending_io_wait = 0;
                    E.begin_mtl4(s);
                } else {
                    if (!do_hit_overlap && pending_io_wait > 0 && !cpu_io_wait && m->spin_pso && m->spin_buf) {
                        id<MTLCommandBuffer> spin_cb = new_cb(m);
                        id<MTLComputeCommandEncoder> se = [spin_cb computeCommandEncoder];
                        uint32_t sp[2] = {(uint32_t)pending_io_wait, 4000000u};
                        [se setComputePipelineState:m->spin_pso];
                        [se setBuffer:m->spin_buf offset:0 atIndex:0];
                        [se setBytes:sp length:sizeof sp atIndex:1];
                        [se setBuffer:m->spin_buf offset:128 atIndex:2];
                        [se dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        [se endEncoding];
                        [spin_cb commit];
                    }
                    cb = new_cb(m);
                    if (pending_io_wait > 0 && !cpu_io_wait) [cb encodeWaitForEvent:m->io_ev value:pending_io_wait];
                    E.cb = cb;
                    E.e = [cb computeCommandEncoder];
                }
                E.gate_buf = nil;
                sm_hdr->missed = 0; sm_hdr->visit = 0; sm_hdr->layer = 0; sm_hdr->total_disps = 0; sm_hdr->n_ids = 0;
                memset(s->spec_hits.contents, 0, N_VISITS * 4u * sizeof(uint32_t));
            }

            if (start_vi == 0 && !resume_moe) {
                flush_pending_conv(E, s);
                E.use(k_embed(m->embd.t->type, true));
                if (m->stream_embd) {
                    E.b(s->embd_tmp, 0); E.b(s->b_hb[0], 1); E.b(s->embd_seq, 2); E.w(m->embd_norm, 3);
                } else {
                    E.w(m->embd, 0); E.b(s->b_hb[0], 1); E.b(s->b_tokens, 2); E.w(m->embd_norm, 3);
                }
                E.tgs(L, 192);
            }

            if (spec_stream) {
                E.gate_buf = s->spec_grids;
                E.gate_ptr = (uint32_t *)s->spec_grids.contents;
                E.gate_count = 0;
                E.gate_cap = 2048u;
            }

            cur = 0; prelude = -1; bankb = -1;
            std::vector<int> blocks, prelude_blocks, bank_blocks;
            int next_slot = 0;
            bbox_updates.clear();
            for (size_t vi = 0; vi < m->schedule.size(); vi++) {
                const int i = m->schedule[vi].layer, pass = m->schedule[vi].pass;
                const Layer &l = m->L[i];
                const bool global = is_global(i), bank = pass > 0;
                id<MTLBuffer> cs = s->conv_buf, hs = s->hist_buf;
                const size_t cs_base = vi * CONV_VISIT_FLOATS, hs_base = vi * HIST_VISIT_FLOATS;
                const size_t s_a = cs_base + 6 * KV_DIM, s_f = cs_base + 6 * KV_DIM + 3 * H;
                const size_t h_a = hs_base + 2 * (3 + L) * KV_DIM, h_f = h_a + (3 + L) * H;

                if (i == LOOP_START && prelude < 0) { prelude = cur; prelude_blocks = blocks; }
                else if (i == LOOP_START) {
                    bank_blocks.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                    bankb = cur; cur = prelude; blocks = prelude_blocks;
                }
                id<MTLBuffer> h = s->b_hb[cur];

                const int write_slot = i % BLOCK == 0 ? next_slot++ : -1;
                if (vi < start_vi) {
                    if (write_slot >= 0) blocks.push_back(write_slot);
                    cur = next_h();
                    continue;
                }
                const bool run_attn = (!resume_moe || vi > start_vi);
                const T *nq = global ? &l.q_inp_norm : &l.attn_norm, *nk = global ? &l.k_inp_norm : &l.attn_norm,
                        *nv = global ? &l.v_inp_norm : &l.attn_norm;
                if (run_attn) {
                    if (bank) mixb(blocks, h, i ? &l.attn_res_query : nullptr, global ? 3 : 1, s->b_mixed, i == 0, write_slot, {}, RI_MIXED, false);
                    else if (global) mixb(blocks, h, &l.attn_res_query, 3, s->b_mixed, false, write_slot, {nq, nk, nv}, RI_MIXED);
                    else mixb(blocks, h, i ? &l.attn_res_query : nullptr, 1, s->b_mixed, i == 0, write_slot, {nq}, RI_MIXED);
                }
                if (write_slot >= 0) blocks.push_back(write_slot);

                size_t ffn_off = bank ? H : 0;
                uint32_t slot_map[128] = {0};
                const bool streamed = !l.pinned;
                if (run_attn) {
                    In xin[3];
                    if (bank) {
                        mixb(bank_blocks, s->b_hb[bankb], &l.loop_msg_query, 4, s->b_msgs, false, -1, {}, RI_MSGS);
                        const uint32_t r1 = global ? 1u : 0u, r2 = global ? 2u : 0u;
                        ctrlb(l, {0, 1, 2}, s->b_mixed, {0, r1, r2}, {0, 1, 2}, s->b_xin, {0, 1, 2},
                              {RI_MIXED, RI_MIXED + r1, RI_MIXED + r2}, {RI_MSGS, RI_MSGS + 1, RI_MSGS + 2}, {nq, nk, nv});
                        for (int k = 0; k < 3; k++) xin[k] = In{s->b_xin, (size_t)k * H, S4};
                    } else {
                        for (int k = 0; k < 3; k++) xin[k] = In{s->b_mixed, global ? (size_t)k * H : 0, S4};
                    }
                    bool ran_ane_qkv = false;
                    if (use_ane_dec && s->ane_sdense_dec && !s->ane_sdense_dec->failed.load(std::memory_order_acquire)) {
                        AneStaticDenseCtx *sd = s->ane_sdense_dec;
                        const bool shared_x = !global && !bank;
                        auto packb = [&](const In &in_x, AneSurf &surf, uint32_t K) {
                            AneQuantXP xp{L, sd->N, K, in_x.ts, surf.stride_b / 2u, 0};
                            E.use(@"ane_pack_x_fp16_t");
                            E.b(in_x.b, 0, in_x.off); E.buf(surf.buf, 0, 1); E.p(xp, 2);
                            E.disp(MTLSizeMake((sd->N + 31u) / 32u, (K + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                        };
                        packb(xin[0], sd->x0, H);
                        if (!shared_x) { packb(xin[1], sd->x1, H); packb(xin[2], sd->x2, H); }
                        if (E.e) { [E.e endEncoding]; E.e = nil; }
                        const uint64_t wv = ++sd->ev_val, sv = ++sd->ev_val;
                        [cb encodeSignalEvent:sd->ev value:wv];
                        [cb commit]; inflight_cbs.push_back(cb);
                        bool ok = sd->enqueue_qkv(i, shared_x, wv, sv);
                        cb = new_cb(m);
                        if (ok) [cb encodeWaitForEvent:sd->ev value:sv];
                        E.cb = cb; E.e = [cb computeCommandEncoder];
                        visits_in_cb = 0; kicked_run = false;
                        if (ok) {
                            AneScatterP sp{8664, L, sd->y_qkv.stride_b / 2u, P_END, global ? 2u : 1u, 0};
                            E.use(@"ane_scatter_y");
                            E.buf(sd->y_qkv.buf, 0, 0); E.b(s->b_proj, 1); E.p(sp, 2);
                            E.disp(MTLSizeMake((8664u + 31u) / 32u, (L + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
                            ran_ane_qkv = true;
                        }
                    }
                    if (!ran_ane_qkv) {
                    if (global)
                        mvsb({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                              {&l.k, {1, P_K}}, {&l.v, {2, P_V}}, {&l.k_conv_proj, {1, P_DK}}, {&l.v_conv_proj, {2, P_DV}}},
                             xin, s->b_proj, P_END, 0);
                    else
                        mvsb({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                              {&l.k, {1, P_K}}, {&l.v, {2, P_V}}}, xin, s->b_proj, P_END, 0);
                    }
                    if (s->lora && s->lora_scale != 0.f && s->lora->L[i].has_attn_in) {
                        id<MTLBuffer> lx[3] = {xin[0].b, xin[1].b, xin[2].b};
                        size_t loff[3] = {xin[0].off, xin[1].off, xin[2].off};
                        uint32_t lts[3] = {xin[0].ts, xin[1].ts, xin[2].ts};
                        E.lora_attn_in(s->lora, s->lora_scale, i, global, lx, loff, lts, s->b_proj, 0, P_END, s->lora_mid, L);
                    }

                    const uint32_t kv_stride = global ? s->kv_cap : (uint32_t)RING;
                    QkvbParams qp{pos, global ? 1u : 0u, (uint32_t)RING, L, global ? dconv : sconv, kv_stride,
                                  l.q_clip.off(), l.rel_clip.off(), l.rel_bias.off(), l.k_conv.off(), l.v_conv.off(),
                                  is_tree ? 1u : 0u, 0u, {0}, {0}};
                    if (is_tree) { memcpy(qp.depth, t_depth, sizeof t_depth); memcpy(qp.anc, t_anc, sizeof t_anc); }
                    E.use(k_kv(@"qkv_post_b", s->kv_fmt));
                    W0(0); E.b(s->b_proj, 1); E.b(cs, 2, cs_base); E.b(s->K[vi], 3); E.b(s->V[vi], 4); E.b(s->b_qn, 5); E.b(s->b_rel, 6);
                    E.p(qp, 7); E.b(hs, 8, hs_base);
                    E.tgs(136, 32);

                    {
                        const uint32_t recent_lo = (pos + 1u > 1024u) ? ((pos + 1u - 1024u) / 64u) : 1u;
                        const uint32_t n_int = recent_lo > 1u ? (recent_lo - 1u) : 0u;
                        const bool use_sparse = global && s->kv_sparse_k > 0 && s->K_bbox[vi] && n_int > s->kv_sparse_k && n_int <= 2048u;
                        if (use_sparse) {
                            const uint32_t blk_stride = (s->kv_cap + 63u) / 64u;
                            if (s->kv_bbox_valid[vi] < recent_lo) {
                                KvBboxParams bp{s->kv_bbox_valid[vi], recent_lo - s->kv_bbox_valid[vi], kv_stride, blk_stride};
                                E.use(k_kv(@"kv_bbox_build", s->kv_fmt));
                                E.b(s->K[vi], 0); E.b(s->K_bbox[vi], 1); E.p(bp, 2);
                                E.tgs2(8, bp.nblks, 32);
                                if (spec_stream) bbox_updates.push_back({vi, recent_lo});
                                else s->kv_bbox_valid[vi] = recent_lo;
                            }
                            const uint32_t last_blk = (pos + L - 1u) / 64u;
                            const uint32_t K_sel = std::min<uint32_t>(s->kv_sparse_k, 200u);
                            const uint32_t n_sel = 1u + K_sel + (last_blk - recent_lo + 1u);
                            const uint32_t nch = (n_sel + 3u) / 4u;
                            BboxSelParams sp{recent_lo, last_blk, K_sel, blk_stride, ATT_BBOX_MAX_SEL, 3072u, P_END, 0u};
                            E.use(@"attn_bbox_select");
                            E.b(s->b_qn, 0); E.b(s->K_bbox[vi], 1); E.b(s->b_proj, 2); E.b(s->att_sel, 3); E.p(sp, 4);
                            E.tgs2(8, L, 384);
                            AttbParams ap{pos, 0u, n_sel, ATT_BBOX_MAX_SEL, nch, 1u, L, kv_stride,
                                          is_tree ? 1u : 0u, 0u, {0}, {0}};
                            if (is_tree) { memcpy(ap.depth, t_depth, sizeof t_depth); memcpy(ap.mask, t_mask, sizeof t_mask); }
                            E.use(k_kv(@"attn_split_b_sparse", s->kv_fmt));
                            E.b(s->b_qn, 0); E.b(s->K[vi], 1); E.b(s->V[vi], 2); E.b(s->b_rel, 3); E.b(s->b_att, 4);
                            E.b(s->b_proj, 5); E.b(s->b_o, 6); E.p(ap, 7); E.b(s->att_sel, 8);
                            E.tgs3(8, nch, L, 96);
                            E.use(@"attn_combine_b");
                            E.b(s->b_att, 0); E.b(s->b_proj, 1); E.b(s->b_o, 2); E.p(ap, 3);
                            E.tgs2(N_HEAD, L, 128);
                        } else {
                            const uint32_t min_lo = global ? 0u : (pos >= (uint32_t)WINDOW ? pos - WINDOW + 1 : 0u);
                            const uint32_t ch = global ? ATT_CHUNK_GLOBAL : ATT_CHUNK;
                            const uint32_t c0 = min_lo / ch, c1 = (pos + L - 1u) / ch, nch = c1 - c0 + 1u;
                            AttbParams ap{pos, global ? 0u : (uint32_t)RING, c0, ch, nch, global ? 1u : 0u, L, kv_stride,
                                          is_tree ? 1u : 0u, 0u, {0}, {0}};
                            if (is_tree) { memcpy(ap.depth, t_depth, sizeof t_depth); memcpy(ap.mask, t_mask, sizeof t_mask); }
                            const uint32_t qgroups = (L + 7) / 8, sgs = std::min<uint32_t>(L, 8u);
                            E.use(k_kv(@"attn_split_b", s->kv_fmt));
                            E.b(s->b_qn, 0); E.b(s->K[vi], 1); E.b(s->V[vi], 2); E.b(s->b_rel, 3); E.b(s->b_att, 4);
                            E.b(s->b_proj, 5); E.b(s->b_o, 6); E.p(ap, 7);
                            E.tgs3(8, nch, qgroups, sgs * 32);
                            if (nch > 1) {
                                E.use(@"attn_combine_b");
                                E.b(s->b_att, 0); E.b(s->b_proj, 1); E.b(s->b_o, 2); E.p(ap, 3);
                                E.tgs2(N_HEAD, L, 128);
                            }
                        }
                    }
                    {
                        bool ran_ane_out = false;
                        if (use_ane_dec && !(s->lora && s->lora_scale != 0.f && s->lora->L[i].d[LP_OUT].rank) &&
                            s->ane_sdense_dec && !s->ane_sdense_dec->failed.load(std::memory_order_acquire)) {
                            AneStaticDenseCtx *sd = s->ane_sdense_dec;
                            AneQuantXP xp{L, sd->N, 3072u, 3072u, sd->x_out.stride_b / 2u, 0};
                            E.use(@"ane_pack_x_fp16_t");
                            E.b(s->b_o, 0); E.buf(sd->x_out.buf, 0, 1); E.p(xp, 2);
                            E.disp(MTLSizeMake((sd->N + 31u) / 32u, (3072u + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                            if (E.e) { [E.e endEncoding]; E.e = nil; }
                            const uint64_t wv = ++sd->ev_val, sv = ++sd->ev_val;
                            [cb encodeSignalEvent:sd->ev value:wv];
                            [cb commit]; inflight_cbs.push_back(cb);
                            bool ok = sd->enqueue_out(i, wv, sv);
                            cb = new_cb(m);
                            if (ok) [cb encodeWaitForEvent:sd->ev value:sv];
                            E.cb = cb; E.e = [cb computeCommandEncoder];
                            visits_in_cb = 0; kicked_run = false;
                            if (ok) {
                                AneScatterP sp{H, L, sd->y_out.stride_b / 2u, H, 0u, 0};
                                E.use(@"ane_scatter_y");
                                E.buf(sd->y_out.buf, 0, 0); E.b(s->b_y, 1); E.p(sp, 2);
                                E.disp(MTLSizeMake((H + 31u) / 32u, (L + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
                                CpbParams cp{l.attn_post_conv.off(), sconv, write_slot >= 0 ? 0u : 1u, L, is_tree ? 1u : 0u, H, 0u, {0}};
                                if (is_tree) memcpy(cp.anc, t_anc, sizeof t_anc);
                                E.use(@"conv_post_b");
                                E.b(s->b_y, 0); E.b(cs, 1, s_a); E.b(h, 2); E.b(s->b_resid, 3); W0(4); E.b(hs, 5, h_a); E.p(cp, 6);
                                E.grid1(H);
                                ran_ane_out = true;
                            }
                        }
                        if (!ran_ane_out) {
                        const In xo[3] = {{s->b_o, 0, 3072}, {nil, 0, 0}, {nil, 0, 0}};
                        if (s->lora && s->lora_scale != 0.f && s->lora->L[i].d[LP_OUT].rank) {
                            mvsb({{&l.out, {0, 0}}}, xo, s->b_y, H, 0);
                            E.lora_out(s->lora, s->lora_scale, i, s->b_o, 0, 3072, s->b_y, 0, H, s->lora_mid, L);
                            CpbParams cp{l.attn_post_conv.off(), sconv, write_slot >= 0 ? 0u : 1u, L, is_tree ? 1u : 0u, H, 0u, {0}};
                            if (is_tree) memcpy(cp.anc, t_anc, sizeof t_anc);
                            E.use(@"conv_post_b");
                            E.b(s->b_y, 0); E.b(cs, 1, s_a); E.b(h, 2); E.b(s->b_resid, 3); W0(4); E.b(hs, 5, h_a); E.p(cp, 6);
                            E.grid1(H);
                        } else {
                            mvsb({{&l.out, {0, 0}}}, xo, s->b_resid, H, write_slot >= 0 ? 3 : 2, &l.attn_post_conv, sconv,
                                 cs, s_a, h, s->b_resid, hs, h_a);
                        }
                        }
                    }

                    if (bank) {
                        mixb(blocks, s->b_resid, &l.ffn_res_query, 1, s->b_y, false, -1, {}, RI_FFN);
                        ctrlb(l, {3}, s->b_y, {0}, {3}, s->b_y, {1}, {RI_FFN}, {RI_MSGS + 3}, {&l.ffn_norm});
                    } else {
                        mixb(blocks, s->b_resid, &l.ffn_res_query, 1, s->b_y, false, -1, {&l.ffn_norm}, RI_FFN);
                    }

                    if (!m->is_dense_unrolled) {
                    E.use(@"mv_f32_b");
                    uint32_t rp[4] = {m->n_experts[i], (uint32_t)H, L, S4};
                    E.w(l.router, 0); E.b(s->b_y, 1, ffn_off); E.b(s->b_router, 2); E.bytes(rp, sizeof rp, 3);
                    E.tgs(32, 128);
                    const TailSkipCfg &ts_b = get_tail_skip_cfg();
                    const uint32_t L_pk = L | (m->top_k << 16);
                    if (ts_b.enabled && streamed && m->gpu_slot_of != nil && vi >= ts_b.v_lo && vi <= ts_b.v_hi) {
                        TailSkipPHost tsp{L_pk, (uint32_t)i, ts_b.min_rank, ts_b.cold_only, ts_b.renorm, ts_b.max_miss, ts_b.thr * 8.f, ts_b.hit_bias};
                        E.use(@"route_group_b_ts");
                        E.b(s->b_router, 0); E.w(l.router_bias, 1); E.buf(m->gpu_slot_of, 0, 2);
                        E.b(s->b_ids, 3); E.b(s->b_wts, 4); E.b(s->b_counts, 5);
                        E.b(s->b_lists, 6); E.b(s->b_active, 7); E.p(tsp, 8);
                        E.tgs(1, std::max<uint32_t>(128, 32 * L));
                    } else {
                        E.use(@"route_group_b");
                        E.b(s->b_router, 0); E.w(l.router_bias, 1); E.b(s->b_ids, 2); E.b(s->b_wts, 3); E.b(s->b_counts, 4);
                        E.b(s->b_lists, 5); E.b(s->b_active, 6); E.p(L_pk, 7);
                        E.tgs(1, std::max<uint32_t>(128, 32 * L));
                    }
                    if (streamed) {
                        if (spec_stream) {
                            SpecCheckPHost scp{(uint32_t)vi, (uint32_t)i, E.gate_count + 1u, m->top_k};
                            E.use(@"spec_check_cache_b");
                            E.b(s->b_active, 0); E.buf(m->gpu_slot_of, 0, 1);
                            E.b(s->spec_miss, 2); E.b(s->spec_grids, 3); E.b(s->spec_hits, 4); E.p(scp, 5);
                            E.tgs(1, 256);
                        } else {
                            if (!flush_cb(UINT64_MAX)) return -1;
                            const uint32_t *act_ptr = (const uint32_t *)s->b_active.contents;
                            uint64_t wait_val = ensure_experts(m, i, act_ptr, (int)act_ptr[128], slot_map);
                            cb = new_cb(m);
                            if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                            E.cb = cb;
                            if (!E.prof) E.e = [cb computeCommandEncoder];
                        }
                    }
                    }
                }
                const int nh = next_h();
                if (m->is_dense_unrolled) {
                    bool ran_ane_ffn = false;
                    if (use_ane_dec && s->ane_dffn_dec && !s->ane_dffn_dec->failed.load(std::memory_order_acquire)) {
                        AneDenseFFNCtx *df = s->ane_dffn_dec;
                        AneQuantXP xp{L, df->N, H, S4, df->x.stride_b / 2u, 0};
                        E.use(@"ane_pack_x_fp16_t");
                        E.b(s->b_y, 0, ffn_off); E.buf(df->x.buf, 0, 1); E.p(xp, 2);
                        E.disp(MTLSizeMake((df->N + 31u) / 32u, (H + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                        if (E.e) { [E.e endEncoding]; E.e = nil; }
                        const uint64_t wv = ++df->ev_val, sv = ++df->ev_val;
                        [cb encodeSignalEvent:df->ev value:wv];
                        [cb commit]; inflight_cbs.push_back(cb);
                        bool ok = df->enqueue_visit(vi, wv, sv);
                        cb = new_cb(m);
                        if (ok) [cb encodeWaitForEvent:df->ev value:sv];
                        E.cb = cb; E.e = [cb computeCommandEncoder];
                        visits_in_cb = 0; kicked_run = false;
                        if (ok) {
                            AneScatterP sp{H, L, df->y.stride_b / 2u, H, 0u, 0};
                            E.use(@"ane_scatter_y");
                            E.buf(df->y.buf, 0, 0); E.b(s->b_y, 1); E.p(sp, 2);
                            E.disp(MTLSizeMake((H + 31u) / 32u, (L + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
                            CpbParams cp{l.ffn_post_conv.off(), sconv, 1u, L, is_tree ? 1u : 0u, H, 0u, {0}};
                            if (is_tree) memcpy(cp.anc, t_anc, sizeof t_anc);
                            E.use(@"conv_post_b");
                            E.b(s->b_y, 0); E.b(cs, 1, s_f); E.b(s->b_resid, 2); E.b(s->b_hb[nh], 3); W0(4); E.b(hs, 5, h_f); E.p(cp, 6);
                            E.grid1(H);
                            ran_ane_ffn = true;
                        }
                    }
                    if (!ran_ane_ffn) {
                        const uint32_t dff = m->dense_ff;
                        const int p_idx = (i >= LOOP_START && i < LOOP_END) ? m->schedule[vi].pass : 0;
                        const In fx[3] = {{s->b_y, ffn_off, S4}, {nil, 0, 0}, {nil, 0, 0}};
                        mvsb({{&l.dense_gate[p_idx], {0, 0}}, {&l.dense_up[p_idx], {0, dff}}}, fx, s->b_act, 2u * dff, 0);
                        uint32_t swp[4] = {dff, L, 2u * dff, m->dense_ffn_softcap ? 1u : 0u};
                        E.use(@"dense_swiglu");
                        E.b(s->b_act, 0); E.b(s->b_z, 1); E.bytes(swp, sizeof swp, 2);
                        E.disp(MTLSizeMake((dff + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
                        const In dx[3] = {{s->b_z, 0, dff}, {nil, 0, 0}, {nil, 0, 0}};
                        mvsb({{&l.dense_down[p_idx], {0, 0}}}, dx, s->b_hb[nh], H, 2, &l.ffn_post_conv, sconv,
                             cs, s_f, s->b_resid, s->b_hb[nh], hs, h_f);
                    }
                } else {
                const uint32_t maxact = std::min<uint32_t>(m->n_experts[i], m->top_k * L);
                const bool rp_moe = m->has_repack_moe;
                const bool has_gu_lora = s->lora && s->lora_scale != 0.f && (s->lora->L[i].gate.rank || s->lora->L[i].up.rank);
                const bool overlap_here = do_hit_overlap && vi == start_vi && streamed && !has_gu_lora;
                if (overlap_here) {
                    id<MTLCommandBuffer> hit_cb = new_cb(m);
                    Enc HE{m, [hit_cb computeCommandEncoder], hit_cb, nullptr};
                    MoeParams hgp{FF, H, l.gate_up.row_bytes(), m->cache_stride_for(i), 0, 0, 1u};
                    HE.use(k_gate_up_b(l.gate_up.t->type, rp_moe));
                    HE.buf(m->cache_buf_for(i), 0, 0);
                    HE.b(s->b_y, 1, ffn_off); HE.b(s->b_act, 2); HE.p(hgp, 3); HE.b(s->b_counts, 4);
                    HE.b(s->b_lists, 5); HE.b(s->spec_hit_active, 6); HE.p(S4, 7);
                    HE.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 8);
                    HE.b(s->b_act, 9);
                    HE.tgs2(pending_nhit, k_gate_up_b_y(l.gate_up.t->type, rp_moe, FF), k_gate_up_b_t(l.gate_up.t->type, rp_moe));
                    MoeParams hdp{FF, FF, l.down.row_bytes(), m->cache_stride_for(i), l.ffn_post_conv.off(), sconv, 1u};
                    HE.use(k_down_b(l.down.t->type, rp_moe));
                    HE.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
                    HE.b(s->b_act, 1); HE.b(s->b_z, 2); HE.p(hdp, 3); HE.b(s->b_counts, 4); HE.b(s->b_lists, 5);
                    HE.b(s->spec_hit_active, 6);
                    HE.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 7);
                    HE.tgs2(pending_nhit, k_down_b_y(l.down.t->type, rp_moe, H), k_down_b_thr(m, l.down.t->type, rp_moe));
                    [HE.e endEncoding];
                    [hit_cb commit];
                    inflight_cbs.push_back(hit_cb);
                    if (m->spin_pso && m->spin_buf) {
                        id<MTLCommandBuffer> spin_cb = new_cb(m);
                        id<MTLComputeCommandEncoder> se = [spin_cb computeCommandEncoder];
                        uint32_t sp[2] = {(uint32_t)pending_io_wait, 4000000u};
                        [se setComputePipelineState:m->spin_pso];
                        [se setBuffer:m->spin_buf offset:0 atIndex:0];
                        [se setBytes:sp length:sizeof sp atIndex:1];
                        [se setBuffer:m->spin_buf offset:128 atIndex:2];
                        [se dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        [se endEncoding];
                        [spin_cb commit];
                    }
                }
                if (has_gu_lora)
                    E.lora_moe_gu(s->lora, s->lora_scale, i, s->b_y, ffn_off, S4, s->lora_mid, s->lora_gu, 0, nil, l.router_bias, s->b_ids, 0, true, L);
                id<MTLBuffer> act_list_buf = overlap_here ? s->spec_miss_active : s->b_active;
                const uint32_t dispatch_act = overlap_here ? pending_nmiss : maxact;
                static const bool no_pre_fwht = getenv("INK_NO_PRE_FWHT") != nullptr;
                const bool use_pre_fwht = !no_pre_fwht && m->neo_tq15 && rp_moe &&
                                          l.gate_up.t->type == GGUF_TYPE_TQ1_5 && L <= 15u && s->b_xh != nil;
                if (use_pre_fwht) {
                    uint32_t fp[2] = {S4, (uint32_t)(H / 4)};
                    E.use(@"fwht128_to_half");
                    E.b(s->b_y, 0, ffn_off); E.buf(s->b_xh, 0, 1); E.bytes(fp, sizeof fp, 2);
                    E.tgs2(H / 128u, L, 32);
                }
                MoeParams gp{FF, H, l.gate_up.row_bytes(),
                             streamed ? m->cache_stride_for(i) : (rp_moe ? l.rp_exp_stride : l.gate_up.row_bytes() * l.gate_up.rows()),
                             0, 0, (streamed ? 1u : 0u) | (has_gu_lora ? 2u : 0u)};
                E.use(use_pre_fwht ? @"moe_gate_up_tq15_b_rp_h" : k_gate_up_b(l.gate_up.t->type, rp_moe));
                if (streamed) E.buf(m->cache_buf_for(i), 0, 0);
                else if (rp_moe) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.gate_up.rp_off, 0);
                else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.gate_up.res_off, 0);
                else E.w(l.gate_up, 0);
                if (use_pre_fwht) E.buf(s->b_xh, 0, 1); else E.b(s->b_y, 1, ffn_off);
                E.b(s->b_act, 2); E.p(gp, 3); E.b(s->b_counts, 4);
                E.b(s->b_lists, 5); E.b(act_list_buf, 6); E.p(S4, 7);
                if (streamed && spec_stream) E.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 8);
                else if (streamed) E.bytes(slot_map, sizeof slot_map, 8);
                else E.p(dummy_slot, 8);
                E.b(has_gu_lora ? s->lora_gu : s->b_act, 9);
                E.tgs2(dispatch_act, k_gate_up_b_y(l.gate_up.t->type, rp_moe, FF), k_gate_up_b_t(l.gate_up.t->type, rp_moe));
                if (use_pre_fwht) {
                    uint32_t fp[2] = {(uint32_t)FF, (uint32_t)(FF / 4)};
                    E.use(@"fwht128_to_half");
                    E.b(s->b_act, 0); E.buf(s->b_xh, 0, 1); E.bytes(fp, sizeof fp, 2);
                    E.tgs2(FF / 128u, L * 8u, 32);
                }
                MoeParams dp{FF, FF, l.down.row_bytes(),
                             streamed ? m->cache_stride_for(i) : (rp_moe ? l.rp_exp_stride : l.down.row_bytes() * l.down.rows()),
                             l.ffn_post_conv.off(), sconv, streamed ? 1u : 0u};
                E.use(use_pre_fwht ? @"moe_down_tq15_b_rp_h" : k_down_b(l.down.t->type, rp_moe));
                if (streamed) E.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
                else if (rp_moe) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.down.rp_off, 0);
                else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.down.res_off, 0);
                else E.w(l.down, 0);
                if (use_pre_fwht) E.buf(s->b_xh, 0, 1); else E.b(s->b_act, 1);
                E.b(s->b_z, 2); E.p(dp, 3); E.b(s->b_counts, 4); E.b(s->b_lists, 5); E.b(act_list_buf, 6);
                if (streamed && spec_stream) E.buf(m->gpu_slot_of, (size_t)i * 128u * sizeof(uint32_t), 7);
                else if (streamed) E.bytes(slot_map, sizeof slot_map, 7);
                else E.p(dummy_slot, 7);
                E.tgs2(dispatch_act, k_down_b_y(l.down.t->type, rp_moe, H), use_pre_fwht ? 256u : k_down_b_thr(m, l.down.t->type, rp_moe));
                if (s->lora && s->lora_scale != 0.f && s->lora->L[i].down.rank)
                    E.lora_moe_dn_b(s->lora, s->lora_scale, i, s->b_act, 0, s->lora_mid, s->b_z, 0, s->b_ids, 0, l.router_bias, L);
                MoecParams mc{L, is_tree ? 1u : 0u, {0}};
                if (is_tree) memcpy(mc.anc, t_anc, sizeof t_anc);
                E.use(@"moe_combine_b");
                E.b(s->b_z, 0); E.b(s->b_wts, 1); E.b(s->b_hb[nh], 2); E.p(dp, 3); E.b(cs, 4, s_f); E.b(s->b_resid, 5);
                W0(6); E.b(hs, 7, h_f); E.p(mc, 8);
                E.grid1(H);
                }
                cur = nh;
                if (s->dr && (vi == DTAP0 || vi == DTAP1 || vi == DTAP2)) dspark_tap(E, s, s->b_hb[cur], H, vi == DTAP0 ? 0 : vi == DTAP1 ? 1 : 2, L);
                visits_in_cb++;
                if (!spec_stream && !E.prof && split_k > 0 && !kicked_run && visits_in_cb >= split_k &&
                    vi + 4 < m->schedule.size() && m->L[m->schedule[vi + 1].layer].pinned)
                    kick_cb();
            }

            mixb(blocks, s->b_hb[cur], &m->out_res_query, 1, s->b_y, false, -1, {&m->out_norm}, RI_OUT);
            if ((use_shortlist_b || screen_samp) && m->lm_q2_buf) {
                if (m->stream_lm_head) {
                    E.lm_head_shortlist_batch(s->b_y, S4, L, s->b_logits, s->lm_part, s->lm_cand_buf, s->argmax_tok, s->lm_x_shared);
                } else {
                    if (spec_stream) {
                        id<MTLBuffer> saved_gate = E.gate_buf; E.gate_buf = nil;
                        E.use(@"spec_zero_u3_if_miss");
                        E.b(s->b_z, 0); E.b(s->spec_miss, 1); E.p(L, 2);
                        E.tgs(1, 64);
                        E.gate_buf = saved_gate;
                    }
                    E.lm_head_shortlist_batch(s->b_y, S4, L, s->b_logits, s->lm_part, s->b_z, s->argmax_tok);
                }
            } else if (!m->stream_lm_head) {
                const uint32_t tg_rows = L <= 4 ? 16 : 8;
                uint32_t nparts = (((uint32_t)m->lm_head.rows() + 15) / 16 * 16) / tg_rows;
                if (m->lm_head.t->type == GGUF_TYPE_Q6_K) {
                    MvsbParams pr{};
                    pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                    pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                    pr.total_rows = ((uint32_t)m->lm_head.rows() + 15) / 16 * 16;
                    pr.ep = (!samp_cfg && s->greedy_only) ? 4u : 1u; pr.L = L;
                    pr.xts[0] = S4; pr.yts = INK_VOCAB;
                    E.use(L <= 4 ? @"lm_head_q6_K_b_4" : L <= 8 ? @"lm_head_q6_K_b_8" : @"lm_head_q6_K_b_16");
                    E.buf(m->lm_buf(), 0, 0); E.b(s->b_y, 1); E.b(s->b_logits, 2); E.b(s->lm_part, 3); E.p(pr, 4);
                    E.tgs(nparts, 128);
                } else {
                    const In xo[3] = {{s->b_y, 0, S4}, {nil, 0, 0}, {nil, 0, 0}};
                    mvsb({{&m->lm_head, {0, 0}}}, xo, s->b_logits, INK_VOCAB, (!samp_cfg && s->greedy_only) ? 4u : 1u,
                         nullptr, 0, nil, 0, nil, s->lm_part);
                }
                E.use(@"lm_argmax");
                E.b(s->lm_part, 0); E.b(s->argmax_tok, 1); E.p(nparts, 2);
                E.tgs(L, 1024);
            }
            if (samp_cfg && !m->stream_lm_head) {
                if (is_tree) {
                    encode_samp_laws(E, s, s->b_logits, 0, INK_VOCAB, L, s->samp_law, 0, samp_cfg, pos + 1u, 30u, s->samp_out, 0, true);
                } else {
                    encode_samp_laws(E, s, s->b_logits, 0, INK_VOCAB, L, s->samp_law, 0, samp_cfg, pos + 1u, 20u, s->samp_out, 0, false);
                    SampP vp = make_samp_p(samp_cfg, INK_VOCAB, L, pos + 1u, 20u, 0, 0, false, ratio_mode ? 1u : 0u, L - 1u);
                    id<MTLBuffer> d_lg_b = (ratio_mode && s->d_lg) ? s->d_lg : s->b_logits;
                    id<MTLBuffer> d_lw_b = (ratio_mode && s->d_samp_law) ? s->d_samp_law : s->samp_law;
                    E.use(@"samp_decide_accept");
                    E.b(s->b_logits, 0); E.b(s->samp_law, 1); E.b(d_lg_b, 2); E.b(d_lw_b, 3);
                    E.b(s->b_tokens, 4); E.b(s->samp_out, 5); E.p(vp, 6);
                    E.tgs(1, 32);
                    E.use(@"samp_residual_part");
                    E.b(s->b_logits, 0); E.b(s->samp_law, 1); E.b(d_lg_b, 2); E.b(d_lw_b, 3);
                    E.b(s->b_tokens, 4); E.b(s->samp_out, 5); E.b(s->samp_part, 6); E.p(vp, 7);
                    E.tgs(64, 256);
                    E.use(@"samp_residual_reduce");
                    E.b(s->samp_part, 0); E.b(s->samp_out, 1);
                    E.tgs(1, 64);
                }
            }
            if (s->dr) {
                dspark_tap(E, s, s->b_y, S4, 3, L);
                if (!is_tree) dspark_inject(E, s, L, pos);
            }
            if (spec_stream) {
                sm_hdr->total_disps = E.gate_count;
                E.gate_buf = nil;
                if (pending_io_wait > 0 && cpu_io_wait && m->ssd_pool) {
                    m->ssd_pool->wait_val(pending_io_wait);
                }
                pending_io_wait = 0;
            }
            if (!flush_cb(UINT64_MAX)) return -1;
            if (!spec_stream) break;

            const size_t done_vi = sm_hdr->missed ? (size_t)sm_hdr->visit : m->schedule.size();
            for (const auto &bu : bbox_updates) if (bu.first <= done_vi) s->kv_bbox_valid[bu.first] = bu.second;
            apply_spec_hits(m, start_vi, done_vi, (const uint32_t *)s->spec_hits.contents);
            if (!sm_hdr->missed) break;
            const uint32_t *act_ptr = (const uint32_t *)s->b_active.contents;
            publish_early_reads(m, (int)sm_hdr->layer, act_ptr, (int)sm_hdr->n_ids);
            pending_nhit = 0u; pending_nmiss = 0u;
            if (s->spec_hit_active && s->spec_miss_active) {
                uint32_t *h_dst = (uint32_t *)s->spec_hit_active.contents;
                uint32_t *m_dst = (uint32_t *)s->spec_miss_active.contents;
                for (uint32_t k = 0; k < sm_hdr->n_ids; k++) {
                    uint32_t eid = act_ptr[k];
                    if (eid < 128u && m->slot_of[sm_hdr->layer][eid] >= 0) h_dst[pending_nhit++] = eid;
                    else m_dst[pending_nmiss++] = eid;
                }
                h_dst[128] = pending_nhit;
                m_dst[128] = pending_nmiss;
            }
            uint32_t dummy_sm[128];
            pending_io_wait = ensure_experts(m, (int)sm_hdr->layer, act_ptr, (int)sm_hdr->n_ids, dummy_sm);
            start_vi = (size_t)sm_hdr->visit;
            resume_moe = true;
        }
        if (m->stream_lm_head) {
            if (use_shortlist_b && m->lm_q2_buf) {
                if (!finish_streamed_lm_argmax(s, L)) { snprintf(err, errlen, "pread failed in streamed lm_head forward"); return -1; }
            } else {
                const bool ok = !samp_cfg && s->greedy_only
                    ? run_streamed_lm_head_full_batch(s, s->b_y, 0, S4, L, s->b_logits, 4u, &gpu_total, err, errlen)
                    : streamed_lm_sampling_logits(s, s->b_y, S4, L, screen_samp && m->lm_q2_buf, samp_cfg ? sampling_window(samp_cfg) : s->screen_window, &gpu_total, err, errlen);
                if (!ok) return -1;
                if (samp_cfg) {
                    id<MTLCommandBuffer> scb = new_cb(m);
                    Enc SE{m, [scb computeCommandEncoder], scb, nullptr};
                    if (is_tree) {
                        encode_samp_laws(SE, s, s->b_logits, 0, INK_VOCAB, L, s->samp_law, 0, samp_cfg, pos + 1u, 30u, s->samp_out, 0, true);
                    } else {
                        encode_samp_laws(SE, s, s->b_logits, 0, INK_VOCAB, L, s->samp_law, 0, samp_cfg, pos + 1u, 20u, s->samp_out, 0, false);
                        SampP vp = make_samp_p(samp_cfg, INK_VOCAB, L, pos + 1u, 20u, 0, 0, false, ratio_mode ? 1u : 0u, L - 1u);
                        id<MTLBuffer> d_lg_b = (ratio_mode && s->d_lg) ? s->d_lg : s->b_logits;
                        id<MTLBuffer> d_lw_b = (ratio_mode && s->d_samp_law) ? s->d_samp_law : s->samp_law;
                        SE.use(@"samp_decide_accept");
                        SE.b(s->b_logits, 0); SE.b(s->samp_law, 1); SE.b(d_lg_b, 2); SE.b(d_lw_b, 3);
                        SE.b(s->b_tokens, 4); SE.b(s->samp_out, 5); SE.p(vp, 6);
                        SE.tgs(1, 32);
                        SE.use(@"samp_residual_part");
                        SE.b(s->b_logits, 0); SE.b(s->samp_law, 1); SE.b(d_lg_b, 2); SE.b(d_lw_b, 3);
                        SE.b(s->b_tokens, 4); SE.b(s->samp_out, 5); SE.b(s->samp_part, 6); SE.p(vp, 7);
                        SE.tgs(64, 256);
                        SE.use(@"samp_residual_reduce");
                        SE.b(s->samp_part, 0); SE.b(s->samp_out, 1);
                        SE.tgs(1, 64);
                    }
                    [SE.e endEncoding]; [scb commit]; [scb waitUntilCompleted];
                    if (scb.status != MTLCommandBufferStatusCompleted) { snprintf(err, errlen, "GPU error in streamed forward sample"); return -1; }
                    gpu_total += scb.GPUEndTime - scb.GPUStartTime;
                }
            }
        }
        s->gpu_seconds = gpu_total;
        s->last_pos = s->pos;
        s->last_L = n;
        s->last_is_tree = is_tree;
        s->last_sampled_gpu = (samp_cfg != nullptr);
        if (!is_tree) {
            s->pos += n;
            s->tok_hist.insert(s->tok_hist.end(), tokens, tokens + n);
        }
        if (samp_cfg) {
            const int32_t *res = (const int32_t *)s->samp_out.contents;
            if (is_tree) {
                if (out_next_tok) memcpy(out_next_tok, res, (size_t)n * sizeof(int32_t));
            } else {
                if (out_accepted) *out_accepted = res[0];
                if (out_next_tok) *out_next_tok = res[1];
            }
        }
    }
    return 0;
}

int ink_forward(ink_session *s, const int32_t *tokens, int n, char *err, size_t errlen) {
    return forward_impl(s, tokens, nullptr, n, nullptr, 0, nullptr, nullptr, err, errlen);
}

int ink_forward_verify_sample(ink_session *s, const int32_t *tokens, int n, const ink_sample_cfg *cfg,
                              int ratio_mode, int32_t *out_accepted, int32_t *out_next_tok,
                              char *err, size_t errlen) {
    if (!cfg || !out_accepted || !out_next_tok) { snprintf(err, errlen, "null verify_sample args"); return -1; }
    return forward_impl(s, tokens, nullptr, n, cfg, ratio_mode, out_accepted, out_next_tok, err, errlen);
}

int ink_forward_tree(ink_session *s, const int32_t *tokens, const int32_t *parent, int n, char *err, size_t errlen) {
    if (!parent) { snprintf(err, errlen, "ink_forward_tree requires parent array"); return -1; }
    return forward_impl(s, tokens, parent, n, nullptr, 0, nullptr, nullptr, err, errlen);
}

int ink_forward_tree_sample(ink_session *s, const int32_t *tokens, const int32_t *parent, int n,
                            const ink_sample_cfg *cfg, int32_t *out_toks, char *err, size_t errlen) {
    if (!parent || !cfg || !out_toks) { snprintf(err, errlen, "null tree_sample args"); return -1; }
    return forward_impl(s, tokens, parent, n, cfg, 0, nullptr, out_toks, err, errlen);
}

const float *ink_batch_logits(const ink_session *s) { return (const float *)s->b_logits.contents; }

// Keeps the first `keep` tokens of the last ink_forward batch: rewinds the position and defers
// GPU-side conv-state restoration into the next pass's command buffer (zero CPU copy or sync).
int ink_rollback(ink_session *s, int keep, char *err, size_t errlen) {
    if (keep < 1 || keep > s->last_L) { snprintf(err, errlen, "rollback keep %d of %d", keep, s->last_L); return -1; }
    int32_t *am = (int32_t *)s->argmax_tok.contents;
    am[0] = am[keep - 1];
    // s->logits aliases s->b_logits[0], so sync the last kept token's logits after caller finishes reading b_logits.
    if (!s->greedy_only && !s->last_sampled_gpu && keep > 1)
        memcpy(s->logits.contents, (const float *)s->b_logits.contents + (size_t)(keep - 1) * INK_VOCAB,
               (size_t)INK_VOCAB * sizeof(float));
    if (keep == s->last_L) return 0;
    s->pending_rb_keep = keep;
    s->pending_rb_L = s->last_L;
    s->pending_rb_hidx[0] = (uint32_t)keep;
    s->pending_rb_hidx[1] = (uint32_t)keep + 1u;
    s->pending_rb_hidx[2] = (uint32_t)keep + 2u;
    s->pos = s->last_pos + keep;
    for (uint32_t &v : s->kv_bbox_valid) v = std::min<uint32_t>(v, (uint32_t)s->pos / 64u);
    s->tok_hist.resize((size_t)s->pos);
    s->last_L = 0;
    return 0;
}

// Commit an accepted path `path[0..n_keep-1]` from the last ink_forward_tree pass.
int ink_rollback_tree(ink_session *s, const int32_t *path, int n_keep, char *err, size_t errlen) {
    if (!s->last_is_tree || s->last_L < 1) { snprintf(err, errlen, "ink_rollback_tree with no active tree pass"); return -1; }
    if (n_keep < 1 || n_keep > s->last_L || n_keep > MAXB || path[0] != 0) {
        snprintf(err, errlen, "invalid tree path (n_keep=%d, last_L=%d)", n_keep, s->last_L);
        return -1;
    }
    const int32_t *btoks = (const int32_t *)s->b_tokens.contents;
    bool need_compact = false;
    for (int k = 0; k < n_keep; k++) {
        if (path[k] < 0 || path[k] >= s->last_L || (k > 0 && path[k] <= path[k - 1])) {
            snprintf(err, errlen, "invalid tree path[%d]=%d", k, path[k]);
            return -1;
        }
        if (path[k] != k) need_compact = true;
    }
    int last_idx = path[n_keep - 1];
    int32_t *am = (int32_t *)s->argmax_tok.contents;
    am[0] = am[last_idx];
    if (!s->greedy_only && !s->last_sampled_gpu && last_idx > 0)
        memcpy(s->logits.contents, (const float *)s->b_logits.contents + (size_t)last_idx * INK_VOCAB,
               (size_t)INK_VOCAB * sizeof(float));
    // Conv rollback: restore state to the last 3 tokens along the accepted path (always deferred since tree didn't mutate state).
    s->pending_rb_keep = n_keep;
    s->pending_rb_L = s->last_L;
    s->pending_rb_hidx[2] = 3u + (uint32_t)path[n_keep - 1];
    s->pending_rb_hidx[1] = n_keep >= 2 ? (3u + (uint32_t)path[n_keep - 2]) : 2u;
    s->pending_rb_hidx[0] = n_keep >= 3 ? (3u + (uint32_t)path[n_keep - 3]) : (n_keep == 2 ? 2u : 1u);
    if (need_compact) {
        s->pending_kv_compact = true;
        s->pending_kv_pos = (uint32_t)s->last_pos;
        s->pending_kv_keep = (uint32_t)n_keep;
        for (int k = 0; k < n_keep; k++) s->pending_kv_path[k] = (uint32_t)path[k];
    }
    if (s->dr) {
        s->pending_d_inject = true;
        s->pending_d_pos = (uint32_t)s->last_pos;
        s->pending_d_keep = (uint32_t)n_keep;
        for (int k = 0; k < n_keep; k++) s->pending_d_path[k] = (uint32_t)path[k];
    }
    for (int k = 0; k < n_keep; k++) s->tok_hist.push_back(btoks[path[k]]);
    s->pos = s->last_pos + n_keep;
    for (uint32_t &v : s->kv_bbox_valid) v = std::min<uint32_t>(v, (uint32_t)s->pos / 64u);
    s->last_L = 0;
    s->last_is_tree = false;
    return 0;
}

// ------------------------------------------------------------------ multi-session batched decode

// Advances n independent sessions (1 <= n <= MAXB) by 1 token each in a single shared GPU pass.
// Heavy weight-reading GEMMs (QKV, out_proj, router, MoE gate/up/down, lm_head) run batched across
// all n sessions; per-session stateful kernels (qkv_post, attn, post-convs, optional DSpark tap)
// dispatch onto each session's own KV/conv buffers inside the same compute encoder.
// Bitwise identical to individual ink_decode calls.
int ink_decode_batch(ink_session **sessions, const int32_t *tokens, int n, char *err, size_t errlen) {
    if (n < 1 || n > MAXB) { snprintf(err, errlen, "decode batch of %d sessions (1..%d)", n, MAXB); return -1; }
    if (n == 1) return ink_decode(sessions[0], tokens[0], err, errlen);
    ink_session *s = sessions[0];
    ink_model *m = s->m;
    bool all_greedy = true, any_lora = false, any_lora_gu = false;
    for (int t = 0; t < n; t++) {
        if (!sessions[t] || sessions[t]->m != m) { snprintf(err, errlen, "session %d null or model mismatch", t); return -1; }
        for (int u = 0; u < t; u++)
            if (sessions[u] == sessions[t]) { snprintf(err, errlen, "duplicate session in ink_decode_batch"); return -1; }
        if (sessions[t]->pos >= sessions[t]->max_ctx) { snprintf(err, errlen, "session %d context full (%d)", t, sessions[t]->max_ctx); return -1; }
        if (tokens[t] < 0 || tokens[t] >= VOCAB_REAL) { snprintf(err, errlen, "token %d out of range", tokens[t]); return -1; }
        if (!ensure_kv_cap(sessions[t], (uint32_t)(sessions[t]->pos + 1), 1u, err, errlen)) return -1;
        if (!sessions[t]->greedy_only) all_greedy = false;
        if (sessions[t]->lora && sessions[t]->lora_scale != 0.f) {
            any_lora = true;
            if (sessions[t]->lora->has_moe_gu) any_lora_gu = true;
        }
    }
    if (any_lora) ensure_lora_scratch(s, any_lora_gu);
    static const bool force_shortlist_db = getenv("INK_LM_SHORTLIST") != nullptr;
    const bool ok_lm_db = m->lm_head.t->type == GGUF_TYPE_Q6_K || m->lm_head.t->type == GGUF_TYPE_Q8_0;
    const bool use_shortlist_db = n <= MAXB && (all_greedy || force_shortlist_db) && ok_lm_db && !getenv("INK_NO_LM_SHORTLIST");
    float screen_window = 0.f;
    bool screen_samp = !use_shortlist_db && m->stream_lm_head && n <= MAXB && ok_lm_db && !getenv("INK_NO_LM_SHORTLIST");
    for (int t = 0; t < n; t++) {
        screen_samp = screen_samp && (sessions[t]->greedy_only || sessions[t]->screen_window > 0.f);
        screen_window = std::max(screen_window, sessions[t]->screen_window);
    }
    if ((use_shortlist_db || screen_samp) && !m->lm_q2_buf) ensure_lm_q2(m);
    @autoreleasepool {
        const uint32_t L = (uint32_t)n, B = MAXB;
        memcpy(s->b_tokens.contents, tokens, (size_t)n * sizeof(int32_t));
        const bool use_mtl4 = m->has_mtl4 && !m->streaming;
        id<MTLCommandBuffer> cb = use_mtl4 ? nil : new_cb(m);
        Enc E{m, nil, cb, nullptr, true};
        if (use_mtl4) {
            id more[MAXB] = {nil};
            for (int t = 1; t < n; t++) more[t - 1] = sessions[t]->s_res4;
            E.begin_mtl4(s, more, n - 1);
        } else {
            E.e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        }
        E.rinv = s->b_rinv; E.xh = s->b_xh;
        auto W0 = [&](int idx) { E.buf(m->weights, 0, idx); };
        const float sconv = 1.f / sqrtf(5.f), dconv = 1.f / sqrtf(9.f);
        const uint32_t S4 = 4 * H;

        auto mixb = [&](const std::vector<int> &idx, id<MTLBuffer> partial, const T *query, uint32_t nq, id<MTLBuffer> out,
                        bool raw, int write_slot, std::initializer_list<const T *> norms, uint32_t rbase) {
            MixbParams pr{(uint32_t)idx.size(), nq, raw ? 1u : 0u, write_slot, norms.size() ? 1u : 0u, {0}, {0}, rbase, B};
            for (size_t k = 0; k < idx.size(); k++) pr.idx[k] = (uint32_t)idx[k];
            int k = 0;
            for (const T *nw : norms) pr.norm_off[k++] = nw->off();
            E.use(@"mixk_b");
            E.b(s->b_slots, 0); E.b(partial, 1);
            if (query) E.w(*query, 2); else E.b(partial, 2);
            E.b(out, 3); E.p(pr, 4); W0(5); E.b(s->b_rinv, 6);
            E.tgs3(nq, L, 1, 576);
        };
        auto ctrlb = [&](const Layer &l, std::initializer_list<int> which, id<MTLBuffer> X, std::initializer_list<uint32_t> xrows,
                         std::initializer_list<uint32_t> mrows, id<MTLBuffer> out, std::initializer_list<uint32_t> orows,
                         std::initializer_list<uint32_t> xinv, std::initializer_list<uint32_t> minv,
                         std::initializer_list<const T *> norms) {
            CtrlbParams pr{};
            for (int c : which) {
                pr.down_off[pr.nslot] = l.ctrl_down[c].off(); pr.gain_off[pr.nslot] = l.ctrl_gain[c].off();
                pr.forget_off[pr.nslot] = l.ctrl_forget[c].off(); pr.nslot++;
            }
            int k = 0; for (uint32_t r : xrows) pr.xrow[k++] = r;
            k = 0; for (uint32_t r : mrows) pr.mrow[k++] = r;
            k = 0; for (uint32_t r : orows) pr.orow[k++] = r;
            k = 0; for (uint32_t r : xinv) pr.xinv[k++] = r;
            k = 0; for (uint32_t r : minv) pr.minv[k++] = r;
            k = 0; for (const T *nw : norms) pr.norm_off[k++] = nw->off();
            pr.xts = S4; pr.mts = S4; pr.ots = S4;
            E.use(@"ctrl_down_b");
            W0(0); E.b(X, 1); E.b(s->b_msgs, 2); E.b(s->b_low, 3); E.p(pr, 4); E.b(s->b_rinv, 5);
            E.tgs3(pr.nslot * 64, L, 1, 32);
            E.use(@"ctrl_up_b");
            W0(0); E.b(X, 1); E.b(s->b_msgs, 2); E.b(s->b_low, 3); E.b(out, 4); E.p(pr, 5);
            E.tgs3((H + 63) / 64, pr.nslot, L, 128);
            NormsbParams np{};
            for (uint32_t j = 0; j < pr.nslot; j++) { np.row[j] = pr.orow[j]; np.norm_off[j] = pr.norm_off[j]; }
            np.tstride = S4;
            E.use(@"norm_rows_b");
            E.b(out, 0); W0(1); E.p(np, 2);
            E.tgs3(pr.nslot, L, 1, 576);
        };
        struct In { id<MTLBuffer> b; size_t off; uint32_t ts; };
        auto mvsb = [&](std::initializer_list<std::pair<const T *, std::pair<uint32_t, uint32_t>>> segs, const In (&x)[3],
                        id<MTLBuffer> y, uint32_t yts, uint32_t ep, id<MTLBuffer> yout = nil) {
            MvsbParams pr{};
            uint32_t row = 0;
            bool use_rp = m->has_repack_dense && (ep == 0);
            for (auto &sg : segs) {
                const T &tt = *sg.first;
                if (tt.rp_off == UINT64_MAX || tt.rows() % 4 != 0 || tt.cols() % 256 != 0) use_rp = false;
            }
            for (auto &sg : segs) {
                const T &tt = *sg.first;
                pr.seg[pr.nseg++] = Seg{row, (uint32_t)tt.rows(), sg.second.first, sg.second.second, use_rp ? tt.rp_off : tt.off()};
                row += ((uint32_t)tt.rows() + 15) / 16 * 16;
                pr.cols = (uint32_t)tt.cols(); pr.row_bytes = tt.row_bytes();
            }
            pr.total_rows = row; pr.ep = ep; pr.L = L;
            for (int k = 0; k < 3; k++) pr.xts[k] = x[k].ts;
            pr.yts = yts;
            if (use_rp && dense_rotated(m->repack_dense_fmt)) {
                const T *ts[8] = {};
                uint32_t k = 0;
                for (auto &sg : segs) ts[k++] = sg.first;
                const Enc::RotIn in[3] = {{x[0].b, x[0].off, x[0].ts}, {x[1].b, x[1].off, x[1].ts}, {x[2].b, x[2].off, x[2].ts}};
                E.rot_mv(ts, pr, in, y, 0, nil, 0, nil, nil, nil, 0);
                return;
            }
            const uint32_t tg_rows = L <= 4 ? 16 : 8;
            static const bool no_target_tf = getenv("INK_NO_TARGET_TF") != nullptr;
            const bool use_sg_gemm = !m->has_neural_accel;
            static const int tf_min_l_env = getenv("INK_TARGET_TF_MINL") ? atoi(getenv("INK_TARGET_TF_MINL")) : 0;
            const int tf_min_l = tf_min_l_env > 0 ? tf_min_l_env : (use_sg_gemm ? 6 : 4);
            if (use_rp && !no_target_tf && (int)L >= tf_min_l && L <= 16u && s->b_xh && s->b_xs) {
                // Deduplicate up to 3 input slots and convert to half + per-32-group sum concurrently.
                uint32_t slot_map[3] = {0, 0, 0};
                bool used_in[3] = {false, false, false};
                for (auto &sg : segs) used_in[sg.second.first] = true;
                uint32_t n_prep = 0;
                uint32_t cols = pr.cols;
                const bool old_bar = E.auto_barrier;
                E.auto_barrier = false;
                for (uint32_t k = 0; k < 3; k++) {
                    if (!used_in[k] || !x[k].b) continue;
                    int dup = -1;
                    for (uint32_t j = 0; j < k; j++) {
                        if (used_in[j] && x[j].b == x[k].b && x[j].off == x[k].off && x[j].ts == x[k].ts) { dup = (int)slot_map[j]; break; }
                    }
                    if (dup >= 0) { slot_map[k] = (uint32_t)dup; continue; }
                    slot_map[k] = n_prep;
                    uint32_t pp[4] = {cols, L, x[k].ts, 0u};
                    E.use(@"mvsb_prep_xh");
                    E.b(x[k].b, 0, x[k].off);
                    E.buf(s->b_xh, (size_t)n_prep * 16u * 3072u * 2u, 1);
                    E.b(s->b_xs, 2, (size_t)n_prep * 96u * 16u);
                    E.bytes(pp, sizeof pp, 3);
                    E.tgs2(cols / 32u, L, 32, false);
                    n_prep++;
                }
                E.auto_barrier = old_bar;
                if (old_bar) E.barrier();

                PsegParams tp{};
                tp.ntok = L; tp.cols = cols; tp.yts = (ep == 0) ? yts : H;
                uint32_t row32 = 0;
                for (auto &sg : segs) {
                    const T &tt = *sg.first;
                    tp.seg[tp.nseg++] = Seg{row32, (uint32_t)tt.rows(), slot_map[sg.second.first], sg.second.second, tt.rp_off};
                    row32 += ((uint32_t)tt.rows() + 31u) / 32u * 32u;
                }
                id<MTLBuffer> dst_y = (ep == 0) ? y : s->b_y;
                if (use_sg_gemm) {
                    E.use(m->repack_dense_fmt == 3 ? @"mvs_b_sg_q3" : m->repack_dense_fmt == 2 ? @"mvs_b_sg_q4" : m->repack_dense_fmt == 1 ? @"mvs_b_sg_q6" : @"mvs_b_sg_q8");
                } else {
                    E.use(m->repack_dense_fmt == 3 ? @"mvs_b_tf_q3" : m->repack_dense_fmt == 2 ? @"mvs_b_tf_q4" : m->repack_dense_fmt == 1 ? @"mvs_b_tf_q6" : @"mvs_b_tf_q8");
                }
                E.buf(m->dense_repack_buf, 0, 0);
                for (uint32_t k = 0; k < 3; k++) {
                    uint32_t sk = k < n_prep ? k : 0u;
                    E.buf(s->b_xh, (size_t)sk * 16u * 3072u * 2u, 1 + k);
                    E.b(s->b_xs, 6 + k, (size_t)sk * 96u * 16u);
                }
                E.b(dst_y, 4); E.p(tp, 5);
                E.tgs2(row32 / 32u, use_sg_gemm ? ((L + 7u) / 8u) : 1u, use_sg_gemm ? 128u : 256u);
                return;
            }
            if (use_rp) {
                E.use(k_mvs_b_rp(m->repack_dense_fmt, L));
                E.buf(m->dense_repack_buf, 0, 0);
                for (int k = 0; k < 3; k++) E.b(x[k].b ? x[k].b : y, 1 + k, x[k].off);
                E.b(y, 4); E.b(y, 5); E.b(y, 6); E.b(yout ? yout : y, 7);
                E.p(pr, 8); E.b(y, 9); W0(10);
                E.tgs(row / tg_rows, 128);
                return;
            }
            E.use(L <= 4 ? @"mvs_b_4" : L <= 8 ? @"mvs_b_8" : @"mvs_b_16");
            W0(0);
            for (int k = 0; k < 3; k++) E.b(x[k].b ? x[k].b : y, 1 + k, x[k].off);
            E.b(y, 4); E.b(y, 5); E.b(y, 6); E.b(yout ? yout : y, 7);
            E.p(pr, 8); E.b(y, 9);
            E.tgs(row / tg_rows, 128);
        };

        int cur = 0, prelude = -1, bankb = -1;
        auto next_h = [&]() { for (int k = 0; k < 4; k++) if (k != cur && k != prelude && k != bankb) return k; return -1; };

        double gpu_total = 0.0;
        std::vector<id<MTLCommandBuffer>> inflight_cbs;
        int visits_in_cb = 0;
        bool kicked_run = false;
        const int split_k = cb_split_visits();
        auto kick_cb = [&]() {
            if (use_mtl4) { E.kick_mtl4(s); visits_in_cb = 0; kicked_run = true; return; }
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            inflight_cbs.push_back(cb);
            cb = new_cb(m);
            E.cb = cb;
            E.e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            visits_in_cb = 0;
            kicked_run = true;
        };
        auto flush_cb = [&](uint64_t wait_val) -> bool {
            if (use_mtl4) {
                return E.commit_mtl4(&gpu_total, err, errlen);
            }
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            [cb waitUntilCompleted];
            inflight_cbs.push_back(cb);
            for (id<MTLCommandBuffer> c : inflight_cbs) {
                if (c.status != MTLCommandBufferStatusCompleted) {
                    snprintf(err, errlen, "GPU error: %s", c.error.localizedDescription.UTF8String ?: "unknown");
                    return false;
                }
                gpu_total += c.GPUEndTime - c.GPUStartTime;
            }
            inflight_cbs.clear();
            if (s->ane_sdense_dec) s->ane_sdense_dec->wait_idle();
            if (s->ane_dffn_dec) s->ane_dffn_dec->wait_idle();
            for (auto &cs_slot : m->cache) cs_slot.gpu_done = 0;
            visits_in_cb = 0;
            kicked_run = false;
            if (wait_val != UINT64_MAX) {
                cb = new_cb(m);
                if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                E.cb = cb;
                E.e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            return true;
        };
        const uint32_t dummy_slot = 0;
        const uint32_t one = 1;

        E.auto_barrier = false;
        for (int t = 0; t < n; t++) flush_pending_conv(E, sessions[t]);
        E.auto_barrier = true;
        E.barrier();
        E.use(k_embed(m->embd.t->type, true));
        if (m->stream_embd) {
            if (!stage_embd(s, (const int32_t *)s->b_tokens.contents, L)) { snprintf(err, errlen, "token_embd pread failed"); return -1; }
            E.b(s->embd_tmp, 0); E.b(s->b_hb[cur], 1); E.b(s->embd_seq, 2); E.w(m->embd_norm, 3);
        } else {
            E.w(m->embd, 0); E.b(s->b_hb[cur], 1); E.b(s->b_tokens, 2); E.w(m->embd_norm, 3);
        }
        E.tgs(L, 192);

        std::vector<int> blocks, prelude_blocks, bank_blocks;
        int next_slot = 0;
        for (size_t vi = 0; vi < m->schedule.size(); vi++) {
            const int i = m->schedule[vi].layer, pass = m->schedule[vi].pass;
            const Layer &l = m->L[i];
            const bool global = is_global(i), bank = pass > 0;
            const size_t cs_base = vi * CONV_VISIT_FLOATS, hs_base = vi * HIST_VISIT_FLOATS;
            const size_t s_a = cs_base + 6 * KV_DIM, s_f = cs_base + 6 * KV_DIM + 3 * H;
            const size_t h_f = hs_base + 2 * 4 * KV_DIM + 4 * H;

            if (i == LOOP_START && prelude < 0) { prelude = cur; prelude_blocks = blocks; }
            else if (i == LOOP_START) {
                bank_blocks.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                bankb = cur; cur = prelude; blocks = prelude_blocks;
            }
            id<MTLBuffer> h = s->b_hb[cur];

            const int write_slot = i % BLOCK == 0 ? next_slot++ : -1;
            const T *nq = global ? &l.q_inp_norm : &l.attn_norm, *nk = global ? &l.k_inp_norm : &l.attn_norm,
                    *nv = global ? &l.v_inp_norm : &l.attn_norm;
            if (bank) mixb(blocks, h, i ? &l.attn_res_query : nullptr, global ? 3 : 1, s->b_mixed, i == 0, write_slot, {}, RI_MIXED);
            else if (global) mixb(blocks, h, &l.attn_res_query, 3, s->b_mixed, false, write_slot, {nq, nk, nv}, RI_MIXED);
            else mixb(blocks, h, i ? &l.attn_res_query : nullptr, 1, s->b_mixed, i == 0, write_slot, {nq}, RI_MIXED);
            if (write_slot >= 0) blocks.push_back(write_slot);

            In xin[3];
            if (bank) {
                mixb(bank_blocks, s->b_hb[bankb], &l.loop_msg_query, 4, s->b_msgs, false, -1, {}, RI_MSGS);
                const uint32_t r1 = global ? 1u : 0u, r2 = global ? 2u : 0u;
                ctrlb(l, {0, 1, 2}, s->b_mixed, {0, r1, r2}, {0, 1, 2}, s->b_xin, {0, 1, 2},
                      {RI_MIXED, RI_MIXED + r1, RI_MIXED + r2}, {RI_MSGS, RI_MSGS + 1, RI_MSGS + 2}, {nq, nk, nv});
                for (int k = 0; k < 3; k++) xin[k] = In{s->b_xin, (size_t)k * H, S4};
            } else {
                for (int k = 0; k < 3; k++) xin[k] = In{s->b_mixed, global ? (size_t)k * H : 0, S4};
            }
            if (global)
                mvsb({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                      {&l.k, {1, P_K}}, {&l.v, {2, P_V}}, {&l.k_conv_proj, {1, P_DK}}, {&l.v_conv_proj, {2, P_DV}}},
                     xin, s->b_proj, P_END, 0);
            else
                mvsb({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                      {&l.k, {1, P_K}}, {&l.v, {2, P_V}}}, xin, s->b_proj, P_END, 0);
            if (any_lora) {
                for (int t0 = 0; t0 < n; ) {
                    const ink_lora *lo = sessions[t0]->lora; float sc = sessions[t0]->lora_scale;
                    int t1 = t0 + 1;
                    while (t1 < n && sessions[t1]->lora == lo && sessions[t1]->lora_scale == sc) t1++;
                    if (lo && sc != 0.f && lo->L[i].has_attn_in) {
                        id<MTLBuffer> lx[3] = {xin[0].b, xin[1].b, xin[2].b};
                        size_t loff[3] = {xin[0].off + (size_t)t0 * S4, xin[1].off + (size_t)t0 * S4, xin[2].off + (size_t)t0 * S4};
                        uint32_t lts[3] = {S4, S4, S4};
                        E.lora_attn_in(lo, sc, i, global, lx, loff, lts, s->b_proj, (size_t)t0 * P_END, P_END, s->lora_mid, (uint32_t)(t1 - t0));
                    }
                    t0 = t1;
                }
            }

            // Per-session qkv_post + split-K attention into shared b_o, dispatched concurrently across sessions
            {
                Att2Params aps[MAXB];
                bool any_combine = false;
                E.auto_barrier = false;
                for (int t = 0; t < n; t++) {
                    ink_session *st = sessions[t];
                    const uint32_t pos = (uint32_t)st->pos;
                    const uint32_t kv_stride = global ? st->kv_cap : (uint32_t)RING;
                    const float tau = global ? 1.f + LOG_ALPHA * logf(fmaxf((pos + 1) / LOG_FLOOR, 1.f)) : 1.f;
                    QkvParams qp{pos, global ? 1u : 0u, global ? pos : pos % RING, tau, global ? dconv : sconv, kv_stride,
                                 l.q_clip.off(), l.rel_clip.off(), l.rel_bias.off(), l.k_conv.off(), l.v_conv.off()};
                    E.use(k_kv(@"qkv_post", st->kv_fmt));
                    W0(0); E.b(s->b_proj, 1, (size_t)t * P_END); E.b(st->conv_buf, 2, cs_base);
                    E.b(st->K[vi], 3); E.b(st->V[vi], 4);
                    E.b(s->b_qn, 5, (size_t)t * 3072); E.b(s->b_rel, 6, (size_t)t * 24 * 1024); E.p(qp, 7);
                    E.tgs(136, 32);
                }
                E.barrier();
                bool is_sp[MAXB] = {false};
                bool any_bbox = false, any_sp = false;
                for (int t = 0; t < n; t++) {
                    ink_session *st = sessions[t];
                    const uint32_t pos = (uint32_t)st->pos;
                    const uint32_t recent_lo = (pos + 1u > 1024u) ? ((pos + 1u - 1024u) / 64u) : 1u;
                    const uint32_t n_int = recent_lo > 1u ? (recent_lo - 1u) : 0u;
                    if (global && st->kv_sparse_k > 0 && st->K_bbox[vi] && n_int > st->kv_sparse_k && n_int <= 2048u) {
                        is_sp[t] = true; any_sp = true;
                        const uint32_t blk_stride = (st->kv_cap + 63u) / 64u;
                        if (st->kv_bbox_valid[vi] < recent_lo) {
                            KvBboxParams bp{st->kv_bbox_valid[vi], recent_lo - st->kv_bbox_valid[vi], st->kv_cap, blk_stride};
                            E.use(k_kv(@"kv_bbox_build", st->kv_fmt));
                            E.b(st->K[vi], 0); E.b(st->K_bbox[vi], 1); E.p(bp, 2);
                            E.tgs2(8, bp.nblks, 32);
                            st->kv_bbox_valid[vi] = recent_lo;
                            any_bbox = true;
                        }
                    }
                }
                if (any_bbox) E.barrier();
                if (any_sp) {
                    E.use(@"attn_bbox_select");
                    for (int t = 0; t < n; t++) {
                        if (!is_sp[t]) continue;
                        ink_session *st = sessions[t];
                        const uint32_t pos = (uint32_t)st->pos;
                        const uint32_t recent_lo = (pos + 1u - 1024u) / 64u, last_blk = pos / 64u;
                        const uint32_t K_sel = std::min<uint32_t>(st->kv_sparse_k, 200u);
                        const uint32_t blk_stride = (st->kv_cap + 63u) / 64u;
                        BboxSelParams sp{recent_lo, last_blk, K_sel, blk_stride, ATT_BBOX_MAX_SEL, 3072u, P_END, 0u};
                        E.b(s->b_qn, 0, (size_t)t * 3072); E.b(st->K_bbox[vi], 1);
                        E.b(s->b_proj, 2, (size_t)t * P_END); E.b(st->att_sel, 3); E.p(sp, 4);
                        E.tgs2(8, 1, 384);
                    }
                    E.barrier();
                }
                for (int t = 0; t < n; t++) {
                    ink_session *st = sessions[t];
                    const uint32_t pos = (uint32_t)st->pos;
                    const uint32_t kv_stride = global ? st->kv_cap : (uint32_t)RING;
                    if (is_sp[t]) {
                        const uint32_t recent_lo = (pos + 1u - 1024u) / 64u, last_blk = pos / 64u;
                        const uint32_t K_sel = std::min<uint32_t>(st->kv_sparse_k, 200u);
                        const uint32_t n_sel = 1u + K_sel + (last_blk - recent_lo + 1u);
                        const uint32_t nch = (n_sel + 3u) / 4u;
                        aps[t] = Att2Params{pos, 0u, n_sel, ATT_BBOX_MAX_SEL, ATT_CHUNK_GLOBAL, nch, kv_stride, 0u};
                        any_combine = true;
                        E.use(k_kv(@"attn_split_sparse", st->kv_fmt));
                        E.b(s->b_qn, 0, (size_t)t * 3072); E.b(st->K[vi], 1); E.b(st->V[vi], 2);
                        E.b(s->b_rel, 3, (size_t)t * 24 * 1024); E.b(st->att_scratch, 4);
                        E.b(s->b_proj, 5, (size_t)t * P_END); E.b(s->b_o, 6, (size_t)t * 3072); E.p(aps[t], 7);
                        E.b(st->att_sel, 8);
                        E.tgs3(8, nch, 1, 96);
                    } else {
                        const uint32_t lo = global ? 0u : (pos >= (uint32_t)WINDOW ? pos - WINDOW + 1 : 0u);
                        const uint32_t ch = global ? ATT_CHUNK_GLOBAL : ATT_CHUNK;
                        const uint32_t c0 = lo / ch, c1 = pos / ch, nch = c1 - c0 + 1u;
                        aps[t] = Att2Params{pos, global ? 0u : (uint32_t)RING, lo, c0, ch, nch, kv_stride, 0};
                        if (nch > 1) any_combine = true;
                        E.use(k_kv(@"attn_split", st->kv_fmt));
                        E.b(s->b_qn, 0, (size_t)t * 3072); E.b(st->K[vi], 1); E.b(st->V[vi], 2);
                        E.b(s->b_rel, 3, (size_t)t * 24 * 1024); E.b(st->att_scratch, 4);
                        E.b(s->b_proj, 5, (size_t)t * P_END); E.b(s->b_o, 6, (size_t)t * 3072); E.p(aps[t], 7);
                        E.tgs3(8, nch, 1, 96);
                    }
                }
                E.barrier();
                if (any_combine) {
                    E.use(@"attn_combine");
                    for (int t = 0; t < n; t++) {
                        if (aps[t].nchunks <= 1) continue;
                        E.b(sessions[t]->att_scratch, 0); E.b(s->b_proj, 1, (size_t)t * P_END);
                        E.b(s->b_o, 2, (size_t)t * 3072); E.p(aps[t], 3);
                        E.tgs(N_HEAD, 128);
                    }
                    E.barrier();
                }
                E.auto_barrier = true;
            }

            // Batched out_proj into b_y (stride H), then concurrent per-session attn_post_conv + residual into b_resid
            {
                const In xo[3] = {{s->b_o, 0, 3072}, {nil, 0, 0}, {nil, 0, 0}};
                mvsb({{&l.out, {0, 0}}}, xo, s->b_y, H, 0);
                if (any_lora) {
                    for (int t0 = 0; t0 < n; ) {
                        const ink_lora *lo = sessions[t0]->lora; float sc = sessions[t0]->lora_scale;
                        int t1 = t0 + 1;
                        while (t1 < n && sessions[t1]->lora == lo && sessions[t1]->lora_scale == sc) t1++;
                        if (lo && sc != 0.f && lo->L[i].d[LP_OUT].rank)
                            E.lora_out(lo, sc, i, s->b_o, (size_t)t0 * 3072, 3072, s->b_y, (size_t)t0 * H, H, s->lora_mid, (uint32_t)(t1 - t0));
                        t0 = t1;
                    }
                }
                Cp1Params cp{l.attn_post_conv.off(), sconv, write_slot >= 0 ? 0u : 1u, 0};
                E.auto_barrier = false;
                E.use(@"conv_post_1");
                for (int t = 0; t < n; t++) {
                    E.b(s->b_y, 0, (size_t)t * H); E.b(sessions[t]->conv_buf, 1, s_a);
                    E.b(h, 2, (size_t)t * H); E.b(s->b_resid, 3, (size_t)t * H); W0(4); E.p(cp, 5);
                    E.grid1(H);
                }
                E.auto_barrier = true;
                E.barrier();
            }

            size_t ffn_off = 0;
            if (bank) {
                mixb(blocks, s->b_resid, &l.ffn_res_query, 1, s->b_y, false, -1, {}, RI_FFN);
                ctrlb(l, {3}, s->b_y, {0}, {3}, s->b_y, {1}, {RI_FFN}, {RI_MSGS + 3}, {&l.ffn_norm});
                ffn_off = H;
            } else {
                mixb(blocks, s->b_resid, &l.ffn_res_query, 1, s->b_y, false, -1, {&l.ffn_norm}, RI_FFN);
            }

            E.use(@"mv_f32_b");
            uint32_t rp[4] = {m->n_experts[i], (uint32_t)H, L, S4};
            E.w(l.router, 0); E.b(s->b_y, 1, ffn_off); E.b(s->b_router, 2); E.bytes(rp, sizeof rp, 3);
            E.tgs(32, 128);
            const uint32_t L_pk = L | (m->top_k << 16);
            E.use(@"route_group_b");
            E.b(s->b_router, 0); E.w(l.router_bias, 1); E.b(s->b_ids, 2); E.b(s->b_wts, 3); E.b(s->b_counts, 4);
            E.b(s->b_lists, 5); E.b(s->b_active, 6); E.p(L_pk, 7);
            E.tgs(1, std::max<uint32_t>(128, 32 * L));
            uint32_t slot_map[128] = {0};
            const bool streamed = !l.pinned;
            if (streamed) {
                if (!flush_cb(UINT64_MAX)) return -1;
                const uint32_t *act_ptr = (const uint32_t *)s->b_active.contents;
                uint64_t wait_val = ensure_experts(m, i, act_ptr, (int)act_ptr[128], slot_map);
                cb = new_cb(m);
                if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                E.cb = cb;
                E.e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            const uint32_t maxact = std::min<uint32_t>(m->n_experts[i], m->top_k * L);
            const bool rp_moe = m->has_repack_moe;
            bool has_gu_lora = false;
            if (any_lora_gu) {
                for (int t = 0; t < n; t++) {
                    const ink_lora *lo = sessions[t]->lora;
                    if (lo && sessions[t]->lora_scale != 0.f && (lo->L[i].gate.rank || lo->L[i].up.rank)) { has_gu_lora = true; break; }
                }
                if (has_gu_lora) {
                    for (int t0 = 0; t0 < n; ) {
                        const ink_lora *lo = sessions[t0]->lora; float sc = sessions[t0]->lora_scale;
                        int t1 = t0 + 1;
                        while (t1 < n && sessions[t1]->lora == lo && sessions[t1]->lora_scale == sc) t1++;
                        E.lora_moe_gu(lo, sc, i, s->b_y, ffn_off + (size_t)t0 * S4, S4, s->lora_mid, s->lora_gu,
                                      (size_t)t0 * 8 * 2 * FF, nil, l.router_bias, s->b_ids, (size_t)t0 * 8, true, (uint32_t)(t1 - t0), true);
                        t0 = t1;
                    }
                }
            }
            MoeParams gp{FF, H, l.gate_up.row_bytes(),
                         streamed ? m->cache_stride_for(i) : (rp_moe ? l.rp_exp_stride : l.gate_up.row_bytes() * l.gate_up.rows()),
                         0, 0, (streamed ? 1u : 0u) | (has_gu_lora ? 2u : 0u)};
            E.use(k_gate_up_b(l.gate_up.t->type, rp_moe));
            if (streamed) E.buf(m->cache_buf_for(i), 0, 0);
            else if (rp_moe) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.gate_up.rp_off, 0);
            else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.gate_up.res_off, 0);
            else E.w(l.gate_up, 0);
            E.b(s->b_y, 1, ffn_off); E.b(s->b_act, 2); E.p(gp, 3); E.b(s->b_counts, 4);
            E.b(s->b_lists, 5); E.b(s->b_active, 6); E.p(S4, 7);
            if (streamed) E.bytes(slot_map, sizeof slot_map, 8); else E.p(dummy_slot, 8);
            E.b(has_gu_lora ? s->lora_gu : s->b_act, 9);
            E.tgs3(maxact, k_gate_up_b_y(l.gate_up.t->type, rp_moe, FF), 1, k_gate_up_b_t(l.gate_up.t->type, rp_moe));
            MoeParams dp{FF, FF, l.down.row_bytes(),
                         streamed ? m->cache_stride_for(i) : (rp_moe ? l.rp_exp_stride : l.down.row_bytes() * l.down.rows()),
                         l.ffn_post_conv.off(), sconv, streamed ? 1u : 0u};
            E.use(k_down_b(l.down.t->type, rp_moe));
            if (streamed) E.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
            else if (rp_moe) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.down.rp_off, 0);
            else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.down.res_off, 0);
            else E.w(l.down, 0);
            E.b(s->b_act, 1); E.b(s->b_z, 2); E.p(dp, 3); E.b(s->b_counts, 4); E.b(s->b_lists, 5); E.b(s->b_active, 6);
            if (streamed) E.bytes(slot_map, sizeof slot_map, 7); else E.p(dummy_slot, 7);
            E.tgs3(maxact, k_down_b_y(l.down.t->type, rp_moe, H), 1, k_down_b_thr(m, l.down.t->type, rp_moe));
            if (any_lora) {
                for (int t0 = 0; t0 < n; ) {
                    const ink_lora *lo = sessions[t0]->lora; float sc = sessions[t0]->lora_scale;
                    int t1 = t0 + 1;
                    while (t1 < n && sessions[t1]->lora == lo && sessions[t1]->lora_scale == sc) t1++;
                    if (lo && sc != 0.f && lo->L[i].down.rank)
                        E.lora_moe_dn_b(lo, sc, i, s->b_act, (size_t)t0 * 8 * FF, s->lora_mid, s->b_z, (size_t)t0 * 8 * H,
                                        s->b_ids, (size_t)t0 * 8, l.router_bias, (uint32_t)(t1 - t0));
                    t0 = t1;
                }
            }

            const int nh = next_h();
            MoecParams mc1{1u, 0u, {0}};
            E.auto_barrier = false;
            E.use(@"moe_combine_b");
            for (int t = 0; t < n; t++) {
                E.b(s->b_z, 0, (size_t)t * 8 * H); E.b(s->b_wts, 1, (size_t)t * 8);
                E.b(s->b_hb[nh], 2, (size_t)t * H); E.p(dp, 3);
                E.b(sessions[t]->conv_buf, 4, s_f); E.b(s->b_resid, 5, (size_t)t * H);
                W0(6); E.b(sessions[t]->hist_buf, 7, h_f); E.p(mc1, 8);
                E.grid1(H);
            }
            E.auto_barrier = true;
            E.barrier();
            cur = nh;
            if (vi == DTAP0 || vi == DTAP1 || vi == DTAP2) {
                const uint32_t dslot = vi == DTAP0 ? 0u : vi == DTAP1 ? 1u : 2u;
                bool any_dr = false;
                E.auto_barrier = false;
                for (int t = 0; t < n; t++)
                    if (sessions[t]->dr) { dspark_tap(E, sessions[t], s->b_hb[cur], H, dslot, 1, (size_t)t * H); any_dr = true; }
                E.auto_barrier = true;
                if (any_dr) E.barrier();
            }
            visits_in_cb++;
            if (split_k > 0 && !kicked_run && visits_in_cb >= split_k &&
                vi + 4 < m->schedule.size() && m->L[m->schedule[vi + 1].layer].pinned)
                kick_cb();
        }

        mixb(blocks, s->b_hb[cur], &m->out_res_query, 1, s->b_y, false, -1, {&m->out_norm}, RI_OUT);
        if ((use_shortlist_db || screen_samp) && m->lm_q2_buf) {
            if (m->stream_lm_head)
                E.lm_head_shortlist_batch(s->b_y, S4, L, s->b_logits, s->lm_part, s->lm_cand_buf, s->argmax_tok, s->lm_x_shared);
            else
                E.lm_head_shortlist_batch(s->b_y, S4, L, s->b_logits, s->lm_part, s->b_z, s->argmax_tok);
        } else if (!m->stream_lm_head) {
            const uint32_t tg_rows = L <= 4 ? 16 : 8;
            uint32_t nparts = (((uint32_t)m->lm_head.rows() + 15) / 16 * 16) / tg_rows;
            if (m->lm_head.t->type == GGUF_TYPE_Q6_K) {
                MvsbParams pr{};
                pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                pr.total_rows = ((uint32_t)m->lm_head.rows() + 15) / 16 * 16;
                pr.ep = all_greedy ? 4u : 1u; pr.L = L; pr.xts[0] = S4; pr.yts = INK_VOCAB;
                E.use(L <= 4 ? @"lm_head_q6_K_b_4" : L <= 8 ? @"lm_head_q6_K_b_8" : @"lm_head_q6_K_b_16");
                E.buf(m->lm_buf(), 0, 0); E.b(s->b_y, 1); E.b(s->b_logits, 2); E.b(s->lm_part, 3); E.p(pr, 4);
                E.tgs(nparts, 128);
            } else {
                const In xo[3] = {{s->b_y, 0, S4}, {nil, 0, 0}, {nil, 0, 0}};
                mvsb({{&m->lm_head, {0, 0}}}, xo, s->b_logits, INK_VOCAB, all_greedy ? 4u : 1u, s->lm_part);
            }
            E.use(@"lm_argmax");
            E.b(s->lm_part, 0); E.b(s->argmax_tok, 1); E.p(nparts, 2);
            E.tgs(L, 1024);
        }
        for (int t = 0; t < n; t++) {
            if (sessions[t]->dr) {
                dspark_tap(E, sessions[t], s->b_y, S4, 3, 1, (size_t)t * S4);
                dspark_inject(E, sessions[t], 1, (uint32_t)sessions[t]->pos);
            }
        }
        if (!flush_cb(UINT64_MAX)) return -1;
        if (m->stream_lm_head) {
            if (use_shortlist_db && m->lm_q2_buf) {
                if (!finish_streamed_lm_argmax(s, L)) { snprintf(err, errlen, "pread failed in streamed lm_head decode_batch"); return -1; }
            } else {
                const bool ok = all_greedy ? run_streamed_lm_head_full_batch(s, s->b_y, 0, S4, L, s->b_logits, 4u, &gpu_total, err, errlen)
                    : streamed_lm_sampling_logits(s, s->b_y, S4, L, screen_samp && m->lm_q2_buf, screen_window, &gpu_total, err, errlen);
                if (!ok) return -1;
            }
        }
        const float *bl = (const float *)s->b_logits.contents;
        const int32_t *am = (const int32_t *)s->argmax_tok.contents;
        for (int t = 0; t < n; t++) {
            ink_session *st = sessions[t];
            if (t > 0 && !all_greedy) memcpy(st->logits.contents, bl + (size_t)t * INK_VOCAB, (size_t)INK_VOCAB * sizeof(float));
            ((int32_t *)st->argmax_tok.contents)[0] = am[t];
            st->gpu_seconds = gpu_total / (double)n;
            st->last_L = 0;
            st->pos++;
            st->tok_hist.push_back(tokens[t]);
        }
    }
    return 0;
}

// Multi-session variable-length speculative forward: feeds lens[t] >= 1 tokens to session t
// (total sum(lens) <= MAXB) in a single shared GPU pass, recording per-session conv history so
// each session can independently call ink_rollback afterward.
int ink_forward_batch(ink_session **sessions, const int32_t *tokens, const int *lens, int n,
                      char *err, size_t errlen) {
    if (n < 1 || n > MAXB) { snprintf(err, errlen, "forward batch of %d sessions (1..%d)", n, MAXB); return -1; }
    if (n == 1) return forward_impl(sessions[0], tokens, nullptr, lens[0], nullptr, 0, nullptr, nullptr, err, errlen);
    ink_session *s = sessions[0];
    ink_model *m = s->m;
    int offs[MAXB] = {0}, total_L = 0;
    bool all_greedy = true, any_lora = false, any_lora_gu = false;
    for (int t = 0; t < n; t++) {
        if (!sessions[t] || sessions[t]->m != m) { snprintf(err, errlen, "session %d null or model mismatch", t); return -1; }
        for (int u = 0; u < t; u++)
            if (sessions[u] == sessions[t]) { snprintf(err, errlen, "duplicate session in ink_forward_batch"); return -1; }
        if (lens[t] < 1) { snprintf(err, errlen, "session %d invalid len %d", t, lens[t]); return -1; }
        offs[t] = total_L;
        total_L += lens[t];
        if (total_L > MAXB) { snprintf(err, errlen, "forward batch total tokens %d > %d", total_L, MAXB); return -1; }
        if (sessions[t]->pos + lens[t] > sessions[t]->max_ctx) {
            snprintf(err, errlen, "session %d context full (%d)", t, sessions[t]->max_ctx); return -1;
        }
        for (int k = 0; k < lens[t]; k++) {
            int32_t tk = tokens[offs[t] + k];
            if (tk < 0 || tk >= VOCAB_REAL) { snprintf(err, errlen, "token %d out of range", tk); return -1; }
        }
        if (!ensure_kv_cap(sessions[t], (uint32_t)(sessions[t]->pos + lens[t]), (uint32_t)lens[t], err, errlen)) return -1;
        if (!sessions[t]->greedy_only) all_greedy = false;
        if (sessions[t]->lora && sessions[t]->lora_scale != 0.f) {
            any_lora = true;
            if (sessions[t]->lora->has_moe_gu) any_lora_gu = true;
        }
    }
    if (any_lora) ensure_lora_scratch(s, any_lora_gu);
    static const bool force_shortlist_fb = getenv("INK_LM_SHORTLIST") != nullptr;
    const bool ok_lm_fb = m->lm_head.t->type == GGUF_TYPE_Q6_K || m->lm_head.t->type == GGUF_TYPE_Q8_0;
    const bool use_shortlist_fb = total_L <= MAXB && (all_greedy || force_shortlist_fb) && ok_lm_fb && !getenv("INK_NO_LM_SHORTLIST");
    float screen_window = 0.f;
    bool screen_samp = !use_shortlist_fb && m->stream_lm_head && total_L <= MAXB && ok_lm_fb && !getenv("INK_NO_LM_SHORTLIST");
    for (int t = 0; t < n; t++) {
        screen_samp = screen_samp && (sessions[t]->greedy_only || sessions[t]->screen_window > 0.f);
        screen_window = std::max(screen_window, sessions[t]->screen_window);
    }
    if ((use_shortlist_fb || screen_samp) && !m->lm_q2_buf) ensure_lm_q2(m);
    @autoreleasepool {
        const uint32_t L = (uint32_t)total_L, B = MAXB;
        memcpy(s->b_tokens.contents, tokens, (size_t)total_L * sizeof(int32_t));
        const bool use_mtl4 = m->has_mtl4 && !m->streaming;
        id<MTLCommandBuffer> cb = use_mtl4 ? nil : new_cb(m);
        Enc E{m, nil, cb, nullptr, true};
        if (use_mtl4) {
            id more[MAXB] = {nil};
            for (int t = 1; t < n; t++) more[t - 1] = sessions[t]->s_res4;
            E.begin_mtl4(s, more, n - 1);
        } else {
            E.e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        }
        E.rinv = s->b_rinv; E.xh = s->b_xh;
        auto W0 = [&](int idx) { E.buf(m->weights, 0, idx); };
        const float sconv = 1.f / sqrtf(5.f), dconv = 1.f / sqrtf(9.f);
        const uint32_t S4 = 4 * H;

        auto mixb = [&](const std::vector<int> &idx, id<MTLBuffer> partial, const T *query, uint32_t nq, id<MTLBuffer> out,
                        bool raw, int write_slot, std::initializer_list<const T *> norms, uint32_t rbase) {
            MixbParams pr{(uint32_t)idx.size(), nq, raw ? 1u : 0u, write_slot, norms.size() ? 1u : 0u, {0}, {0}, rbase, B};
            for (size_t k = 0; k < idx.size(); k++) pr.idx[k] = (uint32_t)idx[k];
            int k = 0;
            for (const T *nw : norms) pr.norm_off[k++] = nw->off();
            E.use(@"mixk_b");
            E.b(s->b_slots, 0); E.b(partial, 1);
            if (query) E.w(*query, 2); else E.b(partial, 2);
            E.b(out, 3); E.p(pr, 4); W0(5); E.b(s->b_rinv, 6);
            E.tgs3(nq, L, 1, 576);
        };
        auto ctrlb = [&](const Layer &l, std::initializer_list<int> which, id<MTLBuffer> X, std::initializer_list<uint32_t> xrows,
                         std::initializer_list<uint32_t> mrows, id<MTLBuffer> out, std::initializer_list<uint32_t> orows,
                         std::initializer_list<uint32_t> xinv, std::initializer_list<uint32_t> minv,
                         std::initializer_list<const T *> norms) {
            CtrlbParams pr{};
            for (int c : which) {
                pr.down_off[pr.nslot] = l.ctrl_down[c].off(); pr.gain_off[pr.nslot] = l.ctrl_gain[c].off();
                pr.forget_off[pr.nslot] = l.ctrl_forget[c].off(); pr.nslot++;
            }
            int k = 0; for (uint32_t r : xrows) pr.xrow[k++] = r;
            k = 0; for (uint32_t r : mrows) pr.mrow[k++] = r;
            k = 0; for (uint32_t r : orows) pr.orow[k++] = r;
            k = 0; for (uint32_t r : xinv) pr.xinv[k++] = r;
            k = 0; for (uint32_t r : minv) pr.minv[k++] = r;
            k = 0; for (const T *nw : norms) pr.norm_off[k++] = nw->off();
            pr.xts = S4; pr.mts = S4; pr.ots = S4;
            E.use(@"ctrl_down_b");
            W0(0); E.b(X, 1); E.b(s->b_msgs, 2); E.b(s->b_low, 3); E.p(pr, 4); E.b(s->b_rinv, 5);
            E.tgs3(pr.nslot * 64, L, 1, 32);
            E.use(@"ctrl_up_b");
            W0(0); E.b(X, 1); E.b(s->b_msgs, 2); E.b(s->b_low, 3); E.b(out, 4); E.p(pr, 5);
            E.tgs3((H + 63) / 64, pr.nslot, L, 128);
            NormsbParams np{};
            for (uint32_t j = 0; j < pr.nslot; j++) { np.row[j] = pr.orow[j]; np.norm_off[j] = pr.norm_off[j]; }
            np.tstride = S4;
            E.use(@"norm_rows_b");
            E.b(out, 0); W0(1); E.p(np, 2);
            E.tgs3(pr.nslot, L, 1, 576);
        };
        struct In { id<MTLBuffer> b; size_t off; uint32_t ts; };
        auto mvsb = [&](std::initializer_list<std::pair<const T *, std::pair<uint32_t, uint32_t>>> segs, const In (&x)[3],
                        id<MTLBuffer> y, uint32_t yts, uint32_t ep, id<MTLBuffer> yout = nil) {
            MvsbParams pr{};
            uint32_t row = 0;
            bool use_rp = m->has_repack_dense && (ep == 0);
            for (auto &sg : segs) {
                const T &tt = *sg.first;
                if (tt.rp_off == UINT64_MAX || tt.rows() % 4 != 0 || tt.cols() % 256 != 0) use_rp = false;
            }
            for (auto &sg : segs) {
                const T &tt = *sg.first;
                pr.seg[pr.nseg++] = Seg{row, (uint32_t)tt.rows(), sg.second.first, sg.second.second, use_rp ? tt.rp_off : tt.off()};
                row += ((uint32_t)tt.rows() + 15) / 16 * 16;
                pr.cols = (uint32_t)tt.cols(); pr.row_bytes = tt.row_bytes();
            }
            pr.total_rows = row; pr.ep = ep; pr.L = L;
            for (int k = 0; k < 3; k++) pr.xts[k] = x[k].ts;
            pr.yts = yts;
            if (use_rp && dense_rotated(m->repack_dense_fmt)) {
                const T *ts[8] = {};
                uint32_t k = 0;
                for (auto &sg : segs) ts[k++] = sg.first;
                const Enc::RotIn in[3] = {{x[0].b, x[0].off, x[0].ts}, {x[1].b, x[1].off, x[1].ts}, {x[2].b, x[2].off, x[2].ts}};
                E.rot_mv(ts, pr, in, y, 0, nil, 0, nil, nil, nil, 0);
                return;
            }
            const uint32_t tg_rows = L <= 4 ? 16 : 8;
            static const bool no_target_tf = getenv("INK_NO_TARGET_TF") != nullptr;
            const bool use_sg_gemm = !m->has_neural_accel;
            static const int tf_min_l_env = getenv("INK_TARGET_TF_MINL") ? atoi(getenv("INK_TARGET_TF_MINL")) : 0;
            const int tf_min_l = tf_min_l_env > 0 ? tf_min_l_env : (use_sg_gemm ? 6 : 4);
            if (use_rp && !no_target_tf && (int)L >= tf_min_l && L <= 16u && s->b_xh && s->b_xs) {
                // Deduplicate up to 3 input slots and convert to half + per-32-group sum concurrently.
                uint32_t slot_map[3] = {0, 0, 0};
                bool used_in[3] = {false, false, false};
                for (auto &sg : segs) used_in[sg.second.first] = true;
                uint32_t n_prep = 0;
                uint32_t cols = pr.cols;
                const bool old_bar = E.auto_barrier;
                E.auto_barrier = false;
                for (uint32_t k = 0; k < 3; k++) {
                    if (!used_in[k] || !x[k].b) continue;
                    int dup = -1;
                    for (uint32_t j = 0; j < k; j++) {
                        if (used_in[j] && x[j].b == x[k].b && x[j].off == x[k].off && x[j].ts == x[k].ts) { dup = (int)slot_map[j]; break; }
                    }
                    if (dup >= 0) { slot_map[k] = (uint32_t)dup; continue; }
                    slot_map[k] = n_prep;
                    uint32_t pp[4] = {cols, L, x[k].ts, 0u};
                    E.use(@"mvsb_prep_xh");
                    E.b(x[k].b, 0, x[k].off);
                    E.buf(s->b_xh, (size_t)n_prep * 16u * 3072u * 2u, 1);
                    E.b(s->b_xs, 2, (size_t)n_prep * 96u * 16u);
                    E.bytes(pp, sizeof pp, 3);
                    E.tgs2(cols / 32u, L, 32, false);
                    n_prep++;
                }
                E.auto_barrier = old_bar;
                if (old_bar) E.barrier();

                PsegParams tp{};
                tp.ntok = L; tp.cols = cols; tp.yts = (ep == 0) ? yts : H;
                uint32_t row32 = 0;
                for (auto &sg : segs) {
                    const T &tt = *sg.first;
                    tp.seg[tp.nseg++] = Seg{row32, (uint32_t)tt.rows(), slot_map[sg.second.first], sg.second.second, tt.rp_off};
                    row32 += ((uint32_t)tt.rows() + 31u) / 32u * 32u;
                }
                id<MTLBuffer> dst_y = (ep == 0) ? y : s->b_y;
                if (use_sg_gemm) {
                    E.use(m->repack_dense_fmt == 3 ? @"mvs_b_sg_q3" : m->repack_dense_fmt == 2 ? @"mvs_b_sg_q4" : m->repack_dense_fmt == 1 ? @"mvs_b_sg_q6" : @"mvs_b_sg_q8");
                } else {
                    E.use(m->repack_dense_fmt == 3 ? @"mvs_b_tf_q3" : m->repack_dense_fmt == 2 ? @"mvs_b_tf_q4" : m->repack_dense_fmt == 1 ? @"mvs_b_tf_q6" : @"mvs_b_tf_q8");
                }
                E.buf(m->dense_repack_buf, 0, 0);
                for (uint32_t k = 0; k < 3; k++) {
                    uint32_t sk = k < n_prep ? k : 0u;
                    E.buf(s->b_xh, (size_t)sk * 16u * 3072u * 2u, 1 + k);
                    E.b(s->b_xs, 6 + k, (size_t)sk * 96u * 16u);
                }
                E.b(dst_y, 4); E.p(tp, 5);
                E.tgs2(row32 / 32u, use_sg_gemm ? ((L + 7u) / 8u) : 1u, use_sg_gemm ? 128u : 256u);
                return;
            }
            if (use_rp) {
                E.use(k_mvs_b_rp(m->repack_dense_fmt, L));
                E.buf(m->dense_repack_buf, 0, 0);
                for (int k = 0; k < 3; k++) E.b(x[k].b ? x[k].b : y, 1 + k, x[k].off);
                E.b(y, 4); E.b(y, 5); E.b(y, 6); E.b(yout ? yout : y, 7);
                E.p(pr, 8); E.b(y, 9); W0(10);
                E.tgs(row / tg_rows, 128);
                return;
            }
            E.use(L <= 4 ? @"mvs_b_4" : L <= 8 ? @"mvs_b_8" : @"mvs_b_16");
            W0(0);
            for (int k = 0; k < 3; k++) E.b(x[k].b ? x[k].b : y, 1 + k, x[k].off);
            E.b(y, 4); E.b(y, 5); E.b(y, 6); E.b(yout ? yout : y, 7);
            E.p(pr, 8); E.b(y, 9);
            E.tgs(row / tg_rows, 128);
        };

        int cur = 0, prelude = -1, bankb = -1;
        auto next_h = [&]() { for (int k = 0; k < 4; k++) if (k != cur && k != prelude && k != bankb) return k; return -1; };

        double gpu_total = 0.0;
        std::vector<id<MTLCommandBuffer>> inflight_cbs;
        int visits_in_cb = 0;
        bool kicked_run = false;
        const int split_k = cb_split_visits();
        auto kick_cb = [&]() {
            if (use_mtl4) { E.kick_mtl4(s); visits_in_cb = 0; kicked_run = true; return; }
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            inflight_cbs.push_back(cb);
            cb = new_cb(m);
            E.cb = cb;
            E.e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            visits_in_cb = 0;
            kicked_run = true;
        };
        auto flush_cb = [&](uint64_t wait_val) -> bool {
            if (use_mtl4) return E.commit_mtl4(&gpu_total, err, errlen);
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            [cb waitUntilCompleted];
            inflight_cbs.push_back(cb);
            for (id<MTLCommandBuffer> c : inflight_cbs) {
                if (c.status != MTLCommandBufferStatusCompleted) {
                    snprintf(err, errlen, "GPU error: %s", c.error.localizedDescription.UTF8String ?: "unknown");
                    return false;
                }
                gpu_total += c.GPUEndTime - c.GPUStartTime;
            }
            inflight_cbs.clear();
            if (s->ane_sdense_dec) s->ane_sdense_dec->wait_idle();
            if (s->ane_dffn_dec) s->ane_dffn_dec->wait_idle();
            for (auto &cs_slot : m->cache) cs_slot.gpu_done = 0;
            visits_in_cb = 0;
            kicked_run = false;
            if (wait_val != UINT64_MAX) {
                cb = new_cb(m);
                if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                E.cb = cb;
                E.e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            return true;
        };
        const uint32_t dummy_slot = 0;

        E.auto_barrier = false;
        for (int t = 0; t < n; t++) flush_pending_conv(E, sessions[t]);
        E.auto_barrier = true;
        E.barrier();
        E.use(k_embed(m->embd.t->type, true));
        if (m->stream_embd) {
            if (!stage_embd(s, (const int32_t *)s->b_tokens.contents, L)) { snprintf(err, errlen, "token_embd pread failed"); return -1; }
            E.b(s->embd_tmp, 0); E.b(s->b_hb[cur], 1); E.b(s->embd_seq, 2); E.w(m->embd_norm, 3);
        } else {
            E.w(m->embd, 0); E.b(s->b_hb[cur], 1); E.b(s->b_tokens, 2); E.w(m->embd_norm, 3);
        }
        E.tgs(L, 192);

        std::vector<int> blocks, prelude_blocks, bank_blocks;
        int next_slot = 0;
        for (size_t vi = 0; vi < m->schedule.size(); vi++) {
            const int i = m->schedule[vi].layer, pass = m->schedule[vi].pass;
            const Layer &l = m->L[i];
            const bool global = is_global(i), bank = pass > 0;
            const size_t cs_base = vi * CONV_VISIT_FLOATS, hs_base = vi * HIST_VISIT_FLOATS;
            const size_t s_a = cs_base + 6 * KV_DIM, s_f = cs_base + 6 * KV_DIM + 3 * H;

            if (i == LOOP_START && prelude < 0) { prelude = cur; prelude_blocks = blocks; }
            else if (i == LOOP_START) {
                bank_blocks.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                bankb = cur; cur = prelude; blocks = prelude_blocks;
            }
            id<MTLBuffer> h = s->b_hb[cur];

            const int write_slot = i % BLOCK == 0 ? next_slot++ : -1;
            const T *nq = global ? &l.q_inp_norm : &l.attn_norm, *nk = global ? &l.k_inp_norm : &l.attn_norm,
                    *nv = global ? &l.v_inp_norm : &l.attn_norm;
            if (bank) mixb(blocks, h, i ? &l.attn_res_query : nullptr, global ? 3 : 1, s->b_mixed, i == 0, write_slot, {}, RI_MIXED);
            else if (global) mixb(blocks, h, &l.attn_res_query, 3, s->b_mixed, false, write_slot, {nq, nk, nv}, RI_MIXED);
            else mixb(blocks, h, i ? &l.attn_res_query : nullptr, 1, s->b_mixed, i == 0, write_slot, {nq}, RI_MIXED);
            if (write_slot >= 0) blocks.push_back(write_slot);

            In xin[3];
            if (bank) {
                mixb(bank_blocks, s->b_hb[bankb], &l.loop_msg_query, 4, s->b_msgs, false, -1, {}, RI_MSGS);
                const uint32_t r1 = global ? 1u : 0u, r2 = global ? 2u : 0u;
                ctrlb(l, {0, 1, 2}, s->b_mixed, {0, r1, r2}, {0, 1, 2}, s->b_xin, {0, 1, 2},
                      {RI_MIXED, RI_MIXED + r1, RI_MIXED + r2}, {RI_MSGS, RI_MSGS + 1, RI_MSGS + 2}, {nq, nk, nv});
                for (int k = 0; k < 3; k++) xin[k] = In{s->b_xin, (size_t)k * H, S4};
            } else {
                for (int k = 0; k < 3; k++) xin[k] = In{s->b_mixed, global ? (size_t)k * H : 0, S4};
            }
            if (global)
                mvsb({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                      {&l.k, {1, P_K}}, {&l.v, {2, P_V}}, {&l.k_conv_proj, {1, P_DK}}, {&l.v_conv_proj, {2, P_DV}}},
                     xin, s->b_proj, P_END, 0);
            else
                mvsb({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                      {&l.k, {1, P_K}}, {&l.v, {2, P_V}}}, xin, s->b_proj, P_END, 0);
            if (any_lora) {
                for (int t0 = 0; t0 < n; ) {
                    const ink_lora *lo = sessions[t0]->lora; float sc = sessions[t0]->lora_scale;
                    int t1 = t0 + 1;
                    while (t1 < n && sessions[t1]->lora == lo && sessions[t1]->lora_scale == sc) t1++;
                    if (lo && sc != 0.f && lo->L[i].has_attn_in) {
                        uint32_t tok0 = (uint32_t)offs[t0];
                        uint32_t cnt_t = (uint32_t)(offs[t1 - 1] + lens[t1 - 1] - offs[t0]);
                        id<MTLBuffer> lx[3] = {xin[0].b, xin[1].b, xin[2].b};
                        size_t loff[3] = {xin[0].off + (size_t)tok0 * S4, xin[1].off + (size_t)tok0 * S4, xin[2].off + (size_t)tok0 * S4};
                        uint32_t lts[3] = {S4, S4, S4};
                        E.lora_attn_in(lo, sc, i, global, lx, loff, lts, s->b_proj, (size_t)tok0 * P_END, P_END, s->lora_mid, cnt_t);
                    }
                    t0 = t1;
                }
            }

            // Per-session qkv_post_b + split-K batched attention concurrently across sessions
            {
                AttbParams aps[MAXB];
                bool any_combine = false;
                E.auto_barrier = false;
                for (int t = 0; t < n; t++) {
                    ink_session *st = sessions[t];
                    const uint32_t pos = (uint32_t)st->pos, lt = (uint32_t)lens[t], o = (uint32_t)offs[t];
                    const uint32_t kv_stride = global ? st->kv_cap : (uint32_t)RING;
                    QkvbParams qp{pos, global ? 1u : 0u, (uint32_t)RING, lt, global ? dconv : sconv, kv_stride,
                                  l.q_clip.off(), l.rel_clip.off(), l.rel_bias.off(), l.k_conv.off(), l.v_conv.off(),
                                  0u, 0u, {0}, {0}};
                    E.use(k_kv(@"qkv_post_b", st->kv_fmt));
                    W0(0); E.b(s->b_proj, 1, (size_t)o * P_END); E.b(st->conv_buf, 2, cs_base);
                    E.b(st->K[vi], 3); E.b(st->V[vi], 4);
                    E.b(s->b_qn, 5, (size_t)o * 3072); E.b(s->b_rel, 6, (size_t)o * 24 * 1024);
                    E.p(qp, 7); E.b(st->hist_buf, 8, hs_base);
                    E.tgs(136, 32);
                }
                E.barrier();
                bool is_sp[MAXB] = {false};
                bool any_bbox = false, any_sp = false;
                for (int t = 0; t < n; t++) {
                    ink_session *st = sessions[t];
                    const uint32_t pos = (uint32_t)st->pos;
                    const uint32_t recent_lo = (pos + 1u > 1024u) ? ((pos + 1u - 1024u) / 64u) : 1u;
                    const uint32_t n_int = recent_lo > 1u ? (recent_lo - 1u) : 0u;
                    if (global && st->kv_sparse_k > 0 && st->K_bbox[vi] && n_int > st->kv_sparse_k && n_int <= 2048u) {
                        is_sp[t] = true; any_sp = true;
                        const uint32_t blk_stride = (st->kv_cap + 63u) / 64u;
                        if (st->kv_bbox_valid[vi] < recent_lo) {
                            KvBboxParams bp{st->kv_bbox_valid[vi], recent_lo - st->kv_bbox_valid[vi], st->kv_cap, blk_stride};
                            E.use(k_kv(@"kv_bbox_build", st->kv_fmt));
                            E.b(st->K[vi], 0); E.b(st->K_bbox[vi], 1); E.p(bp, 2);
                            E.tgs2(8, bp.nblks, 32);
                            st->kv_bbox_valid[vi] = recent_lo;
                            any_bbox = true;
                        }
                    }
                }
                if (any_bbox) E.barrier();
                if (any_sp) {
                    E.use(@"attn_bbox_select");
                    for (int t = 0; t < n; t++) {
                        if (!is_sp[t]) continue;
                        ink_session *st = sessions[t];
                        const uint32_t pos = (uint32_t)st->pos, lt = (uint32_t)lens[t], o = (uint32_t)offs[t];
                        const uint32_t recent_lo = (pos + 1u - 1024u) / 64u, last_blk = (pos + lt - 1u) / 64u;
                        const uint32_t K_sel = std::min<uint32_t>(st->kv_sparse_k, 200u);
                        const uint32_t blk_stride = (st->kv_cap + 63u) / 64u;
                        BboxSelParams sp{recent_lo, last_blk, K_sel, blk_stride, ATT_BBOX_MAX_SEL, 3072u, P_END, 0u};
                        E.b(s->b_qn, 0, (size_t)o * 3072); E.b(st->K_bbox[vi], 1);
                        E.b(s->b_proj, 2, (size_t)o * P_END); E.b(st->att_sel, 3); E.p(sp, 4);
                        E.tgs2(8, lt, 384);
                    }
                    E.barrier();
                }
                for (int t = 0; t < n; t++) {
                    ink_session *st = sessions[t];
                    const uint32_t pos = (uint32_t)st->pos, lt = (uint32_t)lens[t], o = (uint32_t)offs[t];
                    const uint32_t kv_stride = global ? st->kv_cap : (uint32_t)RING;
                    if (is_sp[t]) {
                        const uint32_t recent_lo = (pos + 1u - 1024u) / 64u, last_blk = (pos + lt - 1u) / 64u;
                        const uint32_t K_sel = std::min<uint32_t>(st->kv_sparse_k, 200u);
                        const uint32_t n_sel = 1u + K_sel + (last_blk - recent_lo + 1u);
                        const uint32_t nch = (n_sel + 3u) / 4u;
                        aps[t] = AttbParams{pos, 0u, n_sel, ATT_BBOX_MAX_SEL, nch, 1u, lt, kv_stride, 0u, 0u, {0}, {0}};
                        any_combine = true;
                        E.use(k_kv(@"attn_split_b_sparse", st->kv_fmt));
                        E.b(s->b_qn, 0, (size_t)o * 3072); E.b(st->K[vi], 1); E.b(st->V[vi], 2);
                        E.b(s->b_rel, 3, (size_t)o * 24 * 1024); E.b(st->b_att, 4);
                        E.b(s->b_proj, 5, (size_t)o * P_END); E.b(s->b_o, 6, (size_t)o * 3072); E.p(aps[t], 7);
                        E.b(st->att_sel, 8);
                        E.tgs3(8, nch, lt, 96);
                    } else {
                        const uint32_t min_lo = global ? 0u : (pos >= (uint32_t)WINDOW ? pos - WINDOW + 1 : 0u);
                        const uint32_t ch = global ? ATT_CHUNK_GLOBAL : ATT_CHUNK;
                        const uint32_t c0 = min_lo / ch, c1 = (pos + lt - 1u) / ch, nch = c1 - c0 + 1u;
                        aps[t] = AttbParams{pos, global ? 0u : (uint32_t)RING, c0, ch, nch, global ? 1u : 0u, lt, kv_stride, 0u, 0u, {0}, {0}};
                        if (nch > 1) any_combine = true;
                        const uint32_t qgroups = (lt + 7) / 8, sgs = std::min<uint32_t>(lt, 8u);
                        E.use(k_kv(@"attn_split_b", st->kv_fmt));
                        E.b(s->b_qn, 0, (size_t)o * 3072); E.b(st->K[vi], 1); E.b(st->V[vi], 2);
                        E.b(s->b_rel, 3, (size_t)o * 24 * 1024); E.b(st->b_att, 4);
                        E.b(s->b_proj, 5, (size_t)o * P_END); E.b(s->b_o, 6, (size_t)o * 3072); E.p(aps[t], 7);
                        E.tgs3(8, nch, qgroups, sgs * 32);
                    }
                }
                E.barrier();
                if (any_combine) {
                    E.use(@"attn_combine_b");
                    for (int t = 0; t < n; t++) {
                        if (aps[t].nchunks <= 1) continue;
                        const uint32_t o = (uint32_t)offs[t], lt = (uint32_t)lens[t];
                        E.b(sessions[t]->b_att, 0); E.b(s->b_proj, 1, (size_t)o * P_END);
                        E.b(s->b_o, 2, (size_t)o * 3072); E.p(aps[t], 3);
                        E.tgs2(N_HEAD, lt, 128);
                    }
                    E.barrier();
                }
                E.auto_barrier = true;
            }

            // Batched out_proj into b_y (stride H), optional LoRA, then concurrent per-session conv_post_b + residual
            {
                const In xo[3] = {{s->b_o, 0, 3072}, {nil, 0, 0}, {nil, 0, 0}};
                mvsb({{&l.out, {0, 0}}}, xo, s->b_y, H, 0);
                if (any_lora) {
                    for (int t0 = 0; t0 < n; ) {
                        const ink_lora *lo = sessions[t0]->lora; float sc = sessions[t0]->lora_scale;
                        int t1 = t0 + 1;
                        while (t1 < n && sessions[t1]->lora == lo && sessions[t1]->lora_scale == sc) t1++;
                        if (lo && sc != 0.f && lo->L[i].d[LP_OUT].rank) {
                            uint32_t tok0 = (uint32_t)offs[t0];
                            uint32_t cnt_t = (uint32_t)(offs[t1 - 1] + lens[t1 - 1] - offs[t0]);
                            E.lora_out(lo, sc, i, s->b_o, (size_t)tok0 * 3072, 3072, s->b_y, (size_t)tok0 * H, H, s->lora_mid, cnt_t);
                        }
                        t0 = t1;
                    }
                }
                E.auto_barrier = false;
                E.use(@"conv_post_b");
                for (int t = 0; t < n; t++) {
                    const uint32_t lt = (uint32_t)lens[t], o = (uint32_t)offs[t];
                    const size_t h_a = hs_base + 2 * (3 + lt) * KV_DIM;
                    CpbParams cp{l.attn_post_conv.off(), sconv, write_slot >= 0 ? 0u : 1u, lt, 0u, H, 0u, {0}};
                    E.b(s->b_y, 0, (size_t)o * H); E.b(sessions[t]->conv_buf, 1, s_a);
                    E.b(h, 2, (size_t)o * H); E.b(s->b_resid, 3, (size_t)o * H);
                    W0(4); E.b(sessions[t]->hist_buf, 5, h_a); E.p(cp, 6);
                    E.grid1(H);
                }
                E.auto_barrier = true;
                E.barrier();
            }

            size_t ffn_off = 0;
            if (bank) {
                mixb(blocks, s->b_resid, &l.ffn_res_query, 1, s->b_y, false, -1, {}, RI_FFN);
                ctrlb(l, {3}, s->b_y, {0}, {3}, s->b_y, {1}, {RI_FFN}, {RI_MSGS + 3}, {&l.ffn_norm});
                ffn_off = H;
            } else {
                mixb(blocks, s->b_resid, &l.ffn_res_query, 1, s->b_y, false, -1, {&l.ffn_norm}, RI_FFN);
            }

            E.use(@"mv_f32_b");
            uint32_t rp[4] = {m->n_experts[i], (uint32_t)H, L, S4};
            E.w(l.router, 0); E.b(s->b_y, 1, ffn_off); E.b(s->b_router, 2); E.bytes(rp, sizeof rp, 3);
            E.tgs(32, 128);
            const uint32_t L_pk = L | (m->top_k << 16);
            E.use(@"route_group_b");
            E.b(s->b_router, 0); E.w(l.router_bias, 1); E.b(s->b_ids, 2); E.b(s->b_wts, 3); E.b(s->b_counts, 4);
            E.b(s->b_lists, 5); E.b(s->b_active, 6); E.p(L_pk, 7);
            E.tgs(1, std::max<uint32_t>(128, 32 * L));
            uint32_t slot_map[128] = {0};
            const bool streamed = !l.pinned;
            if (streamed) {
                if (!flush_cb(UINT64_MAX)) return -1;
                const uint32_t *act_ptr = (const uint32_t *)s->b_active.contents;
                uint64_t wait_val = ensure_experts(m, i, act_ptr, (int)act_ptr[128], slot_map);
                cb = new_cb(m);
                if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                E.cb = cb;
                E.e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            const uint32_t maxact = std::min<uint32_t>(m->n_experts[i], m->top_k * L);
            const bool rp_moe = m->has_repack_moe;
            bool has_gu_lora = false;
            if (any_lora_gu) {
                for (int t = 0; t < n; t++) {
                    const ink_lora *lo = sessions[t]->lora;
                    if (lo && sessions[t]->lora_scale != 0.f && (lo->L[i].gate.rank || lo->L[i].up.rank)) { has_gu_lora = true; break; }
                }
                if (has_gu_lora) {
                    for (int t0 = 0; t0 < n; ) {
                        const ink_lora *lo = sessions[t0]->lora; float sc = sessions[t0]->lora_scale;
                        int t1 = t0 + 1;
                        while (t1 < n && sessions[t1]->lora == lo && sessions[t1]->lora_scale == sc) t1++;
                        uint32_t tok0 = (uint32_t)offs[t0];
                        uint32_t cnt_t = (uint32_t)(offs[t1 - 1] + lens[t1 - 1] - offs[t0]);
                        E.lora_moe_gu(lo, sc, i, s->b_y, ffn_off + (size_t)tok0 * S4, S4, s->lora_mid, s->lora_gu,
                                      (size_t)tok0 * 8 * 2 * FF, nil, l.router_bias, s->b_ids, (size_t)tok0 * 8, true, cnt_t, true);
                        t0 = t1;
                    }
                }
            }
            MoeParams gp{FF, H, l.gate_up.row_bytes(),
                         streamed ? m->cache_stride_for(i) : (rp_moe ? l.rp_exp_stride : l.gate_up.row_bytes() * l.gate_up.rows()),
                         0, 0, (streamed ? 1u : 0u) | (has_gu_lora ? 2u : 0u)};
            E.use(k_gate_up_b(l.gate_up.t->type, rp_moe));
            if (streamed) E.buf(m->cache_buf_for(i), 0, 0);
            else if (rp_moe) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.gate_up.rp_off, 0);
            else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.gate_up.res_off, 0);
            else E.w(l.gate_up, 0);
            E.b(s->b_y, 1, ffn_off); E.b(s->b_act, 2); E.p(gp, 3); E.b(s->b_counts, 4);
            E.b(s->b_lists, 5); E.b(s->b_active, 6); E.p(S4, 7);
            if (streamed) E.bytes(slot_map, sizeof slot_map, 8); else E.p(dummy_slot, 8);
            E.b(has_gu_lora ? s->lora_gu : s->b_act, 9);
            E.tgs3(maxact, k_gate_up_b_y(l.gate_up.t->type, rp_moe, FF), 1, k_gate_up_b_t(l.gate_up.t->type, rp_moe));
            MoeParams dp{FF, FF, l.down.row_bytes(),
                         streamed ? m->cache_stride_for(i) : (rp_moe ? l.rp_exp_stride : l.down.row_bytes() * l.down.rows()),
                         l.ffn_post_conv.off(), sconv, streamed ? 1u : 0u};
            E.use(k_down_b(l.down.t->type, rp_moe));
            if (streamed) E.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
            else if (rp_moe) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.down.rp_off, 0);
            else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.down.res_off, 0);
            else E.w(l.down, 0);
            E.b(s->b_act, 1); E.b(s->b_z, 2); E.p(dp, 3); E.b(s->b_counts, 4); E.b(s->b_lists, 5); E.b(s->b_active, 6);
            if (streamed) E.bytes(slot_map, sizeof slot_map, 7); else E.p(dummy_slot, 7);
            E.tgs3(maxact, k_down_b_y(l.down.t->type, rp_moe, H), 1, k_down_b_thr(m, l.down.t->type, rp_moe));
            if (any_lora) {
                for (int t0 = 0; t0 < n; ) {
                    const ink_lora *lo = sessions[t0]->lora; float sc = sessions[t0]->lora_scale;
                    int t1 = t0 + 1;
                    while (t1 < n && sessions[t1]->lora == lo && sessions[t1]->lora_scale == sc) t1++;
                    if (lo && sc != 0.f && lo->L[i].down.rank) {
                        uint32_t tok0 = (uint32_t)offs[t0];
                        uint32_t cnt_t = (uint32_t)(offs[t1 - 1] + lens[t1 - 1] - offs[t0]);
                        E.lora_moe_dn_b(lo, sc, i, s->b_act, (size_t)tok0 * 8 * FF, s->lora_mid, s->b_z, (size_t)tok0 * 8 * H,
                                        s->b_ids, (size_t)tok0 * 8, l.router_bias, cnt_t);
                    }
                    t0 = t1;
                }
            }

            const int nh = next_h();
            E.auto_barrier = false;
            E.use(@"moe_combine_b");
            for (int t = 0; t < n; t++) {
                const uint32_t lt = (uint32_t)lens[t], o = (uint32_t)offs[t];
                const size_t h_f = hs_base + 2 * (3 + lt) * KV_DIM + (3 + lt) * H;
                MoecParams mc{lt, 0u, {0}};
                E.b(s->b_z, 0, (size_t)o * 8 * H); E.b(s->b_wts, 1, (size_t)o * 8);
                E.b(s->b_hb[nh], 2, (size_t)o * H); E.p(dp, 3);
                E.b(sessions[t]->conv_buf, 4, s_f); E.b(s->b_resid, 5, (size_t)o * H);
                W0(6); E.b(sessions[t]->hist_buf, 7, h_f); E.p(mc, 8);
                E.grid1(H);
            }
            E.auto_barrier = true;
            E.barrier();
            cur = nh;
            if (vi == DTAP0 || vi == DTAP1 || vi == DTAP2) {
                const uint32_t dslot = vi == DTAP0 ? 0u : vi == DTAP1 ? 1u : 2u;
                bool any_dr = false;
                E.auto_barrier = false;
                for (int t = 0; t < n; t++)
                    if (sessions[t]->dr) { dspark_tap(E, sessions[t], s->b_hb[cur], H, dslot, (uint32_t)lens[t], (size_t)offs[t] * H); any_dr = true; }
                E.auto_barrier = true;
                if (any_dr) E.barrier();
            }
            visits_in_cb++;
            if (split_k > 0 && !kicked_run && visits_in_cb >= split_k &&
                vi + 4 < m->schedule.size() && m->L[m->schedule[vi + 1].layer].pinned)
                kick_cb();
        }

        mixb(blocks, s->b_hb[cur], &m->out_res_query, 1, s->b_y, false, -1, {&m->out_norm}, RI_OUT);
        if ((use_shortlist_fb || screen_samp) && m->lm_q2_buf) {
            if (m->stream_lm_head)
                E.lm_head_shortlist_batch(s->b_y, S4, L, s->b_logits, s->lm_part, s->lm_cand_buf, s->argmax_tok, s->lm_x_shared);
            else
                E.lm_head_shortlist_batch(s->b_y, S4, L, s->b_logits, s->lm_part, s->b_z, s->argmax_tok);
        } else if (!m->stream_lm_head) {
            const uint32_t tg_rows = L <= 4 ? 16 : 8;
            uint32_t nparts = (((uint32_t)m->lm_head.rows() + 15) / 16 * 16) / tg_rows;
            if (m->lm_head.t->type == GGUF_TYPE_Q6_K) {
                MvsbParams pr{};
                pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                pr.total_rows = ((uint32_t)m->lm_head.rows() + 15) / 16 * 16;
                pr.ep = all_greedy ? 4u : 1u; pr.L = L; pr.xts[0] = S4; pr.yts = INK_VOCAB;
                E.use(L <= 4 ? @"lm_head_q6_K_b_4" : L <= 8 ? @"lm_head_q6_K_b_8" : @"lm_head_q6_K_b_16");
                E.buf(m->lm_buf(), 0, 0); E.b(s->b_y, 1); E.b(s->b_logits, 2); E.b(s->lm_part, 3); E.p(pr, 4);
                E.tgs(nparts, 128);
            } else {
                const In xo[3] = {{s->b_y, 0, S4}, {nil, 0, 0}, {nil, 0, 0}};
                mvsb({{&m->lm_head, {0, 0}}}, xo, s->b_logits, INK_VOCAB, all_greedy ? 4u : 1u, s->lm_part);
            }
            E.use(@"lm_argmax");
            E.b(s->lm_part, 0); E.b(s->argmax_tok, 1); E.p(nparts, 2);
            E.tgs(L, 1024);
        }
        for (int t = 0; t < n; t++) {
            if (sessions[t]->dr) {
                dspark_tap(E, sessions[t], s->b_y, S4, 3, (uint32_t)lens[t], (size_t)offs[t] * S4);
                dspark_inject(E, sessions[t], (uint32_t)lens[t], (uint32_t)sessions[t]->pos);
            }
        }
        if (!flush_cb(UINT64_MAX)) return -1;
        if (m->stream_lm_head) {
            if (use_shortlist_fb && m->lm_q2_buf) {
                if (!finish_streamed_lm_argmax(s, L)) { snprintf(err, errlen, "pread failed in streamed lm_head forward_batch"); return -1; }
            } else {
                const bool ok = all_greedy ? run_streamed_lm_head_full_batch(s, s->b_y, 0, S4, L, s->b_logits, 4u, &gpu_total, err, errlen)
                    : streamed_lm_sampling_logits(s, s->b_y, S4, L, screen_samp && m->lm_q2_buf, screen_window, &gpu_total, err, errlen);
                if (!ok) return -1;
            }
        }
        const float *bl = (const float *)s->b_logits.contents;
        const int32_t *am = (const int32_t *)s->argmax_tok.contents;
        for (int t = 0; t < n; t++) {
            ink_session *st = sessions[t];
            const int lt = lens[t], o = offs[t];
            if (t > 0 && !all_greedy)
                memcpy(st->b_logits.contents, bl + (size_t)o * INK_VOCAB, (size_t)lt * INK_VOCAB * sizeof(float));
            if (t > 0)
                memcpy(st->argmax_tok.contents, am + o, (size_t)lt * sizeof(int32_t));
            st->gpu_seconds = gpu_total * ((double)lt / (double)total_L);
            st->last_pos = st->pos;
            st->last_L = lt;
            st->last_is_tree = false;
            st->pos += lt;
            st->tok_hist.insert(st->tok_hist.end(), tokens + o, tokens + o + lt);
        }
    }
    return 0;
}

// ------------------------------------------------------------------ prefill

struct ExpertCount { uint32_t eid, cnt; };

// ANE uses W8A16 while Metal consumes TQ1_5 directly. Preserve backend choice
// per 512-token pass even when both passes share a single weight pack.
static std::vector<ExpertCount> select_ane_experts(const uint32_t *counts, uint32_t min_count, int cap) {
    std::vector<ExpertCount> heavy;
    heavy.reserve(128);
    for (uint32_t e = 0; e < 128; ++e)
        if (counts[e] >= min_count) heavy.push_back({e, counts[e]});
    std::sort(heavy.begin(), heavy.end(), [](const ExpertCount &a, const ExpertCount &b) {
        return a.cnt != b.cnt ? a.cnt > b.cnt : a.eid < b.eid;
    });
    if ((int)heavy.size() > cap) heavy.resize(cap);
    return heavy;
}

// Each list entry is token * 8 + top-k slot. Atomic insertion does not
// guarantee token order. Put GPU assignments first and ANE assignments last.
static std::vector<ExpertCount> plan_wide_experts(uint32_t *lists, uint32_t stride, uint32_t *gpu_counts,
                                                  uint32_t min_count, int cap) {
    auto left = [](uint32_t a) { return a < PB * 8u; };
    uint32_t counts[2][128];
    for (uint32_t e = 0; e < 128; ++e) {
        auto *begin = lists + e * stride;
        counts[0][e] = (uint32_t)std::count_if(begin, begin + gpu_counts[e], left);
        counts[1][e] = gpu_counts[e] - counts[0][e];
    }
    bool ane[2][128] = {};
    for (int h = 0; h < 2; ++h)
        for (auto ec : select_ane_experts(counts[h], min_count, cap)) ane[h][ec.eid] = true;

    std::vector<ExpertCount> jobs;
    for (uint32_t e = 0; e < 128; ++e) {
        if (!ane[0][e] && !ane[1][e]) continue;
        uint32_t total = gpu_counts[e];
        if (ane[0][e] && ane[1][e]) {
            gpu_counts[e] = 0;
        } else {
            auto *begin = lists + e * stride;
            auto *mid = std::partition(begin, begin + total, [&](uint32_t a) {
                return !ane[left(a) ? 0 : 1][e];
            });
            gpu_counts[e] = (uint32_t)(mid - begin);
        }
        jobs.push_back({e, total - gpu_counts[e]});
    }
    return jobs;
}

// One prefill pass with MMA-tiled GEMMs. With all_logits, also computes the
// logits of every token (for validation); otherwise only the last token's (into ink_logits).
constexpr int PF_ANE_FAILED = 1;   // an ANE request failed, so this pass computed with bad data
static int prefill_pass(ink_session *s, const int32_t *tokens, int n, float *all_logits, char *err, size_t errlen,
                        bool need_last_logits = true) {
    ink_model *m = s->m;
    @autoreleasepool {
        const uint32_t C = (uint32_t)n, G = prefill_group(m, C), pos0 = (uint32_t)s->pos, B = (uint32_t)s->p_cap, S4 = 4 * H;
        // Each layer visit runs the pass in groups of G tokens. L, pos and g0 describe the current group.
        // Leftover tokens go last, padded to a full ANE group. Under 128 of them the GPU is as fast.
        uint32_t L = std::min(C, G), pos = pos0, g0 = 0, ttiles = (L + 31) / 32;
        bool ane_group = true;
        constexpr uint32_t ANE_REST = 128;
        auto group_len = [&](uint32_t at) { return std::min(G, C - at); };
        auto state_off = [&](id<MTLBuffer> b) -> size_t {   // hidden states hold the whole pass, scratch only one group
            for (int k = 0; k < 4; k++) if (b == s->p_hb[k]) return (size_t)g0 * H;
            return 0;
        };
        memcpy(s->p_tokens.contents, tokens, n * sizeof(int32_t));
        static const bool profiling = getenv("INK_PROFILE") != nullptr;
        id<MTLCommandBuffer> cb = new_cb(m);
        Profiler prof;
        Enc E{m, nil, cb, nullptr};
        if (profiling) {
            if (!ensure_profiler(s, err, errlen)) return -1;
            prof.samples = s->samples;
            E.prof = &prof;
        } else {
            E.e = [cb computeCommandEncoder];
        }
        auto W0 = [&](int idx) { E.buf(m->weights, 0, idx); };
        auto grid2 = [&](NSUInteger gx, NSUInteger gy, NSUInteger tx, bool bar = true) {
            E.tgs2(gx, gy, tx, bar);
        };
        const float sconv = 1.f / sqrtf(5.f), dconv = 1.f / sqrtf(9.f);

        auto mixb = [&](const std::vector<int> &idx, id<MTLBuffer> partial, const T *query, uint32_t nq, id<MTLBuffer> out,
                        bool raw, int write_slot, std::initializer_list<const T *> norms, uint32_t rbase, bool bar = true) {
            MixbParams pr{(uint32_t)idx.size(), nq, raw ? 1u : 0u, write_slot, norms.size() ? 1u : 0u, {0}, {0}, rbase, B};
            for (size_t k = 0; k < idx.size(); k++) pr.idx[k] = (uint32_t)idx[k];
            int k = 0;
            for (const T *nw : norms) pr.norm_off[k++] = nw->off();
            E.use(@"mixk_b");
            E.b(s->p_slots, 0, (size_t)g0 * H); E.b(partial, 1, state_off(partial));
            if (query) E.w(*query, 2); else E.b(partial, 2, state_off(partial));
            E.b(out, 3); E.p(pr, 4); W0(5); E.b(s->p_rinv, 6);
            grid2(nq, L, 576, bar);
        };
        struct In { id<MTLBuffer> b; size_t off; uint32_t ts; };
        auto gemm = [&](const std::vector<std::pair<const T *, std::pair<uint32_t, uint32_t>>> &segs, const In (&x)[3],
                        id<MTLBuffer> y, uint32_t yts, uint32_t ep) {
            bool use_rp = m->has_repack_dense && ep == 0 && !segs.empty();
            if (use_rp) for (auto &sg : segs) if (sg.first->rp_off == UINT64_MAX) { use_rp = false; break; }
            PsegParams pr{};
            uint32_t row = 0;
            for (auto &sg : segs) {           // segments start on 64-row tiles
                const T &tt = *sg.first;
                pr.seg[pr.nseg++] = Seg{row, (uint32_t)tt.rows(), sg.second.first, sg.second.second, use_rp ? tt.rp_off : tt.off()};
                row += ((uint32_t)tt.rows() + 63) / 64 * 64;
                pr.cols = (uint32_t)tt.cols(); pr.row_bytes = tt.row_bytes();
            }
            pr.ntok = L; pr.yts = yts; pr.ep = ep;
            for (int k = 0; k < 3; k++) pr.xts[k] = x[k].ts;
            if (use_rp && dense_rotated(m->repack_dense_fmt)) {
                // The expert scratch is free while attention runs.
                const T *ts[8] = {};
                uint32_t n = 0;
                for (auto &sg : segs) ts[n++] = sg.first;
                const Enc::RotIn in[3] = {{x[0].b, x[0].off, x[0].ts}, {x[1].b, x[1].off, x[1].ts}, {x[2].b, x[2].off, x[2].ts}};
                const size_t slot = (size_t)L * pr.cols * sizeof(float);
                E.rot_prepare(true, ts, pr.nseg, pr.seg, in, L, s->p_z, slot);
                for (int k = 0; k < 3; k++) pr.xts[k] = pr.cols;
                E.use(pf_gemm(m, m->repack_dense_fmt == DENSE_S2 ? @"pf_dense_s2" : @"pf_dense_t3"));
                E.buf(m->dense_repack_buf, 0, 0);
                for (int k = 0; k < 3; k++) E.buf(s->p_z, k * slot, 1 + k);
                E.b(y, 4); E.p(pr, 5);
                grid2(row / 64, ttiles, 128);
                return;
            }
            if (use_rp) {
                NSString *kn = m->repack_dense_fmt == 1 ? @"pf_dense_rp_q6" : m->repack_dense_fmt == 2 ? @"pf_dense_rp_q4" : m->repack_dense_fmt == 3 ? @"pf_dense_rp_q3" : @"pf_dense_rp_q8";
                E.use(pf_gemm(m, kn));
                E.buf(m->dense_repack_buf, 0, 0);
            } else {
                E.use(pf_gemm(m, @"pf_q8"));
                W0(0);
            }
            for (int k = 0; k < 3; k++) E.b(x[k].b ? x[k].b : y, 1 + k, x[k].off);
            E.b(y, 4); E.p(pr, 5);
            grid2(row / 64, ttiles, 128);
        };
        // Prefill loop controllers: run ctrl_down and ctrl_{gain,forget} through pf_q8 (reading
        // controller weights once per chunk instead of L times), reusing p_z as scratch.
        auto ctrlb = [&](const Layer &l, std::initializer_list<int> which, id<MTLBuffer> X, std::initializer_list<uint32_t> xrows,
                         std::initializer_list<uint32_t> mrows, id<MTLBuffer> out, std::initializer_list<uint32_t> orows,
                         std::initializer_list<uint32_t> xinv, std::initializer_list<uint32_t> minv,
                         std::initializer_list<const T *> norms) {
            PfCtrlParams pr{};
            std::vector<int> cs(which.begin(), which.end());
            pr.nslot = (uint32_t)cs.size();
            pr.xts = S4; pr.mts = S4; pr.ots = S4;
            int k = 0; for (uint32_t r : xrows) pr.xrow[k++] = r;
            k = 0; for (uint32_t r : mrows) pr.mrow[k++] = r;
            k = 0; for (uint32_t r : orows) pr.orow[k++] = r;
            k = 0; for (uint32_t r : xinv) pr.xinv[k++] = r;
            k = 0; for (uint32_t r : minv) pr.minv[k++] = r;
            k = 0; for (const T *nw : norms) pr.norm_off[k++] = nw->off();
            if (L <= (uint32_t)MAXB) {
                CtrlbParams cp{};
                for (uint32_t c = 0; c < pr.nslot; c++) {
                    cp.down_off[c] = l.ctrl_down[cs[c]].off(); cp.gain_off[c] = l.ctrl_gain[cs[c]].off();
                    cp.forget_off[c] = l.ctrl_forget[cs[c]].off(); cp.norm_off[c] = pr.norm_off[c];
                    cp.xrow[c] = pr.xrow[c]; cp.mrow[c] = pr.mrow[c]; cp.orow[c] = pr.orow[c];
                    cp.xinv[c] = pr.xinv[c]; cp.minv[c] = pr.minv[c];
                }
                cp.nslot = pr.nslot; cp.xts = S4; cp.mts = S4; cp.ots = S4;
                E.use(@"ctrl_down_b");
                W0(0); E.b(X, 1); E.b(s->p_msgs, 2); E.b(s->p_low, 3); E.p(cp, 4); E.b(s->p_rinv, 5);
                grid2(cp.nslot * 64, L, 32);
                E.use(@"ctrl_up_b");
                W0(0); E.b(X, 1); E.b(s->p_msgs, 2); E.b(s->p_low, 3); E.b(out, 4); E.p(cp, 5);
                E.tgs3((H + 63) / 64, cp.nslot, L, 128);
                NormsbParams np{};
                for (uint32_t j = 0; j < cp.nslot; j++) { np.row[j] = cp.orow[j]; np.norm_off[j] = cp.norm_off[j]; }
                np.tstride = S4;
                E.use(@"norm_rows_b");
                E.b(out, 0); W0(1); E.p(np, 2);
                grid2(cp.nslot, L, 576);
                return;
            }
            E.use(@"pf_ctrl_cat");
            E.b(X, 0); E.b(s->p_msgs, 1); E.b(s->p_rinv, 2); E.b(s->p_z, 3); E.p(pr, 4);
            grid2(pr.nslot, L, 192);
            const uint32_t cat_ts = pr.nslot * 2 * H;
            In xc[3] = {{s->p_z, 0, cat_ts}, {pr.nslot > 1 ? s->p_z : nil, 2 * H, cat_ts}, {pr.nslot > 2 ? s->p_z : nil, 4 * H, cat_ts}};
            std::vector<std::pair<const T *, std::pair<uint32_t, uint32_t>>> dsegs;
            for (uint32_t c = 0; c < pr.nslot; c++) dsegs.push_back({&l.ctrl_down[cs[c]], {c, c * 64}});
            gemm(dsegs, xc, s->p_low, 4 * 64, 0);
            In xl[3] = {{s->p_low, 0, 4 * 64}, {pr.nslot > 1 ? s->p_low : nil, 64, 4 * 64}, {pr.nslot > 2 ? s->p_low : nil, 128, 4 * 64}};
            std::vector<std::pair<const T *, std::pair<uint32_t, uint32_t>>> usegs;
            for (uint32_t c = 0; c < pr.nslot; c++) {
                usegs.push_back({&l.ctrl_gain[cs[c]], {c, (2 * c) * (uint32_t)H}});
                usegs.push_back({&l.ctrl_forget[cs[c]], {c, (2 * c + 1) * (uint32_t)H}});
            }
            gemm(usegs, xl, s->p_z, 2 * pr.nslot * H, 0);
            E.use(@"pf_ctrl_apply_norm");
            W0(0); E.b(X, 1); E.b(s->p_msgs, 2); E.b(s->p_z, 3); E.b(out, 4); E.p(pr, 5);
            grid2(pr.nslot, L, 192);
        };
        auto conv_post = [&](id<MTLBuffer> x, id<MTLBuffer> state, size_t soff, const T &cw, id<MTLBuffer> resid,
                             id<MTLBuffer> out, bool boundary) {
            PconvParams pr{L, (uint32_t)H, (uint32_t)H, boundary ? 1u : 0u, sconv, 0, cw.off()};
            E.use(@"pf_conv_post");
            E.b(x, 0); E.b(state, 1, soff); W0(2); E.b(resid, 3, state_off(resid)); E.b(out, 4, state_off(out)); E.p(pr, 5);
            grid2((H + 255) / 256, L, 256);
        };
        auto conv_save = [&](id<MTLBuffer> x, size_t xoff, uint32_t xts, uint32_t C, id<MTLBuffer> state, size_t soff, bool bar = true) {
            uint32_t pr[4] = {L, C, xts, 0};
            E.use(@"pf_conv_save");
            E.b(x, 0, xoff); E.b(state, 1, soff); E.bytes(pr, sizeof pr, 2);
            E.grid1(C, 256, bar);
        };

        int cur = 0, prelude = -1, bankb = -1;
        auto next_h = [&]() { for (int k = 0; k < 4; k++) if (k != cur && k != prelude && k != bankb) return k; return -1; };

        double gpu_total = 0.0;
        std::vector<id<MTLCommandBuffer>> inflight_cbs;
        // INK_PF_TRACE=1: GPU time per stage and how long the GPU sat idle before each. Stages are named after the
        // commit that ends them: q = up to the ANE Q/K/V request, o = attention, r = router, p = expert packing,
        // g = the GPU's own expert tiles, e = the rest.
        static const bool trace = getenv("INK_PF_TRACE") != nullptr;
        struct TraceSpan { char tag; double t0, t1; };
        std::vector<TraceSpan> spans;
        std::string tags;
        double trace_cpu = 0;
        const uint64_t trace_io = m->stat_io_bytes;
        auto note = [&](char t) { if (trace) { tags.resize(inflight_cbs.size(), 'e'); tags.back() = t; } };
        int visits_in_cb = 0;
        bool kicked_run = false;
        const int split_k = cb_split_visits();
        auto kick_cb = [&]() {
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            inflight_cbs.push_back(cb);
            cb = new_cb(m);
            E.cb = cb;
            if (!E.prof) E.e = [cb computeCommandEncoder];
            visits_in_cb = 0;
            kicked_run = true;
        };
        auto flush_cb = [&](uint64_t wait_val) -> bool {
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            [cb commit];
            const double tw = trace ? CFAbsoluteTimeGetCurrent() : 0;
            [cb waitUntilCompleted];
            if (trace) trace_cpu += CFAbsoluteTimeGetCurrent() - tw;
            if (s->ane) s->ane->wait_idle();
            if (s->ane_moe) s->ane_moe->wait_idle();
            if (s->ane_sdense) s->ane_sdense->wait_idle();
            if (s->ane_smoe) s->ane_smoe->wait_idle();
            if (s->ane_dffn) s->ane_dffn->wait_idle();
            if (s->ane_fused) s->ane_fused->wait_idle();
            inflight_cbs.push_back(cb);
            note('r');
            for (size_t k = 0; trace && k < inflight_cbs.size(); k++) spans.push_back({tags[k], inflight_cbs[k].GPUStartTime, inflight_cbs[k].GPUEndTime});
            tags.clear();
            double flush_gpu = 0.0;
            for (id<MTLCommandBuffer> c : inflight_cbs) {
                if (c.status != MTLCommandBufferStatusCompleted) {
                    snprintf(err, errlen, "GPU error: %s", c.error.localizedDescription.UTF8String ?: "unknown");
                    return false;
                }
                flush_gpu += c.GPUEndTime - c.GPUStartTime;
            }
            gpu_total += flush_gpu;
            s->gpu_seconds = gpu_total;
            inflight_cbs.clear();
            if (s->ane_sdense_dec) s->ane_sdense_dec->wait_idle();
            if (s->ane_dffn_dec) s->ane_dffn_dec->wait_idle();
            for (auto &cs_slot : m->cache) cs_slot.gpu_done = 0;
            visits_in_cb = 0;
            kicked_run = false;
            if (E.prof) { record_profile(s, prof, flush_gpu); prof.names.clear(); }
            if (wait_val != UINT64_MAX) {
                cb = new_cb(m);
                if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                E.cb = cb;
                if (!E.prof) E.e = [cb computeCommandEncoder];
            }
            return true;
        };
        const uint32_t dummy_slot = 0;

        // ANE prefill offload (zero persistent RAM with INK_ANE_TRANSIENT=1 or streaming):
        //   INK_ANE_STATIC=1|all|dense|moe : static compiled W4A16 1x1 conv dense + 2-bit LUT multi-procedure MoE
        //   INK_ANE=1|w8a16 : W8A16 dynamic-weight QKV + out_proj (11.5 TOPS, 3.2x faster than FP16 ANE)
        //   INK_ANE=fp16    : exact FP16 dynamic-weight QKV + out_proj (3.7 TOPS)
        //   INK_ANE=all     : W8A16 dense + concurrent hybrid GPU/ANE fused MoE (default K=36 heaviest experts)
        //   INK_ANE_MOE=<K> : concurrent hybrid GPU/ANE fused MoE with up to K experts/layer (INK_ANE_MOE_MIN, INK_ANE_MOE_N)
        const char *ane_static_env = getenv("INK_ANE_STATIC");
        const char *ane_env = getenv("INK_ANE");
        const char *ane_dffn_env = getenv("INK_ANE_DFFN");
        const bool auto_ane_sdense = (ane_static_env == nullptr && (neo_tq15_model(m) || (m->is_dense_unrolled && !m->has_neural_accel)) &&
                                      (!ane_env || !strcmp(ane_env, "all") || !strcmp(ane_env, "w8a16") || !strcmp(ane_env, "1")));
        const bool ane_sdense_env = auto_ane_sdense || (ane_static_env &&
            (!strcmp(ane_static_env, "1") || !strcmp(ane_static_env, "all") || !strcmp(ane_static_env, "dense")));
        const bool auto_ane_dffn = (ane_dffn_env == nullptr && ane_static_env == nullptr &&
                                    m->is_dense_unrolled && !m->has_neural_accel &&
                                    (!ane_env || strcmp(ane_env, "0") != 0));
        const bool ane_dffn_env_on = auto_ane_dffn ||
            (ane_dffn_env && strcmp(ane_dffn_env, "0") != 0) ||
            (ane_static_env && (!strcmp(ane_static_env, "1") || !strcmp(ane_static_env, "all") || !strcmp(ane_static_env, "ffn")));
        const bool ane_smoe_env = ane_static_env &&
            (!strcmp(ane_static_env, "1") || !strcmp(ane_static_env, "all") || !strcmp(ane_static_env, "moe"));
        const bool auto_ane_all = (!ane_smoe_env &&
                                   ane_env == nullptr && getenv("INK_ANE_MOE") == nullptr &&
                                   !m->has_neural_accel && m->is_pruned &&
                                   (!m->streaming || neo_tq15_model(m)));
        const bool use_ane_env = (ane_env != nullptr && strcmp(ane_env, "0") != 0) || auto_ane_all;
        const bool ane_use_w8a16 = !(ane_env && strcmp(ane_env, "fp16") == 0);
        // Short streamed prompts are SSD-bound and finish sooner on the GPU alone. Once a full pass has
        // loaded the graphs (freed again after each streamed prompt), the remainder uses them too.
        const bool ane_wide_only = m->streaming && !ane_env && !ane_static_env && !s->ane_moe && neo_tq15_model(m);
        const int ane_min_l = getenv("INK_ANE_MIN_L") ? std::max(1, atoi(getenv("INK_ANE_MIN_L"))) : ane_wide_only ? (m->streaming ? streamed_ane_min() : (int)ANE_WIDE) : 256;
        const int ane_moe_k_env = getenv("INK_ANE_MOE") ? atoi(getenv("INK_ANE_MOE"))
                                : (((ane_env && strcmp(ane_env, "all") == 0) || auto_ane_all) ? 36 : 0);
        const uint32_t ane_moe_min = getenv("INK_ANE_MOE_MIN") ? (uint32_t)std::max(1, atoi(getenv("INK_ANE_MOE_MIN"))) : 16u;
        const uint32_t ane_moe_n_env = getenv("INK_ANE_MOE_N") ? (uint32_t)atoi(getenv("INK_ANE_MOE_N")) : 0u;
        const uint32_t smoe_n_env = getenv("INK_ANE_SMOE_N") ? (uint32_t)atoi(getenv("INK_ANE_SMOE_N")) : 0u;
        const uint32_t smoe_min = getenv("INK_ANE_SMOE_MIN") ? (uint32_t)std::max(1, atoi(getenv("INK_ANE_SMOE_MIN"))) : 4u;
        const bool wide_ane = L > PB && L <= ANE_WIDE && neo_tq15_model(m);
        const uint32_t ane_limit = (wide_ane || ane_sdense_env || ane_smoe_env) ? ANE_WIDE : PB;
        // Larger expert batches amortize weight packing across more routed tokens.
        const uint32_t default_n = wide_ane ? 256u : ((m->is_pruned && L >= 256u) ? 128u : 64u);
        const uint32_t ane_moe_n = !ane_moe_n_env ? default_n :
            (ane_moe_n_env >= 256u ? 256u : (ane_moe_n_env >= 128u ? 128u : 64u));
        const uint32_t smoe_default_n = L > PB ? 128u : 64u;
        const uint32_t ane_smoe_n = !smoe_n_env ? smoe_default_n :
            (smoe_n_env >= 256u ? 256u : (smoe_n_env >= 128u ? 128u : 64u));
        const char *ane_fused_env = getenv("INK_ANE_FUSED");
        const bool ane_fused_on = (ane_fused_env != nullptr && strcmp(ane_fused_env, "0") != 0) ||
            (ane_fused_env == nullptr && ane_static_env == nullptr && ane_dffn_env == nullptr &&
             m->is_dense_unrolled && !m->has_neural_accel && (!ane_env || strcmp(ane_env, "0") != 0));
        const bool ane_fused_want = !s->ane_skip && ane_fused_on && m->is_dense_unrolled && m->loop_passes == 3u && m->schedule.size() == 48u &&
                                    pos == 0u && L <= AneFusedDensePrefillCtx::N &&
                                    L >= (uint32_t)(ane_fused_env ? 1 : ane_min_l) &&
                                    !E.prof && !s->lora && !s->dr && !s->tap_out &&
                                    (!all_logits || ane_fused_env != nullptr || getenv("INK_ANE_MIN_L") != nullptr);
        const bool use_ane_fused = ane_fused_want && ensure_ane_fused_prefill(s);
        const bool ane_sdense_want = !s->ane_skip && !use_ane_fused && ane_sdense_env && !E.prof && (m->has_repack_dense || m->is_dense_unrolled) &&
                                     L >= (uint32_t)ane_min_l && L <= ANE_WIDE &&
                                     (!all_logits || getenv("INK_ANE_MIN_L") != nullptr || ane_static_env != nullptr);
        const bool use_ane_sdense = ane_sdense_want && ensure_ane_static_dense(s, L);
        const bool ane_dffn_want = !s->ane_skip && !use_ane_fused && m->is_dense_unrolled && ane_dffn_env_on && !E.prof &&
                                   L >= (uint32_t)ane_min_l && L <= ANE_WIDE &&
                                   (!all_logits || getenv("INK_ANE_MIN_L") != nullptr || ane_dffn_env != nullptr || ane_static_env != nullptr);
        const bool use_ane_dffn = ane_dffn_want && ensure_ane_dense_ffn(s, L);
        const bool ane_want = !s->ane_skip && !use_ane_sdense && use_ane_env && !E.prof && m->has_repack_dense && !dense_rotated(m->repack_dense_fmt) &&
                              L >= (uint32_t)ane_min_l && L <= ane_limit &&
                              (!all_logits || getenv("INK_ANE_MIN_L") != nullptr);
        const bool use_ane = ane_want && ensure_ane_dense(s, L, ane_use_w8a16);
        const bool ane_smoe_want = !s->ane_skip && ane_smoe_env && !E.prof && m->has_repack_moe && !m->streaming &&
                                   L >= (uint32_t)ane_min_l && L <= ANE_WIDE &&
                                   (!all_logits || getenv("INK_ANE_MIN_L") != nullptr || getenv("INK_ANE_SMOE_MIN") != nullptr);
        const bool use_ane_smoe = ane_smoe_want && ensure_ane_static_moe(s, ane_smoe_n);
        const bool ane_moe_want = !s->ane_skip && !use_ane_smoe && ane_moe_k_env > 0 && !E.prof && m->has_repack_moe &&
                                  L >= (uint32_t)(auto_ane_all ? ane_min_l : 128) && L <= ane_limit &&
                                  (!all_logits || getenv("INK_ANE_MOE") != nullptr);
        const bool use_ane_moe = ane_moe_want && ensure_ane_moe(s, ane_moe_n);
        const bool log_moe = (use_ane_moe || use_ane_smoe) && getenv("INK_ANE_LOG");
        const bool any_ane = use_ane_fused || use_ane_sdense || use_ane_dffn || use_ane || use_ane_smoe || use_ane_moe;
        auto ane_failed = [&]() {
            auto bad = [](auto *c) { return c && c->failed.load(std::memory_order_acquire); };
            return bad(s->ane) || bad(s->ane_moe) || bad(s->ane_sdense) || bad(s->ane_smoe) || bad(s->ane_dffn) || bad(s->ane_fused);
        };
        uint64_t ane_rows = 0, ane_batches[3] = {}, gpu_tiles = 0, hybrid_rows = 0;
        NSString *ane_qw_kn = ane_use_w8a16
            ? (m->repack_dense_fmt == 1 ? @"ane_pack_w_i8_rp_q6" : m->repack_dense_fmt == 2 ? @"ane_pack_w_i8_rp_q4" : m->repack_dense_fmt == 3 ? @"ane_pack_w_i8_rp_q3" : @"ane_pack_w_i8_rp_q8")
            : (m->repack_dense_fmt == 1 ? @"ane_pack_w_fp16_rp_q6" : m->repack_dense_fmt == 2 ? @"ane_pack_w_fp16_rp_q4" : m->repack_dense_fmt == 3 ? @"ane_pack_w_fp16_rp_q3" : @"ane_pack_w_fp16_rp_q8");
        auto ane_pack_x = [&](const In &in_x, AneSurf &x_surf, uint32_t K, uint32_t N_dst) {
            AneQuantXP xp{L, N_dst, K, in_x.ts, x_surf.stride_b / 2u, 0};
            E.use(@"ane_pack_x_fp16_t");
            E.b(in_x.b, 0, in_x.off); E.buf(x_surf.buf, 0, 1); E.p(xp, 2);
            E.disp(MTLSizeMake((N_dst + 31u) / 32u, (K + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
        };
        auto ane_pack_w = [&](const AneQuantWP &wp_in, AneSurf &w_surf, AneSurf &s_surf) {
            AneQuantWP wp = wp_in;
            wp.w_stride_h = ane_use_w8a16 ? w_surf.stride_b : (w_surf.stride_b / 2u);
            wp.s_stride_h = ane_use_w8a16 ? (s_surf.stride_b / 2u) : 0u;
            E.use(ane_qw_kn);
            E.buf(m->dense_repack_buf, 0, 0);
            E.buf(w_surf.buf, 0, 1);
            if (ane_use_w8a16) { E.buf(s_surf.buf, 0, 2); E.p(wp, 3); }
            else               { E.p(wp, 2); }
            E.tgs(wp.total_rows, 128, false);
        };
        auto ane_dense_qkv = [&](int li, const Layer &l, bool global, bool bank, const In (&xin)[3]) -> bool {
            if (ane_group && use_ane_sdense && s->ane_sdense && !s->ane_sdense->failed.load(std::memory_order_acquire)) {
                AneStaticDenseCtx *sd = s->ane_sdense;
                const bool shared_x = !global && !bank;
                ane_pack_x(xin[0], sd->x0, H, sd->N);
                if (!shared_x) {
                    ane_pack_x(xin[1], sd->x1, H, sd->N);
                    ane_pack_x(xin[2], sd->x2, H, sd->N);
                }
                if (E.e) { [E.e endEncoding]; E.e = nil; }
                const uint64_t wait_v = ++sd->ev_val;
                const uint64_t sig_v = ++sd->ev_val;
                [cb encodeSignalEvent:sd->ev value:wait_v];
                [cb commit];
                inflight_cbs.push_back(cb);
                note('q');
                bool ok = sd->enqueue_qkv(li, shared_x, wait_v, sig_v);
                cb = new_cb(m);
                if (ok) [cb encodeWaitForEvent:sd->ev value:sig_v];
                E.cb = cb;
                if (!E.prof) E.e = [cb computeCommandEncoder];
                visits_in_cb = 0;
                kicked_run = false;
                if (!ok) return false;
                AneScatterP sp{8664, L, sd->y_qkv.stride_b / 2u, P_END, global ? 2u : 1u, 0};
                E.use(@"ane_scatter_y");
                E.buf(sd->y_qkv.buf, 0, 0); E.b(s->p_proj, 1); E.p(sp, 2);
                E.disp(MTLSizeMake((8664u + 31u) / 32u, (L + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
                return true;
            }
            if (!ane_group || !use_ane || !s->ane || s->ane->failed.load(std::memory_order_acquire)) return false;
            if (l.q.rp_off == UINT64_MAX || l.rel.rp_off == UINT64_MAX || l.gate.rp_off == UINT64_MAX ||
                l.sink.rp_off == UINT64_MAX || l.k.rp_off == UINT64_MAX || l.v.rp_off == UINT64_MAX) return false;
            if (global && (l.k_conv_proj.rp_off == UINT64_MAX || l.v_conv_proj.rp_off == UINT64_MAX)) return false;
            AneDenseCtx *ane = s->ane;
            AneQuantWP wp0{};
            wp0.nseg = 4; wp0.cols = H; wp0.total_rows = 6552;
            wp0.seg[0] = {l.q.rp_off, 0, (uint32_t)l.q.rows()};
            wp0.seg[1] = {l.rel.rp_off, 3072, (uint32_t)l.rel.rows()};
            wp0.seg[2] = {l.gate.rp_off, 3456, (uint32_t)l.gate.rows()};
            wp0.seg[3] = {l.sink.rp_off, 6528, (uint32_t)l.sink.rows()};
            ane_pack_w(wp0, ane->w0, ane->s0);
            AneQuantWP wp1{};
            wp1.nseg = global ? 2u : 1u; wp1.cols = H; wp1.total_rows = 1056;
            wp1.seg[0] = {l.k.rp_off, 0, (uint32_t)l.k.rows()};
            if (global) wp1.seg[1] = {l.k_conv_proj.rp_off, 1024, (uint32_t)l.k_conv_proj.rows()};
            ane_pack_w(wp1, ane->w1, ane->s1);
            AneQuantWP wp2{};
            wp2.nseg = global ? 2u : 1u; wp2.cols = H; wp2.total_rows = 1056;
            wp2.seg[0] = {l.v.rp_off, 0, (uint32_t)l.v.rows()};
            if (global) wp2.seg[1] = {l.v_conv_proj.rp_off, 1024, (uint32_t)l.v_conv_proj.rows()};
            ane_pack_w(wp2, ane->w2, ane->s2);
            const bool shared_x = !global && !bank;
            ane_pack_x(xin[0], ane->x0, H, ane->N);
            if (!shared_x) {
                ane_pack_x(xin[1], ane->x1, H, ane->N);
                ane_pack_x(xin[2], ane->x2, H, ane->N);
            }
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            const uint64_t wait_v = ++ane->ev_val;
            const uint64_t sig_v = ++ane->ev_val;
            [cb encodeSignalEvent:ane->ev value:wait_v];
            [cb commit];
            inflight_cbs.push_back(cb);
            bool ok = ane->enqueue(shared_x ? ane->qkv_in_shared : ane->qkv_in_sep, ane->qkv_in_idx,
                                   ane->qkv_out, ane->qkv_out_idx, ane->qkv_proc, wait_v, sig_v);
            cb = new_cb(m);
            if (ok) [cb encodeWaitForEvent:ane->ev value:sig_v];
            E.cb = cb;
            if (!E.prof) E.e = [cb computeCommandEncoder];
            visits_in_cb = 0;
            kicked_run = false;
            if (!ok) return false;
            AneScatterP sp{8664, L, ane->y_qkv.stride_b / 2u, P_END, global ? 2u : 1u, 0};
            E.use(@"ane_scatter_y");
            E.buf(ane->y_qkv.buf, 0, 0); E.b(s->p_proj, 1); E.p(sp, 2);
            E.disp(MTLSizeMake((8664u + 31u) / 32u, (L + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
            return true;
        };
        auto ane_dense_out = [&](int li, const Layer &l) -> bool {
            if (ane_group && use_ane_sdense && s->ane_sdense && !s->ane_sdense->failed.load(std::memory_order_acquire)) {
                AneStaticDenseCtx *sd = s->ane_sdense;
                const In xo{s->p_o, 0, 3072};
                ane_pack_x(xo, sd->x_out, 3072, sd->N);
                if (E.e) { [E.e endEncoding]; E.e = nil; }
                const uint64_t wait_v = ++sd->ev_val;
                const uint64_t sig_v = ++sd->ev_val;
                [cb encodeSignalEvent:sd->ev value:wait_v];
                [cb commit];
                inflight_cbs.push_back(cb);
                note('o');
                bool ok = sd->enqueue_out(li, wait_v, sig_v);
                cb = new_cb(m);
                if (ok) [cb encodeWaitForEvent:sd->ev value:sig_v];
                E.cb = cb;
                if (!E.prof) E.e = [cb computeCommandEncoder];
                visits_in_cb = 0;
                kicked_run = false;
                if (!ok) return false;
                AneScatterP sp{H, L, sd->y_out.stride_b / 2u, H, 0u, 0};
                E.use(@"ane_scatter_y");
                E.buf(sd->y_out.buf, 0, 0); E.b(s->p_a, 1); E.p(sp, 2);
                E.disp(MTLSizeMake((H + 31u) / 32u, (L + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
                return true;
            }
            if (!ane_group || !use_ane || !s->ane || s->ane->failed.load(std::memory_order_acquire)) return false;
            if (l.out.rp_off == UINT64_MAX) return false;
            AneDenseCtx *ane = s->ane;
            AneQuantWP wp{};
            wp.nseg = 1; wp.cols = 3072; wp.total_rows = H;
            wp.seg[0] = {l.out.rp_off, 0, (uint32_t)l.out.rows()};
            ane_pack_w(wp, ane->w_out, ane->s_out);
            const In xo{s->p_o, 0, 3072};
            ane_pack_x(xo, ane->x_out, 3072, ane->N);
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            const uint64_t wait_v = ++ane->ev_val;
            const uint64_t sig_v = ++ane->ev_val;
            [cb encodeSignalEvent:ane->ev value:wait_v];
            [cb commit];
            inflight_cbs.push_back(cb);
            bool ok = ane->enqueue(ane->out_in, ane->out_in_idx, ane->out_out, ane->out_out_idx, ane->out_proc, wait_v, sig_v);
            cb = new_cb(m);
            if (ok) [cb encodeWaitForEvent:ane->ev value:sig_v];
            E.cb = cb;
            if (!E.prof) E.e = [cb computeCommandEncoder];
            visits_in_cb = 0;
            kicked_run = false;
            if (!ok) return false;
            AneScatterP sp{H, L, ane->y_out.stride_b / 2u, H, 0u, 0};
            E.use(@"ane_scatter_y");
            E.buf(ane->y_out.buf, 0, 0); E.b(s->p_a, 1); E.p(sp, 2);
            E.disp(MTLSizeMake((H + 31u) / 32u, (L + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
            return true;
        };

        // Hardware-synchronized 1-layer-ahead async NVMe prefetch for streamed prefill (L >= 64, >= 256 cache slots):
        // Keeps at most ONE MTLIOCommandBuffer in flight at a time so Metal's internal IO staging pool stays <= ~250 MiB,
        // while overlapping next-layer NVMe reads behind GPU compute (and blk.18 behind the 36 pinned core visits).
        // Loading every expert a layer ahead keeps long passes moving. A short one, such as a tool result, uses few of them,
        // and loading the rest would push out what the reply needs: it takes as long, and replies are 16% slower.
        const char *sync_pf = getenv("INK_SYNC_PREFILL");
        const bool only_used = sync_pf ? strcmp(sync_pf, "0") != 0 : L < 256 && s->pos > 0;
        const bool async_pf = m->streaming && L >= 64 && m->cache_slots >= 256 && !only_used;
        struct PfSlot { size_t vi; uint32_t slot_map[128]; uint64_t io_wait; uint64_t pin_gen; id<MTLIOCommandBuffer> iocb; };
        std::vector<size_t> streamed_vis;
        std::vector<PfSlot> pf_q;
        size_t pf_q_head = 0, pf_next_sv = 0;
        uint32_t all_128[128];
        for (uint32_t e = 0; e < 128; e++) all_128[e] = e;
        auto compute_belady_dist = [&](size_t cur_vi, int dist[N_LAYERS]) {
            for (int j = 0; j < N_LAYERS; j++) dist[j] = 1000000;
            for (size_t k = cur_vi + 1; k < m->schedule.size(); k++) {
                int lj = m->schedule[k].layer;
                if (dist[lj] == 1000000) dist[lj] = (int)(k - cur_vi);
            }
        };
        auto enqueue_pf = [&](uint64_t cur_pin_gen = 0) {
            if (!async_pf || pf_next_sv >= streamed_vis.size()) return;
            if (m->keep_hot) update_reply_value(m);
            size_t tvi = streamed_vis[pf_next_sv++];
            int tlayer = m->schedule[tvi].layer;
            // Protect the running visit and the one still queued behind it.
            const uint64_t queued = pf_q_head < pf_q.size() ? pf_q.back().pin_gen : 0;
            const uint64_t kp1 = cur_pin_gen ? cur_pin_gen : queued;
            int bdist[N_LAYERS];
            compute_belady_dist(tvi, bdist);
            PfSlot ps{};
            ps.vi = tvi;
            ps.io_wait = ensure_experts(m, tlayer, all_128, 128, ps.slot_map, kp1, queued, &ps.pin_gen, &ps.iocb, bdist);
            pf_q.push_back(ps);
        };
        if (async_pf) {
            for (size_t vi = 0; vi < m->schedule.size(); vi++)
                if (!m->L[m->schedule[vi].layer].pinned) streamed_vis.push_back(vi);
            enqueue_pf();
            // The hybrid path syncs with the CPU every visit, which left the SSD idle between layers.
            // A second queued layer keeps it reading. Needs three layers of slots per pool.
            if (use_ane_moe && m->ssd_pool && !getenv("INK_PF_AHEAD1") &&
                m->pool_slots[0] >= 512 && (!m->dual_cache || m->pool_slots[1] >= 512)) enqueue_pf();
        }

        flush_pending_conv(E, s);
        E.use(k_embed(m->embd.t->type, true));
        if (m->stream_embd) {
            if (!stage_embd(s, (const int32_t *)s->p_tokens.contents, C)) { snprintf(err, errlen, "token_embd pread failed"); return -1; }
            E.b(s->embd_tmp, 0); E.b(s->p_hb[cur], 1); E.b(s->embd_seq, 2); E.w(m->embd_norm, 3);
        } else {
            E.w(m->embd, 0); E.b(s->p_hb[cur], 1); E.b(s->p_tokens, 2); E.w(m->embd_norm, 3);
        }
        E.tgs(C, 192);

        if (use_ane_fused && s->ane_fused && !s->ane_fused->failed.load(std::memory_order_acquire)) {
            AneFusedDensePrefillCtx *fd = s->ane_fused;
            {
                const uint32_t cs_st = fd->s_csel.stride_b / 2u;
                _Float16 *csp = (_Float16 *)fd->s_csel.buf.contents;
                memset(csp, 0, (size_t)fd->N * cs_st * sizeof(_Float16));
                for (int r = 0; r < 3; r++) {
                    int t = (int)L - 3 + r;
                    if (t >= 0 && t < (int)fd->N) csp[(size_t)t * cs_st + (size_t)r] = (_Float16)1.0f;
                }
            }
            const In hx{s->p_hb[cur], 0, H};
            ane_pack_x(hx, fd->s_h0, H, fd->N);
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            const uint64_t ane_start = ++fd->ane_val;
            fd->prof_t0 = CFAbsoluteTimeGetCurrent();
            [cb encodeSignalEvent:fd->ev_ane value:ane_start];
            [cb commit];
            inflight_cbs.push_back(cb);

            uint64_t chunk_done[AneFusedDensePrefillCtx::N_CHUNKS] = {};
            uint64_t exp_sig[2] = {0, 0};
            for (int c = 0; c < AneFusedDensePrefillCtx::N_CHUNKS; c++) chunk_done[c] = ++fd->ane_val;

            bool fok = fd->enqueue_chunk(0, ane_start, 0, chunk_done[0]) &&
                       fd->enqueue_chunk(1, chunk_done[0], 0, chunk_done[1]);
            for (int c = 0; c < AneFusedDensePrefillCtx::N_CHUNKS && fok; c++) {
                const int bank = c & 1;
                cb = new_cb(m);
                [cb encodeWaitForEvent:fd->ev_ane value:chunk_done[c]];
                E.cb = cb;
                E.e = [cb computeCommandEncoder];
                const uint32_t kv_sh = fd->s_kv[bank].stride_b / 2u;
                const uint32_t ckv_sh = fd->s_ckv[bank].stride_b / 2u;
                const uint32_t ca_sh = fd->s_ca[bank].stride_b / 2u;
                const uint32_t cm_sh = fd->s_cm[bank].stride_b / 2u;
                for (int lv = 0; lv < 6; lv++) {
                    const size_t vi = (size_t)c * 6u + (size_t)lv;
                    const int li = m->schedule[vi].layer;
                    const bool global = is_global(li);
                    const uint32_t kv_stride = global ? s->kv_cap : (uint32_t)RING;
                    const size_t cs_base = vi * CONV_VISIT_FLOATS;
                    const size_t s_a = cs_base + 6 * KV_DIM;
                    const size_t s_f = cs_base + 6 * KV_DIM + 3 * H;
                    AneKvExpP kp{(uint32_t)lv * KV_DIM, kv_sh, kv_stride, pos, (uint32_t)RING, global ? 1u : 0u};
                    E.use(k_kv(@"ane_kv_store", s->kv_fmt));
                    E.buf(fd->s_kv[bank].buf, 0, 0); E.b(s->K[vi], 1); E.p(kp, 2);
                    grid2(8, L, 32, false);
                    AneKvExpP vp{6144u + (uint32_t)lv * KV_DIM, kv_sh, kv_stride, pos, (uint32_t)RING, global ? 1u : 0u};
                    E.use(k_kv(@"ane_kv_store", s->kv_fmt));
                    E.buf(fd->s_kv[bank].buf, 0, 0); E.b(s->V[vi], 1); E.p(vp, 2);
                    grid2(8, L, 32, false);
                    uint32_t pk[4] = {3u, KV_DIM, (uint32_t)lv * KV_DIM, ckv_sh};
                    E.use(@"ane_conv_save_f16"); E.buf(fd->s_ckv[bank].buf, 0, 0); E.b(s->conv_buf, 1, cs_base); E.bytes(pk, sizeof pk, 2);
                    E.grid1(KV_DIM, 256, false);
                    uint32_t pv[4] = {3u, KV_DIM, 6144u + (uint32_t)lv * KV_DIM, ckv_sh};
                    E.use(@"ane_conv_save_f16"); E.buf(fd->s_ckv[bank].buf, 0, 0); E.b(s->conv_buf, 1, cs_base + 3 * KV_DIM); E.bytes(pv, sizeof pv, 2);
                    E.grid1(KV_DIM, 256, false);
                    uint32_t pa[4] = {3u, H, (uint32_t)lv * H, ca_sh};
                    E.use(@"ane_conv_save_f16"); E.buf(fd->s_ca[bank].buf, 0, 0); E.b(s->conv_buf, 1, s_a); E.bytes(pa, sizeof pa, 2);
                    E.grid1(H, 256, false);
                    uint32_t pm[4] = {3u, H, (uint32_t)lv * H, cm_sh};
                    E.use(@"ane_conv_save_f16"); E.buf(fd->s_cm[bank].buf, 0, 0); E.b(s->conv_buf, 1, s_f); E.bytes(pm, sizeof pm, 2);
                    E.grid1(H, 256, false);
                }
                if (c < AneFusedDensePrefillCtx::N_CHUNKS - 1) {
                    if (E.e) { [E.e endEncoding]; E.e = nil; }
                    if (c + 2 < AneFusedDensePrefillCtx::N_CHUNKS) {
                        exp_sig[bank] = ++fd->exp_val;
                        [cb encodeSignalEvent:fd->ev_exp value:exp_sig[bank]];
                    }
                    [cb commit];
                    inflight_cbs.push_back(cb);
                    if (c + 2 < AneFusedDensePrefillCtx::N_CHUNKS) {
                        fok = fd->enqueue_chunk(c + 2, chunk_done[c + 1], exp_sig[bank], chunk_done[c + 2]);
                    }
                } else {
                    AneScatterP sp{H, L, fd->s_yfin.stride_b / 2u, S4, 0u, 0};
                    E.use(@"ane_scatter_y");
                    E.buf(fd->s_yfin.buf, 0, 0); E.b(s->p_y, 1); E.p(sp, 2);
                    E.disp(MTLSizeMake((H + 31u) / 32u, (L + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
                }
            }
            if (!fok) {
                fd->wait_idle();
                snprintf(err, errlen, "ANE fused prefill enqueue failed");
                return -1;
            }
            if (getenv("INK_ANE_PROFILE")) {
                fd->wait_idle();
                fprintf(stderr, "ink: ANE fused chunks (ms):");
                double prev = fd->prof_t0;
                for (int c = 0; c < AneFusedDensePrefillCtx::N_CHUNKS; c++) {
                    fprintf(stderr, " c%d=%.1f", c, (fd->prof_done[c] - prev) * 1e3);
                    prev = fd->prof_done[c];
                }
                fprintf(stderr, " | sum=%.1fms\n", (fd->prof_done[AneFusedDensePrefillCtx::N_CHUNKS - 1] - fd->prof_t0) * 1e3);
            }
            visits_in_cb = 0;
            kicked_run = false;
            goto after_prefill_backbone;
        }

        {
        std::vector<int> blocks, prelude_blocks, bank_blocks;
        int next_slot = 0;
        for (size_t vi = 0; vi < m->schedule.size(); vi++) {
            const int i = m->schedule[vi].layer, pass = m->schedule[vi].pass;
            const Layer &l = m->L[i];
            const bool global = is_global(i), bank = pass > 0;
            id<MTLBuffer> cs = s->conv_buf;
            const size_t cs_base = vi * CONV_VISIT_FLOATS;
            const size_t s_a = cs_base + 6 * KV_DIM, s_f = cs_base + 6 * KV_DIM + 3 * H;

            if (i == LOOP_START && prelude < 0) { prelude = cur; prelude_blocks = blocks; }
            else if (i == LOOP_START) {
                bank_blocks.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                bankb = cur; cur = prelude; blocks = prelude_blocks;
            }
            id<MTLBuffer> h = s->p_hb[cur];

            const int write_slot = i % BLOCK == 0 ? next_slot++ : -1, nh = next_h();
            uint32_t slot_map[128] = {0};
            uint64_t async_sig_val = 0, cur_pin_gen = 0, ssd_wait_after = 0;
            for (g0 = 0; g0 < C; g0 += L) {
            L = group_len(g0); pos = pos0 + g0; ttiles = (L + 31) / 32;
            const bool first_group = g0 == 0, last_group = g0 + L >= C;
            ane_group = first_group || L >= ANE_REST;
            if (!first_group && write_slot >= 0) blocks.pop_back();   // attention doesn't see the slot this visit writes
            const T *nq = global ? &l.q_inp_norm : &l.attn_norm, *nk = global ? &l.k_inp_norm : &l.attn_norm,
                    *nv = global ? &l.v_inp_norm : &l.attn_norm;
            if (bank) mixb(blocks, h, i ? &l.attn_res_query : nullptr, global ? 3 : 1, s->p_mixed, i == 0, write_slot, {}, RI_MIXED);
            else if (global) mixb(blocks, h, &l.attn_res_query, 3, s->p_mixed, false, write_slot, {nq, nk, nv}, RI_MIXED);
            else mixb(blocks, h, i ? &l.attn_res_query : nullptr, 1, s->p_mixed, i == 0, write_slot, {nq}, RI_MIXED);
            if (write_slot >= 0) blocks.push_back(write_slot);

            In xin[3];
            if (bank) {
                mixb(bank_blocks, s->p_hb[bankb], &l.loop_msg_query, 4, s->p_msgs, false, -1, {}, RI_MSGS);
                const uint32_t r1 = global ? 1u : 0u, r2 = global ? 2u : 0u;
                ctrlb(l, {0, 1, 2}, s->p_mixed, {0, r1, r2}, {0, 1, 2}, s->p_xin, {0, 1, 2},
                      {RI_MIXED, RI_MIXED + r1, RI_MIXED + r2}, {RI_MSGS, RI_MSGS + 1, RI_MSGS + 2}, {nq, nk, nv});
                for (int k = 0; k < 3; k++) xin[k] = In{s->p_xin, (size_t)k * H, S4};
            } else {
                for (int k = 0; k < 3; k++) xin[k] = In{s->p_mixed, global ? (size_t)k * H : 0, S4};
            }
            if (!ane_dense_qkv(i, l, global, bank, xin)) {
                if (global)
                    gemm({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                          {&l.k, {1, P_K}}, {&l.v, {2, P_V}}, {&l.k_conv_proj, {1, P_DK}}, {&l.v_conv_proj, {2, P_DV}}},
                         xin, s->p_proj, P_END, 0);
                else
                    gemm({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                          {&l.k, {1, P_K}}, {&l.v, {2, P_V}}}, xin, s->p_proj, P_END, 0);
            }
            if (s->lora && s->lora_scale != 0.f && s->lora->L[i].has_attn_in) {
                id<MTLBuffer> lx[3] = {xin[0].b, xin[1].b, xin[2].b};
                size_t loff[3] = {xin[0].off, xin[1].off, xin[2].off};
                uint32_t lts[3] = {xin[0].ts, xin[1].ts, xin[2].ts};
                E.lora_attn_in(s->lora, s->lora_scale, i, global, lx, loff, lts, s->p_proj, 0, P_END, s->p_lora_mid, L);
            }

            const uint32_t kv_stride = global ? s->kv_cap : (uint32_t)RING;
            const int pfm = pf_attn_mode(m);
            const bool attn_v1 = getenv("INK_DEBUG_ATTN_V1") != nullptr;
            NSString *attn_base = attn_v1 ? @"pf_attn" : (pfm == 2 ? @"pf_attn2_fast" : pfm == 0 ? @"pf_attn2_f32" : @"pf_attn2");
            // Sub-slice QKV post + attention at PB (512) tokens so the sliding KV ring (WINDOW + PB = 1536)
            // never aliases and transient p_rel (48 MiB) / p_qh (3 MiB) stay capped even for wide chunks (1024-2048).
            for (uint32_t t0 = 0; t0 < L; t0 += (uint32_t)PB) {
                const uint32_t sl = std::min<uint32_t>((uint32_t)PB, L - t0);
                const uint32_t spos = pos + t0;
                const size_t proj_off = (size_t)t0 * P_END;
                const size_t o_off = (size_t)t0 * 3072;
                QkvpParams qp{spos, global ? 1u : 0u, (uint32_t)RING, sl, global ? dconv : sconv, kv_stride,
                              l.q_clip.off(), l.rel_clip.off(), l.rel_bias.off(), l.k_conv.off(), l.v_conv.off()};
                E.use(k_kv(@"pf_qkv_post", s->kv_fmt));
                W0(0); E.b(s->p_proj, 1, proj_off); E.b(cs, 2, cs_base); E.b(s->K[vi], 3); E.b(s->V[vi], 4);
                E.b(s->p_qn, 5); E.b(s->p_rel, 6); E.p(qp, 7);
                grid2(136, sl, 32);
                {
                    uint32_t pk[4] = {sl, KV_DIM, P_END, 0};
                    E.use(@"pf_conv_save"); E.b(s->p_proj, 0, proj_off + P_K); E.b(cs, 1, cs_base); E.bytes(pk, sizeof pk, 2);
                    E.grid1(KV_DIM, 256, false);
                    E.use(@"pf_conv_save"); E.b(s->p_proj, 0, proj_off + P_V); E.b(cs, 1, cs_base + 3 * KV_DIM); E.bytes(pk, sizeof pk, 2);
                    E.grid1(KV_DIM, 256, false);
                }
                const uint32_t L_pad = ((sl + 63u) / 64u) * 64u;
                AttpParams ap{spos, sl, global ? 0u : (uint32_t)RING, global ? 1u : 0u, kv_stride, L_pad};
                E.use(k_kv(attn_base, s->kv_fmt));
                E.b(s->p_qn, 0); E.b(s->K[vi], 1); E.b(s->V[vi], 2); E.b(s->p_rel, 3);
                E.b(s->p_proj, 4, proj_off); E.b(s->p_o, 5, o_off); E.p(ap, 6);
                if (!attn_v1 && pfm == 2) {
                    E.b(s->p_qh, 7);
                    grid2(N_HEAD, (sl + 63) / 64, 256);
                } else if (attn_v1) {
                    grid2(N_HEAD, (sl + 7) / 8, 32);
                } else {
                    grid2(N_HEAD, (sl + 31) / 32, 128);
                }
            }
            static const int pf_stop = getenv("INK_DEBUG_PF_STOP") ? atoi(getenv("INK_DEBUG_PF_STOP")) : -1;   // debugging
            if ((int)vi == pf_stop) goto after_visits;

            {
                if (!ane_dense_out(i, l)) {
                    const In xo[3] = {{s->p_o, 0, 3072}, {nil, 0, 0}, {nil, 0, 0}};
                    gemm({{&l.out, {0, 0}}}, xo, s->p_a, H, 0);
                }
                if (s->lora && s->lora_scale != 0.f && s->lora->L[i].d[LP_OUT].rank)
                    E.lora_out(s->lora, s->lora_scale, i, s->p_o, 0, 3072, s->p_a, 0, H, s->p_lora_mid, L);
            }
            conv_post(s->p_a, cs, s_a, l.attn_post_conv, h, s->p_resid, write_slot >= 0);
            conv_save(s->p_a, 0, H, H, cs, s_a);

            size_t ffn_off = 0;
            if (bank) {
                mixb(blocks, s->p_resid, &l.ffn_res_query, 1, s->p_y, false, -1, {}, RI_FFN);
                ctrlb(l, {3}, s->p_y, {0}, {3}, s->p_y, {1}, {RI_FFN}, {RI_MSGS + 3}, {&l.ffn_norm});
                ffn_off = H;
            } else {
                mixb(blocks, s->p_resid, &l.ffn_res_query, 1, s->p_y, false, -1, {&l.ffn_norm}, RI_FFN);
            }

            // FFN: Path A Dense Unrolled SwiGLU or MoE
            if (m->is_dense_unrolled) {
                bool ran_ane_ffn = false;
                if (use_ane_dffn && s->ane_dffn && !s->ane_dffn->failed.load(std::memory_order_acquire)) {
                    AneDenseFFNCtx *df = s->ane_dffn;
                    const In xf{s->p_y, ffn_off, S4};
                    ane_pack_x(xf, df->x, H, df->N);
                    if (E.e) { [E.e endEncoding]; E.e = nil; }
                    const uint64_t wait_v = ++df->ev_val;
                    const uint64_t sig_v = ++df->ev_val;
                    [cb encodeSignalEvent:df->ev value:wait_v];
                    [cb commit];
                    inflight_cbs.push_back(cb);
                    bool ok = df->enqueue_visit(vi, wait_v, sig_v);
                    cb = new_cb(m);
                    if (ok) [cb encodeWaitForEvent:df->ev value:sig_v];
                    E.cb = cb;
                    if (!E.prof) E.e = [cb computeCommandEncoder];
                    visits_in_cb = 0;
                    kicked_run = false;
                    if (ok) {
                        AneScatterP sp{H, L, df->y.stride_b / 2u, H, 0u, 0};
                        E.use(@"ane_scatter_y");
                        E.buf(df->y.buf, 0, 0); E.b(s->p_m, 1); E.p(sp, 2);
                        E.disp(MTLSizeMake((H + 31u) / 32u, (L + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
                        ran_ane_ffn = true;
                    }
                }
                if (!ran_ane_ffn) {
                    const uint32_t dff = m->dense_ff;
                    const int p_idx = (i >= LOOP_START && i < LOOP_END) ? m->schedule[vi].pass : 0;
                    const In fx[3] = {{s->p_y, ffn_off, S4}, {nil, 0, 0}, {nil, 0, 0}};
                    gemm({{&l.dense_gate[p_idx], {0, 0}}, {&l.dense_up[p_idx], {0, dff}}}, fx, s->p_act, 2u * dff, 0);
                    uint32_t swp[4] = {dff, L, 2u * dff, m->dense_ffn_softcap ? 1u : 0u};
                    E.use(@"dense_swiglu");
                    E.b(s->p_act, 0); E.b(s->p_z, 1); E.bytes(swp, sizeof swp, 2);
                    E.disp(MTLSizeMake((dff + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
                    const In dx[3] = {{s->p_z, 0, dff}, {nil, 0, 0}, {nil, 0, 0}};
                    gemm({{&l.dense_down[p_idx], {0, 0}}}, dx, s->p_m, H, 0);
                }
            } else {
                uint32_t rp[3] = {L, S4, m->n_experts[i]};
                E.use(@"pf_router");
                E.w(l.router, 0); E.b(s->p_y, 1, ffn_off); E.b(s->p_router, 2); E.bytes(rp, sizeof rp, 3);
                grid2(2, ttiles, 128);
                E.use(@"pf_clear"); E.b(s->p_counts, 0); E.grid1(128, 128);
                uint32_t cap = B;
                uint32_t cap_pk = B | (m->top_k << 16);
                E.use(@"pf_route");
                E.b(s->p_router, 0); E.w(l.router_bias, 1); E.b(s->p_ids, 2); E.b(s->p_wts, 3); E.b(s->p_counts, 4);
                E.b(s->p_lists, 5); E.p(cap_pk, 6);
                E.tgs(L, 32);
                E.use(@"pf_plan"); E.b(s->p_counts, 0); E.b(s->p_tiles, 1); E.b(s->p_args, 2); E.tgs(1, 32);
                const bool streamed = !l.pinned;
                if (m->keep_hot) { E.use(@"pf_heat"); E.b(s->p_counts, 0); E.buf(m->heat_buf, (NSUInteger)i * 128 * sizeof(uint32_t), 1); E.tgs(1, 128); }
                if (streamed && !first_group) {
                    // The first group loaded this visit's experts, and they stay pinned.
                } else if (streamed && async_pf) {
                    PfSlot &cur_ps = pf_q[pf_q_head++];
                    memcpy(slot_map, cur_ps.slot_map, sizeof slot_map);
                    cur_pin_gen = cur_ps.pin_gen;
                    if (cur_ps.iocb) {
                        // Commit attention/router work so GPU runs concurrently while waiting for MTLIO staging reclaim.
                        kick_cb();
                        [cur_ps.iocb waitUntilCompleted];
                        cur_ps.iocb = nil;
                    } else if (m->ssd_pool && cur_ps.io_wait > 0) {
                        // Commit attention/router work immediately so GPU stays busy while SsdPool finishes cur_ps,
                        // and let the MoE CB wait on io_ev directly on-device before CPU enqueues the next layer.
                        if (E.e) { [E.e endEncoding]; E.e = nil; }
                        [cb commit];
                        inflight_cbs.push_back(cb);
                        cb = new_cb(m);
                        [cb encodeWaitForEvent:m->io_ev value:cur_ps.io_wait];
                        E.cb = cb;
                        if (!E.prof) E.e = [cb computeCommandEncoder];
                        visits_in_cb = 0;
                        kicked_run = false;
                        ssd_wait_after = cur_ps.io_wait;
                    }
                    async_sig_val = ++m->gpu_ev_val;
                } else if (streamed) {
                    if (!flush_cb(UINT64_MAX)) return -1;
                    const uint32_t *cnts = (const uint32_t *)s->p_counts.contents;
                    uint32_t active_ids[128]; int nact = 0;
                    for (uint32_t e = 0; e < 128; e++) if (cnts[e] > 0 || C > G) active_ids[nact++] = e;
                    int bdist[N_LAYERS];
                    compute_belady_dist(vi, bdist);
                    uint64_t wait_val = ensure_experts(m, i, active_ids, nact, slot_map, 0, 0, nullptr, nullptr, bdist);
                    cb = new_cb(m);
                    if (wait_val > 0) [cb encodeWaitForEvent:m->io_ev value:wait_val];
                    E.cb = cb;
                    if (!E.prof) E.e = [cb computeCommandEncoder];
                }
                static const bool no_pf_rp = getenv("INK_NO_PF_RP") != nullptr;
                const bool no_raw = m->streaming || !m->f.base;   // the file's own expert tensors are not loaded
                const bool rp_gu_pf = m->has_repack_moe && (no_raw || l.gate_up.t->type == GGUF_TYPE_TQ1_5 || (!no_pf_rp && l.gate_up.t->type == GGUF_TYPE_IQ2_XXS));
                const bool rp_dn_pf = m->has_repack_moe && (no_raw || l.down.t->type == GGUF_TYPE_TQ1_5);
                const bool has_gu_lora = s->lora && s->lora_scale != 0.f && (s->lora->L[i].gate.rank || s->lora->L[i].up.rank);
                const bool has_dn_lora = s->lora && s->lora_scale != 0.f && s->lora->L[i].down.rank;
                const bool ane_smoe_here = ane_group && use_ane_smoe && s->ane_smoe && !s->ane_smoe->failed.load(std::memory_order_acquire) &&
                                           m->has_repack_moe && !streamed && !has_gu_lora && !has_dn_lora &&
                                           l.gate_up.t->type == GGUF_TYPE_TQ1_5 && l.down.t->type == GGUF_TYPE_TQ1_5;
                const bool ane_moe_here = ane_group && !ane_smoe_here && use_ane_moe && s->ane_moe && !s->ane_moe->failed.load(std::memory_order_acquire) &&
                                          m->has_repack_moe && !has_gu_lora && !has_dn_lora &&
                                          (l.gate_up.t->type == GGUF_TYPE_IQ2_XXS || l.gate_up.t->type == GGUF_TYPE_TQ1_5) &&
                                          (l.down.t->type == GGUF_TYPE_Q2_0 || l.down.t->type == GGUF_TYPE_IQ4_NL || l.down.t->type == GGUF_TYPE_TQ1_5);
                if (ane_smoe_here) {
                    if (!flush_cb(UINT64_MAX)) return -1;
                    cb = new_cb(m);
                    E.cb = cb; E.e = [cb computeCommandEncoder];
                    visits_in_cb = 0; kicked_run = false;
                    auto *cnts = (uint32_t *)s->p_counts.contents;
                    struct AneStaticJob { uint32_t eid, s0, cnt; };
                    std::vector<AneStaticJob> ane_jobs;
                    AneStaticMoeCtx *am_s = s->ane_smoe;
                    auto heavy = select_ane_experts(cnts, smoe_min, (int)m->n_experts[i]);
                    for (const auto &ec : heavy) {
                        cnts[ec.eid] = 0;
                        for (uint32_t s0 = 0; s0 < ec.cnt; s0 += am_s->N) {
                            const uint32_t rows = std::min(am_s->N, ec.cnt - s0);
                            ane_jobs.push_back({ec.eid, s0, rows});
                        }
                    }
                    uint32_t *tiles_u32 = (uint32_t *)s->p_tiles.contents;
                    uint32_t g_total = 0;
                    for (uint32_t e = 0; e < 128; e++) {
                        if (cnts[e] == 0) continue;
                        for (uint32_t s0 = 0; s0 < cnts[e]; s0 += 32u) {
                            tiles_u32[g_total * 2u] = e;
                            tiles_u32[g_total * 2u + 1u] = s0;
                            g_total++;
                        }
                    }
                    if (log_moe) {
                        hybrid_rows += (uint64_t)m->top_k * L;
                        const int bidx = am_s->N == 64 ? 0 : am_s->N == 128 ? 1 : 2;
                        for (const auto &job : ane_jobs) {
                            ane_rows += job.cnt;
                            ++ane_batches[bidx];
                        }
                        gpu_tiles += g_total;
                    }
                    {
                        uint32_t st_y = S4;
                        E.use(@"fwht128_rows");
                        E.b(s->p_y, 0, ffn_off); E.p(st_y, 1);
                        E.tgs2(18, L, 32);
                    }
                    id<MTLBuffer> gu_buf = m->repack_buf;
                    NSUInteger gu_off = (NSUInteger)l.gate_up.rp_off;
                    id<MTLBuffer> dn_buf = m->repack_buf;
                    NSUInteger dn_off = (NSUInteger)l.down.rp_off;
                    PmoeParams gp{FF, S4, l.gate_up.row_bytes(), l.rp_exp_stride, B, 0u};
                    PmoeParams dp{FF, FF, l.down.row_bytes(), l.rp_exp_stride, B, 0u};
                    auto encode_gpu_slice = [&](uint32_t g0, uint32_t g1) {
                        if (g1 <= g0) return;
                        const uint32_t gn = g1 - g0;
                        E.use(k_gate_up_pf(m, l.gate_up.t->type, true));
                        E.buf(gu_buf, gu_off, 0);
                        E.b(s->p_y, 1, ffn_off); E.b(s->p_act, 2); E.p(gp, 3); E.b(s->p_counts, 4); E.b(s->p_lists, 5);
                        E.buf(s->p_tiles, (NSUInteger)g0 * 8u, 6);
                        E.p(dummy_slot, 7);
                        E.b(s->p_act, 8);
                        E.tgs2(gn, 36, 128);
                        E.use(@"fwht128_act_tiles");
                        E.b(s->p_act, 0); E.b(s->p_counts, 1); E.b(s->p_lists, 2);
                        E.buf(s->p_tiles, (NSUInteger)g0 * 8u, 3); E.p(cap, 4);
                        E.tgs3(9, 32, gn, 32);
                        E.use(k_down_pf(m, l.down.t->type, true));
                        E.buf(dn_buf, dn_off, 0);
                        E.b(s->p_act, 1); E.b(s->p_z, 2); E.p(dp, 3); E.b(s->p_counts, 4); E.b(s->p_lists, 5);
                        E.buf(s->p_tiles, (NSUInteger)g0 * 8u, 6);
                        E.p(dummy_slot, 7);
                        E.tgs2(gn, 36, 128);
                    };
                    auto pack_wave = [&](uint32_t bank_idx, size_t j0, size_t jn) {
                        for (size_t k = 0; k < jn; k++) {
                            const AneStaticJob &aj = ane_jobs[j0 + k];
                            auto &sl = am_s->slots[bank_idx * AneStaticMoeCtx::WAVE + k];
                            AneMoeXP xp{aj.eid, aj.s0, aj.cnt, am_s->N, B, S4, sl.x.stride_b / 2u, 0u};
                            E.use(@"ane_pack_moe_x_fp16");
                            E.b(s->p_y, 0, ffn_off); E.b(s->p_lists, 1); E.buf(sl.x.buf, 0, 2); E.p(xp, 3);
                            E.disp(MTLSizeMake((am_s->N + 31u) / 32u, (H + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                        }
                    };
                    auto scatter_wave = [&](uint32_t bank_idx, size_t j0, size_t jn) {
                        for (size_t k = 0; k < jn; k++) {
                            const AneStaticJob &aj = ane_jobs[j0 + k];
                            auto &sl = am_s->slots[bank_idx * AneStaticMoeCtx::WAVE + k];
                            AneMoeXP sp{aj.eid, aj.s0, aj.cnt, am_s->N, B, S4, sl.y.stride_b / 2u, 0u};
                            E.use(@"ane_scatter_moe_z");
                            E.buf(sl.y.buf, 0, 0); E.b(s->p_lists, 1); E.b(s->p_z, 2); E.p(sp, 3);
                            E.disp(MTLSizeMake((H + 31u) / 32u, (aj.cnt + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                        }
                    };
                    if (ane_jobs.empty()) {
                        encode_gpu_slice(0, g_total);
                    } else {
                        const size_t nwaves = (ane_jobs.size() + AneStaticMoeCtx::WAVE - 1u) / AneStaticMoeCtx::WAVE;
                        std::vector<uint64_t> wave_sig(nwaves, 0);
                        auto launch_ane = [&](size_t wave, size_t jn, uint64_t pack_v, uint64_t prev_ane_v) -> uint64_t {
                            uint64_t cur_v = prev_ane_v;
                            for (size_t k = 0; k < jn; k++) {
                                uint64_t sv = ++am_s->ev_val;
                                uint64_t pw = (k == 0) ? pack_v : 0u;
                                uint64_t aw = (k == 0) ? prev_ane_v : cur_v;
                                const size_t j = wave * AneStaticMoeCtx::WAVE + k;
                                if (!am_s->enqueue_slot(i, ane_jobs[j].eid, (uint32_t)(j % AneStaticMoeCtx::SLOTS), pw, aw, sv)) return 0;
                                cur_v = sv;
                            }
                            return cur_v;
                        };
                        size_t jn0 = std::min<size_t>(AneStaticMoeCtx::WAVE, ane_jobs.size());
                        pack_wave(0u, 0u, jn0);
                        if (E.e) { [E.e endEncoding]; E.e = nil; }
                        uint64_t pv0 = ++am_s->pack_val;
                        [cb encodeSignalEvent:am_s->ev_pack value:pv0];
                        [cb commit]; inflight_cbs.push_back(cb);
                        wave_sig[0] = launch_ane(0u, jn0, pv0, 0u);
                        cb = new_cb(m); E.cb = cb; E.e = [cb computeCommandEncoder];
                        if (nwaves > 1u) {
                            size_t jn1 = std::min<size_t>(AneStaticMoeCtx::WAVE, ane_jobs.size() - AneStaticMoeCtx::WAVE);
                            pack_wave(1u, AneStaticMoeCtx::WAVE, jn1);
                            if (E.e) { [E.e endEncoding]; E.e = nil; }
                            uint64_t pv1 = ++am_s->pack_val;
                            [cb encodeSignalEvent:am_s->ev_pack value:pv1];
                            [cb commit]; inflight_cbs.push_back(cb);
                            wave_sig[1] = launch_ane(1u, jn1, pv1, wave_sig[0]);
                            cb = new_cb(m); E.cb = cb; E.e = [cb computeCommandEncoder];
                        }
                        for (size_t w = 0; w < nwaves; w++) {
                            const uint32_t bank_idx = (uint32_t)(w & 1u);
                            uint32_t g0 = (uint32_t)((w * g_total) / nwaves);
                            uint32_t g1 = (uint32_t)(((w + 1u) * g_total) / nwaves);
                            if (g1 > g0) {
                                encode_gpu_slice(g0, g1);
                                if (E.e) { [E.e endEncoding]; E.e = nil; }
                                [cb commit]; inflight_cbs.push_back(cb);
                                cb = new_cb(m); E.cb = cb;
                            } else if (E.e) {
                                [E.e endEncoding]; E.e = nil;
                            }
                            if (wave_sig[w] > 0) [cb encodeWaitForEvent:am_s->ev value:wave_sig[w]];
                            E.e = [cb computeCommandEncoder];
                            size_t cj0 = w * AneStaticMoeCtx::WAVE;
                            size_t cjn = std::min<size_t>(AneStaticMoeCtx::WAVE, ane_jobs.size() - cj0);
                            scatter_wave(bank_idx, cj0, cjn);
                            if (w + 2u < nwaves) {
                                size_t nj0 = (w + 2u) * AneStaticMoeCtx::WAVE;
                                size_t njn = std::min<size_t>(AneStaticMoeCtx::WAVE, ane_jobs.size() - nj0);
                                pack_wave(bank_idx, nj0, njn);
                                if (E.e) { [E.e endEncoding]; E.e = nil; }
                                uint64_t npv = ++am_s->pack_val;
                                [cb encodeSignalEvent:am_s->ev_pack value:npv];
                                [cb commit]; inflight_cbs.push_back(cb);
                                wave_sig[w + 2u] = launch_ane(w + 2u, njn, npv, wave_sig[w + 1u]);
                                cb = new_cb(m); E.cb = cb; E.e = [cb computeCommandEncoder];
                            }
                        }
                        visits_in_cb = 0; kicked_run = false;
                    }
                } else if (ane_moe_here) {
                    // Flush router/route CB so p_counts is ready on CPU for hybrid GPU/ANE expert split.
                    if (streamed && async_pf) {
                        // Attention + route CB was already committed if ssd_wait_after > 0; wait for it before reading p_counts.
                        if (!flush_cb(UINT64_MAX)) return -1;
                        cb = new_cb(m);
                        if (ssd_wait_after > 0) [cb encodeWaitForEvent:m->io_ev value:ssd_wait_after];
                        E.cb = cb; E.e = [cb computeCommandEncoder];
                        visits_in_cb = 0; kicked_run = false;
                    } else if (!streamed) {
                        if (!flush_cb(UINT64_MAX)) return -1;
                        cb = new_cb(m);
                        E.cb = cb; E.e = [cb computeCommandEncoder];
                        visits_in_cb = 0; kicked_run = false;
                    }
                    auto *cnts = (uint32_t *)s->p_counts.contents;
                    struct AneJob { uint32_t eid, s0, cnt; AneMoeGraph *graph; };
                    std::vector<AneJob> ane_jobs;
                    AneMoeCtx *am = s->ane_moe;
                    // On pruned models (e.g. 56 core / 32 outer), cap default K at ~87% of layer experts
                    // so GPU stays busy alongside ANE on smaller outer layers (unless INK_ANE_MOE is explicit).
                    const int k_cap = (getenv("INK_ANE_MOE") != nullptr || !m->is_pruned)
                        ? ane_moe_k_env
                        : std::min<int>(ane_moe_k_env, (int)(m->n_experts[i] * 7u / 8u));
                    const bool split = wide_ane && L > PB;
                    auto heavy = split
                        ? plan_wide_experts((uint32_t *)s->p_lists.contents, B, cnts, ane_moe_min, k_cap)
                        : select_ane_experts(cnts, ane_moe_min, k_cap);
                    for (const auto &ec : heavy) {
                        if (!split) cnts[ec.eid] = 0;
                        for (uint32_t s0 = 0; s0 < ec.cnt; s0 += am->primary.N) {
                            const uint32_t rows = std::min(am->primary.N, ec.cnt - s0);
                            ane_jobs.push_back({ec.eid, cnts[ec.eid] + s0, rows, am->graph_for(rows)});
                        }
                    }
                    // Group equal widths to switch ANE graphs at most twice per visit.
                    if (am->medium.ready || am->small.ready) {
                        std::stable_sort(ane_jobs.begin(), ane_jobs.end(), [](const AneJob &a, const AneJob &b) {
                            return a.graph->N > b.graph->N;
                        });
                    }
                    uint32_t *tiles_u32 = (uint32_t *)s->p_tiles.contents;
                    uint32_t g_total = 0;
                    for (uint32_t e = 0; e < 128; e++) {
                        if (cnts[e] == 0) continue;
                        for (uint32_t s0 = 0; s0 < cnts[e]; s0 += 32u) {
                            tiles_u32[g_total * 2u] = e;
                            tiles_u32[g_total * 2u + 1u] = s0;
                            g_total++;
                        }
                    }
                    if (log_moe) {
                        hybrid_rows += (uint64_t)m->top_k * L;
                        for (const auto &job : ane_jobs) {
                            ane_rows += job.cnt;
                            ++ane_batches[job.graph->N == 64 ? 0 : job.graph->N == 128 ? 1 : 2];
                        }
                        gpu_tiles += g_total;
                    }
                    const uint64_t gu_stride = streamed ? m->cache_stride_for(i) : l.rp_exp_stride;
                    const uint64_t dn_stride = streamed ? m->cache_stride_for(i) : l.rp_exp_stride;
                    id<MTLBuffer> gu_buf = streamed ? m->cache_buf_for(i) : (m->streaming ? m->pinned_moe_buf : m->repack_buf);
                    NSUInteger gu_off = streamed ? 0 : (NSUInteger)l.gate_up.rp_off;
                    id<MTLBuffer> dn_buf = streamed ? m->cache_buf_for(i) : (m->streaming ? m->pinned_moe_buf : m->repack_buf);
                    NSUInteger dn_off = streamed ? (NSUInteger)m->dn_off : (NSUInteger)l.down.rp_off;
                    NSString *gu_pack_kn = (l.gate_up.t->type == GGUF_TYPE_TQ1_5) ? @"ane_pack_moe_gu_tq15_rp" : @"ane_pack_moe_gu_iq2_rp";
                    NSString *dn_pack_kn = (l.down.t->type == GGUF_TYPE_TQ1_5) ? @"ane_pack_moe_dn_tq15_rp"
                                         : (l.down.t->type == GGUF_TYPE_Q2_0) ? @"ane_pack_moe_dn_q2_rp" : @"ane_pack_moe_dn_iq4_rp";
                    const bool is_tq15_gu = (l.gate_up.t->type == GGUF_TYPE_TQ1_5);
                    const bool is_tq15_dn = (l.down.t->type == GGUF_TYPE_TQ1_5);
                    if (is_tq15_gu) {
                        uint32_t st_y = S4;
                        E.use(@"fwht128_rows");
                        E.b(s->p_y, 0, ffn_off); E.p(st_y, 1);
                        E.tgs2(18, L, 32);
                    }
                    PmoeParams gp{FF, S4, l.gate_up.row_bytes(), gu_stride, B, streamed ? 1u : 0u};
                    PmoeParams dp{FF, FF, l.down.row_bytes(), dn_stride, B, streamed ? 1u : 0u};
                    auto encode_gpu_slice = [&](uint32_t g0, uint32_t g1) {
                        if (g1 <= g0) return;
                        const uint32_t gn = g1 - g0;
                        E.use(k_gate_up_pf(m, l.gate_up.t->type, true));
                        E.buf(gu_buf, gu_off, 0);
                        E.b(s->p_y, 1, ffn_off); E.b(s->p_act, 2); E.p(gp, 3); E.b(s->p_counts, 4); E.b(s->p_lists, 5);
                        E.buf(s->p_tiles, (NSUInteger)g0 * 8u, 6);
                        if (streamed) E.bytes(slot_map, sizeof slot_map, 7); else E.p(dummy_slot, 7);
                        E.b(s->p_act, 8);
                        E.tgs2(gn, 36, 128);
                        if (is_tq15_dn) {
                            E.use(@"fwht128_act_tiles");
                            E.b(s->p_act, 0); E.b(s->p_counts, 1); E.b(s->p_lists, 2);
                            E.buf(s->p_tiles, (NSUInteger)g0 * 8u, 3); E.p(cap, 4);
                            E.tgs3(9, 32, gn, 32);
                        }
                        E.use(k_down_pf(m, l.down.t->type, true));
                        E.buf(dn_buf, dn_off, 0);
                        E.b(s->p_act, 1); E.b(s->p_z, 2); E.p(dp, 3); E.b(s->p_counts, 4); E.b(s->p_lists, 5);
                        E.buf(s->p_tiles, (NSUInteger)g0 * 8u, 6);
                        if (streamed) E.bytes(slot_map, sizeof slot_map, 7); else E.p(dummy_slot, 7);
                        E.tgs2(gn, 36, 128);
                    };
                    auto pack_wave = [&](uint32_t bank, size_t j0, size_t jn) {
                        for (size_t k = 0; k < jn; k++) {
                            const AneJob &aj = ane_jobs[j0 + k];
                            auto &sl = aj.graph->slots[bank * AneMoeCtx::WAVE + k];
                            auto &wt = am->weights[bank * AneMoeCtx::WAVE + k];
                            AneMoePackWP gup{aj.eid, streamed ? 1u : 0u, wt.wgu.stride_b, wt.sgu.stride_b / 2u, gu_stride};
                            E.use(gu_pack_kn);
                            E.buf(gu_buf, gu_off, 0);
                            if (streamed) E.bytes(slot_map, sizeof slot_map, 1); else E.p(dummy_slot, 1);
                            E.buf(wt.wgu.buf, 0, 2); E.buf(wt.sgu.buf, 0, 3); E.p(gup, 4);
                            E.tgs(2u * FF, 128, false);
                            AneMoePackWP dnp{aj.eid, streamed ? 1u : 0u, wt.wdn.stride_b, wt.sdn.stride_b / 2u, dn_stride};
                            E.use(dn_pack_kn);
                            E.buf(dn_buf, dn_off, 0);
                            if (streamed) E.bytes(slot_map, sizeof slot_map, 1); else E.p(dummy_slot, 1);
                            E.buf(wt.wdn.buf, 0, 2); E.buf(wt.sdn.buf, 0, 3); E.p(dnp, 4);
                            E.tgs(H, 128, false);
                            AneMoeXP xp{aj.eid, aj.s0, aj.cnt, aj.graph->N, B, S4, sl.x.stride_b / 2u, 0u};
                            E.use(@"ane_pack_moe_x_fp16");
                            E.b(s->p_y, 0, ffn_off); E.b(s->p_lists, 1); E.buf(sl.x.buf, 0, 2); E.p(xp, 3);
                            E.disp(MTLSizeMake((aj.graph->N + 31u) / 32u, (H + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                        }
                    };
                    auto scatter_wave = [&](uint32_t bank, size_t j0, size_t jn) {
                        for (size_t k = 0; k < jn; k++) {
                            const AneJob &aj = ane_jobs[j0 + k];
                            auto &sl = aj.graph->slots[bank * AneMoeCtx::WAVE + k];
                            AneMoeXP sp{aj.eid, aj.s0, aj.cnt, aj.graph->N, B, S4, sl.y.stride_b / 2u, 0u};
                            E.use(@"ane_scatter_moe_z");
                            E.buf(sl.y.buf, 0, 0); E.b(s->p_lists, 1); E.b(s->p_z, 2); E.p(sp, 3);
                            E.disp(MTLSizeMake((H + 31u) / 32u, (aj.cnt + 31u) / 32u, 1), MTLSizeMake(32, 8, 1), false);
                        }
                    };
                    if (ane_jobs.empty()) {
                        encode_gpu_slice(0, g_total);
                    } else {
                        const size_t nwaves = (ane_jobs.size() + AneMoeCtx::WAVE - 1u) / AneMoeCtx::WAVE;
                        std::vector<uint64_t> wave_sig(nwaves, 0);
                        auto launch_ane = [&](size_t wave, size_t jn, uint64_t pack_v, uint64_t prev_ane_v) -> uint64_t {
                            uint64_t cur_v = prev_ane_v;
                            for (size_t k = 0; k < jn; k++) {
                                uint64_t sv = ++am->ev_val;
                                uint64_t pw = (k == 0) ? pack_v : 0u;
                                uint64_t aw = (k == 0) ? prev_ane_v : cur_v;
                                // Match the exact graph and ping-pong slot packed by Metal.
                                const size_t j = wave * AneMoeCtx::WAVE + k;
                                if (!am->enqueue_slot(*ane_jobs[j].graph, (uint32_t)(j % AneMoeCtx::SLOTS), pw, aw, sv)) return 0;
                                cur_v = sv;
                            }
                            return cur_v;
                        };
                        // Ping-pong prologue: pack wave 0 -> bank 0 and wave 1 -> bank 1 immediately so ANE
                        // streams continuously across waves with zero GPU-pack idle gaps!
                        size_t jn0 = std::min<size_t>(AneMoeCtx::WAVE, ane_jobs.size());
                        pack_wave(0u, 0u, jn0);
                        if (E.e) { [E.e endEncoding]; E.e = nil; }
                        uint64_t pv0 = ++am->pack_val;
                        [cb encodeSignalEvent:am->ev_pack value:pv0];
                        [cb commit]; inflight_cbs.push_back(cb); note('p');
                        wave_sig[0] = launch_ane(0u, jn0, pv0, 0u);
                        cb = new_cb(m); E.cb = cb; E.e = [cb computeCommandEncoder];
                        if (nwaves > 1u) {
                            size_t jn1 = std::min<size_t>(AneMoeCtx::WAVE, ane_jobs.size() - AneMoeCtx::WAVE);
                            pack_wave(1u, AneMoeCtx::WAVE, jn1);
                            if (E.e) { [E.e endEncoding]; E.e = nil; }
                            uint64_t pv1 = ++am->pack_val;
                            [cb encodeSignalEvent:am->ev_pack value:pv1];
                            [cb commit]; inflight_cbs.push_back(cb); note('p');
                            wave_sig[1] = launch_ane(1u, jn1, pv1, wave_sig[0]);
                            cb = new_cb(m); E.cb = cb; E.e = [cb computeCommandEncoder];
                        }
                        for (size_t w = 0; w < nwaves; w++) {
                            const uint32_t bank = (uint32_t)(w & 1u);
                            // Run GPU's own MoE tiles concurrently while ANE executes wave w (+ w+1)!
                            uint32_t g0 = (uint32_t)((w * g_total) / nwaves);
                            uint32_t g1 = (uint32_t)(((w + 1u) * g_total) / nwaves);
                            if (g1 > g0) {
                                encode_gpu_slice(g0, g1);
                                if (E.e) { [E.e endEncoding]; E.e = nil; }
                                [cb commit]; inflight_cbs.push_back(cb); note('g');
                                cb = new_cb(m); E.cb = cb;
                            } else if (E.e) {
                                [E.e endEncoding]; E.e = nil;
                            }
                            if (wave_sig[w] > 0) [cb encodeWaitForEvent:am->ev value:wave_sig[w]];
                            E.e = [cb computeCommandEncoder];
                            size_t cj0 = w * AneMoeCtx::WAVE;
                            size_t cjn = std::min<size_t>(AneMoeCtx::WAVE, ane_jobs.size() - cj0);
                            scatter_wave(bank, cj0, cjn);
                            if (w + 2u < nwaves) {
                                size_t nj0 = (w + 2u) * AneMoeCtx::WAVE;
                                size_t njn = std::min<size_t>(AneMoeCtx::WAVE, ane_jobs.size() - nj0);
                                pack_wave(bank, nj0, njn);
                                if (E.e) { [E.e endEncoding]; E.e = nil; }
                                uint64_t npv = ++am->pack_val;
                                [cb encodeSignalEvent:am->ev_pack value:npv];
                                [cb commit]; inflight_cbs.push_back(cb); note('p');
                                wave_sig[w + 2u] = launch_ane(w + 2u, njn, npv, wave_sig[w + 1u]);
                                cb = new_cb(m); E.cb = cb; E.e = [cb computeCommandEncoder];
                            }
                        }
                        visits_in_cb = 0; kicked_run = false;
                    }
                } else {
                if (has_gu_lora)
                    E.lora_moe_gu(s->lora, s->lora_scale, i, s->p_y, ffn_off, S4, s->p_lora_mid, s->p_lora_gu, 0, nil, l.router_bias, s->p_ids, 0, true, L);
                if (l.gate_up.t->type == GGUF_TYPE_TQ1_5) {
                    uint32_t st_y = S4;
                    E.use(@"fwht128_rows");
                    E.b(s->p_y, 0, ffn_off); E.p(st_y, 1);
                    E.tgs2(18, L, 32);
                }
                PmoeParams gp{FF, S4, l.gate_up.row_bytes(),
                              streamed ? m->cache_stride_for(i) : (rp_gu_pf ? l.rp_exp_stride : l.gate_up.row_bytes() * l.gate_up.rows()),
                              B, (streamed ? 1u : 0u) | (has_gu_lora ? 2u : 0u)};
                E.use(k_gate_up_pf(m, l.gate_up.t->type, rp_gu_pf));
                if (streamed) E.buf(m->cache_buf_for(i), 0, 0);
                else if (rp_gu_pf) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.gate_up.rp_off, 0);
                else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.gate_up.res_off, 0);
                else E.w(l.gate_up, 0);
                E.b(s->p_y, 1, ffn_off); E.b(s->p_act, 2); E.p(gp, 3); E.b(s->p_counts, 4); E.b(s->p_lists, 5); E.b(s->p_tiles, 6);
                if (streamed) E.bytes(slot_map, sizeof slot_map, 7); else E.p(dummy_slot, 7);
                E.b(has_gu_lora ? s->p_lora_gu : s->p_act, 8);
                E.tgs_indirect(s->p_args, 0, 128);
                if (l.down.t->type == GGUF_TYPE_TQ1_5) {
                    uint32_t st_a = FF;
                    E.use(@"fwht128_rows");
                    E.b(s->p_act, 0); E.p(st_a, 1);
                    E.tgs2(9, 8u * L, 32);
                }
                PmoeParams dp{FF, FF, l.down.row_bytes(),
                              streamed ? m->cache_stride_for(i) : (rp_dn_pf ? l.rp_exp_stride : l.down.row_bytes() * l.down.rows()),
                              B, streamed ? 1u : 0u};
                E.use(k_down_pf(m, l.down.t->type, rp_dn_pf));
                if (streamed) E.buf(m->cache_buf_for(i), (NSUInteger)m->dn_off, 0);
                else if (rp_dn_pf) E.buf(m->streaming ? m->pinned_moe_buf : m->repack_buf, (NSUInteger)l.down.rp_off, 0);
                else if (m->streaming) E.buf(m->pinned_moe_buf, (NSUInteger)l.down.res_off, 0);
                else E.w(l.down, 0);
                E.b(s->p_act, 1); E.b(s->p_z, 2); E.p(dp, 3); E.b(s->p_counts, 4); E.b(s->p_lists, 5); E.b(s->p_tiles, 6);
                if (streamed) E.bytes(slot_map, sizeof slot_map, 7); else E.p(dummy_slot, 7);
                E.tgs_indirect(s->p_args, 12, 128);
                if (has_dn_lora)
                    E.lora_moe_dn_b(s->lora, s->lora_scale, i, s->p_act, 0, s->p_lora_mid, s->p_z, 0, s->p_ids, 0, l.router_bias, L);
                }
                if (streamed && async_pf) {
                    if (E.e) { [E.e endEncoding]; E.e = nil; }
                    if (last_group) [cb encodeSignalEvent:m->gpu_ev value:async_sig_val];
                    [cb commit];
                    inflight_cbs.push_back(cb);
                    const uint32_t pb = m->pool_base[m->dual_cache ? m->layer_pool[i] : 0u];
                    for (uint32_t e = 0; e < 128; e++) m->cache[pb + slot_map[e]].gpu_done = async_sig_val;
                    cb = new_cb(m);
                    E.cb = cb;
                    if (!E.prof) E.e = [cb computeCommandEncoder];
                    visits_in_cb = 0;
                    kicked_run = false;
                    if (first_group) {   // the next layer loads while the other groups run
                        if (m->ssd_pool && ssd_wait_after > 0) m->ssd_pool->wait_val(ssd_wait_after);
                        enqueue_pf(cur_pin_gen);
                    }
                }
                E.use(@"pf_moe_sum");
                E.b(s->p_z, 0); E.b(s->p_wts, 1); E.b(s->p_m, 2); E.p(L, 3);
                grid2((H + 255) / 256, L, 256);
            }
            conv_post(s->p_m, cs, s_f, l.ffn_post_conv, s->p_resid, s->p_hb[nh], false);
            conv_save(s->p_m, 0, H, H, cs, s_f);
            id<MTLBuffer> dfeat = s->tap_out ? s->tap_out : ((s->dr && C > (uint32_t)PB) ? s->p_dfeat : s->d_feat);
            if ((s->dr || s->tap_out) && (vi == DTAP0 || vi == DTAP1 || vi == DTAP2)) dspark_tap(E, s, s->p_hb[nh], H, vi == DTAP0 ? 0 : vi == DTAP1 ? 1 : 2, L, (size_t)g0 * H, dfeat, g0);
            }
            cur = nh;
            visits_in_cb++;
            const int max_vis = (!m->has_neural_accel && L >= 512) ? 6 : (L >= 1024 ? 8 : 0);
            if (!E.prof && vi + 4 < m->schedule.size() && m->L[m->schedule[vi + 1].layer].pinned &&
                ((split_k > 0 && !kicked_run && visits_in_cb >= split_k) || (max_vis > 0 && visits_in_cb >= max_vis)))
                kick_cb();
        }

        after_visits:
        for (g0 = 0;; g0 += L) {
            L = group_len(g0); pos = pos0 + g0;
            const bool last = g0 + L >= C, features = s->dr || s->tap_out;   // earlier groups' output is only for the drafter
            if (last || features) mixb(blocks, s->p_hb[cur], &m->out_res_query, 1, s->p_y, false, -1, {&m->out_norm}, RI_OUT);
            if (last) break;
            if (features) dspark_tap(E, s, s->p_y, S4, 3, L, 0, s->tap_out ? s->tap_out : s->p_dfeat, g0);
        }
        }
        after_prefill_backbone:
        const bool pf_stream_sl = m->stream_lm_head && !all_logits && need_last_logits && s->greedy_only && m->lm_q2_buf != nil;
        if (all_logits) {
            if (!m->stream_lm_head) {
                if (m->lm_head.t->type == GGUF_TYPE_Q6_K) {
                    PsegParams pr{};
                    pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                    pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                    pr.ntok = L; pr.yts = INK_VOCAB; pr.ep = 1; pr.xts[0] = S4;
                    E.use(pf_gemm(m, @"pf_q6_K"));
                    E.buf(m->lm_buf(), 0, 0); E.b(s->p_y, 1); E.b(s->p_y, 2); E.b(s->p_y, 3); E.b(s->p_logits, 4); E.p(pr, 5);
                    grid2(((uint32_t)m->lm_head.rows() + 63) / 64, ttiles, 128);
                } else {
                    const In xo[3] = {{s->p_y, 0, S4}, {nil, 0, 0}, {nil, 0, 0}};
                    gemm({{&m->lm_head, {0, 0}}}, xo, s->p_logits, INK_VOCAB, 1);
                }
            }
        } else if (need_last_logits) {
            if (pf_stream_sl) {
                E.lm_head_shortlist_decode(s->p_y, (size_t)(L - 1) * S4, s->logits, s->lm_part, s->lm_cand_buf, s->argmax_tok, s->lm_x_shared);
            } else if (!m->stream_lm_head) {
                uint32_t nparts = E.lm_head_decode(s->p_y, (size_t)(L - 1) * S4, s->logits, s->lm_part, s->greedy_only ? 4u : 1u);
                E.use(@"lm_argmax");
                E.b(s->lm_part, 0); E.b(s->argmax_tok, 1); E.p(nparts, 2);
                E.tgs(1, 1024);
            }
        }
        if (s->dr || s->tap_out) {
            id<MTLBuffer> dfeat = s->tap_out ? s->tap_out : ((C > (uint32_t)PB) ? s->p_dfeat : s->d_feat);
            dspark_tap(E, s, s->p_y, S4, 3, L, 0, dfeat, g0);
            if (s->dr) dspark_inject(E, s, C, pos0, nullptr, dfeat);
        }
        if (!flush_cb(UINT64_MAX)) return -1;
        if (any_ane && ane_failed()) return PF_ANE_FAILED;
        if (m->keep_hot) {
            if (need_last_logits) {
                update_reply_value(m);
                order_cache_for_reply(m);
                // Servers are usually stopped by a signal, so don't leave this to ink_model_close.
                if (m->profile_decode_ops - m->profile_saved_ops >= PROFILE_SAVE_EVERY) save_expert_profile(m);
            }
            uint32_t *now = (uint32_t *)m->heat_buf.contents;
            const float decay = exp2f(-(float)C / 2048.f);
            for (size_t k = 0; k < m->heat.size(); k++) { m->heat[k] = (m->heat[k] + (float)now[k]) * decay; now[k] = 0; }
        }
        if (m->stream_lm_head) {
            if (all_logits) {
                if (!run_streamed_lm_head_full_prefill(s, s->p_y, S4, L, s->p_logits, &gpu_total, err, errlen)) return -1;
            } else if (need_last_logits) {
                if (pf_stream_sl) {
                    if (!finish_streamed_lm_argmax(s, 1u)) { snprintf(err, errlen, "pread failed in streamed lm_head prefill"); return -1; }
                } else {
                    if (!run_streamed_lm_head_full_decode(s, s->p_y, (size_t)(L - 1) * S4, s->logits, s->greedy_only ? 4u : 1u, &gpu_total, err, errlen)) return -1;
                }
            }
        }
        if (log_moe && hybrid_rows) {
            fprintf(stderr, "ink: hybrid MoE assignments %llu/%llu on ANE (batches 64/128/256: %llu/%llu/%llu), %llu Metal tiles\n",
                    ane_rows, hybrid_rows, ane_batches[0], ane_batches[1], ane_batches[2], gpu_tiles);
        }
        if (trace && !spans.empty()) {
            std::map<char, std::array<double, 3>> by;   // busy, idle before, count
            double end = spans[0].t0;
            for (const TraceSpan &sp : spans) {
                auto &v = by[sp.tag];
                v[1] += std::max(0.0, sp.t0 - end);
                v[0] += std::max(0.0, sp.t1 - std::max(sp.t0, end));
                v[2] += 1;
                end = std::max(end, sp.t1);
            }
            fprintf(stderr, "ink: prefill trace, %u tokens, %.0f ms, %.0f MB read, CPU waiting %.0f ms; stage busy/idle-before ms (count):",
                    C, 1e3 * (end - spans[0].t0), (m->stat_io_bytes - trace_io) / 1e6, 1e3 * trace_cpu);
            for (auto &kv : by) fprintf(stderr, " %c %.0f/%.0f (%.0f)", kv.first, 1e3 * kv.second[0], 1e3 * kv.second[1], kv.second[2]);
            fprintf(stderr, "\n");
        }
        s->gpu_seconds = gpu_total;
        if (all_logits) memcpy(all_logits, s->p_logits.contents, (size_t)n * INK_VOCAB * sizeof(float));
        s->pos += n;
        s->tok_hist.insert(s->tok_hist.end(), tokens, tokens + n);
        s->last_L = 0;
    }
    return 0;
}

int ink_extract_taps(ink_session *s, const int32_t *tokens, int n,
                     uint16_t *out_taps_f16, int32_t *out_argmax, char *err, size_t errlen) {
    if (!s || !tokens || n < 1 || !out_taps_f16) {
        snprintf(err, errlen, "invalid ink_extract_taps arguments");
        return -1;
    }
    @autoreleasepool {
        ink_session_reset(s);
        ink_drafter *saved_dr = s->dr;
        s->dr = nullptr; // do not waste GPU work injecting into a drafter during tap extraction
        s->tap_out = buf(s->m, (size_t)n * 4u * H);
        if (!s->tap_out) {
            s->dr = saved_dr;
            snprintf(err, errlen, "cannot allocate tap_out buffer (%d tokens)", n);
            return -1;
        }
        std::vector<float> logits;
        if (out_argmax) logits.resize((size_t)n * INK_VOCAB);
        int rc = ink_prefill(s, tokens, n, out_argmax ? logits.data() : nullptr, err, errlen);
        if (rc == 0) {
            const float *src = (const float *)s->tap_out.contents;
            const size_t total = (size_t)n * 4u * H;
            for (size_t i = 0; i < total; i++) {
                _Float16 h = (_Float16)src[i];
                uint16_t bits;
                memcpy(&bits, &h, 2);
                out_taps_f16[i] = bits;
            }
            if (out_argmax) {
                for (int t = 0; t < n; t++) {
                    const float *row = logits.data() + (size_t)t * INK_VOCAB;
                    float best = -INFINITY;
                    int32_t bi = 0;
                    for (int32_t v = 0; v < VOCAB_REAL; v++) {
                        if (row[v] > best) { best = row[v]; bi = v; }
                    }
                    out_argmax[t] = bi;
                }
            }
        }
        s->tap_out = nil;
        s->dr = saved_dr;
        return rc;
    }
}

int ink_prefill(ink_session *s, const int32_t *tokens, int n, float *all_logits, char *err, size_t errlen) {
    if (n < 1) { snprintf(err, errlen, "empty prefill"); return -1; }
    if (s->pos + n > s->max_ctx) { snprintf(err, errlen, "context full (%d)", s->max_ctx); return -1; }
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= VOCAB_REAL) { snprintf(err, errlen, "token %d out of range", tokens[i]); return -1; }
    if (!ensure_kv_cap(s, (uint32_t)(s->pos + n), 1u, err, errlen)) return -1;
    // Validation passes default to 64 tokens (INK_PREFILL_CHUNK overrides, up to PB).
    // Prompt prefill uses wider chunks on resident mode (amortizing MoE/dense weight reads 2-4x) while
    // sub-slicing attention at PB=512 so RING=1536 and p_rel/p_qh stay bounded. INK_PF_CHUNK overrides.
    static const int vchunk = getenv("INK_PREFILL_CHUNK") ? std::max(1, std::min(PB, atoi(getenv("INK_PREFILL_CHUNK")))) : 64;
    static const int env_pf_chunk = getenv("INK_PF_CHUNK") ? std::max(64, std::min(4096, atoi(getenv("INK_PF_CHUNK")))) : 0;
    int pf_chunk = PB;
    bool pair_passes = false;
    static const int wide = getenv("INK_PF_WIDE") ? std::max(1, std::min(atoi(getenv("INK_PF_WIDE")), (int)PF_WIDE_MAX) / (int)ANE_WIDE) * (int)ANE_WIDE : 2 * (int)ANE_WIDE;
    if (!all_logits) {
        if (env_pf_chunk > 0) pf_chunk = env_pf_chunk;
        else if (!s->m->streaming || neo_tq15_model(s->m)) {
            const uint64_t ws = s->m->dev.recommendedMaxWorkingSetSize;
            const int pfm = pf_mode(s->m);
            pf_chunk = (ws >= (20ULL << 30) && pfm != 1) ? 2048 : ws >= (10ULL << 30) ? 1024 : PB;
            const char *ane_st = getenv("INK_ANE_STATIC");
            const char *ane = getenv("INK_ANE");
            const bool auto_st_dense = (ane_st == nullptr && neo_tq15_model(s->m) &&
                                        (!ane || !strcmp(ane, "all") || !strcmp(ane, "w8a16") || !strcmp(ane, "1")));
            const bool st_dense = auto_st_dense || (ane_st && (!strcmp(ane_st, "1") || !strcmp(ane_st, "all") || !strcmp(ane_st, "dense")));
            const bool st_moe = ane_st && (!strcmp(ane_st, "1") || !strcmp(ane_st, "all") || !strcmp(ane_st, "moe"));
            if (st_dense || st_moe) {
                if (pf_chunk > (int)ANE_WIDE) pf_chunk = (int)ANE_WIDE;
                if (n >= (s->m->streaming ? streamed_ane_min() : (int)ANE_WIDE) && pf_chunk == PB && neo_tq15_model(s->m) && !getenv("INK_PROFILE")) {
                    const uint32_t sn_env = getenv("INK_ANE_SMOE_N") ? (uint32_t)atoi(getenv("INK_ANE_SMOE_N")) : 0u;
                    const uint32_t smoe_n = !sn_env ? 128u : (sn_env >= 256u ? 256u : (sn_env >= 128u ? 128u : 64u));
                    const bool want_dyn_moe = !st_moe && (!ane || !strcmp(ane, "all")) && !getenv("INK_ANE_MOE") && !getenv("INK_ANE_MOE_N");
                    bool ok_d = !st_dense || ensure_ane_static_dense(s, ANE_WIDE);
                    bool ok_m = st_moe ? ensure_ane_static_moe(s, smoe_n)
                                       : (!want_dyn_moe || ensure_ane_moe(s, 256u));
                    if (ok_d && ok_m) {
                        pair_passes = true;
                        pf_chunk = s->m->streaming ? (wide > (int)ANE_WIDE ? std::min(wide, n) : (int)ANE_WIDE) : (int)ANE_WIDE;
                    }
                }
            } else {
                // Pair only complete passes. Keep the prior path for overrides,
                // profiling, and machines where either wide graph cannot load.
                if (n >= (int)ANE_WIDE && pf_chunk == PB && neo_tq15_model(s->m) &&
                    (!ane || !strcmp(ane, "all")) && !getenv("INK_PROFILE") &&
                    !getenv("INK_ANE_MIN_L") && !getenv("INK_ANE_MOE") && !getenv("INK_ANE_MOE_N") &&
                    ensure_ane_dense(s, ANE_WIDE, true) && ensure_ane_moe(s, 256u)) {
                    pair_passes = true;
                    pf_chunk = ANE_WIDE;
                }
            }
        }
    }
    const int chunk = all_logits ? vchunk : pf_chunk;
    ensure_prefill_scratch(s, (size_t)std::min(n, chunk));
    if (all_logits && !s->p_logits) s->p_logits = buf(s->m, (size_t)vchunk * INK_VOCAB);
    double gpu = 0;
    bool replayed = false;
    for (int i = 0; i < n;) {
        int len = std::min(chunk, n - i);
        if (pair_passes && len < (s->m->streaming ? streamed_ane_min() : (int)ANE_WIDE)) len = std::min(PB, len);
        bool is_last = (i + len >= n);
        s->ane_skip = replayed || s->ane_failures >= 3;
        int rc = prefill_pass(s, tokens + i, len, all_logits ? all_logits + (size_t)i * INK_VOCAB : nullptr, err, errlen, is_last);
        if (rc == PF_ANE_FAILED) {
            // The pass has already overwritten the convolution state and sliding keys it started from, so replay
            // the whole session on the GPU, then this pass.
            s->ane_failures++;
            const std::vector<int32_t> hist = s->tok_hist;
            if (s->tap_out || hist.size() != (size_t)s->pos) {
                snprintf(err, errlen, "an ANE request failed during prefill");
                rc = -1;
            } else {
                fprintf(stderr, "ink: an ANE request failed; replaying %zu prefill tokens on the GPU\n", hist.size() + (size_t)len);
                ink_session_reset(s);
                s->ane_skip = replayed = true;
                rc = 0;
                for (size_t k = 0; k < hist.size() && !rc; k += (size_t)s->p_cap)
                    rc = prefill_pass(s, hist.data() + k, (int)std::min<size_t>(s->p_cap, hist.size() - k), nullptr, err, errlen, false);
                if (!rc) rc = prefill_pass(s, tokens + i, len, all_logits ? all_logits + (size_t)i * INK_VOCAB : nullptr, err, errlen, is_last);
            }
        }
        s->ane_skip = false;
        if (rc) {
            release_prefill_scratch(s);
            return -1;
        }
        gpu += s->gpu_seconds;
        i += len;
    }
    release_prefill_scratch(s);
    s->gpu_seconds = gpu;
    return 0;
}

// ------------------------------------------------------------------ DSpark drafter

static std::vector<T *> collect_drafter_backbone_mats(ink_drafter *d) {
    std::vector<T *> mats;
    if (d->is_dflash2) {
        mats.push_back(&d->d2_fc);
        mats.push_back(&d->d2_sel_hid);
        for (uint32_t i = 0; i < d->d2_n_layers; i++) {
            D2Layer &l = d->L2[i];
            mats.push_back(&l.attn_conv_proj); mats.push_back(&l.q); mats.push_back(&l.k); mats.push_back(&l.v);
            mats.push_back(&l.out); mats.push_back(&l.ffn_conv_proj);
            mats.push_back(&l.gate); mats.push_back(&l.up); mats.push_back(&l.down);
        }
    } else {
        for (int i = 0; i < 3; i++) {
            DLayer &l = d->L[i];
            mats.push_back(&l.q); mats.push_back(&l.k); mats.push_back(&l.v); mats.push_back(&l.out);
            mats.push_back(&l.k_ctx); mats.push_back(&l.v_ctx);
            mats.push_back(&l.gate); mats.push_back(&l.up); mats.push_back(&l.down);
        }
    }
    return mats;
}

static void init_drafter_repack(ink_drafter *d, const char *path) {
    const char *dd = getenv("INK_DRAFT_DENSE");
    if (dd && !strcmp(dd, "off")) return;
    if (![d->m->lib newFunctionWithName:@"d_rp_reg8_q4"]) return; // requires Metal 4 MPP
    std::vector<T *> mats = collect_drafter_backbone_mats(d);
    // 1) If INK_DRAFT_DENSE is not explicitly overriding, try zero-copy mmap of <path>.inkx (INKD0001).
    if (!dd) {
        std::string sc_path = std::string(path) + ".inkx";
        int sfd = open(sc_path.c_str(), O_RDONLY);
        if (sfd >= 0) {
            struct stat st{};
            InkdHeader hdr{};
            if (fstat(sfd, &st) == 0 && (uint64_t)st.st_size > INKX_ALIGN &&
                pread_all(sfd, &hdr, sizeof hdr, 0) &&
                memcmp(hdr.magic, "INKD0001", 8) == 0 &&
                hdr.gguf_size == d->f.size &&
                hdr.kind == (d->is_dflash2 ? 2u : 1u) &&
                hdr.tile32 == 1u &&
                hdr.dense_fmt <= 2u &&
                hdr.n_mats == mats.size()) {
                bool bounds_ok = true;
                for (size_t i = 0; i < mats.size(); i++) {
                    if (hdr.mat_off[i] + hdr.mat_bytes[i] > (uint64_t)st.st_size) { bounds_ok = false; break; }
                }
                if (bounds_ok) {
                    size_t page = (size_t)getpagesize();
                    size_t mlen = ((size_t)st.st_size + page - 1) / page * page;
                    void *base = mmap(nullptr, mlen, PROT_READ, MAP_PRIVATE, sfd, 0);
                    if (base != MAP_FAILED) {
                        id<MTLBuffer> mb = [d->m->dev newBufferWithBytesNoCopy:base length:mlen
                                                                      options:MTLResourceStorageModeShared deallocator:nil];
                        if (mb) {
                            d->rp_mmap = base;
                            d->rp_mmap_len = mlen;
                            d->rp_buf = mb;
                            d->rp_fmt = hdr.dense_fmt;
                            d->rp_tile32 = true;
                            for (size_t i = 0; i < mats.size(); i++) mats[i]->rp_off = hdr.mat_off[i];
                            close(sfd);
                            return;
                        }
                        munmap(base, mlen);
                    }
                }
            }
            close(sfd);
        }
        return;
    }
    // 2) On-the-fly in-memory repack via INK_DRAFT_DENSE=q8|q6|q4.
    uint32_t dense_fmt = !strcmp(dd, "q4") || !strcmp(dd, "4") ? 2u : (!strcmp(dd, "q6") || !strcmp(dd, "6") ? 1u : 0u);
    const bool tile32 = !(getenv("INK_RP_MVS") != nullptr);
    for (T *t : mats) {
        if ((t->t->type != GGUF_TYPE_Q8_0 && t->t->type != GGUF_TYPE_Q6_K) || (tile32 && (t->rows() % 32u != 0u))) return;
    }
    const uint64_t tb = dense_tile_bytes(dense_fmt);
    uint64_t total = 0;
    for (T *t : mats) {
        t->rp_off = total;
        total += (t->rows() / 4u) * (t->cols() / 256u) * tb;
    }
    d->rp_buf = [d->m->dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!d->rp_buf) { for (T *t : mats) t->rp_off = UINT64_MAX; return; }
    uint8_t *dst_base = (uint8_t *)d->rp_buf.contents;
    const uint8_t *src_base = d->f.base;
    dispatch_apply(mats.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
        const T *t = mats[idx];
        const uint8_t *src = src_base + t->file_off();
        uint8_t *dst = dst_base + t->rp_off;
        repack_dense_any(t->t->type, src, dst, t->rows(), t->cols(), dense_fmt, tile32);
    });
    d->rp_fmt = dense_fmt;
    d->rp_tile32 = tile32;
}

ink_drafter *ink_drafter_open(ink_model *m, const char *path, char *err, size_t errlen) {
    @autoreleasepool {
        ink_drafter *d = new ink_drafter();
        d->m = m;
        if (gguf_open(&d->f, path, err, errlen) != 0) { delete d; return nullptr; }
        auto fail = [&]() { gguf_close(&d->f); delete d; return (ink_drafter *)nullptr; };
        const gguf_kv *arch = gguf_find_kv(&d->f, "general.architecture");
        if (!arch || arch->type != 8 || arch->str_len != 6 || memcmp(arch->str, "dflash", 6)) {
            snprintf(err, errlen, "%s: not a DSpark (dflash) GGUF", path);
            return fail();
        }
        const gguf_kv *bc = gguf_find_kv(&d->f, "dflash.block_count"), *bs = gguf_find_kv(&d->f, "dflash.block_size");
        const bool is_d2 = gguf_find(&d->f, "selector_hidden.weight") != nullptr;
        auto want = [&](T &dst, const char *name, uint32_t type, uint64_t ne0, uint64_t ne1) {
            const gguf_tensor *t = gguf_find(&d->f, name);
            if (!t) { snprintf(err, errlen, "Drafter: missing tensor %s", name); return false; }
            if (t->type != type || t->ne[0] != ne0 || (ne1 && t->ne[1] != ne1)) {
                snprintf(err, errlen, "Drafter: %s has unexpected type or shape", name);
                return false;
            }
            dst.t = t;
            dst.res_off = t->offset;
            return true;
        };
        const uint32_t Q8 = GGUF_TYPE_Q8_0, F32 = GGUF_TYPE_F32, BF = GGUF_TYPE_BF16;
        if (is_d2) {
            if (!validate_dflash2_taps(&d->f, err, errlen)) return fail();
            d->is_dflash2 = true;
            if (!bc || bc->v.u < 1 || bc->v.u > 5 || !bs || bs->v.u != DBLOCK) {
                snprintf(err, errlen, "unexpected DFlash 2 shape (expected 1..5 layers, block_size 8)");
                return fail();
            }
            d->d2_n_layers = (uint32_t)bc->v.u;
            if (const gguf_kv *mk = gguf_find_kv(&d->f, "tokenizer.ggml.mask_token_id")) d->d2_mask_tok = (uint32_t)mk->v.u;
            if (const gguf_kv *rt = gguf_find_kv(&d->f, "dflash.rope.freq_base")) d->d2_rope_theta = rt->v.f;
            if (const gguf_kv *sc = gguf_find_kv(&d->f, "dflash.final_logit_softcapping")) d->d2_softcap = sc->v.f;
            if (const gguf_kv *sp = gguf_find_kv(&d->f, "dflash.selector_softcap_after_correction")) d->d2_softcap_post = sp->v.u != 0;
            auto want_q = [&](T &dst, const char *name, uint64_t ne0, uint64_t ne1) {
                const gguf_tensor *t = gguf_find(&d->f, name);
                if (!t) { snprintf(err, errlen, "Drafter: missing tensor %s", name); return false; }
                bool ok_t = (t->type == GGUF_TYPE_Q8_0 || t->type == GGUF_TYPE_Q4_K || t->type == GGUF_TYPE_Q6_K);
                if (!ok_t || t->ne[0] != ne0 || (ne1 && t->ne[1] != ne1)) {
                    snprintf(err, errlen, "Drafter: %s has unexpected type or shape", name);
                    return false;
                }
                dst.t = t;
                dst.res_off = t->offset;
                return true;
            };
            bool ok = want(d->tok_norm, "token_embd_norm.weight", F32, H, 0) &&
                      want(d->out_norm, "output_norm.weight", F32, H, 0) &&
                      want_q(d->d2_fc, "fc.weight", 4 * H, H) &&
                      want(d->d2_enc_norm, "enc.output_norm.weight", F32, H, 0) &&
                      want_q(d->d2_sel_hid, "selector_hidden.weight", H, 256) &&
                      want_q(d->d2_sel_prev, "selector_predecessor.weight", 256, VOCAB_REAL) &&
                      want_q(d->d2_sel_next, "selector_successor.weight", 256, VOCAB_REAL);
            if (ok) {
                if (d->d2_sel_prev.t->type != d->d2_sel_next.t->type) {
                    snprintf(err, errlen, "DFlash 2 selector predecessor/successor types must match");
                    return fail();
                }
                uint32_t st = d->d2_sel_prev.t->type;
                d->d2_sel_type = (st == GGUF_TYPE_Q4_K) ? 1u : (st == GGUF_TYPE_Q6_K) ? 2u : 0u;
            }
            char n[96];
            for (uint32_t i = 0; i < d->d2_n_layers && ok; i++) {
                D2Layer &l = d->L2[i];
                auto W = [&](T &dst, const char *nm, uint32_t type, uint64_t ne0, uint64_t ne1) {
                    snprintf(n, sizeof n, "blk.%d.%s.weight", i, nm);
                    return want(dst, n, type, ne0, ne1);
                };
                auto Wq = [&](T &dst, const char *nm, uint64_t ne0, uint64_t ne1) {
                    snprintf(n, sizeof n, "blk.%d.%s.weight", i, nm);
                    return want_q(dst, n, ne0, ne1);
                };
                auto Wnb = [&](T &dst, const char *nm, uint32_t type, uint64_t ne0, uint64_t ne1) {
                    snprintf(n, sizeof n, "blk.%d.%s", i, nm);
                    return want(dst, n, type, ne0, ne1);
                };
                ok = W(l.attn_norm, "attn_norm", F32, H, 0) &&
                     Wnb(l.attn_conv_base, "attn_conv_base", F32, H, 2) &&
                     Wq(l.attn_conv_proj, "attn_conv_proj", H, 576) &&
                     Wq(l.q, "attn_q", H, 4096) &&
                     Wq(l.k, "attn_k", H, KV_DIM) &&
                     Wq(l.v, "attn_v", H, KV_DIM) &&
                     W(l.q_norm, "attn_q_norm", F32, HEAD_DIM, 0) &&
                     W(l.k_norm, "attn_k_norm", F32, HEAD_DIM, 0) &&
                     Wq(l.out, "attn_output", 4096, H) &&
                     W(l.ffn_norm, "ffn_norm", F32, H, 0) &&
                     Wnb(l.ffn_conv_base, "ffn_conv_base", F32, H, 2) &&
                     Wq(l.ffn_conv_proj, "ffn_conv_proj", H, 576) &&
                     Wq(l.gate, "ffn_gate", H, 6912) &&
                     Wq(l.up, "ffn_up", H, 6912) &&
                     Wq(l.down, "ffn_down", 6912, H);
            }
            if (!ok) return fail();
            size_t page = (size_t)getpagesize();
            size_t len = (d->f.size + page - 1) / page * page;
            d->w = [m->dev newBufferWithBytesNoCopy:(void *)d->f.base length:len options:MTLResourceStorageModeShared deallocator:nil];
            if (!d->w) { snprintf(err, errlen, "cannot wrap the DFlash 2 file as a Metal buffer"); return fail(); }
            init_drafter_repack(d, path);
            if ((!m->has_neural_accel || getenv("INK_ANE_D2")) && !getenv("INK_NO_ANE_D2") && !getenv("INK_DRAFT_DENSE")) {
                auto *ad = new AneDFlash2Ctx();
                if (ad->init(d)) d->ane_d2 = ad;
                else delete ad;
            }
            return d;
        }
        if (!bc || bc->v.u != 3 || !bs || bs->v.u != DBLOCK) { snprintf(err, errlen, "unexpected DSpark shape"); return fail(); }
        bool ok = want(d->tok_norm, "token_embd_norm.weight", F32, H, 0) && want(d->mask, "mask_embd.weight", BF, H, DBLOCK - 1) &&
                  want(d->out_norm, "output_norm.weight", F32, H, 0) && want(d->mix, "markov_ctx_mix.weight", F32, 4, 0) &&
                  want(d->mix_norm, "markov_ctx_norm.weight", F32, H, 0) && want(d->joint_w, "joint_proj.weight", BF, 5120, 768) &&
                  want(d->joint_b, "joint_proj.bias", F32, 768, 0) && want(d->w1, "markov_w1.weight", BF, 256, VOCAB_REAL) &&
                  want(d->w2, "markov_w2.weight", BF, 256, VOCAB_REAL) && want(d->w2_b, "markov_w2.bias", F32, VOCAB_REAL, 0);
        char n[96];
        for (int i = 0; i < 3 && ok; i++) {
            DLayer &l = d->L[i];
            auto W = [&](T &dst, const char *nm, uint32_t type, uint64_t ne0, uint64_t ne1) {
                snprintf(n, sizeof n, "blk.%d.%s.weight", i, nm);
                return want(dst, n, type, ne0, ne1);
            };
            ok = W(l.attn_norm, "attn_norm", F32, H, 0) && W(l.q, "attn_q", Q8, H, 3072) && W(l.k, "attn_k", Q8, H, KV_DIM) &&
                 W(l.v, "attn_v", Q8, H, KV_DIM) && W(l.out, "attn_output", Q8, 3072, H) && W(l.k_ctx, "attn_k_ctx", Q8, H, KV_DIM) &&
                 W(l.v_ctx, "attn_v_ctx", Q8, H, KV_DIM) && W(l.q_norm, "attn_q_norm", F32, HEAD_DIM, 0) &&
                 W(l.k_norm, "attn_k_norm", F32, HEAD_DIM, 0) && W(l.k_ctx_norm, "attn_k_ctx_norm", F32, HEAD_DIM, 0) &&
                 W(l.ctx_mix, "ctx_mix", F32, 4, 0) && W(l.ctx_norm, "ctx_norm", F32, H, 0) && W(l.ffn_norm, "ffn_norm", F32, H, 0) &&
                 W(l.gate, "ffn_gate", Q8, H, 9216) && W(l.up, "ffn_up", Q8, H, 9216) && W(l.down, "ffn_down", Q8, 9216, H);
        }
        if (!ok) return fail();
        size_t page = (size_t)getpagesize();
        size_t len = (d->f.size + page - 1) / page * page;
        d->w = [m->dev newBufferWithBytesNoCopy:(void *)d->f.base length:len options:MTLResourceStorageModeShared deallocator:nil];
        if (!d->w) { snprintf(err, errlen, "cannot wrap the DSpark file as a Metal buffer"); return fail(); }
        // Pack contiguous 768 x 512 BF16 [state | w1[prev]] slice of joint_proj (0.78 MB) for d_joint_step.
        {
            d->joint_small = [m->dev newBufferWithLength:768ull * 512 * 2 options:MTLResourceStorageModeShared];
            const uint16_t *src = (const uint16_t *)(d->f.base + d->joint_w.off());
            uint16_t *dst = (uint16_t *)d->joint_small.contents;
            for (size_t r = 0; r < 768; r++) memcpy(dst + r * 512, src + r * 5120, 512 * sizeof(uint16_t));
        }
        // Quantize markov_w2 (200058 x 256 BF16, 102 MB) -> 16B-aligned Q4_0 (28.8 MB) at load time
        // (or Q8_0 54 MB when INK_DSPARK_W2_Q8=1 for A/B).
        d->use_q8_w2 = getenv("INK_DSPARK_W2_Q8") != nullptr;
        {
            const size_t nrows = VOCAB_REAL, nblk = 256 / 32;
            const uint16_t *src = (const uint16_t *)(d->f.base + d->w2.off());
            if (d->use_q8_w2) {
                d->w2_q8 = [m->dev newBufferWithLength:nrows * nblk * 34 options:MTLResourceStorageModeShared];
                uint8_t *dst = (uint8_t *)d->w2_q8.contents;
                for (size_t r = 0; r < nrows; r++) {
                    const uint16_t *row = src + r * 256;
                    uint8_t *out = dst + r * (nblk * 34);
                    for (size_t b = 0; b < nblk; b++) {
                        float vals[32], amax = 0.f;
                        for (int j = 0; j < 32; j++) {
                            uint32_t bits = (uint32_t)row[b * 32 + j] << 16;
                            float fv; memcpy(&fv, &bits, 4);
                            vals[j] = fv;
                            float a = fabsf(fv);
                            if (a > amax) amax = a;
                        }
                        float scale = amax / 127.f;
                        float inv = scale > 0.f ? 127.f / amax : 0.f;
                        _Float16 dh = (_Float16)scale;
                        memcpy(out + b * 34, &dh, 2);
                        int8_t *qs = (int8_t *)(out + b * 34 + 2);
                        for (int j = 0; j < 32; j++) {
                            int q = (int)lrintf(vals[j] * inv);
                            qs[j] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
                        }
                    }
                }
            } else {
                struct w2_q4_row_h { _Float16 d[8]; uint32_t qs[32]; };
                static_assert(sizeof(w2_q4_row_h) == 144, "w2_q4_row must be 144 bytes");
                d->w2_q4 = [m->dev newBufferWithLength:nrows * sizeof(w2_q4_row_h) options:MTLResourceStorageModeShared];
                w2_q4_row_h *dst = (w2_q4_row_h *)d->w2_q4.contents;
                for (size_t r = 0; r < nrows; r++) {
                    const uint16_t *row = src + r * 256;
                    w2_q4_row_h &orow = dst[r];
                    for (size_t b = 0; b < nblk; b++) {
                        float vals[32], amax = 0.f;
                        for (int j = 0; j < 32; j++) {
                            uint32_t bits = (uint32_t)row[b * 32 + j] << 16;
                            float fv; memcpy(&fv, &bits, 4);
                            vals[j] = fv;
                            float a = fabsf(fv);
                            if (a > amax) amax = a;
                        }
                        float scale = amax / 7.f;
                        float inv = scale > 0.f ? 7.f / amax : 0.f;
                        orow.d[b] = (_Float16)scale;
                        for (int pt = 0; pt < 4; pt++) {
                            uint32_t pack = 0;
                            for (int j = 0; j < 8; j++) {
                                int q = (int)lrintf(vals[pt * 8 + j] * inv);
                                q = q < -7 ? -7 : q > 7 ? 7 : q;
                                pack |= (uint32_t)(q + 8) << (4 * j);
                            }
                            orow.qs[b * 4 + pt] = pack;
                        }
                    }
                }
            }
        }
        init_drafter_repack(d, path);
        return d;
    }
}

const char *ink_drafter_kind(const ink_drafter *d) {
    return !d ? "" : (d->is_dflash2 ? "dflash2" : "dspark");
}

void ink_drafter_close(ink_drafter *d) {
    if (!d) return;
    if (d->ane_d2) { delete d->ane_d2; d->ane_d2 = nullptr; }
    d->joint_small = nil;
    d->w2_q4 = nil;
    d->w2_q8 = nil;
    d->rp_buf = nil;
    if (d->rp_mmap) { munmap(d->rp_mmap, d->rp_mmap_len); d->rp_mmap = nullptr; d->rp_mmap_len = 0; }
    d->w = nil;
    gguf_close(&d->f);
    delete d;
}

int ink_session_set_drafter(ink_session *s, ink_drafter *d, char *err, size_t errlen) {
    if (s->pos != 0) { snprintf(err, errlen, "attach the drafter at position 0"); return -1; }
    if (d && d->m != s->m) { snprintf(err, errlen, "drafter opened for another model"); return -1; }
    s->dr = d;
    if (!d || s->d_feat) return 0;
    ink_model *m = s->m;
    s->d_feat = pbuf(m, (size_t)PB * 4 * H); s->d_ctx = pbuf(m, (size_t)PB * 4 * H); s->d_kvp = pbuf(m, (size_t)PB * 6144);
    s->d_frnn = pbuf(m, (size_t)DRING * H);
    s->d_h = pbuf(m, DBLOCK * H); s->d_a = pbuf(m, DBLOCK * H); s->d_qkv = pbuf(m, DBLOCK * 6144); s->d_q = pbuf(m, DBLOCK * 4096);
    s->d_o = pbuf(m, DBLOCK * 4096); s->d_y = pbuf(m, DBLOCK * H); s->d_gu = pbuf(m, DBLOCK * 18432); s->d_act = pbuf(m, DBLOCK * 9216);
    s->d_hid = m->stream_lm_head ? buf(m, DBLOCK * H) : pbuf(m, DBLOCK * H);
    s->d_base = pbuf(m, (size_t)DBLOCK * INK_VOCAB); s->d_jconst = pbuf(m, DBLOCK * 768);
    s->d_st = buf(m, 12 * 256); s->d_lat = pbuf(m, 2 * 256);
    s->d_lg = buf(m, (size_t)(DBLOCK - 1) * VOCAB_REAL); s->d_part = pbuf(m, 4 * DPARTS); s->d_tok = buf(m, DBLOCK);
    s->d_conf = buf(m, DBLOCK);
    s->d_tpart = pbuf(m, 2 * 12 * DPARTS); s->d_topk = pbuf(m, 2 * 8);
    s->d_tnodes = buf(m, 32 * 8); s->d_front = buf(m, 8);
    s->d_cand_meta = m->stream_lm_head ? buf(m, (size_t)DBLOCK * 8u) : pbuf(m, (size_t)DBLOCK * 8u);
    s->d_cand_raw  = m->stream_lm_head ? buf(m, (size_t)DBLOCK * 4096u) : pbuf(m, (size_t)DBLOCK * 4096u);
    s->d_cand_rows = m->stream_lm_head ? buf(m, (size_t)DBLOCK * 2048u) : pbuf(m, (size_t)DBLOCK * 2048u);
    s->d_cand_base = m->stream_lm_head ? buf(m, (size_t)DBLOCK * 2048u) : pbuf(m, (size_t)DBLOCK * 2048u);
    s->d_xh = pbuf(m, (size_t)3u * 8u * 9216u);
    s->d_xs = pbuf(m, (size_t)3u * 288u * 8u);
    if (d->is_dflash2) {
        s->d_d2_dyn    = pbuf(m, (size_t)DBLOCK * 576u);
        s->d_d2_live_K = pbuf(m, (size_t)DBLOCK * 1024u);
        s->d_d2_live_V = pbuf(m, (size_t)DBLOCK * 1024u);
        s->d_d2_gate   = pbuf(m, (size_t)DBLOCK * 256u);
        s->d_d2_cids   = pbuf(m, (size_t)DBLOCK * 16u);
        s->d_d2_cval   = pbuf(m, (size_t)DBLOCK * 16u);
    }
    if (!ensure_kv_cap(s, std::max<uint32_t>(s->kv_cap, 1u), DBLOCK, err, errlen)) return -1;
    refresh_res4(s);
    return 0;
}

namespace {
struct DSeg { const T *t; uint32_t in, out_off; };
struct DmixParams { uint64_t mix_off[4], norm_off[4]; uint32_t pos, ring, use_path, pad, path[16]; };
struct DkvcParams { uint64_t knorm_off[3]; uint32_t pos, ring, slots, kvts; };
struct DqkpParams { uint64_t qnorm_off, knorm_off; uint32_t n, layer, ring, slots; };
struct DattParams { uint32_t n, lo, layer, ring, slots, chunk, nchunks, pad; };
struct DjpreParams { uint64_t w_off, b_off; uint32_t n, fslot; };
struct DjntParams { uint64_t w1_off; uint32_t step, pad; };
struct Dw2Params { uint64_t b_off; uint32_t nrows, write_logits; };
struct DTreeNodeH { int32_t tok, parent; uint32_t depth, rank, st_slot; float conf, cum_q; uint32_t pad; };
struct DFrontH { uint32_t n_active, n_nodes, active_idx[4]; };
struct DjtreeParams { uint64_t w1_off; uint32_t step, out_st_base; };
struct Dw2tParams { uint64_t b_off; uint32_t nrows, dparts; };
struct DcandParams { uint64_t w_off, b_off; uint32_t cols, row_bytes; };
struct Dw2tcParams { uint32_t step_idx, dparts; };
struct Dw2cParams { uint32_t step_idx, write_logits; };
struct DtexpParams { uint32_t step, out_st_base, keep_k, b_next; };
struct D2GatherParams { uint32_t L, path[16]; };
struct D2KvcParams { uint64_t knorm_off[3]; uint32_t pos, ring, layer0, kvts; float theta; uint32_t pad; };
struct D2ConvParams { uint64_t base_off; uint32_t side, D; };
struct D2ConvNormParams { uint64_t base_off; uint64_t norm_off; uint32_t D, xh_row0; };
struct D2QkpParams { uint64_t qnorm_off, knorm_off; uint32_t pos; float theta; };
struct D2AttParams { uint32_t pos, lo_min, layer, ring, chunk, nchunks, D, pad; };
struct D2SelParams {
    uint64_t prev_off, succ_off;
    uint32_t n, softcap_post; float softcap;
    uint32_t stoch; float inv_t; uint32_t sel_type;
    uint64_t seed; uint32_t base_pos, salt;
};

struct F32ToF16Params { uint32_t cols, xts, L, write_xs; };

static int rp_tf_mode() {
    static const int mode = []() {
        const char *e = getenv("INK_RP_TF");
        if (!e) return 4; // default: TensorFold 4KB half-row factored-scale
        if (!strcmp(e, "0") || !strcmp(e, "off")) return 0; // Phase 20 baseline
        if (!strcmp(e, "8")) return 8;
        return 4;
    }();
    return mode;
}

// Direct factored-scale drafter matmul using pre-populated s->d_xh (half) and s->d_xs (per-32-group sums), L <= 8.
static void dmm_pre(Enc &E, const ink_session *s, std::initializer_list<DSeg> segs,
                    id<MTLBuffer> y, uint32_t yts, uint32_t L) {
    const ink_drafter *d = s->dr;
    PsegParams pr{};
    uint32_t row = 0, cols = 0;
    for (const DSeg &ds : segs) {
        pr.seg[pr.nseg++] = Seg{row, (uint32_t)ds.t->rows(), 0u, ds.out_off, ds.t->rp_off};
        row += ((uint32_t)ds.t->rows() + 31u) / 32u * 32u;
        cols = (uint32_t)ds.t->cols();
    }
    pr.ntok = L; pr.cols = cols; pr.yts = yts; pr.ep = 0;
    for (int k = 0; k < 3; k++) pr.xts[k] = cols;
    const int tfm = rp_tf_mode();
    static const bool force_sg = getenv("INK_RP_SG") != nullptr;
    const bool use_neo_q4 = !force_sg && !E.m->has_neural_accel && d->rp_fmt == 2 && E.m->pso[@"d_rp_neo_q4"] != nil;
    const bool use_sg = force_sg || !E.m->has_neural_accel;
    NSString *kn = use_neo_q4
        ? @"d_rp_neo_q4"
        : (use_sg
            ? (d->rp_fmt == 1 ? @"d_rp_sg_q6" : (d->rp_fmt == 2 ? @"d_rp_sg_q4" : @"d_rp_sg_q8"))
            : ((tfm == 8)
                ? (d->rp_fmt == 1 ? @"d_rp_tf8_q6" : (d->rp_fmt == 2 ? @"d_rp_tf8_q4" : @"d_rp_tf8_q8"))
                : (d->rp_fmt == 1 ? @"d_rp_tf4_q6" : (d->rp_fmt == 2 ? @"d_rp_tf4_q4" : @"d_rp_tf4_q8"))));
    E.use(kn);
    E.buf(d->rp_buf, 0, 0);
    for (int k = 0; k < 3; k++) {
        E.buf(s->d_xh, 0, 1 + k);
        E.buf(s->d_xs, 0, 6 + k);
    }
    E.b(y, 4); E.p(pr, 5);
    E.tgs2(row / 32u, 1u, use_sg ? 128u : 256u);
}

// Segmented matmul for DSpark / DFlash 2 over L tokens, supporting Q8_0, Q4_K, and Q6_K (including mixed segments).
void dmm(Enc &E, id<MTLBuffer> W, std::initializer_list<DSeg> segs, id<MTLBuffer> const x[3], const size_t xoff[3],
         const uint32_t xts[3], id<MTLBuffer> y, uint32_t yts, uint32_t L,
         id<MTLBuffer> rp = nil, uint32_t rp_fmt = 0, bool rp_tile32 = false,
         id<MTLBuffer> d_xh = nil, id<MTLBuffer> d_xs = nil) {
    if (rp && L <= (uint32_t)MAXB) {
        bool all_rp = true;
        for (const DSeg &d : segs) if (d.t->rp_off == UINT64_MAX) { all_rp = false; break; }
        if (all_rp) {
            if (rp_tile32 && d_xh) {
                const int tf_mode = rp_tf_mode();
                PsegParams pr{};
                uint32_t row = 0, cols = 0, in_mask = 0;
                for (const DSeg &d : segs) {
                    pr.seg[pr.nseg++] = Seg{row, (uint32_t)d.t->rows(), d.in, d.out_off, d.t->rp_off};
                    row += ((uint32_t)d.t->rows() + 31u) / 32u * 32u;
                    cols = (uint32_t)d.t->cols();
                    in_mask |= 1u << d.in;
                }
                uint32_t last_k = 0;
                for (uint32_t k = 0; k < 3; k++) if (in_mask & (1u << k)) last_k = k;
                if (tf_mode != 0 && d_xs) {
                    const uint32_t ng = cols >> 5;
                    static const bool force_sg = getenv("INK_RP_SG") != nullptr;
                    const bool use_neo_q4 = !force_sg && !E.m->has_neural_accel && rp_fmt == 2 && E.m->pso[@"d_rp_neo_q4"] != nil;
                    const bool use_sg = force_sg || !E.m->has_neural_accel;
                    NSString *kn = use_neo_q4
                        ? @"d_rp_neo_q4"
                        : (use_sg
                            ? (rp_fmt == 1 ? @"d_rp_sg_q6" : (rp_fmt == 2 ? @"d_rp_sg_q4" : @"d_rp_sg_q8"))
                            : ((tf_mode == 4)
                                ? (rp_fmt == 1 ? @"d_rp_tf4_q6" : (rp_fmt == 2 ? @"d_rp_tf4_q4" : @"d_rp_tf4_q8"))
                                : (rp_fmt == 1 ? @"d_rp_tf8_q6" : (rp_fmt == 2 ? @"d_rp_tf8_q4" : @"d_rp_tf8_q8"))));
                    for (uint32_t tok0 = 0; tok0 < L; tok0 += 8u) {
                        uint32_t chunk = std::min(8u, L - tok0);
                        for (uint32_t k = 0; k < 3; k++) {
                            if (!(in_mask & (1u << k))) continue;
                            F32ToF16Params fp{cols, xts[k], chunk, (!use_neo_q4 && rp_fmt == 2u) ? 1u : 0u};
                            E.use(@"d_f32_to_f16");
                            E.b(x[k], 0, xoff[k] + (size_t)tok0 * xts[k]);
                            E.buf(d_xh, (size_t)k * 8u * cols * 2u, 1);
                            E.buf(d_xs, (size_t)k * ng * 8u * 4u, 2);
                            E.p(fp, 3);
                            E.tgs2((cols + 255u) / 256u, chunk, 256u, k == last_k);
                        }
                        pr.ntok = chunk; pr.cols = cols; pr.yts = yts; pr.ep = 0;
                        for (int k = 0; k < 3; k++) pr.xts[k] = cols;
                        E.use(kn);
                        E.buf(rp, 0, 0);
                        for (uint32_t k = 0; k < 3; k++) {
                            E.buf(d_xh, (in_mask & (1u << k)) ? (size_t)k * 8u * cols * 2u : 0u, 1 + (int)k);
                            E.buf(d_xs, (in_mask & (1u << k)) ? (size_t)k * ng * 8u * 4u : 0u, 6 + (int)k);
                        }
                        E.b(y, 4, (size_t)tok0 * yts); E.p(pr, 5);
                        E.tgs2(row / 32u, 1u, use_sg ? 128u : 256u);
                    }
                    return;
                }
                for (uint32_t k = 0; k < 3; k++) {
                    if (!(in_mask & (1u << k))) continue;
                    F32ToF16Params fp{cols, xts[k], L, 0u};
                    E.use(@"d_f32_to_f16");
                    E.b(x[k], 0, xoff[k]);
                    E.buf(d_xh, (size_t)k * 16u * cols * 2u, 1);
                    E.buf(d_xs ? d_xs : d_xh, 0, 2);
                    E.p(fp, 3);
                    E.tgs2((cols + 255u) / 256u, 16u, 256u, k == last_k);
                }
                pr.ntok = L; pr.cols = cols; pr.yts = yts; pr.ep = 0;
                for (int k = 0; k < 3; k++) pr.xts[k] = cols;
                static const bool use_nsg4 = getenv("INK_RP_REG") && !strcmp(getenv("INK_RP_REG"), "4");
                NSString *kn = use_nsg4
                    ? (rp_fmt == 1 ? @"d_rp_reg4_q6" : (rp_fmt == 2 ? @"d_rp_reg4_q4" : @"d_rp_reg4_q8"))
                    : (rp_fmt == 1 ? @"d_rp_reg8_q6" : (rp_fmt == 2 ? @"d_rp_reg8_q4" : @"d_rp_reg8_q8"));
                E.use(kn);
                E.buf(rp, 0, 0);
                for (uint32_t k = 0; k < 3; k++)
                    E.buf(d_xh, (in_mask & (1u << k)) ? (size_t)k * 16u * cols * 2u : 0u, 1 + (int)k);
                E.b(y, 4); E.p(pr, 5);
                E.tgs2(row / 32u, 1u, use_nsg4 ? 128u : 256u);
                return;
            }
            const uint32_t align = L <= 4u ? 16u : 8u;
            MvsbParams pr{};
            uint32_t row = 0, cols = 0;
            for (const DSeg &d : segs) {
                pr.seg[pr.nseg++] = Seg{row, (uint32_t)d.t->rows(), d.in, d.out_off, d.t->rp_off};
                row += ((uint32_t)d.t->rows() + align - 1u) / align * align;
                cols = (uint32_t)d.t->cols();
            }
            pr.cols = cols; pr.total_rows = row; pr.ep = 0; pr.L = L; pr.yts = yts;
            for (int k = 0; k < 3; k++) pr.xts[k] = xts[k];
            E.use(k_mvs_b_rp(rp_fmt, L));
            E.buf(rp, 0, 0);
            for (int k = 0; k < 3; k++) E.b(x[k] ? x[k] : y, 1 + k, x[k] ? xoff[k] : 0);
            E.b(y, 4); E.b(y, 5); E.b(y, 6); E.b(y, 7); E.p(pr, 8); E.b(y, 9); E.buf(W, 0, 10);
            E.tgs(row / align, 128);
            return;
        }
    }
    const uint32_t types[3] = {GGUF_TYPE_Q8_0, GGUF_TYPE_Q4_K, GGUF_TYPE_Q6_K};
    for (uint32_t qt : types) {
        uint32_t raw_rows = 0;
        for (const DSeg &d : segs) if (d.t->t->type == qt) raw_rows += (uint32_t)d.t->rows();
        if (raw_rows == 0) continue;
        const bool is_q8 = (qt == GGUF_TYPE_Q8_0);
        const bool is_q4k = (qt == GGUF_TYPE_Q4_K);
        const bool use_q4k_tc = is_q4k && L >= 4;
        const bool use_tc_n32 = is_q8 && L >= 4 && L <= 8 && raw_rows > 2304u;
        const bool use_mvs8 = is_q8 && L >= 4 && L <= 8 && !use_tc_n32;
        const bool use_tc = is_q8 && L > 8 && L <= (uint32_t)MAXB;
        const uint32_t align = (is_q8 && L > 8) ? 64u : ((use_q4k_tc || use_tc_n32) ? 32u : ((use_mvs8 || !is_q8) ? 8u : 16u));
        Seg sg[8]; uint32_t nseg = 0, row = 0, cols = 0; uint64_t rb = 0;
        for (const DSeg &d : segs) {
            if (d.t->t->type != qt) continue;
            sg[nseg++] = Seg{row, (uint32_t)d.t->rows(), d.in, d.out_off, d.t->off()};
            row += ((uint32_t)d.t->rows() + align - 1u) / align * align;
            cols = (uint32_t)d.t->cols(); rb = d.t->row_bytes();
        }
        if (use_q4k_tc || use_tc_n32) {
            PsegParams pr{};
            pr.ntok = L; pr.cols = cols; pr.row_bytes = rb; pr.yts = yts; pr.nseg = nseg; pr.ep = 0;
            for (int k = 0; k < 3; k++) pr.xts[k] = xts[k];
            memcpy(pr.seg, sg, sizeof sg);
            E.use(use_q4k_tc ? @"d_q4k_tc" : @"d_q8_tc_n32");
            E.buf(W, 0, 0);
            for (int k = 0; k < 3; k++) E.b(x[k] ? x[k] : y, 1 + k, x[k] ? xoff[k] : 0);
            E.b(y, 4); E.p(pr, 5);
            E.tgs2(row / 32u, (L + 7u) / 8u, 128);
        } else if (is_q8) {
            if (L > (uint32_t)MAXB) {
                PsegParams pr{};
                pr.ntok = L; pr.cols = cols; pr.row_bytes = rb; pr.yts = yts; pr.nseg = nseg; pr.ep = 0;
                for (int k = 0; k < 3; k++) pr.xts[k] = xts[k];
                memcpy(pr.seg, sg, sizeof sg);
                E.use(@"pf_q8_fast");
                E.buf(W, 0, 0);
                for (int k = 0; k < 3; k++) E.b(x[k] ? x[k] : y, 1 + k, x[k] ? xoff[k] : 0);
                E.b(y, 4); E.p(pr, 5);
                E.tgs2(row / 64, (L + 31) / 32, 128);
            } else if (use_tc) {
                PsegParams pr{};
                pr.ntok = L; pr.cols = cols; pr.row_bytes = rb; pr.yts = yts; pr.nseg = nseg; pr.ep = 0;
                for (int k = 0; k < 3; k++) pr.xts[k] = xts[k];
                memcpy(pr.seg, sg, sizeof sg);
                E.use(@"d_q8_tc");
                E.buf(W, 0, 0);
                for (int k = 0; k < 3; k++) E.b(x[k] ? x[k] : y, 1 + k, x[k] ? xoff[k] : 0);
                E.b(y, 4); E.p(pr, 5);
                E.tgs(row / 64, 128);
            } else {
                MvsbParams pr{};
                pr.nseg = nseg; pr.cols = cols; pr.total_rows = row; pr.ep = 0; pr.row_bytes = rb; pr.L = L; pr.yts = yts;
                for (int k = 0; k < 3; k++) pr.xts[k] = xts[k];
                memcpy(pr.seg, sg, sizeof sg);
                E.use(use_mvs8 ? @"mvs_b_8" : @"mvs_b_4");
                E.buf(W, 0, 0);
                for (int k = 0; k < 3; k++) E.b(x[k] ? x[k] : y, 1 + k, x[k] ? xoff[k] : 0);
                E.b(y, 4); E.b(y, 5); E.b(y, 6); E.b(y, 7); E.p(pr, 8); E.b(y, 9);
                E.tgs(row / (use_mvs8 ? 8u : 16u), 128);
            }
        } else {
            NSString *kn = (qt == GGUF_TYPE_Q4_K) ? @"mvs_b_q4k_8" : @"mvs_b_q6k_8";
            for (uint32_t tok0 = 0; tok0 < L; tok0 += 8u) {
                uint32_t chunk = std::min<uint32_t>(8u, L - tok0);
                MvsbParams pr{};
                pr.nseg = nseg; pr.cols = cols; pr.total_rows = row; pr.ep = 0; pr.row_bytes = rb; pr.L = chunk; pr.yts = yts;
                for (int k = 0; k < 3; k++) pr.xts[k] = xts[k];
                memcpy(pr.seg, sg, sizeof sg);
                E.use(kn);
                E.buf(W, 0, 0);
                for (int k = 0; k < 3; k++) E.b(x[k] ? x[k] : y, 1 + k, x[k] ? (xoff[k] + (size_t)tok0 * xts[k]) : 0);
                E.b(y, 4, (size_t)tok0 * yts);
                E.p(pr, 5);
                E.tgs(row / 8u, 128);
            }
        }
    }
}
void dmm(Enc &E, const ink_session *s, std::initializer_list<DSeg> segs, id<MTLBuffer> const x[3], const size_t xoff[3],
         const uint32_t xts[3], id<MTLBuffer> y, uint32_t yts, uint32_t L) {
    const ink_drafter *d = s->dr;
    dmm(E, d->w, segs, x, xoff, xts, y, yts, L, d->rp_buf, d->rp_fmt, d->rp_tile32, s->d_xh, s->d_xs);
}
}  // namespace

static void dspark_tap(Enc &E, ink_session *s, id<MTLBuffer> x, uint32_t ts, uint32_t j, uint32_t L, size_t x_off, id<MTLBuffer> feat_override, uint32_t row) {
    uint32_t p[2] = {ts, j};
    E.use(@"d_tap");
    E.b(x, 0, x_off); E.b(feat_override ? feat_override : s->d_feat, 1, (size_t)row * 4 * H); E.bytes(p, sizeof p, 2);
    E.tgs3((H + 255) / 256, L, 1, 256, j == 3);
}

// Context for positions pos..pos+L-1 from the tapped features: f_rnn, and K/V in every draft layer.
// When `path != nullptr`, gathers tapped features from feat[path[0..L-1]] (for accepted tree paths).
static void dspark_inject(Enc &E, ink_session *s, uint32_t L, uint32_t pos, const uint32_t *path, id<MTLBuffer> feat_override) {
    ink_drafter *d = s->dr;
    id<MTLBuffer> feat = feat_override ? feat_override : s->d_feat;
    if (d->is_dflash2) {
        id<MTLBuffer> src_feat = feat;
        size_t inp_g_off = 0;
        if (path) {
            D2GatherParams gp{};
            gp.L = L;
            for (uint32_t k = 0; k < L; k++) gp.path[k] = path[k];
            E.use(@"d2_gather_feat");
            E.b(feat, 0); E.b(s->d_ctx, 1); E.p(gp, 2);
            E.tgs2((4u * H + 255u) / 256u, L, 256);
            src_feat = s->d_ctx;
            inp_g_off = (size_t)MAXB * 4u * H; // disjoint tail of d_ctx (capacity PB * 4 * H)
        }
        for (uint32_t t0 = 0; t0 < L; t0 += (uint32_t)PB) {
            const uint32_t sl = std::min<uint32_t>((uint32_t)PB, L - t0);
            const uint32_t spos = pos + t0;
            const bool fused_kv = (sl <= 8u && d->rp_buf && d->rp_tile32 && s->d_xh && s->d_xs && rp_tf_mode() != 0 && !getenv("INK_D2_NO_FUSE"));
            // 1) inp_g = RMSNorm(fc(feat), enc.output_norm) into d_ctx[inp_g_off..] (+ d_xh/d_xs when fused_kv)
            {
                id<MTLBuffer> xf[3] = {src_feat, nil, nil};
                const size_t xfo[3] = {(size_t)t0 * 4u * H, 0, 0};
                const uint32_t xfts[3] = {4u * H, 4u * H, 4u * H};
                id<MTLBuffer> fc_out = path ? s->d_kvp : s->d_ctx;
                dmm(E, s, {{&d->d2_fc, 0, 0}}, xf, xfo, xfts, fc_out, H, sl);
                if (fused_kv) {
                    E.use(@"d_norm_xh");
                    E.b(fc_out, 0); E.b(s->d_ctx, 1, inp_g_off); E.buf(d->w, d->d2_enc_norm.off(), 2);
                    E.b(s->d_xh, 3); E.b(s->d_xs, 4);
                    E.tgs(sl, 256);
                } else {
                    E.use(@"d_norm");
                    E.b(fc_out, 0); E.b(s->d_ctx, 1, inp_g_off); E.buf(d->w, d->d2_enc_norm.off(), 2);
                    E.tgs(sl, 192);
                }
            }
            // 2) Project K/V for all d2_n_layers (layers 0..2, plus 3..4 when d2_n_layers > 3)
            const uint32_t nl = d->d2_n_layers;
            auto run_kv_grp = [&](uint32_t l0, uint32_t cnt) {
                D2KvcParams kp{{0, 0, 0}, spos, DRING, l0, cnt * 2048u, d->d2_rope_theta, 0u};
                for (uint32_t li = 0; li < cnt; li++) kp.knorm_off[li] = d->L2[l0 + li].k_norm.off();
                id<MTLBuffer> xg[3] = {s->d_ctx, nil, nil};
                const size_t xgo[3] = {inp_g_off, 0, 0};
                const uint32_t xgts[3] = {H, H, H};
                if (cnt == 3u) {
                    if (fused_kv) dmm_pre(E, s, {{&d->L2[l0].k, 0, 0}, {&d->L2[l0].v, 0, 1024}, {&d->L2[l0+1].k, 0, 2048}, {&d->L2[l0+1].v, 0, 3072}, {&d->L2[l0+2].k, 0, 4096}, {&d->L2[l0+2].v, 0, 5120}}, s->d_kvp, 6144, sl);
                    else          dmm(E, s,     {{&d->L2[l0].k, 0, 0}, {&d->L2[l0].v, 0, 1024}, {&d->L2[l0+1].k, 0, 2048}, {&d->L2[l0+1].v, 0, 3072}, {&d->L2[l0+2].k, 0, 4096}, {&d->L2[l0+2].v, 0, 5120}}, xg, xgo, xgts, s->d_kvp, 6144, sl);
                } else if (cnt == 2u) {
                    if (fused_kv) dmm_pre(E, s, {{&d->L2[l0].k, 0, 0}, {&d->L2[l0].v, 0, 1024}, {&d->L2[l0+1].k, 0, 2048}, {&d->L2[l0+1].v, 0, 3072}}, s->d_kvp, 4096, sl);
                    else          dmm(E, s,     {{&d->L2[l0].k, 0, 0}, {&d->L2[l0].v, 0, 1024}, {&d->L2[l0+1].k, 0, 2048}, {&d->L2[l0+1].v, 0, 3072}}, xg, xgo, xgts, s->d_kvp, 4096, sl);
                } else {
                    if (fused_kv) dmm_pre(E, s, {{&d->L2[l0].k, 0, 0}, {&d->L2[l0].v, 0, 1024}}, s->d_kvp, 2048, sl);
                    else          dmm(E, s,     {{&d->L2[l0].k, 0, 0}, {&d->L2[l0].v, 0, 1024}}, xg, xgo, xgts, s->d_kvp, 2048, sl);
                }
                E.use(@"d2_kctx_post");
                E.b(s->d_kvp, 0); E.b(s->d_K, 1); E.b(s->d_V, 2); E.buf(d->w, 0, 3); E.p(kp, 4);
                E.tgs3(8, cnt, sl, 128);
            };
            run_kv_grp(0u, std::min<uint32_t>(nl, 3u));
            if (nl > 3u) run_kv_grp(3u, nl - 3u);
        }
        return;
    }
    for (uint32_t t0 = 0; t0 < L; t0 += (uint32_t)PB) {
        const uint32_t sl = std::min<uint32_t>((uint32_t)PB, L - t0);
        const uint32_t spos = pos + t0;
        DmixParams mp{};
        for (int j = 0; j < 3; j++) { mp.mix_off[j] = d->L[j].ctx_mix.off(); mp.norm_off[j] = d->L[j].ctx_norm.off(); }
        mp.mix_off[3] = d->mix.off(); mp.norm_off[3] = d->mix_norm.off();
        mp.pos = spos; mp.ring = DRING;
        if (path) {
            mp.use_path = 1u;
            for (uint32_t k = 0; k < sl; k++) mp.path[k] = path[k];
        }
        E.use(@"d_ctxmix");
        E.b(feat, 0, (size_t)t0 * 4 * H); E.b(s->d_ctx, 1); E.b(s->d_frnn, 2); E.buf(d->w, 0, 3); E.p(mp, 4);
        E.tgs3(4, sl, 1, 192);
        id<MTLBuffer> x[3] = {s->d_ctx, s->d_ctx, s->d_ctx};
        const size_t xo[3] = {0, (size_t)H, (size_t)2 * H};
        const uint32_t xts[3] = {4 * H, 4 * H, 4 * H};
        dmm(E, s, {{&d->L[0].k_ctx, 0, 0}, {&d->L[0].v_ctx, 0, 1024}, {&d->L[1].k_ctx, 1, 2048}, {&d->L[1].v_ctx, 1, 3072},
                      {&d->L[2].k_ctx, 2, 4096}, {&d->L[2].v_ctx, 2, 5120}}, x, xo, xts, s->d_kvp, 6144, sl);
        DkvcParams kp{{d->L[0].k_ctx_norm.off(), d->L[1].k_ctx_norm.off(), d->L[2].k_ctx_norm.off()}, spos, DRING, s->d_slots, 6144};
        E.use(@"d_kctx_post");
        E.b(s->d_kvp, 0); E.b(s->d_K, 1); E.b(s->d_V, 2); E.buf(d->w, 0, 3); E.p(kp, 4);
        E.tgs3(8, 3, sl, 128);
    }
}

// Shared DFlash 2 forward backbone + target lm_head + top-16 candidate extraction for draft rows 1..n.
template <class StreamSplitFn, class AneStepFn>
static bool encode_dflash2_backbone(Enc &E, ink_session *s, uint32_t pos, int n, bool use_d_shortlist,
                                    StreamSplitFn &&stream_split, bool use_ane_d2, AneStepFn &&ane_step) {
    ink_drafter *d = s->dr;
    ink_model *m = s->m;
    auto DW = [&](const T &t, int idx) { E.buf(d->w, t.off(), idx); };
    auto norm = [&](id<MTLBuffer> x, id<MTLBuffer> o, const T &w) {
        E.use(@"d_norm"); E.b(x, 0); E.b(o, 1); DW(w, 2); E.tgs(DBLOCK, 192);
    };
    auto add = [&]() { E.use(@"d_add"); E.b(s->d_h, 0); E.b(s->d_y, 1); E.grid1(DBLOCK * H); };
    const uint32_t ts1[3] = {H, H, H};
    const size_t z3[3] = {0, 0, 0};

    // Embed [anchor, MASK, ..., MASK] with target embd + DFlash 2 token_embd_norm.
    E.use(k_embed(m->embd.t->type, true));
    if (m->stream_embd) {
        stage_embd(s, (const int32_t *)s->d_tok.contents, DBLOCK);
        E.b(s->embd_tmp, 0); E.b(s->d_h, 1); E.b(s->embd_seq, 2); DW(d->tok_norm, 3);
    } else {
        E.w(m->embd, 0); E.b(s->d_h, 1); E.b(s->d_tok, 2); DW(d->tok_norm, 3);
    }
    E.tgs(DBLOCK, 192);

    const uint32_t lo_min = pos >= 2047u ? pos - 2047u : 0u;
    const uint32_t n_ctx = pos - lo_min;
    const uint32_t dchunk = 256u;
    const uint32_t dnch = std::max<uint32_t>(1u, (n_ctx + dchunk - 1u) / dchunk);

    static const bool no_fuse = getenv("INK_D2_NO_FUSE") != nullptr;
    const bool use_fused = !no_fuse && d->rp_buf && d->rp_tile32 && s->d_xh && s->d_xs && rp_tf_mode() != 0;

    if (use_ane_d2 && d->ane_d2 && d->ane_d2->ready) {
        AneDFlash2Ctx *ane = d->ane_d2;
        auto pack_x = [&](id<MTLBuffer> src, const AneSurf &dst, uint32_t cols) {
            AneQuantXP xp{DBLOCK, DBLOCK, cols, cols, dst.stride_b / 2u, 0u};
            E.use(@"ane_pack_x_fp16_t");
            E.b(src, 0); E.buf(dst.buf, 0, 1); E.p(xp, 2);
            E.disp(MTLSizeMake(1, (cols + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
        };
        auto scatter_y = [&](const AneSurf &src, id<MTLBuffer> dst, uint32_t rows) {
            AneScatterP sp{rows, DBLOCK, src.stride_b / 2u, rows, 0u, 0u};
            E.use(@"ane_scatter_y");
            E.buf(src.buf, 0, 0); E.b(dst, 1); E.p(sp, 2);
            E.disp(MTLSizeMake((rows + 31u) / 32u, 1, 1), MTLSizeMake(32, 8, 1));
        };
        pack_x(s->d_h, ane->s_h[0], H);
        if (!ane_step(0u)) return false;
        for (uint32_t li = 0; li < d->d2_n_layers; li++) {
            const D2Layer &l = d->L2[li];
            scatter_y(ane->s_qkv, s->d_qkv, 6144u);
            {
                D2QkpParams qp{l.q_norm.off(), l.k_norm.off(), pos, d->d2_rope_theta};
                E.use(@"d2_qk_post");
                E.b(s->d_qkv, 0); E.b(s->d_q, 1); E.b(s->d_d2_live_K, 2); E.b(s->d_d2_live_V, 3); E.buf(d->w, 0, 4); E.p(qp, 5);
                E.tgs2(32u + 8u, DBLOCK, 128);
            }
            {
                D2AttParams ap{pos, lo_min, li, DRING, dchunk, dnch, DBLOCK, 0u};
                E.use(@"d2_attn_split");
                E.b(s->d_q, 0); E.b(s->d_K, 1); E.b(s->d_V, 2); E.b(s->d_d2_live_K, 3); E.b(s->d_d2_live_V, 4);
                E.b(s->b_att, 5); E.b(s->d_o, 6); E.p(ap, 7);
                E.tgs3(8, dnch, DBLOCK, 128);
                if (dnch > 1u) {
                    E.use(@"d2_attn_combine");
                    E.b(s->b_att, 0); E.b(s->d_o, 1); E.p(ap, 2);
                    E.tgs2(32, DBLOCK, 32);
                }
            }
            pack_x(s->d_o, ane->s_ao, 4096u);
            if (!ane_step(li + 1u)) return false;
        }
        scatter_y(ane->s_hid, s->d_hid, H);
        scatter_y(ane->s_gate, s->d_d2_gate, 256u);
    } else if (use_fused) {
        // Layer 0 initial norm -> d_a (float) + d_xh (half) + d_xs (32-group sum).
        E.use(@"d_norm_xh");
        E.b(s->d_h, 0); E.b(s->d_a, 1); DW(d->L2[0].attn_norm, 2); E.b(s->d_xh, 3); E.b(s->d_xs, 4);
        E.tgs(DBLOCK, 256);

        for (uint32_t li = 0; li < d->d2_n_layers; li++) {
            const D2Layer &l = d->L2[li];
            // Attention block: conv_proj -> conv0_xh -> qkv -> qk_post -> attn_xh -> out -> conv1_norm_xh(ffn_norm)
            dmm_pre(E, s, {{&l.attn_conv_proj, 0, 0}}, s->d_d2_dyn, 576, DBLOCK);
            {
                D2ConvParams cp{l.attn_conv_base.off(), 0u, DBLOCK};
                E.use(@"d2_conv0_xh");
                E.b(s->d_a, 0); E.b(s->d_d2_dyn, 1); E.buf(d->w, 0, 2); E.b(s->d_xh, 3); E.b(s->d_xs, 4); E.p(cp, 5);
                E.tgs2((H + 255u) / 256u, DBLOCK, 256);
            }
            dmm_pre(E, s, {{&l.q, 0, 0}, {&l.k, 0, 4096}, {&l.v, 0, 5120}}, s->d_qkv, 6144, DBLOCK);
            {
                D2QkpParams qp{l.q_norm.off(), l.k_norm.off(), pos, d->d2_rope_theta};
                E.use(@"d2_qk_post");
                E.b(s->d_qkv, 0); E.b(s->d_q, 1); E.b(s->d_d2_live_K, 2); E.b(s->d_d2_live_V, 3); E.buf(d->w, 0, 4); E.p(qp, 5);
                E.tgs2(32u + 8u, DBLOCK, 128);
            }
            {
                D2AttParams ap{pos, lo_min, li, DRING, dchunk, dnch, DBLOCK, 0u};
                E.use(@"d2_attn_split_xh");
                E.b(s->d_q, 0); E.b(s->d_K, 1); E.b(s->d_V, 2); E.b(s->d_d2_live_K, 3); E.b(s->d_d2_live_V, 4);
                E.b(s->b_att, 5); E.b(s->d_xh, 6); E.b(s->d_xs, 7); E.p(ap, 8);
                E.tgs3(8, dnch, DBLOCK, 128);
                if (dnch > 1u) {
                    E.use(@"d2_attn_combine_xh");
                    E.b(s->b_att, 0); E.b(s->d_xh, 1); E.b(s->d_xs, 2); E.p(ap, 3);
                    E.tgs2(32, DBLOCK, 32);
                }
            }
            dmm_pre(E, s, {{&l.out, 0, 0}}, s->d_y, H, DBLOCK);
            {
                D2ConvNormParams cnp{l.attn_conv_base.off(), l.ffn_norm.off(), DBLOCK, 0u};
                E.use(@"d2_conv1_norm_xh");
                E.b(s->d_y, 0); E.b(s->d_d2_dyn, 1); E.buf(d->w, 0, 2); E.b(s->d_h, 3);
                E.b(s->d_a, 4); E.b(s->d_xh, 5); E.b(s->d_xs, 6); E.p(cnp, 7);
                E.tgs(DBLOCK, 256);
            }

            // FFN block: conv_proj -> conv0_xh -> gate/up -> swiglu_xh -> down -> conv1_norm_xh(next_norm)
            dmm_pre(E, s, {{&l.ffn_conv_proj, 0, 0}}, s->d_d2_dyn, 576, DBLOCK);
            {
                D2ConvParams cp{l.ffn_conv_base.off(), 0u, DBLOCK};
                E.use(@"d2_conv0_xh");
                E.b(s->d_a, 0); E.b(s->d_d2_dyn, 1); E.buf(d->w, 0, 2); E.b(s->d_xh, 3); E.b(s->d_xs, 4); E.p(cp, 5);
                E.tgs2((H + 255u) / 256u, DBLOCK, 256);
            }
            dmm_pre(E, s, {{&l.gate, 0, 0}, {&l.up, 0, 6912}}, s->d_gu, 13824, DBLOCK);
            E.use(@"d2_swiglu_xh");
            E.b(s->d_gu, 0); E.b(s->d_xh, 1); E.b(s->d_xs, 2);
            E.tgs2(6912u / 256u, DBLOCK, 256);
            dmm_pre(E, s, {{&l.down, 0, 0}}, s->d_y, H, DBLOCK);
            {
                const bool last_l = (li + 1u == d->d2_n_layers);
                D2ConvNormParams cnp{l.ffn_conv_base.off(),
                                     last_l ? d->out_norm.off() : d->L2[li + 1u].attn_norm.off(),
                                     DBLOCK, last_l ? 1u : 0u};
                E.use(@"d2_conv1_norm_xh");
                E.b(s->d_y, 0); E.b(s->d_d2_dyn, 1); E.buf(d->w, 0, 2); E.b(s->d_h, 3);
                E.b(last_l ? s->d_hid : s->d_a, 4); E.b(s->d_xh, 5); E.b(s->d_xs, 6); E.p(cnp, 7);
                E.tgs(DBLOCK, 256);
            }
        }
        dmm_pre(E, s, {{&d->d2_sel_hid, 0, 0}}, s->d_d2_gate, 256, (uint32_t)n);
    } else {
        for (uint32_t li = 0; li < d->d2_n_layers; li++) {
            const D2Layer &l = d->L2[li];
            // Attention block: norm -> conv_proj -> conv(side 0) -> qkv -> qk_post -> attn -> out -> conv(side 1) -> add
            norm(s->d_h, s->d_a, l.attn_norm);
            id<MTLBuffer> xa[3] = {s->d_a, nil, nil};
            dmm(E, s, {{&l.attn_conv_proj, 0, 0}}, xa, z3, ts1, s->d_d2_dyn, 576, DBLOCK);
            {
                D2ConvParams cp{l.attn_conv_base.off(), 0u, DBLOCK};
                E.use(@"d2_conv");
                E.b(s->d_a, 0); E.b(s->d_d2_dyn, 1); E.buf(d->w, 0, 2); E.b(s->d_y, 3); E.p(cp, 4);
                E.tgs2((H + 255u) / 256u, DBLOCK, 256);
            }
            id<MTLBuffer> xy[3] = {s->d_y, nil, nil};
            dmm(E, s, {{&l.q, 0, 0}, {&l.k, 0, 4096}, {&l.v, 0, 5120}}, xy, z3, ts1, s->d_qkv, 6144, DBLOCK);
            {
                D2QkpParams qp{l.q_norm.off(), l.k_norm.off(), pos, d->d2_rope_theta};
                E.use(@"d2_qk_post");
                E.b(s->d_qkv, 0); E.b(s->d_q, 1); E.b(s->d_d2_live_K, 2); E.b(s->d_d2_live_V, 3); E.buf(d->w, 0, 4); E.p(qp, 5);
                E.tgs2(32u + 8u, DBLOCK, 128);
            }
            {
                D2AttParams ap{pos, lo_min, li, DRING, dchunk, dnch, DBLOCK, 0u};
                E.use(@"d2_attn_split");
                E.b(s->d_q, 0); E.b(s->d_K, 1); E.b(s->d_V, 2); E.b(s->d_d2_live_K, 3); E.b(s->d_d2_live_V, 4);
                E.b(s->b_att, 5); E.b(s->d_o, 6); E.p(ap, 7);
                E.tgs3(8, dnch, DBLOCK, 128);
                if (dnch > 1u) {
                    E.use(@"d2_attn_combine");
                    E.b(s->b_att, 0); E.b(s->d_o, 1); E.p(ap, 2);
                    E.tgs2(32, DBLOCK, 32);
                }
            }
            {
                id<MTLBuffer> xo[3] = {s->d_o, nil, nil};
                const uint32_t ts4[3] = {4096, 4096, 4096};
                dmm(E, s, {{&l.out, 0, 0}}, xo, z3, ts4, s->d_a, H, DBLOCK);
            }
            {
                D2ConvParams cp{l.attn_conv_base.off(), 1u, DBLOCK};
                E.use(@"d2_conv");
                E.b(s->d_a, 0); E.b(s->d_d2_dyn, 1); E.buf(d->w, 0, 2); E.b(s->d_h, 3); E.p(cp, 4);
                E.tgs2((H + 255u) / 256u, DBLOCK, 256);
            }

            // FFN block: norm -> conv_proj -> conv(side 0) -> gate/up -> swiglu -> down -> conv(side 1, fused += h)
            norm(s->d_h, s->d_a, l.ffn_norm);
            dmm(E, s, {{&l.ffn_conv_proj, 0, 0}}, xa, z3, ts1, s->d_d2_dyn, 576, DBLOCK);
            {
                D2ConvParams cp{l.ffn_conv_base.off(), 0u, DBLOCK};
                E.use(@"d2_conv");
                E.b(s->d_a, 0); E.b(s->d_d2_dyn, 1); E.buf(d->w, 0, 2); E.b(s->d_y, 3); E.p(cp, 4);
                E.tgs2((H + 255u) / 256u, DBLOCK, 256);
            }
            dmm(E, s, {{&l.gate, 0, 0}, {&l.up, 0, 6912}}, xy, z3, ts1, s->d_gu, 13824, DBLOCK);
            E.use(@"d2_swiglu");
            E.b(s->d_gu, 0); E.b(s->d_act, 1);
            E.tgs2((1728u + 255u) / 256u, DBLOCK, 256);
            {
                id<MTLBuffer> xf[3] = {s->d_act, nil, nil};
                const uint32_t ts6[3] = {6912, 6912, 6912};
                dmm(E, s, {{&l.down, 0, 0}}, xf, z3, ts6, s->d_a, H, DBLOCK);
            }
            {
                D2ConvParams cp{l.ffn_conv_base.off(), 1u, DBLOCK};
                E.use(@"d2_conv");
                E.b(s->d_a, 0); E.b(s->d_d2_dyn, 1); E.buf(d->w, 0, 2); E.b(s->d_h, 3); E.p(cp, 4);
                E.tgs2((H + 255u) / 256u, DBLOCK, 256);
            }
        }
        norm(s->d_h, s->d_hid, d->out_norm);

        // Selector hidden projection gate[0..n-1] = selector_hidden(d_hid[1..n])
        {
            id<MTLBuffer> xh[3] = {s->d_hid, nil, nil};
            const size_t xho[3] = {(size_t)H, 0, 0};
            dmm(E, s, {{&d->d2_sel_hid, 0, 0}}, xh, xho, ts1, s->d_d2_gate, 256, (uint32_t)n);
        }
    }

    // Target lm_head on rows 1..n (no w2_b, no pre-softcap) -> exact top-16 candidates per row
    const bool d_short = use_d_shortlist && m->lm_q2_buf != nil;
    if (d_short) {
        const uint32_t rows = (uint32_t)m->lm_head.rows();
        const uint32_t nparts = (rows + 63u) / 64u;
        uint32_t sp[4] = {rows, (uint32_t)m->lm_head.cols(), (uint32_t)n, (uint32_t)H};
        uint64_t no_bias = 0ull;
        E.use((!m->has_neural_accel && n <= 8) ? @"d_q2_tc_screen_m8" : @"d_q2_tc_screen");
        E.buf(m->lm_q2_buf, 0, 0); E.b(s->d_hid, 1, H); E.buf(d->w, 0, 2);
        E.b(s->d_base, 3); E.b(s->lm_part, 4); E.bytes(sp, sizeof sp, 5); E.p(no_bias, 6);
        E.tgs(nparts, 128);
        E.use(@"d_q2_max");
        E.b(s->lm_part, 0); E.b(s->d_cand_meta, 1); E.p(nparts, 2);
        E.tgs2(1, (uint32_t)n, 1024);
        E.use(@"d_q2_filter");
        E.b(s->d_base, 0); E.b(s->d_cand_meta, 1); E.b(s->d_cand_raw, 2);
        E.tgs2((VOCAB_REAL + 1023u) / 1024u, (uint32_t)n, 256);
        E.use(@"d_q2_plan");
        E.b(s->d_cand_meta, 0);
        E.tgs2(1, (uint32_t)n, 32);
        if (m->stream_lm_head) {
            if (!stream_split(true)) return false;
        } else {
            DcandParams cp{m->lm_head.off(), 0ull, (uint32_t)m->lm_head.cols(), (uint32_t)m->lm_head.row_bytes()};
            E.use(m->lm_head.t->type == GGUF_TYPE_Q6_K ? @"d_q6_cand" : @"d_q8_cand");
            E.buf(m->lm_buf(), 0, 0); E.b(s->d_hid, 1, H); E.buf(d->w, 0, 2);
            E.b(s->d_cand_meta, 3); E.b(s->d_cand_raw, 4); E.b(s->d_cand_rows, 5); E.b(s->d_cand_base, 6); E.p(cp, 7);
            E.tgs2(512, (uint32_t)n, 128);
        }
        E.use(@"d2_topk16_cand");
        E.b(s->d_cand_meta, 0); E.b(s->d_cand_rows, 1); E.b(s->d_cand_base, 2); E.b(s->d_d2_cids, 3); E.b(s->d_d2_cval, 4);
        E.tgs2(1, (uint32_t)n, 256);
    } else {
        if (m->stream_lm_head) {
            if (!stream_split(false)) return false;
        } else if (m->lm_head.t->type == GGUF_TYPE_Q6_K) {
            if (n >= 4) {
                PsegParams pr{};
                pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                pr.ntok = (uint32_t)n; pr.yts = INK_VOCAB; pr.ep = 0; pr.xts[0] = H;
                E.use((!m->has_neural_accel && n <= 8) ? @"d_q6_tc_m8" : @"d_q6_tc");
                E.buf(m->lm_buf(), 0, 0);
                E.b(s->d_hid, 1, H); E.b(s->d_base, 2); E.b(s->d_base, 3); E.b(s->d_base, 4); E.p(pr, 5);
                E.tgs(((uint32_t)m->lm_head.rows() + 63) / 64, 128);
            } else {
                MvsbParams pr{};
                pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                pr.total_rows = ((uint32_t)m->lm_head.rows() + 15) / 16 * 16;
                pr.ep = 0; pr.L = (uint32_t)n; pr.xts[0] = H; pr.yts = INK_VOCAB;
                E.use(@"lm_head_q6_K_b_4");
                E.buf(m->lm_buf(), 0, 0);
                E.b(s->d_hid, 1, H); E.b(s->d_base, 2); E.b(s->d_base, 3); E.p(pr, 4);
                E.tgs(pr.total_rows / 16, 128);
            }
        } else {
            id<MTLBuffer> xh[3] = {s->d_hid, nil, nil};
            const size_t xo[3] = {(size_t)H, 0, 0};
            dmm(E, m->weights, {{&m->lm_head, 0, 0}}, xh, xo, ts1, s->d_base, INK_VOCAB, (uint32_t)n);
        }
        E.use(@"d2_topk16_full");
        E.b(s->d_base, 0); E.b(s->d_d2_cids, 1); E.b(s->d_d2_cval, 2);
        E.tgs2(1, (uint32_t)n, 1024);
    }
    return true;
}

static int draft_impl(ink_session *s, int32_t anchor, int n, const ink_sample_cfg *samp_cfg,
                      int32_t *out, float *conf, float *logits, char *err, size_t errlen) {
    ink_drafter *d = s->dr;
    ink_model *m = s->m;
    if (!d) { snprintf(err, errlen, "no drafter attached"); return -1; }
    if (s->pos < 1) { snprintf(err, errlen, "drafting needs at least one committed token"); return -1; }
    if (!d->is_dflash2 && s->pos + (int)DBLOCK > (int)s->d_slots) { snprintf(err, errlen, "context full"); return -1; }
    if (anchor < 0 || anchor >= VOCAB_REAL) { snprintf(err, errlen, "token %d out of range", anchor); return -1; }
    if (samp_cfg && !ensure_samp_bufs(s, err, errlen)) return -1;
    static const bool no_d_shortlist = getenv("INK_NO_DSPARK_SHORTLIST") != nullptr;
    const bool ok_lm_d = m->lm_head.t->type == GGUF_TYPE_Q6_K || m->lm_head.t->type == GGUF_TYPE_Q8_0;
    const bool use_d_shortlist = !no_d_shortlist && !logits && !d->use_q8_w2 && ok_lm_d;
    if (use_d_shortlist && !m->lm_q2_buf) ensure_lm_q2(m);
    n = std::max(1, std::min(n, (int)DBLOCK - 1));
    @autoreleasepool {
        const uint32_t pos = (uint32_t)s->pos;
        ((int32_t *)s->d_tok.contents)[0] = anchor;
        if (d->is_dflash2) {
            for (uint32_t k = 1; k < DBLOCK; k++) ((int32_t *)s->d_tok.contents)[k] = (int32_t)d->d2_mask_tok;
        }
        memset(s->d_st.contents, 0, 256 * 4);
        static const bool profiling = getenv("INK_PROFILE") != nullptr;
        const bool use_ane_d2 = d->is_dflash2 && d->ane_d2 && d->ane_d2->ready && !d->ane_d2->failed.load(std::memory_order_acquire);
        const bool use_mtl4 = m->has_mtl4 && !profiling && !use_ane_d2;
        const double t_draft_wall0 = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> cb = use_mtl4 ? nil : new_cb(m);
        std::vector<id<MTLCommandBuffer>> ane_cbs;
        Profiler prof;
        Enc E{m, nil, cb, nullptr};
        if (use_mtl4) {
            E.begin_mtl4(s);
        } else if (profiling) {
            if (!ensure_profiler(s, err, errlen)) return -1;
            prof.samples = s->samples;
            E.prof = &prof;
        } else {
            E.e = [cb computeCommandEncoder];
        }
        flush_pending_dspark(E, s);
        double draft_gpu = 0.0;
        auto draft_ane_step = [&](uint32_t proc_idx) -> bool {
            AneDFlash2Ctx *ane = d->ane_d2;
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            const uint64_t wait_v = ++ane->ev_val;
            const uint64_t sig_v = ++ane->ev_val;
            [cb encodeSignalEvent:ane->ev value:wait_v];
            [cb commit];
            ane_cbs.push_back(cb);
            if (!ane->enqueue(proc_idx, wait_v, sig_v)) {
                snprintf(err, errlen, "ANE DFlash2 enqueue failed (proc %u)", proc_idx);
                return false;
            }
            cb = new_cb(m);
            [cb encodeWaitForEvent:ane->ev value:sig_v];
            E.cb = cb;
            if (!E.prof) E.e = [cb computeCommandEncoder];
            return true;
        };
        auto draft_split_lm = [&](bool is_short, const float *w2_b) -> bool {
            if (use_mtl4) {
                double gsec = 0.0;
                if (!E.commit_mtl4(&gsec, err, errlen)) return false;
                draft_gpu += gsec;
            } else {
                [E.e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    snprintf(err, errlen, "GPU error: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
                    return false;
                }
                draft_gpu += cb.GPUEndTime - cb.GPUStartTime;
                if (E.prof) { record_profile(s, prof, cb.GPUEndTime - cb.GPUStartTime); prof.names.clear(); }
            }
            if (is_short) {
                if (!finish_streamed_d_cand(s, (uint32_t)n, w2_b)) {
                    snprintf(err, errlen, "pread failed in streamed drafter lm_head"); return false;
                }
            } else {
                if (!run_streamed_lm_head_full_batch(s, s->d_hid, H, H, (uint32_t)n, s->d_base, 0u, &draft_gpu, err, errlen)) return false;
            }
            if (use_mtl4) {
                E.begin_mtl4(s);
            } else {
                cb = new_cb(m);
                E.cb = cb;
                E.e = profiling ? nil : [cb computeCommandEncoder];
            }
            return true;
        };
        if (d->is_dflash2) {
            if (!encode_dflash2_backbone(E, s, pos, n, use_d_shortlist,
                                         [&](bool is_short) { return draft_split_lm(is_short, nullptr); },
                                         use_ane_d2, draft_ane_step)) {
                if (use_ane_d2) d->ane_d2->wait_idle();
                return -1;
            }
            if (samp_cfg || logits) {
                uint32_t nf = (uint32_t)n * VOCAB_REAL;
                E.use(@"d_fill_neginf");
                E.b(s->d_lg, 0); E.p(nf, 1);
                E.grid1((nf + 3u) >> 2, 256);
            }
            D2SelParams sp{};
            sp.prev_off = d->d2_sel_prev.off();
            sp.succ_off = d->d2_sel_next.off();
            sp.n = (uint32_t)n;
            sp.softcap_post = d->d2_softcap_post ? 1u : 0u;
            sp.softcap = d->d2_softcap;
            sp.stoch = samp_cfg ? 1u : 0u;
            sp.inv_t = samp_cfg ? (1.0f / std::max(samp_cfg->temperature, 1e-5f)) : 1.0f;
            sp.sel_type = d->d2_sel_type;
            sp.seed = samp_cfg ? samp_cfg->seed : 0ull;
            sp.base_pos = pos;
            sp.salt = 30u;
            E.use(@"d2_select_chain");
            E.buf(d->w, 0, 0); E.b(s->d_d2_gate, 1); E.b(s->d_d2_cids, 2); E.b(s->d_d2_cval, 3);
            E.b(s->d_tok, 4); E.b(s->d_conf, 5); E.b(s->d_lg, 6);
            E.b(samp_cfg ? s->d_samp_law : s->d_conf, 7); E.p(sp, 8);
            E.tgs(1, 512);
            if (use_mtl4) {
                double gsec = 0.0;
                if (!E.commit_mtl4(&gsec, err, errlen)) return -1;
                s->gpu_seconds = draft_gpu + gsec;
            } else {
                [E.e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (use_ane_d2) d->ane_d2->wait_idle();
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    snprintf(err, errlen, "GPU error: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
                    return -1;
                }
                s->gpu_seconds = use_ane_d2 ? (CFAbsoluteTimeGetCurrent() - t_draft_wall0) : (draft_gpu + (cb.GPUEndTime - cb.GPUStartTime));
                if (E.prof) record_profile(s, prof);
            }
            memcpy(out, (const int32_t *)s->d_tok.contents + 1, n * sizeof(int32_t));
            if (conf && !samp_cfg) memcpy(conf, (const float *)s->d_conf.contents + 1, n * sizeof(float));
            if (logits) memcpy(logits, s->d_lg.contents, (size_t)n * VOCAB_REAL * sizeof(float));
            return n;
        }
        auto DW = [&](const T &t, int idx) { E.buf(d->w, t.off(), idx); };
        auto norm = [&](id<MTLBuffer> x, id<MTLBuffer> o, const T &w) {
            E.use(@"d_norm"); E.b(x, 0); E.b(o, 1); DW(w, 2); E.tgs(DBLOCK, 192);
        };
        auto add = [&]() { E.use(@"d_add"); E.b(s->d_h, 0); E.b(s->d_y, 1); E.grid1(DBLOCK * H); };
        const uint32_t ts1[3] = {H, H, H};
        const size_t z3[3] = {0, 0, 0};

        // block input: normed anchor embedding, then the 7 mask embeddings (disjoint rows -> overlap)
        E.use(k_embed(m->embd.t->type, true));
        if (m->stream_embd) {
            stage_embd(s, (const int32_t *)s->d_tok.contents, 1);
            E.b(s->embd_tmp, 0); E.b(s->d_h, 1); E.b(s->embd_seq, 2); DW(d->tok_norm, 3);
        } else {
            E.w(m->embd, 0); E.b(s->d_h, 1); E.b(s->d_tok, 2); DW(d->tok_norm, 3);
        }
        E.tgs(1, 192, false);
        E.use(@"d_mask_rows");
        DW(d->mask, 0); E.b(s->d_h, 1);
        E.tgs2((H + 255) / 256, DBLOCK - 1, 256);

        for (uint32_t li = 0; li < 3; li++) {
            const DLayer &l = d->L[li];
            norm(s->d_h, s->d_a, l.attn_norm);
            id<MTLBuffer> xa[3] = {s->d_a, nil, nil};
            dmm(E, s, {{&l.q, 0, 0}, {&l.k, 0, 3072}, {&l.v, 0, 4096}}, xa, z3, ts1, s->d_qkv, 5120, DBLOCK);
            DqkpParams qp{l.q_norm.off(), l.k_norm.off(), pos, li, DRING, s->d_slots};
            E.use(@"d_qk_post");
            E.b(s->d_qkv, 0); E.b(s->d_q, 1); E.b(s->d_K, 2); E.b(s->d_V, 3); E.buf(d->w, 0, 4); E.p(qp, 5);
            E.tgs2(N_HEAD + 8, DBLOCK, 128);
            const uint32_t lo = li == 1 ? 0u : (pos > (uint32_t)WINDOW ? pos - (uint32_t)WINDOW : 0u);
            const uint32_t nkeys = pos + DBLOCK - lo;
            const uint32_t dchunk = std::max<uint32_t>(256u, ((nkeys + 127u) / 128u + 7u) & ~7u);
            const uint32_t dnch = (nkeys + dchunk - 1) / dchunk;
            DattParams ap{pos, lo, li, DRING, s->d_slots, dchunk, dnch, 0};
            E.use(@"d_attn_split");
            E.b(s->d_q, 0); E.b(s->d_K, 1); E.b(s->d_V, 2); E.b(s->b_att, 3); E.b(s->d_o, 4); E.p(ap, 5);
            E.tgs2(8, dnch, 256);
            if (dnch > 1) {
                E.use(@"d_attn_combine");
                E.b(s->b_att, 0); E.b(s->d_o, 1); E.p(ap, 2);
                E.tgs2(N_HEAD, DBLOCK, 32);
            }
            id<MTLBuffer> xo[3] = {s->d_o, nil, nil};
            const uint32_t ts3[3] = {3072, 3072, 3072};
            dmm(E, s, {{&l.out, 0, 0}}, xo, z3, ts3, s->d_y, H, DBLOCK);
            add();
            norm(s->d_h, s->d_a, l.ffn_norm);
            dmm(E, s, {{&l.gate, 0, 0}, {&l.up, 0, 9216}}, xa, z3, ts1, s->d_gu, 18432, DBLOCK);
            E.use(@"d_swiglu");
            E.b(s->d_gu, 0); E.b(s->d_act, 1);
            E.tgs2(9216 / 1024, DBLOCK, 256);
            id<MTLBuffer> xf[3] = {s->d_act, nil, nil};
            const uint32_t ts9[3] = {9216, 9216, 9216};
            dmm(E, s, {{&l.down, 0, 0}}, xf, z3, ts9, s->d_y, H, DBLOCK);
            add();
        }
        norm(s->d_h, s->d_hid, d->out_norm);
        // precompute the state/prev-independent 90% of joint_proj (independent of lm_head -> overlap)
        {
            DjpreParams jpp{d->joint_w.off(), d->joint_b.off(), (uint32_t)n, (pos - 1) % DRING};
            E.use(@"d_joint_pre");
            E.buf(d->w, 0, 0);
            E.b(s->d_hid, 1); E.b(s->d_frnn, 2); E.b(s->d_jconst, 3); E.p(jpp, 4);
            E.tgs(256, 32, false);
        }
        // the target's lm_head on draft rows 1..n (2-stage exact shortlist when enabled & full logits not requested)
        const bool d_short = use_d_shortlist && m->lm_q2_buf != nil;
        {
            if (d_short) {
                const uint32_t rows = (uint32_t)m->lm_head.rows();
                const uint32_t nparts = (rows + 63u) / 64u;
                uint32_t sp[4] = {rows, (uint32_t)m->lm_head.cols(), (uint32_t)n, (uint32_t)H};
                uint64_t boff = d->w2_b.off();
                E.use((!m->has_neural_accel && n <= 8) ? @"d_q2_tc_screen_m8" : @"d_q2_tc_screen");
                E.buf(m->lm_q2_buf, 0, 0); E.b(s->d_hid, 1, H); E.buf(d->w, 0, 2);
                E.b(s->d_base, 3); E.b(s->lm_part, 4); E.bytes(sp, sizeof sp, 5); E.p(boff, 6);
                E.tgs(nparts, 128);
                E.use(@"d_q2_max");
                E.b(s->lm_part, 0); E.b(s->d_cand_meta, 1); E.p(nparts, 2);
                E.tgs2(1, (uint32_t)n, 1024);
                E.use(@"d_q2_filter");
                E.b(s->d_base, 0); E.b(s->d_cand_meta, 1); E.b(s->d_cand_raw, 2);
                E.tgs2((VOCAB_REAL + 1023u) / 1024u, (uint32_t)n, 256);
                E.use(@"d_q2_plan");
                E.b(s->d_cand_meta, 0);
                E.tgs2(1, (uint32_t)n, 32);
                if (m->stream_lm_head) {
                    const float *w2b = (const float *)((const uint8_t *)d->w.contents + d->w2_b.off());
                    if (!draft_split_lm(true, w2b)) return -1;
                } else {
                    DcandParams cp{m->lm_head.off(), d->w2_b.off(), (uint32_t)m->lm_head.cols(), (uint32_t)m->lm_head.row_bytes()};
                    E.use(m->lm_head.t->type == GGUF_TYPE_Q6_K ? @"d_q6_cand" : @"d_q8_cand");
                    E.buf(m->lm_buf(), 0, 0); E.b(s->d_hid, 1, H); E.buf(d->w, 0, 2);
                    E.b(s->d_cand_meta, 3); E.b(s->d_cand_raw, 4); E.b(s->d_cand_rows, 5); E.b(s->d_cand_base, 6); E.p(cp, 7);
                    E.tgs2(512, (uint32_t)n, 128);
                }
                if (samp_cfg) {
                    uint32_t nf = (uint32_t)n * VOCAB_REAL;
                    E.use(@"d_fill_neginf");
                    E.b(s->d_lg, 0); E.p(nf, 1);
                    E.grid1((nf + 3u) >> 2, 256);
                }
            } else if (m->stream_lm_head) {
                if (!draft_split_lm(false, nullptr)) return -1;
            } else if (m->lm_head.t->type == GGUF_TYPE_Q6_K) {
                if (n >= 4) {
                    PsegParams pr{};
                    pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                    pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                    pr.ntok = (uint32_t)n; pr.yts = INK_VOCAB; pr.ep = 0; pr.xts[0] = H;
                    E.use((!m->has_neural_accel && n <= 8) ? @"d_q6_tc_m8" : @"d_q6_tc");
                    E.buf(m->lm_buf(), 0, 0);
                    E.b(s->d_hid, 1, H); E.b(s->d_base, 2); E.b(s->d_base, 3); E.b(s->d_base, 4); E.p(pr, 5);
                    E.tgs(((uint32_t)m->lm_head.rows() + 63) / 64, 128);
                } else {
                    MvsbParams pr{};
                    pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                    pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                    pr.total_rows = ((uint32_t)m->lm_head.rows() + 15) / 16 * 16;
                    pr.ep = 0; pr.L = (uint32_t)n; pr.xts[0] = H; pr.yts = INK_VOCAB;
                    E.use(@"lm_head_q6_K_b_4");
                    E.buf(m->lm_buf(), 0, 0);
                    E.b(s->d_hid, 1, H); E.b(s->d_base, 2); E.b(s->d_base, 3); E.p(pr, 4);
                    E.tgs(pr.total_rows / 16, 128);
                }
            } else {
                id<MTLBuffer> xh[3] = {s->d_hid, nil, nil};
                const size_t xo[3] = {(size_t)H, 0, 0};
                dmm(E, m->weights, {{&m->lm_head, 0, 0}}, xh, xo, ts1, s->d_base, INK_VOCAB, (uint32_t)n);
            }
        }
        // recurrent head, one step per draft token
        for (int i = 1; i <= n; i++) {
            DjntParams jp{d->w1.off(), (uint32_t)i, 0u};
            E.use(@"d_joint_step");
            E.buf(d->joint_small, 0, 0);
            E.buf(d->w, 0, 1);
            E.b(s->d_st, 2, (size_t)256 * ((i - 1) & 1)); E.b(s->d_st, 3, (size_t)256 * (i & 1)); E.b(s->d_lat, 4);
            E.b(s->d_jconst, 5); E.b(s->d_tok, 6); E.p(jp, 7);
            E.tgs(256, 32);
            if (d_short) {
                Dw2cParams wcp{(uint32_t)(i - 1), samp_cfg ? 1u : 0u};
                E.use(@"d_w2_q4_cand");
                E.buf(d->w2_q4, 0, 0);
                E.b(s->d_cand_meta, 1); E.b(s->d_cand_rows, 2); E.b(s->d_cand_base, 3);
                E.b(s->d_lat, 4); E.b(s->d_lg, 5, (size_t)(i - 1) * VOCAB_REAL);
                E.b(s->d_part, 6); E.p(wcp, 7);
                E.tgs(32, 256);
            } else {
                Dw2Params wp{d->w2_b.off(), (uint32_t)VOCAB_REAL, (logits || samp_cfg) ? 1u : 0u};
                E.use(d->use_q8_w2 ? @"d_w2_q8" : @"d_w2_q4");
                E.buf(d->use_q8_w2 ? d->w2_q8 : d->w2_q4, 0, 0);
                E.buf(d->w, 0, 1);
                E.b(s->d_lat, 2); E.b(s->d_base, 3, (size_t)(i - 1) * INK_VOCAB); E.b(s->d_lg, 4, (size_t)(i - 1) * VOCAB_REAL);
                E.b(s->d_part, 5); E.p(wp, 6);
                E.tgs(DPARTS, 256);
            }
            if (samp_cfg) {
                encode_samp_laws(E, s, s->d_lg, (size_t)(i - 1) * VOCAB_REAL, VOCAB_REAL, 1,
                                 s->d_samp_law, (uint32_t)(i - 1), samp_cfg, pos + (uint32_t)i, 30u,
                                 s->d_tok, (uint32_t)i, true);
            } else {
                uint32_t ap[2] = {d_short ? 32u : (uint32_t)DPARTS, (uint32_t)i};
                E.use(@"d_argmax");
                E.b(s->d_part, 0); E.b(s->d_tok, 1); E.bytes(ap, sizeof ap, 2); E.b(s->d_conf, 3);
                E.tgs(1, 1024);
            }
        }
        if (use_mtl4) {
            double gsec = 0.0;
            if (!E.commit_mtl4(&gsec, err, errlen)) return -1;
            s->gpu_seconds = gsec;
        } else {
            [E.e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                snprintf(err, errlen, "GPU error: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
                return -1;
            }
            s->gpu_seconds = cb.GPUEndTime - cb.GPUStartTime;
            if (E.prof) record_profile(s, prof);
        }
        memcpy(out, (const int32_t *)s->d_tok.contents + 1, n * sizeof(int32_t));
        if (conf && !samp_cfg) memcpy(conf, (const float *)s->d_conf.contents + 1, n * sizeof(float));
        if (logits) memcpy(logits, s->d_lg.contents, (size_t)n * VOCAB_REAL * sizeof(float));
    }
    return n;
}

int ink_draft(ink_session *s, int32_t anchor, int n, int32_t *out, float *conf, float *logits, char *err, size_t errlen) {
    return draft_impl(s, anchor, n, nullptr, out, conf, logits, err, errlen);
}

int ink_draft_sample(ink_session *s, int32_t anchor, int n, const ink_sample_cfg *cfg,
                     int32_t *out_tok, char *err, size_t errlen) {
    if (!cfg || !out_tok) { snprintf(err, errlen, "null draft_sample args"); return -1; }
    return draft_impl(s, anchor, n, cfg, out_tok, nullptr, nullptr, err, errlen);
}

int ink_draft_tree(ink_session *s, int32_t anchor, int max_depth, ink_tree_node *out, int max_out, char *err, size_t errlen) {
    ink_drafter *d = s->dr;
    ink_model *m = s->m;
    if (!d) { snprintf(err, errlen, "no drafter attached"); return -1; }
    if (!d->is_dflash2 && d->use_q8_w2) { snprintf(err, errlen, "ink_draft_tree requires Q4 markov_w2"); return -1; }
    if (s->pos < 1) { snprintf(err, errlen, "drafting needs at least one committed token"); return -1; }
    if (!d->is_dflash2 && s->pos + (int)DBLOCK > (int)s->d_slots) { snprintf(err, errlen, "context full"); return -1; }
    if (anchor < 0 || anchor >= VOCAB_REAL) { snprintf(err, errlen, "token %d out of range", anchor); return -1; }
    static const bool no_d_shortlist = getenv("INK_NO_DSPARK_SHORTLIST") != nullptr;
    const bool ok_lm_d = m->lm_head.t->type == GGUF_TYPE_Q6_K || m->lm_head.t->type == GGUF_TYPE_Q8_0;
    const bool use_d_shortlist = !no_d_shortlist && ok_lm_d;
    if (use_d_shortlist && !m->lm_q2_buf) ensure_lm_q2(m);
    const int D = std::max(1, std::min(max_depth, (int)DBLOCK - 1));
    @autoreleasepool {
        const uint32_t pos = (uint32_t)s->pos;
        ((int32_t *)s->d_tok.contents)[0] = anchor;
        if (d->is_dflash2) {
            for (uint32_t k = 1; k < DBLOCK; k++) ((int32_t *)s->d_tok.contents)[k] = (int32_t)d->d2_mask_tok;
        }
        memset(s->d_st.contents, 0, 256 * 4);
        DTreeNodeH *hnodes = (DTreeNodeH *)s->d_tnodes.contents;
        hnodes[0] = DTreeNodeH{anchor, -1, 0u, 0u, 0u, 1.f, 1.f, 0u};
        DFrontH *hfront = (DFrontH *)s->d_front.contents;
        *hfront = DFrontH{1u, 1u, {0u, 0u, 0u, 0u}};
        static const bool profiling = getenv("INK_PROFILE") != nullptr;
        const bool use_ane_d2 = d->is_dflash2 && d->ane_d2 && d->ane_d2->ready && !d->ane_d2->failed.load(std::memory_order_acquire);
        const bool use_mtl4 = m->has_mtl4 && !profiling && !use_ane_d2;
        const double t_tree_wall0 = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> cb = use_mtl4 ? nil : new_cb(m);
        std::vector<id<MTLCommandBuffer>> ane_cbs;
        Profiler prof;
        Enc E{m, nil, cb, nullptr};
        if (use_mtl4) {
            E.begin_mtl4(s);
        } else if (profiling) {
            if (!ensure_profiler(s, err, errlen)) return -1;
            prof.samples = s->samples;
            E.prof = &prof;
        } else {
            E.e = [cb computeCommandEncoder];
        }
        flush_pending_dspark(E, s);
        double tree_gpu = 0.0;
        auto tree_ane_step = [&](uint32_t proc_idx) -> bool {
            AneDFlash2Ctx *ane = d->ane_d2;
            if (E.e) { [E.e endEncoding]; E.e = nil; }
            const uint64_t wait_v = ++ane->ev_val;
            const uint64_t sig_v = ++ane->ev_val;
            [cb encodeSignalEvent:ane->ev value:wait_v];
            [cb commit];
            ane_cbs.push_back(cb);
            if (!ane->enqueue(proc_idx, wait_v, sig_v)) {
                snprintf(err, errlen, "ANE DFlash2 enqueue failed (proc %u)", proc_idx);
                return false;
            }
            cb = new_cb(m);
            [cb encodeWaitForEvent:ane->ev value:sig_v];
            E.cb = cb;
            if (!E.prof) E.e = [cb computeCommandEncoder];
            return true;
        };
        auto tree_split_lm = [&](bool is_short, const float *w2_b) -> bool {
            if (use_mtl4) {
                double gsec = 0.0;
                if (!E.commit_mtl4(&gsec, err, errlen)) return false;
                tree_gpu += gsec;
            } else {
                [E.e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    snprintf(err, errlen, "GPU error: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
                    return false;
                }
                tree_gpu += cb.GPUEndTime - cb.GPUStartTime;
                if (E.prof) { record_profile(s, prof, cb.GPUEndTime - cb.GPUStartTime); prof.names.clear(); }
            }
            if (is_short) {
                if (!finish_streamed_d_cand(s, (uint32_t)D, w2_b)) {
                    snprintf(err, errlen, "pread failed in streamed tree drafter lm_head"); return false;
                }
            } else {
                if (!run_streamed_lm_head_full_batch(s, s->d_hid, H, H, (uint32_t)D, s->d_base, 0u, &tree_gpu, err, errlen)) return false;
            }
            if (use_mtl4) {
                E.begin_mtl4(s);
            } else {
                cb = new_cb(m);
                E.cb = cb;
                E.e = profiling ? nil : [cb computeCommandEncoder];
            }
            return true;
        };
        if (d->is_dflash2) {
            if (!encode_dflash2_backbone(E, s, pos, D, use_d_shortlist,
                                         [&](bool is_short) { return tree_split_lm(is_short, nullptr); },
                                         use_ane_d2, tree_ane_step)) {
                if (use_ane_d2) d->ane_d2->wait_idle();
                return -1;
            }
            D2SelParams sp{};
            sp.prev_off = d->d2_sel_prev.off();
            sp.succ_off = d->d2_sel_next.off();
            sp.n = (uint32_t)D;
            sp.softcap_post = d->d2_softcap_post ? 1u : 0u;
            sp.softcap = d->d2_softcap;
            sp.sel_type = d->d2_sel_type;
            E.use(@"d2_select_tree");
            E.buf(d->w, 0, 0); E.b(s->d_d2_gate, 1); E.b(s->d_d2_cids, 2); E.b(s->d_d2_cval, 3);
            E.b(s->d_tnodes, 4); E.b(s->d_front, 5); E.p(sp, 6);
            E.tgs(1, 512);
            if (use_mtl4) {
                double gsec = 0.0;
                if (!E.commit_mtl4(&gsec, err, errlen)) return -1;
                s->gpu_seconds = tree_gpu + gsec;
            } else {
                [E.e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (use_ane_d2) d->ane_d2->wait_idle();
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    snprintf(err, errlen, "GPU error: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
                    return -1;
                }
                s->gpu_seconds = use_ane_d2 ? (CFAbsoluteTimeGetCurrent() - t_tree_wall0) : (tree_gpu + (cb.GPUEndTime - cb.GPUStartTime));
                if (E.prof) record_profile(s, prof);
            }
            const uint32_t nn = std::min<uint32_t>(hfront->n_nodes, (uint32_t)std::min(max_out, 32));
            for (uint32_t i = 0; i < nn; i++) {
                out[i] = ink_tree_node{hnodes[i].tok, hnodes[i].parent, hnodes[i].depth, hnodes[i].rank, hnodes[i].conf, hnodes[i].cum_q};
            }
            return (int)nn;
        }
        auto DW = [&](const T &t, int idx) { E.buf(d->w, t.off(), idx); };
        auto norm = [&](id<MTLBuffer> x, id<MTLBuffer> o, const T &w) {
            E.use(@"d_norm"); E.b(x, 0); E.b(o, 1); DW(w, 2); E.tgs(DBLOCK, 192);
        };
        auto add = [&]() { E.use(@"d_add"); E.b(s->d_h, 0); E.b(s->d_y, 1); E.grid1(DBLOCK * H); };
        const uint32_t ts1[3] = {H, H, H};
        const size_t z3[3] = {0, 0, 0};

        E.use(k_embed(m->embd.t->type, true));
        if (m->stream_embd) {
            stage_embd(s, (const int32_t *)s->d_tok.contents, 1);
            E.b(s->embd_tmp, 0); E.b(s->d_h, 1); E.b(s->embd_seq, 2); DW(d->tok_norm, 3);
        } else {
            E.w(m->embd, 0); E.b(s->d_h, 1); E.b(s->d_tok, 2); DW(d->tok_norm, 3);
        }
        E.tgs(1, 192, false);
        E.use(@"d_mask_rows");
        DW(d->mask, 0); E.b(s->d_h, 1);
        E.tgs2((H + 255) / 256, DBLOCK - 1, 256);

        for (uint32_t li = 0; li < 3; li++) {
            const DLayer &l = d->L[li];
            norm(s->d_h, s->d_a, l.attn_norm);
            id<MTLBuffer> xa[3] = {s->d_a, nil, nil};
            dmm(E, s, {{&l.q, 0, 0}, {&l.k, 0, 3072}, {&l.v, 0, 4096}}, xa, z3, ts1, s->d_qkv, 5120, DBLOCK);
            DqkpParams qp{l.q_norm.off(), l.k_norm.off(), pos, li, DRING, s->d_slots};
            E.use(@"d_qk_post");
            E.b(s->d_qkv, 0); E.b(s->d_q, 1); E.b(s->d_K, 2); E.b(s->d_V, 3); E.buf(d->w, 0, 4); E.p(qp, 5);
            E.tgs2(N_HEAD + 8, DBLOCK, 128);
            const uint32_t lo = li == 1 ? 0u : (pos > (uint32_t)WINDOW ? pos - (uint32_t)WINDOW : 0u);
            const uint32_t nkeys = pos + DBLOCK - lo;
            const uint32_t dchunk = std::max<uint32_t>(256u, ((nkeys + 127u) / 128u + 7u) & ~7u);
            const uint32_t dnch = (nkeys + dchunk - 1) / dchunk;
            DattParams ap{pos, lo, li, DRING, s->d_slots, dchunk, dnch, 0};
            E.use(@"d_attn_split");
            E.b(s->d_q, 0); E.b(s->d_K, 1); E.b(s->d_V, 2); E.b(s->b_att, 3); E.b(s->d_o, 4); E.p(ap, 5);
            E.tgs2(8, dnch, 256);
            if (dnch > 1) {
                E.use(@"d_attn_combine");
                E.b(s->b_att, 0); E.b(s->d_o, 1); E.p(ap, 2);
                E.tgs2(N_HEAD, DBLOCK, 32);
            }
            id<MTLBuffer> xo[3] = {s->d_o, nil, nil};
            const uint32_t ts3[3] = {3072, 3072, 3072};
            dmm(E, s, {{&l.out, 0, 0}}, xo, z3, ts3, s->d_y, H, DBLOCK);
            add();
            norm(s->d_h, s->d_a, l.ffn_norm);
            dmm(E, s, {{&l.gate, 0, 0}, {&l.up, 0, 9216}}, xa, z3, ts1, s->d_gu, 18432, DBLOCK);
            E.use(@"d_swiglu");
            E.b(s->d_gu, 0); E.b(s->d_act, 1);
            E.tgs2(9216 / 1024, DBLOCK, 256);
            id<MTLBuffer> xf[3] = {s->d_act, nil, nil};
            const uint32_t ts9[3] = {9216, 9216, 9216};
            dmm(E, s, {{&l.down, 0, 0}}, xf, z3, ts9, s->d_y, H, DBLOCK);
            add();
        }
        norm(s->d_h, s->d_hid, d->out_norm);
        {
            DjpreParams jpp{d->joint_w.off(), d->joint_b.off(), (uint32_t)D, (pos - 1) % DRING};
            E.use(@"d_joint_pre");
            E.buf(d->w, 0, 0);
            E.b(s->d_hid, 1); E.b(s->d_frnn, 2); E.b(s->d_jconst, 3); E.p(jpp, 4);
            E.tgs(256, 32, false);
        }
        // target lm_head only on rows 1..D (2-stage exact shortlist: 138 MiB 2-bit screen -> exact Q6_K/Q8_0 + w2_q4 on <=2048 cands)
        const bool d_short = use_d_shortlist && m->lm_q2_buf != nil;
        {
            if (d_short) {
                const uint32_t rows = (uint32_t)m->lm_head.rows();
                const uint32_t nparts = (rows + 63u) / 64u;
                uint32_t sp[4] = {rows, (uint32_t)m->lm_head.cols(), (uint32_t)D, (uint32_t)H};
                uint64_t boff = d->w2_b.off();
                E.use((!m->has_neural_accel && D <= 8) ? @"d_q2_tc_screen_m8" : @"d_q2_tc_screen");
                E.buf(m->lm_q2_buf, 0, 0); E.b(s->d_hid, 1, H); E.buf(d->w, 0, 2);
                E.b(s->d_base, 3); E.b(s->lm_part, 4); E.bytes(sp, sizeof sp, 5); E.p(boff, 6);
                E.tgs(nparts, 128);
                E.use(@"d_q2_max");
                E.b(s->lm_part, 0); E.b(s->d_cand_meta, 1); E.p(nparts, 2);
                E.tgs2(1, (uint32_t)D, 1024);
                E.use(@"d_q2_filter");
                E.b(s->d_base, 0); E.b(s->d_cand_meta, 1); E.b(s->d_cand_raw, 2);
                E.tgs2((VOCAB_REAL + 1023u) / 1024u, (uint32_t)D, 256);
                E.use(@"d_q2_plan");
                E.b(s->d_cand_meta, 0);
                E.tgs2(1, (uint32_t)D, 32);
                if (m->stream_lm_head) {
                    const float *w2b = (const float *)((const uint8_t *)d->w.contents + d->w2_b.off());
                    if (!tree_split_lm(true, w2b)) return -1;
                } else {
                    DcandParams cp{m->lm_head.off(), d->w2_b.off(), (uint32_t)m->lm_head.cols(), (uint32_t)m->lm_head.row_bytes()};
                    E.use(m->lm_head.t->type == GGUF_TYPE_Q6_K ? @"d_q6_cand" : @"d_q8_cand");
                    E.buf(m->lm_buf(), 0, 0); E.b(s->d_hid, 1, H); E.buf(d->w, 0, 2);
                    E.b(s->d_cand_meta, 3); E.b(s->d_cand_raw, 4); E.b(s->d_cand_rows, 5); E.b(s->d_cand_base, 6); E.p(cp, 7);
                    E.tgs2(512, (uint32_t)D, 128);
                }
            } else if (m->stream_lm_head) {
                if (!tree_split_lm(false, nullptr)) return -1;
            } else if (m->lm_head.t->type == GGUF_TYPE_Q6_K) {
                if (D >= 4) {
                    PsegParams pr{};
                    pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                    pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                    pr.ntok = (uint32_t)D; pr.yts = INK_VOCAB; pr.ep = 0; pr.xts[0] = H;
                    E.use((!m->has_neural_accel && D <= 8) ? @"d_q6_tc_m8" : @"d_q6_tc");
                    E.buf(m->lm_buf(), 0, 0);
                    E.b(s->d_hid, 1, H); E.b(s->d_base, 2); E.b(s->d_base, 3); E.b(s->d_base, 4); E.p(pr, 5);
                    E.tgs(((uint32_t)m->lm_head.rows() + 63) / 64, 128);
                } else {
                    MvsbParams pr{};
                    pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                    pr.cols = (uint32_t)m->lm_head.cols(); pr.row_bytes = m->lm_head.row_bytes();
                    pr.total_rows = ((uint32_t)m->lm_head.rows() + 15) / 16 * 16;
                    pr.ep = 0; pr.L = (uint32_t)D; pr.xts[0] = H; pr.yts = INK_VOCAB;
                    E.use(@"lm_head_q6_K_b_4");
                    E.buf(m->lm_buf(), 0, 0);
                    E.b(s->d_hid, 1, H); E.b(s->d_base, 2); E.b(s->d_base, 3); E.p(pr, 4);
                    E.tgs(pr.total_rows / 16, 128);
                }
            } else {
                id<MTLBuffer> xh[3] = {s->d_hid, nil, nil};
                const size_t xo[3] = {(size_t)H, 0, 0};
                dmm(E, m->weights, {{&m->lm_head, 0, 0}}, xh, xo, ts1, s->d_base, INK_VOCAB, (uint32_t)D);
            }
        }
        // Single-CB GPU tree expansion over depths 1..D:
        // d=1: B=1 -> top-4 (b_next=2); d=2: B=2 -> top-2 each (b_next=2); d=3: B=2 -> top-2 each (b_next=1);
        // d=4..7: B=1 -> top-2 (d=4) / top-1 (d=5..7) (b_next=1).
        static const uint32_t st_base[7] = {1u, 2u, 4u, 6u, 7u, 8u, 9u};
        static const uint32_t b_sched[7] = {1u, 2u, 2u, 1u, 1u, 1u, 1u};
        static const uint32_t k_sched[7] = {4u, 2u, 2u, 2u, 1u, 1u, 1u};
        for (int step = 1; step <= D; step++) {
            const uint32_t B = b_sched[step - 1];
            const uint32_t ob = st_base[step - 1];
            const uint32_t b_next = (step < D) ? b_sched[step] : 0u;
            DjtreeParams jp{d->w1.off(), (uint32_t)step, ob};
            E.use(@"d_joint_step_tree");
            E.buf(d->joint_small, 0, 0);
            E.buf(d->w, 0, 1);
            E.b(s->d_st, 2); E.b(s->d_lat, 3); E.b(s->d_jconst, 4); E.b(s->d_tnodes, 5); E.b(s->d_front, 6); E.p(jp, 7);
            E.tgs3(256, B, 1, 32);

            uint32_t dp = d_short ? 32u : (uint32_t)DPARTS;
            if (d_short) {
                Dw2tcParams wcp{(uint32_t)(step - 1), dp};
                E.use(B == 2 ? @"d_w2_q4_tree_cand2" : @"d_w2_q4_tree_cand1");
                E.buf(d->w2_q4, 0, 0);
                E.b(s->d_cand_meta, 1); E.b(s->d_cand_rows, 2); E.b(s->d_cand_base, 3);
                E.b(s->d_lat, 4); E.b(s->d_tpart, 5); E.b(s->d_front, 6); E.p(wcp, 7);
                E.tgs(dp, 256);
            } else {
                Dw2tParams wp{d->w2_b.off(), (uint32_t)VOCAB_REAL, dp};
                E.use(B == 2 ? @"d_w2_q4_tree2" : @"d_w2_q4_tree1");
                E.buf(d->w2_q4, 0, 0);
                E.buf(d->w, 0, 1);
                E.b(s->d_lat, 2); E.b(s->d_base, 3, (size_t)(step - 1) * INK_VOCAB);
                E.b(s->d_tpart, 4); E.b(s->d_front, 5); E.p(wp, 6);
                E.tgs(dp, 256);
            }

            E.use(@"d_topk_reduce");
            E.b(s->d_tpart, 0); E.b(s->d_topk, 1); E.b(s->d_front, 2); E.p(dp, 3);
            E.tgs(B, 128);

            DtexpParams ep{(uint32_t)step, ob, k_sched[step - 1], b_next};
            E.use(@"d_tree_expand");
            E.b(s->d_topk, 0); E.b(s->d_tnodes, 1); E.b(s->d_front, 2); E.p(ep, 3);
            E.tgs(1, 1);
        }
        if (use_mtl4) {
            double gsec = 0.0;
            if (!E.commit_mtl4(&gsec, err, errlen)) return -1;
            s->gpu_seconds = gsec;
        } else {
            [E.e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                snprintf(err, errlen, "GPU error: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
                return -1;
            }
            s->gpu_seconds = cb.GPUEndTime - cb.GPUStartTime;
            if (E.prof) record_profile(s, prof);
        }
        int nn = std::min((int)hfront->n_nodes, max_out);
        for (int i = 0; i < nn; i++) {
            out[i] = ink_tree_node{hnodes[i].tok, hnodes[i].parent, hnodes[i].depth, hnodes[i].rank, hnodes[i].conf, hnodes[i].cum_q};
        }
        return nn;
    }
}

// ------------------------------------------------------------------ prefix / KV cache

struct ink_checkpoint {
    ink_session *owner = nullptr;
    uint64_t epoch = 0;
    int pos = 0;
    int kv_fmt = 0;
    uint32_t slide_slots = 0;
    bool has_drafter = false;
    bool d_is_dflash2 = false;
    uint32_t d_slide_slots = 0;
    int32_t last_argmax = 0;
    std::vector<int32_t> tokens;
    std::vector<float> last_logits;
    id<MTLBuffer> conv_buf = nil;
    std::vector<id<MTLBuffer>> slide_K, slide_V;
    id<MTLBuffer> d_slide_K = nil, d_slide_V = nil, d_frnn_row = nil;
};

static bool flush_session_conv(ink_session *s, char *err, size_t errlen) {
    if (!s->needs_conv_zero && s->pending_rb_keep == 0) return true;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [s->m->queue commandBuffer];
        Enc E{s->m, [cb computeCommandEncoder], cb, nullptr};
        flush_pending_conv(E, s);
        [E.e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (err && errlen) snprintf(err, errlen, "GPU error flushing conv state: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
            return false;
        }
    }
    return true;
}

int ink_session_tokens(const ink_session *s, int32_t *tokens_out, int max_tokens) {
    if (!s) return 0;
    int n = (int)s->tok_hist.size();
    if (tokens_out && max_tokens > 0 && n > 0) {
        int cp = std::min(n, max_tokens);
        memcpy(tokens_out, s->tok_hist.data(), (size_t)cp * sizeof(int32_t));
    }
    return n;
}

ink_checkpoint *ink_session_checkpoint(ink_session *s, char *err, size_t errlen) {
    if (!s) { snprintf(err, errlen, "null session"); return nullptr; }
    if (!flush_session_conv(s, err, errlen)) return nullptr;
    @autoreleasepool {
        ink_model *m = s->m;
        ink_checkpoint *cp = new ink_checkpoint();
        cp->owner = s;
        cp->epoch = s->prefix_epoch;
        cp->pos = s->pos;
        cp->kv_fmt = s->kv_fmt;
        cp->slide_slots = (uint32_t)std::min<int>(s->pos, RING);
        cp->has_drafter = s->dr != nullptr;
        cp->d_is_dflash2 = s->dr != nullptr && s->dr->is_dflash2;
        cp->d_slide_slots = cp->has_drafter ? (uint32_t)std::min<int>(s->pos, (int)DRING) : 0u;
        cp->tokens = s->tok_hist;
        cp->last_argmax = ((const int32_t *)s->argmax_tok.contents)[0];
        if (s->pos > 0) {
            cp->last_logits.resize(INK_VOCAB);
            memcpy(cp->last_logits.data(), s->logits.contents, (size_t)INK_VOCAB * sizeof(float));
        }

        const size_t conv_bytes = m->schedule.size() * CONV_VISIT_FLOATS * 4u;
        cp->conv_buf = pbuf(m, m->schedule.size() * CONV_VISIT_FLOATS);
        const size_t hb = kv_head_bytes(s->kv_fmt);
        const size_t src_head_stride = (size_t)RING * hb;
        const size_t dst_head_stride = (size_t)cp->slide_slots * hb;
        const size_t sf = kv_slot_floats(s->kv_fmt);

        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:s->conv_buf sourceOffset:0 toBuffer:cp->conv_buf destinationOffset:0 size:conv_bytes];

        if (cp->slide_slots > 0) {
            for (size_t v = 0; v < m->schedule.size(); v++) {
                if (is_global(m->schedule[v].layer)) continue;
                id<MTLBuffer> bk = pbuf(m, (size_t)cp->slide_slots * sf);
                id<MTLBuffer> bv = pbuf(m, (size_t)cp->slide_slots * sf);
                if (!bk || !bv) { [blit endEncoding]; delete cp; snprintf(err, errlen, "OOM creating checkpoint"); return nullptr; }
                if (cp->slide_slots == (uint32_t)RING) {
                    [blit copyFromBuffer:s->K[v] sourceOffset:0 toBuffer:bk destinationOffset:0 size:8u * src_head_stride];
                    [blit copyFromBuffer:s->V[v] sourceOffset:0 toBuffer:bv destinationOffset:0 size:8u * src_head_stride];
                } else {
                    for (uint32_t hk = 0; hk < 8; hk++) {
                        [blit copyFromBuffer:s->K[v] sourceOffset:hk * src_head_stride toBuffer:bk destinationOffset:hk * dst_head_stride size:dst_head_stride];
                        [blit copyFromBuffer:s->V[v] sourceOffset:hk * src_head_stride toBuffer:bv destinationOffset:hk * dst_head_stride size:dst_head_stride];
                    }
                }
                cp->slide_K.push_back(bk);
                cp->slide_V.push_back(bv);
            }
        }
        if (cp->has_drafter && cp->pos > 0) {
            const size_t d_row_bytes = DKV_SLOT_FLOATS * 4u;
            const size_t copy_bytes = (size_t)cp->d_slide_slots * d_row_bytes;
            if (cp->d_is_dflash2) {
                const size_t dnl = s->dr ? (size_t)s->dr->d2_n_layers : 5u;
                cp->d_slide_K = pbuf(m, dnl * cp->d_slide_slots * DKV_SLOT_FLOATS);
                cp->d_slide_V = pbuf(m, dnl * cp->d_slide_slots * DKV_SLOT_FLOATS);
                for (size_t li = 0; li < dnl; li++) {
                    const size_t src_off = li * (size_t)DRING * d_row_bytes;
                    const size_t dst_off = li * copy_bytes;
                    [blit copyFromBuffer:s->d_K sourceOffset:src_off toBuffer:cp->d_slide_K destinationOffset:dst_off size:copy_bytes];
                    [blit copyFromBuffer:s->d_V sourceOffset:src_off toBuffer:cp->d_slide_V destinationOffset:dst_off size:copy_bytes];
                }
            } else {
                cp->d_slide_K = pbuf(m, (size_t)2u * cp->d_slide_slots * DKV_SLOT_FLOATS);
                cp->d_slide_V = pbuf(m, (size_t)2u * cp->d_slide_slots * DKV_SLOT_FLOATS);
                cp->d_frnn_row = pbuf(m, H);
                const size_t l2_off = (size_t)(DRING + s->d_slots) * d_row_bytes;
                [blit copyFromBuffer:s->d_K sourceOffset:0 toBuffer:cp->d_slide_K destinationOffset:0 size:copy_bytes];
                [blit copyFromBuffer:s->d_V sourceOffset:0 toBuffer:cp->d_slide_V destinationOffset:0 size:copy_bytes];
                [blit copyFromBuffer:s->d_K sourceOffset:l2_off toBuffer:cp->d_slide_K destinationOffset:copy_bytes size:copy_bytes];
                [blit copyFromBuffer:s->d_V sourceOffset:l2_off toBuffer:cp->d_slide_V destinationOffset:copy_bytes size:copy_bytes];
                const size_t frnn_off = (size_t)((cp->pos - 1) % DRING) * H * 4u;
                [blit copyFromBuffer:s->d_frnn sourceOffset:frnn_off toBuffer:cp->d_frnn_row destinationOffset:0 size:(size_t)H * 4u];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            delete cp;
            snprintf(err, errlen, "GPU error in checkpoint: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
            return nullptr;
        }
        return cp;
    }
}

int ink_session_restore(ink_session *s, const ink_checkpoint *cp, char *err, size_t errlen) {
    if (!s || !cp) { snprintf(err, errlen, "null session or checkpoint"); return -1; }
    ink_session *src = cp->owner;
    if (!src || src->m != s->m || cp->epoch != src->prefix_epoch) {
        snprintf(err, errlen, "checkpoint does not belong to an active session epoch");
        return -1;
    }
    if (cp->kv_fmt != s->kv_fmt || cp->has_drafter != (s->dr != nullptr) ||
        (cp->has_drafter && cp->d_is_dflash2 != s->dr->is_dflash2)) {
        snprintf(err, errlen, "checkpoint format/drafter mismatch");
        return -1;
    }
    if (cp->pos > s->max_ctx) {
        snprintf(err, errlen, "checkpoint pos %d exceeds session max_ctx %d", cp->pos, s->max_ctx);
        return -1;
    }
    if (src->pos < cp->pos || src->tok_hist.size() < cp->tokens.size() ||
        !std::equal(cp->tokens.begin(), cp->tokens.end(), src->tok_hist.begin())) {
        snprintf(err, errlen, "checkpoint prefix was overwritten (owner pos %d, checkpoint pos %d)", src->pos, cp->pos);
        return -1;
    }
    const bool cross_session = (s != src);
    if (cross_session && cp->pos > 0) {
        if (!ensure_kv_cap(s, (uint32_t)cp->pos, 1u, err, errlen)) return -1;
    }
    @autoreleasepool {
        ink_model *m = s->m;
        const size_t conv_bytes = m->schedule.size() * CONV_VISIT_FLOATS * 4u;
        const size_t hb = kv_head_bytes(s->kv_fmt);
        const size_t dst_head_stride = (size_t)RING * hb;
        const size_t src_head_stride = (size_t)cp->slide_slots * hb;

        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:cp->conv_buf sourceOffset:0 toBuffer:s->conv_buf destinationOffset:0 size:conv_bytes];
        if (cp->slide_slots > 0) {
            size_t si = 0;
            for (size_t v = 0; v < m->schedule.size(); v++) {
                if (is_global(m->schedule[v].layer)) continue;
                id<MTLBuffer> bk = cp->slide_K[si], bv = cp->slide_V[si];
                si++;
                if (cp->slide_slots == (uint32_t)RING) {
                    [blit copyFromBuffer:bk sourceOffset:0 toBuffer:s->K[v] destinationOffset:0 size:8u * dst_head_stride];
                    [blit copyFromBuffer:bv sourceOffset:0 toBuffer:s->V[v] destinationOffset:0 size:8u * dst_head_stride];
                } else {
                    for (uint32_t hk = 0; hk < 8; hk++) {
                        [blit copyFromBuffer:bk sourceOffset:hk * src_head_stride toBuffer:s->K[v] destinationOffset:hk * dst_head_stride size:src_head_stride];
                        [blit copyFromBuffer:bv sourceOffset:hk * src_head_stride toBuffer:s->V[v] destinationOffset:hk * dst_head_stride size:src_head_stride];
                    }
                }
            }
        }
        if (cross_session && cp->pos > 0) {
            const size_t g_copy_bytes = (size_t)cp->pos * hb;
            const size_t src_g_stride = (size_t)src->kv_cap * hb;
            const size_t dst_g_stride = (size_t)s->kv_cap * hb;
            for (size_t v = 0; v < m->schedule.size(); v++) {
                if (!is_global(m->schedule[v].layer)) continue;
                s->kv_bbox_valid[v] = 0;
                for (uint32_t hk = 0; hk < 8; hk++) {
                    [blit copyFromBuffer:src->K[v] sourceOffset:hk * src_g_stride toBuffer:s->K[v] destinationOffset:hk * dst_g_stride size:g_copy_bytes];
                    [blit copyFromBuffer:src->V[v] sourceOffset:hk * src_g_stride toBuffer:s->V[v] destinationOffset:hk * dst_g_stride size:g_copy_bytes];
                }
            }
        }
        if (cp->has_drafter && cp->pos > 0) {
            const size_t d_row_bytes = DKV_SLOT_FLOATS * 4u;
            const size_t copy_bytes = (size_t)cp->d_slide_slots * d_row_bytes;
            if (cp->d_is_dflash2) {
                const size_t dnl = s->dr ? (size_t)s->dr->d2_n_layers : 5u;
                for (size_t li = 0; li < dnl; li++) {
                    const size_t src_off = li * copy_bytes;
                    const size_t dst_off = li * (size_t)DRING * d_row_bytes;
                    [blit copyFromBuffer:cp->d_slide_K sourceOffset:src_off toBuffer:s->d_K destinationOffset:dst_off size:copy_bytes];
                    [blit copyFromBuffer:cp->d_slide_V sourceOffset:src_off toBuffer:s->d_V destinationOffset:dst_off size:copy_bytes];
                }
            } else {
                const size_t l2_off = (size_t)(DRING + s->d_slots) * d_row_bytes;
                [blit copyFromBuffer:cp->d_slide_K sourceOffset:0 toBuffer:s->d_K destinationOffset:0 size:copy_bytes];
                [blit copyFromBuffer:cp->d_slide_V sourceOffset:0 toBuffer:s->d_V destinationOffset:0 size:copy_bytes];
                [blit copyFromBuffer:cp->d_slide_K sourceOffset:copy_bytes toBuffer:s->d_K destinationOffset:l2_off size:copy_bytes];
                [blit copyFromBuffer:cp->d_slide_V sourceOffset:copy_bytes toBuffer:s->d_V destinationOffset:l2_off size:copy_bytes];
                if (cross_session) {
                    const size_t l1_off = (size_t)DRING * d_row_bytes;
                    const size_t d_glob_bytes = (size_t)cp->pos * d_row_bytes;
                    [blit copyFromBuffer:src->d_K sourceOffset:l1_off toBuffer:s->d_K destinationOffset:l1_off size:d_glob_bytes];
                    [blit copyFromBuffer:src->d_V sourceOffset:l1_off toBuffer:s->d_V destinationOffset:l1_off size:d_glob_bytes];
                }
                const size_t frnn_off = (size_t)((cp->pos - 1) % DRING) * H * 4u;
                [blit copyFromBuffer:cp->d_frnn_row sourceOffset:0 toBuffer:s->d_frnn destinationOffset:frnn_off size:(size_t)H * 4u];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(err, errlen, "GPU error restoring checkpoint: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
            return -1;
        }
        s->pos = cp->pos;
        s->tok_hist = cp->tokens;
        s->last_L = 0;
        s->pending_rb_keep = 0;
        s->pending_rb_L = 0;
        s->needs_conv_zero = (cp->pos == 0);
        if (cross_session) s->prefix_epoch++;
        ((int32_t *)s->argmax_tok.contents)[0] = cp->last_argmax;
        if (!cp->last_logits.empty()) memcpy(s->logits.contents, cp->last_logits.data(), (size_t)INK_VOCAB * sizeof(float));
    }
    return 0;
}

int ink_checkpoint_pos(const ink_checkpoint *cp) { return cp ? cp->pos : 0; }
void ink_checkpoint_free(ink_checkpoint *cp) { delete cp; }

int ink_session_save(ink_session *s, const char *path, const int32_t *tokens, int n_tokens, char *err, size_t errlen) {
    if (!s || !path || !path[0]) { snprintf(err, errlen, "invalid arguments to ink_session_save"); return -1; }
    if (s->pos < 1) { snprintf(err, errlen, "cannot save empty session (pos == 0)"); return -1; }
    if (tokens && n_tokens != s->pos) {
        snprintf(err, errlen, "token count %d does not match session pos %d", n_tokens, s->pos);
        return -1;
    }
    if (!flush_session_conv(s, err, errlen)) return -1;

    @autoreleasepool {
        ink_model *m = s->m;
        const int32_t *tok_ptr = tokens ? tokens : (s->tok_hist.size() == (size_t)s->pos ? s->tok_hist.data() : nullptr);
        const uint32_t n_tok = tok_ptr ? (uint32_t)s->pos : 0u;
        const uint32_t slide_slots = (uint32_t)std::min<int>(s->pos, RING);
        const bool has_dr = s->dr != nullptr;
        const uint32_t d_slide = has_dr ? (uint32_t)std::min<int>(s->pos, (int)DRING) : 0u;
        const size_t hb = kv_head_bytes(s->kv_fmt);
        const uint64_t conv_bytes = (uint64_t)m->schedule.size() * CONV_VISIT_FLOATS * 4ull;
        const uint64_t slide_buf_bytes = 8ull * slide_slots * hb;
        const uint64_t global_buf_bytes = 8ull * (uint64_t)s->pos * hb;
        const uint64_t d_row_bytes = DKV_SLOT_FLOATS * 4ull;

        uint32_t n_slide = 0, n_global = 0;
        for (const Visit &v : m->schedule) { if (is_global(v.layer)) n_global++; else n_slide++; }

        InkkvHeader hdr{};
        memcpy(hdr.magic, "INKV0001", 8);
        hdr.gguf_size = m->f.size;
        hdr.model_hash = m->model_hash;
        hdr.kv_fmt = (uint32_t)s->kv_fmt;
        hdr.pos = (uint32_t)s->pos;
        hdr.n_tokens = n_tok;
        hdr.slide_slots = slide_slots;
        hdr.has_drafter = !has_dr ? 0u : (s->dr->is_dflash2 ? 2u : 1u);
        hdr.d_slide_slots = d_slide;
        hdr.last_argmax = ((const int32_t *)s->argmax_tok.contents)[0];
        hdr.has_logits = 1u;

        uint64_t cur = INKX_ALIGN;
        hdr.off_tokens = cur;
        cur += (uint64_t)n_tok * sizeof(int32_t);
        cur = align_up(cur, 4096);
        hdr.off_logits = cur;
        cur += (uint64_t)INK_VOCAB * sizeof(float);
        cur = align_up(cur, INKX_ALIGN);
        hdr.off_conv = cur;
        cur += align_up(conv_bytes, INKX_ALIGN);
        hdr.off_slide = cur;
        cur += align_up((uint64_t)n_slide * 2ull * slide_buf_bytes, INKX_ALIGN);
        hdr.off_global = cur;
        cur += align_up((uint64_t)n_global * 2ull * global_buf_bytes, INKX_ALIGN);
        hdr.off_drafter = cur;
        if (has_dr) {
            if (s->dr->is_dflash2) {
                const uint64_t d_one_bytes = (uint64_t)s->dr->d2_n_layers * (uint64_t)d_slide * d_row_bytes;
                cur += align_up(2ull * d_one_bytes, INKX_ALIGN);
            } else {
                const uint64_t d_one_bytes = (2ull * d_slide + (uint64_t)s->pos) * d_row_bytes;
                cur += INKX_ALIGN;   // frnn_row (H*4) padded to 16 KB
                cur += align_up(2ull * d_one_bytes, INKX_ALIGN);
            }
        }
        hdr.total_bytes = cur;

        std::string tmp_path = std::string(path) + ".tmp." + std::to_string((long)getpid());
        int ofd = open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (ofd < 0) { snprintf(err, errlen, "cannot create %s", tmp_path.c_str()); return -1; }
        fcntl(ofd, F_NOCACHE, 1);

        // Single 16 MiB Shared staging buffer keeps save RAM overhead tiny even for multi-GB caches.
        const size_t STAGE = 16u << 20;
        id<MTLBuffer> stage = [m->dev newBufferWithLength:STAGE options:MTLResourceStorageModeShared];
        if (!stage) { close(ofd); unlink(tmp_path.c_str()); snprintf(err, errlen, "OOM allocating save staging buffer"); return -1; }
        auto fail = [&](const char *msg) {
            close(ofd); unlink(tmp_path.c_str());
            snprintf(err, errlen, "%s", msg);
            return -1;
        };

        // Write header, tokens, and last logits.
        std::vector<uint8_t> hbuf(INKX_ALIGN, 0);
        memcpy(hbuf.data(), &hdr, sizeof hdr);
        if (!pwrite_all(ofd, hbuf.data(), INKX_ALIGN, 0)) return fail("failed writing cache header");
        if (n_tok > 0 && !pwrite_all(ofd, tok_ptr, (size_t)n_tok * sizeof(int32_t), hdr.off_tokens))
            return fail("failed writing cached tokens");
        if (!pwrite_all(ofd, s->logits.contents, (size_t)INK_VOCAB * sizeof(float), hdr.off_logits))
            return fail("failed writing cached logits");

        // Helper: stream a contiguous slice of a Private GPU buffer to disk in <= 16 MiB chunks.
        auto dump_slice = [&](id<MTLBuffer> src, uint64_t src_off, uint64_t bytes, uint64_t file_off) -> bool {
            uint64_t done = 0;
            while (done < bytes) {
                size_t chunk = (size_t)std::min<uint64_t>(bytes - done, STAGE);
                id<MTLCommandBuffer> cb = [m->queue commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:src sourceOffset:(NSUInteger)(src_off + done) toBuffer:stage destinationOffset:0 size:chunk];
                [bl endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return false;
                if (!pwrite_all(ofd, stage.contents, chunk, file_off + done)) return false;
                done += chunk;
            }
            return true;
        };

        if (!dump_slice(s->conv_buf, 0, conv_bytes, hdr.off_conv)) return fail("failed writing conv state");

        uint64_t foff = hdr.off_slide;
        const uint64_t ring_head_bytes = (uint64_t)RING * hb;
        const uint64_t s_head_bytes = (uint64_t)slide_slots * hb;
        for (size_t v = 0; v < m->schedule.size(); v++) {
            if (is_global(m->schedule[v].layer)) continue;
            for (int is_v = 0; is_v < 2; is_v++) {
                id<MTLBuffer> b = is_v ? s->V[v] : s->K[v];
                if (slide_slots == (uint32_t)RING) {
                    if (!dump_slice(b, 0, slide_buf_bytes, foff)) return fail("failed writing sliding KV");
                    foff += slide_buf_bytes;
                } else {
                    for (uint32_t hk = 0; hk < 8; hk++) {
                        if (!dump_slice(b, hk * ring_head_bytes, s_head_bytes, foff)) return fail("failed writing sliding KV");
                        foff += s_head_bytes;
                    }
                }
            }
        }

        foff = hdr.off_global;
        const uint64_t g_cap_head = (uint64_t)s->kv_cap * hb;
        const uint64_t g_head_bytes = (uint64_t)s->pos * hb;
        for (size_t v = 0; v < m->schedule.size(); v++) {
            if (!is_global(m->schedule[v].layer)) continue;
            for (int is_v = 0; is_v < 2; is_v++) {
                id<MTLBuffer> b = is_v ? s->V[v] : s->K[v];
                for (uint32_t hk = 0; hk < 8; hk++) {
                    if (!dump_slice(b, hk * g_cap_head, g_head_bytes, foff)) return fail("failed writing global KV");
                    foff += g_head_bytes;
                }
            }
        }

        if (has_dr) {
            if (s->dr->is_dflash2) {
                foff = hdr.off_drafter;
                const uint64_t d_slide_bytes = (uint64_t)d_slide * d_row_bytes;
                for (int is_v = 0; is_v < 2; is_v++) {
                    id<MTLBuffer> b = is_v ? s->d_V : s->d_K;
                    for (uint64_t li = 0; li < (uint64_t)s->dr->d2_n_layers; li++) {
                        if (!dump_slice(b, li * (uint64_t)DRING * d_row_bytes, d_slide_bytes, foff)) return fail("failed writing DFlash 2 KV");
                        foff += d_slide_bytes;
                    }
                }
            } else {
                const uint64_t frnn_off = (uint64_t)((s->pos - 1) % DRING) * H * 4ull;
                if (!dump_slice(s->d_frnn, frnn_off, (uint64_t)H * 4ull, hdr.off_drafter)) return fail("failed writing DSpark frnn");
                foff = hdr.off_drafter + INKX_ALIGN;
                const uint64_t d_slide_bytes = (uint64_t)d_slide * d_row_bytes;
                const uint64_t d_glob_bytes = (uint64_t)s->pos * d_row_bytes;
                const uint64_t l1_off = (uint64_t)DRING * d_row_bytes;
                const uint64_t l2_off = (uint64_t)(DRING + s->d_slots) * d_row_bytes;
                for (int is_v = 0; is_v < 2; is_v++) {
                    id<MTLBuffer> b = is_v ? s->d_V : s->d_K;
                    if (!dump_slice(b, 0, d_slide_bytes, foff)) return fail("failed writing DSpark L0 KV");
                    foff += d_slide_bytes;
                    if (!dump_slice(b, l1_off, d_glob_bytes, foff)) return fail("failed writing DSpark L1 KV");
                    foff += d_glob_bytes;
                    if (!dump_slice(b, l2_off, d_slide_bytes, foff)) return fail("failed writing DSpark L2 KV");
                    foff += d_slide_bytes;
                }
            }
        }

        if (ftruncate(ofd, (off_t)hdr.total_bytes) != 0) return fail("failed finalizing cache file size");
        close(ofd);
        if (rename(tmp_path.c_str(), path) != 0) {
            unlink(tmp_path.c_str());
            snprintf(err, errlen, "cannot rename %s to %s", tmp_path.c_str(), path);
            return -1;
        }
        return 0;
    }
}

int ink_cache_inspect(const ink_model *m, const char *path, int32_t *tokens_out, int max_tokens,
                      int *out_n_tokens, int *out_has_drafter, char *err, size_t errlen) {
    if (!m || !path || !path[0]) { snprintf(err, errlen, "invalid arguments to ink_cache_inspect"); return -1; }
    int fd = open(path, O_RDONLY);
    if (fd < 0) { snprintf(err, errlen, "cannot open %s", path); return -1; }
    struct stat st{};
    InkkvHeader hdr{};
    if (fstat(fd, &st) != 0 || !pread_all(fd, &hdr, sizeof hdr, 0)) {
        close(fd); snprintf(err, errlen, "cannot read header of %s", path); return -1;
    }
    if (memcmp(hdr.magic, "INKV0001", 8) != 0) {
        close(fd); snprintf(err, errlen, "%s: not an ink KV cache file", path); return -1;
    }
    if (hdr.gguf_size != m->f.size || hdr.model_hash != m->model_hash) {
        close(fd); snprintf(err, errlen, "%s: cache belongs to a different model GGUF", path); return -1;
    }
    if ((uint64_t)st.st_size != hdr.total_bytes) {
        close(fd); snprintf(err, errlen, "%s: truncated cache file", path); return -1;
    }
    if (out_n_tokens) *out_n_tokens = (int)hdr.n_tokens;
    if (out_has_drafter) *out_has_drafter = (int)hdr.has_drafter;
    if (tokens_out && max_tokens > 0 && hdr.n_tokens > 0) {
        int cp = std::min<int>((int)hdr.n_tokens, max_tokens);
        if (!pread_all(fd, tokens_out, (size_t)cp * sizeof(int32_t), hdr.off_tokens)) {
            close(fd); snprintf(err, errlen, "%s: failed reading cached tokens", path); return -1;
        }
    }
    close(fd);
    return (int)hdr.pos;
}

int ink_session_load(ink_session *s, const char *path, char *err, size_t errlen) {
    if (!s || !path || !path[0]) { snprintf(err, errlen, "invalid arguments to ink_session_load"); return -1; }
    ink_model *m = s->m;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { snprintf(err, errlen, "cannot open %s", path); return -1; }
    struct stat st{};
    InkkvHeader hdr{};
    if (fstat(fd, &st) != 0 || !pread_all(fd, &hdr, sizeof hdr, 0)) {
        close(fd); snprintf(err, errlen, "cannot read header of %s", path); return -1;
    }
    if (memcmp(hdr.magic, "INKV0001", 8) != 0) {
        close(fd); snprintf(err, errlen, "%s: not an ink KV cache file", path); return -1;
    }
    if (hdr.gguf_size != m->f.size || hdr.model_hash != m->model_hash) {
        close(fd); snprintf(err, errlen, "%s: cache belongs to a different model GGUF", path); return -1;
    }
    if ((int)hdr.kv_fmt != s->kv_fmt) {
        close(fd); snprintf(err, errlen, "%s: cache KV format (%u) differs from session (%d)", path, hdr.kv_fmt, s->kv_fmt); return -1;
    }
    if ((int)hdr.pos > s->max_ctx) {
        close(fd); snprintf(err, errlen, "%s: cached pos %u exceeds session max_ctx %d", path, hdr.pos, s->max_ctx); return -1;
    }
    if ((uint64_t)st.st_size != hdr.total_bytes) {
        close(fd); snprintf(err, errlen, "%s: truncated cache file", path); return -1;
    }
    const uint32_t want_dr = !s->dr ? 0u : (s->dr->is_dflash2 ? 2u : 1u);
    if (s->dr && hdr.has_drafter != want_dr) {
        close(fd); snprintf(err, errlen, "%s: cache drafter type (%u) does not match session (%u)", path, hdr.has_drafter, want_dr); return -1;
    }

    std::vector<int32_t> toks(hdr.n_tokens);
    if (hdr.n_tokens > 0 && !pread_all(fd, toks.data(), (size_t)hdr.n_tokens * sizeof(int32_t), hdr.off_tokens)) {
        close(fd); snprintf(err, errlen, "%s: failed reading cached tokens", path); return -1;
    }
    if (hdr.has_logits && !pread_all(fd, s->logits.contents, (size_t)INK_VOCAB * sizeof(float), hdr.off_logits)) {
        close(fd); snprintf(err, errlen, "%s: failed reading cached logits", path); return -1;
    }
    close(fd);

    // Ensure session global KV / DSpark buffers are large enough before direct SSD -> GPU load.
    s->pos = 0;   // avoid blitting old contents during growth
    if (!ensure_kv_cap(s, hdr.pos, 1u, err, errlen)) return -1;
    if (!ensure_io_queue(m, err, errlen)) return -1;

    @autoreleasepool {
        NSError *e = nil;
        id<MTLIOFileHandle> fh = [m->dev newIOFileHandleWithURL:[NSURL fileURLWithPath:@(path)] error:&e];
        if (!fh) { snprintf(err, errlen, "MTLIOFileHandle failed for %s: %s", path, e.localizedDescription.UTF8String); return -1; }
        // Commit MTLIOCommandBuffer in <= 32 MiB batches so Metal's internal IO staging pool stays small
        // even when restoring multi-GB long-context caches under a tight RAM cap.
        const uint64_t IO_BATCH = 32ull << 20;
        id<MTLIOCommandBuffer> iocb = [m->io_queue commandBuffer];
        uint64_t batch_bytes = 0;
        auto flush_io = [&]() -> bool {
            if (batch_bytes == 0) return true;
            [iocb commit];
            [iocb waitUntilCompleted];
            if (iocb.status != MTLIOStatusComplete) {
                snprintf(err, errlen, "MTLIO load failed for %s: %s", path, iocb.error.localizedDescription.UTF8String ?: "unknown");
                return false;
            }
            iocb = [m->io_queue commandBuffer];
            batch_bytes = 0;
            return true;
        };
        auto enqueue_io = [&](id<MTLBuffer> dst, uint64_t dst_off, uint64_t sz, uint64_t src_off) -> bool {
            uint64_t done = 0;
            while (done < sz) {
                uint64_t chunk = std::min<uint64_t>(sz - done, IO_BATCH);
                if (batch_bytes > 0 && batch_bytes + chunk > IO_BATCH) {
                    if (!flush_io()) return false;
                }
                [iocb loadBuffer:dst offset:(NSUInteger)(dst_off + done) size:(NSUInteger)chunk
                    sourceHandle:fh sourceHandleOffset:(NSUInteger)(src_off + done)];
                batch_bytes += chunk;
                done += chunk;
            }
            return true;
        };

        const size_t hb = kv_head_bytes(s->kv_fmt);
        const uint64_t conv_bytes = (uint64_t)m->schedule.size() * CONV_VISIT_FLOATS * 4ull;
        if (!enqueue_io(s->conv_buf, 0, conv_bytes, hdr.off_conv)) return -1;

        uint64_t foff = hdr.off_slide;
        const uint64_t ring_head_bytes = (uint64_t)RING * hb;
        const uint64_t s_head_bytes = (uint64_t)hdr.slide_slots * hb;
        const uint64_t slide_buf_bytes = 8ull * s_head_bytes;
        for (size_t v = 0; v < m->schedule.size(); v++) {
            if (is_global(m->schedule[v].layer)) continue;
            for (int is_v = 0; is_v < 2; is_v++) {
                id<MTLBuffer> b = is_v ? s->V[v] : s->K[v];
                if (hdr.slide_slots == (uint32_t)RING) {
                    if (!enqueue_io(b, 0, slide_buf_bytes, foff)) return -1;
                    foff += slide_buf_bytes;
                } else {
                    for (uint32_t hk = 0; hk < 8; hk++) {
                        if (!enqueue_io(b, hk * ring_head_bytes, s_head_bytes, foff)) return -1;
                        foff += s_head_bytes;
                    }
                }
            }
        }

        foff = hdr.off_global;
        const uint64_t g_cap_head = (uint64_t)s->kv_cap * hb;
        const uint64_t g_head_bytes = (uint64_t)hdr.pos * hb;
        for (size_t v = 0; v < m->schedule.size(); v++) {
            if (!is_global(m->schedule[v].layer)) continue;
            s->kv_bbox_valid[v] = 0;
            for (int is_v = 0; is_v < 2; is_v++) {
                id<MTLBuffer> b = is_v ? s->V[v] : s->K[v];
                for (uint32_t hk = 0; hk < 8; hk++) {
                    if (!enqueue_io(b, hk * g_cap_head, g_head_bytes, foff)) return -1;
                    foff += g_head_bytes;
                }
            }
        }

        if (s->dr && hdr.has_drafter) {
            const uint64_t d_row_bytes = DKV_SLOT_FLOATS * 4ull;
            const uint64_t d_slide_bytes = (uint64_t)hdr.d_slide_slots * d_row_bytes;
            if (s->dr->is_dflash2) {
                foff = hdr.off_drafter;
                for (int is_v = 0; is_v < 2; is_v++) {
                    id<MTLBuffer> b = is_v ? s->d_V : s->d_K;
                    for (uint64_t li = 0; li < (uint64_t)s->dr->d2_n_layers; li++) {
                        if (!enqueue_io(b, li * (uint64_t)DRING * d_row_bytes, d_slide_bytes, foff)) return -1;
                        foff += d_slide_bytes;
                    }
                }
            } else {
                const uint64_t frnn_off = (uint64_t)((hdr.pos - 1u) % DRING) * H * 4ull;
                if (!enqueue_io(s->d_frnn, frnn_off, (uint64_t)H * 4ull, hdr.off_drafter)) return -1;
                foff = hdr.off_drafter + INKX_ALIGN;
                const uint64_t d_glob_bytes = (uint64_t)hdr.pos * d_row_bytes;
                const uint64_t l1_off = (uint64_t)DRING * d_row_bytes;
                const uint64_t l2_off = (uint64_t)(DRING + s->d_slots) * d_row_bytes;
                for (int is_v = 0; is_v < 2; is_v++) {
                    id<MTLBuffer> b = is_v ? s->d_V : s->d_K;
                    if (!enqueue_io(b, 0, d_slide_bytes, foff)) return -1;
                    foff += d_slide_bytes;
                    if (!enqueue_io(b, l1_off, d_glob_bytes, foff)) return -1;
                    foff += d_glob_bytes;
                    if (!enqueue_io(b, l2_off, d_slide_bytes, foff)) return -1;
                    foff += d_slide_bytes;
                }
            }
        }

        if (!flush_io()) return -1;
        s->pos = (int)hdr.pos;
        s->tok_hist = std::move(toks);
        s->last_L = 0;
        s->pending_rb_keep = 0;
        s->pending_rb_L = 0;
        s->needs_conv_zero = false;
        s->prefix_epoch++;
        ((int32_t *)s->argmax_tok.contents)[0] = hdr.last_argmax;
    }
    return 0;
}

// ------------------------------------------------------------------ greedy generation

static int argmax_logits(const float *lg) {
    int best = 0;
    for (int i = 1; i < VOCAB_REAL; i++) if (lg[i] > lg[best]) best = i;
    return best;
}

// Prompt lookup: the tokens that followed the latest earlier occurrence of the longest
// suffix n-gram (n = 4..min_n) of the history. 1-gram matches are too weak to pay for a verify pass.
static int lookup_draft(const std::vector<int32_t> &hist, int k, int32_t *draft, int min_n = 2) {
    const int n_hist = (int)hist.size();
    for (int n = std::min(4, n_hist - 1); n >= min_n; n--) {
        for (int start = n_hist - n - 1; start >= 0; start--) {
            bool match = true;
            for (int j = 0; j < n && match; j++) match = hist[start + j] == hist[n_hist - n + j];
            if (!match) continue;
            int got = 0;
            for (int j = start + n; j < n_hist && got < k; j++) draft[got++] = hist[j];
            if (got) return got;
        }
    }
    return 0;
}

int ink_generate(ink_session *s, const int32_t *prompt, int n_prompt, int32_t *out, int max_new, int spec_k,
                 const int32_t *stop, int n_stop, ink_gen_stats *st, char *err, size_t errlen) {
    ink_gen_stats z{};
    if (!st) st = &z;
    *st = ink_gen_stats{};
    if (n_prompt < 1) { snprintf(err, errlen, "empty prompt"); return -1; }
    if (s->pos > 0) {
        if (n_prompt < s->pos || s->tok_hist.size() != (size_t)s->pos ||
            memcmp(prompt, s->tok_hist.data(), (size_t)s->pos * sizeof(int32_t)) != 0) {
            snprintf(err, errlen, "session prefix (%d tokens) does not match prompt (reset or restore session first)", s->pos);
            return -1;
        }
    }
    spec_k = std::max(0, std::min(spec_k, s->dr ? (int)DBLOCK - 1 : MAXB - 1));
    std::vector<int32_t> hist(prompt, prompt + n_prompt);
    const bool use_suffix = spec_k > 0 && getenv("INK_NO_SUFFIX") == nullptr;
    ink_suffix_cache *local_sc = use_suffix ? ink_suffix_new(std::max(16384, n_prompt + max_new + 256)) : nullptr;
    if (local_sc) ink_suffix_add(local_sc, prompt, n_prompt, 1);
    double gpu = 0;
    s->greedy_only = true;
    auto restore_greedy = [&]() {
        s->greedy_only = false;
        if (local_sc) { ink_suffix_free(local_sc); local_sc = nullptr; }
    };
    const int32_t *gpu_toks = (const int32_t *)s->argmax_tok.contents;
    // Prefill only the uncached suffix (0 tokens if session already holds the full prompt).
    if (n_prompt > s->pos) {
        if (ink_prefill(s, prompt + s->pos, n_prompt - s->pos, nullptr, err, errlen)) { restore_greedy(); return -1; }
        gpu += s->gpu_seconds;
    }
    int next = gpu_toks[0];
    st->prefill_gpu_seconds = gpu;
    int produced = 0;
    auto is_stop = [&](int t) { for (int k = 0; k < n_stop; k++) if (stop[k] == t) return true; return false; };
    // Adaptive draft length and online verify-cost calibration (scale-invariant across M4/M5 and streaming).
    // Output is identical regardless of draft length.
    auto wall_ms = []() -> double {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
    };
    const bool use_tree = s->dr && !s->dr->use_q8_w2 && getenv("INK_NO_TREE") == nullptr;
    int k_now = std::min(spec_k, s->dr ? spec_k : 4), misses = 0, cooldown = 0, backoff = 0;
    bool have_dec_ms = false;
    const bool has_na = s->m->has_neural_accel;
    double dec_ms_ema = 0.0, draft_ms_ema = has_na ? 3.0 : 13.0;
    float extra[MAXB + 1];
    if (has_na) {
        static const float kM5[MAXB + 1] = {
            0.f, 0.00f, 0.31f, 0.56f, 0.80f, 1.05f, 1.34f, 1.45f, 1.86f,
            2.10f, 2.35f, 2.60f, 2.85f, 3.10f, 3.35f, 3.60f, 3.85f
        };
        memcpy(extra, kM5, sizeof extra);
    } else {
        static const float kM4[MAXB + 1] = {
            0.f, 0.00f, 0.47f, 0.84f, 1.21f, 1.70f, 2.18f, 2.63f, 3.08f,
            3.60f, 4.12f, 4.65f, 5.20f, 5.72f, 6.25f, 6.77f, 7.30f
        };
        memcpy(extra, kM4, sizeof extra);
    }
    float rank_hit[4] = {4.f, 2.f, 1.f, 0.5f}, rank_pred[4] = {4.f, 2.f, 1.f, 0.5f};
    float depth_ema = 5.0f, rate_ema = 1.15f;
    auto pick_suffix_tree = [&](int max_d, int max_m_lim, int min_m, float min_rate,
                                int32_t *out_batch, int32_t *out_par, uint32_t *out_rk, float *out_cf) -> int {
        if (!local_sc || max_d < 1 || max_m_lim < 2) return 0;
        ink_tree_node pool[32];
        int nn = ink_suffix_draft_tree(local_sc, nullptr, hist.data(), (int)hist.size(),
                                       max_d, std::min(32, max_m_lim + 8), min_m, pool);
        if (nn <= 1) return 0;
        int pool_to_sel[32];
        for (int i = 0; i < nn; i++) pool_to_sel[i] = -1;
        pool_to_sel[0] = 0;
        int max_m = std::min(max_m_lim, nn);
        float gain = 0.f, best_rate = min_rate;
        int best_m = 1, cur_m = 1;
        for (int k = 1; k < max_m; k++) {
            float bq = -1.f; int bi = -1;
            for (int i = 1; i < nn; i++) {
                if (pool_to_sel[i] >= 0 || pool_to_sel[pool[i].parent] < 0) continue;
                if ((int)pool[i].depth > max_d) continue;
                if (pool[i].cum_q > bq) { bq = pool[i].cum_q; bi = i; }
            }
            if (bi < 0) break;
            pool_to_sel[bi] = cur_m;
            out_batch[cur_m] = pool[bi].token;
            out_par[cur_m] = pool_to_sel[pool[bi].parent];
            out_rk[cur_m] = pool[bi].rank;
            out_cf[cur_m] = pool[bi].conf;
            cur_m++;
            gain += bq;
            float rate = (1.0f + gain) / (1.0f + extra[cur_m]);
            if (rate > best_rate) { best_rate = rate; best_m = cur_m; }
        }
        return best_m - 1;
    };
    while (produced < max_new) {
        out[produced++] = next;
        hist.push_back(next);
        if (local_sc) ink_suffix_add(local_sc, &next, 1, 0);
        if (is_stop(next) || produced >= max_new) break;
        int32_t batch[MAXB];
        int32_t t_par[MAXB];
        uint32_t t_rank[MAXB] = {0};
        float t_conf[MAXB] = {1.f};
        batch[0] = next;
        t_par[0] = -1;
        int nd = 0;
        bool from_lookup = false, is_tree_step = false;
        if (spec_k) {
            int max_rem = max_new - produced;
            int want = std::min(k_now, max_rem);
            if (s->dr) {
                // Suffix Tree first (~15 us, 0 GPU draft cost); fall back to DSpark if no strong match.
                int sf_nd = 0;
                if (use_suffix) {
                    int sf_d = std::min(MAXB - 1, std::min(std::max(spec_k, 12), max_rem));
                    sf_nd = pick_suffix_tree(sf_d, std::min((int)MAXB, 1 + sf_d),
                                             has_na ? 4 : 3, has_na ? 1.25f : 1.15f,
                                             batch, t_par, t_rank, t_conf);
                    if (sf_nd < (has_na ? 3 : 2)) sf_nd = 0;   // let DSpark handle short matches
                } else if (cooldown == 0) {
                    int lk = lookup_draft(hist, std::min(spec_k, max_rem), batch + 1, 3);
                    if (lk >= 2) sf_nd = lk;
                }
                if (sf_nd > 0) {
                    nd = sf_nd;
                    from_lookup = true;
                    is_tree_step = use_suffix;
                } else if (cooldown == 0 && use_tree) {
                    int want_d = backoff >= 2 ? std::min(4, max_rem)
                                              : std::max(3, std::min(spec_k, std::min((int)ceilf(depth_ema) + 2, max_rem)));
                    want_d = std::max(1, std::min(want_d, std::min(spec_k, max_rem)));
                    ink_tree_node pool[32];
                    double dt0 = wall_ms();
                    int nn = ink_draft_tree(s, next, want_d, pool, 32, err, errlen);
                    if (nn < 0) { restore_greedy(); return -1; }
                    double dr_dt = wall_ms() - dt0;
                    draft_ms_ema = 0.7 * draft_ms_ema + 0.3 * dr_dt;
                    gpu += s->gpu_seconds;
                    st->draft_gpu_seconds += s->gpu_seconds;
                    // Calibrated path acceptance probabilities q[i] <= q[parent[i]].
                    float cal_q[32];
                    cal_q[0] = 1.f;
                    for (int i = 1; i < nn; i++) {
                        uint32_t rk = pool[i].rank < 4u ? pool[i].rank : 3u;
                        float scale = rank_pred[rk] > 1e-4f ? std::min(1.5f, std::max(0.25f, rank_hit[rk] / rank_pred[rk])) : 1.f;
                        float pc = std::min(0.99f, std::max(0.f, pool[i].conf * scale));
                        cal_q[i] = cal_q[pool[i].parent] * pc;
                    }
                    // Greedily add highest-q connected nodes to find the globally optimal rooted tree of size M <= 1+spec_k.
                    int sel_pool[MAXB];
                    int pool_to_sel[32];
                    for (int i = 0; i < nn; i++) pool_to_sel[i] = -1;
                    sel_pool[0] = 0; pool_to_sel[0] = 0;
                    int max_m = s->dr->is_dflash2
                        ? std::min((int)MAXB, std::min(nn, s->max_ctx - s->pos))
                        : std::min((int)DBLOCK, 1 + std::min(spec_k, nn - 1));
                    float gain = 0.f, best_gain = 0.f, best_rate = 1.0f;
                    int best_m = 1, cur_m = 1;
                    for (int k = 1; k < max_m; k++) {
                        float bq = -1.f; int bi = -1;
                        for (int i = 1; i < nn; i++) {
                            if (pool_to_sel[i] >= 0 || pool_to_sel[pool[i].parent] < 0) continue;
                            if ((int)pool[i].depth > max_rem) continue;
                            if (cal_q[i] > bq) { bq = cal_q[i]; bi = i; }
                        }
                        if (bi < 0) break;
                        pool_to_sel[bi] = cur_m;
                        sel_pool[cur_m] = bi;
                        batch[cur_m] = pool[bi].token;
                        t_par[cur_m] = pool_to_sel[pool[bi].parent];
                        t_rank[cur_m] = pool[bi].rank;
                        t_conf[cur_m] = pool[bi].conf;
                        cur_m++;
                        gain += bq;
                        float rate = (1.0f + gain) / (1.0f + extra[cur_m]);
                        if (rate > best_rate) { best_rate = rate; best_gain = gain; best_m = cur_m; }
                    }
                    nd = best_m - 1;
                    is_tree_step = nd > 0;
                    // Account for draft cost when deciding whether to keep drafting or back off.
                    float dr_ratio = (have_dec_ms && dec_ms_ema > 0.1) ? (float)(draft_ms_ema / dec_ms_ema) : (has_na ? 0.33f : 0.45f);
                    float full_rate = (1.0f + best_gain) / (1.0f + extra[best_m] + dr_ratio);
                    rate_ema = 0.65f * rate_ema + 0.35f * full_rate;
                    if (nd == 0 || rate_ema < 1.03f) {
                        cooldown = 1 << std::min(backoff, 4);
                        backoff = std::min(backoff + 1, 5);
                    } else if (full_rate < 0.92f) {
                        cooldown = 1;
                    } else if (full_rate >= 1.06f) {
                        backoff = 0;
                    }
                } else if (cooldown == 0) {
                    if (backoff > 0) want = std::min(want, 3);   // a cheaper probe after unprofitable drafts
                    float conf[DBLOCK];
                    nd = ink_draft(s, next, want, batch + 1, conf, nullptr, err, errlen);
                    if (nd < 0) { restore_greedy(); return -1; }
                    gpu += s->gpu_seconds;
                    st->draft_gpu_seconds += s->gpu_seconds;
                    float cum = 1.f, gain = 0.f, best_rate = 1.0f;
                    int keep = 0;
                    for (int j = 0; j < nd; j++) {
                        cum *= conf[j];
                        gain += cum;
                        float rate = (1.0f + gain) / (1.0f + extra[1 + j + 1]);
                        if (rate > best_rate) { best_rate = rate; keep = j + 1; }
                    }
                    nd = keep;
                    if (nd == 0) { cooldown = 1 << std::min(backoff, 4); backoff++; }
                    else backoff = 0;
                }
            } else if (use_suffix) {
                int sf_d = std::min(spec_k, max_rem);
                nd = pick_suffix_tree(sf_d, std::min((int)MAXB, 1 + sf_d), 2, 1.03f,
                                      batch, t_par, t_rank, t_conf);
                from_lookup = nd > 0;
                is_tree_step = nd > 0;
            } else if (cooldown == 0) {
                nd = lookup_draft(hist, want, batch + 1);
                from_lookup = nd > 0;
            }
        }
        if (cooldown > 0) cooldown--;
        if (nd == 0) {
            double t0 = wall_ms();
            if (ink_decode(s, next, err, errlen)) { restore_greedy(); return -1; }
            double dt = wall_ms() - t0;
            dec_ms_ema = have_dec_ms ? (0.7 * dec_ms_ema + 0.3 * dt) : dt;
            have_dec_ms = true;
            st->passes++;
            gpu += s->gpu_seconds;
            next = gpu_toks[0];
            continue;
        }
        double t0 = wall_ms();
        int rc = is_tree_step ? ink_forward_tree(s, batch, t_par, 1 + nd, err, errlen)
                              : ink_forward(s, batch, 1 + nd, err, errlen);
        if (rc) { restore_greedy(); return -1; }
        double dt = wall_ms() - t0;
        if (1 + nd <= (int)MAXB && have_dec_ms && dec_ms_ema > 0.1) {
            float obs = (float)std::max(0.05, std::min(9.0, dt / dec_ms_ema - 1.0));
            extra[1 + nd] = 0.75f * extra[1 + nd] + 0.25f * obs;
        }
        st->passes++; st->drafted += nd;
        gpu += s->gpu_seconds;
        int acc = 0;
        int pred = gpu_toks[0];
        bool stopped = false;
        if (is_tree_step) {
            int32_t path[MAXB];
            path[0] = 0;
            int n_keep = 1, cur_node = 0;
            while (true) {
                int matched = -1;
                for (int c = 1; c <= nd; c++) {
                    if (t_par[c] != cur_node) continue;
                    if (!from_lookup) {
                        uint32_t rk = t_rank[c] < 4u ? t_rank[c] : 3u;
                        float hit = (batch[c] == pred) ? 1.f : 0.f;
                        rank_hit[rk] = 0.92f * rank_hit[rk] + hit;
                        rank_pred[rk] = 0.92f * rank_pred[rk] + t_conf[c];
                    }
                    if (batch[c] == pred && matched < 0) matched = c;
                }
                if (matched < 0) break;
                out[produced++] = pred;
                hist.push_back(pred);
                if (local_sc) ink_suffix_add(local_sc, &pred, 1, 0);
                path[n_keep++] = matched;
                acc++;
                cur_node = matched;
                if (is_stop(pred) || produced >= max_new) { stopped = true; break; }
                pred = gpu_toks[cur_node];
            }
            st->accepted += acc;
            if (!from_lookup) depth_ema = 0.8f * depth_ema + 0.2f * (float)acc;
            if (ink_rollback_tree(s, path, n_keep, err, errlen)) { restore_greedy(); return -1; }
        } else {
            while (acc < nd && pred == batch[1 + acc]) {
                out[produced++] = pred;
                hist.push_back(pred);
                if (local_sc) ink_suffix_add(local_sc, &pred, 1, 0);
                acc++;
                if (is_stop(pred) || produced >= max_new) { stopped = true; break; }
                pred = gpu_toks[acc];
            }
            st->accepted += acc;
            if (ink_rollback(s, 1 + acc, err, errlen)) { restore_greedy(); return -1; }
        }
        if (stopped) break;
        if (s->dr && !from_lookup) { k_now = acc == nd ? spec_k : std::max(3, acc + 2); }
        else if (!s->dr && !use_suffix) {
            if (acc == nd) { k_now = std::min(spec_k, k_now * 2); misses = 0; }
            else {
                k_now = std::max(2, acc + 1);
                if (acc == 0 && ++misses >= 2) { cooldown = 8 << std::min(misses - 2, 3); }
                if (acc > 0) misses = 0;
            }
        }
        next = pred;
    }
    restore_greedy();
    st->generated = produced;
    st->gpu_seconds = gpu;
    return produced;
}

// ------------------------------------------------------------------ microbenchmarks

size_t ink_microbench(ink_model *m, char *out, size_t outlen) {
    @autoreleasepool {
        id<MTLBuffer> x = buf(m, 8 * H), y = buf(m, INK_VOCAB), lg = buf(m, 128), st = buf(m, 3 * H), slots = buf(m, 16 * H);
        id<MTLBuffer> part = buf(m, (size_t)MAXB * ((INK_VOCAB + 7) / 8) * 2), xh = buf(m, 3 * 16 * 3072 / 2);
        float *xf = (float *)x.contents;
        for (int i = 0; i < 8 * H; i++) xf[i] = sinf(i * 0.37f);
        for (int i = 0; i < 128; i++) ((float *)lg.contents)[i] = cosf(i * 1.3f);
        int n = 0;
        auto run = [&](const char *label, double bytes, int reps, auto encode) {
            id<MTLCommandBuffer> cb = [m->queue commandBuffer];
            Enc E{m, [cb computeCommandEncoder], cb, nullptr};
            E.rinv = lg; E.xh = xh;
            for (int r = 0; r < reps; r++) encode(E);
            [E.e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t = (cb.GPUEndTime - cb.GPUStartTime) / reps;
            n += snprintf(out + n, outlen - n, "%-34s %8.1f us %8.1f GB/s\n", label, t * 1e6, bytes / t / 1e9);
        };
        const Layer &l = m->L[1];
        id<MTLBuffer> xs[3] = {x, x, x};
        size_t xz[3] = {0, 0, 0};
        if (!m->stream_lm_head) {
            char lm_lbl[64];
            snprintf(lm_lbl, sizeof lm_lbl, "lm_head %s 201024x2304", gguf_type_name(m->lm_head.t->type));
            run(lm_lbl, (double)m->lm_head.t->size, 20, [&](Enc &E) { E.lm_head_decode(x, 0, y, part, 1); });
        }
        run("attn_q Q8_0 3072x2304", (double)l.q.t->size, 200, [&](Enc &E) { E.mvs({{&l.q, {0, 0}}}, xs, xz, y, 0); });
        double proj = (double)(l.q.t->size + l.rel.t->size + l.gate.t->size + l.sink.t->size + l.k.t->size + l.v.t->size);
        run("projections Q8_0 (6 segments)", proj, 200, [&](Enc &E) {
            E.mvs({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}}, {&l.k, {1, P_K}}, {&l.v, {2, P_V}}}, xs, xz, y, 0);
        });
        // Cold expert kernels: every repetition uses another layer of matching quant type and different routing logits.
        std::vector<id<MTLBuffer>> lgs;
        for (int r = 0; r < 48; r++) {
            id<MTLBuffer> b2 = buf(m, 128);
            for (int i = 0; i < 128; i++) ((float *)b2.contents)[i] = sinf(i * 0.7f + r * 1.9f) * 3.f;
            lgs.push_back(b2);
        }
        auto cold_type = [&](uint32_t qtype, bool down) {
            std::vector<int> layers;
            for (int i = 0; i < N_LAYERS; i++)
                if (m->L[i].pinned && (down ? m->L[i].down.t->type : m->L[i].gate_up.t->type) == qtype) layers.push_back(i);
            if (layers.empty()) return;
            const Layer &L0 = m->L[layers[0]];
            double bytes = 8.0 * (down ? L0.down.row_bytes() * L0.down.rows() : L0.gate_up.row_bytes() * L0.gate_up.rows());
            const bool rp_moe = m->has_repack_moe;
            NSString *kname = down ? k_down(qtype, rp_moe) : k_gate_up(qtype, rp_moe);
            char lbl[96]; snprintf(lbl, sizeof lbl, "%s (cold)", kname.UTF8String);
            int rep = 0;
            const uint32_t dummy_slot = 0;
            run(lbl, bytes, 48, [&](Enc &E) {
                const Layer &L = m->L[layers[rep % layers.size()]];
                id<MTLBuffer> lr = lgs[rep++];
                if (!down) {
                    MoeParams gp{FF, H, L.gate_up.row_bytes(), rp_moe ? L.rp_exp_stride : L.gate_up.row_bytes() * L.gate_up.rows(), 0, 0, 0};
                    E.use(kname);
                    if (rp_moe) [E.e setBuffer:(m->streaming ? m->pinned_moe_buf : m->repack_buf) offset:(NSUInteger)L.gate_up.rp_off atIndex:0];
                    else if (m->streaming) [E.e setBuffer:m->pinned_moe_buf offset:(NSUInteger)L.gate_up.res_off atIndex:0];
                    else E.w(L.gate_up, 0);
                    E.b(x, 1); E.b(y, 2); E.p(gp, 3); E.b(lr, 4); E.w(L.router_bias, 5); E.p(dummy_slot, 6); E.b(y, 7);
                    E.tgs(TOP_K * FF / 8, 128);
                } else {
                    MoeParams dp{FF, FF, L.down.row_bytes(), rp_moe ? L.rp_exp_stride : L.down.row_bytes() * L.down.rows(), L.ffn_post_conv.off(), 0.4f, 0};
                    E.use(kname);
                    if (rp_moe) [E.e setBuffer:(m->streaming ? m->pinned_moe_buf : m->repack_buf) offset:(NSUInteger)L.down.rp_off atIndex:0];
                    else if (m->streaming) [E.e setBuffer:m->pinned_moe_buf offset:(NSUInteger)L.down.res_off atIndex:0];
                    else E.w(L.down, 0);
                    E.b(x, 1); E.b(y, 2); E.p(dp, 3); E.b(lr, 4); E.w(L.router_bias, 5); E.b(st, 6); E.b(x, 7);
                    [E.e setBuffer:m->weights offset:0 atIndex:8]; E.p(dummy_slot, 9);
                    const bool dn_wide = rp_moe && (l.down.t->type == GGUF_TYPE_TQ1_5);
                if (dn_wide) E.tgs(H / 32, 256);
                else E.tgs(H / 8, 128);
                }
            });
        };
        cold_type(GGUF_TYPE_Q4_K, false);
        cold_type(GGUF_TYPE_IQ2_XXS, false);
        cold_type(GGUF_TYPE_Q5_0, true);
        cold_type(GGUF_TYPE_Q2_0, true);
        cold_type(GGUF_TYPE_IQ4_NL, true);
        // batched lm_head at several batch sizes
        if (!m->stream_lm_head) {
            id<MTLBuffer> xb = buf(m, MAXB * 4 * H), yb = buf(m, (size_t)MAXB * INK_VOCAB);
            const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
            for (uint32_t L : {1u, 4u, 8u, 16u}) {
                char lbl[64]; snprintf(lbl, sizeof lbl, "lm_head %s_b L=%u", is_q6 ? "q6_K" : "mvs", L);
                run(lbl, (double)m->lm_head.t->size, 5, [&](Enc &E) {
                    MvsbParams pr{};
                    pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                    pr.cols = H; pr.row_bytes = m->lm_head.row_bytes(); pr.total_rows = (uint32_t)m->lm_head.rows();
                    pr.ep = 1; pr.L = L; pr.xts[0] = pr.xts[1] = pr.xts[2] = 4 * H; pr.yts = INK_VOCAB;
                    const uint32_t tg_rows = L <= 4 ? 16 : 8;
                    if (is_q6) {
                        E.use(L <= 4 ? @"lm_head_q6_K_b_4" : L <= 8 ? @"lm_head_q6_K_b_8" : @"lm_head_q6_K_b_16");
                        [E.e setBuffer:m->weights offset:0 atIndex:0];
                        E.b(xb, 1); E.b(yb, 2); E.b(part, 3); E.p(pr, 4);
                    } else {
                        E.use(L <= 4 ? @"mvs_b_4" : L <= 8 ? @"mvs_b_8" : @"mvs_b_16");
                        [E.e setBuffer:m->weights offset:0 atIndex:0];
                        for (int k = 1; k <= 3; k++) E.b(xb, k);
                        E.b(yb, 4); E.b(yb, 5); E.b(yb, 6); E.b(part, 7); E.p(pr, 8); E.b(yb, 9);
                    }
                    E.tgs(pr.total_rows / tg_rows, 128);
                });
            }
        }
        // MMA-tiled GEMM (prefill kernel) on lm_head at small token counts, vs the decode matvec above
        if (!m->stream_lm_head) {
            id<MTLBuffer> xb = buf(m, PB * 4 * H), yb = buf(m, (size_t)16 * INK_VOCAB);
            const bool is_q6 = m->lm_head.t->type == GGUF_TYPE_Q6_K;
            for (uint32_t L : {1u, 8u, 16u}) {
                char lbl[64]; snprintf(lbl, sizeof lbl, "lm_head MMA tiles L=%u", L);
                run(lbl, (double)m->lm_head.t->size, 5, [&](Enc &E) {
                    PsegParams pr{};
                    pr.nseg = 1; pr.seg[0] = Seg{0, (uint32_t)m->lm_head.rows(), 0, 0, m->lm_head.off()};
                    pr.cols = H; pr.row_bytes = m->lm_head.row_bytes(); pr.ntok = L; pr.yts = INK_VOCAB; pr.ep = 1;
                    pr.xts[0] = pr.xts[1] = pr.xts[2] = 4 * H;
                    E.use(pf_gemm(m, is_q6 ? @"pf_q6_K" : @"pf_q8"));
                    [E.e setBuffer:m->weights offset:0 atIndex:0];
                    for (int k = 1; k <= 3; k++) E.b(xb, k);
                    E.b(yb, 4); E.p(pr, 5);
                    [E.e dispatchThreadgroups:MTLSizeMake((pr.seg[0].rows + 63) / 64, (L + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
            }
        }
        std::vector<int> five = {0, 1, 2, 3, 4};
        run("mixk 5 blocks + norm (latency)", 7.0 * H * 4, 500, [&](Enc &E) { E.mixk(slots, five, x, &l.ffn_res_query, 1, y, false, -1, {&l.ffn_norm}); });
        return n > 0 ? (size_t)n : 0;
    }
}

// ------------------------------------------------------------------ Dynamic Q8 t32 LoRA adapters

namespace {

struct Q8Step4Host { __fp16 d[4][8]; uint32_t q[4][32][2]; };
struct Q8B32Host   { __fp16 d[32]; int8_t q[8][32][4]; };
static_assert(sizeof(Q8Step4Host) == 1088, "Q8Step4Host size");
static_assert(sizeof(Q8B32Host) == 1088, "Q8B32Host size");

static inline float lora_read_elem(uint32_t type, const uint8_t *row_ptr, uint32_t col) {
    if (type == GGUF_TYPE_F32) {
        float v; memcpy(&v, row_ptr + (size_t)col * 4u, 4u); return v;
    } else if (type == GGUF_TYPE_F16) {
        __fp16 h; memcpy(&h, row_ptr + (size_t)col * 2u, 2u); return (float)h;
    } else if (type == GGUF_TYPE_BF16) {
        uint16_t b; memcpy(&b, row_ptr + (size_t)col * 2u, 2u);
        uint32_t u = (uint32_t)b << 16; float v; memcpy(&v, &u, 4u); return v;
    } else if (type == GGUF_TYPE_Q8_0) {
        const uint8_t *blk = row_ptr + (size_t)(col >> 5) * 34u;
        __fp16 d; memcpy(&d, blk, 2u);
        int8_t q = (int8_t)blk[2u + (col & 31u)];
        return (float)d * (float)q;
    }
    return 0.f;
}

static void lora_dequant_matrix(const gguf_file &f, const gguf_tensor *t, uint32_t exp_idx,
                                uint32_t rows, uint32_t cols, bool transposed, float *out) {
    const uint64_t rb = gguf_row_bytes(t->type, t->ne[0]);
    const uint64_t exp_bytes = rb * t->ne[1];
    const uint8_t *base = f.base + t->offset + (uint64_t)exp_idx * exp_bytes;
    if (!transposed) {
        for (uint32_t r = 0; r < rows; r++) {
            const uint8_t *rp = base + (uint64_t)r * rb;
            for (uint32_t c = 0; c < cols; c++) out[(size_t)r * cols + c] = lora_read_elem(t->type, rp, c);
        }
    } else {
        for (uint32_t c = 0; c < cols; c++) {
            const uint8_t *rp = base + (uint64_t)c * rb;
            for (uint32_t r = 0; r < rows; r++) out[(size_t)r * cols + c] = lora_read_elem(t->type, rp, r);
        }
    }
}

static void lora_pack_a(const float *A, uint32_t rank, uint32_t cols, uint8_t *dst) {
    const uint32_t n4 = (rank + 3u) / 4u;
    const uint32_t nst = (cols + 255u) / 256u;
    auto *tiles = (Q8Step4Host *)dst;
    for (uint32_t g4 = 0; g4 < n4; g4++) {
        for (uint32_t st = 0; st < nst; st++) {
            Q8Step4Host &tl = tiles[(size_t)g4 * nst + st];
            memset(&tl, 0, sizeof tl);
            for (uint32_t rr = 0; rr < 4; rr++) {
                uint32_t r = g4 * 4u + rr;
                if (r >= rank) continue;
                const float *row = A + (size_t)r * cols;
                for (uint32_t bl = 0; bl < 8; bl++) {
                    uint32_t c0 = st * 256u + bl * 32u;
                    float vals[32];
                    float amax = 0.f;
                    for (uint32_t k = 0; k < 32; k++) {
                        float v = (c0 + k < cols) ? row[c0 + k] : 0.f;
                        vals[k] = v;
                        float av = fabsf(v);
                        if (av > amax) amax = av;
                    }
                    float d = amax / 127.f;
                    float inv = amax > 0.f ? (127.f / amax) : 0.f;
                    tl.d[rr][bl] = (__fp16)d;
                    for (uint32_t s4 = 0; s4 < 4; s4++) {
                        uint32_t lane = bl * 4u + s4;
                        int8_t qb[8];
                        for (uint32_t k = 0; k < 8; k++) {
                            int q = (int)lrintf(vals[s4 * 8u + k] * inv);
                            if (q > 127) q = 127; else if (q < -127) q = -127;
                            qb[k] = (int8_t)q;
                        }
                        uint32_t lo, hi;
                        memcpy(&lo, qb, 4); memcpy(&hi, qb + 4, 4);
                        tl.q[rr][lane][0] = lo; tl.q[rr][lane][1] = hi;
                    }
                }
            }
        }
    }
}

static void lora_pack_b(const float *B, uint32_t rows, uint32_t rank, float alpha_over_r, uint8_t *dst) {
    const uint32_t n_t32 = (rows + 31u) / 32u;
    const uint32_t r_blks = (rank + 31u) / 32u;
    auto *tiles = (Q8B32Host *)dst;
    for (uint32_t t32 = 0; t32 < n_t32; t32++) {
        for (uint32_t rb = 0; rb < r_blks; rb++) {
            Q8B32Host &tl = tiles[(size_t)t32 * r_blks + rb];
            memset(&tl, 0, sizeof tl);
            for (uint32_t lane = 0; lane < 32; lane++) {
                uint32_t row = t32 * 32u + lane;
                if (row >= rows) continue;
                const float *brow = B + (size_t)row * rank;
                float vals[32];
                float amax = 0.f;
                for (uint32_t k = 0; k < 32; k++) {
                    uint32_t rk = rb * 32u + k;
                    float v = (rk < rank) ? (brow[rk] * alpha_over_r) : 0.f;
                    vals[k] = v;
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                float d = amax / 127.f;
                float inv = amax > 0.f ? (127.f / amax) : 0.f;
                tl.d[lane] = (__fp16)d;
                for (uint32_t j = 0; j < 8; j++) {
                    for (uint32_t k = 0; k < 4; k++) {
                        int q = (int)lrintf(vals[j * 4u + k] * inv);
                        if (q > 127) q = 127; else if (q < -127) q = -127;
                        tl.q[j][lane][k] = (int8_t)q;
                    }
                }
            }
        }
    }
}

static bool lora_supported_type(uint32_t type) {
    return type == GGUF_TYPE_F32 || type == GGUF_TYPE_F16 || type == GGUF_TYPE_BF16 || type == GGUF_TYPE_Q8_0;
}

static float lora_find_alpha(const gguf_file &f, const char *base_name, float global_alpha, uint32_t rank) {
    char key[128];
    const char *sufs[2] = {".alpha", ".lora_alpha"};
    for (int s = 0; s < 2; s++) {
        snprintf(key, sizeof key, "%s%s", base_name, sufs[s]);
        const gguf_kv *kv = gguf_find_kv(&f, key);
        if (kv) {
            if (kv->type == 6 || kv->type == 12) return (float)kv->v.f;
            if (kv->type == 4 || kv->type == 5 || kv->type == 10 || kv->type == 11) return (float)kv->v.u;
        }
    }
    return global_alpha > 0.f ? global_alpha : (float)rank;
}

static bool lora_find_pair(const gguf_file &f, const char *base_w, const char *base_nw,
                           const gguf_tensor **ta, const gguf_tensor **tb, std::string &matched_base) {
    const char *bases[2] = {base_w, base_nw};
    for (int bi = 0; bi < 2; bi++) {
        char na[128], nb[128];
        snprintf(na, sizeof na, "%s.lora_a", bases[bi]);
        snprintf(nb, sizeof nb, "%s.lora_b", bases[bi]);
        const gguf_tensor *a = gguf_find(&f, na);
        const gguf_tensor *b = gguf_find(&f, nb);
        if (a && b) { *ta = a; *tb = b; matched_base = bases[bi]; return true; }
    }
    return false;
}

}  // namespace

ink_lora *ink_lora_open(ink_model *m, const char *gguf_path, char *err, size_t errlen) {
    if (!m || !gguf_path) { snprintf(err, errlen, "invalid arguments to ink_lora_open"); return nullptr; }
    gguf_file f{};
    if (gguf_open(&f, gguf_path, err, errlen) != 0) return nullptr;

    float global_alpha = 0.f;
    if (const gguf_kv *akv = gguf_find_kv(&f, "adapter.lora.alpha")) {
        if (akv->type == 6 || akv->type == 12) global_alpha = (float)akv->v.f;
        else global_alpha = (float)akv->v.u;
    }

    struct DenseJob {
        int layer, proj;
        uint32_t rank, rows, cols;
        bool b_transposed;
        float alpha_over_r;
        const gguf_tensor *ta, *tb;
        uint64_t a_off, b_off;
    };
    struct MoeJob {
        int layer, kind; // 0=gate, 1=up, 2=down, 3=fused_gu
        uint32_t rank, rows, cols;
        bool b_transposed;
        float alpha_over_r;
        const gguf_tensor *ta, *tb;
        uint64_t a_off, b_off, b2_off, a_stride, b_stride;
    };

    static const char *kDenseName[LP_COUNT] = {
        "attn_q", "attn_k", "attn_v", "attn_rel", "attn_gate",
        "attn_sink", "attn_k_conv_proj", "attn_v_conv_proj", "attn_output"
    };
    static const uint32_t kDenseCols[LP_COUNT] = {H, H, H, H, H, H, H, H, 3072};
    static const uint32_t kDenseRows[LP_COUNT] = {3072, 1024, 1024, 384, 3072, 24, 32, 32, H};

    ink_lora *lo = new ink_lora();
    lo->m = m;
    std::vector<DenseJob> djobs;
    std::vector<MoeJob> mjobs;
    uint64_t cursor = 0;

    auto fail = [&](const char *msg) -> ink_lora * {
        snprintf(err, errlen, "%s", msg);
        gguf_close(&f);
        delete lo;
        return nullptr;
    };

    for (int i = 0; i < N_LAYERS; i++) {
        // Dense attention projections
        for (int p = 0; p < LP_COUNT; p++) {
            char bw[96], bnw[96];
            snprintf(bw, sizeof bw, "blk.%d.%s.weight", i, kDenseName[p]);
            snprintf(bnw, sizeof bnw, "blk.%d.%s", i, kDenseName[p]);
            const gguf_tensor *ta = nullptr, *tb = nullptr;
            std::string mbase;
            if (!lora_find_pair(f, bw, bnw, &ta, &tb, mbase)) continue;
            if (!lora_supported_type(ta->type) || !lora_supported_type(tb->type))
                return fail("unsupported LoRA tensor dtype (expected F32/F16/BF16/Q8_0)");
            uint32_t cols = kDenseCols[p], rows = kDenseRows[p];
            if (ta->n_dims != 2 || ta->ne[0] != cols || ta->ne[1] == 0 || ta->ne[1] > 64) {
                snprintf(err, errlen, "%s: invalid shape [%llu, %llu] (expected [%u, 1..64])",
                         ta->name, (unsigned long long)ta->ne[0], (unsigned long long)ta->ne[1], cols);
                gguf_close(&f); delete lo; return nullptr;
            }
            uint32_t rank = (uint32_t)ta->ne[1];
            bool b_tr = false;
            if (tb->n_dims == 2 && tb->ne[0] == rank && tb->ne[1] == rows) b_tr = false;
            else if (tb->n_dims == 2 && tb->ne[0] == rows && tb->ne[1] == rank) b_tr = true;
            else {
                snprintf(err, errlen, "%s: invalid shape [%llu, %llu] (expected [%u, %u])",
                         tb->name, (unsigned long long)tb->ne[0], (unsigned long long)tb->ne[1], rank, rows);
                gguf_close(&f); delete lo; return nullptr;
            }
            uint32_t n4 = (rank + 3u) / 4u, nst = (cols + 255u) / 256u;
            uint32_t n_t32 = (rows + 31u) / 32u, r_blks = (rank + 31u) / 32u;
            uint64_t a_bytes = (uint64_t)n4 * nst * sizeof(Q8Step4Host);
            uint64_t b_bytes = (uint64_t)n_t32 * r_blks * sizeof(Q8B32Host);
            uint64_t a_off = align_up(cursor, 64); cursor = a_off + a_bytes;
            uint64_t b_off = align_up(cursor, 64); cursor = b_off + b_bytes;
            float alpha = lora_find_alpha(f, mbase.c_str(), global_alpha, rank);
            LoraDenseEntry &de = lo->L[i].d[p];
            de.rank = rank; de.r_pad4 = n4 * 4u; de.r_blks = r_blks;
            de.rows = rows; de.cols = cols; de.a_off = a_off; de.b_off = b_off;
            if (p < LP_OUT) lo->L[i].has_attn_in = true;
            lo->n_dense++;
            if (rank > lo->max_rank) lo->max_rank = rank;
            djobs.push_back(DenseJob{i, p, rank, rows, cols, b_tr, alpha / (float)rank, ta, tb, a_off, b_off});
        }

        // MoE projections: separate ffn_gate_exps / ffn_up_exps, or fused ffn_gate_up_exps, plus ffn_down_exps
        auto add_moe = [&](const char *name, int kind, uint32_t cols, uint32_t rows) -> bool {
            char bw[96], bnw[96];
            snprintf(bw, sizeof bw, "blk.%d.%s.weight", i, name);
            snprintf(bnw, sizeof bnw, "blk.%d.%s", i, name);
            const gguf_tensor *ta = nullptr, *tb = nullptr;
            std::string mbase;
            if (!lora_find_pair(f, bw, bnw, &ta, &tb, mbase)) return true;
            if (!lora_supported_type(ta->type) || !lora_supported_type(tb->type)) {
                snprintf(err, errlen, "%s: unsupported LoRA dtype", ta->name); return false;
            }
            if (ta->n_dims != 3 || ta->ne[0] != cols || ta->ne[1] == 0 || ta->ne[1] > 64 || ta->ne[2] != 128) {
                snprintf(err, errlen, "%s: invalid MoE shape [%llu, %llu, %llu]",
                         ta->name, (unsigned long long)ta->ne[0], (unsigned long long)ta->ne[1], (unsigned long long)ta->ne[2]);
                return false;
            }
            uint32_t rank = (uint32_t)ta->ne[1];
            bool b_tr = false;
            if (tb->n_dims == 3 && tb->ne[0] == rank && tb->ne[1] == rows && tb->ne[2] == 128) b_tr = false;
            else if (tb->n_dims == 3 && tb->ne[0] == rows && tb->ne[1] == rank && tb->ne[2] == 128) b_tr = true;
            else {
                snprintf(err, errlen, "%s: invalid MoE B shape [%llu, %llu, %llu]",
                         tb->name, (unsigned long long)tb->ne[0], (unsigned long long)tb->ne[1], (unsigned long long)tb->ne[2]);
                return false;
            }
            uint32_t n4 = (rank + 3u) / 4u, nst = (cols + 255u) / 256u;
            uint32_t r_blks = (rank + 31u) / 32u;
            uint32_t out_rows = (kind == 3) ? FF : rows;
            uint32_t n_t32 = (out_rows + 31u) / 32u;
            uint64_t a_stride = align_up((uint64_t)n4 * nst * sizeof(Q8Step4Host), 64);
            uint64_t b_stride = align_up((uint64_t)n_t32 * r_blks * sizeof(Q8B32Host), 64);
            uint64_t a_off = align_up(cursor, 64); cursor = a_off + 128ull * a_stride;
            uint64_t b_off = align_up(cursor, 64); cursor = b_off + 128ull * b_stride;
            uint64_t b2_off = 0;
            if (kind == 3) { b2_off = align_up(cursor, 64); cursor = b2_off + 128ull * b_stride; }
            float alpha = lora_find_alpha(f, mbase.c_str(), global_alpha, rank);
            if (kind == 0) {
                lo->L[i].gate = LoraMoeEntry{rank, n4 * 4u, r_blks, a_off, b_off, a_stride, b_stride};
                lo->has_moe_gu = true; lo->n_moe++;
            } else if (kind == 1) {
                lo->L[i].up = LoraMoeEntry{rank, n4 * 4u, r_blks, a_off, b_off, a_stride, b_stride};
                lo->has_moe_gu = true; lo->n_moe++;
            } else if (kind == 3) {
                lo->L[i].gate = LoraMoeEntry{rank, n4 * 4u, r_blks, a_off, b_off, a_stride, b_stride};
                lo->L[i].up   = LoraMoeEntry{rank, n4 * 4u, r_blks, a_off, b2_off, a_stride, b_stride};
                lo->has_moe_gu = true; lo->n_moe += 2;
            } else {
                lo->L[i].down = LoraMoeEntry{rank, n4 * 4u, r_blks, a_off, b_off, a_stride, b_stride};
                lo->has_moe_dn = true; lo->n_moe++;
            }
            if (rank > lo->max_rank) lo->max_rank = rank;
            mjobs.push_back(MoeJob{i, kind, rank, rows, cols, b_tr, alpha / (float)rank, ta, tb, a_off, b_off, b2_off, a_stride, b_stride});
            return true;
        };
        if (!add_moe("ffn_gate_exps", 0, H, FF)) { gguf_close(&f); delete lo; return nullptr; }
        if (!add_moe("ffn_up_exps", 1, H, FF)) { gguf_close(&f); delete lo; return nullptr; }
        if (!lo->L[i].gate.rank && !lo->L[i].up.rank) {
            if (!add_moe("ffn_gate_up_exps", 3, H, 2 * FF)) { gguf_close(&f); delete lo; return nullptr; }
        }
        if (!add_moe("ffn_down_exps", 2, FF, H)) { gguf_close(&f); delete lo; return nullptr; }
    }

    if (djobs.empty() && mjobs.empty())
        return fail("no Inkling 2 LoRA tensors found in GGUF (expected blk.<L>.<proj>.weight.lora_{a,b})");

    lo->total_bytes = (size_t)align_up(cursor, 4096);
    lo->buf = [m->dev newBufferWithLength:lo->total_bytes options:MTLResourceStorageModeShared];
    if (!lo->buf) return fail("cannot allocate Metal buffer for LoRA adapter");
    uint8_t *dst = (uint8_t *)lo->buf.contents;
    memset(dst, 0, lo->total_bytes);

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    if (!djobs.empty()) {
        const DenseJob *dj = djobs.data();
        const gguf_file *fp = &f;
        dispatch_apply(djobs.size(), q, ^(size_t idx) {
            const DenseJob &j = dj[idx];
            std::vector<float> A((size_t)j.rank * j.cols), B((size_t)j.rows * j.rank);
            lora_dequant_matrix(*fp, j.ta, 0, j.rank, j.cols, false, A.data());
            lora_dequant_matrix(*fp, j.tb, 0, j.rows, j.rank, j.b_transposed, B.data());
            lora_pack_a(A.data(), j.rank, j.cols, dst + j.a_off);
            lora_pack_b(B.data(), j.rows, j.rank, j.alpha_over_r, dst + j.b_off);
        });
    }
    if (!mjobs.empty()) {
        const gguf_file *fp = &f;
        for (const MoeJob &j : mjobs) {
            dispatch_apply(128, q, ^(size_t e) {
                std::vector<float> A((size_t)j.rank * j.cols), B((size_t)j.rows * j.rank);
                lora_dequant_matrix(*fp, j.ta, (uint32_t)e, j.rank, j.cols, false, A.data());
                lora_dequant_matrix(*fp, j.tb, (uint32_t)e, j.rows, j.rank, j.b_transposed, B.data());
                lora_pack_a(A.data(), j.rank, j.cols, dst + j.a_off + (uint64_t)e * j.a_stride);
                if (j.kind == 3) {
                    lora_pack_b(B.data(), FF, j.rank, j.alpha_over_r, dst + j.b_off + (uint64_t)e * j.b_stride);
                    lora_pack_b(B.data() + (size_t)FF * j.rank, FF, j.rank, j.alpha_over_r, dst + j.b2_off + (uint64_t)e * j.b_stride);
                } else {
                    lora_pack_b(B.data(), j.rows, j.rank, j.alpha_over_r, dst + j.b_off + (uint64_t)e * j.b_stride);
                }
            });
        }
    }

    gguf_close(&f);
    return lo;
}

void ink_lora_close(ink_lora *l) {
    if (!l) return;
    l->buf = nil;
    delete l;
}

size_t ink_lora_describe(const ink_lora *l, char *buf_out, size_t cap) {
    if (!l || !buf_out || cap == 0) return 0;
    int n = snprintf(buf_out, cap, "Q8-t32 r<=%u (%u dense, %u MoE tensors, %.1f MB)",
                     l->max_rank, l->n_dense, l->n_moe, (double)l->total_bytes / (1024.0 * 1024.0));
    return n > 0 ? (size_t)n : 0;
}

int ink_session_set_lora(ink_session *s, const ink_lora *l, float scale, char *err, size_t errlen) {
    if (!s) { if (err && errlen) snprintf(err, errlen, "null session"); return -1; }
    if (l && l->m != s->m) { if (err && errlen) snprintf(err, errlen, "LoRA model mismatch"); return -1; }
    s->lora = l;
    s->lora_scale = l ? scale : 1.f;
    if (l) {
        ensure_lora_scratch(s, l->has_moe_gu);
        refresh_res4(s);
    }
    return 0;
}


#ifdef INK_HEAD_PROBE
// Offline single-token decode only. Never compiled into the server or release CLI.
extern "C" float *ink_probe_heads(ink_session *s, int capture, int visit, int head, float scale) {
    if ((capture && visit == -2) || visit < -2 || visit >= (int)s->m->schedule.size() || head < 0 || head >= N_HEAD) return nullptr;
    s->capture_heads = capture;
    s->probe_visit = visit;
    s->probe_head = head;
    s->probe_scale = scale;
    return (float *)s->head_probe.contents;
}
#endif
