// ink engine: Inkling 2 Mini on Metal. Implements docs/INKLING.md for decode (one token
// per call), everything resident in RAM. The whole GGUF is one no-copy MTLBuffer; tensors
// are addressed by offset.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <algorithm>
#include <vector>

#include "gguf.h"
#include "ink.h"

static const char *kKernelSource =
#include "ink_kernels_metal.h"
    ;

namespace {

constexpr int H = 2304, N_LAYERS = 24, N_HEAD = 24, HEAD_DIM = 128, KV_DIM = 1024;
constexpr int LOOP_START = 6, LOOP_END = 18, LOOP_PASSES = 3, BLOCK = 6;
constexpr int FF = 1152, TOP_K = 8, WINDOW = 1024, VOCAB_REAL = 200058;
constexpr int N_VISITS = LOOP_START + (LOOP_END - LOOP_START) * LOOP_PASSES + (N_LAYERS - LOOP_END);
constexpr float QK_CLIP = 22.627416997969522f, REL_CLIP = 8.0f, LOG_FLOOR = 8192.f, LOG_ALPHA = 0.1f;

inline bool is_global(int i) { return i == 5 || i == 11 || i == 17 || i == 23; }

struct T {                        // a tensor in the mapped file
    const gguf_tensor *t = nullptr;
    uint64_t off() const { return t->offset; }
    uint64_t rows() const { return t->ne[1]; }
    uint64_t cols() const { return t->ne[0]; }
    uint64_t row_bytes() const { return gguf_row_bytes(t->type, t->ne[0]); }
};

struct Layer {
    T attn_res_query, attn_norm, q_inp_norm, k_inp_norm, v_inp_norm;
    T q, k, v, rel, gate, sink, k_conv, v_conv, k_conv_proj, v_conv_proj;
    T q_clip, rel_clip, rel_bias, out, attn_post_conv;
    T ffn_res_query, ffn_norm, router, router_bias, gate_up, down, ffn_post_conv;
    T loop_msg_query, ctrl_down[4], ctrl_gain[4], ctrl_forget[4];   // q, k, v, ffn
};

struct MixkParams { uint32_t nblk, nq, raw; int32_t write_slot; uint32_t has_norm, idx[11]; uint64_t norm_off[4]; uint32_t rinv_base, pad; };
struct NormsParams { uint64_t norm_off[4]; uint32_t row[4]; };
struct Seg { uint32_t row0, rows, in, out_off; uint64_t w_off; };
struct MvsParams { uint32_t nseg, cols, total_rows, ep; uint64_t row_bytes, ep_conv_off; float ep_scale; uint32_t pad; Seg seg[8]; };
struct CtrlParams { uint32_t nslot, pad; uint64_t down_off[4], gain_off[4], forget_off[4]; uint32_t xrow[4], mrow[4], orow[4], xinv[4], minv[4]; };
// rinv slots: inverse RMS of mix outputs (mixed rows 0-3, msgs rows 4-7, ffn mix 8, final 9)
constexpr uint32_t RI_MIXED = 0, RI_MSGS = 4, RI_FFN = 8, RI_OUT = 9;
struct QkvParams { uint32_t pos, is_global, slot; float tau, conv_scale; uint32_t pad; uint64_t qclip_off, relclip_off, relbias_off, kconv_off, vconv_off; };
struct Att2Params { uint32_t pos, slot_mod, lo, chunk, nchunks, pad[3]; };
constexpr uint32_t ATT_CHUNK = 128;
constexpr size_t INK_KV_BYTES = 4;   // must match kv_t in ink_kernels_metal.h
struct MoeParams { uint32_t ff, cols; uint64_t row_bytes, expert_stride, conv_off; float conv_scale; uint32_t pad; };

// proj buffer layout (floats), shared with qkv_post / attn_decode
constexpr uint32_t P_Q = 0, P_REL = 3072, P_GATE = 3456, P_SINK = 6528, P_K = 6552, P_V = 7576, P_DK = 8600, P_DV = 8632, P_END = 8664;

struct Visit { int layer, pass; };

}  // namespace

struct ink_model {
    gguf_file f;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> weights;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pso;
    Layer L[N_LAYERS];
    T embd, embd_norm, out_res_query, out_norm, lm_head;
    std::vector<Visit> schedule;
};

struct ink_session {
    ink_model *m;
    int max_ctx, pos;
    double gpu_seconds;
    id<MTLBuffer> hb[4];                       // rotating residual-stream buffers
    id<MTLBuffer> slots, mixed, msgs, xin, low, proj, qn, rel, o, resid, y, router, act, logits;
    id<MTLBuffer> rinv;
    id<MTLBuffer> att_scratch;                 // split-K partials [24][chunks][132]
    id<MTLBuffer> debug;                       // INK_DEBUG=1: residual stream after each visit [48][H]
    std::vector<id<MTLBuffer>> conv_state;     // per visit: [k 3x1024 | v 3x1024 | attn 3x2304 | ffn 3x2304]
    std::vector<id<MTLBuffer>> K, V;           // per visit
    // profiling (INK_PROFILE=1): GPU seconds and dispatch counts per kernel, summed over tokens
    NSMutableArray<id<MTLCounterSampleBuffer>> *samples;
    NSMutableDictionary<NSString *, NSNumber *> *prof_time, *prof_count;
    double prof_total;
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
    if (!want(m, m->embd, "token_embd.weight", Q8, {H, 201024}, err, errlen)) return false;
    if (!want(m, m->lm_head, "output.weight", Q8, {H, 201024}, err, errlen)) return false;
    if (!W(m->embd_norm, F32, "token_embd_norm.weight") || !W(m->out_res_query, F32, "output_res_query.weight") ||
        !W(m->out_norm, F32, "output_norm.weight")) return false;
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
              W(l.router, F32, "blk.%d.ffn_gate_inp.weight", i) && W(l.router_bias, F32, "blk.%d.exp_probs_b.bias", i) &&
              W(l.gate_up, ANY, "blk.%d.ffn_gate_up_exps.weight", i) && W(l.down, ANY, "blk.%d.ffn_down_exps.weight", i) &&
              W(l.ffn_post_conv, F32, "blk.%d.ffn_post_conv.weight", i);
        if (!ok) return false;
        if (l.gate_up.t->type != GGUF_TYPE_Q4_K || l.down.t->type != GGUF_TYPE_Q5_0) {
            snprintf(err, errlen, "blk.%d experts are %s/%s; this build supports Q4_K/Q5_0 (the Q4_K GGUF)", i,
                     gguf_type_name(l.gate_up.t->type), gguf_type_name(l.down.t->type));
            return false;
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
    for (int i = 0; i < LOOP_START; i++) m->schedule.push_back({i, 0});
    for (int p = 0; p < LOOP_PASSES; p++)
        for (int i = LOOP_START; i < LOOP_END; i++) m->schedule.push_back({i, p});
    for (int i = LOOP_END; i < N_LAYERS; i++) m->schedule.push_back({i, 0});
    return true;
}

static bool build_pipelines(ink_model *m, char *err, size_t errlen) {
    NSError *e = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [m->dev newLibraryWithSource:@(kKernelSource) options:opts error:&e];
    if (!lib) { snprintf(err, errlen, "Metal compile failed: %s", e.localizedDescription.UTF8String); return false; }
    m->pso = [NSMutableDictionary new];
    for (NSString *name in lib.functionNames) {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        id<MTLComputePipelineState> p = [m->dev newComputePipelineStateWithFunction:fn error:&e];
        if (!p) { snprintf(err, errlen, "pipeline %s: %s", name.UTF8String, e.localizedDescription.UTF8String); return false; }
        m->pso[name] = p;
    }
    return true;
}

ink_model *ink_model_open(const char *path, char *err, size_t errlen) {
    @autoreleasepool {
        ink_model *m = new ink_model();
        if (gguf_open(&m->f, path, err, errlen) != 0) { delete m; return nullptr; }
        if (!load_layout(m, err, errlen)) { ink_model_close(m); return nullptr; }
        m->dev = MTLCreateSystemDefaultDevice();
        if (!m->dev) { snprintf(err, errlen, "no Metal device"); ink_model_close(m); return nullptr; }
        size_t page = (size_t)getpagesize();
        size_t len = (m->f.size + page - 1) / page * page;
        m->weights = [m->dev newBufferWithBytesNoCopy:(void *)m->f.base length:len
                                              options:MTLResourceStorageModeShared deallocator:nil];
        if (!m->weights) { snprintf(err, errlen, "cannot wrap %zu-byte file as a Metal buffer", len); ink_model_close(m); return nullptr; }
        m->queue = [m->dev newCommandQueue];
        if (!build_pipelines(m, err, errlen)) { ink_model_close(m); return nullptr; }
        return m;
    }
}

void ink_model_close(ink_model *m) {
    if (!m) return;
    m->weights = nil;
    gguf_close(&m->f);
    delete m;
}

size_t ink_model_describe(const ink_model *m, char *out, size_t outlen) {
    uint64_t by_type[64] = {0};
    for (uint64_t i = 0; i < m->f.n_tensors; i++) {
        const gguf_tensor *t = &m->f.tensors[i];
        if (t->type < 64) by_type[t->type] += t->size;
    }
    int n = snprintf(out, outlen, "inkling2_loop: %llu tensors, %.2f GB mapped, %d layer visits, device %s\n",
                     (unsigned long long)m->f.n_tensors, m->f.size / 1e9, (int)m->schedule.size(), m->dev.name.UTF8String);
    for (int t = 0; t < 64 && n > 0 && (size_t)n < outlen; t++)
        if (by_type[t]) n += snprintf(out + n, outlen - n, "  %-8s %6.2f GB\n", gguf_type_name(t), by_type[t] / 1e9);
    return n > 0 ? (size_t)n : 0;
}

// ------------------------------------------------------------------ session

static id<MTLBuffer> buf(ink_model *m, size_t floats) {
    id<MTLBuffer> b = [m->dev newBufferWithLength:floats * 4 options:MTLResourceStorageModeShared];
    memset(b.contents, 0, floats * 4);
    return b;
}

ink_session *ink_session_new(ink_model *m, int max_ctx, char *err, size_t errlen) {
    if (max_ctx < 1) { snprintf(err, errlen, "max_ctx must be positive"); return nullptr; }
    ink_session *s = new ink_session();
    s->m = m;
    s->max_ctx = max_ctx;
    for (int k = 0; k < 4; k++) s->hb[k] = buf(m, H);
    s->slots = buf(m, 16 * H); s->mixed = buf(m, 4 * H); s->msgs = buf(m, 4 * H); s->xin = buf(m, 4 * H);
    s->low = buf(m, 4 * 64); s->proj = buf(m, P_END); s->qn = buf(m, 3072); s->rel = buf(m, 24 * 1024);
    s->o = buf(m, 3072); s->resid = buf(m, H); s->y = buf(m, 2 * H); s->router = buf(m, 128);
    s->act = buf(m, 8 * FF); s->logits = buf(m, INK_VOCAB);
    s->rinv = buf(m, 16);
    s->att_scratch = buf(m, (size_t)N_HEAD * ((max_ctx + ATT_CHUNK - 1) / ATT_CHUNK + 1) * 132);
    if (getenv("INK_DEBUG")) s->debug = buf(m, m->schedule.size() * H);
    for (size_t v = 0; v < m->schedule.size(); v++) {
        s->conv_state.push_back(buf(m, 3 * (2 * KV_DIM + 2 * H)));
        size_t slots = is_global(m->schedule[v].layer) ? (size_t)max_ctx : (size_t)WINDOW;
        s->K.push_back(buf(m, slots * KV_DIM * INK_KV_BYTES / 4));
        s->V.push_back(buf(m, slots * KV_DIM * INK_KV_BYTES / 4));
    }
    return s;
}

void ink_session_free(ink_session *s) { delete s; }

void ink_session_reset(ink_session *s) {
    s->pos = 0;
    for (id<MTLBuffer> b : s->conv_state) memset(b.contents, 0, b.length);
}

int ink_session_pos(const ink_session *s) { return s->pos; }
const float *ink_logits(const ink_session *s) { return (const float *)s->logits.contents; }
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

    void use(NSString *k) {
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
    void grid1(NSUInteger n, NSUInteger tg = 256) {
        [e dispatchThreadgroups:MTLSizeMake((n + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    void tgs(NSUInteger groups, NSUInteger threads) {
        [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void w(const T &t, int idx) { [e setBuffer:m->weights offset:t.off() atIndex:idx]; }
    void b(id<MTLBuffer> x, int idx, size_t off_floats = 0) { [e setBuffer:x offset:off_floats * 4 atIndex:idx]; }
    template <class P> void p(const P &v, int idx) { [e setBytes:&v length:sizeof v atIndex:idx]; }

    // Segmented Q8_0 matvec (see mvs_q8_0). Inputs x[0..2]; epilogue buffers optional.
    void mvs(const std::vector<std::pair<const T *, std::pair<uint32_t, uint32_t>>> &segs,   // tensor, (input, out_off)
             id<MTLBuffer> const x[3], const size_t xoff[3], id<MTLBuffer> y, size_t yoff, uint32_t ep = 0,
             const T *conv = nullptr, float scale = 0, id<MTLBuffer> state = nil, size_t soff = 0,
             id<MTLBuffer> resid = nil, id<MTLBuffer> yout = nil) {
        MvsParams pr{};
        uint32_t row = 0;
        for (auto &sg : segs) {
            const T &t = *sg.first;
            pr.seg[pr.nseg++] = Seg{row, (uint32_t)t.rows(), sg.second.first, sg.second.second, t.off()};
            row += (uint32_t)t.rows();
            pr.cols = (uint32_t)t.cols();
            pr.row_bytes = t.row_bytes();
        }
        pr.total_rows = row; pr.ep = ep; pr.ep_scale = scale;
        pr.ep_conv_off = conv ? conv->off() : 0;
        bool r4 = true;
        for (uint32_t k = 0; k < pr.nseg; k++) r4 &= pr.seg[k].rows % 4 == 0;
        use(r4 ? @"mvs_q8_0_r4" : @"mvs_q8_0_r1");
        [e setBuffer:m->weights offset:0 atIndex:0];
        for (int k = 0; k < 3; k++) b(x[k] ? x[k] : y, 1 + k, x[k] ? xoff[k] : 0);
        b(y, 4, yoff);
        b(state ? state : y, 5, soff); b(resid ? resid : y, 6); b(yout ? yout : y, 7);
        p(pr, 8);
        tgs((row / (r4 ? 4 : 1) + 3) / 4, 128);
    }
    id<MTLBuffer> rinv = nil;
    void mixk(id<MTLBuffer> slots, const std::vector<int> &idx, id<MTLBuffer> partial, const T *query, uint32_t nq,
              id<MTLBuffer> out, bool raw, int write_slot, std::initializer_list<const T *> norms, uint32_t rinv_base = 15) {
        MixkParams pr{(uint32_t)idx.size(), nq, raw ? 1u : 0u, write_slot, norms.size() ? 1u : 0u, {0}, {0}, rinv_base, 0};
        for (size_t k = 0; k < idx.size(); k++) pr.idx[k] = (uint32_t)idx[k];
        int k = 0;
        for (const T *n : norms) pr.norm_off[k++] = n->off();
        use(@"mixk");
        b(slots, 0); b(partial, 1);
        if (query) w(*query, 2); else b(partial, 2);
        b(out, 3); p(pr, 4);
        [e setBuffer:m->weights offset:0 atIndex:5];
        b(rinv, 6);
        tgs(nq, 768);
    }
    void norm_rows(id<MTLBuffer> x, std::initializer_list<std::pair<uint32_t, const T *>> rows) {
        NormsParams pr{};
        int k = 0;
        for (auto &r : rows) { pr.row[k] = r.first; pr.norm_off[k] = r.second->off(); k++; }
        use(@"norm_rows");
        b(x, 0); [e setBuffer:m->weights offset:0 atIndex:1]; p(pr, 2);
        tgs(k, 768);
    }
    void ctrl(const Layer &l, std::initializer_list<int> which, id<MTLBuffer> X, std::initializer_list<uint32_t> xrows,
              id<MTLBuffer> M, std::initializer_list<uint32_t> mrows, id<MTLBuffer> out, std::initializer_list<uint32_t> orows,
              id<MTLBuffer> low, std::initializer_list<uint32_t> xinv, std::initializer_list<uint32_t> minv) {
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
        use(@"ctrl_down");
        [e setBuffer:m->weights offset:0 atIndex:0]; b(X, 1); b(M, 2); b(low, 3); p(pr, 4); b(rinv, 5);
        tgs(pr.nslot * 64 / 4, 128);
        use(@"ctrl_up");
        [e setBuffer:m->weights offset:0 atIndex:0]; b(X, 1); b(M, 2); b(low, 3); b(out, 4); p(pr, 5);
        grid1(pr.nslot * H);
    }
};

}  // namespace

int ink_decode(ink_session *s, int32_t token, char *err, size_t errlen) {
    ink_model *m = s->m;
    if (token < 0 || token >= VOCAB_REAL) { snprintf(err, errlen, "token %d out of range", token); return -1; }
    if (s->pos >= s->max_ctx) { snprintf(err, errlen, "context full (%d)", s->max_ctx); return -1; }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        static const bool profiling = getenv("INK_PROFILE") != nullptr;
        Profiler prof;
        Enc E{m, nil, cb, nullptr};
        if (profiling) {
            if (!s->samples) {
                id<MTLCounterSet> ts = nil;
                for (id<MTLCounterSet> c in m->dev.counterSets) if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = c;
                MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
                d.counterSet = ts; d.storageMode = MTLStorageModeShared; d.sampleCount = 4096;
                NSError *e = nil;
                s->samples = [NSMutableArray new];
                for (int k = 0; k < 4; k++) {
                    id<MTLCounterSampleBuffer> sb = [m->dev newCounterSampleBufferWithDescriptor:d error:&e];
                    if (!sb) { snprintf(err, errlen, "no GPU timestamp counters: %s", e.localizedDescription.UTF8String); return -1; }
                    [s->samples addObject:sb];
                }
                s->prof_time = [NSMutableDictionary new]; s->prof_count = [NSMutableDictionary new];
            }
            prof.samples = s->samples;
            E.prof = &prof;
        } else {
            E.e = [cb computeCommandEncoder];
        }
        E.rinv = s->rinv;
        const uint32_t pos = (uint32_t)s->pos;
        const float sconv = 1.f / sqrtf(5.f), dconv = 1.f / sqrtf(9.f);

        // Residual-stream buffers rotate; the prelude output and the loop bank stay pinned.
        int cur = 0, prelude = -1, bankb = -1;
        auto next_h = [&]() { for (int k = 0; k < 4; k++) if (k != cur && k != prelude && k != bankb) return k; return -1; };

        E.use(@"embed_norm");
        uint32_t tok = (uint32_t)token;
        E.w(m->embd, 0); E.b(s->hb[cur], 1); E.p(tok, 2); E.w(m->embd_norm, 3);
        E.tgs(1, 768);

        std::vector<int> blocks, prelude_blocks, bank_blocks;
        int next_slot = 0;

        for (size_t vi = 0; vi < m->schedule.size(); vi++) {
            const int i = m->schedule[vi].layer, pass = m->schedule[vi].pass;
            const Layer &l = m->L[i];
            const bool global = is_global(i), bank = pass > 0;
            id<MTLBuffer> cs = s->conv_state[vi];
            const size_t s_a = 6 * KV_DIM, s_f = 6 * KV_DIM + 3 * H;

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
            const T *nq = global ? &l.q_inp_norm : &l.attn_norm, *nk = global ? &l.k_inp_norm : &l.attn_norm,
                    *nv = global ? &l.v_inp_norm : &l.attn_norm;
            if (bank) E.mixk(s->slots, blocks, h, i ? &l.attn_res_query : nullptr, global ? 3 : 1, s->mixed, i == 0, write_slot, {}, RI_MIXED);
            else if (global) E.mixk(s->slots, blocks, h, &l.attn_res_query, 3, s->mixed, false, write_slot, {nq, nk, nv}, RI_MIXED);
            else E.mixk(s->slots, blocks, h, i ? &l.attn_res_query : nullptr, 1, s->mixed, i == 0, write_slot, {nq}, RI_MIXED);
            if (write_slot >= 0) blocks.push_back(write_slot);

            id<MTLBuffer> xin[3];
            size_t xoff[3];
            if (bank) {
                E.mixk(s->slots, bank_blocks, s->hb[bankb], &l.loop_msg_query, 4, s->msgs, false, -1, {}, RI_MSGS);
                const uint32_t r1 = global ? 1u : 0u, r2 = global ? 2u : 0u;
                E.ctrl(l, {0, 1, 2}, s->mixed, {0, r1, r2}, s->msgs, {0, 1, 2}, s->xin, {0, 1, 2}, s->low,
                       {RI_MIXED, RI_MIXED + r1, RI_MIXED + r2}, {RI_MSGS, RI_MSGS + 1, RI_MSGS + 2});
                E.norm_rows(s->xin, {{0, nq}, {1, nk}, {2, nv}});
                for (int k = 0; k < 3; k++) { xin[k] = s->xin; xoff[k] = (size_t)k * H; }
            } else {
                for (int k = 0; k < 3; k++) { xin[k] = s->mixed; xoff[k] = global ? (size_t)k * H : 0; }
            }

            // projections, one dispatch
            if (global)
                E.mvs({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                       {&l.k, {1, P_K}}, {&l.v, {2, P_V}}, {&l.k_conv_proj, {1, P_DK}}, {&l.v_conv_proj, {2, P_DV}}},
                      xin, xoff, s->proj, 0);
            else
                E.mvs({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}},
                       {&l.k, {1, P_K}}, {&l.v, {2, P_V}}}, xin, xoff, s->proj, 0);

            // per-head norms, k/v convs, KV store, relative-bias table
            const float tau = global ? 1.f + LOG_ALPHA * logf(fmaxf((pos + 1) / LOG_FLOOR, 1.f)) : 1.f;
            QkvParams qp{pos, global ? 1u : 0u, global ? pos : pos % WINDOW, tau, global ? dconv : sconv, 0,
                         l.q_clip.off(), l.rel_clip.off(), l.rel_bias.off(), l.k_conv.off(), l.v_conv.off()};
            E.use(@"qkv_post");
            [E.e setBuffer:m->weights offset:0 atIndex:0];
            E.b(s->proj, 1); E.b(cs, 2); E.b(s->K[vi], 3); E.b(s->V[vi], 4); E.b(s->qn, 5); E.b(s->rel, 6); E.p(qp, 7);
            E.tgs(136, 32);

            // attention (split-K over chunks of keys, then combine with the sink and gate)
            {
                const uint32_t lo = global ? 0u : (pos >= (uint32_t)WINDOW ? pos - WINDOW + 1 : 0u);
                const uint32_t nkeys = pos + 1 - lo, nch = (nkeys + ATT_CHUNK - 1) / ATT_CHUNK;
                Att2Params ap{pos, global ? 0u : (uint32_t)WINDOW, lo, ATT_CHUNK, nch, {0, 0, 0}};
                E.use(@"attn_split");
                E.b(s->qn, 0); E.b(s->K[vi], 1); E.b(s->V[vi], 2); E.b(s->rel, 3); E.b(s->att_scratch, 4); E.p(ap, 5);
                [E.e dispatchThreadgroups:MTLSizeMake(8, nch, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
                E.use(@"attn_combine");
                E.b(s->att_scratch, 0); E.b(s->proj, 1); E.b(s->o, 2); E.p(ap, 3);
                E.tgs(N_HEAD, 32);
            }

            // output projection + post conv + residual (a block boundary starts a new partial sum)
            {
                id<MTLBuffer> xo[3] = {s->o, nil, nil};
                size_t xz[3] = {0, 0, 0};
                E.mvs({{&l.out, {0, 0}}}, xo, xz, s->resid, 0, write_slot >= 0 ? 3 : 2, &l.attn_post_conv, sconv,
                      cs, s_a, h, s->resid);
            }

            // FFN input: mix (+ norm), or mix + loop controller + norm
            id<MTLBuffer> ffn_in = s->y;
            size_t ffn_off = 0;
            if (bank) {
                E.mixk(s->slots, blocks, s->resid, &l.ffn_res_query, 1, s->y, false, -1, {}, RI_FFN);
                E.ctrl(l, {3}, s->y, {0}, s->msgs, {3}, s->y, {1}, s->low, {RI_FFN}, {RI_MSGS + 3});
                E.norm_rows(s->y, {{1, &l.ffn_norm}});
                ffn_off = H;
            } else {
                E.mixk(s->slots, blocks, s->resid, &l.ffn_res_query, 1, s->y, false, -1, {&l.ffn_norm});
            }

            // MoE: router, gate/up (+top-8, SwiGLU), down (+weights, post conv, residual)
            E.use(@"mv_f32");
            uint32_t rc[2] = {128, (uint32_t)H};
            E.w(l.router, 0); E.b(ffn_in, 1, ffn_off); E.b(s->router, 2); [E.e setBytes:rc length:sizeof rc atIndex:3];
            E.tgs(32, 128);
            MoeParams gp{FF, H, l.gate_up.row_bytes(), l.gate_up.row_bytes() * l.gate_up.rows(), 0, 0, 0};
            E.use(@"moe_gate_up_q4_K");
            E.w(l.gate_up, 0); E.b(ffn_in, 1, ffn_off); E.b(s->act, 2); E.p(gp, 3); E.b(s->router, 4); E.w(l.router_bias, 5);
            E.tgs(TOP_K * FF / 8, 128);
            const int nh = next_h();
            MoeParams dp{FF, FF, l.down.row_bytes(), l.down.row_bytes() * l.down.rows(), l.ffn_post_conv.off(), sconv, 0};
            E.use(@"moe_down_q5_0");
            E.w(l.down, 0); E.b(s->act, 1); E.b(s->hb[nh], 2); E.p(dp, 3); E.b(s->router, 4); E.w(l.router_bias, 5);
            E.b(cs, 6, s_f); E.b(s->resid, 7);
            [E.e setBuffer:m->weights offset:0 atIndex:8];
            E.tgs(H / 4, 128);
            cur = nh;
            static const int stop_after = getenv("INK_DEBUG_STOP") ? atoi(getenv("INK_DEBUG_STOP")) : -1;
            if (stop_after >= 0 && (int)vi == stop_after) break;
            if (s->debug) {
                E.use(@"copy_f32");
                uint32_t n = H;
                E.b(s->hb[cur], 0); E.b(s->debug, 1, vi * H); E.p(n, 2); E.grid1(H);
            }
        }

        // output: mix + norm, lm_head + softcap
        E.mixk(s->slots, blocks, s->hb[cur], &m->out_res_query, 1, s->y, false, -1, {&m->out_norm});
        {
            id<MTLBuffer> xo[3] = {s->y, nil, nil};
            size_t xz[3] = {0, 0, 0};
            E.mvs({{&m->lm_head, {0, 0}}}, xo, xz, s->logits, 0, 1);
        }

        [E.e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(err, errlen, "GPU error: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
            return -1;
        }
        s->gpu_seconds = cb.GPUEndTime - cb.GPUStartTime;
        if (E.prof && !prof.names.empty()) {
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
                double sec = ticks > 0 ? dt[k] / ticks * s->gpu_seconds : 0;
                s->prof_time[n] = @(s->prof_time[n].doubleValue + sec);
                s->prof_count[n] = @(s->prof_count[n].integerValue + 1);
            }
            s->prof_total += s->gpu_seconds;
        }
        s->pos++;
    }
    return 0;
}

// ------------------------------------------------------------------ microbenchmarks

size_t ink_microbench(ink_model *m, char *out, size_t outlen) {
    @autoreleasepool {
        id<MTLBuffer> x = buf(m, 8 * H), y = buf(m, INK_VOCAB), lg = buf(m, 128), st = buf(m, 3 * H), slots = buf(m, 16 * H);
        float *xf = (float *)x.contents;
        for (int i = 0; i < 8 * H; i++) xf[i] = sinf(i * 0.37f);
        for (int i = 0; i < 128; i++) ((float *)lg.contents)[i] = cosf(i * 1.3f);
        int n = 0;
        auto run = [&](const char *label, double bytes, int reps, auto encode) {
            id<MTLCommandBuffer> cb = [m->queue commandBuffer];
            Enc E{m, [cb computeCommandEncoder], cb, nullptr};
            E.rinv = lg;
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
        run("lm_head Q8_0 201024x2304", (double)m->lm_head.t->size, 20, [&](Enc &E) { E.mvs({{&m->lm_head, {0, 0}}}, xs, xz, y, 0, 1); });
        run("attn_q Q8_0 3072x2304", (double)l.q.t->size, 200, [&](Enc &E) { E.mvs({{&l.q, {0, 0}}}, xs, xz, y, 0); });
        double proj = (double)(l.q.t->size + l.rel.t->size + l.gate.t->size + l.sink.t->size + l.k.t->size + l.v.t->size);
        run("projections Q8_0 (6 segments)", proj, 200, [&](Enc &E) {
            E.mvs({{&l.q, {0, P_Q}}, {&l.rel, {0, P_REL}}, {&l.gate, {0, P_GATE}}, {&l.sink, {0, P_SINK}}, {&l.k, {1, P_K}}, {&l.v, {2, P_V}}}, xs, xz, y, 0);
        });
        double gu = 8.0 * l.gate_up.row_bytes() * l.gate_up.rows(), dn = 8.0 * l.down.row_bytes() * l.down.rows();
        // Cold expert kernels: every repetition uses another layer and different routing logits.
        std::vector<id<MTLBuffer>> lgs;
        for (int r = 0; r < 48; r++) {
            id<MTLBuffer> b2 = buf(m, 128);
            for (int i = 0; i < 128; i++) ((float *)b2.contents)[i] = sinf(i * 0.7f + r * 1.9f) * 3.f;
            lgs.push_back(b2);
        }
        int rep = 0;
        auto cold = [&](NSString *kname, bool down) {
            char lbl[96]; snprintf(lbl, sizeof lbl, "%s (cold)", kname.UTF8String);
            rep = 0;
            run(lbl, down ? dn : gu, 48, [&](Enc &E) {
                const Layer &L = m->L[rep % N_LAYERS];
                id<MTLBuffer> lr = lgs[rep++];
                if (!down) {
                    MoeParams gp{FF, H, L.gate_up.row_bytes(), L.gate_up.row_bytes() * L.gate_up.rows(), 0, 0, 0};
                    E.use(kname);
                    E.w(L.gate_up, 0); E.b(x, 1); E.b(y, 2); E.p(gp, 3); E.b(lr, 4); E.w(L.router_bias, 5);
                    E.tgs(TOP_K * FF / 8, 128);
                } else {
                    MoeParams dp{FF, FF, L.down.row_bytes(), L.down.row_bytes() * L.down.rows(), L.ffn_post_conv.off(), 0.4f, 0};
                    E.use(kname);
                    E.w(L.down, 0); E.b(x, 1); E.b(y, 2); E.p(dp, 3); E.b(lr, 4); E.w(L.router_bias, 5); E.b(st, 6); E.b(x, 7);
                    [E.e setBuffer:m->weights offset:0 atIndex:8];
                    E.tgs(H / 4, 128);
                }
            });
        };
        cold(@"moe_gate_up_q4_K", false);
        cold(@"moe_down_q5_0", true);
        std::vector<int> five = {0, 1, 2, 3, 4};
        run("mixk 5 blocks + norm (latency)", 7.0 * H * 4, 500, [&](Enc &E) { E.mixk(slots, five, x, &l.ffn_res_query, 1, y, false, -1, {&l.ffn_norm}); });
        return n > 0 ? (size_t)n : 0;
    }
}
