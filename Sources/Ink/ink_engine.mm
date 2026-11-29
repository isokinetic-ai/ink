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

struct MVParams { uint32_t rows, cols, total_rows, has_ids; uint64_t row_bytes, expert_stride; uint32_t x_stride, y_stride; };
struct RMSParams { uint32_t n, has_w, in_stride, out_stride; };
struct MixParams { uint32_t nblk, nq, H, idx[10]; };
struct ConvParams { uint32_t C, heads, has_dyn; float scale; };
struct HeadParams { uint32_t d, mode, has_gain; float threshold, tau; };
struct AttParams { uint32_t pos, slot_mod, window, lo; };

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
    id<MTLBuffer> h, hn, slots, prelude_h, bank_partial, mixed, msgs, xq, xk, xv, z, low, g, f;
    id<MTLBuffer> q, r, gate, sink, k, v, dynk, dynv, rel, o, a, resid, y, ffn_in, router, ids, wts;
    id<MTLBuffer> y13, act, zexp, moe, tmp, logits;
    std::vector<id<MTLBuffer>> conv_state;     // per visit: [k 3x1024 | v 3x1024 | attn 3x2304 | ffn 3x2304]
    std::vector<id<MTLBuffer>> K, V;           // per visit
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
    s->h = buf(m, H); s->hn = buf(m, H); s->slots = buf(m, 16 * H); s->prelude_h = buf(m, H); s->bank_partial = buf(m, H);
    s->mixed = buf(m, 4 * H); s->msgs = buf(m, 4 * H);
    s->xq = buf(m, H); s->xk = buf(m, H); s->xv = buf(m, H); s->z = buf(m, 2 * H); s->low = buf(m, 64);
    s->g = buf(m, H); s->f = buf(m, H);
    s->q = buf(m, 3072); s->r = buf(m, 384); s->gate = buf(m, 3072); s->sink = buf(m, 24);
    s->k = buf(m, KV_DIM); s->v = buf(m, KV_DIM); s->dynk = buf(m, 32); s->dynv = buf(m, 32);
    s->rel = buf(m, 24 * 1024); s->o = buf(m, 3072); s->a = buf(m, H); s->resid = buf(m, H); s->y = buf(m, H);
    s->ffn_in = buf(m, H); s->router = buf(m, 128); s->ids = buf(m, 8); s->wts = buf(m, 8);
    s->y13 = buf(m, 8 * 2304); s->act = buf(m, 8 * FF); s->zexp = buf(m, 8 * H); s->moe = buf(m, H); s->tmp = buf(m, H);
    s->logits = buf(m, INK_VOCAB);
    for (size_t v = 0; v < m->schedule.size(); v++) {
        s->conv_state.push_back(buf(m, 3 * (2 * KV_DIM + 2 * H)));
        size_t slots = is_global(m->schedule[v].layer) ? (size_t)max_ctx : (size_t)WINDOW;
        s->K.push_back(buf(m, slots * KV_DIM));
        s->V.push_back(buf(m, slots * KV_DIM));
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

// ------------------------------------------------------------------ encoding helpers

namespace {

struct Enc {
    ink_model *m;
    id<MTLComputeCommandEncoder> e;

    void use(NSString *k) { [e setComputePipelineState:m->pso[k]]; }
    void grid1(NSUInteger n, NSUInteger tg = 256) {
        [e dispatchThreadgroups:MTLSizeMake((n + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    void tgs(NSUInteger groups, NSUInteger threads) {
        [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void w(const T &t, int idx) { [e setBuffer:m->weights offset:t.off() atIndex:idx]; }
    void b(id<MTLBuffer> x, int idx, size_t off_floats = 0) { [e setBuffer:x offset:off_floats * 4 atIndex:idx]; }
    template <class P> void p(const P &v, int idx) { [e setBytes:&v length:sizeof v atIndex:idx]; }

    // y = W x (dense) for a 2D tensor; or per-slot experts when ids is set.
    void mv(const T &t, id<MTLBuffer> x, size_t xoff, id<MTLBuffer> y, size_t yoff,
            id<MTLBuffer> ids = nil, uint32_t slots = 1, uint32_t x_stride = 0, uint32_t y_stride = 0) {
        NSString *k = t.t->type == GGUF_TYPE_Q8_0 ? @"mv_q8_0" : t.t->type == GGUF_TYPE_Q4_K ? @"mv_q4_K"
                    : t.t->type == GGUF_TYPE_Q5_0 ? @"mv_q5_0" : @"mv_f32";
        use(k);
        MVParams pr{(uint32_t)t.rows(), (uint32_t)t.cols(), (uint32_t)t.rows() * slots, ids ? 1u : 0u,
                    t.row_bytes(), t.row_bytes() * t.rows(), x_stride, y_stride};
        w(t, 0); b(x, 1, xoff); b(y, 2, yoff); p(pr, 3); b(ids ? ids : y, 4);
        tgs((pr.total_rows + 3) / 4, 128);
    }
    void rms(id<MTLBuffer> x, size_t xoff, const T *wt, id<MTLBuffer> out, size_t ooff, uint32_t n = H) {
        use(@"rms");
        RMSParams pr{n, wt ? 1u : 0u, 0, 0};
        b(x, 0, xoff);
        if (wt) w(*wt, 1); else b(x, 1);
        b(out, 2, ooff); p(pr, 3);
        tgs(1, 256);
    }
    void mix(id<MTLBuffer> slots, const std::vector<int> &idx, id<MTLBuffer> partial, const T &query, uint32_t nq, id<MTLBuffer> out) {
        use(@"mix");
        MixParams pr{(uint32_t)idx.size(), nq, H, {0}};
        for (size_t i = 0; i < idx.size(); i++) pr.idx[i] = (uint32_t)idx[i];
        b(slots, 0); b(partial, 1); w(query, 2); b(out, 3); p(pr, 4);
        tgs(nq, 256);
    }
    void conv(id<MTLBuffer> x, const T &wt, id<MTLBuffer> state, size_t soff, id<MTLBuffer> dyn, id<MTLBuffer> out, uint32_t C, float scale) {
        use(@"conv_step");
        ConvParams pr{C, 8, dyn ? 1u : 0u, scale};
        b(x, 0); w(wt, 1); b(state, 2, soff); b(dyn ? dyn : x, 3); b(out, 4); p(pr, 5);
        grid1(C);
    }
    void head(id<MTLBuffer> x, const T *gain, uint32_t heads, uint32_t d, uint32_t mode, float threshold, float tau) {
        use(@"head_norm");
        HeadParams pr{d, mode, gain ? 1u : 0u, threshold, tau};
        b(x, 0);
        if (gain) w(*gain, 1); else b(x, 1);
        p(pr, 2);
        tgs(heads, 32);
    }
    void ew(NSString *k, std::initializer_list<id<MTLBuffer>> bufs, uint32_t n) {
        use(k);
        int i = 0;
        for (id<MTLBuffer> x : bufs) b(x, i++);
        p(n, i);
        grid1(n);
    }
};

}  // namespace

int ink_decode(ink_session *s, int32_t token, char *err, size_t errlen) {
    ink_model *m = s->m;
    if (token < 0 || token >= VOCAB_REAL) { snprintf(err, errlen, "token %d out of range", token); return -1; }
    if (s->pos >= s->max_ctx) { snprintf(err, errlen, "context full (%d)", s->max_ctx); return -1; }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        Enc E{m, [cb computeCommandEncoder]};
        const uint32_t pos = (uint32_t)s->pos;

        // h = RMSNorm(embed[token])
        E.use(@"embed_q8_0");
        uint32_t tok = (uint32_t)token, cols = H;
        E.w(m->embd, 0); E.b(s->tmp, 1); E.p(tok, 2); E.p(cols, 3); E.grid1(H);
        E.rms(s->tmp, 0, &m->embd_norm, s->h, 0);

        std::vector<int> blocks, prelude_blocks, bank_blocks;
        int next_slot = 0;
        bool have_prelude = false;
        const float sconv = 1.f / sqrtf(5.f), dconv = 1.f / sqrtf(9.f);

        for (size_t vi = 0; vi < m->schedule.size(); vi++) {
            const int i = m->schedule[vi].layer, pass = m->schedule[vi].pass;
            const Layer &l = m->L[i];
            const bool global = is_global(i);
            id<MTLBuffer> cs = s->conv_state[vi];
            const size_t s_k = 0, s_v = 3 * KV_DIM, s_a = 6 * KV_DIM, s_f = 6 * KV_DIM + 3 * H;

            if (i == LOOP_START && !have_prelude) {
                have_prelude = true;
                E.ew(@"copy", {s->h, s->prelude_h}, H);
                prelude_blocks = blocks;
            } else if (i == LOOP_START) {
                bank_blocks.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                E.rms(s->h, 0, nullptr, s->bank_partial, 0);
                E.ew(@"copy", {s->prelude_h, s->h}, H);
                blocks = prelude_blocks;
            }
            const bool bank = pass > 0;

            // attention inputs
            E.rms(s->h, 0, nullptr, s->hn, 0);
            id<MTLBuffer> xq = s->xq, xk = s->xk, xv = s->xv;
            if (i == 0) {
                E.ew(@"copy", {s->h, s->mixed}, H);
            } else {
                E.mix(s->slots, blocks, s->hn, l.attn_res_query, global ? 3 : 1, s->mixed);
            }
            if (bank) E.mix(s->slots, bank_blocks, s->bank_partial, l.loop_msg_query, 4, s->msgs);
            // Gather raw inputs into xq/xk/xv.
            auto row_copy = [&](size_t row, id<MTLBuffer> dst) {
                E.use(@"copy");
                uint32_t n = H;
                E.b(s->mixed, 0, row * H); E.b(dst, 1); E.p(n, 2); E.grid1(H);
            };
            row_copy(0, xq);
            row_copy(global ? 1 : 0, xk);
            row_copy(global ? 2 : 0, xv);
            if (bank) {
                // message rows: 0 q, 1 k, 2 v, 3 ffn
                for (int c = 0; c < 3; c++) {
                    id<MTLBuffer> x = c == 0 ? xq : c == 1 ? xk : xv;
                    E.rms(x, 0, nullptr, s->z, 0);
                    E.rms(s->msgs, (size_t)c * H, nullptr, s->z, H);
                    E.mv(l.ctrl_down[c], s->z, 0, s->low, 0);
                    E.mv(l.ctrl_gain[c], s->low, 0, s->g, 0);
                    E.mv(l.ctrl_forget[c], s->low, 0, s->f, 0);
                    E.use(@"ctrl_mix");
                    uint32_t n = H;
                    E.b(x, 0); E.b(s->msgs, 1, (size_t)c * H); E.b(s->g, 2); E.b(s->f, 3); E.b(s->tmp, 4); E.p(n, 5); E.grid1(H);
                    E.ew(@"copy", {s->tmp, x}, H);
                }
            }
            if (!global) {
                E.rms(xq, 0, &l.attn_norm, xq, 0);
                if (bank) { E.rms(xk, 0, &l.attn_norm, xk, 0); E.rms(xv, 0, &l.attn_norm, xv, 0); }
                else { xk = xq; xv = xq; }
            } else {
                E.rms(xq, 0, &l.q_inp_norm, xq, 0);
                E.rms(xk, 0, &l.k_inp_norm, xk, 0);
                E.rms(xv, 0, &l.v_inp_norm, xv, 0);
            }

            // projections
            E.mv(l.q, xq, 0, s->q, 0);
            E.mv(l.rel, xq, 0, s->r, 0);
            E.mv(l.gate, xq, 0, s->gate, 0);
            E.mv(l.sink, xq, 0, s->sink, 0);
            E.mv(l.k, xk, 0, s->k, 0);
            E.mv(l.v, xv, 0, s->v, 0);
            if (global) {
                E.mv(l.k_conv_proj, xk, 0, s->dynk, 0);
                E.mv(l.v_conv_proj, xv, 0, s->dynv, 0);
                E.conv(s->k, l.k_conv, cs, s_k, s->dynk, s->tmp, KV_DIM, dconv); E.ew(@"copy", {s->tmp, s->k}, KV_DIM);
                E.conv(s->v, l.v_conv, cs, s_v, s->dynv, s->tmp, KV_DIM, dconv); E.ew(@"copy", {s->tmp, s->v}, KV_DIM);
            } else {
                E.conv(s->k, l.k_conv, cs, s_k, nil, s->tmp, KV_DIM, sconv); E.ew(@"copy", {s->tmp, s->k}, KV_DIM);
                E.conv(s->v, l.v_conv, cs, s_v, nil, s->tmp, KV_DIM, sconv); E.ew(@"copy", {s->tmp, s->v}, KV_DIM);
            }
            const float tau = global ? 1.f + LOG_ALPHA * logf(fmaxf((pos + 1) / LOG_FLOOR, 1.f)) : 1.f;
            E.head(s->q, &l.q_clip, N_HEAD, HEAD_DIM, 0, QK_CLIP, tau);
            E.head(s->k, nullptr, 8, HEAD_DIM, 0, QK_CLIP, 1.f);
            E.head(s->v, nullptr, 8, HEAD_DIM, 1, 0, 1.f);
            E.head(s->r, &l.rel_clip, N_HEAD, 16, 0, REL_CLIP, tau);
            E.use(@"rel_table");
            E.b(s->r, 0); E.w(l.rel_bias, 1); E.b(s->rel, 2); E.grid1(24 * 1024);

            // attention
            AttParams ap{pos, global ? 0u : (uint32_t)WINDOW, global ? 0u : (uint32_t)WINDOW,
                         global ? 0u : (pos >= (uint32_t)WINDOW ? pos - WINDOW + 1 : 0u)};
            E.use(@"kv_store");
            E.b(s->k, 0); E.b(s->v, 1); E.b(s->K[vi], 2); E.b(s->V[vi], 3); E.p(ap, 4); E.grid1(KV_DIM);
            E.use(@"attn_decode");
            E.b(s->q, 0); E.b(s->K[vi], 1); E.b(s->V[vi], 2); E.b(s->rel, 3); E.b(s->sink, 4); E.b(s->o, 5); E.p(ap, 6);
            E.tgs(N_HEAD, 32);
            E.ew(@"gate_mul", {s->o, s->gate}, 3072);
            E.mv(l.out, s->o, 0, s->a, 0);
            E.conv(s->a, l.attn_post_conv, cs, s_a, nil, s->tmp, H, sconv);

            // residual and block boundary
            if (i % BLOCK == 0) {
                int slot = next_slot++;
                E.use(@"copy");
                uint32_t n = H;
                E.b(s->hn, 0); E.b(s->slots, 1, (size_t)slot * H); E.p(n, 2); E.grid1(H);
                blocks.push_back(slot);
                E.ew(@"copy", {s->tmp, s->resid}, H);
            } else {
                E.ew(@"add", {s->h, s->tmp, s->resid}, H);
            }

            // FFN input
            E.rms(s->resid, 0, nullptr, s->hn, 0);
            E.mix(s->slots, blocks, s->hn, l.ffn_res_query, 1, s->y);
            if (bank) {
                E.rms(s->y, 0, nullptr, s->z, 0);
                E.rms(s->msgs, 3 * H, nullptr, s->z, H);
                E.mv(l.ctrl_down[3], s->z, 0, s->low, 0);
                E.mv(l.ctrl_gain[3], s->low, 0, s->g, 0);
                E.mv(l.ctrl_forget[3], s->low, 0, s->f, 0);
                E.use(@"ctrl_mix");
                uint32_t n = H;
                E.b(s->y, 0); E.b(s->msgs, 1, 3 * H); E.b(s->g, 2); E.b(s->f, 3); E.b(s->tmp, 4); E.p(n, 5); E.grid1(H);
                E.ew(@"copy", {s->tmp, s->y}, H);
            }
            E.rms(s->y, 0, &l.ffn_norm, s->ffn_in, 0);

            // MoE
            E.mv(l.router, s->ffn_in, 0, s->router, 0);
            E.use(@"route_top8");
            E.b(s->router, 0); E.w(l.router_bias, 1); E.b(s->ids, 2); E.b(s->wts, 3); E.tgs(1, 32);
            E.mv(l.gate_up, s->ffn_in, 0, s->y13, 0, s->ids, TOP_K, 0, 2304);
            E.use(@"swiglu_capped");
            E.b(s->y13, 0); E.b(s->act, 1); E.grid1(TOP_K * FF);
            E.mv(l.down, s->act, 0, s->zexp, 0, s->ids, TOP_K, FF, H);
            E.use(@"moe_sum");
            E.b(s->zexp, 0); E.b(s->wts, 1); E.b(s->moe, 2); E.grid1(H);
            E.conv(s->moe, l.ffn_post_conv, cs, s_f, nil, s->tmp, H, sconv);
            E.ew(@"add", {s->resid, s->tmp, s->h}, H);
        }

        // output
        E.rms(s->h, 0, nullptr, s->hn, 0);
        E.mix(s->slots, blocks, s->hn, m->out_res_query, 1, s->y);
        E.rms(s->y, 0, &m->out_norm, s->tmp, 0);
        E.mv(m->lm_head, s->tmp, 0, s->logits, 0);
        E.use(@"final_logits");
        E.b(s->logits, 0); E.grid1(INK_VOCAB);

        [E.e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(err, errlen, "GPU error: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
            return -1;
        }
        s->gpu_seconds = cb.GPUEndTime - cb.GPUStartTime;
        s->pos++;
    }
    return 0;
}
