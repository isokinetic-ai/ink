// Metal source for ink, compiled at model open. Included by ink_engine.mm as a raw string.
// Activations are FP32; weights are dequantized on the fly from their GGUF blocks.
// Decode kernels are fused so one layer visit is ~9 dispatches (16 with a loop bank).
R"INKMETAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float EPS = 1e-6f;
constant uint H = 2304;

// KV cache element type. FP16 halves KV traffic but drifts from the FP32 reference by up to
// ~1 log-prob on some positions (amplified through 48 visits), so FP32 is the default.
// Keep INK_KV_BYTES in ink_engine.mm in sync.
typedef float kv_t;
typedef float4 kv4_t;

struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q5_0 { half d; uint8_t qh[4]; uint8_t qs[16]; };
struct block_q4_K { half d; half dmin; uint8_t scales[12]; uint8_t qs[128]; };

inline float softcap(float x, float c) { return tanh(x / c) * c; }
inline float sigm(float x) { return 1.f / (1.f + exp(-x)); }

// Row kernels use 768 threads (24 simdgroups), 3 of the 2304 elements per thread.
constant uint TGN = 768, PER = 3, NSG = 24;
// Threadgroup-wide sum. `scratch` holds NSG floats.
inline float tg_sum(float v, threadgroup float *scratch, uint sg, uint lane) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.f;
    for (uint k = 0; k < NSG; k++) t += scratch[k];
    return t;
}

// Router: sigmoid scores, top-8 by score + bias, weights = score / sum * 8. Every lane of
// the simdgroup gets the same ids and weights.
inline void top8(device const float *logits, device const float *bias, uint lane, thread uint *ids, thread float *w) {
    float sc[4], key[4];
    for (uint j = 0; j < 4; j++) {
        uint e = lane + 32 * j;
        sc[j] = sigm(logits[e]);
        key[j] = sc[j] + bias[e];
    }
    float total = 0.f;
    for (uint k = 0; k < 8; k++) {
        float best = -INFINITY; uint bj = 0;
        for (uint j = 0; j < 4; j++) if (key[j] > best) { best = key[j]; bj = j; }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float s = simd_sum((lane == win % 32) ? sc[win / 32] : 0.f);
        if (lane == win % 32) key[win / 32] = -INFINITY;
        ids[k] = win; w[k] = s; total += s;
    }
    float norm = 8.f / (total + 1e-20f);
    for (uint k = 0; k < 8; k++) w[k] *= norm;
}

// ---------------------------------------------------------------- embedding + norm
kernel void embed_norm(device const char *W [[buffer(0)]], device float *out [[buffer(1)]],
                       constant uint &tok [[buffer(2)]], device const float *nw [[buffer(3)]],
                       uint t [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    device const block_q8_0 *b = (device const block_q8_0 *)(W + ulong(tok) * (H / 32) * 34);
    float v[PER]; float ss = 0.f;
    for (uint k = 0; k < PER; k++) { uint i = t + TGN * k; v[k] = float(b[i / 32].d) * float(b[i / 32].qs[i % 32]); ss += v[k] * v[k]; }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    for (uint k = 0; k < PER; k++) { uint i = t + TGN * k; out[i] = v[k] * inv * nw[i]; }
}

// ---------------------------------------------------------------- attention-residual mix
// Sources: slots[idx[0..nblk-1]] then urms(partial). One threadgroup (768) per query row.
// raw: output = partial unchanged (layer 0). write_slot >= 0: store urms(partial) there.
// has_norm: apply RMSNorm with the weight at byte offset norm_off[q] of W to output row q.
struct MIXK { uint nblk; uint nq; uint raw; int write_slot; uint has_norm; uint idx[11]; ulong norm_off[4]; uint rinv_base; uint pad; };
kernel void mixk(device float *slots [[buffer(0)]], device const float *partial [[buffer(1)]],
                 device const float *query [[buffer(2)]], device float *out [[buffer(3)]],
                 constant MIXK &p [[buffer(4)]], device const char *W [[buffer(5)]], device float *rinv [[buffer(6)]],
                 uint q [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    threadgroup float part[NSG][11];
    float pv[PER]; float ss = 0.f;
    for (uint k = 0; k < PER; k++) { pv[k] = partial[t + TGN * k]; ss += pv[k] * pv[k]; }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    for (uint k = 0; k < PER; k++) pv[k] *= inv;
    if (p.write_slot >= 0 && q == 0)
        for (uint k = 0; k < PER; k++) slots[uint(p.write_slot) * H + t + TGN * k] = pv[k];
    float o[PER];
    if (p.raw) {
        for (uint k = 0; k < PER; k++) o[k] = partial[t + TGN * k];
    } else {
        uint ns = p.nblk + 1;
        device const float *qv = query + q * H;
        float acc[11];
        float sv[10][PER];
        for (uint s = 0; s < p.nblk; s++)
            for (uint k = 0; k < PER; k++) sv[s][k] = slots[p.idx[s] * H + t + TGN * k];
        for (uint s = 0; s < ns; s++) acc[s] = 0.f;
        for (uint k = 0; k < PER; k++) {
            float qi = qv[t + TGN * k];
            for (uint s = 0; s < p.nblk; s++) acc[s] += sv[s][k] * qi;
            acc[p.nblk] += pv[k] * qi;
        }
        for (uint s = 0; s < ns; s++) { float v = simd_sum(acc[s]); if (lane == 0) part[sg][s] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lg[11]; float mx = -INFINITY;
        for (uint s = 0; s < ns; s++) {
            float v = 0.f;
            for (uint k = 0; k < NSG; k++) v += part[k][s];
            lg[s] = v * rsqrt(float(H));
            mx = max(mx, lg[s]);
        }
        float den = 0.f;
        for (uint s = 0; s < ns; s++) { lg[s] = exp(lg[s] - mx); den += lg[s]; }
        for (uint k = 0; k < PER; k++) {
            float v = lg[p.nblk] * pv[k];
            for (uint s = 0; s < p.nblk; s++) v += lg[s] * sv[s][k];
            o[k] = v / den;
        }
    }
    float s2 = 0.f;
    for (uint k = 0; k < PER; k++) s2 += o[k] * o[k];
    float inv2 = rsqrt(tg_sum(s2, scratch, sg, lane) / float(H) + EPS);
    if (t == 0) rinv[p.rinv_base + q] = inv2;
    if (p.has_norm) {
        device const float *nw = (device const float *)(W + p.norm_off[q]);
        for (uint k = 0; k < PER; k++) o[k] *= inv2 * nw[t + TGN * k];
    }
    for (uint k = 0; k < PER; k++) out[q * H + t + TGN * k] = o[k];
}

// RMSNorm rows in place: row row[r] of x with the weight at byte offset norm_off[r] of W.
struct NORMS { ulong norm_off[4]; uint row[4]; };
kernel void norm_rows(device float *x [[buffer(0)]], device const char *W [[buffer(1)]], constant NORMS &p [[buffer(2)]],
                      uint r [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    device float *xr = x + p.row[r] * H;
    float v[PER]; float ss = 0.f;
    for (uint k = 0; k < PER; k++) { v[k] = xr[t + TGN * k]; ss += v[k] * v[k]; }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    device const float *nw = (device const float *)(W + p.norm_off[r]);
    for (uint k = 0; k < PER; k++) xr[t + TGN * k] = v[k] * inv * nw[t + TGN * k];
}

// ---------------------------------------------------------------- segmented Q8_0 matvec
// Several weight tensors with the same column count in one dispatch. Segment k covers rows
// [row0, row0 + rows) of the dispatch, reads input `in` (buffers 1-3) and writes y[out_off + r].
// Epilogues: 0 plain; 1 final logits (softcap 30, padded vocab -inf);
// 2/3 short conv (state at buffer 5, taps at ep_conv_off) then + resid (2) or alone (3) -> buffer 7.
struct SEG { uint row0; uint rows; uint in; uint out_off; ulong w_off; };
struct MVS { uint nseg; uint cols; uint total_rows; uint ep; ulong row_bytes; ulong ep_conv_off; float ep_scale; uint pad; SEG seg[8]; };

template <uint R>
kernel void mvs_q8_0(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                     device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                     device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                     device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                     constant MVS &p [[buffer(8)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tg * 4 + sg) * R;
    if (r0 >= p.total_rows) return;
    uint k = 0;
    while (k + 1 < p.nseg && r0 >= p.seg[k].row0 + p.seg[k].rows) k++;
    SEG s = p.seg[k];
    uint local0 = r0 - s.row0;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint nb = p.cols / 32, part = lane & 3;
    float acc[R];
    for (uint r = 0; r < R; r++) acc[r] = 0.f;
    device const char *wbase = W + s.w_off + ulong(local0) * p.row_bytes;
    for (uint ib = lane >> 2; ib < nb; ib += 8) {
        device const float4 *xv = (device const float4 *)(xs + ib * 32 + part * 8);
        float4 xa = xv[0], xb = xv[1];
        for (uint r = 0; r < R; r++) {
            device const block_q8_0 *bk = (device const block_q8_0 *)(wbase + ulong(r) * p.row_bytes) + ib;
            device const packed_char4 *qq = (device const packed_char4 *)(bk->qs + part * 8);
            acc[r] += float(bk->d) * (dot(float4(char4(qq[0])), xa) + dot(float4(char4(qq[1])), xb));
        }
    }
    for (uint r = 0; r < R; r++) {
        float v = simd_sum(acc[r]);
        if (lane != 0) continue;
        uint row = local0 + r;
        if (p.ep == 0) {
            y[s.out_off + row] = v;
        } else if (p.ep == 1) {
            y[row] = row < 200058 ? softcap(v, 30.f) : -INFINITY;
        } else {
            device const float *cw = (device const float *)(W + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
            state[row] = s1; state[H + row] = s2; state[2 * H + row] = v;
            float a = (c + v) * p.ep_scale;
            yout[row] = p.ep == 2 ? resid[row] + a : a;
        }
    }
}
template [[host_name("mvs_q8_0_r1")]] kernel void mvs_q8_0<1>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVS &, uint, uint, uint);
template [[host_name("mvs_q8_0_r4")]] kernel void mvs_q8_0<4>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVS &, uint, uint, uint);

// F32 matvec (router): y[r] = W[r] . x, one simdgroup per row.
kernel void mv_f32(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant uint2 &p [[buffer(3)]],    // rows, cols
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint r = tg * 4 + sg;
    if (r >= p.x) return;
    device const float4 *w = (device const float4 *)(W + ulong(r) * p.y * 4);
    device const float4 *xv = (device const float4 *)x;
    float s = 0.f;
    for (uint i = lane; i < p.y / 4; i += 32) s += dot(w[i], xv[i]);
    s = simd_sum(s);
    if (lane == 0) y[r] = s;
}

// ---------------------------------------------------------------- loop controllers
// ctrl_down: low[c][r] = W_c[r] . [urms(x_c), urms(m_c)]  (W_c: 64 x 4608 Q8_0). One simdgroup per row.
struct CTRL { uint nslot; uint pad; ulong down_off[4]; ulong gain_off[4]; ulong forget_off[4];
              uint xrow[4]; uint mrow[4]; uint orow[4]; uint xinv[4]; uint minv[4]; };
kernel void ctrl_down(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                      device const float *M [[buffer(2)]], device float *low [[buffer(3)]],
                      constant CTRL &p [[buffer(4)]], device const float *rinv [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint r = tg * 4 + sg;
    if (r >= 64 * p.nslot) return;
    uint c = r / 64, row = r % 64;
    device const float *x = X + p.xrow[c] * H, *m = M + p.mrow[c] * H;
    float ix = rinv[p.xinv[c]], im = rinv[p.minv[c]];
    device const block_q8_0 *b = (device const block_q8_0 *)(W + p.down_off[c] + ulong(row) * (2 * H / 32) * 34);
    uint part = lane & 3;
    float acc = 0.f;
    for (uint ib = lane >> 2; ib < 2 * H / 32; ib += 8) {
        bool first = ib < H / 32;
        device const float4 *xv = (device const float4 *)((first ? x + ib * 32 : m + (ib - H / 32) * 32) + part * 8);
        float sc = first ? ix : im;
        device const packed_char4 *qq = (device const packed_char4 *)(b[ib].qs + part * 8);
        acc += float(b[ib].d) * sc * (dot(float4(char4(qq[0])), xv[0]) + dot(float4(char4(qq[1])), xv[1]));
    }
    acc = simd_sum(acc);
    if (lane == 0) low[c * 64 + row] = acc;
}

// ctrl_up: out[orow_c][r] = (1 - tanh(F_c[r] . low_c)) * x_c[r] + tanh(G_c[r] . low_c) * m_c[r]. One thread per row.
kernel void ctrl_up(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                    device const float *M [[buffer(2)]], device const float *low [[buffer(3)]],
                    device float *out [[buffer(4)]], constant CTRL &p [[buffer(5)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid >= H * p.nslot) return;
    uint c = gid / H, r = gid % H;
    device const float *lc = low + c * 64;
    device const block_q8_0 *g = (device const block_q8_0 *)(W + p.gain_off[c] + ulong(r) * 68);
    device const block_q8_0 *f = (device const block_q8_0 *)(W + p.forget_off[c] + ulong(r) * 68);
    float sg = 0.f, sf = 0.f;
    for (uint ib = 0; ib < 2; ib++) {
        float tg = 0.f, tf = 0.f;
        for (uint j = 0; j < 32; j++) { tg += float(g[ib].qs[j]) * lc[ib * 32 + j]; tf += float(f[ib].qs[j]) * lc[ib * 32 + j]; }
        sg += tg * float(g[ib].d); sf += tf * float(f[ib].d);
    }
    float x = X[p.xrow[c] * H + r], m = M[p.mrow[c] * H + r];
    out[p.orow[c] * H + r] = (1.f - tanh(sf)) * x + tanh(sg) * m;
}

// ---------------------------------------------------------------- attention prologue
// One simdgroup per head-role: 0-23 q, 24-31 k, 32-39 v, 40-135 r (4 per head, 256 table entries each).
// Lane owns 4 of 128 dims.
// proj layout (floats): q 0, rel 3072, gate 3456, sink 6528, k 6552, v 7576, dynk 8600, dynv 8632.
struct QKV { uint pos; uint is_global; uint slot; float tau; float conv_scale; uint pad;
             ulong qclip_off, relclip_off, relbias_off, kconv_off, vconv_off; };
kernel void qkv_post(device const char *W [[buffer(0)]], device const float *proj [[buffer(1)]],
                     device float *state [[buffer(2)]], device kv_t *K [[buffer(3)]], device kv_t *V [[buffer(4)]],
                     device float *qout [[buffer(5)]], device float *rel [[buffer(6)]], constant QKV &p [[buffer(7)]],
                     uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const float QK_CLIP = 22.627416997969522f;
    const float tau = p.is_global ? 1.f + 0.1f * log(max(float(p.pos + 1) / 8192.f, 1.f)) : 1.f;
    if (h < 24) {
        device const float *g = (device const float *)(W + p.qclip_off) + h * 128;
        float4 v = *(device const float4 *)(proj + h * 128 + lane * 4) * *(device const float4 *)(g + lane * 4);
        float n = sqrt(simd_sum(dot(v, v)));
        v *= min(QK_CLIP / (n + 1e-6f), 1.f) * tau;
        *(device float4 *)(qout + h * 128 + lane * 4) = v;
    } else if (h < 40) {
        bool isk = h < 32;
        uint hk = h - (isk ? 24 : 32);
        device const float *src = proj + (isk ? 6552 : 7576);
        device const float *dyn = proj + (isk ? 8600 : 8632) + hk * 4;
        device const float *cw = (device const float *)(W + (isk ? p.kconv_off : p.vconv_off));
        device float *st = state + (isk ? 0 : 3 * 1024);
        float4 o;
        for (uint j = 0; j < 4; j++) {
            uint c = hk * 128 + lane * 4 + j;
            float s0 = st[c], s1 = st[1024 + c], s2 = st[2048 + c], xc = src[c];
            float y = cw[c * 4] * s0 + cw[c * 4 + 1] * s1 + cw[c * 4 + 2] * s2 + cw[c * 4 + 3] * xc;
            if (p.is_global) y += dyn[0] * xc + dyn[1] * s2 + dyn[2] * s1 + dyn[3] * s0;
            st[c] = s1; st[1024 + c] = s2; st[2048 + c] = xc;
            o[j] = (y + xc) * p.conv_scale;
        }
        float ss = simd_sum(dot(o, o));
        if (isk) o *= min(QK_CLIP / (sqrt(ss) + 1e-6f), 1.f);
        else o *= rsqrt(ss / 128.f + EPS);
        *(device kv4_t *)((isk ? K : V) + p.slot * 1024 + hk * 128 + lane * 4) = kv4_t(o);
    } else {
        uint hr = (h - 40) / 4, quarter = (h - 40) % 4;
        device const float *g = (device const float *)(W + p.relclip_off) + hr * 16;
        float v = lane < 16 ? proj[3072 + hr * 16 + lane] * g[lane] : 0.f;
        float n = sqrt(simd_sum(v * v));
        v *= min(8.f / (n + 1e-6f), 1.f) * tau;
        float r[16];
        for (uint k = 0; k < 16; k++) r[k] = simd_shuffle(v, ushort(k));
        device const float *rb = (device const float *)(W + p.relbias_off);
        for (uint e = quarter * 256 + lane; e < quarter * 256 + 256; e += 32) {
            float s = 0.f;
            for (uint k = 0; k < 16; k++) s += rb[e * 16 + k] * r[k];
            rel[hr * 1024 + e] = s;
        }
    }
}

// ---------------------------------------------------------------- attention (decode)
// Split-K decode attention. Threadgroup = one KV head x one chunk of keys, 3 simdgroups
// (the 3 query heads sharing that KV head). Each lane scores its own key; values are
// accumulated with lanes owning 4 dims. Partials go to scratch [head][chunk][130] = m, l, acc.
struct ATT2 { uint pos; uint slot_mod; uint lo; uint chunk; uint nchunks; uint pad[3]; };
kernel void attn_split(device const float *q [[buffer(0)]], device const kv_t *K [[buffer(1)]],
                       device const kv_t *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                       device float *scratch [[buffer(4)]], constant ATT2 &p [[buffer(5)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 qs[3][32];
    uint hk = tgp.x, c = tgp.y, h = hk * 3 + sg;
    qs[sg][lane] = *(device const float4 *)(q + h * 128 + lane * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(128.f);
    uint t0 = p.lo + c * p.chunk, t1 = min(t0 + p.chunk, p.pos + 1);
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint b = t0; b < t1; b += 32) {
        uint t = b + lane;
        bool valid = t < t1;
        float s = -INFINITY;
        if (valid) {
            uint slot = p.slot_mod ? t % p.slot_mod : t;
            device const kv4_t *kr = (device const kv4_t *)(K + slot * 1024 + hk * 128);
            float d4 = 0.f;
            for (uint i = 0; i < 32; i++) d4 += dot(qs[sg][i], float4(kr[i]));
            s = d4 * scale;
            uint d = p.pos - t;
            if (d < 1024) s += rel[h * 1024 + d];
        }
        float bm = simd_max(s);
        float mn = max(m, bm);
        float a = exp(m - mn);
        float pk = valid ? exp(s - mn) : 0.f;
        l = l * a + simd_sum(pk);
        acc *= a;
        uint nk = min(32u, t1 - b);
        for (uint kk = 0; kk < nk; kk++) {
            float w = simd_shuffle(pk, ushort(kk));
            uint tk = b + kk;
            uint slot = p.slot_mod ? tk % p.slot_mod : tk;
            acc += w * float4(*(device const kv4_t *)(V + slot * 1024 + hk * 128 + lane * 4));
        }
        m = mn;
    }
    device float *out = scratch + (h * p.nchunks + c) * 132;
    if (lane == 0) { out[0] = m; out[1] = l; }
    *(device float4 *)(out + 4 + lane * 4) = acc;
}

// Merge the chunks with the sink (logit sink[h], value zero), then gate: o = attn * sigmoid(gate).
kernel void attn_combine(device const float *scratch [[buffer(0)]], device const float *proj [[buffer(1)]],
                         device float *o [[buffer(2)]], constant ATT2 &p [[buffer(3)]],
                         uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float m = proj[6528 + h], l = 1.f;
    float4 acc = 0.f;
    for (uint c = 0; c < p.nchunks; c++) {
        device const float *pc = scratch + (h * p.nchunks + c) * 132;
        float mc = pc[0], lc = pc[1];
        float mn = max(m, mc);
        float a = exp(m - mn), b = exp(mc - mn);
        acc = acc * a + *(device const float4 *)(pc + 4 + lane * 4) * b;
        l = l * a + lc * b;
        m = mn;
    }
    float4 gate = *(device const float4 *)(proj + 3456 + h * 128 + lane * 4);
    *(device float4 *)(o + h * 128 + lane * 4) = acc / l / (1.f + exp(-gate));
}

// ---------------------------------------------------------------- MoE
// Gate/up (Q4_K, [gate rows | up rows]) with top-8 routing and the softcapped SwiGLU fused.
// Each simdgroup computes intermediate units j, j+1 for one expert slot.
struct MOE { uint ff; uint cols; ulong row_bytes; ulong expert_stride; ulong conv_off; float conv_scale; uint pad; };
// Gate/up: header as one uint4 load; lane covers 8 bytes (16 values); 2 superblocks per step.
// lane: half = lane / 16 picks the superblock of the pair, g = (lane / 4) % 4 the quarter, l0 = (lane % 4) * 8.
inline uchar kbyte(uint3 w, uint k) { return uchar((w[k / 4] >> (8 * (k % 4))) & 0xFF); }
template <uint UNITS>
kernel void moe_gate_up_q4_K_v2(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint unit = (tg * 4 + sg) * UNITS;
    if (unit >= 8 * p.ff) return;
    uint slot = unit / p.ff, j = unit % p.ff;
    uint ids[8]; float wts[8];
    top8(logits, bias, lane, ids, wts);
    device const char *We = W + ulong(ids[slot]) * p.expert_stride;
    uint half_ = lane >> 4, g = (lane >> 2) & 3, l0 = (lane & 3) * 8;
    uint j1 = 2 * g, j2 = 2 * g + 1;
    float acc[2 * UNITS];
    for (uint r = 0; r < 2 * UNITS; r++) acc[r] = 0.f;
    uint nsb = p.cols / 256;
    for (uint sb = half_; sb < nsb; sb += 2) {
        device const float *xb = x + sb * 256;
        float4 xl0 = *(device const float4 *)(xb + j1 * 32 + l0), xl1 = *(device const float4 *)(xb + j1 * 32 + l0 + 4);
        float4 xh0 = *(device const float4 *)(xb + j2 * 32 + l0), xh1 = *(device const float4 *)(xb + j2 * 32 + l0 + 4);
        float slo = dot(xl0 + xl1, float4(1.f)), shi = dot(xh0 + xh1, float4(1.f));
        for (uint r = 0; r < 2 * UNITS; r++) {
            uint row = r < UNITS ? j + r : p.ff + j + (r - UNITS);
            device const char *bk = We + ulong(row) * p.row_bytes + sb * 144;
            uint4 hd = *(device const uint4 *)bk;
            half2 dd = as_type<half2>(hd.x);
            uint3 q = hd.yzw;
            float sc1, m1, sc2, m2;
            if (g < 2) {
                sc1 = float(kbyte(q, j1) & 63); m1 = float(kbyte(q, j1 + 4) & 63);
                sc2 = float(kbyte(q, j2) & 63); m2 = float(kbyte(q, j2 + 4) & 63);
            } else {
                sc1 = float((kbyte(q, j1 + 4) & 0xF) | ((kbyte(q, j1 - 4) >> 6) << 4));
                m1  = float((kbyte(q, j1 + 4) >> 4) | ((kbyte(q, j1) >> 6) << 4));
                sc2 = float((kbyte(q, j2 + 4) & 0xF) | ((kbyte(q, j2 - 4) >> 6) << 4));
                m2  = float((kbyte(q, j2 + 4) >> 4) | ((kbyte(q, j2) >> 6) << 4));
            }
            uint2 qs = *(device const uint2 *)(bk + 16 + g * 32 + l0);
            uchar4 a = as_type<uchar4>(qs.x), b = as_type<uchar4>(qs.y);
            float lo = dot(float4(a & 0xF), xl0) + dot(float4(b & 0xF), xl1);
            float hi = dot(float4(a >> 4), xh0) + dot(float4(b >> 4), xh1);
            acc[r] += float(dd.x) * (sc1 * lo + sc2 * hi) - float(dd.y) * (m1 * slo + m2 * shi);
        }
    }
    for (uint r = 0; r < 2 * UNITS; r++) acc[r] = simd_sum(acc[r]);
    if (lane < UNITS) {
        float gt = acc[lane], up = acc[UNITS + lane];
        act[slot * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
    }
}
template [[host_name("moe_gate_up_q4_K")]] kernel void moe_gate_up_q4_K_v2<2>(device const char *, device const float *, device float *, constant MOE &, device const float *, device const float *, uint, uint, uint);


// Down (Q5_0) over all 8 slots, weighted, then the FFN post conv and the residual:
// h_out[row] = resid[row] + (conv(m) + m) * scale, m = sum_s w_s W2_{e_s}[row] . act[s].
kernel void moe_down_q5_0(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                          device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                          device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                          device float *state [[buffer(6)]], device const float *resid [[buffer(7)]],
                          device const char *Wall [[buffer(8)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg * 4 + sg;
    if (row >= H) return;
    uint ids[8]; float wts[8];
    top8(logits, bias, lane, ids, wts);
    uint nb = p.ff / 32, part = lane & 3, sh = part * 4;
    float total = 0.f;
    for (uint s = 0; s < 8; s++) {
        device const block_q5_0 *bk0 = (device const block_q5_0 *)(W + ulong(ids[s]) * p.expert_stride + ulong(row) * p.row_bytes);
        device const float *xs = act + s * p.ff;
        float acc = 0.f;
        for (uint ib = lane >> 2; ib < nb; ib += 8) {
            device const block_q5_0 *bk = bk0 + ib;
            uint qh = uint(bk->qh[0]) | (uint(bk->qh[1]) << 8) | (uint(bk->qh[2]) << 16) | (uint(bk->qh[3]) << 24);
            uchar4 q = uchar4(*(device const packed_uchar4 *)(bk->qs + sh));
            float4 lo = float4(float((q.x & 0xF) | (((qh >> (sh + 0)) & 1) << 4)), float((q.y & 0xF) | (((qh >> (sh + 1)) & 1) << 4)),
                               float((q.z & 0xF) | (((qh >> (sh + 2)) & 1) << 4)), float((q.w & 0xF) | (((qh >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi = float4(float((q.x >> 4) | (((qh >> (sh + 16)) & 1) << 4)), float((q.y >> 4) | (((qh >> (sh + 17)) & 1) << 4)),
                               float((q.z >> 4) | (((qh >> (sh + 18)) & 1) << 4)), float((q.w >> 4) | (((qh >> (sh + 19)) & 1) << 4))) - 16.f;
            acc += float(bk->d) * (dot(lo, *(device const float4 *)(xs + ib * 32 + sh)) + dot(hi, *(device const float4 *)(xs + ib * 32 + 16 + sh)));
        }
        total += wts[s] * simd_sum(acc);    // per-expert reduction first: matches the batched path bit for bit
    }
    if (lane == 0) {
        device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * total;
        state[row] = s1; state[H + row] = s2; state[2 * H + row] = total;
        hout[row] = resid[row] + (c + total) * p.conv_scale;
    }
}

// ================================================================ batched forward (L <= 16 tokens)
// Layouts: token t of a batch at row t; per-token strides are passed explicitly. The short
// convs run sequentially over the batch and record their inputs in a history buffer
// [3 + L][C] (3 rows of prior state, then each token's input) so a verify pass can roll back.
constant uint MAXL = 16;

kernel void embed_norm_b(device const char *W [[buffer(0)]], device float *out [[buffer(1)]],
                         device const uint *tok [[buffer(2)]], device const float *nw [[buffer(3)]],
                         uint tk [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    device const block_q8_0 *b = (device const block_q8_0 *)(W + ulong(tok[tk]) * (H / 32) * 34);
    float v[PER]; float ss = 0.f;
    for (uint k = 0; k < PER; k++) { uint i = t + TGN * k; v[k] = float(b[i / 32].d) * float(b[i / 32].qs[i % 32]); ss += v[k] * v[k]; }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    for (uint k = 0; k < PER; k++) { uint i = t + TGN * k; out[tk * H + i] = v[k] * inv * nw[i]; }
}

// mixk over a batch: grid (nq, L). Slots are [16][B][H]; partial rows [L][H]; out rows [L][4][H];
// rinv [L][16].
struct MIXB { uint nblk; uint nq; uint raw; int write_slot; uint has_norm; uint idx[11]; ulong norm_off[4]; uint rinv_base; uint B; };
kernel void mixk_b(device float *slots [[buffer(0)]], device const float *partial [[buffer(1)]],
                   device const float *query [[buffer(2)]], device float *out [[buffer(3)]],
                   constant MIXB &p [[buffer(4)]], device const char *W [[buffer(5)]], device float *rinv [[buffer(6)]],
                   uint2 tgp [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    threadgroup float part[NSG][11];
    uint q = tgp.x, tk = tgp.y, t = t2.x;
    device const float *pr = partial + tk * H;
    float pv[PER]; float ss = 0.f;
    for (uint k = 0; k < PER; k++) { pv[k] = pr[t + TGN * k]; ss += pv[k] * pv[k]; }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    for (uint k = 0; k < PER; k++) pv[k] *= inv;
    if (p.write_slot >= 0 && q == 0)
        for (uint k = 0; k < PER; k++) slots[(uint(p.write_slot) * p.B + tk) * H + t + TGN * k] = pv[k];
    float o[PER];
    if (p.raw) {
        for (uint k = 0; k < PER; k++) o[k] = pr[t + TGN * k];
    } else {
        uint ns = p.nblk + 1;
        device const float *qv = query + q * H;
        float acc[11];
        float sv[10][PER];
        for (uint s = 0; s < p.nblk; s++)
            for (uint k = 0; k < PER; k++) sv[s][k] = slots[(p.idx[s] * p.B + tk) * H + t + TGN * k];
        for (uint s = 0; s < ns; s++) acc[s] = 0.f;
        for (uint k = 0; k < PER; k++) {
            float qi = qv[t + TGN * k];
            for (uint s = 0; s < p.nblk; s++) acc[s] += sv[s][k] * qi;
            acc[p.nblk] += pv[k] * qi;
        }
        for (uint s = 0; s < ns; s++) { float v = simd_sum(acc[s]); if (lane == 0) part[sg][s] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lg[11]; float mx = -INFINITY;
        for (uint s = 0; s < ns; s++) {
            float v = 0.f;
            for (uint k = 0; k < NSG; k++) v += part[k][s];
            lg[s] = v * rsqrt(float(H));
            mx = max(mx, lg[s]);
        }
        float den = 0.f;
        for (uint s = 0; s < ns; s++) { lg[s] = exp(lg[s] - mx); den += lg[s]; }
        for (uint k = 0; k < PER; k++) {
            float v = lg[p.nblk] * pv[k];
            for (uint s = 0; s < p.nblk; s++) v += lg[s] * sv[s][k];
            o[k] = v / den;
        }
    }
    float s2 = 0.f;
    for (uint k = 0; k < PER; k++) s2 += o[k] * o[k];
    float inv2 = rsqrt(tg_sum(s2, scratch, sg, lane) / float(H) + EPS);
    if (t == 0) rinv[tk * 16 + p.rinv_base + q] = inv2;
    if (p.has_norm) {
        device const float *nw = (device const float *)(W + p.norm_off[q]);
        for (uint k = 0; k < PER; k++) o[k] *= inv2 * nw[t + TGN * k];
    }
    for (uint k = 0; k < PER; k++) out[(tk * 4 + q) * H + t + TGN * k] = o[k];
}

// RMSNorm rows in place over a batch: grid (rows, L); row r of token t is x[t * tstride + row[r] * H].
struct NORMSB { ulong norm_off[4]; uint row[4]; uint tstride; uint pad; };
kernel void norm_rows_b(device float *x [[buffer(0)]], device const char *W [[buffer(1)]], constant NORMSB &p [[buffer(2)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    uint t = t2.x;
    device float *xr = x + tgp.y * p.tstride + p.row[tgp.x] * H;
    float v[PER]; float ss = 0.f;
    for (uint k = 0; k < PER; k++) { v[k] = xr[t + TGN * k]; ss += v[k] * v[k]; }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    device const float *nw = (device const float *)(W + p.norm_off[tgp.x]);
    for (uint k = 0; k < PER; k++) xr[t + TGN * k] = v[k] * inv * nw[t + TGN * k];
}

// Loop controllers over a batch. Token strides: X xts, M mts, out ots (floats); rinv [L][16]; low [L][4][64].
struct CTRLB { uint nslot; uint pad; ulong down_off[4]; ulong gain_off[4]; ulong forget_off[4];
               uint xrow[4]; uint mrow[4]; uint orow[4]; uint xinv[4]; uint minv[4]; uint xts; uint mts; uint ots; uint pad2; };
kernel void ctrl_down_b(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                        device const float *M [[buffer(2)]], device float *low [[buffer(3)]],
                        constant CTRLB &p [[buffer(4)]], device const float *rinv [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint r = tgp.x * 4 + sg, tk = tgp.y;
    if (r >= 64 * p.nslot) return;
    uint c = r / 64, row = r % 64;
    device const float *x = X + tk * p.xts + p.xrow[c] * H, *m = M + tk * p.mts + p.mrow[c] * H;
    float ix = rinv[tk * 16 + p.xinv[c]], im = rinv[tk * 16 + p.minv[c]];
    device const block_q8_0 *b = (device const block_q8_0 *)(W + p.down_off[c] + ulong(row) * (2 * H / 32) * 34);
    uint part = lane & 3;
    float acc = 0.f;
    for (uint ib = lane >> 2; ib < 2 * H / 32; ib += 8) {
        bool first = ib < H / 32;
        device const float4 *xv = (device const float4 *)((first ? x + ib * 32 : m + (ib - H / 32) * 32) + part * 8);
        float sc = first ? ix : im;
        device const packed_char4 *qq = (device const packed_char4 *)(b[ib].qs + part * 8);
        acc += float(b[ib].d) * sc * (dot(float4(char4(qq[0])), xv[0]) + dot(float4(char4(qq[1])), xv[1]));
    }
    acc = simd_sum(acc);
    if (lane == 0) low[(tk * 4 + c) * 64 + row] = acc;
}
kernel void ctrl_up_b(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                      device const float *M [[buffer(2)]], device const float *low [[buffer(3)]],
                      device float *out [[buffer(4)]], constant CTRLB &p [[buffer(5)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= H * p.nslot) return;
    uint c = gid.x / H, r = gid.x % H, tk = gid.y;
    device const float *lc = low + (tk * 4 + c) * 64;
    device const block_q8_0 *g = (device const block_q8_0 *)(W + p.gain_off[c] + ulong(r) * 68);
    device const block_q8_0 *f = (device const block_q8_0 *)(W + p.forget_off[c] + ulong(r) * 68);
    float sg = 0.f, sf = 0.f;
    for (uint ib = 0; ib < 2; ib++) {
        float tg = 0.f, tf = 0.f;
        for (uint j = 0; j < 32; j++) { tg += float(g[ib].qs[j]) * lc[ib * 32 + j]; tf += float(f[ib].qs[j]) * lc[ib * 32 + j]; }
        sg += tg * float(g[ib].d); sf += tf * float(f[ib].d);
    }
    float x = X[tk * p.xts + p.xrow[c] * H + r], m = M[tk * p.mts + p.mrow[c] * H + r];
    out[tk * p.ots + p.orow[c] * H + r] = (1.f - tanh(sf)) * x + tanh(sg) * m;
}

// Segmented Q8_0 matmul over L tokens: each simdgroup does 4 rows x L tokens; the weight block is
// dequantized once and applied to every token. Epilogues as in mvs_q8_0, sequential over tokens,
// with the conv input history written to buffer 9.
struct MVSB { uint nseg; uint cols; uint total_rows; uint ep; ulong row_bytes; ulong ep_conv_off; float ep_scale; uint L;
              uint xts[3]; uint yts; uint pad[2]; SEG seg[8]; };
kernel void mvs_b(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                  device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                  device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                  device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                  constant MVSB &p [[buffer(8)]], device float *hist [[buffer(9)]],
                  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // Segments start on 16-row boundaries (host-aligned), so a threadgroup reads a single input,
    // staged through threadgroup memory 256 columns at a time. Each lane's accumulation order is the
    // same as mvs_q8_0, so results match the decode path bit for bit.
    threadgroup float4 xt[MAXL * 64];
    uint row_tg = tg * 16;
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0 + sg * 4;
    bool active = local0 < s.rows;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint xts = p.xts[s.in];
    uint part = lane & 3, L = p.L, nch = p.cols / 256;
    float acc[4][MAXL];
    for (uint r = 0; r < 4; r++) for (uint t = 0; t < MAXL; t++) acc[r][t] = 0.f;
    device const char *wbase = W + s.w_off + ulong(active ? local0 : 0) * p.row_bytes;
    for (uint ch = 0; ch < nch; ch++) {
        for (uint i = tid; i < L * 64; i += 128) {
            uint t = i / 64, c = i % 64;
            xt[i] = *(device const float4 *)(xs + t * xts + ch * 256 + c * 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            uint ib = ch * 8 + (lane >> 2);
            float4 wa[4], wb[4];
            float wd[4];
            for (uint r = 0; r < 4; r++) {
                device const block_q8_0 *bk = (device const block_q8_0 *)(wbase + ulong(r) * p.row_bytes) + ib;
                device const packed_char4 *qq = (device const packed_char4 *)(bk->qs + part * 8);
                wd[r] = float(bk->d);
                wa[r] = float4(char4(qq[0])); wb[r] = float4(char4(qq[1]));
            }
            uint xo = (lane >> 2) * 8 + part * 2;
            for (uint t = 0; t < L; t++) {
                float4 xa = xt[t * 64 + xo], xb = xt[t * 64 + xo + 1];
                for (uint r = 0; r < 4; r++) acc[r][t] += wd[r] * (dot(wa[r], xa) + dot(wb[r], xb));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    for (uint r = 0; r < 4; r++) {
        for (uint t = 0; t < L; t++) acc[r][t] = simd_sum(acc[r][t]);
        if (lane != 0) continue;
        uint row = local0 + r;
        if (p.ep == 0) {
            for (uint t = 0; t < L; t++) y[t * p.yts + s.out_off + row] = acc[r][t];
        } else if (p.ep == 1) {
            for (uint t = 0; t < L; t++) y[t * 201024 + row] = row < 200058 ? softcap(acc[r][t], 30.f) : -INFINITY;
        } else {
            device const float *cw = (device const float *)(W + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            hist[row] = s0; hist[H + row] = s1; hist[2 * H + row] = s2;
            for (uint t = 0; t < L; t++) {
                float v = acc[r][t];
                float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
                s0 = s1; s1 = s2; s2 = v;
                hist[(3 + t) * H + row] = v;
                float a = (c + v) * p.ep_scale;
                yout[t * H + row] = p.ep == 2 ? resid[t * H + row] + a : a;
            }
            state[row] = s0; state[H + row] = s1; state[2 * H + row] = s2;
        }
    }
}

// F32 matvec over L tokens (router): y[t][r] = W[r] . x[t]; x token stride xts.
kernel void mv_f32_b(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],    // rows, cols, L, xts
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint r = tg * 4 + sg;
    if (r >= p.x) return;
    device const float4 *w = (device const float4 *)(W + ulong(r) * p.y * 4);
    float acc[MAXL];
    for (uint t = 0; t < MAXL; t++) acc[t] = 0.f;
    for (uint i = lane; i < p.y / 4; i += 32) {
        float4 wv = w[i];
        for (uint t = 0; t < p.z; t++) acc[t] += dot(wv, *(device const float4 *)(x + t * p.w + i * 4));
    }
    for (uint t = 0; t < p.z; t++) { float v = simd_sum(acc[t]); if (lane == 0) y[t * p.x + r] = v; }
}

// Attention prologue over L tokens: k/v convs run sequentially over the batch (history recorded).
struct QKVB { uint pos; uint is_global; uint ring; uint L; float conv_scale; uint pad;
              ulong qclip_off, relclip_off, relbias_off, kconv_off, vconv_off; };
kernel void qkv_post_b(device const char *W [[buffer(0)]], device const float *proj [[buffer(1)]],
                       device float *state [[buffer(2)]], device kv_t *K [[buffer(3)]], device kv_t *V [[buffer(4)]],
                       device float *qout [[buffer(5)]], device float *rel [[buffer(6)]], constant QKVB &p [[buffer(7)]],
                       device float *hist [[buffer(8)]],
                       uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const float QK_CLIP = 22.627416997969522f;
    const uint PS = 8664;   // proj stride per token
    if (h < 24 || h >= 40) {
        for (uint t = 0; t < p.L; t++) {
            float tau = p.is_global ? 1.f + 0.1f * log(max(float(p.pos + t + 1) / 8192.f, 1.f)) : 1.f;
            device const float *pj = proj + t * PS;
            if (h < 24) {
                device const float *g = (device const float *)(W + p.qclip_off) + h * 128;
                float4 v = *(device const float4 *)(pj + h * 128 + lane * 4) * *(device const float4 *)(g + lane * 4);
                float n = sqrt(simd_sum(dot(v, v)));
                v *= min(QK_CLIP / (n + 1e-6f), 1.f) * tau;
                *(device float4 *)(qout + t * 3072 + h * 128 + lane * 4) = v;
            } else {
                uint hr = (h - 40) / 4, quarter = (h - 40) % 4;
                device const float *g = (device const float *)(W + p.relclip_off) + hr * 16;
                float v = lane < 16 ? pj[3072 + hr * 16 + lane] * g[lane] : 0.f;
                float n = sqrt(simd_sum(v * v));
                v *= min(8.f / (n + 1e-6f), 1.f) * tau;
                float r[16];
                for (uint k = 0; k < 16; k++) r[k] = simd_shuffle(v, ushort(k));
                device const float *rb = (device const float *)(W + p.relbias_off);
                for (uint e = quarter * 256 + lane; e < quarter * 256 + 256; e += 32) {
                    float s = 0.f;
                    for (uint k = 0; k < 16; k++) s += rb[e * 16 + k] * r[k];
                    rel[t * 24 * 1024 + hr * 1024 + e] = s;
                }
            }
        }
        return;
    }
    bool isk = h < 32;
    uint hk = h - (isk ? 24 : 32);
    device const float *cw = (device const float *)(W + (isk ? p.kconv_off : p.vconv_off));
    device float *st = state + (isk ? 0 : 3 * 1024);
    device float *hs = hist + (isk ? 0 : (3 + p.L) * 1024);
    float s0[4], s1[4], s2[4];
    for (uint j = 0; j < 4; j++) {
        uint c = hk * 128 + lane * 4 + j;
        s0[j] = st[c]; s1[j] = st[1024 + c]; s2[j] = st[2048 + c];
        hs[c] = s0[j]; hs[1024 + c] = s1[j]; hs[2048 + c] = s2[j];
    }
    for (uint t = 0; t < p.L; t++) {
        device const float *pj = proj + t * PS;
        device const float *src = pj + (isk ? 6552 : 7576);
        device const float *dyn = pj + (isk ? 8600 : 8632) + hk * 4;
        float4 o;
        for (uint j = 0; j < 4; j++) {
            uint c = hk * 128 + lane * 4 + j;
            float xc = src[c];
            float y = cw[c * 4] * s0[j] + cw[c * 4 + 1] * s1[j] + cw[c * 4 + 2] * s2[j] + cw[c * 4 + 3] * xc;
            if (p.is_global) y += dyn[0] * xc + dyn[1] * s2[j] + dyn[2] * s1[j] + dyn[3] * s0[j];
            s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = xc;
            hs[(3 + t) * 1024 + c] = xc;
            o[j] = (y + xc) * p.conv_scale;
        }
        float ss = simd_sum(dot(o, o));
        if (isk) o *= min(QK_CLIP / (sqrt(ss) + 1e-6f), 1.f);
        else o *= rsqrt(ss / 128.f + EPS);
        uint slot = p.is_global ? p.pos + t : (p.pos + t) % p.ring;
        *(device kv4_t *)((isk ? K : V) + slot * 1024 + hk * 128 + lane * 4) = kv4_t(o);
    }
    for (uint j = 0; j < 4; j++) {
        uint c = hk * 128 + lane * 4 + j;
        st[c] = s0[j]; st[1024 + c] = s1[j]; st[2048 + c] = s2[j];
    }
}

// Split-K attention over L query tokens: grid (8 KV heads, chunks, L). Query t sits at pos + t.
struct ATTB { uint pos; uint slot_mod; uint chunk; uint nchunks; uint is_global; uint pad[3]; };
kernel void attn_split_b(device const float *q [[buffer(0)]], device const kv_t *K [[buffer(1)]],
                         device const kv_t *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                         device float *scratch [[buffer(4)]], constant ATTB &p [[buffer(5)]],
                         uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 qs[3][32];
    uint hk = tgp.x, c = tgp.y, tq = tgp.z, h = hk * 3 + sg;
    uint qpos = p.pos + tq;
    qs[sg][lane] = *(device const float4 *)(q + tq * 3072 + h * 128 + lane * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(128.f);
    uint lo = p.is_global ? 0u : (qpos >= 1023u ? qpos - 1023u : 0u);
    uint t0 = lo + c * p.chunk, t1 = min(t0 + p.chunk, qpos + 1);
    device const float *relq = rel + tq * 24 * 1024 + h * 1024;
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint b = t0; b < t1; b += 32) {
        uint t = b + lane;
        bool valid = t < t1;
        float s = -INFINITY;
        if (valid) {
            uint slot = p.slot_mod ? t % p.slot_mod : t;
            device const kv4_t *kr = (device const kv4_t *)(K + slot * 1024 + hk * 128);
            float d4 = 0.f;
            for (uint i = 0; i < 32; i++) d4 += dot(qs[sg][i], float4(kr[i]));
            s = d4 * scale;
            uint d = qpos - t;
            if (d < 1024) s += relq[d];
        }
        float bm = simd_max(s);
        float mn = max(m, bm);
        float a = exp(m - mn);
        float pk = valid ? exp(s - mn) : 0.f;
        l = l * a + simd_sum(pk);
        acc *= a;
        uint nk = min(32u, t1 - b);
        for (uint kk = 0; kk < nk; kk++) {
            float w = simd_shuffle(pk, ushort(kk));
            uint tk = b + kk;
            uint slot = p.slot_mod ? tk % p.slot_mod : tk;
            acc += w * float4(*(device const kv4_t *)(V + slot * 1024 + hk * 128 + lane * 4));
        }
        m = mn;
    }
    device float *out = scratch + ((tq * 24 + h) * p.nchunks + c) * 132;
    if (lane == 0) { out[0] = m; out[1] = l; }
    *(device float4 *)(out + 4 + lane * 4) = acc;
}

kernel void attn_combine_b(device const float *scratch [[buffer(0)]], device const float *proj [[buffer(1)]],
                           device float *o [[buffer(2)]], constant ATTB &p [[buffer(3)]],
                           uint2 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = tgp.x, tq = tgp.y;
    device const float *pj = proj + tq * 8664;
    float m = pj[6528 + h], l = 1.f;
    float4 acc = 0.f;
    for (uint c = 0; c < p.nchunks; c++) {
        device const float *pc = scratch + ((tq * 24 + h) * p.nchunks + c) * 132;
        float mc = pc[0], lc = pc[1];
        if (lc == 0.f) continue;   // empty chunk for an early query
        float mn = max(m, mc);
        float a = exp(m - mn), b = exp(mc - mn);
        acc = acc * a + *(device const float4 *)(pc + 4 + lane * 4) * b;
        l = l * a + lc * b;
        m = mn;
    }
    float4 gate = *(device const float4 *)(pj + 3456 + h * 128 + lane * 4);
    *(device float4 *)(o + tq * 3072 + h * 128 + lane * 4) = acc / l / (1.f + exp(-gate));
}

// Routing for a batch, grouped by expert. One threadgroup, one simdgroup per token.
// Outputs: ids/wts [L][8]; per-expert assignment lists (t * 8 + k) in counts[128], lists[128][128];
// active experts in active[0..n) with n in active[128].
kernel void route_group_b(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                          device uint *ids [[buffer(2)]], device float *wts [[buffer(3)]],
                          device uint *counts [[buffer(4)]], device uint *lists [[buffer(5)]],
                          device uint *active [[buffer(6)]], constant uint &L [[buffer(7)]],
                          uint t [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tids[MAXL * 8];
    threadgroup uint cnt[128];
    if (sg < L) {
        uint i[8]; float w[8];
        top8(logits + sg * 128, bias, lane, i, w);
        if (lane < 8) { tids[sg * 8 + lane] = i[lane]; ids[sg * 8 + lane] = i[lane]; wts[sg * 8 + lane] = w[lane]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) {
        uint n = 0;
        for (uint a = 0; a < L * 8; a++) if (tids[a] == t) lists[t * 128 + n++] = a;
        counts[t] = n;
        cnt[t] = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint n = 0;
        for (uint e = 0; e < 128; e++) if (cnt[e]) active[n++] = e;
        active[128] = n;
    }
}

// Grouped gate/up: grid (active slot, FF / 8). Each simdgroup does units j, j+1 of one expert for
// every assignment routed to it. act[(t * 8 + k) * FF + j].
kernel void moe_gate_up_b(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                          device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                          device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                          device const uint *active [[buffer(6)]], constant uint &xts [[buffer(7)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    if (tgp.x >= active[128]) return;
    uint e = active[tgp.x], n = counts[e];
    uint j = (tgp.y * 4 + sg) * 2;
    if (j >= p.ff) return;
    device const char *We = W + ulong(e) * p.expert_stride;
    uint half_ = lane >> 4, g = (lane >> 2) & 3, l0 = (lane & 3) * 8;
    uint j1 = 2 * g, j2 = 2 * g + 1;
    float acc[4][MAXL];
    for (uint r = 0; r < 4; r++) for (uint i = 0; i < MAXL; i++) acc[r][i] = 0.f;
    for (uint sb = half_; sb < p.cols / 256; sb += 2) {
        float dd_[4], dm_[4], c1[4], c2[4], n1[4], n2[4];
        float4 wl0[4], wl1[4], wh0[4], wh1[4];
        for (uint r = 0; r < 4; r++) {
            uint row = r < 2 ? j + r : p.ff + j + (r - 2);
            device const char *bk = We + ulong(row) * p.row_bytes + sb * 144;
            uint4 hd = *(device const uint4 *)bk;
            half2 dd = as_type<half2>(hd.x);
            uint3 q = hd.yzw;
            float sc1, m1, sc2, m2;
            if (g < 2) {
                sc1 = float(kbyte(q, j1) & 63); m1 = float(kbyte(q, j1 + 4) & 63);
                sc2 = float(kbyte(q, j2) & 63); m2 = float(kbyte(q, j2 + 4) & 63);
            } else {
                sc1 = float((kbyte(q, j1 + 4) & 0xF) | ((kbyte(q, j1 - 4) >> 6) << 4));
                m1  = float((kbyte(q, j1 + 4) >> 4) | ((kbyte(q, j1) >> 6) << 4));
                sc2 = float((kbyte(q, j2 + 4) & 0xF) | ((kbyte(q, j2 - 4) >> 6) << 4));
                m2  = float((kbyte(q, j2 + 4) >> 4) | ((kbyte(q, j2) >> 6) << 4));
            }
            uint2 qs = *(device const uint2 *)(bk + 16 + g * 32 + l0);
            uchar4 a = as_type<uchar4>(qs.x), b = as_type<uchar4>(qs.y);
            dd_[r] = float(dd.x); dm_[r] = float(dd.y); c1[r] = sc1; c2[r] = sc2; n1[r] = m1; n2[r] = m2;
            wl0[r] = float4(a & 0xF); wl1[r] = float4(b & 0xF); wh0[r] = float4(a >> 4); wh1[r] = float4(b >> 4);
        }
        for (uint i = 0; i < n; i++) {
            device const float *xb = x + (lists[e * 128 + i] / 8) * xts + sb * 256;
            float4 xl0 = *(device const float4 *)(xb + j1 * 32 + l0), xl1 = *(device const float4 *)(xb + j1 * 32 + l0 + 4);
            float4 xh0 = *(device const float4 *)(xb + j2 * 32 + l0), xh1 = *(device const float4 *)(xb + j2 * 32 + l0 + 4);
            float slo = dot(xl0 + xl1, float4(1.f)), shi = dot(xh0 + xh1, float4(1.f));
            for (uint r = 0; r < 4; r++) {
                float lo = dot(wl0[r], xl0) + dot(wl1[r], xl1);
                float hi = dot(wh0[r], xh0) + dot(wh1[r], xh1);
                acc[r][i] += dd_[r] * (c1[r] * lo + c2[r] * hi) - dm_[r] * (n1[r] * slo + n2[r] * shi);
            }
        }
    }
    for (uint i = 0; i < n; i++) {
        float a0 = simd_sum(acc[0][i]), a1 = simd_sum(acc[1][i]), u0 = simd_sum(acc[2][i]), u1 = simd_sum(acc[3][i]);
        if (lane < 2) {
            float gt = lane ? a1 : a0, up = lane ? u1 : u0;
            act[lists[e * 128 + i] * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
        }
    }
}

// Grouped down: grid (active slot, H / 4). z[(t * 8 + k) * H + row] = W2_e[row] . act[t * 8 + k].
kernel void moe_down_b(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                       device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                       device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                       device const uint *active [[buffer(6)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    if (tgp.x >= active[128]) return;
    uint e = active[tgp.x], n = counts[e];
    uint row = tgp.y * 4 + sg;
    if (row >= H) return;
    uint nb = p.ff / 32, part = lane & 3, sh = part * 4;
    device const block_q5_0 *bk0 = (device const block_q5_0 *)(W + ulong(e) * p.expert_stride + ulong(row) * p.row_bytes);
    float acc[MAXL];
    for (uint i = 0; i < MAXL; i++) acc[i] = 0.f;
    for (uint ib = lane >> 2; ib < nb; ib += 8) {
        device const block_q5_0 *bk = bk0 + ib;
        uint qh = uint(bk->qh[0]) | (uint(bk->qh[1]) << 8) | (uint(bk->qh[2]) << 16) | (uint(bk->qh[3]) << 24);
        uchar4 q = uchar4(*(device const packed_uchar4 *)(bk->qs + sh));
        float d = float(bk->d);
        float4 lo = float4(float((q.x & 0xF) | (((qh >> (sh + 0)) & 1) << 4)), float((q.y & 0xF) | (((qh >> (sh + 1)) & 1) << 4)),
                           float((q.z & 0xF) | (((qh >> (sh + 2)) & 1) << 4)), float((q.w & 0xF) | (((qh >> (sh + 3)) & 1) << 4))) - 16.f;
        float4 hi = float4(float((q.x >> 4) | (((qh >> (sh + 16)) & 1) << 4)), float((q.y >> 4) | (((qh >> (sh + 17)) & 1) << 4)),
                           float((q.z >> 4) | (((qh >> (sh + 18)) & 1) << 4)), float((q.w >> 4) | (((qh >> (sh + 19)) & 1) << 4))) - 16.f;
        for (uint i = 0; i < n; i++) {
            device const float *xs = act + lists[e * 128 + i] * p.ff + ib * 32;
            acc[i] += d * (dot(lo, *(device const float4 *)(xs + sh)) + dot(hi, *(device const float4 *)(xs + 16 + sh)));
        }
    }
    for (uint i = 0; i < n; i++) {
        float v = simd_sum(acc[i]);
        if (lane == 0) z[lists[e * 128 + i] * H + row] = v;
    }
}

// Weighted expert sum, FFN post conv (sequential over tokens, history recorded), residual.
kernel void moe_combine_b(device const float *z [[buffer(0)]], device const float *wts [[buffer(1)]],
                          device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                          device float *state [[buffer(4)]], device const float *resid [[buffer(5)]],
                          device const char *Wall [[buffer(6)]], device float *hist [[buffer(7)]],
                          constant uint &L [[buffer(8)]], uint c [[thread_position_in_grid]]) {
    if (c >= H) return;
    device const float *cw = (device const float *)(Wall + p.conv_off) + c * 4;
    float s0 = state[c], s1 = state[H + c], s2 = state[2 * H + c];
    hist[c] = s0; hist[H + c] = s1; hist[2 * H + c] = s2;
    for (uint t = 0; t < L; t++) {
        float m = 0.f;
        for (uint k = 0; k < 8; k++) m += wts[t * 8 + k] * z[(t * 8 + k) * H + c];
        float cv = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * m;
        s0 = s1; s1 = s2; s2 = m;
        hist[(3 + t) * H + c] = m;
        hout[t * H + c] = resid[t * H + c] + (cv + m) * p.conv_scale;
    }
    state[c] = s0; state[H + c] = s1; state[2 * H + c] = s2;
}

// ================================================================ prefill (GEMM tiles)
// GEMM tiles: 64 weight rows x 32 tokens per threadgroup of 4 simdgroups; K advances 32 columns
// (one quant block) per step. The tiles run on the tensor units (gemm_tile_tc) by default, or on
// shader-ALU simdgroup_float8x8 MMAs (gemm_tile, INK_PF=f32).
constexpr constant uint PT = 32, PR = 64;
constexpr constant uint WS = 36;   // FP32 path: threadgroup row stride for Wt/Xt; the padding spreads the tile writes over banks
constexpr constant uint TGF = (PR + PT) * 96 / 2;   // threadgroup floats per GEMM kernel: the TC tiles (the largest), FP32 tiles or result
constexpr constant float WSCALE = 256.f;   // TC path: weights are split as w * 256 so the lo half stays clear of half underflow

// Loaders split into fetch (global reads into registers, issued before the current K-step's
// matmuls so their latency overlaps the math) and deq (decode into 16 FP32 values). The decode
// formulas match the decode kernels'. Thread tid owns weight row tid / 2, columns (tid % 2) * 16 .. +15,
// and token tid / 4, columns (tid % 4) * 8 .. +7.
struct XDense {
    device const float *x; uint xts; uint ntok; uint tok0;
    struct Raw { float4 a, b; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint j = tid / 4, c = (tid % 4) * 8;
        r.a = 0.f; r.b = 0.f;
        if (tok0 + j < ntok) {
            device const float4 *src = (device const float4 *)(x + (tok0 + j) * xts + k0 + c);
            r.a = src[0]; r.b = src[1];
        }
    }
};
// Rows gathered through an assignment list (t * 8 + k); row = list[start + j] / div.
struct XGather {
    device const float *x; uint xts; device const uint *list; uint start; uint count; uint div;
    struct Raw { float4 a, b; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint j = tid / 4, c = (tid % 4) * 8;
        r.a = 0.f; r.b = 0.f;
        if (start + j < count) {
            device const float4 *src = (device const float4 *)(x + (list[start + j] / div) * xts + k0 + c);
            r.a = src[0]; r.b = src[1];
        }
    }
};

struct WQ8 {
    device const char *base; ulong row_bytes; uint nvalid;
    struct Raw { half d; ushort q[8]; };        // Q8_0 blocks are 34 bytes, so quants are only 2-byte aligned
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2, h = (tid % 2) * 16;
        r.d = 0.h;
        for (uint j = 0; j < 8; j++) r.q[j] = 0;
        if (i < nvalid) {
            device const block_q8_0 *b = (device const block_q8_0 *)(base + ulong(i) * row_bytes) + k0 / 32;
            r.d = b->d;
            device const ushort *q = (device const ushort *)(b->qs + h);
            for (uint j = 0; j < 8; j++) r.q[j] = q[j];
        }
    }
    void deq(thread float *v, thread const Raw &r, uint, uint) const {
        float d = float(r.d);
        for (uint j = 0; j < 8; j++) {
            char2 c = as_type<char2>(r.q[j]);
            v[2 * j] = d * float(c.x); v[2 * j + 1] = d * float(c.y);
        }
    }
};
struct WF32 {
    device const char *base; ulong row_bytes; uint nvalid;
    struct Raw { float4 v[4]; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2, h = (tid % 2) * 16;
        device const float4 *src = (device const float4 *)((device const float *)(base + ulong(i) * row_bytes) + k0 + h);
        for (uint j = 0; j < 4; j++) r.v[j] = i < nvalid ? src[j] : 0.f;
    }
    void deq(thread float *v, thread const Raw &r, uint, uint) const {
        for (uint j = 0; j < 4; j++) for (uint c = 0; c < 4; c++) v[4 * j + c] = r.v[j][c];
    }
};
// Q4_K gate/up for units j0 .. j0+31: tile rows 0-31 are gate rows j0+i, rows 32-63 up rows ff+j0+i.
struct WQ4KGlu {
    device const char *We; ulong row_bytes; uint j0; uint ff;
    // s0..s2: the scale bytes this 32-column sub-block needs (see get_scale_min_k4)
    struct Raw { half d, dmin; uchar s0, s1, s2; uint4 q; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2, h = (tid % 2) * 16;
        uint row = i < 32 ? j0 + i : ff + j0 + (i - 32);
        uint sb = k0 / 256, js = (k0 % 256) / 32;
        device const block_q4_K *b = (device const block_q4_K *)(We + ulong(row) * row_bytes) + sb;
        r.d = b->d; r.dmin = b->dmin;
        if (js < 4) { r.s0 = b->scales[js]; r.s1 = b->scales[js + 4]; r.s2 = 0; }
        else { r.s0 = b->scales[js + 4]; r.s1 = b->scales[js - 4]; r.s2 = b->scales[js]; }
        r.q = *(device const uint4 *)(b->qs + (js / 2) * 32 + h);
    }
    void deq(thread float *v, thread const Raw &r, uint, uint k0) const {
        uint js = (k0 % 256) / 32;
        float sc, m;
        if (js < 4) { sc = float(r.s0 & 63); m = float(r.s1 & 63); }
        else { sc = float((r.s0 & 0xF) | ((r.s1 >> 6) << 4)); m = float((r.s0 >> 4) | ((r.s2 >> 6) << 4)); }
        float d = float(r.d) * sc, dm = float(r.dmin) * m;
        uint sh = (js & 1) ? 4 : 0;
        for (uint w = 0; w < 4; w++) {
            uint x = r.q[w];
            for (uint j = 0; j < 4; j++) v[4 * w + j] = d * float((x >> (8 * j + sh)) & 0xF) - dm;
        }
    }
};
struct WQ5 {
    device const char *We; ulong row_bytes; uint row0;
    struct Raw { half d; ushort qh0, qh1; ushort q[8]; };     // 22-byte blocks: 2-byte aligned
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2;
        device const block_q5_0 *b = (device const block_q5_0 *)(We + ulong(row0 + i) * row_bytes) + k0 / 32;
        r.d = b->d;
        device const ushort *qh = (device const ushort *)b->qh;
        r.qh0 = qh[0]; r.qh1 = qh[1];
        device const ushort *q = (device const ushort *)b->qs;
        for (uint j = 0; j < 8; j++) r.q[j] = q[j];
    }
    void deq(thread float *v, thread const Raw &r, uint tid, uint) const {
        uint h = tid % 2;
        uint qh = (h ? uint(r.qh1) : uint(r.qh0));       // bits j (h = 0) or j + 16 (h = 1)
        float d = float(r.d);
        for (uint j = 0; j < 8; j++) {
            uchar2 c = as_type<uchar2>(r.q[j]);
            uint lo = h ? (c.x >> 4) : (c.x & 0xF), hi = h ? (c.y >> 4) : (c.y & 0xF);
            v[2 * j] = d * float(int(lo | (((qh >> (2 * j)) & 1) << 4)) - 16);
            v[2 * j + 1] = d * float(int(hi | (((qh >> (2 * j + 1)) & 1) << 4)) - 16);
        }
    }
};

// FP32 path (INK_PF_FP32=1): C = X . W^T for a 64-row x 32-token tile with simdgroup_float8x8 MMAs,
// which run on the shader ALUs (16 TFLOPS on M5 Max). Threadgroup tiles Wt[64][WS], Xt[32][WS].
template <typename WL, typename XL>
inline void gemm_tile(thread const WL &wl, thread const XL &xl, uint K, threadgroup float *Wt, threadgroup float *Xt,
                      uint tid, uint sg, thread simdgroup_float8x8 *acc) {
    for (uint k = 0; k < 8; k++) acc[k] = simdgroup_float8x8(0.f);
    typename WL::Raw wr; typename XL::Raw xr;
    wl.fetch(wr, tid, 0); xl.fetch(xr, tid, 0);
    uint wi = tid / 2, wh = (tid % 2) * 16, xj = tid / 4, xc = (tid % 4) * 8;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        float v[16];
        wl.deq(v, wr, tid, k0);
        for (uint j = 0; j < 16; j += 4) *(threadgroup float4 *)(Wt + wi * WS + wh + j) = float4(v[j], v[j + 1], v[j + 2], v[j + 3]);
        *(threadgroup float4 *)(Xt + xj * WS + xc) = xr.a; *(threadgroup float4 *)(Xt + xj * WS + xc + 4) = xr.b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + 32 < K) { wl.fetch(wr, tid, k0 + 32); xl.fetch(xr, tid, k0 + 32); }
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 b0, b1;
            simdgroup_load(b0, Wt + (sg * 16) * WS + kk * 8, WS, ulong2(0, 0), true);
            simdgroup_load(b1, Wt + (sg * 16 + 8) * WS + kk * 8, WS, ulong2(0, 0), true);
            for (uint tt = 0; tt < 4; tt++) {
                simdgroup_float8x8 a;
                simdgroup_load(a, Xt + tt * 8 * WS + kk * 8, WS);
                simdgroup_multiply_accumulate(acc[tt], a, b0, acc[tt]);
                simdgroup_multiply_accumulate(acc[4 + tt], a, b1, acc[4 + tt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Store the 32-token x 64-row result into Ct[32][64] (aliases the tiles after the K loop).
inline void gemm_store(thread simdgroup_float8x8 *acc, threadgroup float *Ct, uint sg) {
    for (uint tt = 0; tt < 4; tt++) {
        simdgroup_store(acc[tt], Ct + (tt * 8) * 64 + sg * 16, 64);
        simdgroup_store(acc[4 + tt], Ct + (tt * 8) * 64 + sg * 16 + 8, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Tensor-unit paths: the same tile on the GPU's matrix units (Metal 4 matmul2d), half x half with
// FP32 accumulation, ~60 TFLOPS on M5 Max against 16 for the shader-ALU MMAs.
// - KS = 96, exact (default): both operands split into hi + lo halves (x = xh + xl, w * 256 = wh + wl,
//   ~22 bits each), and one K = 96 matmul per 32-column step computes xh.wh + xh.wl + xl.wh as
//   [xh | xh | xl] . [wh | wl | wh]^T. The dropped xl.wl term is ~2^-22 relative, so results match the
//   FP32 path to rounding. Costs 3x the matmul work.
// - KS = 32, fast: plain half tiles. ~1.5x faster again, but the 48-visit loop amplifies the half
//   rounding: a few near-tied argmax flips per 300 tokens, mean top-1 drift ~0.01 log-prob.
// sm (TGF floats): the half tiles Wt (64 x KS) and Xt (32 x KS) during the K loop, then the
// 32-token x 64-row FP32 result Ct[t * 64 + r].
template <uint KS, typename WL, typename XL>
inline void gemm_tile_tc(thread const WL &wl, thread const XL &xl, uint K, threadgroup float *sm, uint tid) {
    threadgroup half *Wt = (threadgroup half *)sm, *Xt = Wt + PR * KS;
    constexpr auto desc = matmul2d_descriptor(PT, PR, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, extents<int32_t, KS, PT>, tensor_inline>(Xt, extents<int32_t, KS, PT>());   // (k, token)
    auto tW = tensor<threadgroup half, extents<int32_t, KS, PR>, tensor_inline>(Wt, extents<int32_t, KS, PR>());   // (k, row), transposed
    auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
    typename WL::Raw wr; typename XL::Raw xr;
    wl.fetch(wr, tid, 0); xl.fetch(xr, tid, 0);
    uint wo = (tid / 2) * KS + (tid % 2) * 16, xo = (tid / 4) * KS + (tid % 4) * 8;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        float v[16];
        wl.deq(v, wr, tid, k0);
        for (uint j = 0; j < 16; j += 4) {
            float4 w = float4(v[j], v[j + 1], v[j + 2], v[j + 3]) * WSCALE;
            half4 hi = half4(w), lo = half4(w - float4(hi));
            *(threadgroup half4 *)(Wt + wo + j) = hi;
            if (KS == 96) { *(threadgroup half4 *)(Wt + wo + 32 + j) = lo; *(threadgroup half4 *)(Wt + wo + 64 + j) = hi; }
        }
        half4 ha = half4(xr.a), hb = half4(xr.b);
        *(threadgroup half4 *)(Xt + xo) = ha; *(threadgroup half4 *)(Xt + xo + 4) = hb;
        if (KS == 96) {
            *(threadgroup half4 *)(Xt + xo + 32) = ha; *(threadgroup half4 *)(Xt + xo + 36) = hb;
            *(threadgroup half4 *)(Xt + xo + 64) = half4(xr.a - float4(ha)); *(threadgroup half4 *)(Xt + xo + 68) = half4(xr.b - float4(hb));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + 32 < K) { wl.fetch(wr, tid, k0 + 32); xl.fetch(xr, tid, k0 + 32); }
        op.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] *= 1.f / WSCALE;
    auto tC = tensor<threadgroup float, extents<int32_t, PR, PT>, tensor_inline>(sm, extents<int32_t, PR, PT>());  // (row, token)
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Each GEMM kernel is a template on the tile path (INK_PF selects it): host name pf_* is the exact
// tensor-unit path (default), pf_*_fast the plain-half one, pf_*_f32 the shader-ALU FP32 one.
enum : uint { PF_F32 = 0, PF_EXACT = 1, PF_FAST = 2 };
template <uint MODE, typename WL, typename XL>
inline void gemm_run(thread const WL &wl, thread const XL &xl, uint K, threadgroup float *sm, uint tid, uint sg) {
    if constexpr (MODE == PF_EXACT) {
        gemm_tile_tc<96>(wl, xl, K, sm, tid);
    } else if constexpr (MODE == PF_FAST) {
        gemm_tile_tc<32>(wl, xl, K, sm, tid);
    } else {
        simdgroup_float8x8 acc[8];
        gemm_tile(wl, xl, K, sm, sm + PR * WS, tid, sg, acc);
        gemm_store(acc, sm, sg);
    }
}

// Dense segmented Q8_0 (segments host-aligned to 64 rows): grid (row tiles, token tiles).
// ep 0: y[t * yts + out_off + row]; ep 1: final logits (softcap, padded vocab -inf).
struct PSEG { uint ntok; uint cols; ulong row_bytes; uint xts[3]; uint yts; uint nseg; uint ep; SEG seg[8]; };
template <uint MODE>
kernel void pf_q8(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                  device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                  device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                  uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[TGF];
    uint row_tg = tgp.x * PR, tok0 = tgp.y * PT;
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(PR, s.rows - local0) : 0;
    if (nvalid == 0) return;
    WQ8 wl{W + s.w_off + ulong(local0) * p.row_bytes, p.row_bytes, nvalid};
    XDense xl{s.in == 0 ? x0 : s.in == 1 ? x1 : x2, p.xts[s.in], p.ntok, tok0};
    gemm_run<MODE>(wl, xl, p.cols, sm, tid, sg);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (tok0 + t >= p.ntok || r >= nvalid) continue;
        float v = sm[t * 64 + r];
        uint row = local0 + r;
        if (p.ep == 0) y[(tok0 + t) * p.yts + s.out_off + row] = v;
        else y[(tok0 + t) * p.yts + row] = row < 200058 ? softcap(v, 30.f) : -INFINITY;
    }
}

// Router (F32, 128 rows): y[t * 128 + row]. grid (2, token tiles). Always the FP32 path: routing
// decides expert choice, so it keeps full precision.
kernel void pf_router(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]], constant uint2 &p [[buffer(3)]],     // ntok, xts
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[TGF];
    uint row0 = tgp.x * PR, tok0 = tgp.y * PT;
    WF32 wl{W + ulong(row0) * H * 4, ulong(H) * 4, PR};
    XDense xl{x, p.y, p.x, tok0};
    gemm_run<PF_F32>(wl, xl, H, sm, tid, sg);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (tok0 + t < p.x) y[(tok0 + t) * 128 + row0 + r] = sm[t * 64 + r];
    }
}

// Grouped expert GEMMs. tiles[k] = (expert, start) over each expert's assignment list (32 per tile).
struct PMOE { uint ff; uint xts; ulong row_bytes; ulong expert_stride; uint cap; uint pad; };
template <uint MODE>
kernel void pf_gate_up(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *act [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                       device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                       device const uint2 *tiles [[buffer(6)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[TGF];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], j0 = tgp.y * 32;
    device const uint *list = lists + e * p.cap;
    WQ4KGlu wl{W + ulong(e) * p.expert_stride, p.row_bytes, j0, p.ff};
    XGather xl{x, p.xts, list, start, n, 8};
    gemm_run<MODE>(wl, xl, H, sm, tid, sg);
    for (uint i = tid; i < PT * 32; i += 128) {
        uint t = i / 32, u = i % 32;
        if (start + t >= n) continue;
        float g = sm[t * 64 + u], up = sm[t * 64 + 32 + u];
        act[list[start + t] * p.ff + j0 + u] = softcap(g, 4.f) * sigm(g) * softcap(up, 25.f);
    }
}
template <uint MODE>
kernel void pf_down(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                    device float *z [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                    device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                    device const uint2 *tiles [[buffer(6)]],
                    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[TGF];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], row0 = tgp.y * PR;
    device const uint *list = lists + e * p.cap;
    WQ5 wl{W + ulong(e) * p.expert_stride, p.row_bytes, row0};
    XGather xl{act, p.ff, list, start, n, 1};
    gemm_run<MODE>(wl, xl, p.ff, sm, tid, sg);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (start + t < n) z[list[start + t] * H + row0 + r] = sm[t * 64 + r];
    }
}
#define PF_INST(name, ...) \
    template [[host_name(#name)]] kernel void name<PF_EXACT>(__VA_ARGS__); \
    template [[host_name(#name "_fast")]] kernel void name<PF_FAST>(__VA_ARGS__); \
    template [[host_name(#name "_f32")]] kernel void name<PF_F32>(__VA_ARGS__);
PF_INST(pf_q8, device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint, uint)
PF_INST(pf_gate_up, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, uint2, uint, uint)
PF_INST(pf_down, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, uint2, uint, uint)

// Routing for prefill: grid (L) x 32. counts must be zeroed first (pf_clear).
kernel void pf_clear(device uint *counts [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i < 128) counts[i] = 0; }
kernel void pf_route(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                     device uint *ids [[buffer(2)]], device float *wts [[buffer(3)]],
                     device atomic_uint *counts [[buffer(4)]], device uint *lists [[buffer(5)]],
                     constant uint &cap [[buffer(6)]],
                     uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i[8]; float w[8];
    top8(logits + t * 128, bias, lane, i, w);
    if (lane < 8) {
        ids[t * 8 + lane] = i[lane]; wts[t * 8 + lane] = w[lane];
        uint slot = atomic_fetch_add_explicit(&counts[i[lane]], 1u, memory_order_relaxed);
        lists[i[lane] * cap + slot] = t * 8 + lane;
    }
}
// Tile plan: tiles of 32 assignments per expert, and the indirect dispatch arguments for the
// gate/up (x 36 unit tiles) and down (x 36 row tiles) GEMMs.
kernel void pf_plan(device const uint *counts [[buffer(0)]], device uint2 *tiles [[buffer(1)]],
                    device uint *args [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    if (t != 0) return;
    uint n = 0;
    for (uint e = 0; e < 128; e++)
        for (uint s0 = 0; s0 < counts[e]; s0 += 32) tiles[n++] = uint2(e, s0);
    args[0] = n; args[1] = 36; args[2] = 1;
    args[3] = n; args[4] = 36; args[5] = 1;
}
kernel void pf_moe_sum(device const float *z [[buffer(0)]], device const float *wts [[buffer(1)]],
                       device float *m [[buffer(2)]], constant uint &L [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x, t = gid.y;
    if (c >= H || t >= L) return;
    float s = 0.f;
    for (uint k = 0; k < 8; k++) s += wts[t * 8 + k] * z[(t * 8 + k) * H + c];
    m[t * H + c] = s;
}

// Short convs are FIR filters of their inputs, so they run in parallel over tokens: input x(t) for
// t < 0 comes from the conv state rows (state[3 + t]). After a pass, pf_conv_save stores the last
// three inputs as the new state.
inline float conv_in(device const float *x, uint xts, device const float *state, uint C, int t, uint c) {
    return t >= 0 ? x[uint(t) * xts + c] : state[uint(3 + t) * C + c];
}
// Post conv + residual: out[t][c] = (boundary ? 0 : resid[t][c]) + (conv(x)[t][c] + x[t][c]) * scale.
struct PCONV { uint L; uint C; uint xts; uint boundary; float scale; uint pad; ulong conv_off; };
kernel void pf_conv_post(device const float *x [[buffer(0)]], device const float *state [[buffer(1)]],
                         device const char *W [[buffer(2)]], device const float *resid [[buffer(3)]],
                         device float *out [[buffer(4)]], constant PCONV &p [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x, t = gid.y;
    if (c >= p.C || t >= p.L) return;
    device const float *cw = (device const float *)(W + p.conv_off) + c * 4;
    float x3 = conv_in(x, p.xts, state, p.C, int(t), c);
    float y = cw[0] * conv_in(x, p.xts, state, p.C, int(t) - 3, c) + cw[1] * conv_in(x, p.xts, state, p.C, int(t) - 2, c)
            + cw[2] * conv_in(x, p.xts, state, p.C, int(t) - 1, c) + cw[3] * x3;
    float a = (y + x3) * p.scale;
    out[t * p.C + c] = p.boundary ? a : resid[t * p.C + c] + a;
}
kernel void pf_conv_save(device const float *x [[buffer(0)]], device float *state [[buffer(1)]],
                         constant uint4 &p [[buffer(2)]],      // L, C, xts
                         uint c [[thread_position_in_grid]]) {
    if (c >= p.y) return;
    float v[3];
    for (int r = 0; r < 3; r++) v[r] = conv_in(x, p.z, state, p.y, int(p.x) - 3 + r, c);
    for (int r = 0; r < 3; r++) state[uint(r) * p.y + c] = v[r];
}

// Attention prologue for prefill: grid (136 head-roles, L tokens), fully parallel (k/v convs read
// their inputs directly). State is saved afterwards with pf_conv_save.
struct QKVP { uint pos; uint is_global; uint ring; uint L; float conv_scale; uint pad;
              ulong qclip_off, relclip_off, relbias_off, kconv_off, vconv_off; };
kernel void pf_qkv_post(device const char *W [[buffer(0)]], device const float *proj [[buffer(1)]],
                        device const float *state [[buffer(2)]], device kv_t *K [[buffer(3)]], device kv_t *V [[buffer(4)]],
                        device float *qout [[buffer(5)]], device float *rel [[buffer(6)]], constant QKVP &p [[buffer(7)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint2 tp [[thread_position_in_threadgroup]]) {
    const float QK_CLIP = 22.627416997969522f;
    const uint PS = 8664;
    uint h = tgp.x, t = tgp.y, lane = tp.x;
    float tau = p.is_global ? 1.f + 0.1f * log(max(float(p.pos + t + 1) / 8192.f, 1.f)) : 1.f;
    device const float *pj = proj + t * PS;
    if (h < 24) {
        device const float *g = (device const float *)(W + p.qclip_off) + h * 128;
        float4 v = *(device const float4 *)(pj + h * 128 + lane * 4) * *(device const float4 *)(g + lane * 4);
        float n = sqrt(simd_sum(dot(v, v)));
        v *= min(QK_CLIP / (n + 1e-6f), 1.f) * tau;
        *(device float4 *)(qout + t * 3072 + h * 128 + lane * 4) = v;
    } else if (h < 40) {
        bool isk = h < 32;
        uint hk = h - (isk ? 24 : 32);
        uint off = isk ? 6552 : 7576;
        device const float *dyn = pj + (isk ? 8600 : 8632) + hk * 4;
        device const float *cw = (device const float *)(W + (isk ? p.kconv_off : p.vconv_off));
        device const float *st = state + (isk ? 0 : 3 * 1024);
        float4 o;
        for (uint j = 0; j < 4; j++) {
            uint c = hk * 128 + lane * 4 + j;
            float xm3 = conv_in(proj + off, PS, st, 1024, int(t) - 3, c), xm2 = conv_in(proj + off, PS, st, 1024, int(t) - 2, c);
            float xm1 = conv_in(proj + off, PS, st, 1024, int(t) - 1, c), xc = pj[off + c];
            float y = cw[c * 4] * xm3 + cw[c * 4 + 1] * xm2 + cw[c * 4 + 2] * xm1 + cw[c * 4 + 3] * xc;
            if (p.is_global) y += dyn[0] * xc + dyn[1] * xm1 + dyn[2] * xm2 + dyn[3] * xm3;
            o[j] = (y + xc) * p.conv_scale;
        }
        float ss = simd_sum(dot(o, o));
        if (isk) o *= min(QK_CLIP / (sqrt(ss) + 1e-6f), 1.f);
        else o *= rsqrt(ss / 128.f + EPS);
        uint slot = p.is_global ? p.pos + t : (p.pos + t) % p.ring;
        *(device kv4_t *)((isk ? K : V) + slot * 1024 + hk * 128 + lane * 4) = kv4_t(o);
    } else {
        uint hr = (h - 40) / 4, quarter = (h - 40) % 4;
        device const float *g = (device const float *)(W + p.relclip_off) + hr * 16;
        float v = lane < 16 ? pj[3072 + hr * 16 + lane] * g[lane] : 0.f;
        float n = sqrt(simd_sum(v * v));
        v *= min(8.f / (n + 1e-6f), 1.f) * tau;
        float r[16];
        for (uint k = 0; k < 16; k++) r[k] = simd_shuffle(v, ushort(k));
        device const float *rb = (device const float *)(W + p.relbias_off);
        for (uint e = quarter * 256 + lane; e < quarter * 256 + 256; e += 32) {
            float s = 0.f;
            for (uint k = 0; k < 16; k++) s += rb[e * 16 + k] * r[k];
            rel[t * 24 * 1024 + hr * 1024 + e] = s;
        }
    }
}

// Flash attention for prefill: one simdgroup per (8-query tile, query head). Scores and P.V use
// 8x8 MMA tiles; the online softmax runs in threadgroup memory. Sink: logit sink, value zero.
struct ATTP { uint pos; uint L; uint slot_mod; uint is_global; };
kernel void pf_attn(device const float *q [[buffer(0)]], device const kv_t *K [[buffer(1)]],
                    device const kv_t *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                    device const float *proj [[buffer(4)]], device float *o [[buffer(5)]],
                    constant ATTP &p [[buffer(6)]],
                    uint2 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Qt[8 * 128], KVt[8 * 128], Ot[8 * 128], St[64], fac[8];
    uint h = tgp.x, tq0 = tgp.y * 8, hk = h / 3;
    const float scale = rsqrt(128.f);
    for (uint i = lane; i < 8 * 128; i += 32) {
        uint r = i / 128, d = i % 128;
        Qt[i] = tq0 + r < p.L ? q[(tq0 + r) * 3072 + h * 128 + d] : 0.f;
        Ot[i] = 0.f;
    }
    // per-row softmax state lives in lanes 0..7
    float m = -INFINITY, l = 0.f;
    uint qpos = p.pos + tq0 + lane;
    bool rowvalid = lane < 8 && tq0 + lane < p.L;
    if (rowvalid) { m = proj[(tq0 + lane) * 8664 + 6528 + h]; l = 1.f; }
    uint qlast = p.pos + min(tq0 + 8, p.L) - 1, qfirst = p.pos + tq0;
    uint lo = p.is_global ? 0u : (qfirst >= 1023u ? qfirst - 1023u : 0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qm[16];
    for (uint dc = 0; dc < 16; dc++) simdgroup_load(qm[dc], Qt + dc * 8, 128);
    for (uint kb = lo & ~7u; kb <= qlast; kb += 8) {
        for (uint i = lane; i < 8 * 128; i += 32) {
            uint r = i / 128, d = i % 128, key = kb + r;
            uint slot = p.slot_mod ? key % p.slot_mod : key;
            KVt[i] = key <= qlast ? float(K[slot * 1024 + hk * 128 + d]) : 0.f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s(0.f);
        for (uint dc = 0; dc < 16; dc++) {
            simdgroup_float8x8 kt;
            simdgroup_load(kt, KVt + dc * 8, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s, qm[dc], kt, s);
        }
        simdgroup_store(s, St, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rowvalid) {
            float sv[8]; float bm = -INFINITY;
            for (uint j = 0; j < 8; j++) {
                uint key = kb + j;
                bool vis = key <= qpos && key >= lo && (p.is_global || qpos - key < 1024);
                float x = -INFINITY;
                if (vis) {
                    uint d = qpos - key;
                    x = St[lane * 8 + j] * scale + (d < 1024 ? rel[(tq0 + lane) * 24 * 1024 + h * 1024 + d] : 0.f);
                }
                sv[j] = x; bm = max(bm, x);
            }
            float mn = max(m, bm);
            float f = exp(m - mn), sum = 0.f;
            for (uint j = 0; j < 8; j++) { float e = sv[j] == -INFINITY ? 0.f : exp(sv[j] - mn); St[lane * 8 + j] = e; sum += e; }
            l = l * f + sum; m = mn; fac[lane] = f;
        } else if (lane < 8) {
            for (uint j = 0; j < 8; j++) St[lane * 8 + j] = 0.f;
            fac[lane] = 1.f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 8 * 128; i += 32) {
            Ot[i] *= fac[i / 128];
            uint r = i / 128, d = i % 128, key = kb + r;
            uint slot = p.slot_mod ? key % p.slot_mod : key;
            KVt[i] = key <= qlast ? float(V[slot * 1024 + hk * 128 + d]) : 0.f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 pm;
        simdgroup_load(pm, St, 8);
        for (uint dc = 0; dc < 16; dc++) {
            simdgroup_float8x8 om, vm;
            simdgroup_load(om, Ot + dc * 8, 128);
            simdgroup_load(vm, KVt + dc * 8, 128);
            simdgroup_multiply_accumulate(om, pm, vm, om);
            simdgroup_store(om, Ot + dc * 8, 128);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 8) fac[lane] = rowvalid ? 1.f / l : 0.f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 8 * 128; i += 32) {
        uint r = i / 128, d = i % 128;
        if (tq0 + r >= p.L) continue;
        float g = proj[(tq0 + r) * 8664 + 3456 + h * 128 + d];
        o[(tq0 + r) * 3072 + h * 128 + d] = Ot[i] * fac[r] / (1.f + exp(-g));
    }
}

// Flash attention v2: 4 simdgroups = 32 queries (4 tiles of 8) of one head share 16-key K/V tiles
// in threadgroup memory. Output accumulators stay in registers (16 x 8x8); the online-softmax
// rescale is a multiply by a diagonal matrix.
kernel void pf_attn2(device const float *q [[buffer(0)]], device const kv_t *K [[buffer(1)]],
                     device const kv_t *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                     device const float *proj [[buffer(4)]], device float *o [[buffer(5)]],
                     constant ATTP &p [[buffer(6)]],
                     uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float KVt[16 * 128];
    threadgroup float St[4][8 * 16];
    threadgroup float Dg[4][64];
    threadgroup float Qs[4][8 * 128];
    uint h = tgp.x, hk = h / 3, tq0 = tgp.y * 32 + sg * 8;
    const float scale = rsqrt(128.f);
    for (uint i = lane; i < 8 * 128; i += 32) {
        uint r = i / 128, d = i % 128;
        Qs[sg][i] = tq0 + r < p.L ? q[(tq0 + r) * 3072 + h * 128 + d] : 0.f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qm[16], om[16];
    for (uint dc = 0; dc < 16; dc++) { simdgroup_load(qm[dc], Qs[sg] + dc * 8, 128); om[dc] = simdgroup_float8x8(0.f); }
    bool rowvalid = lane < 8 && tq0 + lane < p.L;
    uint qpos = p.pos + tq0 + lane;
    float m = -INFINITY, l = 0.f;
    if (rowvalid) { m = proj[(tq0 + lane) * 8664 + 6528 + h]; l = 1.f; }
    uint g0 = tgp.y * 32, qfirst = p.pos + g0, qlast = p.pos + min(g0 + 32, p.L) - 1;
    uint lo = p.is_global ? 0u : (qfirst >= 1023u ? qfirst - 1023u : 0u);
    for (uint kb = lo & ~15u; kb <= qlast; kb += 16) {
        for (uint i = tid; i < 16 * 128; i += 128) {
            uint key = kb + i / 128;
            uint slot = p.slot_mod ? key % p.slot_mod : key;
            KVt[i] = key <= qlast ? float(K[slot * 1024 + hk * 128 + i % 128]) : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0(0.f), s1(0.f);
        for (uint dc = 0; dc < 16; dc++) {
            simdgroup_float8x8 k0, k1;
            simdgroup_load(k0, KVt + dc * 8, 128, ulong2(0, 0), true);
            simdgroup_load(k1, KVt + 8 * 128 + dc * 8, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qm[dc], k0, s0);
            simdgroup_multiply_accumulate(s1, qm[dc], k1, s1);
        }
        simdgroup_store(s0, St[sg], 16);
        simdgroup_store(s1, St[sg] + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8) {
            float f = 1.f;
            if (rowvalid) {
                float sv[16]; float bm = -INFINITY;
                for (uint j = 0; j < 16; j++) {
                    uint key = kb + j;
                    bool vis = key <= qpos && key >= lo && (p.is_global || qpos - key < 1024);
                    float x = -INFINITY;
                    if (vis) {
                        uint d = qpos - key;
                        x = St[sg][lane * 16 + j] * scale + (d < 1024 ? rel[(tq0 + lane) * 24 * 1024 + h * 1024 + d] : 0.f);
                    }
                    sv[j] = x; bm = max(bm, x);
                }
                float mn = max(m, bm);
                f = exp(m - mn);
                float sum = 0.f;
                for (uint j = 0; j < 16; j++) { float e = sv[j] == -INFINITY ? 0.f : exp(sv[j] - mn); St[sg][lane * 16 + j] = e; sum += e; }
                l = l * f + sum; m = mn;
            } else {
                for (uint j = 0; j < 16; j++) St[sg][lane * 16 + j] = 0.f;
            }
            for (uint j = 0; j < 8; j++) Dg[sg][lane * 8 + j] = j == lane ? f : 0.f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dm;
        simdgroup_load(dm, Dg[sg], 8);
        for (uint dc = 0; dc < 16; dc++) simdgroup_multiply(om[dc], dm, om[dc]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 16 * 128; i += 128) {
            uint key = kb + i / 128;
            uint slot = p.slot_mod ? key % p.slot_mod : key;
            KVt[i] = key <= qlast ? float(V[slot * 1024 + hk * 128 + i % 128]) : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 p0, p1;
        simdgroup_load(p0, St[sg], 16);
        simdgroup_load(p1, St[sg] + 8, 16);
        for (uint dc = 0; dc < 16; dc++) {
            simdgroup_float8x8 v0, v1;
            simdgroup_load(v0, KVt + dc * 8, 128);
            simdgroup_load(v1, KVt + 8 * 128 + dc * 8, 128);
            simdgroup_multiply_accumulate(om[dc], p0, v0, om[dc]);
            simdgroup_multiply_accumulate(om[dc], p1, v1, om[dc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 8) for (uint j = 0; j < 8; j++) Dg[sg][lane * 8 + j] = j == lane ? (rowvalid ? 1.f / l : 0.f) : 0.f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dm;
    simdgroup_load(dm, Dg[sg], 8);
    for (uint dc = 0; dc < 16; dc++) {
        simdgroup_multiply(om[dc], dm, om[dc]);
        simdgroup_store(om[dc], Qs[sg] + dc * 8, 128);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 8 * 128; i += 32) {
        uint r = i / 128, d = i % 128;
        if (tq0 + r >= p.L) continue;
        float g = proj[(tq0 + r) * 8664 + 3456 + h * 128 + d];
        o[(tq0 + r) * 3072 + h * 128 + d] = Qs[sg][i] / (1.f + exp(-g));
    }
}

kernel void copy_f32(device const float *a [[buffer(0)]], device float *out [[buffer(1)]],
                     constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = a[i];
}
// ---------------------------------------------------------------- DSpark drafter
// (see docs/INKLING.md, "DSpark drafter"). Draft weights live in their own buffer; offsets are bytes.

inline float bf16f(ushort b) { return as_type<float>(uint(b) << 16); }

// Copies L rows (token stride ts) into column j of the [L][4][H] feature buffer.
kernel void d_tap(device const float *x [[buffer(0)]], device float *feat [[buffer(1)]],
                  constant uint2 &p [[buffer(2)]],                 // ts, j
                  uint2 g [[thread_position_in_grid]]) {
    if (g.x < H) feat[g.y * 4 * H + p.y * H + g.x] = x[g.y * p.x + g.x];
}

// Context mixes: grid (4, L). Row j of token t = rms(sum_k mix_j[k] feat[t][k]) * norm_j. Rows 0-2
// (the draft layers' contexts) go to ctx[t][j]; row 3 (the recurrent head's) to the f_rnn ring.
struct DMIX { ulong mix_off[4]; ulong norm_off[4]; uint pos; uint ring; };
kernel void d_ctxmix(device const float *feat [[buffer(0)]], device float *ctx [[buffer(1)]],
                     device float *frnn [[buffer(2)]], device const char *W [[buffer(3)]],
                     constant DMIX &p [[buffer(4)]],
                     uint2 g [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    uint j = g.x, tk = g.y, t = t2.x;
    device const float *mw = (device const float *)(W + p.mix_off[j]);
    device const float *nw = (device const float *)(W + p.norm_off[j]);
    device const float *f = feat + tk * 4 * H;
    float v[PER]; float ss = 0.f;
    for (uint k = 0; k < PER; k++) {
        uint i = t + TGN * k;
        v[k] = mw[0] * f[i] + mw[1] * f[H + i] + mw[2] * f[2 * H + i] + mw[3] * f[3 * H + i];
        ss += v[k] * v[k];
    }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    device float *o = j < 3 ? ctx + tk * 4 * H + j * H : frnn + ((p.pos + tk) % p.ring) * H;
    for (uint k = 0; k < PER; k++) { uint i = t + TGN * k; o[i] = v[k] * inv * nw[i]; }
}

// RMSNorm over a 128-wide head (threadgroup of 128), then NeoX RoPE at position pos.
inline float head_norm_rope(float x, device const float *nw, uint i, uint pos, threadgroup float *tmp, threadgroup float *red) {
    float ss = simd_sum(x * x);
    if (i % 32 == 0) red[i / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.f + EPS);
    float y = x * inv * nw[i];
    tmp[i] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint j = i % 64;
    float ang = float(pos) * pow(1000000.f, -float(2 * j) / 128.f);
    float c = cos(ang), s = sin(ang);
    float r = i < 64 ? y * c - tmp[i + 64] * s : y * c + tmp[i - 64] * s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Draft K/V row of a position: layers 0 and 2 (sliding) use rings, layer 1 (global) keeps every
// position. Cache layout [ring | slots | ring][1024].
inline ulong dslot(uint layer, uint pos, uint ring, uint slots) {
    return layer == 0 ? pos % ring : layer == 1 ? ring + pos : ring + slots + pos % ring;
}

// Context K/V into the draft caches: grid (8 kv heads, 3 layers, L), 128 threads.
// kv[t][layer * 2048 + {0: k, 1024: v}]; K/V caches [3][slots][1024].
struct DKVC { ulong knorm_off[3]; uint pos; uint ring; uint slots; uint kvts; };
kernel void d_kctx_post(device const float *kv [[buffer(0)]], device float *K [[buffer(1)]], device float *V [[buffer(2)]],
                        device const char *W [[buffer(3)]], constant DKVC &p [[buffer(4)]],
                        uint3 g [[threadgroup_position_in_grid]], uint3 i3 [[thread_position_in_threadgroup]]) {
    threadgroup float tmp[128], red[4];
    uint h = g.x, l = g.y, tk = g.z, pos = p.pos + tk, i = i3.x;
    device const float *src = kv + tk * p.kvts + l * 2048;
    float k = head_norm_rope(src[h * 128 + i], (device const float *)(W + p.knorm_off[l]), i, pos, tmp, red);
    ulong o = dslot(l, pos, p.ring, p.slots) * 1024 + h * 128 + i;
    K[o] = k;
    V[o] = src[1024 + h * 128 + i];
}

// Block input: row 0 is set by embed_norm_b (anchor); rows 1..7 are the BF16 mask embeddings.
kernel void d_mask_rows(device const ushort *mask [[buffer(0)]], device float *h [[buffer(1)]],
                        uint2 g [[thread_position_in_grid]]) {
    if (g.x < H) h[(1 + g.y) * H + g.x] = bf16f(mask[g.y * H + g.x]);
}

// out[t] = rms(x[t]) * w: grid (L), 768 threads.
kernel void d_norm(device const float *x [[buffer(0)]], device float *out [[buffer(1)]],
                   device const float *nw [[buffer(2)]],
                   uint tk [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    float v[PER]; float ss = 0.f;
    for (uint k = 0; k < PER; k++) { v[k] = x[tk * H + t + TGN * k]; ss += v[k] * v[k]; }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    for (uint k = 0; k < PER; k++) { uint i = t + TGN * k; out[tk * H + i] = v[k] * inv * nw[i]; }
}

// Block q/k post: grid (24 q heads + 8 k heads, 8 rows), 128 threads. qkv rows [8][5120]
// (q 0, k 3072, v 4096). q -> qo [8][3072]; k, v -> the layer's cache slots at n + t.
struct DQKP { ulong qnorm_off, knorm_off; uint n; uint layer; uint ring; uint slots; };
kernel void d_qk_post(device const float *qkv [[buffer(0)]], device float *qo [[buffer(1)]],
                      device float *K [[buffer(2)]], device float *V [[buffer(3)]],
                      device const char *W [[buffer(4)]], constant DQKP &p [[buffer(5)]],
                      uint2 g [[threadgroup_position_in_grid]], uint2 i2 [[thread_position_in_threadgroup]]) {
    threadgroup float tmp[128], red[4];
    uint h = g.x, tk = g.y, pos = p.n + tk, i = i2.x;
    device const float *row = qkv + tk * 5120;
    if (h < 24) {
        qo[tk * 3072 + h * 128 + i] = head_norm_rope(row[h * 128 + i], (device const float *)(W + p.qnorm_off), i, pos, tmp, red);
    } else {
        uint hk = h - 24;
        float k = head_norm_rope(row[3072 + hk * 128 + i], (device const float *)(W + p.knorm_off), i, pos, tmp, red);
        ulong o = dslot(p.layer, pos, p.ring, p.slots) * 1024 + hk * 128 + i;
        K[o] = k;
        V[o] = row[4096 + hk * 128 + i];
    }
}

// Block attention: grid (24 heads, 8 rows), 256 threads. Every row sees keys lo..n+7 (the context
// window plus the whole block, non-causal); no sink, scale 1/sqrt(128).
struct DATT { uint n; uint lo; uint layer; uint ring; uint slots; uint pad[3]; };
kernel void d_attn(device const float *q [[buffer(0)]], device const float *K [[buffer(1)]],
                   device const float *V [[buffer(2)]], device float *o [[buffer(3)]], constant DATT &p [[buffer(4)]],
                   uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8], sl[8];
    threadgroup float4 sacc[8][32];
    uint h = g.x, tk = g.y, hk = h / 3;
    float4 qv = *(device const float4 *)(q + tk * 3072 + h * 128 + lane * 4) * rsqrt(128.f);
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    uint end = p.n + 8;
    for (uint pos = p.lo + sg; pos < end; pos += 8) {
        ulong base = dslot(p.layer, pos, p.ring, p.slots) * 1024 + hk * 128 + lane * 4;
        float s = simd_sum(dot(qv, *(device const float4 *)(K + base)));
        float mn = max(m, s);
        float c = exp(m - mn), e = exp(s - mn);
        l = l * c + e;
        acc = acc * c + e * *(device const float4 *)(V + base);
        m = mn;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    sacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float M = -INFINITY;
    for (uint k = 0; k < 8; k++) M = max(M, sm[k]);
    float den = 0.f; float4 num = 0.f;
    for (uint k = 0; k < 8; k++) {
        if (sm[k] == -INFINITY) continue;
        float c = exp(sm[k] - M);
        den += sl[k] * c;
        num += sacc[k][lane] * c;
    }
    *(device float4 *)(o + tk * 3072 + h * 128 + lane * 4) = num / den;
}

kernel void d_add(device float *h [[buffer(0)]], device const float *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    h[i] += y[i];
}

// act[t][j] = silu(g) * u from gu rows [8][18432] (gate 0, up 9216).
kernel void d_swiglu(device const float *gu [[buffer(0)]], device float *act [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= 9216) return;
    float a = gu[g.y * 18432 + g.x], u = gu[g.y * 18432 + 9216 + g.x];
    act[g.y * 9216 + g.x] = a / (1.f + exp(-a)) * u;
}

// Recurrent head step i: one simdgroup per state element j computes the gate, candidate and latent
// rows (j, 256 + j, 512 + j) of joint_proj . [state | w1[prev] | hidden_i | f_rnn] + bias.
struct DJNT { ulong w_off, b_off, w1_off; uint step; uint fslot; };
kernel void d_joint(device const char *W [[buffer(0)]], device const float *st_in [[buffer(1)]],
                    device float *st_out [[buffer(2)]], device float *lat [[buffer(3)]],
                    device const float *hid [[buffer(4)]], device const float *frnn [[buffer(5)]],
                    device const int *tok [[buffer(6)]], constant DJNT &p [[buffer(7)]],
                    uint j [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const ushort *jw = (device const ushort *)(W + p.w_off);
    device const ushort *w1 = (device const ushort *)(W + p.w1_off) + ulong(tok[p.step - 1]) * 256;
    device const float *hv = hid + p.step * H, *fv = frnn + ulong(p.fslot) * H;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    device const uint4 *r0 = (device const uint4 *)(jw + ulong(j) * 5120), *r1 = (device const uint4 *)(jw + ulong(256 + j) * 5120),
                       *r2 = (device const uint4 *)(jw + ulong(512 + j) * 5120);
    for (uint c8 = lane; c8 < 640; c8 += 32) {         // 8 columns per step; segment bounds are multiples of 8
        uint c = c8 * 8;
        float x[8];
        if (c < 256) for (uint k = 0; k < 8; k++) x[k] = st_in[c + k];
        else if (c < 512) for (uint k = 0; k < 8; k++) x[k] = bf16f(w1[c - 256 + k]);
        else if (c < 2816) for (uint k = 0; k < 8; k++) x[k] = hv[c - 512 + k];
        else for (uint k = 0; k < 8; k++) x[k] = fv[c - 2816 + k];
        uint4 w0 = r0[c8], w1v = r1[c8], w2 = r2[c8];
        for (uint k = 0; k < 4; k++) {
            uint u0 = w0[k], u1 = w1v[k], u2 = w2[k];
            a0 += as_type<float>(u0 << 16) * x[2 * k] + as_type<float>(u0 & 0xFFFF0000u) * x[2 * k + 1];
            a1 += as_type<float>(u1 << 16) * x[2 * k] + as_type<float>(u1 & 0xFFFF0000u) * x[2 * k + 1];
            a2 += as_type<float>(u2 << 16) * x[2 * k] + as_type<float>(u2 & 0xFFFF0000u) * x[2 * k + 1];
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (lane != 0) return;
    device const float *b = (device const float *)(W + p.b_off);
    float gate = 1.f / (1.f + exp(-(a0 + b[j]))), cand = tanh(a1 + b[256 + j]);
    st_out[j] = cand + gate * (st_in[j] - cand);
    lat[j] = tanh(a2 + b[512 + j]);
}

// Step logits: softcap(base + w2 . lat + b2) for 64 rows per threadgroup (8 simdgroups x 8 rows),
// with the threadgroup's first maximum and softmax denominator in part[tg] = (max, index, sum exp(v - max)).
struct DW2 { ulong w_off, b_off; uint nrows; uint pad; };
kernel void d_w2(device const char *W [[buffer(0)]], device const float *lat [[buffer(1)]],
                 device const float *base [[buffer(2)]], device float *logits [[buffer(3)]],
                 device float4 *part [[buffer(4)]], constant DW2 &p [[buffer(5)]],
                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8], bs[8]; threadgroup uint bi[8];
    float lv[8];
    for (uint k = 0; k < 8; k++) lv[k] = lat[lane * 8 + k];
    device const float *b2 = (device const float *)(W + p.b_off);
    float best = -INFINITY, sum = 0.f; uint bidx = 0xFFFFFFFFu;
    for (uint r = 0; r < 8; r++) {
        uint row = tg * 64 + sg * 8 + r;
        if (row >= p.nrows) break;
        uint4 w = *((device const uint4 *)(W + p.w_off + ulong(row) * 512) + lane);
        float a = 0.f;
        a += bf16f(ushort(w.x & 0xFFFF)) * lv[0] + bf16f(ushort(w.x >> 16)) * lv[1];
        a += bf16f(ushort(w.y & 0xFFFF)) * lv[2] + bf16f(ushort(w.y >> 16)) * lv[3];
        a += bf16f(ushort(w.z & 0xFFFF)) * lv[4] + bf16f(ushort(w.z >> 16)) * lv[5];
        a += bf16f(ushort(w.w & 0xFFFF)) * lv[6] + bf16f(ushort(w.w >> 16)) * lv[7];
        a = simd_sum(a);
        float v = softcap(base[row] + a + b2[row], 30.f);
        if (lane == 0) logits[row] = v;
        if (v > best) { sum = sum * exp(best - v) + 1.f; best = v; bidx = row; }
        else sum += exp(v - best);
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = bidx; bs[sg] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float B = bv[0]; uint I = bi[0];
        for (uint k = 1; k < 8; k++) if (bv[k] > B || (bv[k] == B && bi[k] < I)) { B = bv[k]; I = bi[k]; }
        float S = 0.f;
        for (uint k = 0; k < 8; k++) if (bv[k] > -INFINITY) S += bs[k] * exp(bv[k] - B);
        part[tg] = float4(B, as_type<float>(I), S, 0.f);
    }
}

// First maximum over the partials -> tok[step], and its softmax probability -> conf[step].
// One threadgroup of 1024.
kernel void d_argmax(device const float4 *part [[buffer(0)]], device int *tok [[buffer(1)]],
                     constant uint2 &p [[buffer(2)]], device float *conf [[buffer(3)]],   // p: nparts, step
                     uint t [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32], bs[32]; threadgroup uint bi[32];
    float B = -INFINITY, S = 0.f; uint I = 0xFFFFFFFFu;
    for (uint k = t; k < p.x; k += 1024) {
        float4 v = part[k]; uint idx = as_type<uint>(v.y);
        if (v.x > B) { S = S * exp(B - v.x) + v.z; B = v.x; I = idx; }
        else { S += v.z * exp(v.x - B); if (v.x == B && idx < I) I = idx; }
    }
    float M = simd_max(B);
    uint mi = simd_min(B == M ? I : 0xFFFFFFFFu);
    float ms = simd_sum(B > -INFINITY ? S * exp(B - M) : 0.f);
    if (lane == 0) { bv[sg] = M; bi[sg] = mi; bs[sg] = ms; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float BB = bv[0]; uint II = bi[0];
        for (uint k = 1; k < 32; k++) if (bv[k] > BB || (bv[k] == BB && bi[k] < II)) { BB = bv[k]; II = bi[k]; }
        float SS = 0.f;
        for (uint k = 0; k < 32; k++) if (bv[k] > -INFINITY) SS += bs[k] * exp(bv[k] - BB);
        tok[p.y] = int(II);
        conf[p.y] = 1.f / SS;
    }
}
)INKMETAL"
