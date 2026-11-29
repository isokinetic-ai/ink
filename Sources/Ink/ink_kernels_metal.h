// Metal source for ink, compiled at model open. Included by ink_engine.mm as a raw string.
// Activations are FP32; weights are dequantized on the fly from their GGUF blocks.
// Decode kernels are fused so one layer visit is ~9 dispatches (16 with a loop bank).
R"INKMETAL(
#include <metal_stdlib>
using namespace metal;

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
    if (h < 24) {
        device const float *g = (device const float *)(W + p.qclip_off) + h * 128;
        float4 v = *(device const float4 *)(proj + h * 128 + lane * 4) * *(device const float4 *)(g + lane * 4);
        float n = sqrt(simd_sum(dot(v, v)));
        v *= min(QK_CLIP / (n + 1e-6f), 1.f) * p.tau;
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
        v *= min(8.f / (n + 1e-6f), 1.f) * p.tau;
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
        total += wts[s] * acc;
    }
    total = simd_sum(total);
    if (lane == 0) {
        device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * total;
        state[row] = s1; state[H + row] = s2; state[2 * H + row] = total;
        hout[row] = resid[row] + (c + total) * p.conv_scale;
    }
}

kernel void copy_f32(device const float *a [[buffer(0)]], device float *out [[buffer(1)]],
                     constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = a[i];
}
)INKMETAL"
