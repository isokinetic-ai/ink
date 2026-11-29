// Metal source for ink, compiled at model open. Included by ink_engine.mm as a raw string.
// Activations are FP32; weights are dequantized on the fly from their GGUF blocks.
R"INKMETAL(
#include <metal_stdlib>
using namespace metal;

constant float EPS = 1e-6f;

struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q5_0 { half d; uint8_t qh[4]; uint8_t qs[16]; };
struct block_q4_K { half d; half dmin; uint8_t scales[12]; uint8_t qs[128]; };

// ---------------------------------------------------------------- matrix-vector
// y[slot][row] = W_e[row] . x[slot], one simdgroup per output row, 4 rows per threadgroup.
// With ids, slot s uses expert ids[s] (W offset by e * expert_stride).
struct MV {
    uint rows;            // rows per slot
    uint cols;
    uint total_rows;      // rows * slots
    uint has_ids;
    ulong row_bytes;
    ulong expert_stride;
    uint x_stride;        // floats between slots' inputs (0: shared input)
    uint y_stride;
};

inline float dot_q8_0(device const block_q8_0 *b, device const float *x, uint nb, uint lane) {
    float s = 0.f;
    for (uint i = lane; i < nb; i += 32) {
        device const float *xx = x + i * 32;
        float t = 0.f;
        for (uint j = 0; j < 32; j++) t += float(b[i].qs[j]) * xx[j];
        s += t * float(b[i].d);
    }
    return s;
}

inline float dot_q5_0(device const block_q5_0 *b, device const float *x, uint nb, uint lane) {
    float s = 0.f;
    for (uint i = lane; i < nb; i += 32) {
        device const float *xx = x + i * 32;
        uint qh = uint(b[i].qh[0]) | (uint(b[i].qh[1]) << 8) | (uint(b[i].qh[2]) << 16) | (uint(b[i].qh[3]) << 24);
        float t = 0.f;
        for (uint j = 0; j < 16; j++) {
            int x0 = int((b[i].qs[j] & 0xF) | (((qh >> j) & 1) << 4)) - 16;
            int x1 = int((b[i].qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16;
            t += float(x0) * xx[j] + float(x1) * xx[j + 16];
        }
        s += t * float(b[i].d);
    }
    return s;
}

inline void scale_min_k4(uint j, device const uint8_t *q, thread float &sc, thread float &m) {
    if (j < 4) { sc = float(q[j] & 63); m = float(q[j + 4] & 63); }
    else {
        sc = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Each lane takes 32-value sub-blocks: sub j of superblock sb covers x[sb*256 + j*32 ..].
inline float dot_q4_K(device const block_q4_K *b, device const float *x, uint nsb, uint lane) {
    float s = 0.f;
    uint nsub = nsb * 8;
    for (uint u = lane; u < nsub; u += 32) {
        uint sb = u / 8, j = u % 8;
        float sc, m;
        scale_min_k4(j, b[sb].scales, sc, m);
        float d1 = float(b[sb].d) * sc, m1 = float(b[sb].dmin) * m;
        device const uint8_t *q = b[sb].qs + (j / 2) * 32;
        device const float *xx = x + sb * 256 + j * 32;
        float t = 0.f, xs = 0.f;
        if (j & 1) { for (uint l = 0; l < 32; l++) { t += float(q[l] >> 4) * xx[l]; xs += xx[l]; } }
        else       { for (uint l = 0; l < 32; l++) { t += float(q[l] & 0xF) * xx[l]; xs += xx[l]; } }
        s += d1 * t - m1 * xs;
    }
    return s;
}

#define MV_PROLOGUE \
    uint r = tg * 4 + sg; \
    if (r >= p.total_rows) return; \
    uint slot = r / p.rows, row = r % p.rows; \
    ulong off = ulong(row) * p.row_bytes; \
    if (p.has_ids) off += ulong(ids[slot]) * p.expert_stride; \
    device const float *xs = x + slot * p.x_stride;

kernel void mv_q8_0(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                    device float *y [[buffer(2)]], constant MV &p [[buffer(3)]],
                    device const uint *ids [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    float s = simd_sum(dot_q8_0((device const block_q8_0 *)(W + off), xs, p.cols / 32, lane));
    if (lane == 0) y[slot * p.y_stride + row] = s;
}

kernel void mv_q5_0(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                    device float *y [[buffer(2)]], constant MV &p [[buffer(3)]],
                    device const uint *ids [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    float s = simd_sum(dot_q5_0((device const block_q5_0 *)(W + off), xs, p.cols / 32, lane));
    if (lane == 0) y[slot * p.y_stride + row] = s;
}

kernel void mv_q4_K(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                    device float *y [[buffer(2)]], constant MV &p [[buffer(3)]],
                    device const uint *ids [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    float s = simd_sum(dot_q4_K((device const block_q4_K *)(W + off), xs, p.cols / 256, lane));
    if (lane == 0) y[slot * p.y_stride + row] = s;
}

kernel void mv_f32(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant MV &p [[buffer(3)]],
                   device const uint *ids [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    MV_PROLOGUE
    device const float *w = (device const float *)(W + off);
    float s = 0.f;
    for (uint i = lane; i < p.cols; i += 32) s += w[i] * xs[i];
    s = simd_sum(s);
    if (lane == 0) y[slot * p.y_stride + row] = s;
}

// ---------------------------------------------------------------- embedding
kernel void embed_q8_0(device const char *W [[buffer(0)]], device float *out [[buffer(1)]],
                       constant uint &tok [[buffer(2)]], constant uint &cols [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= cols) return;
    device const block_q8_0 *b = (device const block_q8_0 *)(W + ulong(tok) * (cols / 32) * 34);
    out[i] = float(b[i / 32].d) * float(b[i / 32].qs[i % 32]);
}

// ---------------------------------------------------------------- reductions
// One threadgroup (256 threads) per row: out = x / rms(x) * (w ? w : 1).
struct RMS { uint n; uint has_w; uint in_stride; uint out_stride; };
kernel void rms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                device float *out [[buffer(2)]], constant RMS &p [[buffer(3)]],
                uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device const float *xr = x + row * p.in_stride;
    device float *yr = out + row * p.out_stride;
    float s = 0.f;
    for (uint i = t; i < p.n; i += 256) s += xr[i] * xr[i];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint k = 0; k < 8; k++) tot += part[k];
    float inv = rsqrt(tot / float(p.n) + EPS);
    for (uint i = t; i < p.n; i += 256) yr[i] = xr[i] * inv * (p.has_w ? w[i] : 1.f);
}

// Attention-residual mix. Sources: slots[idx[0..nblk-1]] then partial; queries [nq][H].
// One threadgroup (256) per query. out[q][H].
struct MIX { uint nblk; uint nq; uint H; uint idx[10]; };
kernel void mix(device const float *slots [[buffer(0)]], device const float *partial [[buffer(1)]],
                device const float *query [[buffer(2)]], device float *out [[buffer(3)]],
                constant MIX &p [[buffer(4)]],
                uint q [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8][11];
    uint ns = p.nblk + 1;
    device const float *qv = query + q * p.H;
    float acc[11];
    for (uint s = 0; s < ns; s++) acc[s] = 0.f;
    for (uint i = t; i < p.H; i += 256) {
        float qi = qv[i];
        for (uint s = 0; s < p.nblk; s++) acc[s] += slots[p.idx[s] * p.H + i] * qi;
        acc[p.nblk] += partial[i] * qi;
    }
    for (uint s = 0; s < ns; s++) {
        float v = simd_sum(acc[s]);
        if (lane == 0) part[sg][s] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lg[11];
    float mx = -INFINITY;
    float scale = rsqrt(float(p.H));
    for (uint s = 0; s < ns; s++) {
        float v = 0.f;
        for (uint k = 0; k < 8; k++) v += part[k][s];
        lg[s] = v * scale;
        mx = max(mx, lg[s]);
    }
    float den = 0.f;
    for (uint s = 0; s < ns; s++) { lg[s] = exp(lg[s] - mx); den += lg[s]; }
    for (uint i = t; i < p.H; i += 256) {
        float v = 0.f;
        for (uint s = 0; s < p.nblk; s++) v += lg[s] * slots[p.idx[s] * p.H + i];
        v += lg[p.nblk] * partial[i];
        out[q * p.H + i] = v / den;
    }
}

// ---------------------------------------------------------------- short conv
// out = (sum_j w[c][j] * x[t-3+j] + dyn + x) * scale, then shift state [3][C].
// dyn (optional): [heads * 4] laid out [lag + 4 * head], lag 0 = current token.
struct CONV { uint C; uint heads; uint has_dyn; float scale; };
kernel void conv_step(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                      device float *state [[buffer(2)]], device const float *dyn [[buffer(3)]],
                      device float *out [[buffer(4)]], constant CONV &p [[buffer(5)]],
                      uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return;
    float s0 = state[c], s1 = state[p.C + c], s2 = state[2 * p.C + c];
    float xc = x[c];
    float y = w[c * 4 + 0] * s0 + w[c * 4 + 1] * s1 + w[c * 4 + 2] * s2 + w[c * 4 + 3] * xc;
    if (p.has_dyn) {
        uint head = c / (p.C / p.heads);
        device const float *d = dyn + head * 4;
        y += d[0] * xc + d[1] * s2 + d[2] * s1 + d[3] * s0;
    }
    out[c] = (y + xc) * p.scale;
    state[c] = s1; state[p.C + c] = s2; state[2 * p.C + c] = xc;
}

// ---------------------------------------------------------------- per-head ops
// mode 0: l2clip(x * gain, threshold) * tau; mode 1: unit RMS. One simdgroup per head.
struct HEAD { uint d; uint mode; uint has_gain; float threshold; float tau; };
kernel void head_norm(device float *x [[buffer(0)]], device const float *gain [[buffer(1)]],
                      constant HEAD &p [[buffer(2)]],
                      uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device float *xh = x + h * p.d;
    float ss = 0.f;
    for (uint i = lane; i < p.d; i += 32) {
        float v = xh[i] * (p.has_gain ? gain[h * p.d + i] : 1.f);
        ss += v * v;
    }
    ss = simd_sum(ss);
    float f;
    if (p.mode == 1) f = rsqrt(ss / float(p.d) + EPS);
    else f = min(p.threshold / (sqrt(ss) + 1e-6f), 1.f) * p.tau;
    for (uint i = lane; i < p.d; i += 32)
        xh[i] = xh[i] * (p.has_gain ? gain[h * p.d + i] : 1.f) * f;
}

// rel[h][e] = sum_k W[e][k] * r[h][k]  (W: [1024][16] F32)
kernel void rel_table(device const float *r [[buffer(0)]], device const float *W [[buffer(1)]],
                      device float *rel [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= 24 * 1024) return;
    uint h = gid / 1024, e = gid % 1024;
    float s = 0.f;
    for (uint k = 0; k < 16; k++) s += W[e * 16 + k] * r[h * 16 + k];
    rel[gid] = s;
}

// ---------------------------------------------------------------- attention (decode)
// Store k, v for position pos into slot, then attend. One simdgroup per query head;
// each lane owns 4 of the 128 dims. Sink: logit sink[h], value zero.
struct ATT { uint pos; uint slot_mod; uint window; uint lo; };
kernel void kv_store(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                     device float *K [[buffer(2)]], device float *V [[buffer(3)]],
                     constant ATT &p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= 1024) return;
    uint slot = p.slot_mod ? p.pos % p.slot_mod : p.pos;
    K[slot * 1024 + i] = k[i];
    V[slot * 1024 + i] = v[i];
}

kernel void attn_decode(device const float *q [[buffer(0)]], device const float *K [[buffer(1)]],
                        device const float *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                        device const float *sink [[buffer(4)]], device float *o [[buffer(5)]],
                        constant ATT &p [[buffer(6)]],
                        uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint hk = h / 3;
    float4 qv = float4(q[h * 128 + lane * 4], q[h * 128 + lane * 4 + 1], q[h * 128 + lane * 4 + 2], q[h * 128 + lane * 4 + 3]);
    float m = sink[h], l = 1.f;
    float4 acc = 0.f;
    const float scale = rsqrt(128.f);
    for (uint t = p.lo; t <= p.pos; t++) {
        uint slot = p.slot_mod ? t % p.slot_mod : t;
        device const float *kr = K + slot * 1024 + hk * 128 + lane * 4;
        float s = simd_sum(dot(qv, float4(kr[0], kr[1], kr[2], kr[3]))) * scale;
        uint d = p.pos - t;
        if (d < 1024) s += rel[h * 1024 + d];
        float mn = max(m, s);
        float a = exp(m - mn), b = exp(s - mn);
        device const float *vr = V + slot * 1024 + hk * 128 + lane * 4;
        acc = acc * a + b * float4(vr[0], vr[1], vr[2], vr[3]);
        l = l * a + b;
        m = mn;
    }
    acc /= l;
    o[h * 128 + lane * 4] = acc.x; o[h * 128 + lane * 4 + 1] = acc.y;
    o[h * 128 + lane * 4 + 2] = acc.z; o[h * 128 + lane * 4 + 3] = acc.w;
}

// ---------------------------------------------------------------- elementwise
kernel void gate_mul(device float *o [[buffer(0)]], device const float *g [[buffer(1)]],
                     constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) o[i] = o[i] / (1.f + exp(-g[i]));
}

kernel void add(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                device float *out [[buffer(2)]], constant uint &n [[buffer(3)]],
                uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = a[i] + b[i];
}

kernel void copy(device const float *a [[buffer(0)]], device float *out [[buffer(1)]],
                 constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = a[i];
}

// out = (1 - tanh(f)) * x + tanh(g) * m
kernel void ctrl_mix(device const float *x [[buffer(0)]], device const float *m [[buffer(1)]],
                     device const float *g [[buffer(2)]], device const float *f [[buffer(3)]],
                     device float *out [[buffer(4)]], constant uint &n [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = (1.f - tanh(f[i])) * x[i] + tanh(g[i]) * m[i];
}

// ---------------------------------------------------------------- MoE
// Sigmoid scores, top-8 by score + bias, weights = score / sum * 8. One simdgroup.
kernel void route_top8(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                       device uint *ids [[buffer(2)]], device float *wts [[buffer(3)]],
                       uint lane [[thread_index_in_simdgroup]]) {
    float sc[4], key[4];
    for (uint j = 0; j < 4; j++) {
        uint e = lane + 32 * j;
        sc[j] = 1.f / (1.f + exp(-logits[e]));
        key[j] = sc[j] + bias[e];
    }
    float picked[8]; uint chosen[8]; float total = 0.f;
    for (uint k = 0; k < 8; k++) {
        float best = -INFINITY; uint bj = 0;
        for (uint j = 0; j < 4; j++) if (key[j] > best) { best = key[j]; bj = j; }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float s = (lane == win % 32) ? sc[win / 32] : 0.f;
        s = simd_sum(s);
        if (lane == win % 32) key[win / 32] = -INFINITY;
        picked[k] = s; chosen[k] = win; total += s;
    }
    if (lane == 0) {
        float norm = 8.f / (total + 1e-20f);
        for (uint k = 0; k < 8; k++) { ids[k] = chosen[k]; wts[k] = picked[k] * norm; }
    }
}

inline float softcap(float x, float c) { return tanh(x / c) * c; }

// y13: [8][2304] as [gate 0..1151 | up 1152..2303]; act: [8][1152]
kernel void swiglu_capped(device const float *y13 [[buffer(0)]], device float *act [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= 8 * 1152) return;
    uint s = i / 1152, j = i % 1152;
    float g = y13[s * 2304 + j], u = y13[s * 2304 + 1152 + j];
    act[i] = softcap(g, 4.f) / (1.f + exp(-g)) * softcap(u, 25.f);
}

kernel void moe_sum(device const float *z [[buffer(0)]], device const float *wts [[buffer(1)]],
                    device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= 2304) return;
    float s = 0.f;
    for (uint k = 0; k < 8; k++) s += wts[k] * z[k * 2304 + i];
    out[i] = s;
}

kernel void final_logits(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= 201024) return;
    x[i] = i < 200058 ? softcap(x[i], 30.f) : -INFINITY;
}
)INKMETAL"
