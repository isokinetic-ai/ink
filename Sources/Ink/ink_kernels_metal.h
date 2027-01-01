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

// KV cache element formats (head-major [8][kv_stride][128]):
//   KV_F32: float[8][kv_stride][128]                              (512 B / head-slot)
//   KV_F16: half[8][kv_stride][128]                               (256 B / head-slot)
//   KV_Q8 : struct { half s[4]; int8_t q[128]; }                  (136 B / head-slot, contiguous, 8-byte aligned)
//   KV_Q4 : struct { half s[4]; half mn[4]; uchar q[64]; }        ( 80 B / head-slot, asymmetric per-32, 16-byte aligned)
enum : uint { KV_F32 = 0, KV_F16 = 1, KV_Q8 = 2, KV_Q4 = 3 };
struct kv_q8_head { half s[4]; int8_t q[128]; };
struct kv_q4_head { half s[4]; half mn[4]; uchar q[64]; };

template <uint KV_FMT>
inline void kv_store(device char *buf, ulong kv_stride, uint hk, uint slot, uint lane, float4 o) {
    ulong idx = ulong(hk) * kv_stride + slot;
    if constexpr (KV_FMT == KV_F32) {
        *(device float4 *)(buf + idx * 512 + lane * 16) = o;
    } else if constexpr (KV_FMT == KV_F16) {
        *(device half4 *)(buf + idx * 256 + lane * 8) = half4(o);
    } else if constexpr (KV_FMT == KV_Q8) {
        float m = max(max(abs(o.x), abs(o.y)), max(abs(o.z), abs(o.w)));
        m = max(m, simd_shuffle_xor(m, 1));
        m = max(m, simd_shuffle_xor(m, 2));
        m = max(m, simd_shuffle_xor(m, 4));
        half sh = half(m / 127.f);
        float sc = float(sh);
        float inv = sc > 0.f ? 1.f / sc : 0.f;
        char4 q = char4(clamp(rint(o * inv), -127.f, 127.f));
        device kv_q8_head *h = (device kv_q8_head *)buf + idx;
        *(device char4 *)(h->q + lane * 4) = q;
        if ((lane & 7) == 0) h->s[lane >> 3] = sh;
    } else {
        float lo = min(min(o.x, o.y), min(o.z, o.w));
        float hi = max(max(o.x, o.y), max(o.z, o.w));
        lo = min(lo, simd_shuffle_xor(lo, 1)); lo = min(lo, simd_shuffle_xor(lo, 2)); lo = min(lo, simd_shuffle_xor(lo, 4));
        hi = max(hi, simd_shuffle_xor(hi, 1)); hi = max(hi, simd_shuffle_xor(hi, 2)); hi = max(hi, simd_shuffle_xor(hi, 4));
        half mnh = half(lo);
        float mnf = float(mnh);
        half sh = half((hi - mnf) / 15.f);
        float sc = float(sh);
        float inv = sc > 0.f ? 1.f / sc : 0.f;
        uint4 qi = uint4(clamp(rint((o - mnf) * inv), 0.f, 15.f));
        uchar2 pk = uchar2((qi.x & 15u) | ((qi.y & 15u) << 4), (qi.z & 15u) | ((qi.w & 15u) << 4));
        device kv_q4_head *h = (device kv_q4_head *)buf + idx;
        *(device uchar2 *)(h->q + lane * 2) = pk;
        if ((lane & 7) == 0) { h->s[lane >> 3] = sh; h->mn[lane >> 3] = mnh; }
    }
}

template <uint KV_FMT>
inline float4 kv_load(device const char *buf, ulong kv_stride, uint hk, uint slot, uint lane) {
    ulong idx = ulong(hk) * kv_stride + slot;
    if constexpr (KV_FMT == KV_F32) {
        return *(device const float4 *)(buf + idx * 512 + lane * 16);
    } else if constexpr (KV_FMT == KV_F16) {
        return float4(*(device const half4 *)(buf + idx * 256 + lane * 8));
    } else if constexpr (KV_FMT == KV_Q8) {
        device const kv_q8_head *h = (device const kv_q8_head *)buf + idx;
        char4 q = *(device const char4 *)(h->q + lane * 4);
        return float4(q) * float(h->s[lane >> 3]);
    } else {
        device const kv_q4_head *h = (device const kv_q4_head *)buf + idx;
        uchar2 pk = *(device const uchar2 *)(h->q + lane * 2);
        float sc = float(h->s[lane >> 3]);
        float mnf = float(h->mn[lane >> 3]);
        return float4(float(pk.x & 15u), float(pk.x >> 4), float(pk.y & 15u), float(pk.y >> 4)) * sc + mnf;
    }
}

template <uint KV_FMT>
inline half4 kv_load_h4(device const char *buf, ulong kv_stride, uint hk, uint slot, uint lane) {
    ulong idx = ulong(hk) * kv_stride + slot;
    if constexpr (KV_FMT == KV_F32) {
        return half4(*(device const float4 *)(buf + idx * 512 + lane * 16));
    } else if constexpr (KV_FMT == KV_F16) {
        return *(device const half4 *)(buf + idx * 256 + lane * 8);
    } else if constexpr (KV_FMT == KV_Q8) {
        device const kv_q8_head *h = (device const kv_q8_head *)buf + idx;
        char4 q = *(device const char4 *)(h->q + lane * 4);
        return half4(q) * h->s[lane >> 3];
    } else {
        device const kv_q4_head *h = (device const kv_q4_head *)buf + idx;
        uchar2 pk = *(device const uchar2 *)(h->q + lane * 2);
        half sc = h->s[lane >> 3];
        half mnf = h->mn[lane >> 3];
        return half4(half(pk.x & 15u), half(pk.x >> 4), half(pk.y & 15u), half(pk.y >> 4)) * sc + mnf;
    }
}

template <uint KV_FMT>
inline float kv_load_scalar(device const char *buf, ulong kv_stride, uint hk, uint slot, uint d) {
    ulong idx = ulong(hk) * kv_stride + slot;
    if constexpr (KV_FMT == KV_F32) {
        return ((device const float *)buf)[idx * 128 + d];
    } else if constexpr (KV_FMT == KV_F16) {
        return float(((device const half *)buf)[idx * 128 + d]);
    } else if constexpr (KV_FMT == KV_Q8) {
        device const kv_q8_head *h = (device const kv_q8_head *)buf + idx;
        return float(h->q[d]) * float(h->s[d >> 5]);
    } else {
        device const kv_q4_head *h = (device const kv_q4_head *)buf + idx;
        uchar b = h->q[d >> 1];
        float qv = float((d & 1u) ? (b >> 4) : (b & 15u));
        return qv * float(h->s[d >> 5]) + float(h->mn[d >> 5]);
    }
}

#define KV_INST(name, ...) \
    template [[host_name(#name)]] kernel void name<KV_F32>(__VA_ARGS__); \
    template [[host_name(#name "_f16")]] kernel void name<KV_F16>(__VA_ARGS__); \
    template [[host_name(#name "_q8")]] kernel void name<KV_Q8>(__VA_ARGS__); \
    template [[host_name(#name "_q4")]] kernel void name<KV_Q4>(__VA_ARGS__);

struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q5_0 { half d; uint8_t qh[4]; uint8_t qs[16]; };
struct block_q4_K { half d; half dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct block_q6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; };
struct block_iq2_xxs { half d; uint16_t qs[32]; };
struct block_q2_0 { half d; uint8_t qs[16]; };
struct block_iq4_nl { half d; uint8_t qs[16]; };

constant int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Pre-encoded IEEE-754 half bit patterns for iq2xxs_grid ({8,25,43} -> {0x4800,0x4e40,0x5160}):
// single 128-bit ulong2 load + 64-bit SWAR sign-bit expansion (bitwise identical FP32).
constant ulong2 iq2xxs_grid_h2[256] = {
    ulong2(0x4800480048004800ULL, 0x4800480048004800ULL), ulong2(0x4800480048005160ULL, 0x4800480048004800ULL),
    ulong2(0x480048004e404e40ULL, 0x4800480048004800ULL), ulong2(0x4800480051604800ULL, 0x4800480048004800ULL),
    ulong2(0x4800480051605160ULL, 0x4800480048004800ULL), ulong2(0x48004e4048004e40ULL, 0x4800480048004800ULL),
    ulong2(0x48004e404e404800ULL, 0x4800480048004800ULL), ulong2(0x4800516048004800ULL, 0x4800480048004800ULL),
    ulong2(0x4800516048005160ULL, 0x4800480048004800ULL), ulong2(0x4800516051604800ULL, 0x4800480048004800ULL),
    ulong2(0x4800516051605160ULL, 0x4800480048004800ULL), ulong2(0x4e40480048004e40ULL, 0x4800480048004800ULL),
    ulong2(0x4e4048004e404800ULL, 0x4800480048004800ULL), ulong2(0x4e404e4048004800ULL, 0x4800480048004800ULL),
    ulong2(0x4e404e4051604800ULL, 0x4800480048004800ULL), ulong2(0x4e40516048004e40ULL, 0x4800480048004800ULL),
    ulong2(0x4e4051604e404800ULL, 0x4800480048004800ULL), ulong2(0x5160480048004800ULL, 0x4800480048004800ULL),
    ulong2(0x5160480048005160ULL, 0x4800480048004800ULL), ulong2(0x5160480051605160ULL, 0x4800480048004800ULL),
    ulong2(0x5160516048005160ULL, 0x4800480048004800ULL), ulong2(0x4800480048004e40ULL, 0x4800480048004e40ULL),
    ulong2(0x480048004e404800ULL, 0x4800480048004e40ULL), ulong2(0x48004e4048004800ULL, 0x4800480048004e40ULL),
    ulong2(0x48004e404e404e40ULL, 0x4800480048004e40ULL), ulong2(0x4e40480048004800ULL, 0x4800480048004e40ULL),
    ulong2(0x516048004e404800ULL, 0x4800480048004e40ULL), ulong2(0x51604e4051604800ULL, 0x4800480048004e40ULL),
    ulong2(0x4800480048004800ULL, 0x4800480048005160ULL), ulong2(0x4800480048005160ULL, 0x4800480048005160ULL),
    ulong2(0x4800516048005160ULL, 0x4800480048005160ULL), ulong2(0x5160480048005160ULL, 0x4800480048005160ULL),
    ulong2(0x4800480048004e40ULL, 0x480048004e404800ULL), ulong2(0x480048004e404800ULL, 0x480048004e404800ULL),
    ulong2(0x48004e4048004800ULL, 0x480048004e404800ULL), ulong2(0x4800516048004e40ULL, 0x480048004e404800ULL),
    ulong2(0x480051604e404800ULL, 0x480048004e404800ULL), ulong2(0x4e40480048004800ULL, 0x480048004e404800ULL),
    ulong2(0x4e40480048005160ULL, 0x480048004e404800ULL), ulong2(0x4e40480051604800ULL, 0x480048004e404800ULL),
    ulong2(0x4e40516048004800ULL, 0x480048004e404800ULL), ulong2(0x5160480048004e40ULL, 0x480048004e404800ULL),
    ulong2(0x516048004e404800ULL, 0x480048004e404800ULL), ulong2(0x51604e4048004800ULL, 0x480048004e404800ULL),
    ulong2(0x516051604e404800ULL, 0x480048004e404800ULL), ulong2(0x4800480048004800ULL, 0x480048004e404e40ULL),
    ulong2(0x4800480048005160ULL, 0x480048004e404e40ULL), ulong2(0x4800480051604800ULL, 0x480048004e404e40ULL),
    ulong2(0x4800516048004800ULL, 0x480048004e404e40ULL), ulong2(0x4e4048004e405160ULL, 0x480048004e404e40ULL),
    ulong2(0x4e40516051604e40ULL, 0x480048004e404e40ULL), ulong2(0x5160480048004800ULL, 0x480048004e404e40ULL),
    ulong2(0x51604e4048004e40ULL, 0x480048004e404e40ULL), ulong2(0x4800480051604e40ULL, 0x480048004e405160ULL),
    ulong2(0x48004e4048004800ULL, 0x480048004e405160ULL), ulong2(0x4e40480048004800ULL, 0x480048004e405160ULL),
    ulong2(0x516048004e404800ULL, 0x480048004e405160ULL), ulong2(0x516051604e404800ULL, 0x480048004e405160ULL),
    ulong2(0x4800480048004800ULL, 0x4800480051604800ULL), ulong2(0x480048004e404e40ULL, 0x4800480051604800ULL),
    ulong2(0x4800480051604800ULL, 0x4800480051604800ULL), ulong2(0x48004e404e404800ULL, 0x4800480051604800ULL),
    ulong2(0x4800516051604800ULL, 0x4800480051604800ULL), ulong2(0x4e40480048004e40ULL, 0x4800480051604800ULL),
    ulong2(0x4e4048004e404800ULL, 0x4800480051604800ULL), ulong2(0x4e404e4048004800ULL, 0x4800480051604800ULL),
    ulong2(0x4e404e4048005160ULL, 0x4800480051604800ULL), ulong2(0x5160480051604800ULL, 0x4800480051604800ULL),
    ulong2(0x480048004e404800ULL, 0x4800480051604e40ULL), ulong2(0x4e40480048004800ULL, 0x4800480051604e40ULL),
    ulong2(0x4800480048005160ULL, 0x4800480051605160ULL), ulong2(0x48004e404e404800ULL, 0x4800480051605160ULL),
    ulong2(0x4800480048004e40ULL, 0x48004e4048004800ULL), ulong2(0x480048004e404800ULL, 0x48004e4048004800ULL),
    ulong2(0x48004e4048004800ULL, 0x48004e4048004800ULL), ulong2(0x4800516048004e40ULL, 0x48004e4048004800ULL),
    ulong2(0x4e40480048004800ULL, 0x48004e4048004800ULL), ulong2(0x4e40516048004800ULL, 0x48004e4048004800ULL),
    ulong2(0x516048004e404800ULL, 0x48004e4048004800ULL), ulong2(0x51604e4048004800ULL, 0x48004e4048004800ULL),
    ulong2(0x51604e404e404e40ULL, 0x48004e4048004800ULL), ulong2(0x4800480048004800ULL, 0x48004e4048004e40ULL),
    ulong2(0x4800480051604800ULL, 0x48004e4048004e40ULL), ulong2(0x4800516048004800ULL, 0x48004e4048004e40ULL),
    ulong2(0x4e404e4048004800ULL, 0x48004e4048004e40ULL), ulong2(0x4e404e4051605160ULL, 0x48004e4048004e40ULL),
    ulong2(0x5160480048004800ULL, 0x48004e4048004e40ULL), ulong2(0x480051604e404800ULL, 0x48004e4048005160ULL),
    ulong2(0x4e4048004e404e40ULL, 0x48004e4048005160ULL), ulong2(0x4800480048004800ULL, 0x48004e404e404800ULL),
    ulong2(0x4800480051604800ULL, 0x48004e404e404800ULL), ulong2(0x4800516048004800ULL, 0x48004e404e404800ULL),
    ulong2(0x480051604e404e40ULL, 0x48004e404e404800ULL), ulong2(0x4e40480051604e40ULL, 0x48004e404e404800ULL),
    ulong2(0x5160480048004800ULL, 0x48004e404e404800ULL), ulong2(0x48004e4051604800ULL, 0x48004e404e404e40ULL),
    ulong2(0x4e40516048005160ULL, 0x48004e404e404e40ULL), ulong2(0x4800480048004800ULL, 0x48004e404e405160ULL),
    ulong2(0x48004e404e405160ULL, 0x48004e404e405160ULL), ulong2(0x4800480048004e40ULL, 0x48004e4051604800ULL),
    ulong2(0x480048004e404800ULL, 0x48004e4051604800ULL), ulong2(0x48004e4048004800ULL, 0x48004e4051604800ULL),
    ulong2(0x4e40480048004800ULL, 0x48004e4051604800ULL), ulong2(0x5160480048004e40ULL, 0x48004e4051604800ULL),
    ulong2(0x4800480048004800ULL, 0x48004e4051604e40ULL), ulong2(0x480048004e404e40ULL, 0x48004e4051604e40ULL),
    ulong2(0x5160516048004800ULL, 0x48004e4051604e40ULL), ulong2(0x4e404e4048004e40ULL, 0x48004e4051605160ULL),
    ulong2(0x4800480048004800ULL, 0x4800516048004800ULL), ulong2(0x4800480048005160ULL, 0x4800516048004800ULL),
    ulong2(0x4800480051605160ULL, 0x4800516048004800ULL), ulong2(0x4e4048004e404800ULL, 0x4800516048004800ULL),
    ulong2(0x4e40516048004e40ULL, 0x4800516048004800ULL), ulong2(0x5160480048004800ULL, 0x4800516048004800ULL),
    ulong2(0x5160480048005160ULL, 0x4800516048004800ULL), ulong2(0x4800516051604e40ULL, 0x4800516048004e40ULL),
    ulong2(0x4e40480051604800ULL, 0x4800516048004e40ULL), ulong2(0x4800480048004800ULL, 0x4800516048005160ULL),
    ulong2(0x4800480048005160ULL, 0x4800516048005160ULL), ulong2(0x4800480048004e40ULL, 0x480051604e404800ULL),
    ulong2(0x480048004e404800ULL, 0x480051604e404800ULL), ulong2(0x48004e4048004800ULL, 0x480051604e404800ULL),
    ulong2(0x4e40480048004800ULL, 0x480051604e404800ULL), ulong2(0x4e404e404e405160ULL, 0x480051604e404800ULL),
    ulong2(0x4800480048004800ULL, 0x480051604e404e40ULL), ulong2(0x4e40480048004e40ULL, 0x480051604e404e40ULL),
    ulong2(0x4e4051604e404800ULL, 0x480051604e404e40ULL), ulong2(0x51604e4048004800ULL, 0x480051604e405160ULL),
    ulong2(0x4800480051604800ULL, 0x4800516051604800ULL), ulong2(0x4800516048004800ULL, 0x4800516051604800ULL),
    ulong2(0x51604e404e404800ULL, 0x4800516051604800ULL), ulong2(0x4e4048004e404800ULL, 0x4800516051605160ULL),
    ulong2(0x4800480048004e40ULL, 0x4e40480048004800ULL), ulong2(0x480048004e404800ULL, 0x4e40480048004800ULL),
    ulong2(0x48004e4048004800ULL, 0x4e40480048004800ULL), ulong2(0x48004e4051604800ULL, 0x4e40480048004800ULL),
    ulong2(0x4800516048004e40ULL, 0x4e40480048004800ULL), ulong2(0x480051604e404800ULL, 0x4e40480048004800ULL),
    ulong2(0x4e40480048004800ULL, 0x4e40480048004800ULL), ulong2(0x4e40480051604800ULL, 0x4e40480048004800ULL),
    ulong2(0x4e404e404e405160ULL, 0x4e40480048004800ULL), ulong2(0x4e40516048004800ULL, 0x4e40480048004800ULL),
    ulong2(0x5160480048004e40ULL, 0x4e40480048004800ULL), ulong2(0x516048004e404800ULL, 0x4e40480048004800ULL),
    ulong2(0x51604e4048004800ULL, 0x4e40480048004800ULL), ulong2(0x4800480048004800ULL, 0x4e40480048004e40ULL),
    ulong2(0x4800516048004800ULL, 0x4e40480048004e40ULL), ulong2(0x4e40516048004e40ULL, 0x4e40480048004e40ULL),
    ulong2(0x5160480048004800ULL, 0x4e40480048004e40ULL), ulong2(0x516048004e404e40ULL, 0x4e40480048004e40ULL),
    ulong2(0x4800480048004e40ULL, 0x4e40480048005160ULL), ulong2(0x48004e4048004800ULL, 0x4e40480048005160ULL),
    ulong2(0x4e40480051604800ULL, 0x4e40480048005160ULL), ulong2(0x4e404e404e405160ULL, 0x4e40480048005160ULL),
    ulong2(0x4e40516051604800ULL, 0x4e40480048005160ULL), ulong2(0x4800480048004800ULL, 0x4e4048004e404800ULL),
    ulong2(0x4800480051604800ULL, 0x4e4048004e404800ULL), ulong2(0x4800516048004800ULL, 0x4e4048004e404800ULL),
    ulong2(0x5160480048004800ULL, 0x4e4048004e404800ULL), ulong2(0x51604e4051604e40ULL, 0x4e4048004e404800ULL),
    ulong2(0x48004e4048005160ULL, 0x4e4048004e404e40ULL), ulong2(0x480051604e404800ULL, 0x4e4048004e404e40ULL),
    ulong2(0x4800480048004800ULL, 0x4e4048004e405160ULL), ulong2(0x4800480048004e40ULL, 0x4e40480051604800ULL),
    ulong2(0x480048004e404800ULL, 0x4e40480051604800ULL), ulong2(0x48004e4048004800ULL, 0x4e40480051604800ULL),
    ulong2(0x4e40480048004800ULL, 0x4e40480051604800ULL), ulong2(0x4e4048004e404e40ULL, 0x4e40480051604800ULL),
    ulong2(0x4800480048004800ULL, 0x4e40480051604e40ULL), ulong2(0x4e404e4051604800ULL, 0x4e40480051604e40ULL),
    ulong2(0x4e40516048004e40ULL, 0x4e40480051604e40ULL), ulong2(0x5160480048005160ULL, 0x4e40480051604e40ULL),
    ulong2(0x4e4048004e404e40ULL, 0x4e40480051605160ULL), ulong2(0x51604e4048004800ULL, 0x4e40480051605160ULL),
    ulong2(0x4800480048004800ULL, 0x4e404e4048004800ULL), ulong2(0x4800480051604800ULL, 0x4e404e4048004800ULL),
    ulong2(0x48004e4048004e40ULL, 0x4e404e4048004800ULL), ulong2(0x48004e4051604e40ULL, 0x4e404e4048004800ULL),
    ulong2(0x4800516048004800ULL, 0x4e404e4048004800ULL), ulong2(0x5160480048004800ULL, 0x4e404e4048004800ULL),
    ulong2(0x5160480051604800ULL, 0x4e404e4048004800ULL), ulong2(0x480048004e404800ULL, 0x4e404e4048004e40ULL),
    ulong2(0x4e40480048005160ULL, 0x4e404e4048004e40ULL), ulong2(0x516051604e404800ULL, 0x4e404e4048004e40ULL),
    ulong2(0x51604e4048004e40ULL, 0x4e404e4048005160ULL), ulong2(0x51604e4048004800ULL, 0x4e404e404e404800ULL),
    ulong2(0x51604e4048005160ULL, 0x4e404e404e404800ULL), ulong2(0x4800480051605160ULL, 0x4e404e404e404e40ULL),
    ulong2(0x4800480048004e40ULL, 0x4e404e404e405160ULL), ulong2(0x4e404e404e404800ULL, 0x4e404e404e405160ULL),
    ulong2(0x4800480048004800ULL, 0x4e404e4051604800ULL), ulong2(0x48004e4048004e40ULL, 0x4e404e4051604800ULL),
    ulong2(0x48004e4051604e40ULL, 0x4e404e4051604800ULL), ulong2(0x4e4051604e404800ULL, 0x4e404e4051604800ULL),
    ulong2(0x4e40480048004800ULL, 0x4e404e4051604e40ULL), ulong2(0x4800480051604800ULL, 0x4e404e4051605160ULL),
    ulong2(0x480048004e404800ULL, 0x4e40516048004800ULL), ulong2(0x48004e4048004800ULL, 0x4e40516048004800ULL),
    ulong2(0x4e40480048004800ULL, 0x4e40516048004800ULL), ulong2(0x4e40516051604800ULL, 0x4e40516048004800ULL),
    ulong2(0x4800480048004800ULL, 0x4e40516048004e40ULL), ulong2(0x4e404e404e404e40ULL, 0x4e40516048004e40ULL),
    ulong2(0x48004e4051604800ULL, 0x4e40516048005160ULL), ulong2(0x4e40516048004800ULL, 0x4e40516048005160ULL),
    ulong2(0x4800480048004800ULL, 0x4e4051604e404800ULL), ulong2(0x480048004e404e40ULL, 0x4e4051604e404800ULL),
    ulong2(0x48004e4048004800ULL, 0x4e4051604e404e40ULL), ulong2(0x48004e4048005160ULL, 0x4e4051604e404e40ULL),
    ulong2(0x516048004e404800ULL, 0x4e4051604e404e40ULL), ulong2(0x4e40480048005160ULL, 0x4e40516051604800ULL),
    ulong2(0x4800480048004800ULL, 0x5160480048004800ULL), ulong2(0x4800480048005160ULL, 0x5160480048004800ULL),
    ulong2(0x4800480051605160ULL, 0x5160480048004800ULL), ulong2(0x4e40480048004e40ULL, 0x5160480048004800ULL),
    ulong2(0x5160480048005160ULL, 0x5160480048004800ULL), ulong2(0x480048004e404800ULL, 0x5160480048004e40ULL),
    ulong2(0x48004e4051604800ULL, 0x5160480048004e40ULL), ulong2(0x4e40480048004800ULL, 0x5160480048004e40ULL),
    ulong2(0x48004e4048004e40ULL, 0x5160480048005160ULL), ulong2(0x4800480048004e40ULL, 0x516048004e404800ULL),
    ulong2(0x480048004e404800ULL, 0x516048004e404800ULL), ulong2(0x48004e4048004800ULL, 0x516048004e404800ULL),
    ulong2(0x48004e404e404e40ULL, 0x516048004e404800ULL), ulong2(0x4e40480048004800ULL, 0x516048004e404800ULL),
    ulong2(0x4e40516048004800ULL, 0x516048004e404800ULL), ulong2(0x4800480048004800ULL, 0x516048004e404e40ULL),
    ulong2(0x4e4048004e405160ULL, 0x516048004e404e40ULL), ulong2(0x51604e404e404800ULL, 0x516048004e404e40ULL),
    ulong2(0x4800480051604e40ULL, 0x516048004e405160ULL), ulong2(0x4e40480048004800ULL, 0x516048004e405160ULL),
    ulong2(0x4e40516048004800ULL, 0x516048004e405160ULL), ulong2(0x4800480048005160ULL, 0x5160480051604800ULL),
    ulong2(0x480048004e404800ULL, 0x5160480051604e40ULL), ulong2(0x48004e4048004e40ULL, 0x5160480051605160ULL),
    ulong2(0x480048004e404800ULL, 0x51604e4048004800ULL), ulong2(0x48004e4048004800ULL, 0x51604e4048004800ULL),
    ulong2(0x480051604e404800ULL, 0x51604e4048004800ULL), ulong2(0x4e40480048004800ULL, 0x51604e4048004800ULL),
    ulong2(0x5160516048004e40ULL, 0x51604e4048004800ULL), ulong2(0x48004e404e405160ULL, 0x51604e4048004e40ULL),
    ulong2(0x5160480048004800ULL, 0x51604e4048004e40ULL), ulong2(0x4e4048004e404e40ULL, 0x51604e4048005160ULL),
    ulong2(0x4800480048004800ULL, 0x51604e404e404800ULL), ulong2(0x4800516048005160ULL, 0x51604e404e404800ULL),
    ulong2(0x4e4048004e404800ULL, 0x51604e404e404800ULL), ulong2(0x4e404e4048004e40ULL, 0x51604e404e404e40ULL),
    ulong2(0x5160480048004e40ULL, 0x51604e4051604800ULL), ulong2(0x4800516048004800ULL, 0x51604e4051604e40ULL),
    ulong2(0x4800480048005160ULL, 0x5160516048004800ULL), ulong2(0x4e404e4048004800ULL, 0x5160516048004800ULL),
    ulong2(0x516048004e404e40ULL, 0x5160516048004800ULL), ulong2(0x4800480051604e40ULL, 0x5160516048004e40ULL),
    ulong2(0x4800480048004800ULL, 0x5160516048005160ULL), ulong2(0x48004e4051604800ULL, 0x516051604e404800ULL),
    ulong2(0x4e404e4048004800ULL, 0x5160516051604800ULL), ulong2(0x480048004e404800ULL, 0x5160516051604e40ULL),
};
inline void iq2_unpack8(uint aux0, uint aux1, uint l, thread float4 &w0, thread float4 &w1) {
    ulong2 g = iq2xxs_grid_h2[(aux0 >> (8 * l)) & 0xFFu];
    uint s7 = (aux1 >> (7 * l)) & 0x7Fu;
    uint signs = s7 | ((popcount(s7) & 1u) << 7);
    ulong m0 = (ulong(signs & 0xFu) * 0x1000200040008000ULL) & 0x8000800080008000ULL;
    ulong m1 = (ulong(signs >> 4)   * 0x1000200040008000ULL) & 0x8000800080008000ULL;
    w0 = float4(as_type<half4>(g.x ^ m0));
    w1 = float4(as_type<half4>(g.y ^ m1));
}

// Zero-LUT, zero-TG 32-bit SWAR Q2_0 unpack (zero 64-bit mul on Apple9):
// scatters 4 x 2-bit values into 4 IEEE-754 half lanes at 1024.h + {0,1,2,3} and subtracts 1025.h -> exact {-1, 0, 1, 2}.
inline float4 q2_unpack4(uint q) {
    uint lo = ((q * 0x00004001u) & 0x00030003u) | 0x64006400u;
    uint hi = (((q >> 4u) * 0x00004001u) & 0x00030003u) | 0x64006400u;
    return float4(as_type<half4>(uint2(lo, hi)) - half4(1025.h));
}

inline float safe_tanh(float x) { return tanh(clamp(x, -20.f, 20.f)); }
inline float4 safe_tanh4(float4 x) { return tanh(clamp(x, float4(-20.f), float4(20.f))); }
inline float softcap(float x, float c) { return safe_tanh(x / c) * c; }
inline float sigm(float x) { return 1.f / (1.f + exp(-x)); }

// Row kernels use 192 threads (6 simdgroups), 3 float4s (12 elements) of the 2304 elements per thread.
constant uint TGN = 192, PER4 = 3, NSG = 6;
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

// Router: sigmoid scores, top-K (K = 1..8) by score + bias, weights = score / sum * 8.
// Slots K..7 receive id = 0xFFFFFFFFu, w = 0.0f so 8-slot strides remain unchanged everywhere.
inline uint moe_top_k(uint use_map) {
    uint k = (use_map >> 16) & 0xFu;
    return (k >= 1u && k <= 8u) ? k : 8u;
}
inline void topK(device const float *logits, device const float *bias, uint lane, uint K, thread uint *ids, thread float *w) {
    float sc[4], key[4];
    for (uint j = 0; j < 4; j++) {
        uint e = lane + 32 * j;
        sc[j] = sigm(logits[e]);
        key[j] = sc[j] + bias[e];
    }
    float total = 0.f;
    for (uint k = 0; k < K; k++) {
        float best = -1e38f; uint bj = 0;
        for (uint j = 0; j < 4; j++) if (key[j] > best) { best = key[j]; bj = j; }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float s = simd_sum((lane == win % 32) ? sc[win / 32] : 0.f);
        if (lane == win % 32) key[win / 32] = -1e38f;
        ids[k] = win; w[k] = s; total += s;
    }
    float norm = 8.f / (total + 1e-20f);
    for (uint k = 0; k < K; k++) w[k] *= norm;
    for (uint k = K; k < 8u; k++) { ids[k] = 0xFFFFFFFFu; w[k] = 0.f; }
}
inline void top8(device const float *logits, device const float *bias, uint lane, thread uint *ids, thread float *w) {
    topK(logits, bias, lane, 8u, ids, w);
}

// ---------------------------------------------------------------- embedding + norm
kernel void embed_norm(device const char *W [[buffer(0)]], device float *out [[buffer(1)]],
                       constant uint &tok [[buffer(2)]], device const float *nw [[buffer(3)]],
                       uint t [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    device const block_q8_0 *b = (device const block_q8_0 *)(W + ulong(tok) * (H / 32) * 34);
    float4 v[PER4]; float ss = 0.f;
    for (uint k = 0; k < PER4; k++) {
        uint idx4 = t + TGN * k;
        uint i = idx4 * 4;
        device const block_q8_0 *bk = b + i / 32;
        v[k] = float(bk->d) * float4(char4(*(device const packed_char4 *)(bk->qs + (i % 32))));
        ss += dot(v[k], v[k]);
    }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    device float4 *out4 = (device float4 *)out;
    device const float4 *nw4 = (device const float4 *)nw;
    for (uint k = 0; k < PER4; k++) { uint idx4 = t + TGN * k; out4[idx4] = v[k] * inv * nw4[idx4]; }
}

inline float4 deq_q4_K_4(device const block_q4_K *row_b, uint i) {
    uint sb = i / 256, rem = i % 256;
    uint g = rem / 64, is_hi = (rem % 64) >= 32 ? 1u : 0u, l0 = rem % 32;
    uint js = 2 * g + is_hi;
    device const block_q4_K *bk = row_b + sb;
    float sc, mn;
    if (js < 4) { sc = float(bk->scales[js] & 63); mn = float(bk->scales[js + 4] & 63); }
    else {
        sc = float((bk->scales[js + 4] & 0xF) | ((bk->scales[js - 4] >> 6) << 4));
        mn = float((bk->scales[js + 4] >> 4) | ((bk->scales[js] >> 6) << 4));
    }
    uchar4 q = uchar4(*(device const packed_uchar4 *)(bk->qs + g * 32 + l0));
    float4 vals = float4(is_hi ? (q >> 4) : (q & 0xF));
    return float(bk->d) * sc * vals - float(bk->dmin) * mn;
}

kernel void embed_norm_q4_K(device const char *W [[buffer(0)]], device float *out [[buffer(1)]],
                            constant uint &tok [[buffer(2)]], device const float *nw [[buffer(3)]],
                            uint t [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    device const block_q4_K *b = (device const block_q4_K *)(W + ulong(tok) * (H / 256) * 144);
    float4 v[PER4]; float ss = 0.f;
    for (uint k = 0; k < PER4; k++) {
        uint idx4 = t + TGN * k;
        v[k] = deq_q4_K_4(b, idx4 * 4);
        ss += dot(v[k], v[k]);
    }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    device float4 *out4 = (device float4 *)out;
    device const float4 *nw4 = (device const float4 *)nw;
    for (uint k = 0; k < PER4; k++) { uint idx4 = t + TGN * k; out4[idx4] = v[k] * inv * nw4[idx4]; }
}

// ---------------------------------------------------------------- attention-residual mix
// Sources: slots[idx[0..nblk-1]] then urms(partial). One threadgroup (576 threads, 18 SGs, 1 float4/thread) per query row.
// raw: output = partial unchanged (layer 0). write_slot >= 0: store urms(partial) there.
// has_norm: apply RMSNorm with the weight at byte offset norm_off[q] of W to output row q.
struct MIXK { uint nblk; uint nq; uint raw; int write_slot; uint has_norm; uint idx[11]; ulong norm_off[4]; uint rinv_base; uint pad; };
inline float tg_sum18(float v, threadgroup float *s, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) s[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint k = 0; k < 18; k++) tot += s[k];
    return tot;
}
kernel void mixk(device float *slots [[buffer(0)]], device const float *partial [[buffer(1)]],
                 device const float *query [[buffer(2)]], device float *out [[buffer(3)]],
                 constant MIXK &p [[buffer(4)]], device const char *W [[buffer(5)]], device float *rinv [[buffer(6)]],
                 uint q [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[18];
    threadgroup float part[18][11];
    device const float4 *p4 = (device const float4 *)partial;
    device float4 *sl4 = (device float4 *)slots;
    device float4 *out4 = (device float4 *)(out + q * H);
    const uint H4 = H / 4;
    float4 pv = p4[t];
    float inv = rsqrt(tg_sum18(dot(pv, pv), scratch, sg, lane) / float(H) + EPS);
    float4 pvn = pv * inv;
    if (p.write_slot >= 0 && q == 0) sl4[uint(p.write_slot) * H4 + t] = pvn;
    float4 o;
    if (p.raw) {
        o = pv;
    } else {
        uint ns = p.nblk + 1;
        device const float4 *qv = (device const float4 *)(query + q * H);
        float4 qi = qv[t];
        for (uint s = 0; s < p.nblk; s++) {
            float v = simd_sum(dot(sl4[p.idx[s] * H4 + t], qi));
            if (lane == 0) part[sg][s] = v;
        }
        {
            float v = simd_sum(dot(pvn, qi));
            if (lane == 0) part[sg][p.nblk] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lg[11]; float mx = -INFINITY;
        for (uint s = 0; s < ns; s++) {
            float v = 0.f;
            for (uint k = 0; k < 18; k++) v += part[k][s];
            lg[s] = v * rsqrt(float(H));
            mx = max(mx, lg[s]);
        }
        float den = 0.f;
        for (uint s = 0; s < ns; s++) { lg[s] = exp(lg[s] - mx); den += lg[s]; }
        float iden = 1.f / den;
        o = lg[p.nblk] * pvn;
        for (uint s = 0; s < p.nblk; s++) o += lg[s] * sl4[p.idx[s] * H4 + t];
        o *= iden;
    }
    float inv2 = rsqrt(tg_sum18(dot(o, o), scratch, sg, lane) / float(H) + EPS);
    if (t == 0) rinv[p.rinv_base + q] = inv2;
    if (p.has_norm) {
        device const float4 *nw4 = (device const float4 *)(W + p.norm_off[q]);
        o *= inv2 * nw4[t];
    }
    out4[t] = o;
}

// RMSNorm rows in place: row row[r] of x with the weight at byte offset norm_off[r] of W (576 threads = 1 float4/thread).
struct NORMS { ulong norm_off[4]; uint row[4]; };
kernel void norm_rows(device float *x [[buffer(0)]], device const char *W [[buffer(1)]], constant NORMS &p [[buffer(2)]],
                      uint r [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[18];
    device float4 *xr = (device float4 *)(x + p.row[r] * H);
    float4 v = xr[t];
    float inv = rsqrt(tg_sum18(dot(v, v), scratch, sg, lane) / float(H) + EPS);
    device const float4 *nw4 = (device const float4 *)(W + p.norm_off[r]);
    xr[t] = v * inv * nw4[t];
}

// ---------------------------------------------------------------- segmented Q8_0 matvec
// Several weight tensors with the same column count in one dispatch. Segment k covers rows
// [row0, row0 + rows) of the dispatch, reads input `in` (buffers 1-3) and writes y[out_off + r].
// Epilogues: 0 plain; 1 final logits (softcap 30, padded vocab -inf) + per-TG argmax -> yout;
// 2/3 short conv (state at buffer 5, taps at ep_conv_off) then + resid (2) or alone (3) -> buffer 7;
// 4 greedy-only lm_head: skips softcap and logit write, writes per-TG (max, idx) -> yout.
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
    threadgroup float bv[4];
    threadgroup uint bi[4];
    uint r0 = (tg * 4 + sg) * R;
    if (r0 >= p.total_rows) {
        if ((p.ep == 1 || p.ep == 4) && lane == 0) { bv[sg] = -INFINITY; bi[sg] = 0xFFFFFFFFu; }
        if (p.ep == 1 || p.ep == 4) threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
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
        half wd[R]; char4 qa[R], qb[R];
        for (uint r = 0; r < R; r++) {
            device const block_q8_0 *bk = (device const block_q8_0 *)(wbase + ulong(r) * p.row_bytes) + ib;
            device const packed_char4 *qq = (device const packed_char4 *)(bk->qs + part * 8);
            wd[r] = bk->d; qa[r] = char4(qq[0]); qb[r] = char4(qq[1]);
        }
        for (uint r = 0; r < R; r++) {
            acc[r] += float(wd[r]) * (dot(float4(qa[r]), xa) + dot(float4(qb[r]), xb));
        }
    }
    float best = -INFINITY; uint bidx = 0xFFFFFFFFu;
    for (uint r = 0; r < R; r++) {
        float v = simd_sum(acc[r]);
        if (lane != 0) continue;
        uint row = local0 + r;
        if (p.ep == 0) {
            y[s.out_off + row] = v;
        } else if (p.ep == 1 || p.ep == 4) {
            uint grow = s.out_off + row;
            if (grow < 200058) {
                float lv = p.ep == 1 ? softcap(v, 30.f) : v;
                if (p.ep == 1) y[grow] = lv;
                if (lv > best) { best = lv; bidx = grow; }
            } else if (p.ep == 1) {
                y[grow] = -INFINITY;
            }
        } else {
            device const float *cw = (device const float *)(W + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
            state[row] = s1; state[H + row] = s2; state[2 * H + row] = v;
            float a = (c + v) * p.ep_scale;
            yout[row] = p.ep == 2 ? resid[row] + a : a;
        }
    }
    if (p.ep == 1 || p.ep == 4) {
        if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
            float B = bv[0]; uint I = bi[0];
            for (uint j = 1; j < 4; j++) if (bv[j] > B || (bv[j] == B && bi[j] < I)) { B = bv[j]; I = bi[j]; }
            ((device float2 *)yout)[tg] = float2(B, as_type<float>(I));
        }
    }
}
template [[host_name("mvs_q8_0_r1")]] kernel void mvs_q8_0<1>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVS &, uint, uint, uint);
template [[host_name("mvs_q8_0_r4")]] kernel void mvs_q8_0<4>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVS &, uint, uint, uint);

// Q6_K lm_head matvec (decode): 4 simdgroups x 4 rows = 16 rows/TG, 32 lanes per 256-val superblock.
// Each lane covers two float4s (+0/+64 for qp=0 or +32/+96 for qp=1), using 1 uchar4 ql + 1 uchar4 qh.
// Supports ep == 1 (softcap + logits + per-TG argmax -> yout) and ep == 4 (greedy-only argmax -> yout).
kernel void lm_head_q6_K(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                         device float *y [[buffer(2)]], device float *yout [[buffer(3)]],
                         constant MVS &p [[buffer(4)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = 4;
    threadgroup float bv[4];
    threadgroup uint bi[4];
    SEG s = p.seg[0];
    uint local0 = (tg * 4 + sg) * R;
    if (local0 >= s.rows) {
        if (lane == 0) { bv[sg] = -INFINITY; bi[sg] = 0xFFFFFFFFu; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    uint n = lane >> 4, qp = (lane >> 3) & 1, l = (lane & 7) * 4, is = (lane >> 2) & 1;
    uint ql_off = 64 * n + 32 * qp + l, qh_off = 32 * n + l, sc_off = 8 * n + is + 2 * qp;
    uint qh_sh0 = 2 * qp, qh_sh1 = 4 + 2 * qp;
    uint nsb = p.cols / 256;
    float acc[R] = {0.f, 0.f, 0.f, 0.f};
    device const char *wbase = W + s.w_off + ulong(local0) * p.row_bytes;
    for (uint sb = 0; sb < nsb; sb++) {
        device const float *xb = x0 + sb * 256 + n * 128 + 32 * qp + l;
        float4 xa = *(device const float4 *)(xb);
        float4 xb4 = *(device const float4 *)(xb + 64);
        half ds[R];
        uchar4 qls[R], qhs[R];
        int8_t sc0[R], sc1[R];
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            device const block_q6_K *bk = (device const block_q6_K *)(wbase + ulong(r) * p.row_bytes) + sb;
            ds[r] = bk->d;
            qls[r] = uchar4(*(device const packed_uchar4 *)(bk->ql + ql_off));
            qhs[r] = uchar4(*(device const packed_uchar4 *)(bk->qh + qh_off));
            sc0[r] = bk->scales[sc_off];
            sc1[r] = bk->scales[sc_off + 4];
        }
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            float d = float(ds[r]);
            uchar4 ql = qls[r], qh = qhs[r];
            float ds0 = d * float(sc0[r]);
            float ds1 = d * float(sc1[r]);
            float4 wa = float4(int4((ql & 0xF) | (((qh >> qh_sh0) & 3) << 4)) - 32) * ds0;
            float4 wb = float4(int4((ql >>  4) | (((qh >> qh_sh1) & 3) << 4)) - 32) * ds1;
            acc[r] += dot(wa, xa) + dot(wb, xb4);
        }
    }
    float best = -INFINITY; uint bidx = 0xFFFFFFFFu;
    for (uint r = 0; r < R; r++) {
        float v = simd_sum(acc[r]);
        if (lane != 0) continue;
        uint row = s.out_off + local0 + r;
        if (row < 200058) {
            float lv = p.ep == 1 ? softcap(v, 30.f) : v;
            if (p.ep == 1) y[row] = lv;
            if (lv > best) { best = lv; bidx = row; }
        } else if (p.ep == 1) {
            y[row] = -INFINITY;
        }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float B = bv[0]; uint I = bi[0];
        for (uint j = 1; j < 4; j++) if (bv[j] > B || (bv[j] == B && bi[j] < I)) { B = bv[j]; I = bi[j]; }
        ((device float2 *)yout)[tg] = float2(B, as_type<float>(I));
    }
}

// Final argmax reduction over per-TG partials [L][nparts]: grid (L), 1024 threads -> out_tok[L].
kernel void lm_argmax(device const float2 *part [[buffer(0)]], device int *out_tok [[buffer(1)]],
                      constant uint &nparts [[buffer(2)]],
                      uint tk [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32]; threadgroup uint bi[32];
    device const float2 *pt = part + ulong(tk) * nparts;
    float B = -INFINITY; uint I = 0xFFFFFFFFu;
    for (uint k = t; k < nparts; k += 1024) {
        float2 v = pt[k]; uint idx = as_type<uint>(v.y);
        if (v.x > B || (v.x == B && idx < I)) { B = v.x; I = idx; }
    }
    float M = simd_max(B);
    uint mi = simd_min(B == M ? I : 0xFFFFFFFFu);
    if (lane == 0) { bv[sg] = M; bi[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float BB = bv[0]; uint II = bi[0];
        for (uint k = 1; k < 32; k++) if (bv[k] > BB || (bv[k] == BB && bi[k] < II)) { BB = bv[k]; II = bi[k]; }
        out_tok[tk] = int(II);
    }
}

// Two-stage 2-bit shortlist lm_head for greedy decode (138 MiB vs 380 MiB Q6_K -> 2.64x less DRAM):
// 4 rows x 256 cols per tile: 8 block_32 half scales + 32 lanes x 16 bits (8 x 2-bit symmetric {-3,-1,+1,+3}).
struct q2_lm_step4 { half d[4][8]; ushort q[4][32]; };   // 64 + 256 = 320 B (16-byte aligned)

kernel void lm_head_q2_screen(device const q2_lm_step4 *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                              device float *scores [[buffer(2)]], device float2 *tg_max [[buffer(3)]],
                              constant uint2 &p [[buffer(4)]],    // total_rows, cols
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[4];
    threadgroup uint bi[4];
    uint g4 = tg * 4 + sg;
    uint local0 = g4 * 4;
    if (local0 >= p.x) {
        if (lane == 0) { bv[sg] = -INFINITY; bi[sg] = 0xFFFFFFFFu; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    uint nsb = p.y >> 8;     // 9 for H=2304
    uint ib = lane >> 2;
    uint xoff = lane * 8;
    device const q2_lm_step4 *wt = W + ulong(g4) * nsb;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    const half4 bias2 = half4(1024.h);
    for (uint sb = 0; sb < nsb; sb++) {
        device const float4 *xv = (device const float4 *)(x0 + sb * 256 + xoff);
        float4 x0v = xv[0], x1v = xv[1];
        half4 hxa = half4(x0v) * 2.0h, hxb = half4(x1v) * 2.0h;
        float sx3 = -3.f * dot(x0v + x1v, float4(1.f));
        device const q2_lm_step4 &t = wt[sb];
        uint q0 = t.q[0][lane], q1 = t.q[1][lane], q2 = t.q[2][lane], q3 = t.q[3][lane];
        float d0 = float(t.d[0][ib]), d1 = float(t.d[1][ib]), d2 = float(t.d[2][ib]), d3 = float(t.d[3][ib]);
        #define Q2_DOT(acc, qv, dv) do { \
            ulong u0 = ((ulong((qv) & 0xFFu) * 0x0000040010004001ULL) & 0x0003000300030003ULL) | 0x6400640064006400ULL; \
            ulong u1 = ((ulong((qv) >> 8)    * 0x0000040010004001ULL) & 0x0003000300030003ULL) | 0x6400640064006400ULL; \
            half4 w0 = as_type<half4>(u0) - bias2; \
            half4 w1 = as_type<half4>(u1) - bias2; \
            acc += (dv) * (float(dot(w0, hxa) + dot(w1, hxb)) + sx3); \
        } while (0)
        Q2_DOT(acc0, q0, d0);
        Q2_DOT(acc1, q1, d1);
        Q2_DOT(acc2, q2, d2);
        Q2_DOT(acc3, q3, d3);
        #undef Q2_DOT
    }
    float v[4] = { simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3) };
    if (lane == 0) {
        float best = -INFINITY; uint bidx = 0xFFFFFFFFu;
        for (uint r = 0; r < 4; r++) {
            uint row = local0 + r;
            float sc = row < 200058u ? v[r] : -INFINITY;
            scores[row] = sc;
            if (sc > best) { best = sc; bidx = row; }
        }
        bv[sg] = best; bi[sg] = bidx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float B = bv[0]; uint I = bi[0];
        for (uint j = 1; j < 4; j++) if (bv[j] > B || (bv[j] == B && bi[j] < I)) { B = bv[j]; I = bi[j]; }
        tg_max[tg] = float2(B, as_type<float>(I));
    }
}

kernel void lm_q2_max(device const float2 *tg_max [[buffer(0)]], device uint *meta [[buffer(1)]],
                      constant uint &nparts [[buffer(2)]],
                      uint t [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32]; threadgroup uint bi[32];
    float B = -INFINITY; uint I = 0xFFFFFFFFu;
    for (uint k = t; k < nparts; k += 1024) {
        float2 v = tg_max[k]; uint idx = as_type<uint>(v.y);
        if (v.x > B || (v.x == B && idx < I)) { B = v.x; I = idx; }
    }
    float M = simd_max(B);
    uint mi = simd_min(B == M ? I : 0xFFFFFFFFu);
    if (lane == 0) { bv[sg] = M; bi[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float BB = bv[0]; uint II = bi[0];
        for (uint k = 1; k < 32; k++) if (bv[k] > BB || (bv[k] == BB && bi[k] < II)) { BB = bv[k]; II = bi[k]; }
        meta[0] = as_type<uint>(BB);
        meta[1] = II;
        meta[2] = 0u;   // bucket 0 count [gmax - 4.0, gmax] (cap 512)
        meta[6] = 0u;   // bucket 1 count [gmax - 8.0, gmax - 4.0) (cap 1024)
        meta[7] = 0u;   // bucket 2 count [gmax - 12.5, gmax - 8.0) (cap 2048)
    }
}

kernel void lm_q2_filter(device const float *scores [[buffer(0)]], device atomic_uint *meta [[buffer(1)]],
                         device uint *cand_ids [[buffer(2)]], constant float &margin [[buffer(3)]],
                         uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    float gmax = as_type<float>(atomic_load_explicit(&meta[0], memory_order_relaxed));
    float t0 = gmax - 4.0f, t1 = gmax - 8.0f, t2 = gmax - margin;
    for (uint r = gid; r < 200058u; r += gsz) {
        float sc = scores[r];
        if (sc >= t2) {
            if (sc >= t0) {
                uint slot = atomic_fetch_add_explicit(&meta[2], 1u, memory_order_relaxed);
                if (slot < 512u) cand_ids[slot] = r;
            } else if (sc >= t1) {
                uint slot = atomic_fetch_add_explicit(&meta[6], 1u, memory_order_relaxed);
                if (slot < 1024u) cand_ids[512u + slot] = r;
            } else {
                uint slot = atomic_fetch_add_explicit(&meta[7], 1u, memory_order_relaxed);
                if (slot < 2048u) cand_ids[1536u + slot] = r;
            }
        }
    }
}

// The same shortlist with the 2-bit weights split into two bit planes (code = 2 * high + low, weight = d * (2 * code - 3)).
// Inputs are rounded to 8 bits, so 32 products are one AND and one popcount per input bit, and the sums are exact integers.
// Greedy decoding scans only the high plane, half the bytes, against 5-bit inputs, and scores the best 2,048 rows with both.
// W: high[rows][72], low[rows][72] (bit i of word w is column 32 w + i), half d[rows][72], half mean_d[rows].
struct LMSP { uint rows; uint L; uint xts; uint nparts; };
constexpr constant uint LMSP_WS = 576, LMSP_META = 648, LMSP_HIST = 656, LMSP_COARSE = 912, LMSP_CAND = 1280, LMSP_VAL = 3328, LMSP_STRIDE = 5376, LMSP_K = 2048;
constexpr constant uint LMSP_SAMPLE = 4;        // one row in 4 is counted to place the cut
constexpr constant float LMSP_BIN = 0.25f;

// One threadgroup of 128 per token: input bit planes [8][72], the sum of each word, the coarse
// total, the step, a cleared histogram, and coarse planes [5][72] of the input in steps 8 times as wide.
kernel void lm_sp_prep(device const float *x0 [[buffer(0)]], device uint *o0 [[buffer(1)]], constant LMSP &p [[buffer(2)]],
                       uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float mx[4]; threadgroup int st[4];
    device const float *x = x0 + ulong(tg) * p.xts;
    device uint *o = o0 + ulong(tg) * LMSP_STRIDE;
    float m = 0.f; bool bad = false;
    for (uint w = sg; w < 72u; w += 4u) { float v = x[w * 32u + lane]; bad = bad || !isfinite(v); m = max(m, abs(v)); }
    mx[sg] = simd_any(bad) ? INFINITY : simd_max(m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = max(max(mx[0], mx[1]), max(mx[2], mx[3]));
    const float a = m > 0.f ? m / 127.f : 1.f;
    int tot = 0;
    for (uint w = sg; w < 72u; w += 4u) {
        int q = clamp(int(rint(x[w * 32u + lane] / a)), -127, 127), ws = simd_sum(q);
        int c = clamp((q + 4) >> 3, -16, 15);
        tot += simd_sum(c);
        for (uint b = 0; b < 8u; b++) { uint v = simd_or(((uint(q) >> b) & 1u) << lane); if (lane == 0) o[b * 72u + w] = v; }
        for (uint b = 0; b < 5u; b++) { uint v = simd_or(((uint(c) >> b) & 1u) << lane); if (lane == 0) o[LMSP_COARSE + b * 72u + w] = v; }
        if (lane == 0) o[LMSP_WS + w] = as_type<uint>(ws);
    }
    st[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        o[LMSP_META] = as_type<uint>(st[0] + st[1] + st[2] + st[3]);
        o[LMSP_META + 1u] = as_type<uint>(m == INFINITY ? NAN : a);     // not a number: no row wins, and the caller reports it
        o[LMSP_META + 2u] = 0u; o[LMSP_META + 3u] = 0u;
    }
    for (uint i = sg * 32u + lane; i < 256u; i += 128u) o[LMSP_HIST + i] = 0u;
}

template <uint TOP, typename P> inline int4 lmsp_dot(uint4 q, P xp, uint k) {
    int4 s = -(int4(popcount(q & xp[TOP * 18u + k])) << TOP);
    #pragma unroll
    for (uint b = 0; b < TOP; b++) s += int4(popcount(q & xp[b * 18u + k])) << b;
    return s;
}

// 256 rows per threadgroup, one per thread, for L tokens. FULL reads both planes.
template <uint L, bool FULL>
kernel void lm_sp_scan(device const uint4 *W [[buffer(0)]], device const uint4 *x0 [[buffer(1)]], device float *scores [[buffer(2)]],
                       device float2 *part [[buffer(3)]], constant LMSP &p [[buffer(4)]],
                       uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NX = FULL ? 162u : 90u, X0 = FULL ? 0u : LMSP_COARSE / 4u;     // coarse inputs are too rough for sampling
    threadgroup uint4 XP[L][NX];
    for (uint i = t; i < L * NX; i += 256u) XP[i / NX][i % NX] = x0[(i / NX) * (LMSP_STRIDE / 4u) + X0 + i % NX];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tg * 256u + t;
    const bool ok = row < 200058u;
    int4 si[L]; float4 sf[L];
    uint4 c[5] = {0, 0, 0, 0, 0};      // one token: count each plane and weigh the counts once at the end
    #pragma unroll
    for (uint l = 0; l < L; l++) { si[l] = 0; sf[l] = 0.f; }
    if (ok) {
        device const uint4 *hi = W + ulong(row) * 18u, *lo = hi + ulong(p.rows) * 18u;
        device const half4 *d = (device const half4 *)(W + ulong(p.rows) * 36u) + ulong(row) * 18u;
        for (uint k = 0; k < 18u; k++) {
            uint4 h = hi[k];
            if (FULL) {
                uint4 q = lo[k]; float4 dv = float4(d[k]);
                #pragma unroll
                for (uint l = 0; l < L; l++)
                    sf[l] += dv * float4(4 * lmsp_dot<7>(h, XP[l], k) + 2 * lmsp_dot<7>(q, XP[l], k) - 3 * as_type<int4>(XP[l][144u + k]));
            } else if (L == 1) {
                #pragma unroll
                for (uint b = 0; b < 5u; b++) c[b] += popcount(h & XP[0][b * 18u + k]);
            } else {
                #pragma unroll
                for (uint l = 0; l < L; l++) si[l] += lmsp_dot<4>(h, XP[l], k);
            }
        }
        if (L == 1 && !FULL) {
            si[0] = -(int4(c[4]) << 4);
            #pragma unroll
            for (uint b = 0; b < 4u; b++) si[0] += int4(c[b]) << b;
        }
    }
    const float md = ok ? float(((device const half *)(W + ulong(p.rows) * 45u))[row]) : 0.f;
    #pragma unroll
    for (uint l = 0; l < L; l++) {
        device const uint *m = (device const uint *)x0 + l * LMSP_STRIDE + LMSP_META;
        float v = FULL ? dot(sf[l], float4(1.f)) : float(2 * (si[l].x + si[l].y + si[l].z + si[l].w) - as_type<int>(m[0])) * md * 8.f;
        v = ok ? v * as_type<float>(m[1]) : -INFINITY;
        if (row < p.rows) scores[l * 201024u + row] = v;
        float M = simd_max(v);
        uint bi = simd_min(ok && v == M ? row : 0xFFFFFFFFu);
        if (lane == 0) part[l * p.nparts + tg * 8u + t / 32u] = float2(bi == 0xFFFFFFFFu ? -INFINITY : M, as_type<float>(bi));
    }
}
#define LMSP_INST(L) \
    template [[host_name("lm_sp_scan_" #L)]] kernel void lm_sp_scan<L, false>(device const uint4 *, device const uint4 *, device float *, device float2 *, constant LMSP &, uint, uint, uint); \
    template [[host_name("lm_sp_full_" #L)]] kernel void lm_sp_scan<L, true>(device const uint4 *, device const uint4 *, device float *, device float2 *, constant LMSP &, uint, uint, uint);
LMSP_INST(1) LMSP_INST(2) LMSP_INST(4) LMSP_INST(8)

kernel void lm_sp_hist(device const float *scores [[buffer(0)]], device const uint *meta [[buffer(1)]], device atomic_uint *hist [[buffer(2)]],
                       uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    const float gmax = as_type<float>(meta[0]);
    for (uint r = gid * LMSP_SAMPLE; r < 200058u; r += gsz * LMSP_SAMPLE) {
        float g = (gmax - scores[r]) / LMSP_BIN;
        if (g < 256.f) atomic_fetch_add_explicit(&hist[uint(g)], 1u, memory_order_relaxed);
    }
}

// The lowest score to keep, so that a little under 2,048 rows pass.
kernel void lm_sp_cut(device const uint *meta [[buffer(0)]], device uint *o [[buffer(1)]], uint t [[thread_position_in_threadgroup]]) {
    if (t != 0) return;
    uint n = o[LMSP_HIST], b = 1;
    while (b < 256u && n + o[LMSP_HIST + b] <= LMSP_K / LMSP_SAMPLE * 7u / 8u) n += o[LMSP_HIST + b++];
    o[LMSP_META + 2u] = as_type<uint>(as_type<float>(meta[0]) - float(b) * LMSP_BIN);
}

kernel void lm_sp_keep(device const float *scores [[buffer(0)]], device uint *o [[buffer(1)]],
                       uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    const float cut = as_type<float>(o[LMSP_META + 2u]);
    device atomic_uint *n = (device atomic_uint *)(o + LMSP_META + 3u);
    for (uint r = gid; r < 200058u; r += gsz) if (scores[r] >= cut) {
        uint i = atomic_fetch_add_explicit(n, 1u, memory_order_relaxed);
        if (i < LMSP_K) o[LMSP_CAND + i] = r;
    }
}

// Both planes for the kept rows, one per thread: 8 threadgroups of 256.
kernel void lm_sp_score(device const uint4 *W [[buffer(0)]], device uint *o [[buffer(1)]], device float2 *part [[buffer(2)]], constant LMSP &p [[buffer(3)]],
                        uint slot [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const bool ok = slot < o[LMSP_META + 3u];
    const uint row = ok ? o[LMSP_CAND + slot] : 0xFFFFFFFFu;
    float v = -INFINITY;
    if (ok) {
        device const uint4 *hi = W + ulong(row) * 18u, *lo = hi + ulong(p.rows) * 18u;
        device const half4 *d = (device const half4 *)(W + ulong(p.rows) * 36u) + ulong(row) * 18u;
        device const uint4 *xp = (device const uint4 *)o;
        float4 s = 0.f;
        for (uint k = 0; k < 18u; k++)
            s += float4(d[k]) * float4(4 * lmsp_dot<7>(hi[k], xp, k) + 2 * lmsp_dot<7>(lo[k], xp, k) - 3 * as_type<int4>(xp[144u + k]));
        v = dot(s, float4(1.f)) * as_type<float>(o[LMSP_META + 1u]);
    }
    o[LMSP_VAL + slot] = as_type<uint>(v);
    float M = simd_max(v);
    uint bi = simd_min(ok && v == M ? row : 0xFFFFFFFFu);
    if (lane == 0) part[slot / 32u] = float2(bi == 0xFFFFFFFFu ? -INFINITY : M, as_type<float>(bi));
}

// lm_q2_filter over the kept rows.
kernel void lm_sp_filter(device const uint *o [[buffer(0)]], device atomic_uint *meta [[buffer(1)]], device uint *cand_ids [[buffer(2)]],
                         constant float &margin [[buffer(3)]], uint slot [[thread_position_in_grid]]) {
    if (slot >= o[LMSP_META + 3u]) return;
    float g = as_type<float>(atomic_load_explicit(&meta[0], memory_order_relaxed)) - as_type<float>(o[LMSP_VAL + slot]);
    if (!(g <= margin)) return;
    uint b = g <= 4.f ? 0u : g <= 8.f ? 1u : 2u, i = atomic_fetch_add_explicit(&meta[b == 0u ? 2u : 5u + b], 1u, memory_order_relaxed);
    if (i < (512u << b)) cand_ids[(b == 0u ? 0u : b == 1u ? 512u : 1536u) + i] = o[LMSP_CAND + slot];
}

kernel void lm_q2_plan(device uint *meta [[buffer(0)]], device uint *cand_ids [[buffer(1)]],
                       uint t [[thread_position_in_threadgroup]]) {
    if (t != 0) return;
    uint c0 = min(meta[2], 512u);
    uint c1 = min(meta[6], 1024u);
    uint c2 = min(meta[7], 2048u);
    if (c0 == 0u) { cand_ids[0] = meta[1]; c0 = 1u; }
    // Keep total <= 1536 if buckets are crowded (always keeping all of bucket 0 first, then bucket 1, then bucket 2)
    uint n1 = min(c1, 1536u - c0);
    uint n2 = min(c2, 1536u - c0 - n1);
    meta[2] = c0;
    meta[6] = n1;
    meta[7] = n2;
    uint tot = c0 + n1 + n2;
    meta[3] = (tot + 3u) >> 2;
    meta[4] = 1u;
    meta[5] = 1u;
}

kernel void lm_head_q6_K_cand(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                              device const uint *meta [[buffer(2)]], device const uint *cand_ids [[buffer(3)]],
                              device float2 *part [[buffer(4)]], constant MVS &p [[buffer(5)]],
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[4];
    threadgroup uint bi[4];
    uint c0 = meta[2], c1 = meta[6], c2 = meta[7];
    uint tot = c0 + c1 + c2;
    uint cidx = tg * 4 + sg;
    float best = -INFINITY; uint bidx = 0xFFFFFFFFu;
    if (cidx < tot) {
        uint row = cidx < c0 ? cand_ids[cidx]
                 : cidx < c0 + c1 ? cand_ids[512u + (cidx - c0)]
                 : cand_ids[1536u + (cidx - c0 - c1)];
        uint n = lane >> 4, qp = (lane >> 3) & 1, l = (lane & 7) * 4, is = (lane >> 2) & 1;
        uint ql_off = 64 * n + 32 * qp + l, qh_off = 32 * n + l, sc_off = 8 * n + is + 2 * qp;
        uint qh_sh0 = 2 * qp, qh_sh1 = 4 + 2 * qp;
        uint nsb = p.cols / 256;
        device const block_q6_K *bks = (device const block_q6_K *)(W + p.seg[0].w_off + ulong(row) * p.row_bytes);
        float acc = 0.f;
        for (uint sb = 0; sb < nsb; sb++) {
            device const float *xb = x0 + sb * 256 + n * 128 + 32 * qp + l;
            float4 xa = *(device const float4 *)(xb);
            float4 xb4 = *(device const float4 *)(xb + 64);
            device const block_q6_K *bk = bks + sb;
            float d = float(bk->d);
            uchar4 ql = uchar4(*(device const packed_uchar4 *)(bk->ql + ql_off));
            uchar4 qh = uchar4(*(device const packed_uchar4 *)(bk->qh + qh_off));
            float ds0 = d * float(bk->scales[sc_off]);
            float ds1 = d * float(bk->scales[sc_off + 4]);
            float4 wa = float4(int4((ql & 0xF) | (((qh >> qh_sh0) & 3) << 4)) - 32) * ds0;
            float4 wb = float4(int4((ql >>  4) | (((qh >> qh_sh1) & 3) << 4)) - 32) * ds1;
            acc += dot(wa, xa) + dot(wb, xb4);
        }
        float v = simd_sum(acc);
        if (lane == 0) { best = v; bidx = row; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float B = bv[0]; uint I = bi[0];
        for (uint j = 1; j < 4; j++) if (bv[j] > B || (bv[j] == B && bi[j] < I)) { B = bv[j]; I = bi[j]; }
        part[tg] = float2(B, as_type<float>(I));
    }
}

kernel void lm_copy_x(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                      constant uint2 &p [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    uint total = p.x * H;
    if (gid >= total) return;
    uint t = gid / H, c = gid - t * H;
    dst[gid] = src[ulong(t) * p.y + c];
}

kernel void lm_argmax_cand(device const float2 *part [[buffer(0)]], device const uint *meta [[buffer(1)]],
                           device int *out_tok [[buffer(2)]],
                           uint t [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32]; threadgroup uint bi[32];
    uint nparts = meta[3];
    float B = -INFINITY; uint I = 0xFFFFFFFFu;
    for (uint k = t; k < nparts; k += 1024) {
        float2 v = part[k]; uint idx = as_type<uint>(v.y);
        if (v.x > B || (v.x == B && idx < I)) { B = v.x; I = idx; }
    }
    float M = simd_max(B);
    uint mi = simd_min(B == M ? I : 0xFFFFFFFFu);
    if (lane == 0) { bv[sg] = M; bi[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float BB = bv[0]; uint II = bi[0];
        for (uint k = 1; k < 32; k++) if (bv[k] > BB || (bv[k] == BB && bi[k] < II)) { BB = bv[k]; II = bi[k]; }
        out_tok[0] = int(II);
    }
}

kernel void lm_head_q8_0_cand(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                              device const uint *meta [[buffer(2)]], device const uint *cand_ids [[buffer(3)]],
                              device float2 *part [[buffer(4)]], constant MVS &p [[buffer(5)]],
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[4];
    threadgroup uint bi[4];
    uint c0 = meta[2], c1 = meta[6], c2 = meta[7];
    uint tot = c0 + c1 + c2;
    uint cidx = tg * 4 + sg;
    float best = -INFINITY; uint bidx = 0xFFFFFFFFu;
    if (cidx < tot) {
        uint row = cidx < c0 ? cand_ids[cidx]
                 : cidx < c0 + c1 ? cand_ids[512u + (cidx - c0)]
                 : cand_ids[1536u + (cidx - c0 - c1)];
        device const block_q8_0 *bks = (device const block_q8_0 *)(W + p.seg[0].w_off + ulong(row) * p.row_bytes);
        uint nblk = p.cols >> 5;
        uint part4 = lane & 3;
        float acc = 0.f;
        for (uint ib = lane >> 2; ib < nblk; ib += 8) {
            device const float4 *xv = (device const float4 *)(x0 + ib * 32 + part4 * 8);
            device const packed_char4 *qq = (device const packed_char4 *)(bks[ib].qs + part4 * 8);
            acc += float(bks[ib].d) * (dot(float4(char4(qq[0])), xv[0]) + dot(float4(char4(qq[1])), xv[1]));
        }
        float v = simd_sum(acc);
        if (lane == 0) { best = v; bidx = row; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float B = bv[0]; uint I = bi[0];
        for (uint j = 1; j < 4; j++) if (bv[j] > B || (bv[j] == B && bi[j] < I)) { B = bv[j]; I = bi[j]; }
        part[tg] = float2(B, as_type<float>(I));
    }
}

// Batched 2-bit shortlist screen over L <= MAXT tokens (reads 138 MiB once for all L tokens).
template <uint MAXT, uint R>
kernel void lm_head_q2_screen_b_t(device const q2_lm_step4 *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                                  device float *scores [[buffer(2)]], device float2 *tg_max [[buffer(3)]],
                                  constant uint4 &p [[buffer(4)]],    // total_rows, cols, L, xts
                                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[4];
    threadgroup uint bi[4];
    uint local0 = tg * (4 * R) + sg * R;
    bool active = local0 < p.x;
    uint nsb = p.y >> 8, L = p.z, xts = p.w;
    uint ib = lane >> 2, xoff = lane * 8;
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) acc[r][t] = 0.f;
    }
    if (active) {
        uint g4 = local0 >> 2, rbase = local0 & 3;
        device const q2_lm_step4 *wt = W + ulong(g4) * nsb;
        const half4 bias2 = half4(1024.h);
        for (uint sb = 0; sb < nsb; sb++) {
            device const q2_lm_step4 &tl = wt[sb];
            half4 w0[R], w1[R];
            float wd[R];
            #pragma unroll
            for (uint r = 0; r < R; r++) {
                uint rr = rbase + r;
                uint qv = tl.q[rr][lane];
                wd[r] = float(tl.d[rr][ib]);
                ulong u0 = ((ulong(qv & 0xFFu) * 0x0000040010004001ULL) & 0x0003000300030003ULL) | 0x6400640064006400ULL;
                ulong u1 = ((ulong(qv >> 8)    * 0x0000040010004001ULL) & 0x0003000300030003ULL) | 0x6400640064006400ULL;
                w0[r] = as_type<half4>(u0) - bias2;
                w1[r] = as_type<half4>(u1) - bias2;
            }
            #pragma unroll
            for (uint t = 0; t < MAXT; t++) {
                if (t >= L) break;
                device const float4 *xv = (device const float4 *)(x0 + t * xts + sb * 256 + xoff);
                float4 x0v = xv[0], x1v = xv[1];
                half4 hxa = half4(x0v) * 2.0h, hxb = half4(x1v) * 2.0h;
                float sx3 = -3.f * dot(x0v + x1v, float4(1.f));
                #pragma unroll
                for (uint r = 0; r < R; r++) acc[r][t] += wd[r] * (float(dot(w0[r], hxa) + dot(w1[r], hxb)) + sx3);
            }
        }
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            #pragma unroll
            for (uint t = 0; t < MAXT; t++) {
                if (t >= L) break;
                acc[r][t] = simd_sum(acc[r][t]);
            }
        }
    }
    uint nparts = p.x / (4 * R);
    for (uint t = 0; t < L; t++) {
        float best = -INFINITY; uint bidx = 0xFFFFFFFFu;
        if (active && lane == 0) {
            for (uint r = 0; r < R; r++) {
                uint row = local0 + r;
                float sc = row < 200058u ? acc[r][t] : -INFINITY;
                scores[ulong(t) * 201024u + row] = sc;
                if (sc > best) { best = sc; bidx = row; }
            }
        }
        if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
            float B = bv[0]; uint I = bi[0];
            for (uint j = 1; j < 4; j++) if (bv[j] > B || (bv[j] == B && bi[j] < I)) { B = bv[j]; I = bi[j]; }
            tg_max[ulong(t) * nparts + tg] = float2(B, as_type<float>(I));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("lm_head_q2_screen_b_4")]]  kernel void lm_head_q2_screen_b_t<4, 4>(device const q2_lm_step4 *, device const float *, device float *, device float2 *, constant uint4 &, uint, uint, uint);
template [[host_name("lm_head_q2_screen_b_8")]]  kernel void lm_head_q2_screen_b_t<8, 2>(device const q2_lm_step4 *, device const float *, device float *, device float2 *, constant uint4 &, uint, uint, uint);
template [[host_name("lm_head_q2_screen_b_16")]] kernel void lm_head_q2_screen_b_t<16, 2>(device const q2_lm_step4 *, device const float *, device float *, device float2 *, constant uint4 &, uint, uint, uint);

inline void unpack_q2_16(uint w, half dv, threadgroup half4 *wd) {
    const half2 b = half2(1027.0h);
    half2 h0 = (as_type<half2>(((w << 1u)  & 6u) | ((w << 15u) & 0x00060000u) | 0x64006400u) - b) * dv;
    half2 h1 = (as_type<half2>(((w >> 3u)  & 6u) | ((w << 11u) & 0x00060000u) | 0x64006400u) - b) * dv;
    wd[0] = half4(h0, h1);
    half2 h2 = (as_type<half2>(((w >> 7u)  & 6u) | ((w << 7u)  & 0x00060000u) | 0x64006400u) - b) * dv;
    half2 h3 = (as_type<half2>(((w >> 11u) & 6u) | ((w << 3u)  & 0x00060000u) | 0x64006400u) - b) * dv;
    wd[1] = half4(h2, h3);
    half2 h4 = (as_type<half2>(((w >> 15u) & 6u) | ((w >> 1u)  & 0x00060000u) | 0x64006400u) - b) * dv;
    half2 h5 = (as_type<half2>(((w >> 19u) & 6u) | ((w >> 5u)  & 0x00060000u) | 0x64006400u) - b) * dv;
    wd[2] = half4(h4, h5);
    half2 h6 = (as_type<half2>(((w >> 23u) & 6u) | ((w >> 9u)  & 0x00060000u) | 0x64006400u) - b) * dv;
    half2 h7 = (as_type<half2>(((w >> 27u) & 6u) | ((w >> 13u) & 0x00060000u) | 0x64006400u) - b) * dv;
    wd[3] = half4(h6, h7);
}

// Metal 4 tensor-unit batched 2-bit shortlist screen for L = 4..16 (reads 138 MiB once, 4x faster than ALU screen).
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <uint DM>
kernel void lm_head_q2_tc_b_t(device const q2_lm_step4 *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                              device float *scores [[buffer(2)]], device float2 *tg_max [[buffer(3)]],
                              constant uint4 &p [[buffer(4)]],    // total_rows, cols, L, xts
                              uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint DN = 64, DK = 64;
    constexpr uint A_STR = 132u, B_STR = 68u;
    constexpr uint A_SZ = (DM == 8) ? (8u * A_STR) : (DM * DK);
    constexpr uint B_SZ = (DM == 8) ? (4u * 16u * B_STR) : (DN * DK);
    threadgroup union {
        struct { half Wt[B_SZ]; half Xt[A_SZ]; } s;
        float Ct[DM * DN];
    } smem;
    threadgroup float smx[(DM == 8) ? 1 : 2];
    threadgroup uint smi[(DM == 8) ? 1 : 2];
    threadgroup half4 q2_lut[(DM == 8) ? 1 : 256];
    if constexpr (DM != 8) {
        q2_lut[tid] = half4(half(int(tid & 3u) * 2 - 3), half(int((tid >> 2u) & 3u) * 2 - 3),
                            half(int((tid >> 4u) & 3u) * 2 - 3), half(int((tid >> 6u) & 3u) * 2 - 3));
        uint t2 = tid + 128u;
        q2_lut[t2] = half4(half(int(t2 & 3u) * 2 - 3), half(int((t2 >> 2u) & 3u) * 2 - 3),
                           half(int((t2 >> 4u) & 3u) * 2 - 3), half(int((t2 >> 6u) & 3u) * 2 - 3));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row0 = tg * DN;
    uint nvalid = row0 < p.x ? min(DN, p.x - row0) : 0u;
    if (nvalid == 0u) return;
    uint nsb = p.y >> 8;
    if constexpr (DM == 8) {
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        uint r_loc = lane >> 1u, c_half = lane & 1u;
        uint row_local = sg * 16u + r_loc;
        uint row = row0 + row_local;
        uint g4 = row >> 2u, rr = row & 3u;
        device const q2_lm_step4 *wrow = W + ulong(g4) * nsb;
        uint xm0 = (tid >> 5u) * 2u, xc4 = tid & 31u;
        threadgroup half *B_sg = &smem.s.Wt[sg * (16u * B_STR)];
        threadgroup half4 *wd = (threadgroup half4 *)(B_sg + r_loc * B_STR + c_half * 32u);
        uint4 qv = uint4(0u);
        half2 dv2 = half2(0.h);
        if (row_local < nvalid) {
            device const q2_lm_step4 &tl0 = wrow[0];
            qv = *(device const uint4 *)&tl0.q[rr][c_half * 8u];
            dv2 = *(device const half2 *)&tl0.d[rr][c_half * 2u];
        }
        for (uint k0 = 0u; k0 < p.y; k0 += 128u) {
            uint kbase = k0 + xc4 * 4u;
            #pragma unroll
            for (uint dm = 0u; dm < 2u; dm++) {
                uint m = xm0 + dm;
                ((threadgroup half4 *)(smem.s.Xt + m * A_STR))[xc4] =
                    (m < p.z) ? half4(*(device const float4 *)(x0 + m * p.w + kbase)) : half4(0.h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_local < nvalid) {
                unpack_q2_16(qv.x, dv2.x, wd);
                unpack_q2_16(qv.y, dv2.x, wd + 4u);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; j++) wd[j] = half4(0.h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 4u; kk++) {
                simdgroup_half8x8 a8, b0, b1;
                simdgroup_load(a8, &smem.s.Xt[kk * 8u], A_STR);
                simdgroup_load(b0, B_sg + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a8, b0, acc0);
                simdgroup_load(b1, B_sg + 8u * B_STR + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, a8, b1, acc1);
                simdgroup_load(a8, &smem.s.Xt[64u + kk * 8u], A_STR);
                simdgroup_load(b0, B_sg + 32u + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a8, b0, acc0);
                simdgroup_load(b1, B_sg + 8u * B_STR + 32u + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, a8, b1, acc1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (row_local < nvalid) {
                unpack_q2_16(qv.z, dv2.y, wd);
                unpack_q2_16(qv.w, dv2.y, wd + 4u);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; j++) wd[j] = half4(0.h);
            }
            uint k1 = k0 + 128u;
            if (k1 < p.y && row_local < nvalid) {
                device const q2_lm_step4 &tl = wrow[k1 >> 8u];
                uint ib1 = ((k1 >> 7u) & 1u) * 4u;
                qv = *(device const uint4 *)&tl.q[rr][ib1 * 4u + c_half * 8u];
                dv2 = *(device const half2 *)&tl.d[rr][ib1 + c_half * 2u];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 4u; kk++) {
                simdgroup_half8x8 a8, b0, b1;
                simdgroup_load(a8, &smem.s.Xt[32u + kk * 8u], A_STR);
                simdgroup_load(b0, B_sg + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a8, b0, acc0);
                simdgroup_load(b1, B_sg + 8u * B_STR + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, a8, b1, acc1);
                simdgroup_load(a8, &smem.s.Xt[96u + kk * 8u], A_STR);
                simdgroup_load(b0, B_sg + 32u + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a8, b0, acc0);
                simdgroup_load(b1, B_sg + 8u * B_STR + 32u + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, a8, b1, acc1);
            }
            if (k1 < p.y) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc0, &smem.Ct[sg * 16u], DN);
        simdgroup_store(acc1, &smem.Ct[sg * 16u + 8u], DN);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        constexpr auto desc = matmul2d_descriptor(DM, DN, DK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto tX = tensor<threadgroup half, extents<int32_t, DK, DM>, tensor_inline>(smem.s.Xt, extents<int32_t, DK, DM>());
        auto tW = tensor<threadgroup half, extents<int32_t, DK, DN>, tensor_inline>(smem.s.Wt, extents<int32_t, DK, DN>());
        auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
        uint wi = tid >> 1, wh = tid & 1;
        uint row = row0 + wi;
        uint g4 = row >> 2, rr = row & 3;
        device const q2_lm_step4 *wrow = W + ulong(g4) * nsb;
        for (uint k0 = 0; k0 < p.y; k0 += DK) {
            threadgroup half4 *wd = (threadgroup half4 *)(smem.s.Wt + wi * DK + wh * 32);
            if (wi < nvalid) {
                uint sb = k0 >> 8;
                uint ib = ((k0 & 255u) >> 5) + wh;
                device const q2_lm_step4 &tl = wrow[sb];
                half dv = tl.d[rr][ib];
                ushort4 qv = ((device const ushort4 *)&tl.q[rr][ib * 4])[0];
                wd[0] = q2_lut[qv.x & 0xFFu] * dv; wd[1] = q2_lut[qv.x >> 8u] * dv;
                wd[2] = q2_lut[qv.y & 0xFFu] * dv; wd[3] = q2_lut[qv.y >> 8u] * dv;
                wd[4] = q2_lut[qv.z & 0xFFu] * dv; wd[5] = q2_lut[qv.z >> 8u] * dv;
                wd[6] = q2_lut[qv.w & 0xFFu] * dv; wd[7] = q2_lut[qv.w >> 8u] * dv;
            } else {
                #pragma unroll
                for (uint j = 0; j < 8; j++) wd[j] = half4(0.h);
            }
            uint xj = tid >> 3, xc = (tid & 7) * 8;
            threadgroup half4 *xd = (threadgroup half4 *)(smem.s.Xt + xj * DK + xc);
            if (xj < p.z) {
                device const float4 *xf = (device const float4 *)(x0 + xj * p.w + k0 + xc);
                xd[0] = half4(xf[0]); xd[1] = half4(xf[1]);
            } else {
                xd[0] = half4(0.h); xd[1] = half4(0.h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tX, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tC = tensor<threadgroup float, extents<int32_t, DN, DM>, tensor_inline>(smem.Ct, extents<int32_t, DN, DM>());
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint nparts = (p.x + DN - 1u) / DN;
    uint L = min(DM, p.z);
    if constexpr (DM == 8) {
        (void)smx; (void)smi;
        #pragma unroll
        for (uint pass = 0u; pass < 2u; pass++) {
            uint t = sg + pass * 4u;
            if (t >= L) break;
            uint ra = row0 + lane, rb = ra + 32u;
            float va = -INFINITY, vb = -INFINITY;
            uint ia = 0xFFFFFFFFu, ib_id = 0xFFFFFFFFu;
            if (ra < 200058u) {
                va = smem.Ct[t * DN + lane];
                ia = ra;
                scores[ulong(t) * 201024u + ra] = va;
            }
            if (rb < 200058u) {
                vb = smem.Ct[t * DN + lane + 32u];
                ib_id = rb;
                scores[ulong(t) * 201024u + rb] = vb;
            }
            bool pick_b = (vb > va) || (vb == va && ib_id < ia);
            float bv = pick_b ? vb : va;
            uint bi = pick_b ? ib_id : ia;
            float m = simd_max(bv);
            uint mi = simd_min(bv == m ? bi : 0xFFFFFFFFu);
            if (lane == 0u) tg_max[ulong(t) * nparts + tg] = float2(m, as_type<float>(mi));
        }
    } else {
        for (uint t = 0; t < L; t++) {
            float v = -INFINITY;
            uint r = 0xFFFFFFFFu;
            if (tid < DN) {
                uint rr_id = row0 + tid;
                if (rr_id < 200058u) {
                    v = smem.Ct[t * DN + tid];
                    r = rr_id;
                    scores[ulong(t) * 201024u + rr_id] = v;
                }
            }
            float m = simd_max(v);
            uint mi = simd_min(v == m ? r : 0xFFFFFFFFu);
            if (sg < 2 && lane == 0) { smx[sg] = m; smi[sg] = mi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                bool pick1 = (smx[1] > smx[0]) || (smx[1] == smx[0] && smi[1] < smi[0]);
                float B = pick1 ? smx[1] : smx[0];
                uint I = pick1 ? smi[1] : smi[0];
                tg_max[ulong(t) * nparts + tg] = float2(B, as_type<float>(I));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
template [[host_name("lm_head_q2_tc_b_8")]]  kernel void lm_head_q2_tc_b_t<8>(device const q2_lm_step4 *, device const float *, device float *, device float2 *, constant uint4 &, uint, uint, uint, uint);
template [[host_name("lm_head_q2_tc_b_16")]] kernel void lm_head_q2_tc_b_t<16>(device const q2_lm_step4 *, device const float *, device float *, device float2 *, constant uint4 &, uint, uint, uint, uint);
#endif

// F32 matvec (router): y[r] = W[r] . x, one simdgroup per row.
// Router rows. INK_ROUTER_BF16: the engine kept only the top half of each float, because the low halves were all zero.
#ifdef INK_ROUTER_BF16
constant uint ROUTER_BYTES = 2;
inline float4 router4(device const char *row, uint i) { return as_type<float4>(uint4(((device const ushort4 *)row)[i]) << 16u); }
#else
constant uint ROUTER_BYTES = 4;
inline float4 router4(device const char *row, uint i) { return ((device const float4 *)row)[i]; }
#endif
#ifdef INK_WIDE_GPU
// Many cores: four simdgroups share a row, in the same way for one token and for several.
#define ROW_SGS 4u
kernel void mv_f32(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant uint2 &p [[buffer(3)]],
                   uint r [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[ROW_SGS];
    float s = 0.f;
    if (r < p.x) {
        device const char *w = W + ulong(r) * p.y * ROUTER_BYTES;
        device const float4 *xv = (device const float4 *)x;
        for (uint i = sg * 32u + lane; i < p.y / 4; i += ROW_SGS * 32u) s += dot(router4(w, i), xv[i]);
    }
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) y[r] = part[0] + part[1] + part[2] + part[3];
}
#else
kernel void mv_f32(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant uint2 &p [[buffer(3)]],    // rows (<=128), cols
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint r = tg * nsg + sg;
    if (r >= p.x) {
        if (lane == 0 && r < 128u) y[r] = 0.f;
        return;
    }
    device const char *w = W + ulong(r) * p.y * ROUTER_BYTES;
    device const float4 *xv = (device const float4 *)x;
    float s = 0.f;
    for (uint i = lane; i < p.y / 4; i += 32) s += dot(router4(w, i), xv[i]);
    s = simd_sum(s);
    if (lane == 0) y[r] = s;
}
#endif

// Loop controllers (ctrl_down + ctrl_up):
struct CTRL { uint nslot; uint pad; ulong down_off[4]; ulong gain_off[4]; ulong forget_off[4]; ulong norm_off[4];
              uint xrow[4]; uint mrow[4]; uint orow[4]; uint xinv[4]; uint minv[4]; };
#ifdef INK_WIDE_GPU
kernel void ctrl_down(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                      device const float *M [[buffer(2)]], device float *low [[buffer(3)]],
                      constant CTRL &p [[buffer(4)]], device const float *rinv [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint r = tg;
    if (r >= 64 * p.nslot) return;
    uint c = r >> 6, row = r & 63;
    device const float *x = X + p.xrow[c] * H, *m = M + p.mrow[c] * H;
    float ix = rinv[p.xinv[c]], im = rinv[p.minv[c]];
    device const block_q8_0 *b = (device const block_q8_0 *)(W + p.down_off[c] + ulong(row) * (2 * H / 32) * 34);
    uint part = lane & 3;
    float acc = 0.f;
    threadgroup float part_sum[ROW_SGS];
    const uint ib0 = (lane >> 2) + (sg >> 1) * 8u;   // two simdgroups an input, half its blocks each
    if (!(sg & 1u)) for (uint ib = ib0; ib < H / 32; ib += 16) {
        device const float4 *xv = (device const float4 *)(x + ib * 32 + part * 8);
        device const packed_char4 *qq = (device const packed_char4 *)(b[ib].qs + part * 8);
        acc += float(b[ib].d) * ix * (dot(float4(char4(qq[0])), xv[0]) + dot(float4(char4(qq[1])), xv[1]));
    }
    device const block_q8_0 *bm = b + (H / 32);
    if (sg & 1u) for (uint ib = ib0; ib < H / 32; ib += 16) {
        device const float4 *mv = (device const float4 *)(m + ib * 32 + part * 8);
        device const packed_char4 *qq = (device const packed_char4 *)(bm[ib].qs + part * 8);
        acc += float(bm[ib].d) * im * (dot(float4(char4(qq[0])), mv[0]) + dot(float4(char4(qq[1])), mv[1]));
    }
    acc = simd_sum(acc);
    if (lane == 0) part_sum[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) low[c * 64 + row] = part_sum[0] + part_sum[1] + part_sum[2] + part_sum[3];
}
#else
kernel void ctrl_down(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                      device const float *M [[buffer(2)]], device float *low [[buffer(3)]],
                      constant CTRL &p [[buffer(4)]], device const float *rinv [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint r = tg * nsg + sg;
    if (r >= 64 * p.nslot) return;
    uint c = r >> 6, row = r & 63;
    device const float *x = X + p.xrow[c] * H, *m = M + p.mrow[c] * H;
    float ix = rinv[p.xinv[c]], im = rinv[p.minv[c]];
    device const block_q8_0 *b = (device const block_q8_0 *)(W + p.down_off[c] + ulong(row) * (2 * H / 32) * 34);
    uint part = lane & 3;
    float acc = 0.f;
    for (uint ib = lane >> 2; ib < H / 32; ib += 8) {
        device const float4 *xv = (device const float4 *)(x + ib * 32 + part * 8);
        device const packed_char4 *qq = (device const packed_char4 *)(b[ib].qs + part * 8);
        acc += float(b[ib].d) * ix * (dot(float4(char4(qq[0])), xv[0]) + dot(float4(char4(qq[1])), xv[1]));
    }
    device const block_q8_0 *bm = b + (H / 32);
    for (uint ib = lane >> 2; ib < H / 32; ib += 8) {
        device const float4 *mv = (device const float4 *)(m + ib * 32 + part * 8);
        device const packed_char4 *qq = (device const packed_char4 *)(bm[ib].qs + part * 8);
        acc += float(bm[ib].d) * im * (dot(float4(char4(qq[0])), mv[0]) + dot(float4(char4(qq[1])), mv[1]));
    }
    acc = simd_sum(acc);
    if (lane == 0) low[c * 64 + row] = acc;
}
#endif

inline float q8_dot32(device const block_q8_0 &b, threadgroup const float4 *lc4) {
    device const packed_char4 *q = (device const packed_char4 *)b.qs;
    float t = 0.f;
    for (uint j = 0; j < 8; j++) t += dot(float4(char4(q[j])), lc4[j]);
    return t * float(b.d);
}

// ctrl_up: 2 lanes/row (1 lane per 32-elem Q8_0 block), grid ((H+63)/64, nslot), 128 threads/TG.
// Adjacent lanes cover contiguous 68-byte rows with exact block-sum order (bitwise identical).
kernel void ctrl_up(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                    device const float *M [[buffer(2)]], device const float *low [[buffer(3)]],
                    device float *out [[buffer(4)]], constant CTRL &p [[buffer(5)]],
                    uint2 tgp [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float4 lc4[16];
    uint c = tgp.y, r = tgp.x * 64 + (t >> 1), ib = t & 1;
    if (t < 16) lc4[t] = *(device const float4 *)(low + c * 64 + t * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r >= H) return;
    float sgv = q8_dot32(((device const block_q8_0 *)(W + p.gain_off[c] + ulong(r) * 68))[ib], lc4 + ib * 8);
    float sfv = q8_dot32(((device const block_q8_0 *)(W + p.forget_off[c] + ulong(r) * 68))[ib], lc4 + ib * 8);
    sgv += simd_shuffle_xor(sgv, 1);
    sfv += simd_shuffle_xor(sfv, 1);
    if (ib == 0) {
        float x = X[p.xrow[c] * H + r], m = M[p.mrow[c] * H + r];
        out[p.orow[c] * H + r] = (1.f - safe_tanh(sfv)) * x + safe_tanh(sgv) * m;
    }
}

// ---------------------------------------------------------------- attention prologue
// One simdgroup per head-role: 0-23 q, 24-31 k, 32-39 v, 40-135 r (4 per head, 256 table entries each).
// Lane owns 4 of 128 dims. K/V caches are head-major: [8][kv_stride][128].
// proj layout (floats): q 0, rel 3072, gate 3456, sink 6528, k 6552, v 7576, dynk 8600, dynv 8632.
struct QKV { uint pos; uint is_global; uint slot; float tau; float conv_scale; uint kv_stride;
             ulong qclip_off, relclip_off, relbias_off, kconv_off, vconv_off; };
template <uint KV_FMT>
kernel void qkv_post(device const char *W [[buffer(0)]], device const float *proj [[buffer(1)]],
                     device float *state [[buffer(2)]], device char *K [[buffer(3)]], device char *V [[buffer(4)]],
                     device float *qout [[buffer(5)]], device float *rel [[buffer(6)]], constant QKV &p [[buffer(7)]],
                     uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const float QK_CLIP = 22.627416997969522f;
    const float tau = p.tau;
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
        kv_store<KV_FMT>(isk ? K : V, p.kv_stride, hk, p.slot, lane, o);
    } else {
        uint hr = (h - 40) / 4, quarter = (h - 40) % 4;
        uint max_d = min(p.pos + 1, 1024u);
        uint e_lo = quarter * 256;
        if (e_lo >= max_d) return;
        uint e_hi = min(e_lo + 256, max_d);
        device const float *g = (device const float *)(W + p.relclip_off) + hr * 16;
        float v = lane < 16 ? proj[3072 + hr * 16 + lane] * g[lane] : 0.f;
        float n = sqrt(simd_sum(v * v));
        v *= min(8.f / (n + 1e-6f), 1.f) * tau;
        float4 r0, r1, r2, r3;
        r0 = float4(simd_shuffle(v, 0), simd_shuffle(v, 1), simd_shuffle(v, 2), simd_shuffle(v, 3));
        r1 = float4(simd_shuffle(v, 4), simd_shuffle(v, 5), simd_shuffle(v, 6), simd_shuffle(v, 7));
        r2 = float4(simd_shuffle(v, 8), simd_shuffle(v, 9), simd_shuffle(v, 10), simd_shuffle(v, 11));
        r3 = float4(simd_shuffle(v, 12), simd_shuffle(v, 13), simd_shuffle(v, 14), simd_shuffle(v, 15));
        device const float4 *rb4 = (device const float4 *)(W + p.relbias_off);
        for (uint e = e_lo + lane; e < e_hi; e += 32) {
            rel[hr * 1024 + e] = dot(rb4[e * 4], r0) + dot(rb4[e * 4 + 1], r1) + dot(rb4[e * 4 + 2], r2) + dot(rb4[e * 4 + 3], r3);
        }
    }
}
KV_INST(qkv_post, device const char *, device const float *, device float *, device char *, device char *, device float *, device float *, constant QKV &, uint, uint)

// ---------------------------------------------------------------- attention (decode)
// Coalesced GQA split-K decode attention: 3 simdgroups per threadgroup (96 threads = 1 SG per GQA
// query head) handle one KV head x one key-aligned chunk, cooperatively loading K and V concurrently
// into separate 4 KB TG buffers (2x MLP, half the barriers) with a branchless interior fast path
// for global chunks with d >= 1024. Bitwise identical to attn_split_b.
struct ATT2 { uint pos; uint slot_mod; uint lo; uint c0; uint chunk; uint nchunks; uint kv_stride; uint pad; };
template <uint KV_FMT>
kernel void attn_split(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                       device const char *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                       device float *scratch [[buffer(4)]], device const float *proj [[buffer(5)]],
                       device float *o [[buffer(6)]], constant ATT2 &p [[buffer(7)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float4 k_buf[8][32];
    threadgroup float4 v_buf[8][32];
    uint hk = tgp.x, c = tgp.y, h = hk * 3 + sg;
    const float scale = rsqrt(128.f);
    float4 qv = *(device const float4 *)(q + h * 128 + lane * 4) * scale;
    device const float *relh = rel + h * 1024;
    uint ck_lo = (p.c0 + c) * p.chunk, ck_hi = ck_lo + p.chunk;
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    bool interior = (p.slot_mod == 0) && (ck_hi <= p.pos + 1u) && (p.pos + 1u - ck_hi >= 1024u);
    if (interior) {
        for (uint b = ck_lo; b < ck_hi; b += 8) {
            for (uint kk = sg; kk < 8; kk += 3) {
                uint tk = b + kk;
                k_buf[kk][lane] = kv_load<KV_FMT>(K, p.kv_stride, hk, tk, lane);
                v_buf[kk][lane] = kv_load<KV_FMT>(V, p.kv_stride, hk, tk, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sv[8];
            float bm = -INFINITY;
            #pragma unroll
            for (uint kk = 0; kk < 8; kk++) {
                float x = simd_sum(dot(qv, k_buf[kk][lane]));
                sv[kk] = x; bm = max(bm, x);
            }
            if (bm > m) {
                float a = m == -INFINITY ? 0.f : exp2((m - bm) * LOG2E);
                acc *= a; l *= a; m = bm;
            }
            #pragma unroll
            for (uint kk = 0; kk < 8; kk++) {
                float w = exp2((sv[kk] - m) * LOG2E);
                l += w;
                acc += w * v_buf[kk][lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint b = ck_lo; b < ck_hi; b += 8) {
            if (b > p.pos) break;
            if (b + 8 <= p.lo) continue;
            for (uint kk = sg; kk < 8; kk += 3) {
                uint tk = b + kk;
                if (tk >= p.lo && tk <= p.pos) {
                    uint slot = p.slot_mod ? tk % p.slot_mod : tk;
                    k_buf[kk][lane] = kv_load<KV_FMT>(K, p.kv_stride, hk, slot, lane);
                    v_buf[kk][lane] = kv_load<KV_FMT>(V, p.kv_stride, hk, slot, lane);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sv[8];
            float bm = -INFINITY;
            for (uint kk = 0; kk < 8; kk++) {
                uint tk = b + kk;
                if (tk < p.lo || tk > p.pos) { sv[kk] = -INFINITY; continue; }
                float x = simd_sum(dot(qv, k_buf[kk][lane]));
                uint d = p.pos - tk;
                if (d < 1024) x += relh[d];
                sv[kk] = x; bm = max(bm, x);
            }
            if (bm > m) {
                float a = m == -INFINITY ? 0.f : exp2((m - bm) * LOG2E);
                acc *= a; l *= a; m = bm;
            }
            for (uint kk = 0; kk < 8; kk++) {
                uint tk = b + kk;
                if (tk < p.lo || tk > p.pos) continue;
                float w = exp2((sv[kk] - m) * LOG2E);
                l += w;
                acc += w * v_buf[kk][lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (p.nchunks == 1) {
        float sm = proj[6528 + h], sl = 1.f;
        float4 outv = 0.f;
        if (l > 0.f) {
            float mn = max(sm, m);
            float a = exp2((sm - mn) * LOG2E), b = exp2((m - mn) * LOG2E);
            outv = acc * b;
            sl = sl * a + l * b;
        }
        float4 gate = *(device const float4 *)(proj + 3456 + h * 128 + lane * 4);
        *(device float4 *)(o + h * 128 + lane * 4) = outv / sl / (1.f + exp(-gate));
        return;
    }
    device float *out = scratch + (h * p.nchunks + c) * 132;
    if (lane == 0) { out[0] = m; out[1] = l; }
    *(device float4 *)(out + 4 + lane * 4) = acc;
}
KV_INST(attn_split, device const float *, device const char *, device const char *, device const float *, device float *, device const float *, device float *, constant ATT2 &, uint2, uint, uint)

// Merge the chunks with the sink (logit sink[h], value zero), then gate: o = attn * sigmoid(gate).
// 4 simdgroups per head reduce chunks in parallel (4x MLP at long context) with deterministic merge order.
kernel void attn_combine(device const float *scratch [[buffer(0)]], device const float *proj [[buffer(1)]],
                         device float *o [[buffer(2)]], constant ATT2 &p [[buffer(3)]],
                         uint h [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float sm[4], sl[4];
    threadgroup float4 sacc[4][32];
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint c = (sg - p.c0) & 3u; c < p.nchunks; c += 4) {    // grouped by absolute chunk, whatever chunk a batch starts at
        device const float *pc = scratch + (h * p.nchunks + c) * 132;
        float mc = pc[0], lc = pc[1];
        if (lc == 0.f) continue;
        float mn = max(m, mc);
        float a = m == -INFINITY ? 0.f : exp2((m - mn) * LOG2E), b = exp2((mc - mn) * LOG2E);
        acc = acc * a + *(device const float4 *)(pc + 4 + lane * 4) * b;
        l = l * a + lc * b;
        m = mn;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    sacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float fm = proj[6528 + h], fl = 1.f;
    float4 facc = 0.f;
    for (uint k = 0; k < 4; k++) {
        float lc = sl[k];
        if (lc == 0.f) continue;
        float mc = sm[k], mn = max(fm, mc);
        float a = exp2((fm - mn) * LOG2E), b = exp2((mc - mn) * LOG2E);
        facc = facc * a + sacc[k][lane] * b;
        fl = fl * a + lc * b;
        fm = mn;
    }
    float4 gate = *(device const float4 *)(proj + 3456 + h * 128 + lane * 4);
    *(device float4 *)(o + h * 128 + lane * 4) = facc / fl / (1.f + exp(-gate));
}

// Block-sparse global KV skipping (Quest-style exact per-64-key bounding-box upper bound):
// 1) kv_bbox_build computes half4 [min, max] per 64-key block lazily once every 64 tokens.
// 2) attn_bbox_select scores interior blocks by max_{sg=0..2}(sum_d max(q*kmin, q*kmax) - sink)
//    and picks sink block 0 + top-K interior blocks + recent 1024-token blocks.
// 3) attn_split_sparse attends only the selected blocks (4 blocks / 256 keys per TG), feeding attn_combine.
struct KVBBOX { uint blk0; uint nblks; uint kv_stride; uint blk_stride; };
template <uint KV_FMT>
kernel void kv_bbox_build(device const char *K [[buffer(0)]], device half4 *bbox [[buffer(1)]],
                          constant KVBBOX &p [[buffer(2)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint hk = tgp.x, blk = p.blk0 + tgp.y;
    uint tk0 = blk * 64;
    float4 kmin = float4(INFINITY), kmax = float4(-INFINITY);
    for (uint k = 0; k < 64; k++) {
        float4 v = kv_load<KV_FMT>(K, p.kv_stride, hk, tk0 + k, lane);
        kmin = min(kmin, v);
        kmax = max(kmax, v);
    }
    device half4 *dst = bbox + (ulong(hk) * p.blk_stride + blk) * 64;
    dst[lane] = half4(kmin);
    dst[32 + lane] = half4(kmax);
}
KV_INST(kv_bbox_build, device const char *, device half4 *, constant KVBBOX &, uint2, uint)

struct BBOXSEL { uint recent_lo; uint last_blk; uint top_k; uint blk_stride; uint max_sel; uint q_stride; uint proj_stride; uint pad; };
kernel void attn_bbox_select(device const float *q [[buffer(0)]], device const half4 *bbox [[buffer(1)]],
                             device const float *proj [[buffer(2)]], device uint *sel_blks [[buffer(3)]],
                             constant BBOXSEL &p [[buffer(4)]],
                             uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint hk = tgp.x, tq = tgp.y, t = sg * 32 + lane;
    const float sc = rsqrt(128.f);
    device const float *qb = q + ulong(tq) * p.q_stride + hk * 3 * 128 + lane * 4;
    float4 q0 = *(device const float4 *)(qb) * sc;
    float4 q1 = *(device const float4 *)(qb + 128) * sc;
    float4 q2 = *(device const float4 *)(qb + 256) * sc;
    device const float *sb = proj + ulong(tq) * p.proj_stride + 6528 + hk * 3;
    float s0 = sb[0], s1 = sb[1], s2 = sb[2];
    uint n_int = p.recent_lo > 1u ? min(p.recent_lo - 1u, 2048u) : 0u;
    threadgroup float sc_buf[2048];
    device const half4 *bbase = bbox + ulong(hk) * p.blk_stride * 64;
    // 12 simdgroups score 12 interior 64-key blocks in parallel with zero inner barriers,
    // loading each bbox once for all 3 GQA query heads.
    for (uint i = sg; i < n_int; i += 12) {
        device const half4 *bb = bbase + ulong(1u + i) * 64;
        float4 kmin = float4(bb[lane]), kmax = float4(bb[32 + lane]);
        float u0 = simd_sum(dot(max(q0 * kmin, q0 * kmax), float4(1.f))) - s0;
        float u1 = simd_sum(dot(max(q1 * kmin, q1 * kmax), float4(1.f))) - s1;
        float u2 = simd_sum(dot(max(q2 * kmin, q2 * kmax), float4(1.f))) - s2;
        if (lane == 0) sc_buf[i] = max(u0, max(u1, u2));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *out = sel_blks + ulong(tq * 8 + hk) * p.max_sel;
    uint K = min(p.top_k, min(n_int, 200u));
    uint n_rec = p.last_blk >= p.recent_lo ? (p.last_blk - p.recent_lo + 1u) : 0u;
    if (sg == 0) {
        if (lane == 0) out[0] = 0u;
        for (uint k = 0; k < K; k++) {
            float bv = -INFINITY; uint bi = 0xFFFFFFFFu;
            for (uint i = lane; i < n_int; i += 32) {
                float v = sc_buf[i];
                if (v > bv) { bv = v; bi = i; }
            }
            float sm = simd_max(bv);
            uint si = simd_min(bv == sm ? bi : 0xFFFFFFFFu);
            if (lane == 0) { sc_buf[si] = -INFINITY; out[1u + k] = si + 1u; }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (sg == 1) {
        for (uint j = lane; j < n_rec; j += 32) out[1u + K + j] = p.recent_lo + j;
    }
}

template <uint KV_FMT>
kernel void attn_split_sparse(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                              device const char *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                              device float *scratch [[buffer(4)]], device const float *proj [[buffer(5)]],
                              device float *o [[buffer(6)]], constant ATT2 &p [[buffer(7)]],
                              device const uint *sel_blks [[buffer(8)]],
                              uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float4 k_buf[8][32];
    threadgroup float4 v_buf[8][32];
    uint hk = tgp.x, c = tgp.y, h = hk * 3 + sg;
    const float scale = rsqrt(128.f);
    float4 qv = *(device const float4 *)(q + h * 128 + lane * 4) * scale;
    device const float *relh = rel + h * 1024;
    uint n_sel = p.lo, max_sel = p.c0;
    device const uint *sblks = sel_blks + ulong(hk) * max_sel;
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint sb = 0; sb < 4; sb++) {
        uint idx = c * 4 + sb;
        if (idx >= n_sel) break;
        uint blk = sblks[idx];
        uint bk_lo = blk * 64, bk_hi = bk_lo + 64;
        bool interior = (bk_hi <= p.pos + 1u) && (p.pos + 1u - bk_hi >= 1024u);
        if (interior) {
            for (uint b = bk_lo; b < bk_hi; b += 8) {
                for (uint kk = sg; kk < 8; kk += 3) {
                    uint tk = b + kk;
                    k_buf[kk][lane] = kv_load<KV_FMT>(K, p.kv_stride, hk, tk, lane);
                    v_buf[kk][lane] = kv_load<KV_FMT>(V, p.kv_stride, hk, tk, lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sv[8];
                float bm = -INFINITY;
                #pragma unroll
                for (uint kk = 0; kk < 8; kk++) {
                    float x = simd_sum(dot(qv, k_buf[kk][lane]));
                    sv[kk] = x; bm = max(bm, x);
                }
                float mn = max(m, bm), a = m == -INFINITY ? 0.f : exp2((m - mn) * LOG2E);
                acc *= a; l *= a; m = mn;
                #pragma unroll
                for (uint kk = 0; kk < 8; kk++) {
                    float w = exp2((sv[kk] - m) * LOG2E);
                    l += w;
                    acc += w * v_buf[kk][lane];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint b = bk_lo; b < bk_hi; b += 8) {
                if (b > p.pos) break;
                for (uint kk = sg; kk < 8; kk += 3) {
                    uint tk = b + kk;
                    if (tk <= p.pos) {
                        k_buf[kk][lane] = kv_load<KV_FMT>(K, p.kv_stride, hk, tk, lane);
                        v_buf[kk][lane] = kv_load<KV_FMT>(V, p.kv_stride, hk, tk, lane);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sv[8];
                float bm = -INFINITY;
                for (uint kk = 0; kk < 8; kk++) {
                    uint tk = b + kk;
                    if (tk > p.pos) { sv[kk] = -INFINITY; continue; }
                    float x = simd_sum(dot(qv, k_buf[kk][lane]));
                    uint d = p.pos - tk;
                    if (d < 1024) x += relh[d];
                    sv[kk] = x; bm = max(bm, x);
                }
                float mn = max(m, bm), a = m == -INFINITY ? 0.f : exp2((m - mn) * LOG2E);
                if (bm > -INFINITY) { acc *= a; l *= a; m = mn; }
                for (uint kk = 0; kk < 8; kk++) {
                    uint tk = b + kk;
                    if (tk > p.pos) continue;
                    float w = exp2((sv[kk] - m) * LOG2E);
                    l += w;
                    acc += w * v_buf[kk][lane];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    device float *out = scratch + (h * p.nchunks + c) * 132;
    if (lane == 0) { out[0] = m; out[1] = l; }
    *(device float4 *)(out + 4 + lane * 4) = acc;
}
KV_INST(attn_split_sparse, device const float *, device const char *, device const char *, device const float *, device float *, device const float *, device float *, constant ATT2 &, device const uint *, uint2, uint, uint)

// ---------------------------------------------------------------- MoE
// Gate/up (Q4_K, [gate rows | up rows]) with top-8 routing and the softcapped SwiGLU fused.
// Header as one uint4 load; lane covers 8 bytes (16 values); 2 superblocks per step.
// Pre-issues header + quant loads across all 2*UNITS rows before ALU unpack/dots to hide DRAM latency.
struct MOE { uint ff; uint cols; ulong row_bytes; ulong expert_stride; ulong conv_off; float conv_scale; uint use_map; };
inline uchar kbyte(uint3 w, uint k) { return uchar((w[k / 4] >> (8 * (k % 4))) & 0xFF); }
template <uint UNITS>
kernel void moe_gate_up_q4_K_v2(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                                constant uint *slot_map [[buffer(6)]], device const float *lora_gu [[buffer(7)]],
                                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) tg_ids[lane] = ids[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint unit = (tg * 4 + sg) * UNITS;
    if (unit >= 8 * p.ff) return;
    uint slot = unit / p.ff, j = unit % p.ff;
    uint mask = (p.use_map >> 8) & 0xFFu;
    if (mask && !((mask >> slot) & 1u)) return;
    uint eid = tg_ids[slot];
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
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
        uint4 hds[2 * UNITS];
        uint2 qss[2 * UNITS];
        for (uint r = 0; r < 2 * UNITS; r++) {
            uint row = r < UNITS ? j + r : p.ff + j + (r - UNITS);
            device const char *bk = We + ulong(row) * p.row_bytes + sb * 144;
            hds[r] = *(device const uint4 *)bk;
            qss[r] = *(device const uint2 *)(bk + 16 + g * 32 + l0);
        }
        for (uint r = 0; r < 2 * UNITS; r++) {
            uint4 hd = hds[r];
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
            uchar4 a = as_type<uchar4>(qss[r].x), b = as_type<uchar4>(qss[r].y);
            float lo = dot(float4(a & 0xF), xl0) + dot(float4(b & 0xF), xl1);
            float hi = dot(float4(a >> 4), xh0) + dot(float4(b >> 4), xh1);
            acc[r] += float(dd.x) * (sc1 * lo + sc2 * hi) - float(dd.y) * (m1 * slo + m2 * shi);
        }
    }
    for (uint r = 0; r < 2 * UNITS; r++) acc[r] = simd_sum(acc[r]);
    if (lane < UNITS) {
        float gt = acc[lane], up = acc[UNITS + lane];
        if (p.use_map & 2u) { gt += lora_gu[(slot * 2u) * p.ff + j + lane]; up += lora_gu[(slot * 2u + 1u) * p.ff + j + lane]; }
        act[slot * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
    }
}
template [[host_name("moe_gate_up_q4_K")]] kernel void moe_gate_up_q4_K_v2<2>(device const char *, device const float *, device float *, constant MOE &, device const float *, device const float *, constant uint *, device const float *, uint, uint, uint);


// Down (Q5_0) over all 8 slots, weighted, then the FFN post conv and the residual:
// 2 rows per simdgroup, 4 lanes per block (float4 loads, 8 blocks/step), packed ushort2 qh loads,
// pre-issued loads across both rows, and per-TG top8.
kernel void moe_down_q5_0(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                          device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                          device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                          device float *state [[buffer(6)]], device const float *resid [[buffer(7)]],
                          device const char *Wall [[buffer(8)]], constant uint *slot_map [[buffer(9)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    threadgroup float tg_wts[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) { tg_ids[lane] = ids[lane]; tg_wts[lane] = wts[lane]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = (tg * 4 + sg) * 2;
    if (row0 >= H) return;
    uint nb = p.ff / 32, part = lane & 3, sh = part * 4;
    float total0 = 0.f, total1 = 0.f;
    for (uint s = 0, K = moe_top_k(p.use_map); s < K; s++) {
        uint eid = tg_ids[s];
        device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
        device const block_q5_0 *bk0 = (device const block_q5_0 *)(We + ulong(row0) * p.row_bytes);
        device const block_q5_0 *bk1 = (device const block_q5_0 *)(We + ulong(row0 + 1) * p.row_bytes);
        device const float *xs = act + s * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = lane >> 2; ib < nb; ib += 8) {
            float4 xl = *(device const float4 *)(xs + ib * 32 + sh);
            float4 xh = *(device const float4 *)(xs + ib * 32 + 16 + sh);
            device const block_q5_0 *b0 = bk0 + ib, *b1 = bk1 + ib;
            half d0 = b0->d, d1 = b1->d;
            device const ushort *qh0p = (device const ushort *)b0->qh;
            device const ushort *qh1p = (device const ushort *)b1->qh;
            uint qh0 = uint(qh0p[0]) | (uint(qh0p[1]) << 16);
            uint qh1 = uint(qh1p[0]) | (uint(qh1p[1]) << 16);
            uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0->qs + sh));
            uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1->qs + sh));
            float4 lo0 = float4(float((q0.x & 0xF) | (((qh0 >> (sh + 0)) & 1) << 4)), float((q0.y & 0xF) | (((qh0 >> (sh + 1)) & 1) << 4)),
                                float((q0.z & 0xF) | (((qh0 >> (sh + 2)) & 1) << 4)), float((q0.w & 0xF) | (((qh0 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi0 = float4(float((q0.x >> 4) | (((qh0 >> (sh + 16)) & 1) << 4)), float((q0.y >> 4) | (((qh0 >> (sh + 17)) & 1) << 4)),
                                float((q0.z >> 4) | (((qh0 >> (sh + 18)) & 1) << 4)), float((q0.w >> 4) | (((qh0 >> (sh + 19)) & 1) << 4))) - 16.f;
            float4 lo1 = float4(float((q1.x & 0xF) | (((qh1 >> (sh + 0)) & 1) << 4)), float((q1.y & 0xF) | (((qh1 >> (sh + 1)) & 1) << 4)),
                                float((q1.z & 0xF) | (((qh1 >> (sh + 2)) & 1) << 4)), float((q1.w & 0xF) | (((qh1 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi1 = float4(float((q1.x >> 4) | (((qh1 >> (sh + 16)) & 1) << 4)), float((q1.y >> 4) | (((qh1 >> (sh + 17)) & 1) << 4)),
                                float((q1.z >> 4) | (((qh1 >> (sh + 18)) & 1) << 4)), float((q1.w >> 4) | (((qh1 >> (sh + 19)) & 1) << 4))) - 16.f;
            acc0 += float(d0) * (dot(lo0, xl) + dot(hi0, xh));
            acc1 += float(d1) * (dot(lo1, xl) + dot(hi1, xh));
        }
        float w = tg_wts[s];
        total0 += w * simd_sum(acc0);    // per-expert reduction first: matches the batched path bit for bit
        total1 += w * simd_sum(acc1);
    }
    if (lane < 2) {
        uint row = row0 + lane;
        float tot = lane == 0 ? total0 : total1;
        device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * tot;
        state[row] = s1; state[H + row] = s2; state[2 * H + row] = tot;
        hout[row] = resid[row] + (c + tot) * p.conv_scale;
    }
}

// Gate/up (IQ2_XXS) with top-8 routing and softcapped SwiGLU fused.
// 32 lanes per 256-val superblock (ib32 = lane >> 2, l = lane & 3; 8 vals/lane), UNITS = 2 (4 rows/SG).
kernel void moe_gate_up_iq2_xxs(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                                constant uint *slot_map [[buffer(6)]], device const float *lora_gu [[buffer(7)]],
                                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint UNITS = 2;
    threadgroup uint tg_ids[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) tg_ids[lane] = ids[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint unit = (tg * 4 + sg) * UNITS;
    if (unit >= 8 * p.ff) return;
    uint slot = unit / p.ff, j = unit % p.ff;
    uint mask = (p.use_map >> 8) & 0xFFu;
    if (mask && !((mask >> slot) & 1u)) return;
    uint eid = tg_ids[slot];
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
    uint ib32 = lane >> 2, l = lane & 3;
    float acc[2 * UNITS] = {0.f, 0.f, 0.f, 0.f};
    uint nsb = p.cols / 256;
    for (uint sb = 0; sb < nsb; sb++) {
        device const float4 *xv = (device const float4 *)(x + sb * 256 + lane * 8);
        float4 x0 = xv[0], x1 = xv[1];
        half ds[2 * UNITS]; ushort4 qraw[2 * UNITS];
        for (uint r = 0; r < 2 * UNITS; r++) {
            uint row = r < UNITS ? j + r : p.ff + j + (r - UNITS);
            device const block_iq2_xxs *bk = (device const block_iq2_xxs *)(We + ulong(row) * p.row_bytes) + sb;
            ds[r] = bk->d;
            qraw[r] = ushort4(*(device const packed_ushort4 *)(bk->qs + ib32 * 4));
        }
        for (uint r = 0; r < 2 * UNITS; r++) {
            uint aux0 = uint(qraw[r].x) | (uint(qraw[r].y) << 16);
            uint aux1 = uint(qraw[r].z) | (uint(qraw[r].w) << 16);
            float db = float(ds[r]) * (0.5f + float(aux1 >> 28)) * 0.25f;
            float4 w0, w1;
            iq2_unpack8(aux0, aux1, l, w0, w1);
            acc[r] += db * (dot(w0, x0) + dot(w1, x1));
        }
    }
    for (uint r = 0; r < 2 * UNITS; r++) acc[r] = simd_sum(acc[r]);
    if (lane < UNITS) {
        float gt = acc[lane], up = acc[UNITS + lane];
        if (p.use_map & 2u) { gt += lora_gu[(slot * 2u) * p.ff + j + lane]; up += lora_gu[(slot * 2u + 1u) * p.ff + j + lane]; }
        act[slot * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
    }
}

// Down (Q2_0, 64 vals/block, 18 B/block): 2 rows/SG (8 rows/TG, H/8 TGs), 16 lanes/block (9 exact steps).
kernel void moe_down_q2_0(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                          device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                          device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                          device float *state [[buffer(6)]], device const float *resid [[buffer(7)]],
                          device const char *Wall [[buffer(8)]], constant uint *slot_map [[buffer(9)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    threadgroup float tg_wts[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) { tg_ids[lane] = ids[lane]; tg_wts[lane] = wts[lane]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = (tg * 4 + sg) * 2;
    if (row0 >= H) return;
    uint nb = p.ff / 64, half_ = lane >> 4, b = lane & 15;
    float total0 = 0.f, total1 = 0.f;
    for (uint s = 0, K = moe_top_k(p.use_map); s < K; s++) {
        uint eid = tg_ids[s];
        device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
        device const block_q2_0 *bk0 = (device const block_q2_0 *)(We + ulong(row0) * p.row_bytes);
        device const block_q2_0 *bk1 = (device const block_q2_0 *)(We + ulong(row0 + 1) * p.row_bytes);
        device const float *xs = act + s * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = half_; ib < nb; ib += 2) {
            float4 xv = *(device const float4 *)(xs + ib * 64 + b * 4);
            device const block_q2_0 *b0 = bk0 + ib, *b1 = bk1 + ib;
            half d0 = b0->d, d1 = b1->d;
            uchar q0 = b0->qs[b], q1 = b1->qs[b];
            acc0 += float(d0) * dot(q2_unpack4(q0), xv);
            acc1 += float(d1) * dot(q2_unpack4(q1), xv);
        }
        float w = tg_wts[s];
        total0 += w * simd_sum(acc0);
        total1 += w * simd_sum(acc1);
    }
    if (lane < 2) {
        uint row = row0 + lane;
        float tot = lane == 0 ? total0 : total1;
        device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * tot;
        state[row] = s1; state[H + row] = s2; state[2 * H + row] = tot;
        hout[row] = resid[row] + (c + tot) * p.conv_scale;
    }
}

// Down (IQ4_NL, 32 vals/block, 18 B/block): 2 rows/SG, 4 lanes/block (8 blocks/step).
kernel void moe_down_iq4_nl(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                            device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                            device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                            device float *state [[buffer(6)]], device const float *resid [[buffer(7)]],
                            device const char *Wall [[buffer(8)]], constant uint *slot_map [[buffer(9)]],
                            uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    threadgroup float tg_wts[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) { tg_ids[lane] = ids[lane]; tg_wts[lane] = wts[lane]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = (tg * 4 + sg) * 2;
    if (row0 >= H) return;
    uint nb = p.ff / 32, part = lane & 3, sh = part * 4;
    float total0 = 0.f, total1 = 0.f;
    for (uint s = 0, K = moe_top_k(p.use_map); s < K; s++) {
        uint eid = tg_ids[s];
        device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
        device const block_iq4_nl *bk0 = (device const block_iq4_nl *)(We + ulong(row0) * p.row_bytes);
        device const block_iq4_nl *bk1 = (device const block_iq4_nl *)(We + ulong(row0 + 1) * p.row_bytes);
        device const float *xs = act + s * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = lane >> 2; ib < nb; ib += 8) {
            float4 xl = *(device const float4 *)(xs + ib * 32 + sh);
            float4 xh = *(device const float4 *)(xs + ib * 32 + 16 + sh);
            device const block_iq4_nl *b0 = bk0 + ib, *b1 = bk1 + ib;
            half d0 = b0->d, d1 = b1->d;
            uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0->qs + sh));
            uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1->qs + sh));
            float4 lo0 = float4(kvalues_iq4nl[q0.x & 0xF], kvalues_iq4nl[q0.y & 0xF], kvalues_iq4nl[q0.z & 0xF], kvalues_iq4nl[q0.w & 0xF]);
            float4 hi0 = float4(kvalues_iq4nl[q0.x >> 4],  kvalues_iq4nl[q0.y >> 4],  kvalues_iq4nl[q0.z >> 4],  kvalues_iq4nl[q0.w >> 4]);
            float4 lo1 = float4(kvalues_iq4nl[q1.x & 0xF], kvalues_iq4nl[q1.y & 0xF], kvalues_iq4nl[q1.z & 0xF], kvalues_iq4nl[q1.w & 0xF]);
            float4 hi1 = float4(kvalues_iq4nl[q1.x >> 4],  kvalues_iq4nl[q1.y >> 4],  kvalues_iq4nl[q1.z >> 4],  kvalues_iq4nl[q1.w >> 4]);
            acc0 += float(d0) * (dot(lo0, xl) + dot(hi0, xh));
            acc1 += float(d1) * (dot(lo1, xl) + dot(hi1, xh));
        }
        float w = tg_wts[s];
        total0 += w * simd_sum(acc0);
        total1 += w * simd_sum(acc1);
    }
    if (lane < 2) {
        uint row = row0 + lane;
        float tot = lane == 0 ? total0 : total1;
        device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * tot;
        state[row] = s1; state[H + row] = s2; state[2 * H + row] = tot;
        hout[row] = resid[row] + (c + tot) * p.conv_scale;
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
    float4 v[PER4]; float ss = 0.f;
    for (uint k = 0; k < PER4; k++) {
        uint idx4 = t + TGN * k;
        uint i = idx4 * 4;
        device const block_q8_0 *bk = b + i / 32;
        v[k] = float(bk->d) * float4(char4(*(device const packed_char4 *)(bk->qs + (i % 32))));
        ss += dot(v[k], v[k]);
    }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    device float4 *out4 = (device float4 *)(out + tk * H);
    device const float4 *nw4 = (device const float4 *)nw;
    for (uint k = 0; k < PER4; k++) { uint idx4 = t + TGN * k; out4[idx4] = v[k] * inv * nw4[idx4]; }
}

kernel void embed_norm_q4_K_b(device const char *W [[buffer(0)]], device float *out [[buffer(1)]],
                              device const uint *tok [[buffer(2)]], device const float *nw [[buffer(3)]],
                              uint tk [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    device const block_q4_K *b = (device const block_q4_K *)(W + ulong(tok[tk]) * (H / 256) * 144);
    float4 v[PER4]; float ss = 0.f;
    for (uint k = 0; k < PER4; k++) {
        uint idx4 = t + TGN * k;
        v[k] = deq_q4_K_4(b, idx4 * 4);
        ss += dot(v[k], v[k]);
    }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    device float4 *out4 = (device float4 *)(out + tk * H);
    device const float4 *nw4 = (device const float4 *)nw;
    for (uint k = 0; k < PER4; k++) { uint idx4 = t + TGN * k; out4[idx4] = v[k] * inv * nw4[idx4]; }
}

// mixk over a batch: grid (nq, L), 192 threads (float4). Slots [16][B][H]; partial [L][H]; out [L][4][H].
struct MIXB { uint nblk; uint nq; uint raw; int write_slot; uint has_norm; uint idx[11]; ulong norm_off[4]; uint rinv_base; uint B; };
kernel void mixk_b(device float *slots [[buffer(0)]], device const float *partial [[buffer(1)]],
                   device const float *query [[buffer(2)]], device float *out [[buffer(3)]],
                   constant MIXB &p [[buffer(4)]], device const char *W [[buffer(5)]], device float *rinv [[buffer(6)]],
                   uint2 tgp [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[18];
    threadgroup float part[18][11];
    uint q = tgp.x, tk = tgp.y, t = t2.x;
    const uint H4 = H / 4;
    device const float4 *p4 = (device const float4 *)(partial + tk * H);
    device float4 *sl4 = (device float4 *)slots;
    device float4 *out4 = (device float4 *)(out + (tk * 4 + q) * H);
    float4 pv = p4[t];
    float inv = rsqrt(tg_sum18(dot(pv, pv), scratch, sg, lane) / float(H) + EPS);
    float4 pvn = pv * inv;
    if (p.write_slot >= 0 && q == 0) sl4[(uint(p.write_slot) * p.B + tk) * H4 + t] = pvn;
    float4 o;
    if (p.raw) {
        o = pv;
    } else {
        uint ns = p.nblk + 1;
        device const float4 *qv = (device const float4 *)(query + q * H);
        float4 qi = qv[t];
        for (uint s = 0; s < p.nblk; s++) {
            float v = simd_sum(dot(sl4[(p.idx[s] * p.B + tk) * H4 + t], qi));
            if (lane == 0) part[sg][s] = v;
        }
        {
            float v = simd_sum(dot(pvn, qi));
            if (lane == 0) part[sg][p.nblk] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lg[11]; float mx = -INFINITY;
        for (uint s = 0; s < ns; s++) {
            float v = 0.f;
            for (uint k = 0; k < 18; k++) v += part[k][s];
            lg[s] = v * rsqrt(float(H));
            mx = max(mx, lg[s]);
        }
        float den = 0.f;
        for (uint s = 0; s < ns; s++) { lg[s] = exp(lg[s] - mx); den += lg[s]; }
        float iden = 1.f / den;
        o = lg[p.nblk] * pvn;
        for (uint s = 0; s < p.nblk; s++) o += lg[s] * sl4[(p.idx[s] * p.B + tk) * H4 + t];
        o *= iden;
    }
    float inv2 = rsqrt(tg_sum18(dot(o, o), scratch, sg, lane) / float(H) + EPS);
    if (t == 0) rinv[tk * 16 + p.rinv_base + q] = inv2;
    if (p.has_norm) {
        device const float4 *nw4 = (device const float4 *)(W + p.norm_off[q]);
        o *= inv2 * nw4[t];
    }
    out4[t] = o;
}

// RMSNorm rows in place over a batch: grid (rows, L), 576 threads (1 float4/thread).
struct NORMSB { ulong norm_off[4]; uint row[4]; uint tstride; uint pad; };
kernel void norm_rows_b(device float *x [[buffer(0)]], device const char *W [[buffer(1)]], constant NORMSB &p [[buffer(2)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[18];
    uint t = t2.x;
    device float4 *xr = (device float4 *)(x + tgp.y * p.tstride + p.row[tgp.x] * H);
    float4 v = xr[t];
    float inv = rsqrt(tg_sum18(dot(v, v), scratch, sg, lane) / float(H) + EPS);
    device const float4 *nw4 = (device const float4 *)(W + p.norm_off[tgp.x]);
    xr[t] = v * inv * nw4[t];
}

// Loop controllers over a batch (fused ctrl_up + norm_rows): grid (nslot, L), 192 threads.
struct CTRLB { uint nslot; uint pad; ulong down_off[4]; ulong gain_off[4]; ulong forget_off[4]; ulong norm_off[4];
               uint xrow[4]; uint mrow[4]; uint orow[4]; uint xinv[4]; uint minv[4]; uint xts; uint mts; uint ots; uint pad2; };
#ifdef INK_WIDE_GPU
kernel void ctrl_down_b(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                        device const float *M [[buffer(2)]], device float *low [[buffer(3)]],
                        constant CTRLB &p [[buffer(4)]], device const float *rinv [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint r = tgp.x, tk = tgp.y;
    if (r >= 64 * p.nslot) return;
    uint c = r >> 6, row = r & 63;
    device const float *x = X + tk * p.xts + p.xrow[c] * H, *m = M + tk * p.mts + p.mrow[c] * H;
    float ix = rinv[tk * 16 + p.xinv[c]], im = rinv[tk * 16 + p.minv[c]];
    device const block_q8_0 *b = (device const block_q8_0 *)(W + p.down_off[c] + ulong(row) * (2 * H / 32) * 34);
    uint part = lane & 3;
    float acc = 0.f;
    threadgroup float part_sum[ROW_SGS];
    const uint ib0 = (lane >> 2) + (sg >> 1) * 8u;   // two simdgroups an input, half its blocks each
    if (!(sg & 1u)) for (uint ib = ib0; ib < H / 32; ib += 16) {
        device const float4 *xv = (device const float4 *)(x + ib * 32 + part * 8);
        device const packed_char4 *qq = (device const packed_char4 *)(b[ib].qs + part * 8);
        acc += float(b[ib].d) * ix * (dot(float4(char4(qq[0])), xv[0]) + dot(float4(char4(qq[1])), xv[1]));
    }
    device const block_q8_0 *bm = b + (H / 32);
    if (sg & 1u) for (uint ib = ib0; ib < H / 32; ib += 16) {
        device const float4 *mv = (device const float4 *)(m + ib * 32 + part * 8);
        device const packed_char4 *qq = (device const packed_char4 *)(bm[ib].qs + part * 8);
        acc += float(bm[ib].d) * im * (dot(float4(char4(qq[0])), mv[0]) + dot(float4(char4(qq[1])), mv[1]));
    }
    acc = simd_sum(acc);
    if (lane == 0) part_sum[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) low[(tk * 4 + c) * 64 + row] = part_sum[0] + part_sum[1] + part_sum[2] + part_sum[3];
}
#else
kernel void ctrl_down_b(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                        device const float *M [[buffer(2)]], device float *low [[buffer(3)]],
                        constant CTRLB &p [[buffer(4)]], device const float *rinv [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint r = tgp.x * nsg + sg, tk = tgp.y;
    if (r >= 64 * p.nslot) return;
    uint c = r >> 6, row = r & 63;
    device const float *x = X + tk * p.xts + p.xrow[c] * H, *m = M + tk * p.mts + p.mrow[c] * H;
    float ix = rinv[tk * 16 + p.xinv[c]], im = rinv[tk * 16 + p.minv[c]];
    device const block_q8_0 *b = (device const block_q8_0 *)(W + p.down_off[c] + ulong(row) * (2 * H / 32) * 34);
    uint part = lane & 3;
    float acc = 0.f;
    for (uint ib = lane >> 2; ib < H / 32; ib += 8) {
        device const float4 *xv = (device const float4 *)(x + ib * 32 + part * 8);
        device const packed_char4 *qq = (device const packed_char4 *)(b[ib].qs + part * 8);
        acc += float(b[ib].d) * ix * (dot(float4(char4(qq[0])), xv[0]) + dot(float4(char4(qq[1])), xv[1]));
    }
    device const block_q8_0 *bm = b + (H / 32);
    for (uint ib = lane >> 2; ib < H / 32; ib += 8) {
        device const float4 *mv = (device const float4 *)(m + ib * 32 + part * 8);
        device const packed_char4 *qq = (device const packed_char4 *)(bm[ib].qs + part * 8);
        acc += float(bm[ib].d) * im * (dot(float4(char4(qq[0])), mv[0]) + dot(float4(char4(qq[1])), mv[1]));
    }
    acc = simd_sum(acc);
    if (lane == 0) low[(tk * 4 + c) * 64 + row] = acc;
}
#endif
kernel void ctrl_up_b(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                      device const float *M [[buffer(2)]], device const float *low [[buffer(3)]],
                      device float *out [[buffer(4)]], constant CTRLB &p [[buffer(5)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float4 lc4[16];
    uint r = tgp.x * 64 + (t >> 1), ib = t & 1, c = tgp.y, tk = tgp.z;
    if (t < 16) lc4[t] = *(device const float4 *)(low + (tk * 4 + c) * 64 + t * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r >= H) return;
    float sgv = q8_dot32(((device const block_q8_0 *)(W + p.gain_off[c] + ulong(r) * 68))[ib], lc4 + ib * 8);
    float sfv = q8_dot32(((device const block_q8_0 *)(W + p.forget_off[c] + ulong(r) * 68))[ib], lc4 + ib * 8);
    sgv += simd_shuffle_xor(sgv, 1);
    sfv += simd_shuffle_xor(sfv, 1);
    if (ib == 0) {
        float x = X[tk * p.xts + p.xrow[c] * H + r], m = M[tk * p.mts + p.mrow[c] * H + r];
        out[tk * p.ots + p.orow[c] * H + r] = (1.f - safe_tanh(sfv)) * x + safe_tanh(sgv) * m;
    }
}

// Segmented Q8_0 matmul over L <= MAXT tokens: each simdgroup does R rows x L tokens; the weight
// block is loaded once (kept as char4 to minimize register pressure) and applied to every token.
// Reads x directly from L1 cache (no TG staging or barriers for small L). Accumulation order per
// lane matches mvs_q8_0 bit for bit.
struct MVSB { uint nseg; uint cols; uint total_rows; uint ep; ulong row_bytes; ulong ep_conv_off; float ep_scale; uint L;
              uint xts[3]; uint yts; uint is_tree; uint pad; uint anc[16]; SEG seg[8]; };
template <uint MAXT, uint R>
kernel void mvs_b_t(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                    device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                    device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                    device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                    constant MVSB &p [[buffer(8)]], device float *hist [[buffer(9)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[4];
    threadgroup uint bi[4];
    uint row_tg = tg * (4 * R);
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0 + sg * R;
    bool active = local0 < s.rows;
    if (!active && p.ep != 1 && p.ep != 4) return;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint xts = p.xts[s.in];
    uint nb = p.cols / 32, part = lane & 3, L = p.L;
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) acc[r][t] = 0.f;
    }
    if (active) {
        device const char *wbase = W + s.w_off + ulong(local0) * p.row_bytes;
        for (uint ib = lane >> 2; ib < nb; ib += 8) {
            float wd[R]; float4 wa[R], wb[R];
            #pragma unroll
            for (uint r = 0; r < R; r++) {
                device const block_q8_0 *bk = (device const block_q8_0 *)(wbase + ulong(r) * p.row_bytes) + ib;
                device const packed_char4 *qq = (device const packed_char4 *)(bk->qs + part * 8);
                wd[r] = float(bk->d); wa[r] = float4(char4(qq[0])); wb[r] = float4(char4(qq[1]));
            }
            uint xoff = ib * 32 + part * 8;
            #pragma unroll
            for (uint t = 0; t < MAXT; t++) {
                if (t >= L) break;
                device const float4 *xv = (device const float4 *)(xs + t * xts + xoff);
                float4 xa = xv[0], xb = xv[1];
                #pragma unroll
                for (uint r = 0; r < R; r++) acc[r][t] += wd[r] * (dot(wa[r], xa) + dot(wb[r], xb));
            }
        }
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            #pragma unroll
            for (uint t = 0; t < MAXT; t++) {
                if (t >= L) break;
                acc[r][t] = simd_sum(acc[r][t]);
            }
        }
    }
    if (p.ep == 1 || p.ep == 4) {
        uint nparts = p.total_rows / (4 * R);
        for (uint t = 0; t < L; t++) {
            float best = -INFINITY; uint bidx = 0xFFFFFFFFu;
            if (active && lane == 0) {
                for (uint r = 0; r < R; r++) {
                    uint row = s.out_off + local0 + r;
                    if (row < 200058) {
                        float lv = p.ep == 1 ? softcap(acc[r][t], 30.f) : acc[r][t];
                        if (p.ep == 1) y[t * 201024 + row] = lv;
                        if (lv > best) { best = lv; bidx = row; }
                    } else if (p.ep == 1) {
                        y[t * 201024 + row] = -INFINITY;
                    }
                }
            }
            if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0 && lane == 0) {
                float B = bv[0]; uint I = bi[0];
                for (uint j = 1; j < 4; j++) if (bv[j] > B || (bv[j] == B && bi[j] < I)) { B = bv[j]; I = bi[j]; }
                ((device float2 *)yout)[ulong(t) * nparts + tg] = float2(B, as_type<float>(I));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    if (lane != 0) return;
    for (uint r = 0; r < R; r++) {
        uint row = local0 + r;
        if (p.ep == 0) {
            for (uint t = 0; t < L; t++) y[t * p.yts + s.out_off + row] = acc[r][t];
        } else {
            device const float *cw = (device const float *)(W + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            hist[row] = s0; hist[H + row] = s1; hist[2 * H + row] = s2;
            for (uint t = 0; t < L; t++) {
                float v = acc[r][t];
                float c;
                if (p.is_tree) {
                    uint ap = p.anc[t];
                    float t0 = hist[(ap & 0xFFu) * H + row];
                    float t1 = hist[((ap >> 8) & 0xFFu) * H + row];
                    float t2 = hist[((ap >> 16) & 0xFFu) * H + row];
                    c = cw[0] * t0 + cw[1] * t1 + cw[2] * t2 + cw[3] * v;
                } else {
                    c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
                    s0 = s1; s1 = s2; s2 = v;
                }
                hist[(3 + t) * H + row] = v;
                float a = (c + v) * p.ep_scale;
                yout[t * H + row] = p.ep == 2 ? resid[t * H + row] + a : a;
            }
            if (!p.is_tree) { state[row] = s0; state[H + row] = s1; state[2 * H + row] = s2; }
        }
    }
}
template [[host_name("mvs_b_4")]] kernel void mvs_b_t<4, 4>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, uint, uint, uint);
template [[host_name("mvs_b_8")]] kernel void mvs_b_t<8, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, uint, uint, uint);
template [[host_name("mvs_b_16")]] kernel void mvs_b_t<16, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, uint, uint, uint);

// Q6_K lm_head over L <= MAXT tokens: 4 simdgroups x R rows, 32 lanes/superblock, two float4 dots/row/tok.
// Mirrors mvs_b_t register footprint and matches lm_head_q6_K bit for bit.
template <uint MAXT, uint R>
kernel void lm_head_q6_K_b_t(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                             device float *y [[buffer(2)]], device float *yout [[buffer(3)]],
                             constant MVSB &p [[buffer(4)]],
                             uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[4];
    threadgroup uint bi[4];
    SEG s = p.seg[0];
    uint local0 = tg * (4 * R) + sg * R;
    bool active = local0 < s.rows;
    if (!active && p.ep == 0) return;
    uint xts = p.xts[0], L = p.L;
    uint n = lane >> 4, qp = (lane >> 3) & 1, l = (lane & 7) * 4, is = (lane >> 2) & 1;
    uint ql_off = 64 * n + 32 * qp + l, qh_off = 32 * n + l, sc_off = 8 * n + is + 2 * qp;
    uint qh_sh0 = 2 * qp, qh_sh1 = 4 + 2 * qp;
    uint nsb = p.cols / 256;
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) acc[r][t] = 0.f;
    }
    if (active) {
        device const char *wbase = W + s.w_off + ulong(local0) * p.row_bytes;
        for (uint sb = 0; sb < nsb; sb++) {
            half dh[R]; uchar4 qlr[R], qhr[R]; char sc0r[R], sc1r[R];
            #pragma unroll
            for (uint r = 0; r < R; r++) {
                device const block_q6_K *bk = (device const block_q6_K *)(wbase + ulong(r) * p.row_bytes) + sb;
                dh[r] = bk->d;
                qlr[r] = uchar4(*(device const packed_uchar4 *)(bk->ql + ql_off));
                qhr[r] = uchar4(*(device const packed_uchar4 *)(bk->qh + qh_off));
                sc0r[r] = bk->scales[sc_off];
                sc1r[r] = bk->scales[sc_off + 4];
            }
            float4 wa[R], wb[R];
            #pragma unroll
            for (uint r = 0; r < R; r++) {
                float d = float(dh[r]);
                float ds0 = d * float(sc0r[r]);
                float ds1 = d * float(sc1r[r]);
                wa[r] = float4(int4((qlr[r] & 0xF) | (((qhr[r] >> qh_sh0) & 3) << 4)) - 32) * ds0;
                wb[r] = float4(int4((qlr[r] >>  4) | (((qhr[r] >> qh_sh1) & 3) << 4)) - 32) * ds1;
            }
            uint xoff = sb * 256 + n * 128 + 32 * qp + l;
            #pragma unroll
            for (uint t = 0; t < MAXT; t++) {
                if (t >= L) break;
                device const float *xb = x0 + t * xts + xoff;
                float4 xa = *(device const float4 *)(xb);
                float4 xb4 = *(device const float4 *)(xb + 64);
                #pragma unroll
                for (uint r = 0; r < R; r++) acc[r][t] += dot(wa[r], xa) + dot(wb[r], xb4);
            }
        }
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            #pragma unroll
            for (uint t = 0; t < MAXT; t++) {
                if (t >= L) break;
                acc[r][t] = simd_sum(acc[r][t]);
            }
        }
    }
    if (p.ep == 0) {
        if (lane != 0) return;
        for (uint r = 0; r < R; r++)
            for (uint t = 0; t < L; t++) y[t * p.yts + s.out_off + local0 + r] = acc[r][t];
        return;
    }
    uint nparts = p.total_rows / (4 * R);
    for (uint t = 0; t < L; t++) {
        float best = -INFINITY; uint bidx = 0xFFFFFFFFu;
        if (active && lane == 0) {
            for (uint r = 0; r < R; r++) {
                uint row = s.out_off + local0 + r;
                if (row < 200058) {
                    float lv = p.ep == 1 ? softcap(acc[r][t], 30.f) : acc[r][t];
                    if (p.ep == 1) y[t * 201024 + row] = lv;
                    if (lv > best) { best = lv; bidx = row; }
                } else if (p.ep == 1) {
                    y[t * 201024 + row] = -INFINITY;
                }
            }
        }
        if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
            float B = bv[0]; uint I = bi[0];
            for (uint j = 1; j < 4; j++) if (bv[j] > B || (bv[j] == B && bi[j] < I)) { B = bv[j]; I = bi[j]; }
            ((device float2 *)yout)[ulong(t) * nparts + tg] = float2(B, as_type<float>(I));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("lm_head_q6_K_b_4")]] kernel void lm_head_q6_K_b_t<4, 4>(device const char *, device const float *, device float *, device float *, constant MVSB &, uint, uint, uint);
template [[host_name("lm_head_q6_K_b_8")]] kernel void lm_head_q6_K_b_t<8, 2>(device const char *, device const float *, device float *, device float *, constant MVSB &, uint, uint, uint);
template [[host_name("lm_head_q6_K_b_16")]] kernel void lm_head_q6_K_b_t<16, 2>(device const char *, device const float *, device float *, device float *, constant MVSB &, uint, uint, uint);

// F32 matvec over L tokens (router): y[t][r] = W[r] . x[t]; x token stride xts.
#ifdef INK_WIDE_GPU
kernel void mv_f32_b(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],    // rows (<=128), cols, L, xts
                     uint r [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[MAXL][ROW_SGS];
    float acc[MAXL];
    for (uint t = 0; t < MAXL; t++) acc[t] = 0.f;
    if (r < p.x) {
        device const char *w = W + ulong(r) * p.y * ROUTER_BYTES;
        for (uint i = sg * 32u + lane; i < p.y / 4; i += ROW_SGS * 32u) {
            float4 wv = router4(w, i);
            for (uint t = 0; t < p.z; t++) acc[t] += dot(wv, *(device const float4 *)(x + t * p.w + i * 4));
        }
    }
    for (uint t = 0; t < p.z; t++) { float v = simd_sum(acc[t]); if (lane == 0) part[t][sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < p.z) y[lane * 128u + r] = part[lane][0] + part[lane][1] + part[lane][2] + part[lane][3];
}
#else
kernel void mv_f32_b(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],    // rows (<=128), cols, L, xts
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint r = tg * 4 + sg;
    if (r >= p.x) {
        if (lane == 0 && r < 128u) for (uint t = 0; t < p.z; t++) y[t * 128u + r] = 0.f;
        return;
    }
    device const char *w = W + ulong(r) * p.y * ROUTER_BYTES;
    float acc[MAXL];
    for (uint t = 0; t < MAXL; t++) acc[t] = 0.f;
    for (uint i = lane; i < p.y / 4; i += 32) {
        float4 wv = router4(w, i);
        for (uint t = 0; t < p.z; t++) acc[t] += dot(wv, *(device const float4 *)(x + t * p.w + i * 4));
    }
    for (uint t = 0; t < p.z; t++) { float v = simd_sum(acc[t]); if (lane == 0) y[t * 128u + r] = v; }
}
#endif

// Attention prologue over L tokens: k/v convs run sequentially over the batch (history recorded).
struct QKVB { uint pos; uint is_global; uint ring; uint L; float conv_scale; uint kv_stride;
              ulong qclip_off, relclip_off, relbias_off, kconv_off, vconv_off;
              uint is_tree; uint pad; uint depth[16]; uint anc[16]; };
template <uint KV_FMT>
kernel void qkv_post_b(device const char *W [[buffer(0)]], device const float *proj [[buffer(1)]],
                       device float *state [[buffer(2)]], device char *K [[buffer(3)]], device char *V [[buffer(4)]],
                       device float *qout [[buffer(5)]], device float *rel [[buffer(6)]], constant QKVB &p [[buffer(7)]],
                       device float *hist [[buffer(8)]],
                       uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const float QK_CLIP = 22.627416997969522f;
    const uint PS = 8664;   // proj stride per token
    if (h < 24 || h >= 40) {
        uint max_d_all = min(p.pos + p.L, 1024u);
        if (h >= 40 && ((h - 40) % 4) * 256 >= max_d_all) return;
        for (uint t = 0; t < p.L; t++) {
            uint dpos = p.is_tree ? p.pos + p.depth[t] : p.pos + t;
            float tau = p.is_global ? 1.f + 0.1f * log(max(float(dpos + 1) / 8192.f, 1.f)) : 1.f;
            device const float *pj = proj + t * PS;
            if (h < 24) {
                device const float *g = (device const float *)(W + p.qclip_off) + h * 128;
                float4 v = *(device const float4 *)(pj + h * 128 + lane * 4) * *(device const float4 *)(g + lane * 4);
                float n = sqrt(simd_sum(dot(v, v)));
                v *= min(QK_CLIP / (n + 1e-6f), 1.f) * tau;
                *(device float4 *)(qout + t * 3072 + h * 128 + lane * 4) = v;
            } else {
                uint hr = (h - 40) / 4, quarter = (h - 40) % 4;
                uint max_d = min(dpos + 1, 1024u);
                uint e_lo = quarter * 256;
                if (e_lo >= max_d) continue;
                uint e_hi = min(e_lo + 256, max_d);
                device const float *g = (device const float *)(W + p.relclip_off) + hr * 16;
                float v = lane < 16 ? pj[3072 + hr * 16 + lane] * g[lane] : 0.f;
                float n = sqrt(simd_sum(v * v));
                v *= min(8.f / (n + 1e-6f), 1.f) * tau;
                float4 r0 = float4(simd_shuffle(v, 0), simd_shuffle(v, 1), simd_shuffle(v, 2), simd_shuffle(v, 3));
                float4 r1 = float4(simd_shuffle(v, 4), simd_shuffle(v, 5), simd_shuffle(v, 6), simd_shuffle(v, 7));
                float4 r2 = float4(simd_shuffle(v, 8), simd_shuffle(v, 9), simd_shuffle(v, 10), simd_shuffle(v, 11));
                float4 r3 = float4(simd_shuffle(v, 12), simd_shuffle(v, 13), simd_shuffle(v, 14), simd_shuffle(v, 15));
                device const float4 *rb4 = (device const float4 *)(W + p.relbias_off);
                for (uint e = e_lo + lane; e < e_hi; e += 32) {
                    rel[t * 24 * 1024 + hr * 1024 + e] = dot(rb4[e * 4], r0) + dot(rb4[e * 4 + 1], r1) + dot(rb4[e * 4 + 2], r2) + dot(rb4[e * 4 + 3], r3);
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
        uint ap = p.is_tree ? p.anc[t] : 0u;
        uint i0 = ap & 0xFFu, i1 = (ap >> 8) & 0xFFu, i2 = (ap >> 16) & 0xFFu;
        float4 o;
        for (uint j = 0; j < 4; j++) {
            uint c = hk * 128 + lane * 4 + j;
            float xc = src[c];
            float t0 = p.is_tree ? hs[i0 * 1024 + c] : s0[j];
            float t1 = p.is_tree ? hs[i1 * 1024 + c] : s1[j];
            float t2 = p.is_tree ? hs[i2 * 1024 + c] : s2[j];
            float y = cw[c * 4] * t0 + cw[c * 4 + 1] * t1 + cw[c * 4 + 2] * t2 + cw[c * 4 + 3] * xc;
            if (p.is_global) y += dyn[0] * xc + dyn[1] * t2 + dyn[2] * t1 + dyn[3] * t0;
            if (!p.is_tree) { s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = xc; }
            hs[(3 + t) * 1024 + c] = xc;
            o[j] = (y + xc) * p.conv_scale;
        }
        float ss = simd_sum(dot(o, o));
        if (isk) o *= min(QK_CLIP / (sqrt(ss) + 1e-6f), 1.f);
        else o *= rsqrt(ss / 128.f + EPS);
        uint slot = p.is_global ? p.pos + t : (p.pos + t) % p.ring;
        kv_store<KV_FMT>(isk ? K : V, p.kv_stride, hk, slot, lane, o);
    }
    if (!p.is_tree) {
        for (uint j = 0; j < 4; j++) {
            uint c = hk * 128 + lane * 4 + j;
            st[c] = s0[j]; st[1024 + c] = s1[j]; st[2048 + c] = s2[j];
        }
    }
}
KV_INST(qkv_post_b, device const char *, device const float *, device float *, device char *, device char *, device float *, device float *, constant QKVB &, device float *, uint, uint)

// Coalesced GQA split-K attention over L query tokens: grid (8 KV heads, nch, ceil(L / 8)),
// up to 8 simdgroups per threadgroup (one query token x 3 GQA heads per simdgroup).
// All simdgroups cooperatively load each 8-key K/V block once into TG memory, matching attn_split bit for bit.
struct ATTB { uint pos; uint slot_mod; uint c0; uint chunk; uint nchunks; uint is_global; uint L; uint kv_stride;
              uint is_tree; uint pad; uint depth[16]; uint mask[16]; };
// Batch row at depth d on a tree row's path (parents precede children, so it is the d-th set bit).
// Tree rows add their path's keys at logical positions. At row positions, a branch can fall in a later
// 8-key block than in single-token decode, which rounds differently.
inline uint tree_path_row(uint mask, uint d) {
    for (; d; d--) mask &= mask - 1u;
    return ctz(mask);
}
template <uint KV_FMT>
kernel void attn_split_b(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                         device const char *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                         device float *scratch [[buffer(4)]], device const float *proj [[buffer(5)]],
                         device float *o [[buffer(6)]], constant ATTB &p [[buffer(7)]],
                         uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float4 k_buf[8][32];
    threadgroup float4 v_buf[8][32];
    uint hk = tgp.x, c = tgp.y, tq = tgp.z * 8 + sg;
    bool qvalid = tq < p.L;
    uint h0 = hk * 3, h1 = h0 + 1, h2 = h0 + 2;
    const float scale = rsqrt(128.f);
    float4 q0 = 0.f, q1 = 0.f, q2 = 0.f;
    if (qvalid) {
        device const float *qt = q + tq * 3072;
        q0 = *(device const float4 *)(qt + h0 * 128 + lane * 4) * scale;
        q1 = *(device const float4 *)(qt + h1 * 128 + lane * 4) * scale;
        q2 = *(device const float4 *)(qt + h2 * 128 + lane * 4) * scale;
    }
    uint qdepth = (qvalid && p.is_tree) ? p.depth[tq] : tq;
    uint qpos = p.pos + qdepth;
    uint qmask = (qvalid && p.is_tree) ? p.mask[tq] : 0u;
    uint lo = p.is_global ? 0u : (qpos >= 1023u ? qpos - 1023u : 0u);
    uint max_kpos = p.pos + p.L - 1;
    uint min_lo = p.is_global ? 0u : (p.pos >= 1023u ? p.pos - 1023u : 0u);
    device const float *rel0 = rel + (tq * 24 + h0) * 1024;
    device const float *rel1 = rel0 + 1024, *rel2 = rel0 + 2048;
    uint ck_lo = (p.c0 + c) * p.chunk, ck_hi = ck_lo + p.chunk;
    float m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f, m2 = -INFINITY, l2 = 0.f;
    float4 acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    bool interior = p.is_global && (ck_hi <= p.pos + 1u) && (p.pos + 1u - ck_hi >= 1024u);
    if (interior) {
        for (uint b = ck_lo; b < ck_hi; b += 8) {
            for (uint kk = sg; kk < 8; kk += nsg) {
                uint tk = b + kk;
                k_buf[kk][lane] = kv_load<KV_FMT>(K, p.kv_stride, hk, tk, lane);
                v_buf[kk][lane] = kv_load<KV_FMT>(V, p.kv_stride, hk, tk, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (qvalid) {
                float s0[8], s1[8], s2[8];
                float bm0 = -INFINITY, bm1 = -INFINITY, bm2 = -INFINITY;
                #pragma unroll
                for (uint kk = 0; kk < 8; kk++) {
                    float4 kv = k_buf[kk][lane];
                    float x0 = simd_sum(dot(q0, kv)), x1 = simd_sum(dot(q1, kv)), x2 = simd_sum(dot(q2, kv));
                    s0[kk] = x0; bm0 = max(bm0, x0);
                    s1[kk] = x1; bm1 = max(bm1, x1);
                    s2[kk] = x2; bm2 = max(bm2, x2);
                }
                if (bm0 > m0) { float a0 = m0 == -INFINITY ? 0.f : exp2((m0 - bm0) * LOG2E); acc0 *= a0; l0 *= a0; m0 = bm0; }
                if (bm1 > m1) { float a1 = m1 == -INFINITY ? 0.f : exp2((m1 - bm1) * LOG2E); acc1 *= a1; l1 *= a1; m1 = bm1; }
                if (bm2 > m2) { float a2 = m2 == -INFINITY ? 0.f : exp2((m2 - bm2) * LOG2E); acc2 *= a2; l2 *= a2; m2 = bm2; }
                #pragma unroll
                for (uint kk = 0; kk < 8; kk++) {
                    float w0 = exp2((s0[kk] - m0) * LOG2E), w1 = exp2((s1[kk] - m1) * LOG2E), w2 = exp2((s2[kk] - m2) * LOG2E);
                    l0 += w0; l1 += w1; l2 += w2;
                    float4 vv = v_buf[kk][lane];
                    acc0 += w0 * vv; acc1 += w1 * vv; acc2 += w2 * vv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint b = ck_lo; b < ck_hi; b += 8) {
            if (b > max_kpos) break;
            if (b + 8 <= min_lo) continue;
            for (uint kk = sg; kk < 8; kk += nsg) {
                uint tk = b + kk;
                if (tk >= min_lo && tk <= max_kpos) {
                    uint slot = p.slot_mod ? tk % p.slot_mod : tk;
                    k_buf[kk][lane] = kv_load<KV_FMT>(K, p.kv_stride, hk, slot, lane);
                    v_buf[kk][lane] = kv_load<KV_FMT>(V, p.kv_stride, hk, slot, lane);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (qvalid) {
                float s0[8], s1[8], s2[8];
                float bm0 = -INFINITY, bm1 = -INFINITY, bm2 = -INFINITY;
                for (uint kk = 0; kk < 8; kk++) {
                    uint tk = b + kk;
                    bool vis;
                    uint d;
                    if (tk < p.pos) {
                        vis = (tk >= lo);
                        d = qpos - tk;
                    } else if (tk <= max_kpos) {
                        vis = tk <= qpos;
                        d = qpos - tk;
                    } else {
                        vis = false; d = 0u;
                    }
                    if (!vis) { s0[kk] = s1[kk] = s2[kk] = -INFINITY; continue; }
                    float4 kv = k_buf[kk][lane];
                    if (p.is_tree && tk >= p.pos) {
                        uint kp = p.pos + tree_path_row(qmask, tk - p.pos);
                        kv = kv_load<KV_FMT>(K, p.kv_stride, hk, p.slot_mod ? kp % p.slot_mod : kp, lane);
                    }
                    float x0 = simd_sum(dot(q0, kv)), x1 = simd_sum(dot(q1, kv)), x2 = simd_sum(dot(q2, kv));
                    if (d < 1024) { x0 += rel0[d]; x1 += rel1[d]; x2 += rel2[d]; }
                    s0[kk] = x0; bm0 = max(bm0, x0);
                    s1[kk] = x1; bm1 = max(bm1, x1);
                    s2[kk] = x2; bm2 = max(bm2, x2);
                }
                if (bm0 > m0) { float a0 = m0 == -INFINITY ? 0.f : exp2((m0 - bm0) * LOG2E); acc0 *= a0; l0 *= a0; m0 = bm0; }
                if (bm1 > m1) { float a1 = m1 == -INFINITY ? 0.f : exp2((m1 - bm1) * LOG2E); acc1 *= a1; l1 *= a1; m1 = bm1; }
                if (bm2 > m2) { float a2 = m2 == -INFINITY ? 0.f : exp2((m2 - bm2) * LOG2E); acc2 *= a2; l2 *= a2; m2 = bm2; }
                for (uint kk = 0; kk < 8; kk++) {
                    uint tk = b + kk;
                    bool vis;
                    if (tk < p.pos) vis = (tk >= lo);
                    else if (tk <= max_kpos) vis = tk <= qpos;
                    else vis = false;
                    if (!vis) continue;
                    float w0 = exp2((s0[kk] - m0) * LOG2E), w1 = exp2((s1[kk] - m1) * LOG2E), w2 = exp2((s2[kk] - m2) * LOG2E);
                    l0 += w0; l1 += w1; l2 += w2;
                    float4 vv = v_buf[kk][lane];
                    if (p.is_tree && tk >= p.pos) {
                        uint kp = p.pos + tree_path_row(qmask, tk - p.pos);
                        vv = kv_load<KV_FMT>(V, p.kv_stride, hk, p.slot_mod ? kp % p.slot_mod : kp, lane);
                    }
                    acc0 += w0 * vv; acc1 += w1 * vv; acc2 += w2 * vv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!qvalid) return;
    if (p.nchunks == 1) {
        device const float *pj = proj + tq * 8664;
        float ms[3] = {m0, m1, m2}, ls[3] = {l0, l1, l2};
        float4 ac[3] = {acc0, acc1, acc2};
        for (uint j = 0; j < 3; j++) {
            uint h = h0 + j;
            float sm = pj[6528 + h], sl = 1.f;
            float4 outv = 0.f;
            if (ls[j] > 0.f) {
                float mn = max(sm, ms[j]);
                float a = exp2((sm - mn) * LOG2E), b = exp2((ms[j] - mn) * LOG2E);
                outv = ac[j] * b;
                sl = sl * a + ls[j] * b;
            }
            float4 gate = *(device const float4 *)(pj + 3456 + h * 128 + lane * 4);
            *(device float4 *)(o + tq * 3072 + h * 128 + lane * 4) = outv / sl / (1.f + exp(-gate));
        }
        return;
    }
    device float *out0 = scratch + ((tq * 24 + h0) * p.nchunks + c) * 132;
    device float *out1 = scratch + ((tq * 24 + h1) * p.nchunks + c) * 132;
    device float *out2 = scratch + ((tq * 24 + h2) * p.nchunks + c) * 132;
    if (lane == 0) { out0[0] = m0; out0[1] = l0; out1[0] = m1; out1[1] = l1; out2[0] = m2; out2[1] = l2; }
    *(device float4 *)(out0 + 4 + lane * 4) = acc0;
    *(device float4 *)(out1 + 4 + lane * 4) = acc1;
    *(device float4 *)(out2 + 4 + lane * 4) = acc2;
}
KV_INST(attn_split_b, device const float *, device const char *, device const char *, device const float *, device float *, device const float *, device float *, constant ATTB &, uint3, uint, uint, uint)

// Decode attention for the 4-bit KV cache. Grid (8 KV heads, chunks of 256 keys, ceil(L / NQ)), 256 threads.
// Each thread scores one key for all three heads of its group, then each simdgroup sums the weighted values of 32 keys.
// attn_split needs two barriers for every 8 keys and a simd_sum for every score, and takes 1.6 to 2.2 times as long.
// Single tokens and draft checks (linear or tree) share this template, so they give the same bits.
struct att_key { uint4 w[4]; float4 sc, mn; };
inline att_key att_load_key(device const char *K, ulong idx) {
    device const kv_q4_head *kh = (device const kv_q4_head *)K + idx;
    att_key r;
    #pragma unroll
    for (uint g = 0; g < 4u; g++) r.w[g] = ((device const uint4 *)kh->q)[g];
    r.sc = float4(*(device const half4 *)kh->s); r.mn = float4(*(device const half4 *)kh->mn);
    return r;
}
#ifdef INK_WIDE_GPU
#define ATT_SGS (NQ == 1u ? 16u : 8u)   // two tokens would not fit in threadgroup memory
#else
#define ATT_SGS 8u
#endif
template <uint NQ>
kernel void attn_rows(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                      device const char *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                      device float *scratch [[buffer(4)]], device const float *proj [[buffer(5)]],
                      device float *o [[buffer(6)]], constant ATTB &p [[buffer(7)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float4 Q[NQ][3][32];
    threadgroup float4 QS[NQ][3];           // sums of the scaled query over each block of 32, for the key's minimum
    threadgroup float S[NQ][3][256];
    threadgroup float4 A[ATT_SGS][3][32];
    threadgroup float3 M[8], LS[ATT_SGS];
    const uint hk = tgp.x, h0 = hk * 3u, tq0 = tgp.z * NQ, ck_lo = (p.c0 + tgp.y) * 256u;
    const uint wrap = p.slot_mod ? ck_lo - ck_lo % p.slot_mod : 0u;         // the ring is a whole number of chunks
    const float scale = rsqrt(128.f);
    const uint nq = min(NQ, p.L - tq0);
    for (uint i = sg; i < nq * 3u; i += ATT_SGS) {
        const uint j = i / 3u, h = i % 3u;
        float4 v = *(device const float4 *)(q + (tq0 + j) * 3072u + (h0 + h) * 128u + lane * 4u) * scale;
        Q[j][h][lane] = v;
        const float g = dot(v, float4(1.f));
        float4 r;
        for (uint b = 0; b < 4u; b++) r[b] = simd_sum((lane >> 3) == b ? g : 0.f);
        if (lane == 0) QS[j][h] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tk = ck_lo + t, max_kpos = p.pos + p.L - 1u;
    const bool path = p.is_tree && tk >= p.pos;         // a tree row sees its own branch at the draft positions
    att_key key;
    if (t < 256u && !path && tk <= max_kpos) key = att_load_key(K, ulong(hk) * p.kv_stride + (tk - wrap));
    for (uint j = 0; j < nq && t < 256u; j++) {
        const uint tq = tq0 + j, qpos = p.pos + (p.is_tree ? p.depth[tq] : tq);
        const uint lo = p.is_global || qpos < 1023u ? 0u : qpos - 1023u;
        float3 s = -INFINITY;
        if (tk >= lo && tk <= qpos) {
            if (path) {
                const uint kp = p.pos + tree_path_row(p.mask[tq], tk - p.pos);
                key = att_load_key(K, ulong(hk) * p.kv_stride + (p.slot_mod ? kp % p.slot_mod : kp));
            }
            s = 0.f;
            for (uint g = 0; g < 4u; g++) {
                float3 a = 0.f;
                #pragma unroll
                for (uint i = 0; i < 8u; i++) {
                    const uint u = key.w[g][i >> 1u] >> ((i & 1u) * 16u);
                    const float4 kv = float4(float(u & 15u), float((u >> 4u) & 15u), float((u >> 8u) & 15u), float((u >> 12u) & 15u));
                    a += float3(dot(Q[j][0][g * 8u + i], kv), dot(Q[j][1][g * 8u + i], kv), dot(Q[j][2][g * 8u + i], kv));
                }
                s += a * key.sc[g] + key.mn[g] * float3(QS[j][0][g], QS[j][1][g], QS[j][2][g]);
            }
            const uint d = qpos - tk;
            device const float *r = rel + (tq * 24u + h0) * 1024u + d;
            if (d < 1024u) s += float3(r[0], r[1024], r[2048]);
        }
        S[j][0][t] = s.x; S[j][1][t] = s.y; S[j][2][t] = s.z;
    }
    for (uint j = 0; j < nq; j++) {
        const uint tq = tq0 + j, qpos = p.pos + (p.is_tree ? p.depth[tq] : tq);
        const uint lo = p.is_global || qpos < 1023u ? 0u : qpos - 1023u;
        if (sg < 8u) {
            float3 b = simd_max(float3(S[j][0][t], S[j][1][t], S[j][2][t]));
            if (lane == 0) M[sg] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float3 m = M[0];
        for (uint i = 1; i < 8u; i++) m = max(m, M[i]);
        float4 a0 = 0.f, a1 = 0.f, a2 = 0.f; float3 l = 0.f;
        for (uint i = 0; i < 256u / ATT_SGS; i++) {
            const uint r = sg * (256u / ATT_SGS) + i, kt = ck_lo + r;
            if (kt < lo || kt > qpos) continue;
            uint slot = kt - wrap;
            if (p.is_tree && kt >= p.pos) {
                const uint kp = p.pos + tree_path_row(p.mask[tq], kt - p.pos);
                slot = p.slot_mod ? kp % p.slot_mod : kp;
            }
            const float3 w = exp2((float3(S[j][0][r], S[j][1][r], S[j][2][r]) - m) * LOG2E);
            const float4 v = kv_load<KV_Q4>(V, p.kv_stride, hk, slot, lane);
            l += w; a0 += w.x * v; a1 += w.y * v; a2 += w.z * v;
        }
        A[sg][0][lane] = a0; A[sg][1][lane] = a1; A[sg][2][lane] = a2;
        if (lane == 0) LS[sg] = l;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 3u) {
            float4 acc = 0.f; float ll = 0.f;
            for (uint i = 0; i < ATT_SGS; i++) { acc += A[i][sg][lane]; ll += LS[i][sg]; }
            const uint h = h0 + sg;
            if (p.nchunks == 1u) {
                device const float *pj = proj + tq * 8664u;
                const float sm = pj[6528u + h];
                float sl = 1.f; float4 outv = 0.f;
                if (ll > 0.f) {
                    const float mn = max(sm, m[sg]), a = exp2((sm - mn) * LOG2E), c = exp2((m[sg] - mn) * LOG2E);
                    outv = acc * c; sl = sl * a + ll * c;
                }
                const float4 gate = *(device const float4 *)(pj + 3456u + h * 128u + lane * 4u);
                *(device float4 *)(o + tq * 3072u + h * 128u + lane * 4u) = outv / sl / (1.f + exp(-gate));
            } else {
                device float *out = scratch + ((tq * 24u + h) * p.nchunks + tgp.y) * 132u;
                if (lane == 0) { out[0] = m[sg]; out[1] = ll; }
                *(device float4 *)(out + 4u + lane * 4u) = acc;
            }
        }
        if (j + 1u < nq) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#define ATT_ROWS(N) template [[host_name("attn_rows_" #N)]] kernel void attn_rows<N>(device const float *, device const char *, device const char *, device const float *, device float *, device const float *, device float *, constant ATTB &, uint3, uint, uint, uint);
ATT_ROWS(1) ATT_ROWS(2) ATT_ROWS(4)

// Sparse batched GQA split-K attention: grid (8 KV heads, nch, L), 96 threads (1 SG per GQA head).
// Matches attn_split_sparse bit for bit for every query token tq (linear and tree speculative verify).
template <uint KV_FMT>
kernel void attn_split_b_sparse(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                                device const char *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                                device float *scratch [[buffer(4)]], device const float *proj [[buffer(5)]],
                                device float *o [[buffer(6)]], constant ATTB &p [[buffer(7)]],
                                device const uint *sel_blks [[buffer(8)]],
                                uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float4 k_buf[8][32];
    threadgroup float4 v_buf[8][32];
    uint hk = tgp.x, c = tgp.y, tq = tgp.z, h = hk * 3 + sg;
    const float scale = rsqrt(128.f);
    float4 qv = *(device const float4 *)(q + tq * 3072 + h * 128 + lane * 4) * scale;
    uint qdepth = p.is_tree ? p.depth[tq] : tq;
    uint qpos = p.pos + qdepth;
    uint qmask = p.is_tree ? p.mask[tq] : 0u;
    uint max_kpos = p.pos + p.L - 1;
    device const float *relh = rel + (tq * 24 + h) * 1024;
    uint n_sel = p.c0, max_sel = p.chunk;
    device const uint *sblks = sel_blks + ulong(tq * 8 + hk) * max_sel;
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint sb = 0; sb < 4; sb++) {
        uint idx = c * 4 + sb;
        if (idx >= n_sel) break;
        uint blk = sblks[idx];
        uint bk_lo = blk * 64, bk_hi = bk_lo + 64;
        bool interior = (bk_hi <= p.pos) && (p.pos + 1u - bk_hi >= 1024u);
        if (interior) {
            for (uint b = bk_lo; b < bk_hi; b += 8) {
                for (uint kk = sg; kk < 8; kk += 3) {
                    uint tk = b + kk;
                    k_buf[kk][lane] = kv_load<KV_FMT>(K, p.kv_stride, hk, tk, lane);
                    v_buf[kk][lane] = kv_load<KV_FMT>(V, p.kv_stride, hk, tk, lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sv[8]; float bm = -INFINITY;
                #pragma unroll
                for (uint kk = 0; kk < 8; kk++) {
                    float x = simd_sum(dot(qv, k_buf[kk][lane]));
                    sv[kk] = x; bm = max(bm, x);
                }
                float mn = max(m, bm), a = m == -INFINITY ? 0.f : exp2((m - mn) * LOG2E);
                acc *= a; l *= a; m = mn;
                #pragma unroll
                for (uint kk = 0; kk < 8; kk++) {
                    float w = exp2((sv[kk] - m) * LOG2E);
                    l += w;
                    acc += w * v_buf[kk][lane];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint b = bk_lo; b < bk_hi; b += 8) {
                if (b > max_kpos) break;
                for (uint kk = sg; kk < 8; kk += 3) {
                    uint tk = b + kk;
                    if (tk <= max_kpos) {
                        k_buf[kk][lane] = kv_load<KV_FMT>(K, p.kv_stride, hk, tk, lane);
                        v_buf[kk][lane] = kv_load<KV_FMT>(V, p.kv_stride, hk, tk, lane);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sv[8]; float bm = -INFINITY;
                for (uint kk = 0; kk < 8; kk++) {
                    uint tk = b + kk;
                    bool vis; uint d;
                    if (tk < p.pos) { vis = true; d = qpos - tk; }
                    else if (tk <= max_kpos) {
                        vis = tk <= qpos;
                        d = qpos - tk;
                    } else { vis = false; d = 0u; }
                    if (!vis) { sv[kk] = -INFINITY; continue; }
                    float4 kv = k_buf[kk][lane];
                    if (p.is_tree && tk >= p.pos)
                        kv = kv_load<KV_FMT>(K, p.kv_stride, hk, p.pos + tree_path_row(qmask, tk - p.pos), lane);
                    float x = simd_sum(dot(qv, kv));
                    if (d < 1024) x += relh[d];
                    sv[kk] = x; bm = max(bm, x);
                }
                float mn = max(m, bm), a = m == -INFINITY ? 0.f : exp2((m - mn) * LOG2E);
                if (bm > -INFINITY) { acc *= a; l *= a; m = mn; }
                for (uint kk = 0; kk < 8; kk++) {
                    uint tk = b + kk;
                    bool vis;
                    if (tk < p.pos) vis = true;
                    else if (tk <= max_kpos) vis = tk <= qpos;
                    else vis = false;
                    if (!vis) continue;
                    float w = exp2((sv[kk] - m) * LOG2E);
                    l += w;
                    float4 vv = v_buf[kk][lane];
                    if (p.is_tree && tk >= p.pos)
                        vv = kv_load<KV_FMT>(V, p.kv_stride, hk, p.pos + tree_path_row(qmask, tk - p.pos), lane);
                    acc += w * vv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    device float *out = scratch + ((tq * 24 + h) * p.nchunks + c) * 132;
    if (lane == 0) { out[0] = m; out[1] = l; }
    *(device float4 *)(out + 4 + lane * 4) = acc;
}
KV_INST(attn_split_b_sparse, device const float *, device const char *, device const char *, device const float *, device float *, device const float *, device float *, constant ATTB &, device const uint *, uint3, uint, uint)

kernel void attn_combine_b(device const float *scratch [[buffer(0)]], device const float *proj [[buffer(1)]],
                           device float *o [[buffer(2)]], constant ATTB &p [[buffer(3)]],
                           uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float sm[4], sl[4];
    threadgroup float4 sacc[4][32];
    uint h = tgp.x, tq = tgp.y;
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint c = (sg - p.c0) & 3u; c < p.nchunks; c += 4) {    // grouped by absolute chunk, whatever chunk a batch starts at
        device const float *pc = scratch + ((tq * 24 + h) * p.nchunks + c) * 132;
        float mc = pc[0], lc = pc[1];
        if (lc == 0.f) continue;   // empty chunk for an early query
        float mn = max(m, mc);
        float a = m == -INFINITY ? 0.f : exp2((m - mn) * LOG2E), b = exp2((mc - mn) * LOG2E);
        acc = acc * a + *(device const float4 *)(pc + 4 + lane * 4) * b;
        l = l * a + lc * b;
        m = mn;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    sacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *pj = proj + tq * 8664;
    float fm = pj[6528 + h], fl = 1.f;
    float4 facc = 0.f;
    for (uint k = 0; k < 4; k++) {
        float lc = sl[k];
        if (lc == 0.f) continue;
        float mc = sm[k], mn = max(fm, mc);
        float a = exp2((fm - mn) * LOG2E), b = exp2((mc - mn) * LOG2E);
        facc = facc * a + sacc[k][lane] * b;
        fl = fl * a + lc * b;
        fm = mn;
    }
    float4 gate = *(device const float4 *)(pj + 3456 + h * 128 + lane * 4);
    *(device float4 *)(o + tq * 3072 + h * 128 + lane * 4) = facc / fl / (1.f + exp(-gate));
}

// Routing for a batch, grouped by expert. One threadgroup, one simdgroup per token.
// Outputs: ids/wts [L][8]; per-expert assignment lists (t * 8 + k) in counts[128], lists[128][128];
// active experts in active[0..n) with n in active[128].
kernel void route_group_b(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                          device uint *ids [[buffer(2)]], device float *wts [[buffer(3)]],
                          device uint *counts [[buffer(4)]], device uint *lists [[buffer(5)]],
                          device uint *active [[buffer(6)]], constant uint &L_pk [[buffer(7)]],
                          uint t [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint L = L_pk & 0xFFFFu;
    uint K = moe_top_k(L_pk);
    threadgroup uint tids[MAXL * 8];
    threadgroup uint cnt[128];
    if (sg < L) {
        uint i[8]; float w[8];
        topK(logits + sg * 128, bias, lane, K, i, w);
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

// Grouped gate/up: grid (active slot, FF / 8). 2 superblocks/step (matches moe_gate_up_q4_K
// bit for bit), tiled over assignments in chunks of 4 to avoid register spilling.
kernel void moe_gate_up_b(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                          device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                          device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                          device const uint *active [[buffer(6)]], constant uint &xts [[buffer(7)]],
                          constant uint *slot_map [[buffer(8)]], device const float *lora_gu [[buffer(9)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    if (tgp.x >= active[128]) return;
    uint e = active[tgp.x], n = counts[e];
    uint j = (tgp.y * 4 + sg) * 2;
    if (j >= p.ff) return;
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[e] : e) * p.expert_stride;
    uint half_ = lane >> 4, g = (lane >> 2) & 3, l0 = (lane & 3) * 8;
    uint j1 = 2 * g, j2 = 2 * g + 1;
    uint nsb = p.cols / 256;
    if (n == 1) {
        uint asgn0 = lists[e * 128];
        device const float *xb0 = x + (asgn0 / 8) * xts;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint sb = half_; sb < nsb; sb += 2) {
            device const float *xb = xb0 + sb * 256;
            float4 xl0 = *(device const float4 *)(xb + j1 * 32 + l0), xl1 = *(device const float4 *)(xb + j1 * 32 + l0 + 4);
            float4 xh0 = *(device const float4 *)(xb + j2 * 32 + l0), xh1 = *(device const float4 *)(xb + j2 * 32 + l0 + 4);
            float slo = dot(xl0 + xl1, float4(1.f)), shi = dot(xh0 + xh1, float4(1.f));
            uint4 hds[4]; uint2 qss[4];
            #pragma unroll
            for (uint r = 0; r < 4; r++) {
                uint row = r < 2 ? j + r : p.ff + j + (r - 2);
                device const char *bk = We + ulong(row) * p.row_bytes + sb * 144;
                hds[r] = *(device const uint4 *)bk;
                qss[r] = *(device const uint2 *)(bk + 16 + g * 32 + l0);
            }
            #pragma unroll
            for (uint r = 0; r < 4; r++) {
                uint4 hd = hds[r];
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
                uchar4 a = as_type<uchar4>(qss[r].x), b = as_type<uchar4>(qss[r].y);
                float4 wl0 = float4(a & 0xF), wl1 = float4(b & 0xF), wh0 = float4(a >> 4), wh1 = float4(b >> 4);
                float d = float(dd.x), dm = float(dd.y);
                float lo = dot(wl0, xl0) + dot(wl1, xl1);
                float hi = dot(wh0, xh0) + dot(wh1, xh1);
                acc[r] += d * (sc1 * lo + sc2 * hi) - dm * (m1 * slo + m2 * shi);
            }
        }
        float a0 = simd_sum(acc[0]), a1 = simd_sum(acc[1]), u0 = simd_sum(acc[2]), u1 = simd_sum(acc[3]);
        if (lane < 2) {
            float gt = lane ? a1 : a0, up = lane ? u1 : u0;
            if (p.use_map & 2u) { gt += lora_gu[(asgn0 * 2u) * p.ff + j + lane]; up += lora_gu[(asgn0 * 2u + 1u) * p.ff + j + lane]; }
            act[asgn0 * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
        }
        return;
    }
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4], xoff[4];
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint a = lists[e * 128 + base + (i < m ? i : 0)];
            asgn[i] = a;
            xoff[i] = (a / 8) * xts;
        }
        float acc[4][4];
        #pragma unroll
        for (uint r = 0; r < 4; r++) {
            #pragma unroll
            for (uint i = 0; i < 4; i++) acc[r][i] = 0.f;
        }
        for (uint sb = half_; sb < nsb; sb += 2) {
            uint4 hds[4]; uint2 qss[4];
            #pragma unroll
            for (uint r = 0; r < 4; r++) {
                uint row = r < 2 ? j + r : p.ff + j + (r - 2);
                device const char *bk = We + ulong(row) * p.row_bytes + sb * 144;
                hds[r] = *(device const uint4 *)bk;
                qss[r] = *(device const uint2 *)(bk + 16 + g * 32 + l0);
            }
            #pragma unroll
            for (uint r = 0; r < 4; r++) {
                uint4 hd = hds[r];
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
                uchar4 a = as_type<uchar4>(qss[r].x), b = as_type<uchar4>(qss[r].y);
                float4 wl0 = float4(a & 0xF), wl1 = float4(b & 0xF), wh0 = float4(a >> 4), wh1 = float4(b >> 4);
                float d = float(dd.x), dm = float(dd.y);
                #pragma unroll
                for (uint i = 0; i < 4; i++) {
                    if (i < m) {
                        device const float *xb = x + xoff[i] + sb * 256;
                        float4 xl0 = *(device const float4 *)(xb + j1 * 32 + l0), xl1 = *(device const float4 *)(xb + j1 * 32 + l0 + 4);
                        float4 xh0 = *(device const float4 *)(xb + j2 * 32 + l0), xh1 = *(device const float4 *)(xb + j2 * 32 + l0 + 4);
                        float slo = dot(xl0 + xl1, float4(1.f)), shi = dot(xh0 + xh1, float4(1.f));
                        float lo = dot(wl0, xl0) + dot(wl1, xl1);
                        float hi = dot(wh0, xh0) + dot(wh1, xh1);
                        acc[r][i] += d * (sc1 * lo + sc2 * hi) - dm * (m1 * slo + m2 * shi);
                    }
                }
            }
        }
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (i >= m) break;
            float a0 = simd_sum(acc[0][i]), a1 = simd_sum(acc[1][i]), u0 = simd_sum(acc[2][i]), u1 = simd_sum(acc[3][i]);
            if (lane < 2) {
                float gt = lane ? a1 : a0, up = lane ? u1 : u0;
                if (p.use_map & 2u) { gt += lora_gu[(asgn[i] * 2u) * p.ff + j + lane]; up += lora_gu[(asgn[i] * 2u + 1u) * p.ff + j + lane]; }
                act[asgn[i] * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
            }
        }
    }
}

// Grouped down: grid (active slot, H / 8). 2 rows/SG, 4 lanes/block (matches moe_down_q5_0 bit for bit),
// tiled over assignments in chunks of 4.
kernel void moe_down_b(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                       device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                       device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                       device const uint *active [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    if (tgp.x >= active[128]) return;
    uint e = active[tgp.x], n = counts[e];
    uint row0 = (tgp.y * 4 + sg) * 2;
    if (row0 >= H) return;
    uint nb = p.ff / 32, part = lane & 3, sh = part * 4;
    device const char *We = W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride;
    device const block_q5_0 *bk0 = (device const block_q5_0 *)(We + ulong(row0) * p.row_bytes);
    device const block_q5_0 *bk1 = (device const block_q5_0 *)(We + ulong(row0 + 1) * p.row_bytes);
    if (n == 1) {
        uint asgn0 = lists[e * 128];
        device const float *ab0 = act + asgn0 * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = lane >> 2; ib < nb; ib += 8) {
            device const block_q5_0 *b0 = bk0 + ib, *b1 = bk1 + ib;
            half d0h = b0->d, d1h = b1->d;
            device const ushort *qh0p = (device const ushort *)b0->qh;
            device const ushort *qh1p = (device const ushort *)b1->qh;
            uint qh0 = uint(qh0p[0]) | (uint(qh0p[1]) << 16);
            uint qh1 = uint(qh1p[0]) | (uint(qh1p[1]) << 16);
            uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0->qs + sh));
            uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1->qs + sh));
            float d0 = float(d0h), d1 = float(d1h);
            float4 lo0 = float4(float((q0.x & 0xF) | (((qh0 >> (sh + 0)) & 1) << 4)), float((q0.y & 0xF) | (((qh0 >> (sh + 1)) & 1) << 4)),
                                float((q0.z & 0xF) | (((qh0 >> (sh + 2)) & 1) << 4)), float((q0.w & 0xF) | (((qh0 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi0 = float4(float((q0.x >> 4) | (((qh0 >> (sh + 16)) & 1) << 4)), float((q0.y >> 4) | (((qh0 >> (sh + 17)) & 1) << 4)),
                                float((q0.z >> 4) | (((qh0 >> (sh + 18)) & 1) << 4)), float((q0.w >> 4) | (((qh0 >> (sh + 19)) & 1) << 4))) - 16.f;
            float4 lo1 = float4(float((q1.x & 0xF) | (((qh1 >> (sh + 0)) & 1) << 4)), float((q1.y & 0xF) | (((qh1 >> (sh + 1)) & 1) << 4)),
                                float((q1.z & 0xF) | (((qh1 >> (sh + 2)) & 1) << 4)), float((q1.w & 0xF) | (((qh1 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi1 = float4(float((q1.x >> 4) | (((qh1 >> (sh + 16)) & 1) << 4)), float((q1.y >> 4) | (((qh1 >> (sh + 17)) & 1) << 4)),
                                float((q1.z >> 4) | (((qh1 >> (sh + 18)) & 1) << 4)), float((q1.w >> 4) | (((qh1 >> (sh + 19)) & 1) << 4))) - 16.f;
            device const float *xs = ab0 + ib * 32;
            float4 xl = *(device const float4 *)(xs + sh), xh = *(device const float4 *)(xs + 16 + sh);
            acc0 += d0 * (dot(lo0, xl) + dot(hi0, xh));
            acc1 += d1 * (dot(lo1, xl) + dot(hi1, xh));
        }
        float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
        if (lane < 2) z[asgn0 * H + row0 + lane] = lane == 0 ? v0 : v1;
        return;
    }
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4];
        #pragma unroll
        for (uint i = 0; i < 4; i++) asgn[i] = lists[e * 128 + base + (i < m ? i : 0)];
        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint ib = lane >> 2; ib < nb; ib += 8) {
            device const block_q5_0 *b0 = bk0 + ib, *b1 = bk1 + ib;
            half d0h = b0->d, d1h = b1->d;
            device const ushort *qh0p = (device const ushort *)b0->qh;
            device const ushort *qh1p = (device const ushort *)b1->qh;
            uint qh0 = uint(qh0p[0]) | (uint(qh0p[1]) << 16);
            uint qh1 = uint(qh1p[0]) | (uint(qh1p[1]) << 16);
            uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0->qs + sh));
            uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1->qs + sh));
            float d0 = float(d0h), d1 = float(d1h);
            float4 lo0 = float4(float((q0.x & 0xF) | (((qh0 >> (sh + 0)) & 1) << 4)), float((q0.y & 0xF) | (((qh0 >> (sh + 1)) & 1) << 4)),
                                float((q0.z & 0xF) | (((qh0 >> (sh + 2)) & 1) << 4)), float((q0.w & 0xF) | (((qh0 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi0 = float4(float((q0.x >> 4) | (((qh0 >> (sh + 16)) & 1) << 4)), float((q0.y >> 4) | (((qh0 >> (sh + 17)) & 1) << 4)),
                                float((q0.z >> 4) | (((qh0 >> (sh + 18)) & 1) << 4)), float((q0.w >> 4) | (((qh0 >> (sh + 19)) & 1) << 4))) - 16.f;
            float4 lo1 = float4(float((q1.x & 0xF) | (((qh1 >> (sh + 0)) & 1) << 4)), float((q1.y & 0xF) | (((qh1 >> (sh + 1)) & 1) << 4)),
                                float((q1.z & 0xF) | (((qh1 >> (sh + 2)) & 1) << 4)), float((q1.w & 0xF) | (((qh1 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi1 = float4(float((q1.x >> 4) | (((qh1 >> (sh + 16)) & 1) << 4)), float((q1.y >> 4) | (((qh1 >> (sh + 17)) & 1) << 4)),
                                float((q1.z >> 4) | (((qh1 >> (sh + 18)) & 1) << 4)), float((q1.w >> 4) | (((qh1 >> (sh + 19)) & 1) << 4))) - 16.f;
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                if (i < m) {
                    device const float *xs = act + asgn[i] * p.ff + ib * 32;
                    float4 xl = *(device const float4 *)(xs + sh), xh = *(device const float4 *)(xs + 16 + sh);
                    acc0[i] += d0 * (dot(lo0, xl) + dot(hi0, xh));
                    acc1[i] += d1 * (dot(lo1, xl) + dot(hi1, xh));
                }
            }
        }
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (i >= m) break;
            float v0 = simd_sum(acc0[i]), v1 = simd_sum(acc1[i]);
            if (lane < 2) z[asgn[i] * H + row0 + lane] = lane == 0 ? v0 : v1;
        }
    }
}

// Grouped gate/up (IQ2_XXS): matches moe_gate_up_iq2_xxs bit for bit.
kernel void moe_gate_up_iq2_xxs_b(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                  device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                  device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                  device const uint *active [[buffer(6)]], constant uint &xts [[buffer(7)]],
                                  constant uint *slot_map [[buffer(8)]], device const float *lora_gu [[buffer(9)]],
                                  uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (tgp.x >= active[128]) return;
    uint e = active[tgp.x], n = counts[e];
    uint j = (tgp.y * 4 + sg) * 2;
    if (j >= p.ff) return;
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[e] : e) * p.expert_stride;
    uint ib32 = lane >> 2, l = lane & 3;
    uint nsb = p.cols / 256;
    device const block_iq2_xxs *r0 = (device const block_iq2_xxs *)(We + ulong(j) * p.row_bytes);
    device const block_iq2_xxs *r1 = (device const block_iq2_xxs *)(We + ulong(j + 1) * p.row_bytes);
    device const block_iq2_xxs *r2 = (device const block_iq2_xxs *)(We + ulong(p.ff + j) * p.row_bytes);
    device const block_iq2_xxs *r3 = (device const block_iq2_xxs *)(We + ulong(p.ff + j + 1) * p.row_bytes);
    if (n == 1) {
        uint asgn0 = lists[e * 128];
        device const float *xb0 = x + (asgn0 / 8) * xts + lane * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint sb = 0; sb < nsb; sb++) {
            device const float4 *xv = (device const float4 *)(xb0 + sb * 256);
            float4 x0 = xv[0], x1 = xv[1];
            half ds[4]; ushort4 qraw[4];
            device const block_iq2_xxs *b0 = r0 + sb, *b1 = r1 + sb, *b2 = r2 + sb, *b3 = r3 + sb;
            ds[0] = b0->d; qraw[0] = ushort4(*(device const packed_ushort4 *)(b0->qs + ib32 * 4));
            ds[1] = b1->d; qraw[1] = ushort4(*(device const packed_ushort4 *)(b1->qs + ib32 * 4));
            ds[2] = b2->d; qraw[2] = ushort4(*(device const packed_ushort4 *)(b2->qs + ib32 * 4));
            ds[3] = b3->d; qraw[3] = ushort4(*(device const packed_ushort4 *)(b3->qs + ib32 * 4));
            #pragma unroll
            for (uint r = 0; r < 4; r++) {
                uint aux0 = uint(qraw[r].x) | (uint(qraw[r].y) << 16);
                uint aux1 = uint(qraw[r].z) | (uint(qraw[r].w) << 16);
                float db = float(ds[r]) * (0.5f + float(aux1 >> 28)) * 0.25f;
                float4 w0, w1;
                iq2_unpack8(aux0, aux1, l, w0, w1);
                acc[r] += db * (dot(w0, x0) + dot(w1, x1));
            }
        }
        float a0 = simd_sum(acc[0]), a1 = simd_sum(acc[1]), u0 = simd_sum(acc[2]), u1 = simd_sum(acc[3]);
        if (lane < 2) {
            float gt = lane ? a1 : a0, up = lane ? u1 : u0;
            if (p.use_map & 2u) { gt += lora_gu[(asgn0 * 2u) * p.ff + j + lane]; up += lora_gu[(asgn0 * 2u + 1u) * p.ff + j + lane]; }
            act[asgn0 * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
        }
        return;
    }
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4], xoff[4];
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint a = lists[e * 128 + base + (i < m ? i : 0)];
            asgn[i] = a;
            xoff[i] = (a / 8) * xts + lane * 8;
        }
        float acc[4][4];
        #pragma unroll
        for (uint r = 0; r < 4; r++) {
            #pragma unroll
            for (uint i = 0; i < 4; i++) acc[r][i] = 0.f;
        }
        for (uint sb = 0; sb < nsb; sb++) {
            half ds[4]; ushort4 qraw[4];
            device const block_iq2_xxs *b0 = r0 + sb, *b1 = r1 + sb, *b2 = r2 + sb, *b3 = r3 + sb;
            ds[0] = b0->d; qraw[0] = ushort4(*(device const packed_ushort4 *)(b0->qs + ib32 * 4));
            ds[1] = b1->d; qraw[1] = ushort4(*(device const packed_ushort4 *)(b1->qs + ib32 * 4));
            ds[2] = b2->d; qraw[2] = ushort4(*(device const packed_ushort4 *)(b2->qs + ib32 * 4));
            ds[3] = b3->d; qraw[3] = ushort4(*(device const packed_ushort4 *)(b3->qs + ib32 * 4));
            #pragma unroll
            for (uint r = 0; r < 4; r++) {
                uint aux0 = uint(qraw[r].x) | (uint(qraw[r].y) << 16);
                uint aux1 = uint(qraw[r].z) | (uint(qraw[r].w) << 16);
                float db = float(ds[r]) * (0.5f + float(aux1 >> 28)) * 0.25f;
                float4 w0, w1;
                iq2_unpack8(aux0, aux1, l, w0, w1);
                #pragma unroll
                for (uint i = 0; i < 4; i++) {
                    if (i < m) {
                        device const float4 *xv = (device const float4 *)(x + xoff[i] + sb * 256);
                        acc[r][i] += db * (dot(w0, xv[0]) + dot(w1, xv[1]));
                    }
                }
            }
        }
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (i >= m) break;
            float a0 = simd_sum(acc[0][i]), a1 = simd_sum(acc[1][i]), u0 = simd_sum(acc[2][i]), u1 = simd_sum(acc[3][i]);
            if (lane < 2) {
                float gt = lane ? a1 : a0, up = lane ? u1 : u0;
                if (p.use_map & 2u) { gt += lora_gu[(asgn[i] * 2u) * p.ff + j + lane]; up += lora_gu[(asgn[i] * 2u + 1u) * p.ff + j + lane]; }
                act[asgn[i] * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
            }
        }
    }
}

// Grouped down (Q2_0): matches moe_down_q2_0 bit for bit.
kernel void moe_down_q2_0_b(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                            device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                            device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                            device const uint *active [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                            uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (tgp.x >= active[128]) return;
    uint e = active[tgp.x], n = counts[e];
    uint row0 = (tgp.y * 4 + sg) * 2;
    if (row0 >= H) return;
    uint nb = p.ff / 64, half_ = lane >> 4, b = lane & 15;
    device const char *We = W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride;
    device const block_q2_0 *bk0 = (device const block_q2_0 *)(We + ulong(row0) * p.row_bytes);
    device const block_q2_0 *bk1 = (device const block_q2_0 *)(We + ulong(row0 + 1) * p.row_bytes);
    if (n == 1) {
        uint asgn0 = lists[e * 128];
        device const float *ab0 = act + asgn0 * p.ff + b * 4;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = half_; ib < nb; ib += 2) {
            device const block_q2_0 *b0 = bk0 + ib, *b1 = bk1 + ib;
            float d0 = float(b0->d), d1 = float(b1->d);
            uchar q0 = b0->qs[b], q1 = b1->qs[b];
            float4 xv = *(device const float4 *)(ab0 + ib * 64);
            acc0 += d0 * dot(q2_unpack4(q0), xv);
            acc1 += d1 * dot(q2_unpack4(q1), xv);
        }
        float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
        if (lane < 2) z[asgn0 * H + row0 + lane] = lane == 0 ? v0 : v1;
        return;
    }
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4];
        #pragma unroll
        for (uint i = 0; i < 4; i++) asgn[i] = lists[e * 128 + base + (i < m ? i : 0)];
        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint ib = half_; ib < nb; ib += 2) {
            device const block_q2_0 *b0 = bk0 + ib, *b1 = bk1 + ib;
            float d0 = float(b0->d), d1 = float(b1->d);
            float4 w0 = q2_unpack4(b0->qs[b]);
            float4 w1 = q2_unpack4(b1->qs[b]);
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                if (i < m) {
                    float4 xv = *(device const float4 *)(act + asgn[i] * p.ff + ib * 64 + b * 4);
                    acc0[i] += d0 * dot(w0, xv);
                    acc1[i] += d1 * dot(w1, xv);
                }
            }
        }
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (i >= m) break;
            float v0 = simd_sum(acc0[i]), v1 = simd_sum(acc1[i]);
            if (lane < 2) z[asgn[i] * H + row0 + lane] = lane == 0 ? v0 : v1;
        }
    }
}

// Grouped down (IQ4_NL): matches moe_down_iq4_nl bit for bit.
kernel void moe_down_iq4_nl_b(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                              device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                              device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                              device const uint *active [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                              uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (tgp.x >= active[128]) return;
    uint e = active[tgp.x], n = counts[e];
    uint row0 = (tgp.y * 4 + sg) * 2;
    if (row0 >= H) return;
    uint nb = p.ff / 32, part = lane & 3, sh = part * 4;
    device const char *We = W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride;
    device const block_iq4_nl *bk0 = (device const block_iq4_nl *)(We + ulong(row0) * p.row_bytes);
    device const block_iq4_nl *bk1 = (device const block_iq4_nl *)(We + ulong(row0 + 1) * p.row_bytes);
    if (n == 1) {
        uint asgn0 = lists[e * 128];
        device const float *ab0 = act + asgn0 * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = lane >> 2; ib < nb; ib += 8) {
            device const block_iq4_nl *b0 = bk0 + ib, *b1 = bk1 + ib;
            float d0 = float(b0->d), d1 = float(b1->d);
            uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0->qs + sh));
            uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1->qs + sh));
            float4 lo0 = float4(kvalues_iq4nl[q0.x & 0xF], kvalues_iq4nl[q0.y & 0xF], kvalues_iq4nl[q0.z & 0xF], kvalues_iq4nl[q0.w & 0xF]);
            float4 hi0 = float4(kvalues_iq4nl[q0.x >> 4],  kvalues_iq4nl[q0.y >> 4],  kvalues_iq4nl[q0.z >> 4],  kvalues_iq4nl[q0.w >> 4]);
            float4 lo1 = float4(kvalues_iq4nl[q1.x & 0xF], kvalues_iq4nl[q1.y & 0xF], kvalues_iq4nl[q1.z & 0xF], kvalues_iq4nl[q1.w & 0xF]);
            float4 hi1 = float4(kvalues_iq4nl[q1.x >> 4],  kvalues_iq4nl[q1.y >> 4],  kvalues_iq4nl[q1.z >> 4],  kvalues_iq4nl[q1.w >> 4]);
            device const float *xs = ab0 + ib * 32;
            float4 xl = *(device const float4 *)(xs + sh), xh = *(device const float4 *)(xs + 16 + sh);
            acc0 += d0 * (dot(lo0, xl) + dot(hi0, xh));
            acc1 += d1 * (dot(lo1, xl) + dot(hi1, xh));
        }
        float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
        if (lane < 2) z[asgn0 * H + row0 + lane] = lane == 0 ? v0 : v1;
        return;
    }
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4];
        #pragma unroll
        for (uint i = 0; i < 4; i++) asgn[i] = lists[e * 128 + base + (i < m ? i : 0)];
        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint ib = lane >> 2; ib < nb; ib += 8) {
            device const block_iq4_nl *b0 = bk0 + ib, *b1 = bk1 + ib;
            float d0 = float(b0->d), d1 = float(b1->d);
            uchar4 q0 = uchar4(*(device const packed_uchar4 *)(b0->qs + sh));
            uchar4 q1 = uchar4(*(device const packed_uchar4 *)(b1->qs + sh));
            float4 lo0 = float4(kvalues_iq4nl[q0.x & 0xF], kvalues_iq4nl[q0.y & 0xF], kvalues_iq4nl[q0.z & 0xF], kvalues_iq4nl[q0.w & 0xF]);
            float4 hi0 = float4(kvalues_iq4nl[q0.x >> 4],  kvalues_iq4nl[q0.y >> 4],  kvalues_iq4nl[q0.z >> 4],  kvalues_iq4nl[q0.w >> 4]);
            float4 lo1 = float4(kvalues_iq4nl[q1.x & 0xF], kvalues_iq4nl[q1.y & 0xF], kvalues_iq4nl[q1.z & 0xF], kvalues_iq4nl[q1.w & 0xF]);
            float4 hi1 = float4(kvalues_iq4nl[q1.x >> 4],  kvalues_iq4nl[q1.y >> 4],  kvalues_iq4nl[q1.z >> 4],  kvalues_iq4nl[q1.w >> 4]);
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                if (i < m) {
                    device const float *xs = act + asgn[i] * p.ff + ib * 32;
                    float4 xl = *(device const float4 *)(xs + sh), xh = *(device const float4 *)(xs + 16 + sh);
                    acc0[i] += d0 * (dot(lo0, xl) + dot(hi0, xh));
                    acc1[i] += d1 * (dot(lo1, xl) + dot(hi1, xh));
                }
            }
        }
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (i >= m) break;
            float v0 = simd_sum(acc0[i]), v1 = simd_sum(acc1[i]);
            if (lane < 2) z[asgn[i] * H + row0 + lane] = lane == 0 ? v0 : v1;
        }
    }
}

// Weighted expert sum, FFN post conv (sequential over tokens, history recorded), residual.
// Single-session post-conv + optional residual add (used by ink_decode_batch for per-session conv_buf).
struct CP1 { ulong conv_off; float scale; uint add_resid; uint pad; };
kernel void conv_post_1(device const float *a [[buffer(0)]], device float *state [[buffer(1)]],
                        device const float *resid [[buffer(2)]], device float *yout [[buffer(3)]],
                        device const char *Wall [[buffer(4)]], constant CP1 &p [[buffer(5)]],
                        uint c [[thread_position_in_grid]]) {
    if (c >= H) return;
    device const float *cw = (device const float *)(Wall + p.conv_off) + c * 4;
    float s0 = state[c], s1 = state[H + c], s2 = state[2 * H + c], v = a[c];
    float cv = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
    state[c] = s1; state[H + c] = s2; state[2 * H + c] = v;
    float out = (cv + v) * p.scale;
    yout[c] = p.add_resid ? resid[c] + out : out;
}

// Batched depthwise 4-tap causal post-conv + optional residual (linear or tree, records hist for rollback).
struct CPB { ulong conv_off; float scale; uint add_resid; uint L; uint is_tree; uint xts; uint pad; uint anc[16]; };
kernel void conv_post_b(device const float *a [[buffer(0)]], device float *state [[buffer(1)]],
                        device const float *resid [[buffer(2)]], device float *yout [[buffer(3)]],
                        device const char *Wall [[buffer(4)]], device float *hist [[buffer(5)]],
                        constant CPB &p [[buffer(6)]], uint c [[thread_position_in_grid]]) {
    if (c >= H) return;
    device const float *cw = (device const float *)(Wall + p.conv_off) + c * 4;
    float s0 = state[c], s1 = state[H + c], s2 = state[2 * H + c];
    hist[c] = s0; hist[H + c] = s1; hist[2 * H + c] = s2;
    for (uint t = 0; t < p.L; t++) {
        float v = a[t * p.xts + c];
        float cv;
        if (p.is_tree) {
            uint ap = p.anc[t];
            cv = cw[0] * hist[(ap & 0xFFu) * H + c] + cw[1] * hist[((ap >> 8) & 0xFFu) * H + c] +
                 cw[2] * hist[((ap >> 16) & 0xFFu) * H + c] + cw[3] * v;
        } else {
            cv = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
            s0 = s1; s1 = s2; s2 = v;
        }
        hist[(3 + t) * H + c] = v;
        float out = (cv + v) * p.scale;
        yout[t * H + c] = p.add_resid ? resid[t * H + c] + out : out;
    }
    if (!p.is_tree) { state[c] = s0; state[H + c] = s1; state[2 * H + c] = s2; }
}

struct MOEC { uint L; uint is_tree; uint anc[16]; };
kernel void moe_combine_b(device const float *z [[buffer(0)]], device const float *wts [[buffer(1)]],
                          device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                          device float *state [[buffer(4)]], device const float *resid [[buffer(5)]],
                          device const char *Wall [[buffer(6)]], device float *hist [[buffer(7)]],
                          constant MOEC &mc [[buffer(8)]], uint c [[thread_position_in_grid]]) {
    if (c >= H) return;
    device const float *cw = (device const float *)(Wall + p.conv_off) + c * 4;
    float s0 = state[c], s1 = state[H + c], s2 = state[2 * H + c];
    hist[c] = s0; hist[H + c] = s1; hist[2 * H + c] = s2;
    for (uint t = 0; t < mc.L; t++) {
        float m = 0.f;
        for (uint k = 0; k < 8; k++) { float wk = wts[t * 8 + k]; if (wk != 0.f) m += wk * z[(t * 8 + k) * H + c]; }
        float cv;
        if (mc.is_tree) {
            uint ap = mc.anc[t];
            float t0 = hist[(ap & 0xFFu) * H + c];
            float t1 = hist[((ap >> 8) & 0xFFu) * H + c];
            float t2 = hist[((ap >> 16) & 0xFFu) * H + c];
            cv = cw[0] * t0 + cw[1] * t1 + cw[2] * t2 + cw[3] * m;
        } else {
            cv = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * m;
            s0 = s1; s1 = s2; s2 = m;
        }
        hist[(3 + t) * H + c] = m;
        hout[t * H + c] = resid[t * H + c] + (cv + m) * p.conv_scale;
    }
    if (!mc.is_tree) { state[c] = s0; state[H + c] = s1; state[2 * H + c] = s2; }
}

// Single-token combine + post-conv for opt-in route tail-skip decode path (no hist write).
kernel void moe_combine_1(device const float *z [[buffer(0)]], device const float *wts [[buffer(1)]],
                          device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                          device float *state [[buffer(4)]], device const float *resid [[buffer(5)]],
                          device const char *Wall [[buffer(6)]], uint c [[thread_position_in_grid]]) {
    if (c >= H) return;
    float m = 0.f;
    for (uint k = 0; k < 8; k++) { float wk = wts[k]; if (wk != 0.f) m += wk * z[k * H + c]; }
    device const float *cw = (device const float *)(Wall + p.conv_off) + c * 4;
    float s0 = state[c], s1 = state[H + c], s2 = state[2 * H + c];
    float cv = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * m;
    state[c] = s1; state[H + c] = s2; state[2 * H + c] = m;
    hout[c] = resid[c] + (cv + m) * p.conv_scale;
}

// Cold-aware route tail skip (opt-in via INK_TAIL_SKIP): prunes low-weight (and optionally cold-only)
// tail experts and caps cold misses per visit before spec_check_cache_b / MoE execution.
struct TailSkipP {
    uint L;
    uint layer;
    uint min_rank;    // 0-based first rank eligible to skip (always >= 1)
    uint cold_only;   // 1 = only skip experts missing from gpu_slot_of
    uint renorm;      // 1 = renormalize surviving weights per token to sum to 8.0
    uint max_miss;    // 0 = no cap, else keep at most max_miss cold experts in this visit
    float thr8;       // thr * 8.0f
    float hit_bias;   // optional routing logit bonus for resident experts
    uint adaptive;
};

kernel void route_group_b_ts(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                             device const int *gpu_slot_of [[buffer(2)]],
                             device uint *ids [[buffer(3)]], device float *wts [[buffer(4)]],
                             device uint *counts [[buffer(5)]], device uint *lists [[buffer(6)]],
                             device uint *active [[buffer(7)]], constant TailSkipP &p [[buffer(8)]],
                             uint t [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tids[MAXL * 8];
    threadgroup float twts[MAXL * 8];
    threadgroup uint cnt[128];
    uint L = p.L & 0xFFFFu;
    uint K = moe_top_k(p.L);
    device const int *sm = gpu_slot_of + p.layer * 128u;
    if (sg < L) {
        float sc[4], key[4];
        for (uint j = 0; j < 4; j++) {
            uint e = lane + 32u * j;
            sc[j] = sigm(logits[sg * 128u + e]);
            float hb = (p.hit_bias > 0.f && sm[e] >= 0) ? p.hit_bias : 0.f;
            key[j] = sc[j] + bias[e] + hb;
        }
        uint li[8]; float lw[8];
        float total = 0.f;
        for (uint k = 0; k < K; k++) {
            float best = -INFINITY; uint bj = 0;
            for (uint j = 0; j < 4; j++) if (key[j] > best) { best = key[j]; bj = j; }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + 32u * bj) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float s = simd_sum((lane == win % 32u) ? sc[win / 32u] : 0.f);
            if (lane == win % 32u) key[win / 32u] = -INFINITY;
            li[k] = win; lw[k] = s; total += s;
        }
        float norm = 8.f / (total + 1e-20f);
        for (uint k = 0; k < K; k++) lw[k] *= norm;
        for (uint k = K; k < 8u; k++) { li[k] = 0xFFFFFFFFu; lw[k] = 0.f; }
        if (lane < 8u) {
            uint e = li[lane];
            float w = lw[lane];
            if (!p.adaptive && lane < K && lane >= p.min_rank && w <= p.thr8 && (!p.cold_only || sm[e] < 0)) {
                e = 0xFFFFFFFFu;
                w = 0.f;
            }
            tids[sg * 8u + lane] = e;
            twts[sg * 8u + lane] = w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One writer updates the session controller in row order. All rows in
    // a verification batch see the same pre-dispatch resident set.
    if (p.adaptive && K == 8u && t == 0u) {
        int debt = as_type<int>(active[129]);
        uint cold8 = 0, skipped = 0;
        for (uint row = 0; row < L; ++row) {
            uint offset = row * 8u;
            int target = sm[tids[offset + 7u]] < 0 ? 1 : 0;
            float cutoff = 0.64f + 0.06f * float(debt);
            int drops = 0;
            for (uint j = 6u; j < 8u; ++j) {
                uint i = offset + j;
                if (sm[tids[i]] < 0 && twts[i] + (j == 6u ? 0.12f : 0.f) < cutoff) {
                    tids[i] = 0xFFFFFFFFu;
                    twts[i] = 0.f;
                    ++drops;
                }
            }
            debt = clamp(debt + target - drops, -10, 10);
            cold8 += uint(target);
            skipped += uint(drops);
        }
        active[129] = as_type<uint>(debt);
        active[130] += L;
        active[131] += cold8;
        active[132] += skipped;
    }
    if (p.max_miss > 0u && t == 0u) {
        float cscore[128];
        bool is_cold[128];
        bool prot[128];
        for (uint e = 0; e < 128u; e++) { cscore[e] = 0.f; is_cold[e] = false; prot[e] = false; }
        for (uint tok = 0; tok < L; tok++) {
            uint surv = 0u, first_e = 0xFFFFFFFFu;
            for (uint k = 0; k < 8u; k++) {
                uint e = tids[tok * 8u + k];
                if (e < 128u) {
                    if (surv == 0u) first_e = e;
                    surv++;
                    if (sm[e] < 0) {
                        is_cold[e] = true;
                        cscore[e] += twts[tok * 8u + k];
                    }
                }
            }
            if (surv == 1u && first_e < 128u) prot[first_e] = true;
        }
        uint ncold = 0u;
        for (uint e = 0; e < 128u; e++) if (is_cold[e]) ncold++;
        while (ncold > p.max_miss) {
            float min_s = INFINITY;
            uint drop_e = 0xFFFFFFFFu;
            for (uint e = 0; e < 128u; e++) {
                if (is_cold[e] && !prot[e] && cscore[e] < min_s) { min_s = cscore[e]; drop_e = e; }
            }
            if (drop_e == 0xFFFFFFFFu) break;
            is_cold[drop_e] = false;
            ncold--;
            for (uint tok = 0; tok < L; tok++) {
                uint surv = 0u, last_e = 0xFFFFFFFFu;
                for (uint k = 0; k < 8u; k++) {
                    if (tids[tok * 8u + k] == drop_e) {
                        tids[tok * 8u + k] = 0xFFFFFFFFu;
                        twts[tok * 8u + k] = 0.f;
                    } else if (tids[tok * 8u + k] < 128u) {
                        surv++;
                        last_e = tids[tok * 8u + k];
                    }
                }
                if (surv == 1u && last_e < 128u) prot[last_e] = true;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < L) {
        float sum = 0.f;
        for (uint k = 0; k < 8u; k++) sum += twts[t * 8u + k];
        float scale = (p.renorm && sum > 1e-12f) ? (8.f / sum) : 1.f;
        for (uint k = 0; k < 8u; k++) {
            ids[t * 8u + k] = tids[t * 8u + k];
            wts[t * 8u + k] = twts[t * 8u + k] * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128u) {
        uint n = 0;
        for (uint a = 0; a < L * 8u; a++) if (tids[a] == t) lists[t * 128u + n++] = a;
        counts[t] = n;
        cnt[t] = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        uint n = 0;
        for (uint e = 0; e < 128u; e++) if (cnt[e]) active[n++] = e;
        active[128] = n;
    }
}

// ================================================================ Repacked INKX0002 kernels
// Kernel-order, 16-byte-aligned, gate/up-interleaved layouts eliminating misaligned loads and
// multi-stream row striding. Bitwise identical between decode and batched verify.

struct q8_step4   { half d[4][8]; uint2 q[4][32]; };               // 1088 B (4 rows x 256 cols, 0% overhead, 100% lane-contiguous)
struct q6_step4   { half d[4][8]; uint qlo[4][32]; ushort qhi[4][32]; }; // 832 B (4 rows x 256 cols, 6.5 bpw, 1.31x smaller)
struct q4_step4   { half d[4][8]; half m[4][8]; uint q[4][32]; };  // 640 B (4 rows x 256 cols, 5.0 bpw Q4_1, 1.70x smaller)
struct q3_step4   { half d[4][8]; half m[4][8]; ushort ql[4][32]; uchar qh[4][32]; }; // 512 B (4 rows x 256 cols, 4.0 bpw Q3_1)
struct iq2_unit4  { half d[9][4]; uint pad[2]; uint2 q[9][4][8]; }; // 2384 B (4 rows [g0,g1,u0,u1] x 2304, 64B-contiguous per row)
struct q2_unit2   { half d[9][4]; uint pad[2]; uint q[9][16]; };   // 656 B (2 rows x 1152 = 9 block pairs)
struct iq4nl_unit2 { half d[36][2]; uint q[36][4][2]; };           // 1296 B (2 rows x 1152)
struct q4k_sb4    { uint4 hd[4]; uint2 qs[4][16]; };               // 576 B (4 rows x 256 cols, 128B-contiguous per row)
struct q5_unit2   { half d[36][2]; uint qh[36][2]; uint q[36][4][2]; }; // 1584 B (2 rows x 1152)
struct tq15_gu_unit4 { half d[18][4]; ushort b[18][48]; };             // 1872 B (4 rows [g0,g1,u0,u1] x 2304, 1.625 bpw)
struct tq15_dn_unit4 { half d[9][4]; uint pad[2]; ushort b[9][48]; };   // 944 B  (4 rows x 1152, 1.625 bpw)

// Repacked segmented dense Q8_0 decode (4 rows/SG, 100% lane-contiguous q8_step4).
kernel void mvs_q8_rp(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                      device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                      device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                      device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                      constant MVS &p [[buffer(8)]], device const char *Wall [[buffer(9)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tg * 4 + sg) * 4;
    if (r0 >= p.total_rows) return;
    uint k = 0;
    while (k + 1 < p.nseg && r0 >= p.seg[k].row0 + p.seg[k].rows) k++;
    SEG s = p.seg[k];
    uint local0 = r0 - s.row0;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint nst = p.cols / 256;
    uint bl = lane >> 2;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    device const q8_step4 *tbase = (device const q8_step4 *)(Rp + s.w_off) + ulong(local0 >> 2) * nst;
    for (uint st = 0; st < nst; st++) {
        device const float4 *xv = (device const float4 *)(xs + st * 256 + lane * 8);
        float4 xa = xv[0], xb = xv[1];
        device const q8_step4 *tl = tbase + st;
        half d0 = tl->d[0][bl], d1 = tl->d[1][bl], d2 = tl->d[2][bl], d3 = tl->d[3][bl];
        uint2 q0 = tl->q[0][lane], q1 = tl->q[1][lane], q2 = tl->q[2][lane], q3 = tl->q[3][lane];
        acc0 += float(d0) * (dot(float4(as_type<char4>(q0.x)), xa) + dot(float4(as_type<char4>(q0.y)), xb));
        acc1 += float(d1) * (dot(float4(as_type<char4>(q1.x)), xa) + dot(float4(as_type<char4>(q1.y)), xb));
        acc2 += float(d2) * (dot(float4(as_type<char4>(q2.x)), xa) + dot(float4(as_type<char4>(q2.y)), xb));
        acc3 += float(d3) * (dot(float4(as_type<char4>(q3.x)), xa) + dot(float4(as_type<char4>(q3.y)), xb));
    }
    float vals[4] = {simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3)};
    if (lane != 0) return;
    for (uint r = 0; r < 4; r++) {
        uint row = local0 + r;
        float v = vals[r];
        if (p.ep == 0) {
            y[s.out_off + row] = v;
        } else {
            device const float *cw = (device const float *)(Wall + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
            state[row] = s1; state[H + row] = s2; state[2 * H + row] = v;
            float a = (c + v) * p.ep_scale;
            yout[row] = p.ep == 2 ? resid[row] + a : a;
        }
    }
}

// Repacked segmented dense Q8_0 batched (L <= MAXT, R = 4 for L <= 4, R = 2 for L <= 16).
template <uint MAXT, uint R>
kernel void mvs_b_rp_t(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                       device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                       device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                       device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                       constant MVSB &p [[buffer(8)]], device float *hist [[buffer(9)]],
                       device const char *Wall [[buffer(10)]],
                       uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint row_tg = tg * (4 * R);
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0 + sg * R;
    if (local0 >= s.rows) return;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint xts = p.xts[s.in], L = p.L, nst = p.cols / 256;
    uint bl = lane >> 2, rbase = local0 & 3;
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) acc[r][t] = 0.f;
    }
    device const q8_step4 *tbase = (device const q8_step4 *)(Rp + s.w_off) + ulong(local0 >> 2) * nst;
    for (uint st = 0; st < nst; st++) {
        device const q8_step4 *tl = tbase + st;
        float wd[R]; float4 wa[R], wb[R];
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            uint rr = (R == 4) ? r : (rbase + r);
            wd[r] = float(tl->d[rr][bl]);
            uint2 qq = tl->q[rr][lane];
            wa[r] = float4(as_type<char4>(qq.x)); wb[r] = float4(as_type<char4>(qq.y));
        }
        uint xoff = st * 256 + lane * 8;
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) {
            if (t >= L) break;
            device const float4 *xv = (device const float4 *)(xs + t * xts + xoff);
            float4 xa = xv[0], xb = xv[1];
            #pragma unroll
            for (uint r = 0; r < R; r++) acc[r][t] += wd[r] * (dot(wa[r], xa) + dot(wb[r], xb));
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) {
            if (t >= L) break;
            acc[r][t] = simd_sum(acc[r][t]);
        }
    }
    if (lane != 0) return;
    for (uint r = 0; r < R; r++) {
        uint row = local0 + r;
        if (p.ep == 0) {
            for (uint t = 0; t < L; t++) y[t * p.yts + s.out_off + row] = acc[r][t];
        } else {
            device const float *cw = (device const float *)(Wall + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            hist[row] = s0; hist[H + row] = s1; hist[2 * H + row] = s2;
            for (uint t = 0; t < L; t++) {
                float v = acc[r][t];
                float c;
                if (p.is_tree) {
                    uint ap = p.anc[t];
                    float t0 = hist[(ap & 0xFFu) * H + row];
                    float t1 = hist[((ap >> 8) & 0xFFu) * H + row];
                    float t2 = hist[((ap >> 16) & 0xFFu) * H + row];
                    c = cw[0] * t0 + cw[1] * t1 + cw[2] * t2 + cw[3] * v;
                } else {
                    c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
                    s0 = s1; s1 = s2; s2 = v;
                }
                hist[(3 + t) * H + row] = v;
                float a = (c + v) * p.ep_scale;
                yout[t * H + row] = p.ep == 2 ? resid[t * H + row] + a : a;
            }
            if (!p.is_tree) { state[row] = s0; state[H + row] = s1; state[2 * H + row] = s2; }
        }
    }
}
template [[host_name("mvs_b_rp_4")]] kernel void mvs_b_rp_t<4, 4>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);
template [[host_name("mvs_b_rp_8")]] kernel void mvs_b_rp_t<8, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);
template [[host_name("mvs_b_rp_16")]] kernel void mvs_b_rp_t<16, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);

// Repacked segmented dense Q6 (6-bit symmetric, 832 B / 4x256 tile) decode & batched.
inline void q6_unpack8(uint ql, uint qh, thread float4 &wa, thread float4 &wb) {
    wa = float4(int4((ql & 0xFu) | ((qh & 3u) << 4), ((ql >> 4) & 0xFu) | (((qh >> 2) & 3u) << 4),
                     ((ql >> 8) & 0xFu) | (((qh >> 4) & 3u) << 4), ((ql >> 12) & 0xFu) | (((qh >> 6) & 3u) << 4)) - 32);
    wb = float4(int4(((ql >> 16) & 0xFu) | (((qh >> 8) & 3u) << 4), ((ql >> 20) & 0xFu) | (((qh >> 10) & 3u) << 4),
                     ((ql >> 24) & 0xFu) | (((qh >> 12) & 3u) << 4), (ql >> 28) | ((qh >> 14) << 4)) - 32);
}
kernel void mvs_q6_rp(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                      device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                      device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                      device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                      constant MVS &p [[buffer(8)]], device const char *Wall [[buffer(9)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tg * 4 + sg) * 4;
    if (r0 >= p.total_rows) return;
    uint k = 0;
    while (k + 1 < p.nseg && r0 >= p.seg[k].row0 + p.seg[k].rows) k++;
    SEG s = p.seg[k];
    uint local0 = r0 - s.row0;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint nst = p.cols / 256, bl = lane >> 2;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    device const q6_step4 *tbase = (device const q6_step4 *)(Rp + s.w_off) + ulong(local0 >> 2) * nst;
    for (uint st = 0; st < nst; st++) {
        device const float4 *xv = (device const float4 *)(xs + st * 256 + lane * 8);
        float4 xa = xv[0], xb = xv[1];
        device const q6_step4 *tl = tbase + st;
        half d0 = tl->d[0][bl], d1 = tl->d[1][bl], d2 = tl->d[2][bl], d3 = tl->d[3][bl];
        uint l0 = tl->qlo[0][lane], l1 = tl->qlo[1][lane], l2 = tl->qlo[2][lane], l3 = tl->qlo[3][lane];
        uint h0 = tl->qhi[0][lane], h1 = tl->qhi[1][lane], h2 = tl->qhi[2][lane], h3 = tl->qhi[3][lane];
        float4 wa, wb;
        q6_unpack8(l0, h0, wa, wb); acc0 += float(d0) * (dot(wa, xa) + dot(wb, xb));
        q6_unpack8(l1, h1, wa, wb); acc1 += float(d1) * (dot(wa, xa) + dot(wb, xb));
        q6_unpack8(l2, h2, wa, wb); acc2 += float(d2) * (dot(wa, xa) + dot(wb, xb));
        q6_unpack8(l3, h3, wa, wb); acc3 += float(d3) * (dot(wa, xa) + dot(wb, xb));
    }
    float vals[4] = {simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3)};
    if (lane != 0) return;
    for (uint r = 0; r < 4; r++) {
        uint row = local0 + r;
        float v = vals[r];
        if (p.ep == 0) {
            y[s.out_off + row] = v;
        } else {
            device const float *cw = (device const float *)(Wall + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
            state[row] = s1; state[H + row] = s2; state[2 * H + row] = v;
            float a = (c + v) * p.ep_scale;
            yout[row] = p.ep == 2 ? resid[row] + a : a;
        }
    }
}

template <uint MAXT, uint R>
kernel void mvs_b_q6_rp_t(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                          device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                          device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                          device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                          constant MVSB &p [[buffer(8)]], device float *hist [[buffer(9)]],
                          device const char *Wall [[buffer(10)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row_tg = tg * (4 * R);
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0 + sg * R;
    if (local0 >= s.rows) return;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint xts = p.xts[s.in], L = p.L, nst = p.cols / 256;
    uint bl = lane >> 2, rbase = local0 & 3;
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) acc[r][t] = 0.f;
    }
    device const q6_step4 *tbase = (device const q6_step4 *)(Rp + s.w_off) + ulong(local0 >> 2) * nst;
    for (uint st = 0; st < nst; st++) {
        device const q6_step4 *tl = tbase + st;
        float wd[R]; float4 wa[R], wb[R];
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            uint rr = (R == 4) ? r : (rbase + r);
            wd[r] = float(tl->d[rr][bl]);
            q6_unpack8(tl->qlo[rr][lane], tl->qhi[rr][lane], wa[r], wb[r]);
        }
        uint xoff = st * 256 + lane * 8;
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) {
            if (t >= L) break;
            device const float4 *xv = (device const float4 *)(xs + t * xts + xoff);
            float4 xa = xv[0], xb = xv[1];
            #pragma unroll
            for (uint r = 0; r < R; r++) acc[r][t] += wd[r] * (dot(wa[r], xa) + dot(wb[r], xb));
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) {
            if (t >= L) break;
            acc[r][t] = simd_sum(acc[r][t]);
        }
    }
    if (lane != 0) return;
    for (uint r = 0; r < R; r++) {
        uint row = local0 + r;
        if (p.ep == 0) {
            for (uint t = 0; t < L; t++) y[t * p.yts + s.out_off + row] = acc[r][t];
        } else {
            device const float *cw = (device const float *)(Wall + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            hist[row] = s0; hist[H + row] = s1; hist[2 * H + row] = s2;
            for (uint t = 0; t < L; t++) {
                float v = acc[r][t];
                float c;
                if (p.is_tree) {
                    uint ap = p.anc[t];
                    c = cw[0] * hist[(ap & 0xFFu) * H + row] + cw[1] * hist[((ap >> 8) & 0xFFu) * H + row] +
                        cw[2] * hist[((ap >> 16) & 0xFFu) * H + row] + cw[3] * v;
                } else {
                    c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
                    s0 = s1; s1 = s2; s2 = v;
                }
                hist[(3 + t) * H + row] = v;
                float a = (c + v) * p.ep_scale;
                yout[t * H + row] = p.ep == 2 ? resid[t * H + row] + a : a;
            }
            if (!p.is_tree) { state[row] = s0; state[H + row] = s1; state[2 * H + row] = s2; }
        }
    }
}
template [[host_name("mvs_b_q6_rp_4")]] kernel void mvs_b_q6_rp_t<4, 4>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);
template [[host_name("mvs_b_q6_rp_8")]] kernel void mvs_b_q6_rp_t<8, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);
template [[host_name("mvs_b_q6_rp_16")]] kernel void mvs_b_q6_rp_t<16, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);

// Repacked segmented dense Q4_1 (asymmetric 4-bit, 640 B / 4x256 tile, 1.70x smaller than Q8_0).
// Uses IEEE-754 0x6400 bit-trick + native FP16 dot (2x ALU rate on Apple9/A18 Pro), FP32 scale & accumulate.
inline float q4_dot8_h(uint q, float d, float mn, half4 hxa, half4 hxb, float sx) {
    const half4 bias = half4(1024.h);
    ulong ua = ((ulong(q & 0xFu) | (ulong((q >> 4) & 0xFu) << 16) |
                 (ulong((q >> 8) & 0xFu) << 32) | (ulong((q >> 12) & 0xFu) << 48)) | 0x6400640064006400ULL);
    ulong ub = ((ulong((q >> 16) & 0xFu) | (ulong((q >> 20) & 0xFu) << 16) |
                 (ulong((q >> 24) & 0xFu) << 32) | (ulong(q >> 28) << 48)) | 0x6400640064006400ULL);
    half4 wa = as_type<half4>(ua) - bias;
    half4 wb = as_type<half4>(ub) - bias;
    return d * (float(dot(wa, hxa)) + float(dot(wb, hxb))) + mn * sx;
}
kernel void mvs_q4_rp(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                      device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                      device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                      device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                      constant MVS &p [[buffer(8)]], device const char *Wall [[buffer(9)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tg * 4 + sg) * 4;
    if (r0 >= p.total_rows) return;
    uint k = 0;
    while (k + 1 < p.nseg && r0 >= p.seg[k].row0 + p.seg[k].rows) k++;
    SEG s = p.seg[k];
    uint local0 = r0 - s.row0;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint nst = p.cols / 256, bl = lane >> 2;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    device const q4_step4 *tbase = (device const q4_step4 *)(Rp + s.w_off) + ulong(local0 >> 2) * nst;
    for (uint st = 0; st < nst; st++) {
        device const float4 *xv = (device const float4 *)(xs + st * 256 + lane * 8);
        float4 xa = xv[0], xb = xv[1];
        float sx = dot(xa + xb, float4(1.f));
        half4 hxa = half4(xa), hxb = half4(xb);
        device const q4_step4 *tl = tbase + st;
        half d0 = tl->d[0][bl], d1 = tl->d[1][bl], d2 = tl->d[2][bl], d3 = tl->d[3][bl];
        half m0 = tl->m[0][bl], m1 = tl->m[1][bl], m2 = tl->m[2][bl], m3 = tl->m[3][bl];
        uint q0 = tl->q[0][lane], q1 = tl->q[1][lane], q2 = tl->q[2][lane], q3 = tl->q[3][lane];
        acc0 += q4_dot8_h(q0, float(d0), float(m0), hxa, hxb, sx);
        acc1 += q4_dot8_h(q1, float(d1), float(m1), hxa, hxb, sx);
        acc2 += q4_dot8_h(q2, float(d2), float(m2), hxa, hxb, sx);
        acc3 += q4_dot8_h(q3, float(d3), float(m3), hxa, hxb, sx);
    }
    float vals[4] = {simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3)};
    if (lane != 0) return;
    for (uint r = 0; r < 4; r++) {
        uint row = local0 + r;
        float v = vals[r];
        if (p.ep == 0) {
            y[s.out_off + row] = v;
        } else {
            device const float *cw = (device const float *)(Wall + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
            state[row] = s1; state[H + row] = s2; state[2 * H + row] = v;
            float a = (c + v) * p.ep_scale;
            yout[row] = p.ep == 2 ? resid[row] + a : a;
        }
    }
}

template <uint MAXT, uint R>
kernel void mvs_b_q4_rp_t(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                          device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                          device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                          device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                          constant MVSB &p [[buffer(8)]], device float *hist [[buffer(9)]],
                          device const char *Wall [[buffer(10)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row_tg = tg * (4 * R);
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0 + sg * R;
    if (local0 >= s.rows) return;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint xts = p.xts[s.in], L = p.L, nst = p.cols / 256;
    uint bl = lane >> 2, rbase = local0 & 3;
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) acc[r][t] = 0.f;
    }
    device const q4_step4 *tbase = (device const q4_step4 *)(Rp + s.w_off) + ulong(local0 >> 2) * nst;
    for (uint st = 0; st < nst; st++) {
        device const q4_step4 *tl = tbase + st;
        float wd[R], wm[R]; half4 wa[R], wb[R];   // half products, as q4_dot8_h: a guess is checked with the same numbers as a single token
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            uint rr = (R == 4) ? r : (rbase + r);
            wd[r] = float(tl->d[rr][bl]); wm[r] = float(tl->m[rr][bl]);
            uint q = tl->q[rr][lane];
            wa[r] = half4(q & 0xFu, (q >> 4) & 0xFu, (q >> 8) & 0xFu, (q >> 12) & 0xFu);
            wb[r] = half4((q >> 16) & 0xFu, (q >> 20) & 0xFu, (q >> 24) & 0xFu, q >> 28);
        }
        uint xoff = st * 256 + lane * 8;
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) {
            if (t >= L) break;
            device const float4 *xv = (device const float4 *)(xs + t * xts + xoff);
            float4 xa = xv[0], xb = xv[1];
            float sx = dot(xa + xb, float4(1.f));
            half4 hxa = half4(xa), hxb = half4(xb);
            #pragma unroll
            for (uint r = 0; r < R; r++) acc[r][t] += wd[r] * (float(dot(wa[r], hxa)) + float(dot(wb[r], hxb))) + wm[r] * sx;
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) {
            if (t >= L) break;
            acc[r][t] = simd_sum(acc[r][t]);
        }
    }
    if (lane != 0) return;
    for (uint r = 0; r < R; r++) {
        uint row = local0 + r;
        if (p.ep == 0) {
            for (uint t = 0; t < L; t++) y[t * p.yts + s.out_off + row] = acc[r][t];
        } else {
            device const float *cw = (device const float *)(Wall + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            hist[row] = s0; hist[H + row] = s1; hist[2 * H + row] = s2;
            for (uint t = 0; t < L; t++) {
                float v = acc[r][t];
                float c;
                if (p.is_tree) {
                    uint ap = p.anc[t];
                    c = cw[0] * hist[(ap & 0xFFu) * H + row] + cw[1] * hist[((ap >> 8) & 0xFFu) * H + row] +
                        cw[2] * hist[((ap >> 16) & 0xFFu) * H + row] + cw[3] * v;
                } else {
                    c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
                    s0 = s1; s1 = s2; s2 = v;
                }
                hist[(3 + t) * H + row] = v;
                float a = (c + v) * p.ep_scale;
                yout[t * H + row] = p.ep == 2 ? resid[t * H + row] + a : a;
            }
            if (!p.is_tree) { state[row] = s0; state[H + row] = s1; state[2 * H + row] = s2; }
        }
    }
}
template [[host_name("mvs_b_q4_rp_4")]] kernel void mvs_b_q4_rp_t<4, 4>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);
template [[host_name("mvs_b_q4_rp_8")]] kernel void mvs_b_q4_rp_t<8, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);
template [[host_name("mvs_b_q4_rp_16")]] kernel void mvs_b_q4_rp_t<16, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);

// Repacked segmented dense Q3_1 (asymmetric 3-bit group-32, 512 B / 4x256 tile, 4.0 bpw, 2.125x smaller than Q8_0).
inline void q3_unpack8(uint lo, uint hi, thread float4 &wa, thread float4 &wb) {
    wa = float4(float((lo & 3u) | ((hi & 1u) << 2)),
                float(((lo >> 2) & 3u) | (((hi >> 1) & 1u) << 2)),
                float(((lo >> 4) & 3u) | (((hi >> 2) & 1u) << 2)),
                float(((lo >> 6) & 3u) | (((hi >> 3) & 1u) << 2)));
    wb = float4(float(((lo >> 8) & 3u) | (((hi >> 4) & 1u) << 2)),
                float(((lo >> 10) & 3u) | (((hi >> 5) & 1u) << 2)),
                float(((lo >> 12) & 3u) | (((hi >> 6) & 1u) << 2)),
                float(((lo >> 14) & 3u) | (((hi >> 7) & 1u) << 2)));
}
inline void q3_unpack8_h(uint lo, uint hi, thread half4 &wa, thread half4 &wb) {
    const half2 bias = half2(1024.h);
    uint u0 = ((lo & 3u) | ((hi & 1u) << 2)) | (((lo & 0xCu) << 14) | ((hi & 2u) << 17));
    uint u1 = (((lo >> 4) & 3u) | (hi & 4u)) | ((((lo >> 4) & 0xCu) << 14) | ((hi & 8u) << 15));
    uint u2 = (((lo >> 8) & 3u) | ((hi >> 2) & 4u)) | ((((lo >> 8) & 0xCu) << 14) | ((hi & 32u) << 13));
    uint u3 = (((lo >> 12) & 3u) | ((hi >> 4) & 4u)) | ((((lo >> 12) & 0xCu) << 14) | ((hi & 128u) << 11));
    wa = half4(as_type<half2>(u0 | 0x64006400u) - bias, as_type<half2>(u1 | 0x64006400u) - bias);
    wb = half4(as_type<half2>(u2 | 0x64006400u) - bias, as_type<half2>(u3 | 0x64006400u) - bias);
}
inline float q3_dot8_h(uint lo, uint hi, float d, float mn, half4 hxa, half4 hxb, float sx) {
    half4 wa, wb;
    q3_unpack8_h(lo, hi, wa, wb);
    return d * (float(dot(wa, hxa)) + float(dot(wb, hxb))) + mn * sx;
}
kernel void mvs_q3_rp(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                      device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                      device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                      device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                      constant MVS &p [[buffer(8)]], device const char *Wall [[buffer(9)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tg * 4 + sg) * 4;
    if (r0 >= p.total_rows) return;
    uint k = 0;
    while (k + 1 < p.nseg && r0 >= p.seg[k].row0 + p.seg[k].rows) k++;
    SEG s = p.seg[k];
    uint local0 = r0 - s.row0;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint nst = p.cols / 256, bl = lane >> 2;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    device const q3_step4 *tbase = (device const q3_step4 *)(Rp + s.w_off) + ulong(local0 >> 2) * nst;
    for (uint st = 0; st < nst; st++) {
        device const float4 *xv = (device const float4 *)(xs + st * 256 + lane * 8);
        float4 xa = xv[0], xb = xv[1];
        float sx = dot(xa + xb, float4(1.f));
        half4 hxa = half4(xa), hxb = half4(xb);
        device const q3_step4 *tl = tbase + st;
        half d0 = tl->d[0][bl], d1 = tl->d[1][bl], d2 = tl->d[2][bl], d3 = tl->d[3][bl];
        half m0 = tl->m[0][bl], m1 = tl->m[1][bl], m2 = tl->m[2][bl], m3 = tl->m[3][bl];
        uint ql0 = tl->ql[0][lane], ql1 = tl->ql[1][lane], ql2 = tl->ql[2][lane], ql3 = tl->ql[3][lane];
        uint qh0 = tl->qh[0][lane], qh1 = tl->qh[1][lane], qh2 = tl->qh[2][lane], qh3 = tl->qh[3][lane];
        acc0 += q3_dot8_h(ql0, qh0, float(d0), float(m0), hxa, hxb, sx);
        acc1 += q3_dot8_h(ql1, qh1, float(d1), float(m1), hxa, hxb, sx);
        acc2 += q3_dot8_h(ql2, qh2, float(d2), float(m2), hxa, hxb, sx);
        acc3 += q3_dot8_h(ql3, qh3, float(d3), float(m3), hxa, hxb, sx);
    }
    float vals[4] = {simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3)};
    if (lane != 0) return;
    for (uint r = 0; r < 4; r++) {
        uint row = local0 + r;
        float v = vals[r];
        if (p.ep == 0) {
            y[s.out_off + row] = v;
        } else {
            device const float *cw = (device const float *)(Wall + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
            state[row] = s1; state[H + row] = s2; state[2 * H + row] = v;
            float a = (c + v) * p.ep_scale;
            yout[row] = p.ep == 2 ? resid[row] + a : a;
        }
    }
}
// One 256-column step per input token. Preserve the eight-element FP32
// sums used by the serial Q3 projection, including the order of addition.
struct Q3Input { half4 a[32], b[32]; float sum[32]; };
#ifdef INK_NEO_TQ15
kernel void q3_prepare_tree(device const float4 *x [[buffer(0)]], device Q3Input *out [[buffer(1)]],
                            constant uint &stride [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                            uint2 grid [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i = g.y * (stride / 4u) + g.x * 64u + lane * 2u;
    float4 a = x[i], b = x[i + 1u];
    device Q3Input &v = out[g.x * grid.y + g.y];
    v.a[lane] = half4(a);
    v.b[lane] = half4(b);
    v.sum[lane] = dot(a + b, float4(1.f));
}
#endif

template <uint MAXT, uint R, bool prepared = false>
kernel void mvs_b_q3_rp_t(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                          device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                          device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                          device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                          constant MVSB &p [[buffer(8)]], device float *hist [[buffer(9)]],
                          device const char *Wall [[buffer(10)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row_tg = tg * (4 * R);
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0 + sg * R;
    if (local0 >= s.rows) return;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint xts = p.xts[s.in], L = prepared ? MAXT : p.L, nst = p.cols / 256;
    uint bl = lane >> 2, rbase = local0 & 3;
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) acc[r][t] = 0.f;
    }
    device const q3_step4 *tbase = (device const q3_step4 *)(Rp + s.w_off) + ulong(local0 >> 2) * nst;
    for (uint st = 0; st < nst; st++) {
        device const q3_step4 *tl = tbase + st;
        float wd[R], wm[R]; half4 wa[R], wb[R];
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            uint rr = (R == 4) ? r : (rbase + r);
            wd[r] = float(tl->d[rr][bl]); wm[r] = float(tl->m[rr][bl]);
            q3_unpack8_h(uint(tl->ql[rr][lane]), uint(tl->qh[rr][lane]), wa[r], wb[r]);
        }
        uint xoff = st * 256 + lane * 8;
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) {
            if (t >= L) break;
            half4 hxa, hxb;
            float sx;
            if constexpr (prepared) {
                device const Q3Input &v = ((device const Q3Input *)xs)[st * L + t];
                hxa = v.a[lane]; hxb = v.b[lane]; sx = v.sum[lane];
            } else {
                device const float4 *xv = (device const float4 *)(xs + t * xts + xoff);
                float4 xa = xv[0], xb = xv[1];
                sx = dot(xa + xb, float4(1.f));
                hxa = half4(xa); hxb = half4(xb);
            }
            #pragma unroll
            for (uint r = 0; r < R; r++) acc[r][t] += wd[r] * (float(dot(wa[r], hxa)) + float(dot(wb[r], hxb))) + wm[r] * sx;
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        #pragma unroll
        for (uint t = 0; t < MAXT; t++) {
            if (t >= L) break;
            acc[r][t] = simd_sum(acc[r][t]);
        }
    }
    if (lane != 0) return;
    for (uint r = 0; r < R; r++) {
        uint row = local0 + r;
        if (p.ep == 0) {
            for (uint t = 0; t < L; t++) y[t * p.yts + s.out_off + row] = acc[r][t];
        } else {
            device const float *cw = (device const float *)(Wall + p.ep_conv_off) + row * 4;
            float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
            hist[row] = s0; hist[H + row] = s1; hist[2 * H + row] = s2;
            for (uint t = 0; t < L; t++) {
                float v = acc[r][t];
                float c;
                if (p.is_tree) {
                    uint ap = p.anc[t];
                    c = cw[0] * hist[(ap & 0xFFu) * H + row] + cw[1] * hist[((ap >> 8) & 0xFFu) * H + row] +
                        cw[2] * hist[((ap >> 16) & 0xFFu) * H + row] + cw[3] * v;
                } else {
                    c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v;
                    s0 = s1; s1 = s2; s2 = v;
                }
                hist[(3 + t) * H + row] = v;
                float a = (c + v) * p.ep_scale;
                yout[t * H + row] = p.ep == 2 ? resid[t * H + row] + a : a;
            }
            if (!p.is_tree) { state[row] = s0; state[H + row] = s1; state[2 * H + row] = s2; }
        }
    }
}
template [[host_name("mvs_b_q3_rp_4")]] kernel void mvs_b_q3_rp_t<4, 4>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);
template [[host_name("mvs_b_q3_rp_8")]] kernel void mvs_b_q3_rp_t<8, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);
template [[host_name("mvs_b_q3_rp_16")]] kernel void mvs_b_q3_rp_t<16, 2>(device const char *, device const float *, device const float *, device const float *, device float *, device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);

#ifdef INK_NEO_TQ15
#define Q3_TREE(N, R) \
    template [[host_name("q3_tree_" #N)]] kernel void mvs_b_q3_rp_t<N, R, true>( \
        device const char *, device const float *, device const float *, device const float *, \
        device float *, device float *, device const float *, device float *, constant MVSB &, \
        device float *, device const char *, uint, uint, uint);
Q3_TREE(2, 4)
Q3_TREE(3, 4)
Q3_TREE(4, 4)
Q3_TREE(5, 2)
Q3_TREE(6, 2)
Q3_TREE(7, 1)
Q3_TREE(8, 1)
#undef Q3_TREE
#endif

// Repacked IQ2_XXS MoE gate/up decode: 4 rows [g0, g1, u0, u1] contiguous in iq2_unit4 (2384 B).
inline float iq2_dot8(uint aux0, uint aux1, float d, uint l, float4 x0, float4 x1) {
    float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    float4 w0, w1;
    iq2_unpack8(aux0, aux1, l, w0, w1);
    return db * (dot(w0, x0) + dot(w1, x1));
}
// Wide-tile L=1 repacked IQ2_XXS MoE gate/up: 8 SGs/TG (256 thr), 9 KB full-H sx, 128 rows/TG, grid=(8, FF/64).
kernel void moe_gate_up_iq2_xxs_rp(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                     device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                     device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                                     constant uint *slot_map [[buffer(6)]], device const float *lora_gu [[buffer(7)]],
                                     uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint slot = tgp.x;
    uint mask = (p.use_map >> 8) & 0xFFu;
    if (mask && !((mask >> slot) & 1u)) return;
    uint j_base = (tgp.y * 32u + sg * 4u) * 2u;
    if (j_base >= p.ff) return;
    threadgroup uint tg_eid;
    threadgroup float4 sx[576]; // 9 KB: full H=2304 floats -> 3 TGs/core (24 SGs/core) on Apple9
    uint tid = sg * 32u + lane;
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane == slot) tg_eid = ids[slot];
    }
    device const float4 *xp = (device const float4 *)x;
    for (uint k = tid; k < 576u; k += 256u) sx[k] = xp[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eid = tg_eid;
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
    uint ib32 = lane >> 2, l = lane & 3;
    for (uint u = 0; u < 4; u++) {
        uint j = j_base + u * 2u;
        if (j >= p.ff) break;
        device const iq2_unit4 *u4 = (device const iq2_unit4 *)We + (j >> 1);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint sb = 0; sb < 9; sb++) {
            float4 x0 = sx[sb * 64u + lane * 2u], x1 = sx[sb * 64u + lane * 2u + 1u];
            half4 dd = *(device const half4 *)(u4->d[sb]);
            uint2 qr[4] = {u4->q[sb][0][ib32], u4->q[sb][1][ib32], u4->q[sb][2][ib32], u4->q[sb][3][ib32]};
            float dds[4] = {float(dd.x), float(dd.y), float(dd.z), float(dd.w)};
            #pragma unroll
            for (uint r = 0; r < 4; r++) {
                float db = dds[r] * (0.5f + float(qr[r].y >> 28)) * 0.25f;
                float4 w0, w1;
                iq2_unpack8(qr[r].x, qr[r].y, l, w0, w1);
                acc[r] += db * (dot(w0, x0) + dot(w1, x1));
            }
        }
        float a0 = simd_sum(acc[0]), a1 = simd_sum(acc[1]), a2 = simd_sum(acc[2]), a3 = simd_sum(acc[3]);
        if (lane < 2) {
            float gt = lane == 0 ? a0 : a1, up = lane == 0 ? a2 : a3;
            if (p.use_map & 2u) { gt += lora_gu[(slot * 2u) * p.ff + j + lane]; up += lora_gu[(slot * 2u + 1u) * p.ff + j + lane]; }
            act[slot * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
        }
    }
}

// Batched repacked IQ2_XXS MoE gate/up (1-barrier EXPDEC: 8 SGs/TG = 256 thr, 18 KB full-H sx, 128 rows/TG, grid.y = FF/64).
kernel void moe_gate_up_iq2_xxs_b_rp(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                            device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                            device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                            device const uint *active [[buffer(6)]], constant uint &xts [[buffer(7)]],
                                            constant uint *slot_map [[buffer(8)]], device const float *lora_gu [[buffer(9)]],
                                            uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    uint aidx = tgp.x;
    if (aidx >= active[128]) return;
    uint eid = active[aidx], n = counts[eid];
    device const uint *list = lists + eid * 128;
    uint j_base = (tgp.y * 32 + sg * 4) * 2; // 8 SGs x 4 u4 units = 32 units = 64 pairs = 128 rows/TG, grid.y = FF/64
    if (j_base >= p.ff) return;
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
    uint ib32 = lane >> 2, l = lane & 3, tid = sg * 32u + lane;
    threadgroup float4 sx[2][576];
    if (n == 1) {
        uint asgn = list[0], tk = asgn >> 3;
        for (uint u = 0; u < 4; u++) {
            uint j = j_base + u * 2;
            if (j >= p.ff) break;
            device const iq2_unit4 *u4 = (device const iq2_unit4 *)We + (j >> 1);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (uint sb = 0; sb < 9; sb++) {
                device const float4 *xv = (device const float4 *)(x + tk * xts + sb * 256 + lane * 8);
                float4 x0 = xv[0], x1 = xv[1];
                half4 dd = *(device const half4 *)(u4->d[sb]);
                uint2 qr[4] = {u4->q[sb][0][ib32], u4->q[sb][1][ib32], u4->q[sb][2][ib32], u4->q[sb][3][ib32]};
                float dds[4] = {float(dd.x), float(dd.y), float(dd.z), float(dd.w)};
                #pragma unroll
                for (uint r = 0; r < 4; r++) {
                    float db = dds[r] * (0.5f + float(qr[r].y >> 28)) * 0.25f;
                    float4 w0, w1;
                    iq2_unpack8(qr[r].x, qr[r].y, l, w0, w1);
                    acc[r] += db * (dot(w0, x0) + dot(w1, x1));
                }
            }
            float a0 = simd_sum(acc[0]), a1 = simd_sum(acc[1]), a2 = simd_sum(acc[2]), a3 = simd_sum(acc[3]);
            if (lane < 2) {
                float gt = lane == 0 ? a0 : a1, up = lane == 0 ? a2 : a3;
                if (p.use_map & 2u) { gt += lora_gu[(asgn * 2u) * p.ff + j + lane]; up += lora_gu[(asgn * 2u + 1u) * p.ff + j + lane]; }
                act[asgn * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
            }
        }
        return;
    }
    for (uint base = 0; base < n; base += 2) {
        uint m = min(2u, n - base);
        uint asgn0 = list[base], tk0 = asgn0 >> 3;
        uint asgn1 = (m > 1) ? list[base + 1] : 0u, tk1 = asgn1 >> 3;
        device const float4 *x0p = (device const float4 *)(x + tk0 * xts);
        for (uint k = tid; k < 576u; k += 256u) sx[0][k] = x0p[k];
        if (m > 1) {
            device const float4 *x1p = (device const float4 *)(x + tk1 * xts);
            for (uint k = tid; k < 576u; k += 256u) sx[1][k] = x1p[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0; u < 4; u++) {
            uint j = j_base + u * 2;
            if (j >= p.ff) break;
            device const iq2_unit4 *u4 = (device const iq2_unit4 *)We + (j >> 1);
            float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
            for (uint sb = 0; sb < 9; sb++) {
                float4 x00 = sx[0][sb * 64u + lane * 2u], x01 = sx[0][sb * 64u + lane * 2u + 1u];
                float4 x10 = (m > 1) ? sx[1][sb * 64u + lane * 2u] : float4(0.f);
                float4 x11 = (m > 1) ? sx[1][sb * 64u + lane * 2u + 1u] : float4(0.f);
                half4 dd = *(device const half4 *)(u4->d[sb]);
                uint2 qr[4] = {u4->q[sb][0][ib32], u4->q[sb][1][ib32], u4->q[sb][2][ib32], u4->q[sb][3][ib32]};
                float dds[4] = {float(dd.x), float(dd.y), float(dd.z), float(dd.w)};
                #pragma unroll
                for (uint r = 0; r < 4; r++) {
                    float db = dds[r] * (0.5f + float(qr[r].y >> 28)) * 0.25f;
                    float4 w0, w1;
                    iq2_unpack8(qr[r].x, qr[r].y, l, w0, w1);
                    acc0[r] += db * (dot(w0, x00) + dot(w1, x01));
                    if (m > 1) acc1[r] += db * (dot(w0, x10) + dot(w1, x11));
                }
            }
            float s0 = simd_sum(acc0[0]), s1 = simd_sum(acc0[1]), s2 = simd_sum(acc0[2]), s3 = simd_sum(acc0[3]);
            if (lane < 2) {
                float gt = lane == 0 ? s0 : s1, up = lane == 0 ? s2 : s3;
                if (p.use_map & 2u) { gt += lora_gu[(asgn0 * 2u) * p.ff + j + lane]; up += lora_gu[(asgn0 * 2u + 1u) * p.ff + j + lane]; }
                act[asgn0 * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
            }
            if (m > 1) {
                s0 = simd_sum(acc1[0]); s1 = simd_sum(acc1[1]); s2 = simd_sum(acc1[2]); s3 = simd_sum(acc1[3]);
                if (lane < 2) {
                    float gt = lane == 0 ? s0 : s1, up = lane == 0 ? s2 : s3;
                    if (p.use_map & 2u) { gt += lora_gu[(asgn1 * 2u) * p.ff + j + lane]; up += lora_gu[(asgn1 * 2u + 1u) * p.ff + j + lane]; }
                    act[asgn1 * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
                }
            }
        }
        if (base + 2u < n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Repacked Q2_0 MoE down decode & batched: 2 rows x 9 block pairs contiguous in q2_unit2 (656 B).
kernel void moe_down_q2_0_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                             device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                             device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                             device float *state [[buffer(6)]], device const float *resid [[buffer(7)]],
                             device const char *Wall [[buffer(8)]], constant uint *slot_map [[buffer(9)]],
                             uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    threadgroup float tg_wts[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) { tg_ids[lane] = ids[lane]; tg_wts[lane] = wts[lane]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = (tg * 4 + sg) * 2;
    if (row0 >= H) return;
    uint half_ = lane >> 4, b = lane & 15, qsh = half_ * 16;
    float total0 = 0.f, total1 = 0.f;
    for (uint s = 0, K = moe_top_k(p.use_map); s < K; s++) {
        uint eid = tg_ids[s];
        device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
        device const q2_unit2 *u2 = (device const q2_unit2 *)We + (row0 >> 1);
        device const float *xs = act + s * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        half2 dd = *(device const half2 *)(u2->d[0] + half_ * 2);
        uint q32 = u2->q[0][b];
        for (uint pp = 0; pp < 9; pp++) {
            float4 xv = *(device const float4 *)(xs + (pp * 2 + half_) * 64 + b * 4);
            half2 cur_d = dd;
            uint q16 = (q32 >> qsh) & 0xFFFFu;
            if (pp + 1u < 9u) {
                dd = *(device const half2 *)(u2->d[pp + 1u] + half_ * 2);
                q32 = u2->q[pp + 1u][b];
            }
            acc0 += float(cur_d.x) * dot(q2_unpack4(q16 & 0xFFu), xv);
            acc1 += float(cur_d.y) * dot(q2_unpack4(q16 >> 8), xv);
        }
        float w = tg_wts[s];
        total0 += w * simd_sum(acc0);
        total1 += w * simd_sum(acc1);
    }
    if (lane < 2) {
        uint row = row0 + lane;
        float tot = lane == 0 ? total0 : total1;
        device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * tot;
        state[row] = s1; state[H + row] = s2; state[2 * H + row] = tot;
        hout[row] = resid[row] + (c + tot) * p.conv_scale;
    }
}

// Batched repacked Q2_0 MoE down (1-barrier EXPDEC: 4 SGs/TG = 128 thr, 9 KB full-act sa, 64 rows/TG, grid.y = H/64).
kernel void moe_down_q2_0_b_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                                      device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                      device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                      device const uint *active [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                                      uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint aidx = tgp.x;
    if (aidx >= active[128]) return;
    uint eid = active[aidx], n = counts[eid];
    device const uint *list = lists + eid * 128;
    uint row_base = (tgp.y * 4 + sg) * 16;
    if (row_base >= H) return;
    device const char *We = W + ulong(p.use_map ? slot_map[eid] : eid) * p.expert_stride;
    uint half_ = lane >> 4, b = lane & 15, qsh = half_ * 16, tid = sg * 32u + lane;
    threadgroup float4 sa[2][288];
    if (n == 1) {
        uint asgn = list[0];
        device const float *xs = act + asgn * p.ff;
        for (uint g = 0; g < 4; g++) {
            uint row0 = row_base + g * 4;
            device const q2_unit2 *u2a = (device const q2_unit2 *)We + (row0 >> 1);
            device const q2_unit2 *u2b = u2a + 1;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            half2 dda = *(device const half2 *)(u2a->d[0] + half_ * 2); uint qa = u2a->q[0][b];
            half2 ddb = *(device const half2 *)(u2b->d[0] + half_ * 2); uint qb = u2b->q[0][b];
            for (uint pp = 0; pp < 9; pp++) {
                float4 xv = *(device const float4 *)(xs + (pp * 2 + half_) * 64 + b * 4);
                half2 cda = dda, cdb = ddb;
                uint q16a = (qa >> qsh) & 0xFFFFu, q16b = (qb >> qsh) & 0xFFFFu;
                if (pp + 1u < 9u) {
                    dda = *(device const half2 *)(u2a->d[pp + 1u] + half_ * 2); qa = u2a->q[pp + 1u][b];
                    ddb = *(device const half2 *)(u2b->d[pp + 1u] + half_ * 2); qb = u2b->q[pp + 1u][b];
                }
                a0 += float(cda.x) * dot(q2_unpack4(q16a & 0xFFu), xv);
                a1 += float(cda.y) * dot(q2_unpack4(q16a >> 8), xv);
                a2 += float(cdb.x) * dot(q2_unpack4(q16b & 0xFFu), xv);
                a3 += float(cdb.y) * dot(q2_unpack4(q16b >> 8), xv);
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
            if (lane == 0) {
                z[asgn * H + row0] = a0; z[asgn * H + row0 + 1] = a1;
                z[asgn * H + row0 + 2] = a2; z[asgn * H + row0 + 3] = a3;
            }
        }
        return;
    }
    for (uint base = 0; base < n; base += 2) {
        uint m = min(2u, n - base);
        uint asgn0 = list[base];
        uint asgn1 = (m > 1) ? list[base + 1] : 0u;
        device const float4 *xs0 = (device const float4 *)(act + asgn0 * p.ff);
        for (uint k = tid; k < 288u; k += 128u) sa[0][k] = xs0[k];
        if (m > 1) {
            device const float4 *xs1 = (device const float4 *)(act + asgn1 * p.ff);
            for (uint k = tid; k < 288u; k += 128u) sa[1][k] = xs1[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < 4; g++) {
            uint row0 = row_base + g * 4;
            device const q2_unit2 *u2a = (device const q2_unit2 *)We + (row0 >> 1);
            device const q2_unit2 *u2b = u2a + 1;
            float a00 = 0.f, a10 = 0.f, a20 = 0.f, a30 = 0.f;
            float a01 = 0.f, a11 = 0.f, a21 = 0.f, a31 = 0.f;
            half2 dda = *(device const half2 *)(u2a->d[0] + half_ * 2); uint qa = u2a->q[0][b];
            half2 ddb = *(device const half2 *)(u2b->d[0] + half_ * 2); uint qb = u2b->q[0][b];
            for (uint pp = 0; pp < 9; pp++) {
                uint idx = (pp * 2u + half_) * 16u + b;
                float4 xv0 = sa[0][idx];
                float4 xv1 = (m > 1) ? sa[1][idx] : float4(0.f);
                half2 cda = dda, cdb = ddb;
                uint q16a = (qa >> qsh) & 0xFFFFu, q16b = (qb >> qsh) & 0xFFFFu;
                if (pp + 1u < 9u) {
                    dda = *(device const half2 *)(u2a->d[pp + 1u] + half_ * 2); qa = u2a->q[pp + 1u][b];
                    ddb = *(device const half2 *)(u2b->d[pp + 1u] + half_ * 2); qb = u2b->q[pp + 1u][b];
                }
                float4 w0 = q2_unpack4(q16a & 0xFFu), w1 = q2_unpack4(q16a >> 8);
                a00 += float(cda.x) * dot(w0, xv0); a10 += float(cda.y) * dot(w1, xv0);
                if (m > 1) { a01 += float(cda.x) * dot(w0, xv1); a11 += float(cda.y) * dot(w1, xv1); }
                float4 w2 = q2_unpack4(q16b & 0xFFu), w3 = q2_unpack4(q16b >> 8);
                a20 += float(cdb.x) * dot(w2, xv0); a30 += float(cdb.y) * dot(w3, xv0);
                if (m > 1) { a21 += float(cdb.x) * dot(w2, xv1); a31 += float(cdb.y) * dot(w3, xv1); }
            }
            a00 = simd_sum(a00); a10 = simd_sum(a10); a20 = simd_sum(a20); a30 = simd_sum(a30);
            if (lane == 0) {
                z[asgn0 * H + row0] = a00; z[asgn0 * H + row0 + 1] = a10;
                z[asgn0 * H + row0 + 2] = a20; z[asgn0 * H + row0 + 3] = a30;
            }
            if (m > 1) {
                a01 = simd_sum(a01); a11 = simd_sum(a11); a21 = simd_sum(a21); a31 = simd_sum(a31);
                if (lane == 0) {
                    z[asgn1 * H + row0] = a01; z[asgn1 * H + row0 + 1] = a11;
                    z[asgn1 * H + row0 + 2] = a21; z[asgn1 * H + row0 + 3] = a31;
                }
            }
        }
        if (base + 2u < n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Repacked IQ4_NL MoE down decode & batched: 2 rows x 36 blocks contiguous in iq4nl_unit2 (1296 B).
kernel void moe_down_iq4_nl_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                               device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                               device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                               device float *state [[buffer(6)]], device const float *resid [[buffer(7)]],
                               device const char *Wall [[buffer(8)]], constant uint *slot_map [[buffer(9)]],
                               uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    threadgroup float tg_wts[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) { tg_ids[lane] = ids[lane]; tg_wts[lane] = wts[lane]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = (tg * 4 + sg) * 2;
    if (row0 >= H) return;
    uint part = lane & 3, sh = part * 4;
    float total0 = 0.f, total1 = 0.f;
    for (uint s = 0, K = moe_top_k(p.use_map); s < K; s++) {
        uint eid = tg_ids[s];
        device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
        device const iq4nl_unit2 *u2 = (device const iq4nl_unit2 *)We + (row0 >> 1);
        device const float *xs = act + s * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = lane >> 2; ib < 36; ib += 8) {
            float4 xl = *(device const float4 *)(xs + ib * 32 + sh);
            float4 xh = *(device const float4 *)(xs + ib * 32 + 16 + sh);
            half2 dd = *(device const half2 *)(u2->d[ib]);
            uint2 qq = *(device const uint2 *)(u2->q[ib][part]);
            uchar4 q0 = as_type<uchar4>(qq.x), q1 = as_type<uchar4>(qq.y);
            float4 lo0 = float4(kvalues_iq4nl[q0.x & 0xF], kvalues_iq4nl[q0.y & 0xF], kvalues_iq4nl[q0.z & 0xF], kvalues_iq4nl[q0.w & 0xF]);
            float4 hi0 = float4(kvalues_iq4nl[q0.x >> 4],  kvalues_iq4nl[q0.y >> 4],  kvalues_iq4nl[q0.z >> 4],  kvalues_iq4nl[q0.w >> 4]);
            float4 lo1 = float4(kvalues_iq4nl[q1.x & 0xF], kvalues_iq4nl[q1.y & 0xF], kvalues_iq4nl[q1.z & 0xF], kvalues_iq4nl[q1.w & 0xF]);
            float4 hi1 = float4(kvalues_iq4nl[q1.x >> 4],  kvalues_iq4nl[q1.y >> 4],  kvalues_iq4nl[q1.z >> 4],  kvalues_iq4nl[q1.w >> 4]);
            acc0 += float(dd.x) * (dot(lo0, xl) + dot(hi0, xh));
            acc1 += float(dd.y) * (dot(lo1, xl) + dot(hi1, xh));
        }
        float w = tg_wts[s];
        total0 += w * simd_sum(acc0);
        total1 += w * simd_sum(acc1);
    }
    if (lane < 2) {
        uint row = row0 + lane;
        float tot = lane == 0 ? total0 : total1;
        device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * tot;
        state[row] = s1; state[H + row] = s2; state[2 * H + row] = tot;
        hout[row] = resid[row] + (c + tot) * p.conv_scale;
    }
}

// 1-barrier rb=8 EXPDEC for batched IQ4_NL down: 4 SGs/TG, 9 KB sa[2][288], 64 rows/TG (grid.y = H/64).
kernel void moe_down_iq4_nl_b_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                                        device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                        device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                        device const uint *active [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                                        uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    uint aidx = tgp.x;
    if (aidx >= active[128]) return;
    uint eid = active[aidx], n = counts[eid];
    device const uint *list = lists + eid * 128;
    uint row_base = (tgp.y * 4 + sg) * 16;
    if (row_base >= H) return;
    device const char *We = W + ulong(p.use_map ? slot_map[eid] : eid) * p.expert_stride;
    uint part = lane & 3, tid = sg * 32u + lane;
    threadgroup float4 sa[2][288];
    if (n == 1) {
        uint asgn = list[0];
        device const float *xs = act + asgn * p.ff;
        uint sh = part * 4;
        for (uint u = 0; u < 8; u++) {
            uint row0 = row_base + u * 2;
            device const iq4nl_unit2 *u2 = (device const iq4nl_unit2 *)We + (row0 >> 1);
            float acc0 = 0.f, acc1 = 0.f;
            for (uint ib = lane >> 2; ib < 36; ib += 8) {
                float4 xl = *(device const float4 *)(xs + ib * 32 + sh);
                float4 xh = *(device const float4 *)(xs + ib * 32 + 16 + sh);
                half2 dd = *(device const half2 *)(u2->d[ib]);
                uint2 qq = *(device const uint2 *)(u2->q[ib][part]);
                uchar4 q0 = as_type<uchar4>(qq.x), q1 = as_type<uchar4>(qq.y);
                float4 lo0 = float4(kvalues_iq4nl[q0.x & 0xF], kvalues_iq4nl[q0.y & 0xF], kvalues_iq4nl[q0.z & 0xF], kvalues_iq4nl[q0.w & 0xF]);
                float4 hi0 = float4(kvalues_iq4nl[q0.x >> 4],  kvalues_iq4nl[q0.y >> 4],  kvalues_iq4nl[q0.z >> 4],  kvalues_iq4nl[q0.w >> 4]);
                float4 lo1 = float4(kvalues_iq4nl[q1.x & 0xF], kvalues_iq4nl[q1.y & 0xF], kvalues_iq4nl[q1.z & 0xF], kvalues_iq4nl[q1.w & 0xF]);
                float4 hi1 = float4(kvalues_iq4nl[q1.x >> 4],  kvalues_iq4nl[q1.y >> 4],  kvalues_iq4nl[q1.z >> 4],  kvalues_iq4nl[q1.w >> 4]);
                acc0 += float(dd.x) * (dot(lo0, xl) + dot(hi0, xh));
                acc1 += float(dd.y) * (dot(lo1, xl) + dot(hi1, xh));
            }
            acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
            if (lane == 0) { z[asgn * H + row0] = acc0; z[asgn * H + row0 + 1] = acc1; }
        }
        return;
    }
    for (uint base = 0; base < n; base += 2) {
        uint m = min(2u, n - base);
        uint asgn0 = list[base];
        uint asgn1 = (m > 1) ? list[base + 1] : 0u;
        device const float4 *xs0 = (device const float4 *)(act + asgn0 * p.ff);
        for (uint k = tid; k < 288u; k += 128u) sa[0][k] = xs0[k];
        if (m > 1) {
            device const float4 *xs1 = (device const float4 *)(act + asgn1 * p.ff);
            for (uint k = tid; k < 288u; k += 128u) sa[1][k] = xs1[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0; u < 8; u++) {
            uint row0 = row_base + u * 2;
            device const iq4nl_unit2 *u2 = (device const iq4nl_unit2 *)We + (row0 >> 1);
            float a00 = 0.f, a10 = 0.f, a01 = 0.f, a11 = 0.f;
            for (uint ib = lane >> 2; ib < 36; ib += 8) {
                uint idx = ib * 8u + part;
                float4 xl0 = sa[0][idx], xh0 = sa[0][idx + 4u];
                float4 xl1 = (m > 1) ? sa[1][idx] : float4(0.f);
                float4 xh1 = (m > 1) ? sa[1][idx + 4u] : float4(0.f);
                half2 dd = *(device const half2 *)(u2->d[ib]);
                uint2 qq = *(device const uint2 *)(u2->q[ib][part]);
                uchar4 q0 = as_type<uchar4>(qq.x), q1 = as_type<uchar4>(qq.y);
                float4 lo0 = float4(kvalues_iq4nl[q0.x & 0xF], kvalues_iq4nl[q0.y & 0xF], kvalues_iq4nl[q0.z & 0xF], kvalues_iq4nl[q0.w & 0xF]);
                float4 hi0 = float4(kvalues_iq4nl[q0.x >> 4],  kvalues_iq4nl[q0.y >> 4],  kvalues_iq4nl[q0.z >> 4],  kvalues_iq4nl[q0.w >> 4]);
                float4 lo1 = float4(kvalues_iq4nl[q1.x & 0xF], kvalues_iq4nl[q1.y & 0xF], kvalues_iq4nl[q1.z & 0xF], kvalues_iq4nl[q1.w & 0xF]);
                float4 hi1 = float4(kvalues_iq4nl[q1.x >> 4],  kvalues_iq4nl[q1.y >> 4],  kvalues_iq4nl[q1.z >> 4],  kvalues_iq4nl[q1.w >> 4]);
                a00 += float(dd.x) * (dot(lo0, xl0) + dot(hi0, xh0));
                a10 += float(dd.y) * (dot(lo1, xl0) + dot(hi1, xh0));
                if (m > 1) {
                    a01 += float(dd.x) * (dot(lo0, xl1) + dot(hi0, xh1));
                    a11 += float(dd.y) * (dot(lo1, xl1) + dot(hi1, xh1));
                }
            }
            a00 = simd_sum(a00); a10 = simd_sum(a10);
            if (lane == 0) { z[asgn0 * H + row0] = a00; z[asgn0 * H + row0 + 1] = a10; }
            if (m > 1) {
                a01 = simd_sum(a01); a11 = simd_sum(a11);
                if (lane == 0) { z[asgn1 * H + row0] = a01; z[asgn1 * H + row0 + 1] = a11; }
            }
        }
        if (base + 2u < n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Masked L=1 partial MoE down kernels for full L=1 exact Hit-Overlap (write per-slot z[s*H+row], combined in exact 0..7 order).
kernel void moe_down_q2_0_rp_z(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                               device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                               device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                               constant uint *slot_map [[buffer(6)]],
                               uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) tg_ids[lane] = ids[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = (tg * 4 + sg) * 2;
    if (row0 >= H) return;
    uint mask = (p.use_map >> 8) & 0xFFu;
    uint half_ = lane >> 4, b = lane & 15, qsh = half_ * 16;
    for (uint s = 0, K = moe_top_k(p.use_map); s < K; s++) {
        if (mask && !((mask >> s) & 1u)) continue;
        uint eid = tg_ids[s];
        device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
        device const q2_unit2 *u2 = (device const q2_unit2 *)We + (row0 >> 1);
        device const float *xs = act + s * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        half2 dd = *(device const half2 *)(u2->d[0] + half_ * 2);
        uint q32 = u2->q[0][b];
        for (uint pp = 0; pp < 9; pp++) {
            float4 xv = *(device const float4 *)(xs + (pp * 2 + half_) * 64 + b * 4);
            half2 cur_d = dd;
            uint q16 = (q32 >> qsh) & 0xFFFFu;
            if (pp + 1u < 9u) {
                dd = *(device const half2 *)(u2->d[pp + 1u] + half_ * 2);
                q32 = u2->q[pp + 1u][b];
            }
            acc0 += float(cur_d.x) * dot(q2_unpack4(q16 & 0xFFu), xv);
            acc1 += float(cur_d.y) * dot(q2_unpack4(q16 >> 8), xv);
        }
        acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
        if (lane == 0) { z[s * H + row0] = acc0; z[s * H + row0 + 1] = acc1; }
    }
}

kernel void moe_down_iq4_nl_rp_z(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                                 device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                 device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                                 constant uint *slot_map [[buffer(6)]],
                                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) tg_ids[lane] = ids[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = (tg * 4 + sg) * 2;
    if (row0 >= H) return;
    uint mask = (p.use_map >> 8) & 0xFFu;
    uint part = lane & 3, sh = part * 4;
    for (uint s = 0, K = moe_top_k(p.use_map); s < K; s++) {
        if (mask && !((mask >> s) & 1u)) continue;
        uint eid = tg_ids[s];
        device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
        device const iq4nl_unit2 *u2 = (device const iq4nl_unit2 *)We + (row0 >> 1);
        device const float *xs = act + s * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = lane >> 2; ib < 36; ib += 8) {
            float4 xl = *(device const float4 *)(xs + ib * 32 + sh);
            float4 xh = *(device const float4 *)(xs + ib * 32 + 16 + sh);
            half2 dd = *(device const half2 *)(u2->d[ib]);
            uint2 qq = *(device const uint2 *)(u2->q[ib][part]);
            uchar4 q0 = as_type<uchar4>(qq.x), q1 = as_type<uchar4>(qq.y);
            float4 lo0 = float4(kvalues_iq4nl[q0.x & 0xF], kvalues_iq4nl[q0.y & 0xF], kvalues_iq4nl[q0.z & 0xF], kvalues_iq4nl[q0.w & 0xF]);
            float4 hi0 = float4(kvalues_iq4nl[q0.x >> 4],  kvalues_iq4nl[q0.y >> 4],  kvalues_iq4nl[q0.z >> 4],  kvalues_iq4nl[q0.w >> 4]);
            float4 lo1 = float4(kvalues_iq4nl[q1.x & 0xF], kvalues_iq4nl[q1.y & 0xF], kvalues_iq4nl[q1.z & 0xF], kvalues_iq4nl[q1.w & 0xF]);
            float4 hi1 = float4(kvalues_iq4nl[q1.x >> 4],  kvalues_iq4nl[q1.y >> 4],  kvalues_iq4nl[q1.z >> 4],  kvalues_iq4nl[q1.w >> 4]);
            acc0 += float(dd.x) * (dot(lo0, xl) + dot(hi0, xh));
            acc1 += float(dd.y) * (dot(lo1, xl) + dot(hi1, xh));
        }
        acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
        if (lane == 0) { z[s * H + row0] = acc0; z[s * H + row0 + 1] = acc1; }
    }
}

kernel void moe_combine_1_r(device const float *z [[buffer(0)]], device const float *logits [[buffer(1)]],
                            device const float *bias [[buffer(2)]], device float *hout [[buffer(3)]],
                            constant MOE &p [[buffer(4)]], device float *state [[buffer(5)]],
                            device const float *resid [[buffer(6)]], device const char *Wall [[buffer(7)]],
                            uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_wts[8];
    uint K = moe_top_k(p.use_map);
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, K, ids, wts);
        if (lane < 8) tg_wts[lane] = wts[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = tg * 128u + sg * 32u + lane;
    if (row >= H) return;
    float tot = 0.f;
    for (uint s = 0; s < K; s++) tot += tg_wts[s] * z[s * H + row];
    device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
    float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
    float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * tot;
    state[row] = s1; state[H + row] = s2; state[2 * H + row] = tot;
    hout[row] = resid[row] + (c + tot) * p.conv_scale;
}

// Repacked Q4_K MoE gate/up decode & batched: 4 rows [g0, g1, u0, u1] x 9 superblocks in q4k_sb4[9].
inline float q4k_dot16(uint4 hd, uint2 qs, uint g, float4 xl0, float4 xl1, float4 xh0, float4 xh1, float slo, float shi) {
    uint j1 = 2 * g, j2 = 2 * g + 1;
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
    uchar4 a = as_type<uchar4>(qs.x), b = as_type<uchar4>(qs.y);
    float lo = dot(float4(a & 0xF), xl0) + dot(float4(b & 0xF), xl1);
    float hi = dot(float4(a >> 4), xh0) + dot(float4(b >> 4), xh1);
    return float(dd.x) * (sc1 * lo + sc2 * hi) - float(dd.y) * (m1 * slo + m2 * shi);
}
kernel void moe_gate_up_q4_K_rp(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                                constant uint *slot_map [[buffer(6)]], device const float *lora_gu [[buffer(7)]],
                                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) tg_ids[lane] = ids[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint unit = (tg * 4 + sg) * 2;
    if (unit >= 8 * p.ff) return;
    uint slot = unit / p.ff, j = unit % p.ff;
    uint mask = (p.use_map >> 8) & 0xFFu;
    if (mask && !((mask >> slot) & 1u)) return;
    uint eid = tg_ids[slot];
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
    device const q4k_sb4 *sbs = (device const q4k_sb4 *)We + ulong(j >> 1) * 9;
    uint half_ = lane >> 4, idx16 = lane & 15, g = idx16 >> 2, l0 = (idx16 & 3) * 8;
    uint j1 = 2 * g, j2 = 2 * g + 1;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (uint sb = half_; sb < 9; sb += 2) {
        device const float *xb = x + sb * 256;
        float4 xl0 = *(device const float4 *)(xb + j1 * 32 + l0), xl1 = *(device const float4 *)(xb + j1 * 32 + l0 + 4);
        float4 xh0 = *(device const float4 *)(xb + j2 * 32 + l0), xh1 = *(device const float4 *)(xb + j2 * 32 + l0 + 4);
        float slo = dot(xl0 + xl1, float4(1.f)), shi = dot(xh0 + xh1, float4(1.f));
        device const q4k_sb4 *bs = sbs + sb;
        uint4 h0 = bs->hd[0], h1 = bs->hd[1], h2 = bs->hd[2], h3 = bs->hd[3];
        uint2 q0 = bs->qs[0][idx16], q1 = bs->qs[1][idx16], q2 = bs->qs[2][idx16], q3 = bs->qs[3][idx16];
        a0 += q4k_dot16(h0, q0, g, xl0, xl1, xh0, xh1, slo, shi);
        a1 += q4k_dot16(h1, q1, g, xl0, xl1, xh0, xh1, slo, shi);
        a2 += q4k_dot16(h2, q2, g, xl0, xl1, xh0, xh1, slo, shi);
        a3 += q4k_dot16(h3, q3, g, xl0, xl1, xh0, xh1, slo, shi);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane < 2) {
        float gt = lane == 0 ? a0 : a1, up = lane == 0 ? a2 : a3;
        if (p.use_map & 2u) { gt += lora_gu[(slot * 2u) * p.ff + j + lane]; up += lora_gu[(slot * 2u + 1u) * p.ff + j + lane]; }
        act[slot * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
    }
}

kernel void moe_gate_up_q4_K_b_rp(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                  device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                  device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                  device const uint *active [[buffer(6)]], constant uint &xts [[buffer(7)]],
                                  constant uint *slot_map [[buffer(8)]], device const float *lora_gu [[buffer(9)]],
                                  uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint aidx = tgp.x;
    if (aidx >= active[128]) return;
    uint eid = active[aidx], n = counts[eid];
    device const uint *list = lists + eid * 128;
    uint j = (tgp.y * 4 + sg) * 2;
    if (j >= p.ff) return;
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
    device const q4k_sb4 *sbs = (device const q4k_sb4 *)We + ulong(j >> 1) * 9;
    uint half_ = lane >> 4, idx16 = lane & 15, g = idx16 >> 2, l0 = (idx16 & 3) * 8;
    uint j1 = 2 * g, j2 = 2 * g + 1;
    if (n == 1) {
        uint asgn = list[0], tk = asgn >> 3;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (uint sb = half_; sb < 9; sb += 2) {
            device const float *xb = x + tk * xts + sb * 256;
            float4 xl0 = *(device const float4 *)(xb + j1 * 32 + l0), xl1 = *(device const float4 *)(xb + j1 * 32 + l0 + 4);
            float4 xh0 = *(device const float4 *)(xb + j2 * 32 + l0), xh1 = *(device const float4 *)(xb + j2 * 32 + l0 + 4);
            float slo = dot(xl0 + xl1, float4(1.f)), shi = dot(xh0 + xh1, float4(1.f));
            device const q4k_sb4 *bs = sbs + sb;
            uint4 h0 = bs->hd[0], h1 = bs->hd[1], h2 = bs->hd[2], h3 = bs->hd[3];
            uint2 q0 = bs->qs[0][idx16], q1 = bs->qs[1][idx16], q2 = bs->qs[2][idx16], q3 = bs->qs[3][idx16];
            a0 += q4k_dot16(h0, q0, g, xl0, xl1, xh0, xh1, slo, shi);
            a1 += q4k_dot16(h1, q1, g, xl0, xl1, xh0, xh1, slo, shi);
            a2 += q4k_dot16(h2, q2, g, xl0, xl1, xh0, xh1, slo, shi);
            a3 += q4k_dot16(h3, q3, g, xl0, xl1, xh0, xh1, slo, shi);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane < 2) {
            float gt = lane == 0 ? a0 : a1, up = lane == 0 ? a2 : a3;
            if (p.use_map & 2u) { gt += lora_gu[(asgn * 2u) * p.ff + j + lane]; up += lora_gu[(asgn * 2u + 1u) * p.ff + j + lane]; }
            act[asgn * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
        }
        return;
    }
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4], toks[4];
        #pragma unroll
        for (uint i = 0; i < 4; i++) { asgn[i] = i < m ? list[base + i] : 0u; toks[i] = asgn[i] >> 3; }
        float acc[4][4] = {{0.f}};
        for (uint sb = half_; sb < 9; sb += 2) {
            device const q4k_sb4 *bs = sbs + sb;
            #pragma unroll
            for (uint r = 0; r < 4; r++) {
                uint4 hd = bs->hd[r];
                uint2 qs = bs->qs[r][idx16];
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
                uchar4 a = as_type<uchar4>(qs.x), b = as_type<uchar4>(qs.y);
                float4 al = float4(a & 0xF), bl = float4(b & 0xF), ah = float4(a >> 4), bh = float4(b >> 4);
                float d0 = float(dd.x), d1 = float(dd.y);
                #pragma unroll
                for (uint i = 0; i < 4; i++) {
                    if (i < m) {
                        device const float *xb = x + toks[i] * xts + sb * 256;
                        float4 xl0 = *(device const float4 *)(xb + j1 * 32 + l0), xl1 = *(device const float4 *)(xb + j1 * 32 + l0 + 4);
                        float4 xh0 = *(device const float4 *)(xb + j2 * 32 + l0), xh1 = *(device const float4 *)(xb + j2 * 32 + l0 + 4);
                        float slo = dot(xl0 + xl1, float4(1.f)), shi = dot(xh0 + xh1, float4(1.f));
                        float lo = dot(al, xl0) + dot(bl, xl1), hi = dot(ah, xh0) + dot(bh, xh1);
                        acc[r][i] += d0 * (sc1 * lo + sc2 * hi) - d1 * (m1 * slo + m2 * shi);
                    }
                }
            }
        }
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (i >= m) break;
            float s0 = simd_sum(acc[0][i]), s1 = simd_sum(acc[1][i]), s2 = simd_sum(acc[2][i]), s3 = simd_sum(acc[3][i]);
            if (lane < 2) {
                float gt = lane == 0 ? s0 : s1, up = lane == 0 ? s2 : s3;
                if (p.use_map & 2u) { gt += lora_gu[(asgn[i] * 2u) * p.ff + j + lane]; up += lora_gu[(asgn[i] * 2u + 1u) * p.ff + j + lane]; }
                act[asgn[i] * p.ff + j + lane] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
            }
        }
    }
}

// Repacked Q5_0 MoE down decode & batched: 2 rows x 36 blocks contiguous in q5_unit2 (1584 B).
kernel void moe_down_q5_0_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                             device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                             device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                             device float *state [[buffer(6)]], device const float *resid [[buffer(7)]],
                             device const char *Wall [[buffer(8)]], constant uint *slot_map [[buffer(9)]],
                             uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    threadgroup float tg_wts[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane < 8) { tg_ids[lane] = ids[lane]; tg_wts[lane] = wts[lane]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = (tg * 4 + sg) * 2;
    if (row0 >= H) return;
    uint part = lane & 3, sh = part * 4;
    float total0 = 0.f, total1 = 0.f;
    for (uint s = 0, K = moe_top_k(p.use_map); s < K; s++) {
        uint eid = tg_ids[s];
        device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
        device const q5_unit2 *u2 = (device const q5_unit2 *)We + (row0 >> 1);
        device const float *xs = act + s * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = lane >> 2; ib < 36; ib += 8) {
            float4 xl = *(device const float4 *)(xs + ib * 32 + sh);
            float4 xh = *(device const float4 *)(xs + ib * 32 + 16 + sh);
            half2 dd = *(device const half2 *)(u2->d[ib]);
            uint2 qh = *(device const uint2 *)(u2->qh[ib]);
            uint2 qq = *(device const uint2 *)(u2->q[ib][part]);
            uchar4 q0 = as_type<uchar4>(qq.x), q1 = as_type<uchar4>(qq.y);
            uint qh0 = qh.x, qh1 = qh.y;
            float4 lo0 = float4(float((q0.x & 0xF) | (((qh0 >> (sh + 0)) & 1) << 4)), float((q0.y & 0xF) | (((qh0 >> (sh + 1)) & 1) << 4)),
                                float((q0.z & 0xF) | (((qh0 >> (sh + 2)) & 1) << 4)), float((q0.w & 0xF) | (((qh0 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi0 = float4(float((q0.x >> 4) | (((qh0 >> (sh + 16)) & 1) << 4)), float((q0.y >> 4) | (((qh0 >> (sh + 17)) & 1) << 4)),
                                float((q0.z >> 4) | (((qh0 >> (sh + 18)) & 1) << 4)), float((q0.w >> 4) | (((qh0 >> (sh + 19)) & 1) << 4))) - 16.f;
            float4 lo1 = float4(float((q1.x & 0xF) | (((qh1 >> (sh + 0)) & 1) << 4)), float((q1.y & 0xF) | (((qh1 >> (sh + 1)) & 1) << 4)),
                                float((q1.z & 0xF) | (((qh1 >> (sh + 2)) & 1) << 4)), float((q1.w & 0xF) | (((qh1 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi1 = float4(float((q1.x >> 4) | (((qh1 >> (sh + 16)) & 1) << 4)), float((q1.y >> 4) | (((qh1 >> (sh + 17)) & 1) << 4)),
                                float((q1.z >> 4) | (((qh1 >> (sh + 18)) & 1) << 4)), float((q1.w >> 4) | (((qh1 >> (sh + 19)) & 1) << 4))) - 16.f;
            acc0 += float(dd.x) * (dot(lo0, xl) + dot(hi0, xh));
            acc1 += float(dd.y) * (dot(lo1, xl) + dot(hi1, xh));
        }
        float w = tg_wts[s];
        total0 += w * simd_sum(acc0);
        total1 += w * simd_sum(acc1);
    }
    if (lane < 2) {
        uint row = row0 + lane;
        float tot = lane == 0 ? total0 : total1;
        device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * tot;
        state[row] = s1; state[H + row] = s2; state[2 * H + row] = tot;
        hout[row] = resid[row] + (c + tot) * p.conv_scale;
    }
}

kernel void moe_down_q5_0_b_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                               device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                               device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                               device const uint *active [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                               uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint aidx = tgp.x;
    if (aidx >= active[128]) return;
    uint eid = active[aidx], n = counts[eid];
    device const uint *list = lists + eid * 128;
    uint row0 = (tgp.y * 4 + sg) * 2;
    if (row0 >= H) return;
    device const char *We = W + ulong(p.use_map ? slot_map[eid] : eid) * p.expert_stride;
    device const q5_unit2 *u2 = (device const q5_unit2 *)We + (row0 >> 1);
    uint part = lane & 3, sh = part * 4;
    if (n == 1) {
        uint asgn = list[0];
        device const float *xs = act + asgn * p.ff;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint ib = lane >> 2; ib < 36; ib += 8) {
            float4 xl = *(device const float4 *)(xs + ib * 32 + sh);
            float4 xh = *(device const float4 *)(xs + ib * 32 + 16 + sh);
            half2 dd = *(device const half2 *)(u2->d[ib]);
            uint2 qh = *(device const uint2 *)(u2->qh[ib]);
            uint2 qq = *(device const uint2 *)(u2->q[ib][part]);
            uchar4 q0 = as_type<uchar4>(qq.x), q1 = as_type<uchar4>(qq.y);
            uint qh0 = qh.x, qh1 = qh.y;
            float4 lo0 = float4(float((q0.x & 0xF) | (((qh0 >> (sh + 0)) & 1) << 4)), float((q0.y & 0xF) | (((qh0 >> (sh + 1)) & 1) << 4)),
                                float((q0.z & 0xF) | (((qh0 >> (sh + 2)) & 1) << 4)), float((q0.w & 0xF) | (((qh0 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi0 = float4(float((q0.x >> 4) | (((qh0 >> (sh + 16)) & 1) << 4)), float((q0.y >> 4) | (((qh0 >> (sh + 17)) & 1) << 4)),
                                float((q0.z >> 4) | (((qh0 >> (sh + 18)) & 1) << 4)), float((q0.w >> 4) | (((qh0 >> (sh + 19)) & 1) << 4))) - 16.f;
            float4 lo1 = float4(float((q1.x & 0xF) | (((qh1 >> (sh + 0)) & 1) << 4)), float((q1.y & 0xF) | (((qh1 >> (sh + 1)) & 1) << 4)),
                                float((q1.z & 0xF) | (((qh1 >> (sh + 2)) & 1) << 4)), float((q1.w & 0xF) | (((qh1 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi1 = float4(float((q1.x >> 4) | (((qh1 >> (sh + 16)) & 1) << 4)), float((q1.y >> 4) | (((qh1 >> (sh + 17)) & 1) << 4)),
                                float((q1.z >> 4) | (((qh1 >> (sh + 18)) & 1) << 4)), float((q1.w >> 4) | (((qh1 >> (sh + 19)) & 1) << 4))) - 16.f;
            acc0 += float(dd.x) * (dot(lo0, xl) + dot(hi0, xh));
            acc1 += float(dd.y) * (dot(lo1, xl) + dot(hi1, xh));
        }
        acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
        if (lane == 0) { z[asgn * H + row0] = acc0; z[asgn * H + row0 + 1] = acc1; }
        return;
    }
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4];
        #pragma unroll
        for (uint i = 0; i < 4; i++) asgn[i] = i < m ? list[base + i] : 0u;
        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint ib = lane >> 2; ib < 36; ib += 8) {
            half2 dd = *(device const half2 *)(u2->d[ib]);
            uint2 qh = *(device const uint2 *)(u2->qh[ib]);
            uint2 qq = *(device const uint2 *)(u2->q[ib][part]);
            uchar4 q0 = as_type<uchar4>(qq.x), q1 = as_type<uchar4>(qq.y);
            uint qh0 = qh.x, qh1 = qh.y;
            float4 lo0 = float4(float((q0.x & 0xF) | (((qh0 >> (sh + 0)) & 1) << 4)), float((q0.y & 0xF) | (((qh0 >> (sh + 1)) & 1) << 4)),
                                float((q0.z & 0xF) | (((qh0 >> (sh + 2)) & 1) << 4)), float((q0.w & 0xF) | (((qh0 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi0 = float4(float((q0.x >> 4) | (((qh0 >> (sh + 16)) & 1) << 4)), float((q0.y >> 4) | (((qh0 >> (sh + 17)) & 1) << 4)),
                                float((q0.z >> 4) | (((qh0 >> (sh + 18)) & 1) << 4)), float((q0.w >> 4) | (((qh0 >> (sh + 19)) & 1) << 4))) - 16.f;
            float4 lo1 = float4(float((q1.x & 0xF) | (((qh1 >> (sh + 0)) & 1) << 4)), float((q1.y & 0xF) | (((qh1 >> (sh + 1)) & 1) << 4)),
                                float((q1.z & 0xF) | (((qh1 >> (sh + 2)) & 1) << 4)), float((q1.w & 0xF) | (((qh1 >> (sh + 3)) & 1) << 4))) - 16.f;
            float4 hi1 = float4(float((q1.x >> 4) | (((qh1 >> (sh + 16)) & 1) << 4)), float((q1.y >> 4) | (((qh1 >> (sh + 17)) & 1) << 4)),
                                float((q1.z >> 4) | (((qh1 >> (sh + 18)) & 1) << 4)), float((q1.w >> 4) | (((qh1 >> (sh + 19)) & 1) << 4))) - 16.f;
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                if (i >= m) break;
                device const float *xs = act + asgn[i] * p.ff;
                float4 xl = *(device const float4 *)(xs + ib * 32 + sh);
                float4 xh = *(device const float4 *)(xs + ib * 32 + 16 + sh);
                acc0[i] += float(dd.x) * (dot(lo0, xl) + dot(hi0, xh));
                acc1[i] += float(dd.y) * (dot(lo1, xl) + dot(hi1, xh));
            }
        }
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (i >= m) break;
            float s0 = simd_sum(acc0[i]), s1 = simd_sum(acc1[i]);
            if (lane == 0) { z[asgn[i] * H + row0] = s0; z[asgn[i] * H + row0 + 1] = s1; }
        }
    }
}

// ================================================================ TQ1_5 (FWHT-128 + L=9 circular shift-register trellis, 1.625 bpw)
// Canonical antipodal FP16 LUT (256 x half2 = 1024 B, exact bits from training_data/track_b/luts/tq15_L9.npz).
// Index in [0..511]: idx < 256 -> +LUT[idx], idx >= 256 -> -LUT[idx - 256].
constant ushort2 TQ15_LUT_U16[256] = {
    {0xbe3du,0x342du}, {0xb40bu,0xbd53u}, {0x3b82u,0xaeccu}, {0xa36au,0x35a9u}, {0x3605u,0x3c87u}, {0xb877u,0x3b9eu}, {0xb4c3u,0xb3f5u}, {0x3cd9u,0xba3bu},
    {0xb312u,0x3d5fu}, {0x3a5fu,0xbbdbu}, {0x3843u,0x3232u}, {0x3ee2u,0x3808u}, {0xbe82u,0xb69bu}, {0xb6fcu,0xac39u}, {0xbd23u,0x3af5u}, {0xb690u,0xbdf7u},
    {0xbce4u,0xb992u}, {0x3190u,0xb56au}, {0x3db4u,0xb44au}, {0xb82cu,0x3f37u}, {0xb90du,0x3877u}, {0x38cfu,0xbd48u}, {0x3848u,0x3befu}, {0xb932u,0xbfddu},
    {0x3900u,0xc046u}, {0xb829u,0x341bu}, {0xbd03u,0x3a4fu}, {0x32c7u,0xb9f4u}, {0xb1c7u,0xb70du}, {0x3706u,0x3a9au}, {0x3cd0u,0xb90cu}, {0xbc1du,0xb958u},
    {0x3e66u,0xb808u}, {0x3f6du,0x3c71u}, {0x3276u,0xb836u}, {0xbc1eu,0xb13au}, {0xbca5u,0xbcffu}, {0xb974u,0x37efu}, {0x37e8u,0xbe84u}, {0x347au,0x38c2u},
    {0x368fu,0xab9fu}, {0xace8u,0x3bc4u}, {0xbb38u,0xb62cu}, {0xa7fau,0xbd10u}, {0xb4bfu,0x38acu}, {0xbd03u,0x3d65u}, {0x3cf1u,0x391fu}, {0x342fu,0x403eu},
    {0x3212u,0x380fu}, {0xb940u,0xb522u}, {0xb811u,0x3c0au}, {0x340du,0xbc12u}, {0x3976u,0xb1bdu}, {0x3f45u,0xc027u}, {0x40c4u,0xb4bcu}, {0x3d2fu,0x3b44u},
    {0xbba9u,0x328fu}, {0x3ed1u,0xaf08u}, {0xabdfu,0xb942u}, {0xac5eu,0x3c02u}, {0x32d3u,0xa74bu}, {0x3b44u,0x3d6bu}, {0x3c86u,0xbcd5u}, {0x3ae8u,0x3599u},
    {0x3695u,0xbcc8u}, {0xbe70u,0x3eadu}, {0x3721u,0x3caau}, {0xb9c2u,0xb6a1u}, {0xb75cu,0x38bdu}, {0xbdd3u,0xbd92u}, {0x3df8u,0x308fu}, {0x366au,0xc192u},
    {0xbf70u,0xac7du}, {0xa599u,0xb5f2u}, {0xbd5du,0x3f86u}, {0xbc16u,0x39a9u}, {0xb6f3u,0x2e67u}, {0x2ceeu,0x3ba5u}, {0x3c28u,0x3099u}, {0xad3cu,0xbb84u},
    {0x384cu,0xb79fu}, {0x3cd8u,0x3c9bu}, {0xbd1fu,0xbc92u}, {0xb579u,0xb8aeu}, {0x3db8u,0xafc0u}, {0xb887u,0x25f9u}, {0x3fe5u,0xbd9eu}, {0xaa2eu,0x399eu},
    {0x30f1u,0xb7a2u}, {0x3e2eu,0xbc85u}, {0x3a35u,0x3950u}, {0x315cu,0x31b5u}, {0x37cau,0xbdceu}, {0xbd25u,0xb72eu}, {0xab15u,0x3d27u}, {0xb84au,0x35beu},
    {0xbcf0u,0xb82du}, {0x39e8u,0x38a1u}, {0x394fu,0xc027u}, {0x2891u,0x3e0fu}, {0x3beeu,0x4143u}, {0xb64eu,0xbd7fu}, {0xb542u,0x3513u}, {0x39b0u,0xb7d0u},
    {0xb9a3u,0x3c89u}, {0xba7au,0xb413u}, {0xb29du,0xbec9u}, {0x3b80u,0x2c1eu}, {0x3f26u,0xba38u}, {0x2f31u,0xb832u}, {0x32d0u,0x362cu}, {0x3fa0u,0x3b15u},
    {0xc007u,0x3c83u}, {0x401du,0xaf50u}, {0xbbc3u,0xbdb5u}, {0xbe1fu,0xb81au}, {0xb1afu,0xb9bcu}, {0x3a09u,0xb1aau}, {0xb637u,0x3a94u}, {0xb9cfu,0x313au},
    {0xb52du,0xba63u}, {0x384cu,0xbb46u}, {0x3897u,0x39a1u}, {0x3d6cu,0xbc56u}, {0x3db1u,0x303au}, {0xbc33u,0x3b46u}, {0xb78au,0x30eeu}, {0x2461u,0x3143u},
    {0x380fu,0x3924u}, {0xb8b3u,0x377fu}, {0x39f7u,0xbdd8u}, {0x3c90u,0xb7a5u}, {0x3e29u,0x3cafu}, {0xb66cu,0xb2b5u}, {0xb74du,0xbba5u}, {0xbcaau,0xbde6u},
    {0xb0b1u,0x36c6u}, {0x3bafu,0x33aeu}, {0x3793u,0xba88u}, {0x3989u,0x3cd5u}, {0xb926u,0xbc31u}, {0x3e97u,0xb899u}, {0x9e84u,0xb2a7u}, {0xbc02u,0x31a2u},
    {0x3d88u,0xbcfdu}, {0x3bbdu,0x319bu}, {0x328du,0x36abu}, {0xb9a7u,0x38aau}, {0xaa31u,0xb812u}, {0xb7cdu,0xbc99u}, {0x40bdu,0x3732u}, {0xbd48u,0xafb3u},
    {0x3a58u,0x3e02u}, {0x3581u,0x37f6u}, {0x324eu,0xb6abu}, {0x3d76u,0xad91u}, {0xbc2fu,0x2f85u}, {0x3736u,0xbea3u}, {0xb8bfu,0xc0f0u}, {0xc036u,0xbe7eu},
    {0xb857u,0x3a89u}, {0x2f58u,0xb6a4u}, {0x3910u,0x3dc4u}, {0xbc8au,0x4067u}, {0x3946u,0xaea9u}, {0x3dceu,0x37aeu}, {0xba85u,0xba83u}, {0x412fu,0xbad3u},
    {0x38cfu,0x3d13u}, {0xbc80u,0x3aa2u}, {0xb1feu,0x36a5u}, {0x3b87u,0xbb36u}, {0x3926u,0x3076u}, {0xc0bau,0x1601u}, {0x2e28u,0xbea9u}, {0xb881u,0xb8edu},
    {0x3dfdu,0x34dau}, {0xbca1u,0x396du}, {0x381bu,0x305bu}, {0xb803u,0x28dfu}, {0xb8a4u,0x3fdcu}, {0xa426u,0x3c9bu}, {0xb44fu,0xb993u}, {0x39efu,0xbc71u},
    {0xba8cu,0xbeffu}, {0x388du,0x3c0fu}, {0xc02fu,0xa940u}, {0xbc8au,0xb91du}, {0xb95eu,0x3494u}, {0x33d8u,0x33ddu}, {0x401fu,0x3b08u}, {0x348cu,0xbc85u},
    {0xb61fu,0x32bcu}, {0xbc88u,0xb7e4u}, {0x3631u,0x3662u}, {0xb706u,0xbe73u}, {0x3d30u,0xb290u}, {0xbf65u,0x390bu}, {0xb891u,0x3d6au}, {0x2e5au,0xb8ebu},
    {0xbaf3u,0xba03u}, {0xbfa5u,0xbf78u}, {0xb25eu,0xbec1u}, {0x29c9u,0xb4f4u}, {0xb8a5u,0x3b95u}, {0x31dau,0x4010u}, {0x3957u,0x3b68u}, {0x3ca7u,0xbe07u},
    {0x358eu,0x3496u}, {0x39a0u,0x4019u}, {0xb61cu,0x3983u}, {0xbd7fu,0xbba5u}, {0x3c37u,0x3a0cu}, {0xbd4fu,0x3469u}, {0xb4c3u,0xb67cu}, {0xbb3cu,0x3e45u},
    {0x3c02u,0x31b8u}, {0x32a0u,0x3deau}, {0x402cu,0x3821u}, {0x38fau,0xbe5eu}, {0x3e10u,0x3f00u}, {0x36a9u,0xb681u}, {0xb810u,0x2997u}, {0x407du,0xbb3eu},
    {0xb526u,0xaf9eu}, {0x3cfbu,0xb926u}, {0x39d4u,0x3483u}, {0xb514u,0x39a1u}, {0x3172u,0xbdc7u}, {0xac62u,0xb863u}, {0xbdfbu,0x32cfu}, {0xbcb1u,0xbb9cu},
    {0x3e2bu,0x2536u}, {0x37e3u,0x3f34u}, {0x3ad5u,0xbc10u}, {0xb36eu,0xb167u}, {0xbc4bu,0xbcd5u}, {0xbc50u,0xb0e6u}, {0xb9e3u,0x39ddu}, {0x35a3u,0xae89u},
    {0xba21u,0x3902u}, {0x3170u,0xbb23u}, {0xb61du,0x4068u}, {0xad51u,0xc077u}, {0x3e46u,0xba79u}, {0xb754u,0xb52du}, {0x3c2bu,0x3662u}, {0x3345u,0x39fdu},
    {0xbbfeu,0x3d38u}, {0x36c1u,0xaca3u}, {0x3d90u,0x3f52u}, {0xb79cu,0x308au}, {0x3529u,0x3c2cu}, {0x4143u,0x38e5u}, {0x259bu,0xbcb5u}, {0x3de1u,0xb6b1u}
};

inline half4 tq15_unpack4_tg512(threadgroup const uint *tg_lut, uint win12) {
    return half4(as_type<half2>(tg_lut[win12 >> 3u]), as_type<half2>(tg_lut[win12 & 0x1FFu]));
}

// Exact normalized Sylvester FWHT-128 in registers across 1 SIMD group (32 lanes x float4 = 128 floats).
inline float4 fwht128_sg(float4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (uint m = 1u; m <= 16u; m <<= 1) {
        float4 o = simd_shuffle_xor(v, ushort(m));
        v = (lane & m) ? (o - v) : (v + o);
    }
    return v * 0.08838834764831845f; // 1 / sqrt(128)
}

// In-place FWHT-128 across rows for prefill (grid = (nblocks, nrows), threads = 32).
kernel void fwht128_rows(device float *buf [[buffer(0)]], constant uint &stride [[buffer(1)]],
                         uint2 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device float4 *p = (device float4 *)(buf + ulong(tgp.y) * stride + tgp.x * 128u);
    p[lane] = fwht128_sg(p[lane], lane);
}

// ================================================================ T3 dense format (FWHT-128 + circular trellis, 3.125 bpw)
// Each step of six bits picks a pair of weights, using the four newest bits of the step before as state. The table is
// antipodal: index i >= 512 is -LUT[i - 512]. Columns are scaled by activation size before the transform, so a tensor
// starts with its cols inverse scales (float), followed by units of four rows by 128 columns.
constant ushort2 T3_LUT_U16[512] = {
    {0xaa6fu,0xb331u}, {0x38eau,0x2becu}, {0xb894u,0x38b3u}, {0x3e7bu,0x3ce5u}, {0xba01u,0xbe17u}, {0xb7b2u,0x3283u}, {0xc0a5u,0xb44bu}, {0xbd6bu,0xbbadu},
    {0xb70bu,0xb84du}, {0x3b76u,0x3cb0u}, {0xafdau,0x3e49u}, {0xb95cu,0x3a27u}, {0x3c02u,0xad87u}, {0xbc1fu,0xbabcu}, {0xbac7u,0x32e1u}, {0xbbbbu,0xb475u},
    {0xb0dfu,0x3834u}, {0x3118u,0x35b9u}, {0xb918u,0xb503u}, {0x3ccdu,0x3f97u}, {0xbef2u,0x3e5eu}, {0x3c69u,0x38b4u}, {0x337au,0xb114u}, {0x3f41u,0x4092u},
    {0x4089u,0x3d24u}, {0x37c5u,0xbdc4u}, {0x364du,0x3a7eu}, {0xbcc5u,0x3553u}, {0x3728u,0x3767u}, {0xbe99u,0xb6f3u}, {0xb240u,0xbe3au}, {0x4028u,0xb9b1u},
    {0x3843u,0xb626u}, {0x3fcbu,0x3a67u}, {0x389eu,0xc068u}, {0xafceu,0x3a11u}, {0x3babu,0xb922u}, {0x3eccu,0xbe17u}, {0xb4ccu,0x3c59u}, {0x9f2du,0x4036u},
    {0x3459u,0xb9a6u}, {0xb79bu,0xbc52u}, {0xbd30u,0x39fbu}, {0x3733u,0x3ed7u}, {0xbb28u,0x401bu}, {0xb8c3u,0x3f04u}, {0xb987u,0xba1fu}, {0x31edu,0x3ca8u},
    {0x2d0au,0xbc5fu}, {0xbe73u,0xbefau}, {0x38eau,0x3d00u}, {0xaf97u,0xbcb1u}, {0x3bdau,0xbe6bu}, {0xba07u,0x3c95u}, {0xc135u,0x38b9u}, {0xb57bu,0xafc7u},
    {0xae7du,0x309fu}, {0x3933u,0xbb89u}, {0x3dd7u,0x3a5cu}, {0x3d08u,0x3dd7u}, {0x3b74u,0x3b21u}, {0x30ccu,0xbea6u}, {0xae4au,0xb94du}, {0xbedbu,0x3456u},
    {0xba66u,0xbc62u}, {0xbcc3u,0x3816u}, {0x32b8u,0x3e41u}, {0x2e19u,0x3ba4u}, {0x3e1bu,0x3cc7u}, {0xc114u,0x3ddcu}, {0x3685u,0x3990u}, {0x3198u,0x3807u},
    {0x3499u,0xb5b5u}, {0xc056u,0x34eau}, {0xbba8u,0x3c89u}, {0xb11du,0xa89eu}, {0xbaebu,0xb432u}, {0xb0c3u,0xbf5fu}, {0x31c5u,0x3425u}, {0xbf38u,0xc1c8u},
    {0x378fu,0xb98du}, {0xb72eu,0xb4b4u}, {0x40bcu,0xafa9u}, {0x3500u,0xbf20u}, {0x408eu,0x3a10u}, {0x3c56u,0x308fu}, {0x3b59u,0x3826u}, {0x3981u,0x282au},
    {0xbe51u,0x3ce4u}, {0xbfa6u,0xb6a1u}, {0xb186u,0xbcc7u}, {0x386fu,0xb435u}, {0xb5c1u,0x34dbu}, {0xb689u,0x3d1bu}, {0x325fu,0xbaccu}, {0xc079u,0xbea3u},
    {0x3d8eu,0xaec9u}, {0xab20u,0x3ff1u}, {0xbd32u,0xb7d8u}, {0xb76du,0x38e2u}, {0xba92u,0xb8b9u}, {0xbef7u,0x38e3u}, {0x3a4cu,0xb5f4u}, {0x3612u,0xbd00u},
    {0xba34u,0x3f65u}, {0x342fu,0x4166u}, {0xb9fbu,0x346au}, {0xb192u,0x3a47u}, {0xad16u,0xb624u}, {0xbd52u,0x426eu}, {0xa958u,0xc0ceu}, {0xb899u,0x3b57u},
    {0xb546u,0x3ecbu}, {0x3c01u,0xb50fu}, {0xb3f5u,0xba0cu}, {0xb95eu,0xbf81u}, {0x3d34u,0x402du}, {0xbe00u,0xbe16u}, {0xbf04u,0xbbe8u}, {0xc2bbu,0xbdc8u},
    {0x3e32u,0xb830u}, {0x3c42u,0xbafdu}, {0x3f17u,0x2e31u}, {0xb693u,0x4168u}, {0xb50bu,0xbd62u}, {0x34fdu,0x2a5fu}, {0x3bedu,0xbe2du}, {0x39aeu,0x3c32u},
    {0xbad8u,0x3697u}, {0xba33u,0x4168u}, {0xba8du,0xba32u}, {0xbd90u,0xb838u}, {0xaa3bu,0x3bdcu}, {0xb8f3u,0xa814u}, {0xbf34u,0xbd53u}, {0x4174u,0x3b02u},
    {0xb7c8u,0xbd65u}, {0xbd43u,0xafd1u}, {0x2faeu,0xbcd3u}, {0xbcf3u,0x3e4cu}, {0x3981u,0xb712u}, {0xb72cu,0xb837u}, {0xc26cu,0x3258u}, {0xbcefu,0xbcbau},
    {0xb80fu,0x3bf9u}, {0xbc0cu,0xbf4bu}, {0x371eu,0x39feu}, {0xbce7u,0x3a38u}, {0xb5b9u,0x37b9u}, {0xbdfbu,0x3c40u}, {0x3d00u,0x3aceu}, {0x3561u,0xc29bu},
    {0x345bu,0x30e7u}, {0xb159u,0xb8d6u}, {0x2c7eu,0x37d7u}, {0xb650u,0xb411u}, {0x3deeu,0xbcc6u}, {0x3c46u,0x3220u}, {0xba68u,0xb4b4u}, {0xbbd4u,0x3b7cu},
    {0x3a47u,0xb9e2u}, {0xbedbu,0x3693u}, {0x3cf9u,0xb095u}, {0x3938u,0xb1dbu}, {0x2926u,0xb277u}, {0x3714u,0xbe6eu}, {0x38d1u,0x3190u}, {0x320eu,0xb0beu},
    {0x3930u,0xbc88u}, {0x3cf2u,0xbee5u}, {0xbc55u,0x35b9u}, {0x3e6au,0x354eu}, {0xb2f2u,0xbfd9u}, {0xb236u,0x306cu}, {0x3ffdu,0x39d6u}, {0xbffcu,0x3fb6u},
    {0xb49du,0xbc31u}, {0x3f20u,0xa84bu}, {0xb6fcu,0x325au}, {0x3c2bu,0x3d3bu}, {0xbdd2u,0x40e2u}, {0x3cc6u,0xb916u}, {0xbad6u,0xbc71u}, {0x318du,0xbadcu},
    {0xba1cu,0x3ddcu}, {0x3615u,0xb8e8u}, {0x3849u,0x3e2du}, {0xbc22u,0xb82eu}, {0x3a44u,0x3898u}, {0x352bu,0x3cabu}, {0xbe2fu,0xbfc1u}, {0xba71u,0x2c52u},
    {0xb94fu,0xb96du}, {0xbc81u,0xbaa4u}, {0xbc7bu,0x3950u}, {0x3a69u,0xb77bu}, {0xaedfu,0xb920u}, {0x35b0u,0x2cdfu}, {0x3fcbu,0xbd91u}, {0x3895u,0x36b6u},
    {0xb89du,0x386eu}, {0xc006u,0x413bu}, {0xbf59u,0x3c2fu}, {0xbab7u,0x3ccfu}, {0xb1afu,0x32f5u}, {0x33bau,0x3b93u}, {0xb419u,0xc1ebu}, {0xbb68u,0x3829u},
    {0xb684u,0x3b88u}, {0x3d02u,0xae82u}, {0xbd8au,0x4014u}, {0x3dd2u,0xb7c3u}, {0x40deu,0xb4dfu}, {0xbddfu,0xb55du}, {0x3cd4u,0xbcb9u}, {0x401bu,0xbaa2u},
    {0x3bdau,0x3b46u}, {0xa865u,0x3d0fu}, {0xc086u,0x3ec9u}, {0x2d4du,0xb619u}, {0x399cu,0x3c7au}, {0x3c01u,0x40bau}, {0x3cb8u,0x3e1bu}, {0xb82cu,0xb1a4u},
    {0x364du,0xb254u}, {0x377bu,0x3a67u}, {0x39cfu,0xadcdu}, {0xb865u,0xbc63u}, {0xb880u,0x3d91u}, {0xb3f4u,0x3be1u}, {0xbd68u,0xc09bu}, {0xbcf3u,0x3c34u},
    {0x3c34u,0x2ee8u}, {0xbad0u,0xb0ceu}, {0xb27bu,0xac31u}, {0xc15bu,0xb8a1u}, {0xb30fu,0x3ef7u}, {0x38cfu,0x3dbdu}, {0xb6cfu,0xb79au}, {0xc296u,0x3c4du},
    {0x36d7u,0x3f13u}, {0xb809u,0x35ddu}, {0xbcceu,0xbcc8u}, {0xbbe3u,0xb6f0u}, {0x3f19u,0xacc8u}, {0xbb5du,0x31c1u}, {0x303bu,0xba31u}, {0x3c15u,0xbf68u},
    {0xa367u,0x3a38u}, {0xbe8eu,0x3923u}, {0x3d3eu,0x377bu}, {0xbfddu,0xbd09u}, {0x3e1fu,0x3351u}, {0xa8f6u,0x379fu}, {0x386eu,0xbc63u}, {0x2effu,0x30e4u},
    {0xb93du,0xb08fu}, {0x3fb3u,0xbc11u}, {0x4105u,0x4070u}, {0xbf6au,0xb57du}, {0x3770u,0xbb79u}, {0xb963u,0xb5cau}, {0x373au,0xb877u}, {0x406eu,0x366au},
    {0xb472u,0x3df9u}, {0x3abbu,0x3923u}, {0xb828u,0x4006u}, {0x3ac9u,0xb78fu}, {0xbf82u,0x3830u}, {0xbf8eu,0xbf60u}, {0xb7d6u,0x318fu}, {0x3ee3u,0x3972u},
    {0x3b76u,0xbe24u}, {0xaf7bu,0x220bu}, {0x3bbdu,0x32e8u}, {0x3a51u,0xbb6eu}, {0x3797u,0x34b8u}, {0xbde7u,0x2ff1u}, {0xb359u,0xc089u}, {0x3d84u,0xb67au},
    {0xbb7du,0xb907u}, {0x307fu,0x3ec9u}, {0xb4d1u,0x3741u}, {0x3e07u,0x3b18u}, {0x3d68u,0xb9c5u}, {0x39aeu,0xb070u}, {0x3c28u,0xbbb7u}, {0xba95u,0x3df0u},
    {0xaba1u,0xb30du}, {0x24b0u,0xbc17u}, {0x3d95u,0xbd75u}, {0xaed9u,0x3583u}, {0xb573u,0xbd05u}, {0xba22u,0x3922u}, {0xbd1cu,0x3987u}, {0xbfacu,0xbc08u},
    {0xab4du,0xbe77u}, {0x3504u,0x2bf2u}, {0xbc44u,0xbe49u}, {0xc04bu,0x2cb1u}, {0xbda7u,0xbd18u}, {0xb387u,0x4122u}, {0x33bbu,0x3c1du}, {0x33adu,0x38eau},
    {0xbd48u,0xb924u}, {0x34efu,0xb4dfu}, {0xa58au,0xb8a5u}, {0xb83bu,0xb9e1u}, {0xc152u,0xbd6bu}, {0x3812u,0x3e5fu}, {0x3f6du,0xb2deu}, {0x3c36u,0x3cc8u},
    {0xba13u,0xbfffu}, {0x355eu,0xc023u}, {0xb60cu,0x3bb4u}, {0xbc86u,0xad07u}, {0x3ce0u,0x35c1u}, {0x3921u,0x3b17u}, {0x3e4eu,0x2e2fu}, {0x3c89u,0xb2b8u},
    {0xbb0du,0x2aa1u}, {0xba13u,0xb809u}, {0xb9afu,0xc14au}, {0x31a9u,0xbd77u}, {0xaf3du,0x3e4eu}, {0xb42au,0xb8cdu}, {0x3eaau,0x38fau}, {0x3b4au,0xb560u},
    {0x3c56u,0xbc53u}, {0xb9e3u,0x37bfu}, {0xb8a3u,0x39b9u}, {0x4179u,0xc047u}, {0xbb68u,0x3ab5u}, {0xb463u,0x3c61u}, {0xbd22u,0x33f0u}, {0xb461u,0x2f8cu},
    {0x37dcu,0xbd72u}, {0xbc54u,0x3d79u}, {0x312au,0x241au}, {0x3091u,0x3676u}, {0xbc90u,0xbac3u}, {0x4010u,0x31d7u}, {0x3b4cu,0xb9d3u}, {0x3de1u,0x3010u},
    {0x370eu,0x3af2u}, {0xbb39u,0xbf7au}, {0xbb62u,0x400au}, {0x3ebdu,0xb470u}, {0xb173u,0x39ddu}, {0xb2ddu,0xbd9cu}, {0x3c72u,0x3b15u}, {0xc150u,0x25c2u},
    {0x3393u,0x3936u}, {0x383du,0xbb71u}, {0xb41au,0x3610u}, {0xb405u,0xb331u}, {0x3e69u,0xbbc3u}, {0xb2e6u,0xc02bu}, {0x37e0u,0x3c88u}, {0x390cu,0x3e37u},
    {0x38d6u,0x3362u}, {0x3824u,0xafcau}, {0x3d7cu,0xb463u}, {0xbdbdu,0x3b74u}, {0x409au,0xbc9bu}, {0x2982u,0xba76u}, {0xb89fu,0xaf97u}, {0xbd4cu,0xb754u},
    {0xbf64u,0xb904u}, {0xba63u,0xbcd8u}, {0xbfb9u,0x3cd8u}, {0x38c4u,0xc0b9u}, {0xb764u,0xbb52u}, {0xbbbfu,0xbda9u}, {0x3bf6u,0x2c51u}, {0x3b4cu,0x3817u},
    {0x3e25u,0xbf60u}, {0x3f5au,0x3df3u}, {0x368fu,0x40c6u}, {0x2a60u,0x3d44u}, {0xb8bbu,0x3d16u}, {0x37a9u,0xb728u}, {0x405fu,0xb7beu}, {0x2f71u,0xb6a6u},
    {0xbc38u,0x37d5u}, {0x3c5eu,0x34ecu}, {0xc135u,0x3c3du}, {0xb494u,0xbe57u}, {0x38a8u,0x38a4u}, {0xbc3eu,0x40f2u}, {0xbd5fu,0xbe95u}, {0xbdaau,0x3e72u},
    {0xb149u,0xb8beu}, {0x2c5eu,0xbb32u}, {0xbb8bu,0xbb9du}, {0x3a3bu,0x3d96u}, {0xbcffu,0x356au}, {0x3b06u,0xbd5au}, {0xb98eu,0xbd33u}, {0xbebcu,0xac7du},
    {0xbbdeu,0x3c38u}, {0x30afu,0x3924u}, {0xae06u,0xbca2u}, {0xababu,0x2122u}, {0xb9e9u,0x3480u}, {0x3c56u,0xb452u}, {0x3f3bu,0xba80u}, {0x3869u,0xb724u},
    {0x3356u,0xbcf7u}, {0x3dbbu,0x391eu}, {0x3d8du,0xbd9bu}, {0xb87au,0xbb86u}, {0xb561u,0xba95u}, {0xab9fu,0xb43bu}, {0x322eu,0xb80cu}, {0xb22du,0x3d3bu},
    {0xbc51u,0xb58du}, {0xb514u,0x3a70u}, {0x33a9u,0x3443u}, {0xbcd4u,0x9d2eu}, {0xbdefu,0x38fcu}, {0xac40u,0x33d5u}, {0xb974u,0x3df3u}, {0x394au,0x3b3au},
    {0x4011u,0xa94au}, {0x3e11u,0xb324u}, {0x3751u,0x352eu}, {0x3225u,0x3b6eu}, {0xb631u,0xaa88u}, {0x3786u,0x3fe4u}, {0xba4cu,0xc05fu}, {0xb809u,0x34bfu},
    {0x34f6u,0x9ec3u}, {0x3deeu,0x3c0du}, {0x3704u,0xbadfu}, {0xb816u,0xb701u}, {0x3163u,0xbfa7u}, {0xb959u,0xb91au}, {0xb435u,0xb4dcu}, {0x3b38u,0xba57u},
    {0xb913u,0x3a20u}, {0xb0deu,0x3842u}, {0x3b5bu,0x3878u}, {0x3557u,0xb391u}, {0x3994u,0x2078u}, {0xb9aau,0xb303u}, {0xbdffu,0xbb05u}, {0xc07cu,0xb88du},
    {0x3e05u,0xb9fcu}, {0x3adeu,0xafadu}, {0xbb17u,0x3ccfu}, {0x3c4cu,0xc01fu}, {0x3c85u,0xbce7u}, {0x3080u,0x3af5u}, {0xae8au,0x3d5fu}, {0x38d0u,0xbf1au},
    {0xbbefu,0x3839u}, {0xb757u,0xb89au}, {0x3a3au,0x34fau}, {0xba7eu,0x2c2cu}, {0xbaa2u,0xbea5u}, {0xbd8au,0x35efu}, {0xacceu,0x1d5cu}, {0xbd4du,0xa749u},
    {0xbd0fu,0xbce5u}, {0xb1aeu,0xbe06u}, {0x39e3u,0x42d9u}, {0x384cu,0xbc9au}, {0xb88du,0xc069u}, {0xb624u,0x381du}, {0x39a9u,0xbbbdu}, {0x346au,0x3ceau},
    {0x408au,0xb9f3u}, {0xbbbeu,0x3438u}, {0xc28au,0xb7f5u}, {0xb479u,0xb822u}, {0xc009u,0xb29eu}, {0xba64u,0x3a13u}, {0xbc79u,0xb786u}, {0xb396u,0x399au},
    {0xc158u,0xb261u}, {0x3bd8u,0xb9d0u}, {0xbf7fu,0x3729u}, {0x3655u,0xac27u}, {0xbe4bu,0xb87bu}, {0xb814u,0xbc49u}, {0xc096u,0xbbc8u}, {0x2e0fu,0xb800u},
    {0xa44eu,0x35e9u}, {0x3c90u,0x418eu}, {0x3844u,0xbdb6u}, {0xc1ceu,0x3836u}, {0x2dd8u,0xbc93u}, {0x363eu,0xba1fu}, {0x38beu,0xb7edu}, {0x340du,0xc055u},
    {0xb61du,0xb403u}, {0xbea6u,0x4020u}, {0xb877u,0x3f13u}, {0xba1cu,0xb13au}, {0x3d4fu,0x2f85u}, {0x34aau,0x35e6u}, {0xbe0fu,0xb10bu}, {0xbc4au,0xaf18u},
    {0xb84eu,0x2daeu}, {0x2970u,0xb2b5u}, {0xaa44u,0xbabcu}, {0xbb5fu,0xbb6au}, {0x3d1bu,0x3a2du}, {0x3bc3u,0x3e4du}, {0xbdb5u,0x3b94u}, {0xb9bbu,0xb89au}
};
struct t3_unit { half4 d; ushort4 b[24]; };
// S2: plain 2-bit codes, value = d * (2 * code - 3). Same column scales, rotation and row grouping as T3, 2.125 bpw.
// Weight j of a row's 128 sits in bits 2 * (j % 8) of half-word j / 8. tools/train_dense_2bit.py trains the weights.
struct s2_unit { half4 d; ushort4 b[16]; };

struct T3PREP { uint stride[3]; uint cols, slot; };
// Scale and transform the distinct inputs of a matmul in one dispatch: grid = (cols / 128, tokens, inputs).
template <typename V>
kernel void t3_prepare_t(device const float4 *x0 [[buffer(0)]], device const float4 *x1 [[buffer(1)]],
                         device const float4 *x2 [[buffer(2)]], device V *out [[buffer(3)]],
                         device const float4 *s0 [[buffer(4)]], device const float4 *s1 [[buffer(5)]],
                         device const float4 *s2 [[buffer(6)]], constant T3PREP &p [[buffer(7)]],
                         uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint c = g.x * 32u + lane;
    device const float4 *x = g.z == 0 ? x0 : g.z == 1 ? x1 : x2, *s = g.z == 0 ? s0 : g.z == 1 ? s1 : s2;
    out[g.z * p.slot + g.y * (p.cols / 4u) + c] = V(fwht128_sg(x[g.y * (p.stride[g.z] / 4u) + c] * s[c], lane));
}
#define T3_PREPARE(name, V) \
    template [[host_name(name)]] kernel void t3_prepare_t<V>(device const float4 *, device const float4 *, device const float4 *, \
        device V *, device const float4 *, device const float4 *, device const float4 *, constant T3PREP &, uint3, uint);
T3_PREPARE("t3_prepare", half4)
T3_PREPARE("t3_prepare_f32", float4)
#undef T3_PREPARE

// M tokens against NU units per simdgroup. Every segment covers a multiple of eight rows, so none is split.
// Sums run in the same order for every M: a row does not depend on how many tokens share the pass.
constant constexpr uint T3_INPUT = 16u * 3072u / 4u;   // half4 per prepared input
struct T3Rows {
    typedef t3_unit U;
    static constant constexpr uint LUT = 1024u;
    threadgroup const uint *lut; uint h0, h1, sh;
    T3Rows(threadgroup const uint *l, uint lane) : lut(l) {
        const uint bit = 12u * (31u - lane);
        h0 = bit >> 4; h1 = h0 == 23u ? 0u : h0 + 1u; sh = bit & 15u;
    }
    static void fill(threadgroup uint *lut, uint t, uint threads) {   // together they must write every entry
        for (uint i = t; i < 512u; i += threads) {
            uint v = as_type<uint>(T3_LUT_U16[i]);
            lut[i] = v; lut[i + 512u] = v ^ 0x80008000u;
        }
    }
    void get(device const t3_unit &w, thread half4 &w0, thread half4 &w1, thread half4 &w2, thread half4 &w3) const {
        uint4 c = (uint4(w.b[h0]) | (uint4(w.b[h1]) << 16u)) >> sh, a = (c >> 6u) & 1023u, b = c & 1023u;
        w0 = half4(as_type<half2>(lut[a.x]), as_type<half2>(lut[b.x]));
        w1 = half4(as_type<half2>(lut[a.y]), as_type<half2>(lut[b.y]));
        w2 = half4(as_type<half2>(lut[a.z]), as_type<half2>(lut[b.z]));
        w3 = half4(as_type<half2>(lut[a.w]), as_type<half2>(lut[b.w]));
    }
};
// Four 2-bit codes in a byte to {-3,-1,1,3}: the bits of the half 1024 + 2 * code, minus 1027.
inline half4 s2_values(uint c) {
    return as_type<half4>(((ulong(c) * 0x0000080020008002ULL) & 0x0006000600060006ULL) | 0x6400640064006400ULL) - 1027.h;
}
struct S2Rows {
    typedef s2_unit U;
    static constant constexpr uint LUT = 1u;
    uint h, sh;
    S2Rows(threadgroup const uint *, uint lane) : h(lane >> 1), sh((lane & 1u) * 8u) {}
    static void fill(threadgroup uint *, uint, uint) {}
    void get(device const s2_unit &w, thread half4 &w0, thread half4 &w1, thread half4 &w2, thread half4 &w3) const {
        uint4 c = (uint4(w.b[h]) >> sh) & 255u;
        w0 = s2_values(c.x); w1 = s2_values(c.y); w2 = s2_values(c.z); w3 = s2_values(c.w);
    }
};
#ifdef INK_WIDE_GPU
#define ROT_NU1 1
#define ROT_SGS 4u
#else
#define ROT_NU1 2
#define ROT_SGS 8u
#endif
template <typename ROWS, uint M, uint NU>
kernel void rot_mv_t(device const char *Rp [[buffer(0)]], device const half4 *xh [[buffer(1)]],
                    device float *y [[buffer(4)]], device float *state [[buffer(5)]],
                    device const float *resid [[buffer(6)]], device float *yout [[buffer(7)]],
                    constant MVSB &p [[buffer(8)]], device float *hist [[buffer(9)]],
                    device const char *Wall [[buffer(10)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint lut[ROWS::LUT];
    if (ROWS::LUT > 1u) {
        ROWS::fill(lut, sg * 32u + lane, ROT_SGS * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint r0 = (tg * ROT_SGS + sg) * (NU * 4u);
    if (r0 >= p.total_rows) return;
    uint k = 0;
    while (k + 1 < p.nseg && r0 >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = r0 - s.row0, nb = p.cols >> 7, xts = p.cols >> 2;
    const ROWS rows(lut, lane);
    device const typename ROWS::U *u = (device const typename ROWS::U *)(Rp + s.w_off) + (local0 >> 2) * nb;
    device const half4 *xs = xh + s.in * T3_INPUT + lane;
    float4 acc[NU * M];
    #pragma unroll
    for (uint i = 0; i < NU * M; i++) acc[i] = 0.f;
    for (uint sb = 0; sb < nb; sb++) {
        half4 xv[M];
        #pragma unroll
        for (uint t = 0; t < M; t++) xv[t] = xs[t * xts + sb * 32u];
        #pragma unroll
        for (uint n = 0; n < NU; n++) {
            device const typename ROWS::U &w = u[n * nb + sb];
            float4 d = float4(w.d);
            half4 w0, w1, w2, w3;
            rows.get(w, w0, w1, w2, w3);
            #pragma unroll
            for (uint t = 0; t < M; t++)
                acc[n * M + t] += d * float4(half4(dot(w0, xv[t]), dot(w1, xv[t]), dot(w2, xv[t]), dot(w3, xv[t])));
        }
    }
    #pragma unroll
    for (uint n = 0; n < NU; n++) {
        float v[M];
        #pragma unroll
        for (uint t = 0; t < M; t++) v[t] = simd_sum(acc[n * M + t])[lane & 3u];
        if (lane >= 4u) continue;
        uint row = local0 + n * 4u + lane;
        if (p.ep == 0) {
            for (uint t = 0; t < M; t++) y[t * p.yts + s.out_off + row] = v[t];
            continue;
        }
        device const float *cw = (device const float *)(Wall + p.ep_conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        const bool keep = p.pad != 0;   // batches also record the history that trees branch from
        if (keep) { hist[row] = s0; hist[H + row] = s1; hist[2 * H + row] = s2; }
        for (uint t = 0; t < M; t++) {
            float c;
            if (p.is_tree) {
                uint ap = p.anc[t];
                c = cw[0] * hist[(ap & 0xFFu) * H + row] + cw[1] * hist[((ap >> 8) & 0xFFu) * H + row] +
                    cw[2] * hist[((ap >> 16) & 0xFFu) * H + row] + cw[3] * v[t];
            } else {
                c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * v[t];
                s0 = s1; s1 = s2; s2 = v[t];
            }
            if (keep) hist[(3 + t) * H + row] = v[t];
            float a = (c + v[t]) * p.ep_scale;
            yout[t * H + row] = p.ep == 2 ? resid[t * H + row] + a : a;
        }
        if (!p.is_tree) { state[row] = s0; state[H + row] = s1; state[2 * H + row] = s2; }
    }
}
#define ROT_MV(NAME, ROWS, M, NU) \
    template [[host_name(NAME #M)]] kernel void rot_mv_t<ROWS, M, NU>(device const char *, device const half4 *, device float *, \
        device float *, device const float *, device float *, constant MVSB &, device float *, device const char *, uint, uint, uint);
ROT_MV("t3_mv_", T3Rows, 1, ROT_NU1)
ROT_MV("t3_mv_", T3Rows, 2, 2)
ROT_MV("t3_mv_", T3Rows, 3, 1)
ROT_MV("t3_mv_", T3Rows, 4, 1)
ROT_MV("t3_mv_", T3Rows, 5, 1)
ROT_MV("t3_mv_", T3Rows, 6, 1)
ROT_MV("t3_mv_", T3Rows, 7, 1)
ROT_MV("t3_mv_", T3Rows, 8, 1)
ROT_MV("s2_mv_", S2Rows, 1, ROT_NU1)
ROT_MV("s2_mv_", S2Rows, 2, 2)
ROT_MV("s2_mv_", S2Rows, 3, 1)
ROT_MV("s2_mv_", S2Rows, 4, 1)
ROT_MV("s2_mv_", S2Rows, 5, 1)
ROT_MV("s2_mv_", S2Rows, 6, 1)
ROT_MV("s2_mv_", S2Rows, 7, 1)
ROT_MV("s2_mv_", S2Rows, 8, 1)
#undef ROT_MV

// Pre-compute FWHT-128 into half4 buffer once per visit so batched TQ1_5 MoE needs 0 KB activation TG scratch.
kernel void fwht128_to_half(device const float *src [[buffer(0)]], device half4 *dst [[buffer(1)]],
                            constant uint2 &p [[buffer(2)]], // src_stride_floats, dst_stride_half4
                            uint2 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float4 *sp = (device const float4 *)(src + ulong(tgp.y) * p.x + tgp.x * 128u);
    dst[ulong(tgp.y) * p.y + tgp.x * 32u + lane] = half4(fwht128_sg(sp[lane], lane));
}

// In-place FWHT-128 on MoE activation rows belonging to a GPU tile slice (grid = (9, 32, gn), threads = 32).
kernel void fwht128_act_tiles(device float *act [[buffer(0)]], device const uint *counts [[buffer(1)]],
                              device const uint *lists [[buffer(2)]], device const uint2 *tiles [[buffer(3)]],
                              constant uint &cap [[buffer(4)]],
                              uint3 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint2 tl = tiles[tgp.z];
    uint e = tl.x, s0 = tl.y, t = tgp.y;
    if (s0 + t >= counts[e]) return;
    uint asgn = lists[e * cap + s0 + t];
    device float4 *p = (device float4 *)(act + ulong(asgn) * 1152u + tgp.x * 128u);
    p[lane] = fwht128_sg(p[lane], lane);
}

// Both L=1 kernels use 256 threads and synchronize after staging the LUT and activations.
// Each 12-bit window w selects half pairs w >> 3 and w & 511. Bit 11 only
// changes the first pair's sign, so 2048 entries cover all 4096 windows.
struct tq15_wide_lut { uint4 entries[1024]; };
inline void tq15_wide_init(threadgroup tq15_wide_lut &lut, uint t) {
    // Adjacent windows share their high pair. Advancing by 512 preserves
    // both low pairs, including the antipodal sign selected by bit 8.
    uint j = (2u * t) & 255u;
    uint sign = (t >> 7u) * 0x80008000u;
    uint lo0 = as_type<uint>(TQ15_LUT_U16[j]) ^ sign;
    uint lo1 = as_type<uint>(TQ15_LUT_U16[j + 1u]) ^ sign;
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        uint hi = as_type<uint>(TQ15_LUT_U16[(t >> 2u) + 64u * i]);
        lut.entries[t + 256u * i] = uint4(hi, lo0, hi, lo1);
    }
}
inline half4 tq15_wide_lookup(threadgroup const tq15_wide_lut &lut, uint w) {
    threadgroup const uint2 *pairs = (threadgroup const uint2 *)lut.entries;
    return as_type<half4>(pairs[w & 2047u] ^ uint2((w >> 11u) * 0x80008000u, 0u));
}

#ifdef INK_NEO_TQ15
typedef tq15_wide_lut tq15_decode_lut;
inline void tq15_decode_init(threadgroup tq15_decode_lut &lut, uint t) { tq15_wide_init(lut, t); }
inline half4 tq15_decode_lookup(threadgroup const tq15_decode_lut &lut, uint w) { return tq15_wide_lookup(lut, w); }
#else
struct tq15_decode_lut { uint entries[512]; };
inline void tq15_decode_init(threadgroup tq15_decode_lut &lut, uint t) {
    uint pk = as_type<uint>(TQ15_LUT_U16[t]);
    lut.entries[t] = pk;
    lut.entries[t + 256u] = pk ^ 0x80008000u;
}
inline half4 tq15_decode_lookup(threadgroup const tq15_decode_lut &lut, uint w) {
    return tq15_unpack4_tg512(lut.entries, w);
}
#endif

// Codes of four rows in one 128-column block: 12 half-words per row. Each lane reads the 12 bits at 186 - 6 * lane, which
// always fit in two consecutive half-words (circularly). Sidecars with expert_fmt 2 interleave the rows by half-word, so
// one load serves all four. Format 1 stores each row whole.
#ifdef INK_TQ15_INTERLEAVED
#define TQ15_HALF(r, h) ((h) * 4u + (r))
#else
#define TQ15_HALF(r, h) ((r) * 12u + (h))
#endif
struct tq15_lane {
    uint h0, h1, shift;
    tq15_lane(uint lane) {
        uint bit = 186u - 6u * lane;
        h0 = bit >> 4u; h1 = h0 == 11u ? 0u : h0 + 1u; shift = bit & 15u;
    }
};
inline uint tq15_code(device const ushort *b, uint r, tq15_lane l) {
    return ((uint(b[TQ15_HALF(r, l.h0)]) | (uint(b[TQ15_HALF(r, l.h1)]) << 16u)) >> l.shift) & 0xFFFu;
}
inline uint4 tq15_codes(device const ushort *b, tq15_lane l) {
#ifdef INK_TQ15_INTERLEAVED
    device const ushort4 *q = (device const ushort4 *)b;
    return ((uint4(q[l.h0]) | (uint4(q[l.h1]) << 16u)) >> l.shift) & 0xFFFu;
#else
    return uint4(tq15_code(b, 0u, l), tq15_code(b, 1u, l), tq15_code(b, 2u, l), tq15_code(b, 3u, l));
#endif
}
inline half4 tq15_get(threadgroup const uint *lut, uint w) { return tq15_unpack4_tg512(lut, w); }
inline half4 tq15_get(threadgroup const tq15_wide_lut *lut, uint w) { return tq15_wide_lookup(*lut, w); }
#ifndef INK_NEO_TQ15
inline half4 tq15_get(threadgroup const tq15_decode_lut *lut, uint w) { return tq15_decode_lookup(*lut, w); }
#endif
// Rotated inputs of up to four tokens, staged in threadgroup memory or read from a buffer.
template <uint N> struct tq15_staged {
    threadgroup const half4 (*x)[N]; uint lane;
    half4 operator()(uint t, uint sb) const { return x[t][sb * 32u + lane]; }
};
template <uint N = 4u> struct tq15_rows_in {
    device const half4 *x[N];
    half4 operator()(uint t, uint sb) const { return x[t][sb * 32u]; }
};
// NU units of four rows run together so they share each input load. acc[k * M + t] holds unit k for token t.
template <uint M, uint NU, uint SB, typename U, typename LUT, typename X>
inline void tq15_sum(thread float4 *acc, device const U *u4, LUT lut, X in, tq15_lane tl) {
    for (uint i = 0; i < NU * M; i++) acc[i] = 0.f;
    for (uint sb = 0; sb < SB; sb++) {
        half4 x[M];
        #pragma unroll
        for (uint t = 0; t < M; t++) x[t] = in(t, sb);
        #pragma unroll
        for (uint k = 0; k < NU; k++) {
            float4 d = float4(*(device const half4 *)(u4[k].d[sb]));
            uint4 c = tq15_codes(u4[k].b[sb], tl);
            half4 w0 = tq15_get(lut, c.x), w1 = tq15_get(lut, c.y), w2 = tq15_get(lut, c.z), w3 = tq15_get(lut, c.w);
            #pragma unroll
            for (uint t = 0; t < M; t++)
                acc[k * M + t] += d * float4(half4(dot(w0, x[t]), dot(w1, x[t]), dot(w2, x[t]), dot(w3, x[t])));
        }
    }
}
// Eight gate/up row pairs per simdgroup.
template <uint M, uint NU, typename P, typename LUT, typename X>
inline void tq15_gate_up_rows(device const char *We, constant P &p, device float *act, device const float *lora_gu,
                              LUT lut, X in, thread const uint *asgn, uint j_base, uint lane) {
    device const tq15_gu_unit4 *u4 = (device const tq15_gu_unit4 *)We + (j_base >> 1);
    const tq15_lane tl(lane);
    for (uint u = 0; u < 4u; u += NU) {
        float4 acc[NU * M];
        tq15_sum<M, NU, 18u>(acc, u4 + u, lut, in, tl);
        #pragma unroll
        for (uint i = 0; i < NU * M; i++) {
            float4 v = simd_sum(acc[i]);
            if (lane < 2u) {
                uint a = asgn[i % M], j = j_base + (u + i / M) * 2u + lane;
                float gt = lane == 0u ? v.x : v.y, up = lane == 0u ? v.z : v.w;
                if (p.use_map & 2u) { gt += lora_gu[(a * 2u) * p.ff + j]; up += lora_gu[(a * 2u + 1u) * p.ff + j]; }
                act[a * p.ff + j] = softcap(gt, 4.f) * sigm(gt) * softcap(up, 25.f);
            }
        }
    }
}
// UNITS * 4 down rows per simdgroup.
template <uint M, uint NU, uint UNITS, typename LUT, typename X>
inline void tq15_down_rows(device const char *We, device float *z, LUT lut, X in, thread const uint *asgn, uint row_base, uint lane) {
    device const tq15_dn_unit4 *u4 = (device const tq15_dn_unit4 *)We + (row_base >> 2u);
    const tq15_lane tl(lane);
    for (uint u = 0; u < UNITS; u += NU) {
        float4 acc[NU * M];
        tq15_sum<M, NU, 9u>(acc, u4 + u, lut, in, tl);
        #pragma unroll
        for (uint i = 0; i < NU * M; i++) {
            float4 v = simd_sum(acc[i]);
            if (lane < 4u) z[asgn[i % M] * H + row_base + (u + i / M) * 4u + lane] = v[lane];
        }
    }
}

// Wide-tile L=1 repacked TQ1_5 MoE gate/up: 8 SGs/TG, 4.5 KiB sx plus LUT, grid=(8, FF/64).
kernel void moe_gate_up_tq15_rp(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                                constant uint *slot_map [[buffer(6)]], device const float *lora_gu [[buffer(7)]],
                                uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint slot = tgp.x;
    uint mask = (p.use_map >> 8) & 0xFFu;
    if (mask && !((mask >> slot) & 1u)) return;
    uint j_base = (tgp.y * 32u + sg * 4u) * 2u;
    if (j_base >= p.ff) return;
    threadgroup uint tg_eid;
    threadgroup tq15_decode_lut tg_lut;
    threadgroup half4 sx[576];
    tq15_decode_init(tg_lut, sg * 32u + lane);
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane == slot) tg_eid = ids[slot];
    }
    device const float4 *xp = (device const float4 *)x;
    for (uint sb = sg; sb < 18u; sb += 8u) {
        sx[sb * 32u + lane] = half4(fwht128_sg(xp[sb * 32u + lane], lane));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eid = tg_eid;
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
    tq15_gate_up_rows<1, 4>(We, p, act, lora_gu, &tg_lut, tq15_staged<576>{&sx, lane}, &slot, j_base, lane);
}

// Batched repacked TQ1_5 MoE gate/up (8 SGs/TG = 256 thr, 4 tokens/pass in 18 KB half4 sx + 2 KB tg_lut[512]).
template<uint m>
inline void moe_gate_up_tq15_b_rp_rows(device const char *We, constant MOE &p, device float *act, device const float *lora_gu,
        threadgroup const uint *tg_lut, threadgroup const half4 (*sx)[576],
        thread const uint *asgn, uint j_base, uint lane) {
    tq15_gate_up_rows<m, (m == 1u ? 4u : m == 2u ? 2u : 1u)>(We, p, act, lora_gu, tg_lut, tq15_staged<576>{sx, lane}, asgn, j_base, lane);
}

kernel void moe_gate_up_tq15_b_rp(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                  device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                  device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                  device const uint *active [[buffer(6)]], constant uint &xts [[buffer(7)]],
                                  constant uint *slot_map [[buffer(8)]], device const float *lora_gu [[buffer(9)]],
                                  uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint aidx = tgp.x;
    if (aidx >= active[128]) return;
    uint eid = active[aidx], n = counts[eid];
    device const uint *list = lists + eid * 128;
    uint j_base = (tgp.y * 32u + sg * 4u) * 2u;
    if (j_base >= p.ff) return;
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
    threadgroup uint tg_lut[512];
    threadgroup half4 sx[4][576];
    uint tid = sg * 32u + lane;
    ushort2 lu = TQ15_LUT_U16[tid];
    uint pk = uint(lu.x) | (uint(lu.y) << 16);
    tg_lut[tid] = pk;
    tg_lut[tid + 256u] = pk ^ 0x80008000u;
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4];
        for (uint k = 0; k < m; k++) {
            asgn[k] = list[base + k];
            uint tk = asgn[k] >> 3;
            device const float4 *xkp = (device const float4 *)(x + tk * xts);
            for (uint sb = sg; sb < 18u; sb += 8u) {
                sx[k][sb * 32u + lane] = half4(fwht128_sg(xkp[sb * 32u + lane], lane));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        switch (m) {
            case 1: moe_gate_up_tq15_b_rp_rows<1>(We, p, act, lora_gu, tg_lut, sx, asgn, j_base, lane); break;
            case 2: moe_gate_up_tq15_b_rp_rows<2>(We, p, act, lora_gu, tg_lut, sx, asgn, j_base, lane); break;
            case 3: moe_gate_up_tq15_b_rp_rows<3>(We, p, act, lora_gu, tg_lut, sx, asgn, j_base, lane); break;
            case 4: moe_gate_up_tq15_b_rp_rows<4>(We, p, act, lora_gu, tg_lut, sx, asgn, j_base, lane); break;
        }
        if (base + 4u < n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#ifdef INK_NEO_TQ15
// Pre-FWHT batched TQ1_5 MoE gate/up: 0 KB activation TG scratch + 16 KB tq15_wide_lut (16 KB total, 1 barrier, 4 tokens/pass).
template<uint m>
inline void moe_gate_up_tq15_b_rp_h_rows(device const char *We, constant MOE &p, device float *act, device const float *lora_gu,
        threadgroup const tq15_wide_lut &tg_lut, device const half4 *xh,
        thread const uint *asgn, uint j_base, uint lane) {
    tq15_rows_in<> in;
    for (uint t = 0; t < m; t++) in.x[t] = xh + (asgn[t] >> 3) * 576u + lane;
    tq15_gate_up_rows<m, (m == 1u ? 4u : m == 2u ? 2u : 1u)>(We, p, act, lora_gu, &tg_lut, in, asgn, j_base, lane);
}

kernel void moe_gate_up_tq15_b_rp_h(device const char *W [[buffer(0)]], device const half4 *xh [[buffer(1)]],
                                    device float *act [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                    device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                    device const uint *active [[buffer(6)]], constant uint &xts [[buffer(7)]],
                                    constant uint *slot_map [[buffer(8)]], device const float *lora_gu [[buffer(9)]],
                                    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    (void)xts;
    uint aidx = tgp.x;
    if (aidx >= active[128]) return;
    uint eid = active[aidx], n = counts[eid];
    device const uint *list = lists + eid * 128;
    uint j_base = (tgp.y * 32u + sg * 4u) * 2u;
    if (j_base >= p.ff) return;
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
    threadgroup tq15_wide_lut tg_lut;
    tq15_wide_init(tg_lut, sg * 32u + lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4];
        for (uint k = 0; k < m; k++) asgn[k] = list[base + k];
        switch (m) {
            case 1: moe_gate_up_tq15_b_rp_h_rows<1>(We, p, act, lora_gu, tg_lut, xh, asgn, j_base, lane); break;
            case 2: moe_gate_up_tq15_b_rp_h_rows<2>(We, p, act, lora_gu, tg_lut, xh, asgn, j_base, lane); break;
            case 3: moe_gate_up_tq15_b_rp_h_rows<3>(We, p, act, lora_gu, tg_lut, xh, asgn, j_base, lane); break;
            case 4: moe_gate_up_tq15_b_rp_h_rows<4>(We, p, act, lora_gu, tg_lut, xh, asgn, j_base, lane); break;
        }
    }
}
#endif

// Wide-tile repacked TQ1_5 MoE down decode: 8 SGs/TG (256 thr), 4 rows/SG = 32 rows/TG, grid = H/32,
// 4 experts staged per barrier in 9 KB half4 sa + 2 KB tg_lut[512] -> only 3 barriers/TG!
kernel void moe_down_tq15_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                             device float *hout [[buffer(2)]], constant MOE &p [[buffer(3)]],
                             device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                             device float *state [[buffer(6)]], device const float *resid [[buffer(7)]],
                             device const char *Wall [[buffer(8)]], constant uint *slot_map [[buffer(9)]],
                             uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    threadgroup float tg_wts[8];
    threadgroup uint tg_lut[512];
    threadgroup half4 sa[4][288]; // 9 KB: 4 experts x FF=1152 FWHT-128 rotated
    uint tid = sg * 32u + lane;
    ushort2 lu = TQ15_LUT_U16[tid];
    uint pk = uint(lu.x) | (uint(lu.y) << 16);
    tg_lut[tid] = pk;
    tg_lut[tid + 256u] = pk ^ 0x80008000u;
    uint K = moe_top_k(p.use_map);
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, K, ids, wts);
        if (lane < 8) { tg_ids[lane] = ids[lane]; tg_wts[lane] = wts[lane]; }
    }
    const tq15_lane tl(lane);
    uint u_idx = tg * 8u + sg;
    uint row0 = u_idx * 4u;
    float total[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint p4 = 0u; p4 < 2u; p4++) {
        if (p4 * 4u >= K) break;
        for (uint k = sg; k < 36u; k += 8u) {
            uint sub = k / 9u, sb = k - sub * 9u;
            if (p4 * 4u + sub >= K) continue;
            device const float4 *xs = (device const float4 *)(act + (p4 * 4u + sub) * p.ff);
            sa[sub][sb * 32u + lane] = half4(fwht128_sg(xs[sb * 32u + lane], lane));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row0 < H) {
            for (uint sub = 0u; sub < 4u; sub++) {
                uint s = p4 * 4u + sub;
                if (s >= K) break;
                uint eid = tg_ids[s];
                device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
                device const tq15_dn_unit4 *u4 = (device const tq15_dn_unit4 *)We + u_idx;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                for (uint sb = 0; sb < 9; sb++) {
                    half4 xv = sa[sub][sb * 32u + lane];
                    half4 dd = *(device const half4 *)(u4->d[sb]);
                    float dds[4] = {float(dd.x), float(dd.y), float(dd.z), float(dd.w)};
                    #pragma unroll
                    for (uint r = 0; r < 4; r++) {
                        acc[r] += dds[r] * float(dot(tq15_unpack4_tg512(tg_lut, tq15_code(u4->b[sb], r, tl)), xv));
                    }
                }
                float w = tg_wts[s];
                #pragma unroll
                for (uint r = 0; r < 4; r++) total[r] += w * simd_sum(acc[r]);
            }
        }
        if (p4 == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row0 < H && lane < 4u) {
        uint row = row0 + lane;
        float tot = (lane == 0u) ? total[0] : (lane == 1u) ? total[1] : (lane == 2u) ? total[2] : total[3];
        device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
        float s0 = state[row], s1 = state[H + row], s2 = state[2 * H + row];
        float c = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * tot;
        state[row] = s1; state[H + row] = s2; state[2 * H + row] = tot;
        hout[row] = resid[row] + (c + tot) * p.conv_scale;
    }
}

// Split-expert L=1 repacked TQ1_5 MoE down -> z[slot * H + row]: 8 SGs/TG (256 thr), 8 rows/SG = 64 rows/TG,
// grid = (8, H/64), 2.25 KiB sa plus LUT, one barrier.
kernel void moe_down_tq15_rp_z(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                               device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                               device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                               constant uint *slot_map [[buffer(6)]],
                               uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint slot = tgp.x;
    uint mask = (p.use_map >> 8) & 0xFFu;
    if (mask && !((mask >> slot) & 1u)) return;
    uint row_base = (tgp.y * 8u + sg) * 8u;
    if (row_base >= H) return;
    threadgroup uint tg_eid;
    threadgroup tq15_decode_lut tg_lut;
    threadgroup half4 sa[288];
    tq15_decode_init(tg_lut, sg * 32u + lane);
    if (sg == 0) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
        if (lane == slot) tg_eid = ids[slot];
    }
    device const float4 *xs = (device const float4 *)(act + slot * p.ff);
    for (uint sb = sg; sb < 9u; sb += 8u) {
        sa[sb * 32u + lane] = half4(fwht128_sg(xs[sb * 32u + lane], lane));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eid = tg_eid;
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride;
    tq15_down_rows<1, 2, 2>(We, z, &tg_lut, tq15_staged<288>{&sa, lane}, &slot, row_base, lane);
}

// Batched repacked TQ1_5 MoE down (4 SGs/TG = 128 thr, 4 units/SG, 4 tokens/pass in 9 KB half4 sa + 2 KB tg_lut[512], grid.y = H/64).
template<uint m>
inline void moe_down_tq15_b_rp_rows(device const char *We, constant MOE &p, device float *z,
        threadgroup const uint *tg_lut, threadgroup const half4 (*sa)[288],
        thread const uint *asgn, uint row_base, uint lane) {
    (void)p;
    tq15_down_rows<m, (m <= 2u ? 2u : 1u), 4>(We, z, tg_lut, tq15_staged<288>{sa, lane}, asgn, row_base, lane);
}

kernel void moe_down_tq15_b_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                               device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                               device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                               device const uint *active [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                               uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint aidx = tgp.x;
    if (aidx >= active[128]) return;
    uint eid = active[aidx], n = counts[eid];
    device const uint *list = lists + eid * 128;
    uint row_base = (tgp.y * 4u + sg) * 16u;
    if (row_base >= H) return;
    device const char *We = W + ulong(p.use_map ? slot_map[eid] : eid) * p.expert_stride;
    threadgroup uint tg_lut[512];
    threadgroup half4 sa[4][288];
    uint tid = sg * 32u + lane;
    ushort2 lu0 = TQ15_LUT_U16[tid], lu1 = TQ15_LUT_U16[tid + 128u];
    uint pk0 = uint(lu0.x) | (uint(lu0.y) << 16);
    uint pk1 = uint(lu1.x) | (uint(lu1.y) << 16);
    tg_lut[tid] = pk0; tg_lut[tid + 256u] = pk0 ^ 0x80008000u;
    tg_lut[tid + 128u] = pk1; tg_lut[tid + 384u] = pk1 ^ 0x80008000u;
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4];
        for (uint k = 0; k < m; k++) {
            asgn[k] = list[base + k];
            device const float4 *xsk = (device const float4 *)(act + asgn[k] * p.ff);
            for (uint sb = sg; sb < 9u; sb += 4u) {
                sa[k][sb * 32u + lane] = half4(fwht128_sg(xsk[sb * 32u + lane], lane));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        switch (m) {
            case 1: moe_down_tq15_b_rp_rows<1>(We, p, z, tg_lut, sa, asgn, row_base, lane); break;
            case 2: moe_down_tq15_b_rp_rows<2>(We, p, z, tg_lut, sa, asgn, row_base, lane); break;
            case 3: moe_down_tq15_b_rp_rows<3>(We, p, z, tg_lut, sa, asgn, row_base, lane); break;
            case 4: moe_down_tq15_b_rp_rows<4>(We, p, z, tg_lut, sa, asgn, row_base, lane); break;
        }
        if (base + 4u < n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#ifdef INK_NEO_TQ15
// Pre-FWHT batched TQ1_5 MoE down: 8 SGs (256 thr), 2 units/SG, 0 KB activation TG scratch + 16 KB tq15_wide_lut (1 barrier, 4 tokens/pass).
template<uint m>
inline void moe_down_tq15_b_rp_h_rows(device const char *We, constant MOE &p, device float *z,
        threadgroup const tq15_wide_lut &tg_lut, device const half4 *ah,
        thread const uint *asgn, uint row_base, uint lane) {
    (void)p;
    tq15_rows_in<> in;
    for (uint t = 0; t < m; t++) in.x[t] = ah + asgn[t] * 288u + lane;
    tq15_down_rows<m, (m <= 2u ? 2u : 1u), 2>(We, z, &tg_lut, in, asgn, row_base, lane);
}

kernel void moe_down_tq15_b_rp_h(device const char *W [[buffer(0)]], device const half4 *ah [[buffer(1)]],
                                 device float *z [[buffer(2)]], constant MOE &p [[buffer(3)]],
                                 device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                 device const uint *active [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                                 uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint aidx = tgp.x;
    if (aidx >= active[128]) return;
    uint eid = active[aidx], n = counts[eid];
    device const uint *list = lists + eid * 128;
    uint row_base = (tgp.y * 8u + sg) * 8u;
    if (row_base >= H) return;
    device const char *We = W + ulong(p.use_map ? slot_map[eid] : eid) * p.expert_stride;
    threadgroup tq15_wide_lut tg_lut;
    tq15_wide_init(tg_lut, sg * 32u + lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0; base < n; base += 4) {
        uint m = min(4u, n - base);
        uint asgn[4];
        for (uint k = 0; k < m; k++) asgn[k] = list[base + k];
        switch (m) {
            case 1: moe_down_tq15_b_rp_h_rows<1>(We, p, z, tg_lut, ah, asgn, row_base, lane); break;
            case 2: moe_down_tq15_b_rp_h_rows<2>(We, p, z, tg_lut, ah, asgn, row_base, lane); break;
            case 3: moe_down_tq15_b_rp_h_rows<3>(We, p, z, tg_lut, ah, asgn, row_base, lane); break;
            case 4: moe_down_tq15_b_rp_h_rows<4>(We, p, z, tg_lut, ah, asgn, row_base, lane); break;
        }
    }
}
#endif

// ================================================================ prefill (GEMM tiles)
// GEMM tiles: 64 weight rows x 32 tokens per threadgroup of 4 simdgroups; K advances 32 columns
// (one quant block) per step. The tiles run on the tensor units (gemm_tile_tc) by default, or on
// shader-ALU simdgroup_float8x8 MMAs (gemm_tile, INK_PF=f32).
constexpr constant uint PT = 32, PR = 64;
constexpr constant uint WS = 36;   // FP32 path: threadgroup row stride for Wt/Xt; the padding spreads the tile writes over banks
// TC exact path stores [wh|wl] (64x64) + [xh|xl] (32x64) = 12 KB (3072 floats) instead of 18 KB (2x occupancy).
constexpr constant uint TGF = (PR + PT) * WS;   // 3456 floats (~13.8 KB): fits FP32 tiles, 12 KB TC tiles, and 32x64 result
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
    struct Raw { half d; ushort4 q0, q1; };      // 2-byte aligned vectorized loads (2 x 64-bit instead of 8 x 16-bit)
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2, h = (tid % 2) * 16;
        r.d = 0.h; r.q0 = 0; r.q1 = 0;
        if (i < nvalid) {
            device const block_q8_0 *b = (device const block_q8_0 *)(base + ulong(i) * row_bytes) + k0 / 32;
            r.d = b->d;
            device const packed_ushort4 *q = (device const packed_ushort4 *)(b->qs + h);
            r.q0 = ushort4(q[0]); r.q1 = ushort4(q[1]);
        }
    }
    void deq(thread float *v, thread const Raw &r, uint, uint) const {
        float d = float(r.d);
        char4 c0 = as_type<char4>(r.q0.xy), c1 = as_type<char4>(r.q0.zw);
        char4 c2 = as_type<char4>(r.q1.xy), c3 = as_type<char4>(r.q1.zw);
        float4 f0 = float4(c0) * d, f1 = float4(c1) * d, f2 = float4(c2) * d, f3 = float4(c3) * d;
        v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
        v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
        v[8] = f2.x; v[9] = f2.y; v[10] = f2.z; v[11] = f2.w;
        v[12] = f3.x; v[13] = f3.y; v[14] = f3.z; v[15] = f3.w;
    }
};
struct WRouter {
    device const char *base; ulong row_bytes; uint nvalid;
    struct Raw { float4 v[4]; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2, h = (tid % 2) * 16;
        device const char *row = base + ulong(i) * row_bytes;
        for (uint j = 0; j < 4; j++) r.v[j] = i < nvalid ? router4(row, (k0 + h) / 4 + j) : 0.f;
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
    struct Raw { half d; ushort qh; ushort4 q0, q1; };     // 22-byte blocks: load only this half's qh + 2x64-bit qs
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2, h = tid % 2;
        device const block_q5_0 *b = (device const block_q5_0 *)(We + ulong(row0 + i) * row_bytes) + k0 / 32;
        r.d = b->d;
        r.qh = ((device const ushort *)b->qh)[h];
        device const packed_ushort4 *q = (device const packed_ushort4 *)b->qs;
        r.q0 = ushort4(q[0]); r.q1 = ushort4(q[1]);
    }
    void deq(thread float *v, thread const Raw &r, uint tid, uint) const {
        uint h = tid % 2, qh = uint(r.qh);
        float d = float(r.d);
        ushort qs[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
        for (uint j = 0; j < 8; j++) {
            uchar2 c = as_type<uchar2>(qs[j]);
            uint lo = h ? (c.x >> 4) : (c.x & 0xF), hi = h ? (c.y >> 4) : (c.y & 0xF);
            v[2 * j] = d * float(int(lo | (((qh >> (2 * j)) & 1) << 4)) - 16);
            v[2 * j + 1] = d * float(int(hi | (((qh >> (2 * j + 1)) & 1) << 4)) - 16);
        }
    }
};
struct WQ6K {
    device const char *base; ulong row_bytes; uint nvalid;
    struct Raw { half d; int8_t sc; ushort4 ql0, ql1, qh0, qh1; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2, h = tid % 2;
        uint sb = k0 / 256, rem = k0 % 256, n = rem >> 7, q32 = (rem >> 5) & 3;
        r.d = 0.h; r.sc = 0; r.ql0 = 0; r.ql1 = 0; r.qh0 = 0; r.qh1 = 0;
        if (i < nvalid) {
            device const block_q6_K *b = (device const block_q6_K *)(base + ulong(i) * row_bytes) + sb;
            r.d = b->d;
            r.sc = b->scales[8 * n + 2 * q32 + h];
            device const packed_ushort4 *qlp = (device const packed_ushort4 *)(b->ql + 64 * n + (q32 & 1) * 32 + h * 16);
            device const packed_ushort4 *qhp = (device const packed_ushort4 *)(b->qh + 32 * n + h * 16);
            r.ql0 = ushort4(qlp[0]); r.ql1 = ushort4(qlp[1]);
            r.qh0 = ushort4(qhp[0]); r.qh1 = ushort4(qhp[1]);
        }
    }
    void deq(thread float *v, thread const Raw &r, uint, uint k0) const {
        uint q32 = ((k0 % 256) >> 5) & 3;
        uint lsh = (q32 >> 1) * 4, hsh = q32 * 2;
        float ds = float(r.d) * float(r.sc);
        uchar4 ql[4] = { as_type<uchar4>(r.ql0.xy), as_type<uchar4>(r.ql0.zw), as_type<uchar4>(r.ql1.xy), as_type<uchar4>(r.ql1.zw) };
        uchar4 qh[4] = { as_type<uchar4>(r.qh0.xy), as_type<uchar4>(r.qh0.zw), as_type<uchar4>(r.qh1.xy), as_type<uchar4>(r.qh1.zw) };
        for (uint j = 0; j < 4; j++) {
            uchar4 lo = (ql[j] >> lsh) & 0xF;
            uchar4 hi = (qh[j] >> hsh) & 3;
            float4 f = float4(int4(lo | (hi << 4)) - 32) * ds;
            v[4 * j + 0] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w;
        }
    }
};
struct WIQ2XXSGlu {
    device const char *We; ulong row_bytes; uint j0; uint ff;
    struct Raw { half d; ushort4 qraw; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2;
        uint row = i < 32 ? j0 + i : ff + j0 + (i - 32);
        uint sb = k0 / 256, ib32 = (k0 % 256) / 32;
        device const block_iq2_xxs *b = (device const block_iq2_xxs *)(We + ulong(row) * row_bytes) + sb;
        r.d = b->d;
        r.qraw = ushort4(*(device const packed_ushort4 *)(b->qs + ib32 * 4));
    }
    void deq(thread float *v, thread const Raw &r, uint tid, uint) const {
        uint h = tid % 2;
        uint aux0 = uint(r.qraw.x) | (uint(r.qraw.y) << 16);
        uint aux1 = uint(r.qraw.z) | (uint(r.qraw.w) << 16);
        float db = float(r.d) * (0.5f + float(aux1 >> 28)) * 0.25f;
        for (uint u = 0; u < 2; u++) {
            float4 w0, w1;
            iq2_unpack8(aux0, aux1, h * 2 + u, w0, w1);
            float4 f0 = w0 * db, f1 = w1 * db;
            v[8 * u + 0] = f0.x; v[8 * u + 1] = f0.y; v[8 * u + 2] = f0.z; v[8 * u + 3] = f0.w;
            v[8 * u + 4] = f1.x; v[8 * u + 5] = f1.y; v[8 * u + 6] = f1.z; v[8 * u + 7] = f1.w;
        }
    }
};
struct WQ2_0 {
    device const char *We; ulong row_bytes; uint row0;
    struct Raw { half d; uchar4 q; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2, h = tid % 2;
        uint ib = k0 / 64, byte_off = ((k0 % 64) / 4) + h * 4;
        device const block_q2_0 *b = (device const block_q2_0 *)(We + ulong(row0 + i) * row_bytes) + ib;
        r.d = b->d;
        r.q = uchar4(*(device const packed_uchar4 *)(b->qs + byte_off));
    }
    void deq(thread float *v, thread const Raw &r, uint, uint) const {
        float d = float(r.d);
        for (uint j = 0; j < 4; j++) {
            float4 f = q2_unpack4(r.q[j]) * d;
            v[4 * j + 0] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w;
        }
    }
};
struct WIQ4NL {
    device const char *We; ulong row_bytes; uint row0;
    struct Raw { half d; ushort4 q0, q1; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid / 2;
        device const block_iq4_nl *b = (device const block_iq4_nl *)(We + ulong(row0 + i) * row_bytes) + k0 / 32;
        r.d = b->d;
        device const packed_ushort4 *q = (device const packed_ushort4 *)b->qs;
        r.q0 = ushort4(q[0]); r.q1 = ushort4(q[1]);
    }
    void deq(thread float *v, thread const Raw &r, uint tid, uint) const {
        uint h = tid % 2;
        float d = float(r.d);
        ushort qs[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
        for (uint j = 0; j < 8; j++) {
            uchar2 c = as_type<uchar2>(qs[j]);
            uint lo = h ? (c.x >> 4) : (c.x & 0xF), hi = h ? (c.y >> 4) : (c.y & 0xF);
            v[2 * j] = d * float(kvalues_iq4nl[lo]);
            v[2 * j + 1] = d * float(kvalues_iq4nl[hi]);
        }
    }
};

// FP32 path (INK_PF_FP32=1): C = X . W^T for a 64-row x 32-token tile with simdgroup_float8x8 MMAs,
// which run on the shader ALUs (16 TFLOPS on M5 Max). Threadgroup tiles Wt[64][WS], Xt[32][WS].
template <typename WL, typename XL>
inline void gemm_tile(thread const WL &wl, thread const XL &xl, uint K, threadgroup float *Wt, threadgroup float *Xt,
                      uint tid, uint sg, thread simdgroup_float8x8 *acc, uint valid) {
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
            #pragma unroll
            for (uint tt = 0; tt < 4; tt++) {
                if (tt * 8u >= valid) continue;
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

// Tensor-unit paths: Metal 4 matmul2d, half x half -> FP32 (~60 TFLOPS on M5 Max).
// - SPLIT = true (exact, default): stores Wh[64x32], Wl[64x32], Xh[32x32], Xl[32x32] = 12 KB
//   (instead of 18 KB with duplicated hi halves -> 2x occupancy, 33% fewer TG writes) and runs
//   three K=32 matmuls: Xh.Wh + Xh.Wl + Xl.Wh.
// - SPLIT = false (fast): plain half tiles (6 KB TG mem), one K=32 matmul.
template <bool SPLIT, typename WL, typename XL>
inline void gemm_tile_tc(thread const WL &wl, thread const XL &xl, uint K, threadgroup float *sm, uint tid) {
    threadgroup half *Wh = (threadgroup half *)sm;
    threadgroup half *Wl = Wh + PR * 32;
    threadgroup half *Xh = SPLIT ? (Wl + PR * 32) : Wl;
    threadgroup half *Xl = Xh + PT * 32;
    constexpr auto desc = matmul2d_descriptor(PT, PR, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tXh = tensor<threadgroup half, extents<int32_t, 32, PT>, tensor_inline>(Xh, extents<int32_t, 32, PT>());
    auto tXl = tensor<threadgroup half, extents<int32_t, 32, PT>, tensor_inline>(Xl, extents<int32_t, 32, PT>());
    auto tWh = tensor<threadgroup half, extents<int32_t, 32, PR>, tensor_inline>(Wh, extents<int32_t, 32, PR>());
    auto tWl = tensor<threadgroup half, extents<int32_t, 32, PR>, tensor_inline>(Wl, extents<int32_t, 32, PR>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tXh), decltype(tWh), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
    typename WL::Raw wr; typename XL::Raw xr;
    wl.fetch(wr, tid, 0); xl.fetch(xr, tid, 0);
    uint wo = (tid / 2) * 32 + (tid % 2) * 16, xo = (tid / 4) * 32 + (tid % 4) * 8;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        float v[16];
        wl.deq(v, wr, tid, k0);
        for (uint j = 0; j < 16; j += 4) {
            float4 w = float4(v[j], v[j + 1], v[j + 2], v[j + 3]) * WSCALE;
            half4 hi = half4(w);
            *(threadgroup half4 *)(Wh + wo + j) = hi;
            if constexpr (SPLIT) *(threadgroup half4 *)(Wl + wo + j) = half4(w - float4(hi));
        }
        half4 ha = half4(xr.a), hb = half4(xr.b);
        *(threadgroup half4 *)(Xh + xo) = ha; *(threadgroup half4 *)(Xh + xo + 4) = hb;
        if constexpr (SPLIT) {
            *(threadgroup half4 *)(Xl + xo) = half4(xr.a - float4(ha));
            *(threadgroup half4 *)(Xl + xo + 4) = half4(xr.b - float4(hb));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + 32 < K) { wl.fetch(wr, tid, k0 + 32); xl.fetch(xr, tid, k0 + 32); }
        op.run(tXh, tWh, cT);
        if constexpr (SPLIT) {
            op.run(tXh, tWl, cT);
            op.run(tXl, tWh, cT);
        }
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
constexpr inline uint tgf_for(uint mode) {
    return mode == PF_FAST ? (PT * PR) : mode == PF_EXACT ? 3072u : TGF;
}
template <uint MODE, typename WL, typename XL>
inline void gemm_run(thread const WL &wl, thread const XL &xl, uint K, threadgroup float *sm, uint tid, uint sg, uint valid = PT) {
    if constexpr (MODE == PF_EXACT) {
        gemm_tile_tc<true>(wl, xl, K, sm, tid);
    } else if constexpr (MODE == PF_FAST) {
        gemm_tile_tc<false>(wl, xl, K, sm, tid);
    } else {
        simdgroup_float8x8 acc[8];
        gemm_tile(wl, xl, K, sm, sm + PR * WS, tid, sg, acc, valid);
        gemm_store(acc, sm, sg);
    }
}

// Prefill loop controller helpers: run ctrl_down and ctrl_{gain,forget} through pf_q8 (reading
// controller weights once per 512-token chunk instead of 512x).
struct PFCTRL { uint nslot, xts, mts, ots; uint xrow[4], mrow[4], orow[4], xinv[4], minv[4]; ulong norm_off[4]; };
kernel void pf_ctrl_cat(device const float *X [[buffer(0)]], device const float *M [[buffer(1)]],
                        device const float *rinv [[buffer(2)]], device float *cat [[buffer(3)]],
                        constant PFCTRL &p [[buffer(4)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]]) {
    uint c = tgp.x, tk = tgp.y, t = t2.x;
    float ix = rinv[tk * 16 + p.xinv[c]], im = rinv[tk * 16 + p.minv[c]];
    device const float4 *x4 = (device const float4 *)(X + tk * p.xts + p.xrow[c] * H);
    device const float4 *m4 = (device const float4 *)(M + tk * p.mts + p.mrow[c] * H);
    device float4 *dst = (device float4 *)(cat + (tk * p.nslot + c) * (2 * H));
    const uint H4 = H / 4;
    for (uint k = 0; k < PER4; k++) {
        uint idx4 = t + TGN * k;
        dst[idx4] = x4[idx4] * ix;
        dst[H4 + idx4] = m4[idx4] * im;
    }
}
kernel void pf_ctrl_apply_norm(device const char *W [[buffer(0)]], device const float *X [[buffer(1)]],
                               device const float *M [[buffer(2)]], device const float *gf [[buffer(3)]],
                               device float *out [[buffer(4)]], constant PFCTRL &p [[buffer(5)]],
                               uint2 tgp [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    uint c = tgp.x, tk = tgp.y, t = t2.x;
    const uint H4 = H / 4;
    device const float4 *x4 = (device const float4 *)(X + tk * p.xts + p.xrow[c] * H);
    device const float4 *m4 = (device const float4 *)(M + tk * p.mts + p.mrow[c] * H);
    device const float4 *g4 = (device const float4 *)(gf + (tk * (2 * p.nslot) + 2 * c) * H);
    device const float4 *f4 = g4 + H4;
    float4 o[PER4]; float ss = 0.f;
    for (uint k = 0; k < PER4; k++) {
        uint idx4 = t + TGN * k;
        o[k] = (1.f - safe_tanh4(f4[idx4])) * x4[idx4] + safe_tanh4(g4[idx4]) * m4[idx4];
        ss += dot(o[k], o[k]);
    }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    device const float4 *nw4 = (device const float4 *)(W + p.norm_off[c]);
    device float4 *out4 = (device float4 *)(out + tk * p.ots + p.orow[c] * H);
    for (uint k = 0; k < PER4; k++) { uint idx4 = t + TGN * k; out4[idx4] = o[k] * inv * nw4[idx4]; }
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
    threadgroup float sm[tgf_for(MODE)];
    uint row_tg = tgp.x * PR, tok0 = tgp.y * PT;
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(PR, s.rows - local0) : 0;
    if (nvalid == 0) return;
    WQ8 wl{W + s.w_off + ulong(local0) * p.row_bytes, p.row_bytes, nvalid};
    XDense xl{s.in == 0 ? x0 : s.in == 1 ? x1 : x2, p.xts[s.in], p.ntok, tok0};
    gemm_run<MODE>(wl, xl, p.cols, sm, tid, sg, p.ntok - tok0);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (tok0 + t >= p.ntok || r >= nvalid) continue;
        float v = sm[t * 64 + r];
        uint row = s.out_off + local0 + r;
        if (p.ep == 0) y[(tok0 + t) * p.yts + row] = v;
        else y[(tok0 + t) * p.yts + row] = row < 200058 ? softcap(v, 30.f) : -INFINITY;
    }
}

// Router (F32, 128 rows): y[t * 128 + row]. grid (2, token tiles). Always the FP32 path: routing
// decides expert choice, so it keeps full precision.
kernel void pf_router(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]], constant uint3 &p [[buffer(3)]],     // ntok, xts, rows (<=128)
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[TGF];
    uint row0 = tgp.x * PR, tok0 = tgp.y * PT;
    uint nvalid = row0 < p.z ? min(PR, p.z - row0) : 0u;
    if (nvalid == 0u) {
        for (uint i = tid; i < PT * PR; i += 128) {
            uint t = i / PR, r = i % PR;
            if (tok0 + t < p.x) y[(tok0 + t) * 128 + row0 + r] = 0.f;
        }
        return;
    }
    WRouter wl{W + ulong(row0) * H * ROUTER_BYTES, ulong(H) * ROUTER_BYTES, nvalid};
    XDense xl{x, p.y, p.x, tok0};
    gemm_run<PF_F32>(wl, xl, H, sm, tid, sg);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (tok0 + t < p.x) y[(tok0 + t) * 128 + row0 + r] = (row0 + r < p.z) ? sm[t * 64 + r] : 0.f;
    }
}

// Grouped expert GEMMs. tiles[k] = (expert, start) over each expert's assignment list (32 per tile).
// Results of assignment a = token * 8 + slot go to row (a >> 3) * zs + slot of act and z. With wrap, inputs are two groups of wrap
// tokens, each token's row of the second group H floats after the first group's.
struct PMOE { uint ff; uint xts; ulong row_bytes; ulong expert_stride; uint cap; uint use_map; uint zs; uint wrap; };
inline ulong moe_zrow(uint a, uint zs) { return ulong(a >> 3) * zs + (a & 7u); }
inline ulong moe_xoff(uint tok, uint xts, uint wrap) { return wrap ? ulong(tok % wrap) * xts + tok / wrap * H : ulong(tok) * xts; }
template <uint MODE>
kernel void pf_gate_up(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *act [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                       device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                       device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                       device const float *lora_gu [[buffer(8)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], j0 = tgp.y * 32;
    device const uint *list = lists + e * p.cap;
    WQ4KGlu wl{W + ulong((p.use_map & 1u) ? slot_map[e] : e) * p.expert_stride, p.row_bytes, j0, p.ff};
    XGather xl{x, p.xts, list, start, n, 8};
    gemm_run<MODE>(wl, xl, H, sm, tid, sg);
    for (uint i = tid; i < PT * 32; i += 128) {
        uint t = i / 32, u = i % 32;
        if (start + t >= n) continue;
        uint asgn = list[start + t];
        float g = sm[t * 64 + u], up = sm[t * 64 + 32 + u];
        if (p.use_map & 2u) { g += lora_gu[(asgn * 2u) * p.ff + j0 + u]; up += lora_gu[(asgn * 2u + 1u) * p.ff + j0 + u]; }
        act[asgn * p.ff + j0 + u] = softcap(g, 4.f) * sigm(g) * softcap(up, 25.f);
    }
}
template <uint MODE>
kernel void pf_down(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                    device float *z [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                    device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                    device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], row0 = tgp.y * PR;
    device const uint *list = lists + e * p.cap;
    WQ5 wl{W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride, p.row_bytes, row0};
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
PF_INST(pf_gate_up, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, device const float *, uint2, uint, uint)
PF_INST(pf_down, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, uint2, uint, uint)

template <uint MODE>
kernel void pf_q6_K(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                    device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                    device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint row_tg = tgp.x * PR, tok0 = tgp.y * PT;
    SEG s = p.seg[0];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(PR, s.rows - local0) : 0;
    if (nvalid == 0) return;
    WQ6K wl{W + s.w_off + ulong(local0) * p.row_bytes, p.row_bytes, nvalid};
    XDense xl{x0, p.xts[0], p.ntok, tok0};
    gemm_run<MODE>(wl, xl, p.cols, sm, tid, sg, p.ntok - tok0);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (tok0 + t >= p.ntok || r >= nvalid) continue;
        float v = sm[t * 64 + r];
        uint row = s.out_off + local0 + r;
        if (p.ep == 0) y[(tok0 + t) * p.yts + row] = v;
        else y[(tok0 + t) * p.yts + row] = row < 200058 ? softcap(v, 30.f) : -INFINITY;
    }
}
template <uint MODE>
kernel void pf_gate_up_iq2_xxs(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                               device float *act [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                               device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                               device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                               device const float *lora_gu [[buffer(8)]],
                               uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], j0 = tgp.y * 32;
    device const uint *list = lists + e * p.cap;
    WIQ2XXSGlu wl{W + ulong((p.use_map & 1u) ? slot_map[e] : e) * p.expert_stride, p.row_bytes, j0, p.ff};
    XGather xl{x, p.xts, list, start, n, 8};
    gemm_run<MODE>(wl, xl, H, sm, tid, sg);
    for (uint i = tid; i < PT * 32; i += 128) {
        uint t = i / 32, u = i % 32;
        if (start + t >= n) continue;
        uint asgn = list[start + t];
        float g = sm[t * 64 + u], up = sm[t * 64 + 32 + u];
        if (p.use_map & 2u) { g += lora_gu[(asgn * 2u) * p.ff + j0 + u]; up += lora_gu[(asgn * 2u + 1u) * p.ff + j0 + u]; }
        act[asgn * p.ff + j0 + u] = softcap(g, 4.f) * sigm(g) * softcap(up, 25.f);
    }
}

// Repacked IQ2_XXS prefill gate/up reading 16B-aligned iq2_unit4 directly from m->repack_buf:
// K=32 (preserves 8 KB TG / 4-TG occupancy in fast mode, 12 KB in exact mode), superblock-hoisted
// scale, aligned uint2 loads (no 594B misaligned packed_ushort4), and direct half4 staging.
template <bool SPLIT>
kernel void pf_gate_up_iq2_xxs_rp_t(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                    device float *act [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                                    device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                    device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                                    device const float *lora_gu [[buffer(8)]],
                                    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[SPLIT ? 3072u : (PT * PR)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], j0 = tgp.y * 32;
    device const uint *list = lists + e * p.cap;
    device const iq2_unit4 *We = (device const iq2_unit4 *)(W + ulong((p.use_map & 1u) ? slot_map[e] : e) * p.expert_stride);
    uint i = tid >> 1, h = tid & 1;
    uint g = i & 31, u = (j0 >> 1) + (g >> 1), r4 = ((i >> 5) << 1) | (g & 1);
    device const iq2_unit4 *un = We + u;
    uint xj = tid >> 2, xc = (tid & 3) * 8;
    bool xvalid = start + xj < n;
    device const float *xrow = xvalid ? (x + (list[start + xj] / 8) * p.xts) : nullptr;
    threadgroup half *Wh = (threadgroup half *)sm;
    threadgroup half *Wl = Wh + PR * 32;
    threadgroup half *Xh = SPLIT ? (Wl + PR * 32) : Wl;
    threadgroup half *Xl = Xh + PT * 32;
    constexpr auto desc = matmul2d_descriptor(PT, PR, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tXh = tensor<threadgroup half, extents<int32_t, 32, PT>, tensor_inline>(Xh, extents<int32_t, 32, PT>());
    auto tXl = tensor<threadgroup half, extents<int32_t, 32, PT>, tensor_inline>(Xl, extents<int32_t, 32, PT>());
    auto tWh = tensor<threadgroup half, extents<int32_t, 32, PR>, tensor_inline>(Wh, extents<int32_t, 32, PR>());
    auto tWl = tensor<threadgroup half, extents<int32_t, 32, PR>, tensor_inline>(Wl, extents<int32_t, 32, PR>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tXh), decltype(tWh), float>();
    #pragma unroll
    for (uint16_t ci = 0; ci < cT.get_capacity(); ++ci) if (cT.is_valid_element(ci)) cT[ci] = 0.f;
    uint wo = i * 32 + h * 16, xo = xj * 32 + xc;
    float d_sb = float(un->d[0][r4]) * (0.25f * WSCALE);
    uint2 q = un->q[0][r4][0];
    float4 xa = xvalid ? *(device const float4 *)(xrow + xc) : float4(0.f);
    float4 xb = xvalid ? *(device const float4 *)(xrow + xc + 4) : float4(0.f);
    for (uint k0 = 0; k0 < H; k0 += 32) {
        float db = d_sb * (0.5f + float(q.y >> 28));
        #pragma unroll
        for (uint uu = 0; uu < 2; uu++) {
            float4 w0, w1;
            iq2_unpack8(q.x, q.y, h * 2 + uu, w0, w1);
            float4 f0 = w0 * db, f1 = w1 * db;
            half4 h0 = half4(f0), h1 = half4(f1);
            *(threadgroup half4 *)(Wh + wo + uu * 8)     = h0;
            *(threadgroup half4 *)(Wh + wo + uu * 8 + 4) = h1;
            if constexpr (SPLIT) {
                *(threadgroup half4 *)(Wl + wo + uu * 8)     = half4(f0 - float4(h0));
                *(threadgroup half4 *)(Wl + wo + uu * 8 + 4) = half4(f1 - float4(h1));
            }
        }
        half4 ha = half4(xa), hb = half4(xb);
        *(threadgroup half4 *)(Xh + xo)     = ha;
        *(threadgroup half4 *)(Xh + xo + 4) = hb;
        if constexpr (SPLIT) {
            *(threadgroup half4 *)(Xl + xo)     = half4(xa - float4(ha));
            *(threadgroup half4 *)(Xl + xo + 4) = half4(xb - float4(hb));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kn = k0 + 32;
        if (kn < H) {
            uint sbn = kn >> 8, ibn = (kn >> 5) & 7;
            if (ibn == 0) d_sb = float(un->d[sbn][r4]) * (0.25f * WSCALE);
            q = un->q[sbn][r4][ibn];
            xa = xvalid ? *(device const float4 *)(xrow + kn + xc) : float4(0.f);
            xb = xvalid ? *(device const float4 *)(xrow + kn + xc + 4) : float4(0.f);
        }
        op.run(tXh, tWh, cT);
        if constexpr (SPLIT) {
            op.run(tXh, tWl, cT);
            op.run(tXl, tWh, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t ci = 0; ci < cT.get_capacity(); ++ci) if (cT.is_valid_element(ci)) cT[ci] *= 1.f / WSCALE;
    auto tC = tensor<threadgroup float, extents<int32_t, PR, PT>, tensor_inline>(sm, extents<int32_t, PR, PT>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < PT * 32; idx += 128) {
        uint t = idx / 32, uu = idx % 32;
        if (start + t >= n) continue;
        uint asgn = list[start + t];
        float g0 = sm[t * 64 + uu], up0 = sm[t * 64 + 32 + uu];
        if (p.use_map & 2u) { g0 += lora_gu[(asgn * 2u) * p.ff + j0 + uu]; up0 += lora_gu[(asgn * 2u + 1u) * p.ff + j0 + uu]; }
        act[asgn * p.ff + j0 + uu] = softcap(g0, 4.f) * sigm(g0) * softcap(up0, 25.f);
    }
}
template [[host_name("pf_gate_up_iq2_xxs_rp")]] kernel void pf_gate_up_iq2_xxs_rp_t<true>(device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, device const float *, uint2, uint);
template [[host_name("pf_gate_up_iq2_xxs_rp_fast")]] kernel void pf_gate_up_iq2_xxs_rp_t<false>(device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, device const float *, uint2, uint);

// Repacked IQ2_XXS prefill gate/up for exact FP32 shader-ALU MMAs (M1-M4 / INK_PF=f32):
// reads 16B-aligned iq2_unit4 with superblock-hoisted scales and feeds gemm_tile directly.
struct WIQ2XXSGluRp {
    device const iq2_unit4 *We; uint j0;
    struct Raw { float d_sb; uint2 q; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid >> 1;
        uint g = i & 31, u = (j0 >> 1) + (g >> 1), r4 = ((i >> 5) << 1) | (g & 1);
        device const iq2_unit4 *un = We + u;
        uint sb = k0 >> 8, ib32 = (k0 >> 5) & 7;
        r.d_sb = float(un->d[sb][r4]) * 0.25f;
        r.q = un->q[sb][r4][ib32];
    }
    void deq(thread float *v, thread const Raw &r, uint tid, uint) const {
        uint h = tid & 1;
        float db = r.d_sb * (0.5f + float(r.q.y >> 28));
        #pragma unroll
        for (uint uu = 0; uu < 2; uu++) {
            float4 w0, w1;
            iq2_unpack8(r.q.x, r.q.y, h * 2 + uu, w0, w1);
            float4 f0 = w0 * db, f1 = w1 * db;
            v[8 * uu + 0] = f0.x; v[8 * uu + 1] = f0.y; v[8 * uu + 2] = f0.z; v[8 * uu + 3] = f0.w;
            v[8 * uu + 4] = f1.x; v[8 * uu + 5] = f1.y; v[8 * uu + 6] = f1.z; v[8 * uu + 7] = f1.w;
        }
    }
};
kernel void pf_gate_up_iq2_xxs_rp_f32(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                                      device float *act [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                                      device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                      device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                                      device const float *lora_gu [[buffer(8)]],
                                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[TGF];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], j0 = tgp.y * 32;
    device const uint *list = lists + e * p.cap;
    WIQ2XXSGluRp wl{(device const iq2_unit4 *)(W + ulong((p.use_map & 1u) ? slot_map[e] : e) * p.expert_stride), j0};
    XGather xl{x, p.xts, list, start, n, 8};
    gemm_run<PF_F32>(wl, xl, H, sm, tid, sg);
    for (uint i = tid; i < PT * 32; i += 128) {
        uint t = i / 32, u = i % 32;
        if (start + t >= n) continue;
        uint asgn = list[start + t];
        float g = sm[t * 64 + u], up = sm[t * 64 + 32 + u];
        if (p.use_map & 2u) { g += lora_gu[(asgn * 2u) * p.ff + j0 + u]; up += lora_gu[(asgn * 2u + 1u) * p.ff + j0 + u]; }
        act[asgn * p.ff + j0 + u] = softcap(g, 4.f) * sigm(g) * softcap(up, 25.f);
    }
}
template <uint MODE>
kernel void pf_down_q2_0(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                         device float *z [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                         device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                         device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                         uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], row0 = tgp.y * PR;
    device const uint *list = lists + e * p.cap;
    WQ2_0 wl{W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride, p.row_bytes, row0};
    XGather xl{act, p.ff, list, start, n, 1};
    gemm_run<MODE>(wl, xl, p.ff, sm, tid, sg);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (start + t < n) z[list[start + t] * H + row0 + r] = sm[t * 64 + r];
    }
}
template <uint MODE>
kernel void pf_down_iq4_nl(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                           device float *z [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                           device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                           device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                           uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], row0 = tgp.y * PR;
    device const uint *list = lists + e * p.cap;
    WIQ4NL wl{W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride, p.row_bytes, row0};
    XGather xl{act, p.ff, list, start, n, 1};
    gemm_run<MODE>(wl, xl, p.ff, sm, tid, sg);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (start + t < n) z[list[start + t] * H + row0 + r] = sm[t * 64 + r];
    }
}
PF_INST(pf_q6_K, device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint, uint)
PF_INST(pf_gate_up_iq2_xxs, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, device const float *, uint2, uint, uint)
PF_INST(pf_down_q2_0, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, uint2, uint, uint)
PF_INST(pf_down_iq4_nl, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, uint2, uint, uint)

// Repacked INKX0002 prefill loaders: read directly from dense_repack_buf (q8/q6/q4_step4) and
// repacked MoE expert buffers (q4k_sb4, q2_unit2, iq4nl_unit2, q5_unit2) so streaming never needs
// duplicate raw Q8_0 dense weights or raw MoE weights in RAM.
template <uint FMT>
struct WDenseRp {
    device const char *base; uint local0; uint nst; uint nvalid;
    struct Raw { half d, m; uint2 q0, q1; uint l0, l1; ushort h0, h1; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid >> 1, h = tid & 1u;
        r.d = 0.h; r.m = 0.h; r.q0 = 0; r.q1 = 0; r.l0 = 0; r.l1 = 0; r.h0 = 0; r.h1 = 0;
        if (i < nvalid) {
            uint row = local0 + i, rt = row >> 2, rr = row & 3u;
            uint st = k0 >> 8, bl = (k0 >> 5) & 7u, ln = bl * 4u + h * 2u;
            if (FMT == 0u) {
                device const q8_step4 *tl = (device const q8_step4 *)base + ulong(rt) * nst + st;
                r.d = tl->d[rr][bl]; r.q0 = tl->q[rr][ln]; r.q1 = tl->q[rr][ln + 1u];
            } else if (FMT == 1u) {
                device const q6_step4 *tl = (device const q6_step4 *)base + ulong(rt) * nst + st;
                r.d = tl->d[rr][bl];
                r.l0 = tl->qlo[rr][ln]; r.l1 = tl->qlo[rr][ln + 1u];
                r.h0 = tl->qhi[rr][ln]; r.h1 = tl->qhi[rr][ln + 1u];
            } else if (FMT == 2u) {
                device const q4_step4 *tl = (device const q4_step4 *)base + ulong(rt) * nst + st;
                r.d = tl->d[rr][bl]; r.m = tl->m[rr][bl];
                r.l0 = tl->q[rr][ln]; r.l1 = tl->q[rr][ln + 1u];
            } else {
                device const q3_step4 *tl = (device const q3_step4 *)base + ulong(rt) * nst + st;
                r.d = tl->d[rr][bl]; r.m = tl->m[rr][bl];
                r.l0 = uint(tl->ql[rr][ln]); r.l1 = uint(tl->ql[rr][ln + 1u]);
                r.h0 = ushort(tl->qh[rr][ln]); r.h1 = ushort(tl->qh[rr][ln + 1u]);
            }
        }
    }
    void deq(thread float *v, thread const Raw &r, uint, uint) const {
        float d = float(r.d);
        if (FMT == 0u) {
            float4 f0 = float4(as_type<char4>(r.q0.x)) * d, f1 = float4(as_type<char4>(r.q0.y)) * d;
            float4 f2 = float4(as_type<char4>(r.q1.x)) * d, f3 = float4(as_type<char4>(r.q1.y)) * d;
            v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
            v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
            v[8] = f2.x; v[9] = f2.y; v[10] = f2.z; v[11] = f2.w;
            v[12] = f3.x; v[13] = f3.y; v[14] = f3.z; v[15] = f3.w;
        } else if (FMT == 1u) {
            float4 wa, wb;
            q6_unpack8(r.l0, uint(r.h0), wa, wb);
            wa *= d; wb *= d;
            v[0] = wa.x; v[1] = wa.y; v[2] = wa.z; v[3] = wa.w;
            v[4] = wb.x; v[5] = wb.y; v[6] = wb.z; v[7] = wb.w;
            q6_unpack8(r.l1, uint(r.h1), wa, wb);
            wa *= d; wb *= d;
            v[8] = wa.x; v[9] = wa.y; v[10] = wa.z; v[11] = wa.w;
            v[12] = wb.x; v[13] = wb.y; v[14] = wb.z; v[15] = wb.w;
        } else if (FMT == 2u) {
            float mn = float(r.m);
            uint qa = r.l0, qb = r.l1;
            v[0]  = float(qa & 0xFu) * d + mn;        v[1]  = float((qa >> 4) & 0xFu) * d + mn;
            v[2]  = float((qa >> 8) & 0xFu) * d + mn; v[3]  = float((qa >> 12) & 0xFu) * d + mn;
            v[4]  = float((qa >> 16) & 0xFu) * d + mn; v[5] = float((qa >> 20) & 0xFu) * d + mn;
            v[6]  = float((qa >> 24) & 0xFu) * d + mn; v[7] = float(qa >> 28) * d + mn;
            v[8]  = float(qb & 0xFu) * d + mn;        v[9]  = float((qb >> 4) & 0xFu) * d + mn;
            v[10] = float((qb >> 8) & 0xFu) * d + mn; v[11] = float((qb >> 12) & 0xFu) * d + mn;
            v[12] = float((qb >> 16) & 0xFu) * d + mn; v[13] = float((qb >> 20) & 0xFu) * d + mn;
            v[14] = float((qb >> 24) & 0xFu) * d + mn; v[15] = float(qb >> 28) * d + mn;
        } else {
            float mn = float(r.m);
            float4 wa, wb;
            q3_unpack8(r.l0, uint(r.h0), wa, wb);
            wa = wa * d + mn; wb = wb * d + mn;
            v[0] = wa.x; v[1] = wa.y; v[2] = wa.z; v[3] = wa.w;
            v[4] = wb.x; v[5] = wb.y; v[6] = wb.z; v[7] = wb.w;
            q3_unpack8(r.l1, uint(r.h1), wa, wb);
            wa = wa * d + mn; wb = wb * d + mn;
            v[8] = wa.x; v[9] = wa.y; v[10] = wa.z; v[11] = wa.w;
            v[12] = wb.x; v[13] = wb.y; v[14] = wb.z; v[15] = wb.w;
        }
    }
};
template <uint FMT, uint MODE>
kernel void pf_dense_rp_t(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                          device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                          device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint row_tg = tgp.x * PR, tok0 = tgp.y * PT;
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(PR, s.rows - local0) : 0;
    if (nvalid == 0) return;
    WDenseRp<FMT> wl{Rp + s.w_off, local0, p.cols >> 8, nvalid};
    XDense xl{s.in == 0 ? x0 : s.in == 1 ? x1 : x2, p.xts[s.in], p.ntok, tok0};
    gemm_run<MODE>(wl, xl, p.cols, sm, tid, sg, p.ntok - tok0);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (tok0 + t >= p.ntok || r >= nvalid) continue;
        y[(tok0 + t) * p.yts + s.out_off + local0 + r] = sm[t * 64 + r];
    }
}
#define PF_DENSE_RP_INST(name, fmt) \
    template [[host_name(#name)]] kernel void pf_dense_rp_t<fmt, PF_EXACT>(device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint, uint); \
    template [[host_name(#name "_fast")]] kernel void pf_dense_rp_t<fmt, PF_FAST>(device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint, uint); \
    template [[host_name(#name "_f32")]] kernel void pf_dense_rp_t<fmt, PF_F32>(device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint, uint);
PF_DENSE_RP_INST(pf_dense_rp_q8, 0u)
PF_DENSE_RP_INST(pf_dense_rp_q6, 1u)
PF_DENSE_RP_INST(pf_dense_rp_q4, 2u)
PF_DENSE_RP_INST(pf_dense_rp_q3, 3u)

// Prefill on inputs already scaled and transformed by t3_prepare_f32. Each thread needs 16 weights: 52 bits from a
// circular row of 24 half-words, starting on a half-word.
struct WT3 {
    typedef t3_unit U;
    device const t3_unit *u; uint local0, nb, nvalid; threadgroup const uint *lut;
    struct Raw { half d; uint lo, hi; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid >> 1;
        r.d = 0.h; r.lo = 0; r.hi = 0;
        if (i >= nvalid) return;
        uint row = local0 + i, rr = row & 3u, h = 21u - 3u * (((k0 & 127u) >> 4) + (tid & 1u));
        device const t3_unit &w = u[(row >> 2) * nb + (k0 >> 7)];
        r.d = w.d[rr];
        r.lo = uint(w.b[h][rr]) | (uint(w.b[h + 1u][rr]) << 16u);
        r.hi = uint(w.b[h + 2u][rr]) | (uint(w.b[h == 21u ? 0u : h + 3u][rr]) << 16u);
    }
    half2 pair(uint i) const { return as_type<half2>(lut[i & 511u] ^ ((i & 512u) ? 0x80008000u : 0u)); }
    void deq(thread float *v, thread const Raw &r, uint, uint) const {
        uint c[4] = {r.hi >> 4, (r.lo >> 24) | (r.hi << 8), r.lo >> 12, r.lo};
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            float4 f = float4(half4(pair(c[j] >> 6), pair(c[j]))) * float(r.d);
            v[4 * j] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w;
        }
    }
};
struct WS2 {
    typedef s2_unit U;
    device const s2_unit *u; uint local0, nb, nvalid; threadgroup const uint *lut;
    struct Raw { half d; uint q; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid >> 1;
        r.d = 0.h; r.q = 0;
        if (i >= nvalid) return;
        uint row = local0 + i, rr = row & 3u, h = 2u * (((k0 & 127u) >> 4) + (tid & 1u));
        device const s2_unit &w = u[(row >> 2) * nb + (k0 >> 7)];
        r.d = w.d[rr];
        r.q = uint(w.b[h][rr]) | (uint(w.b[h + 1u][rr]) << 16u);
    }
    void deq(thread float *v, thread const Raw &r, uint, uint) const {
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            float4 f = float4(s2_values((r.q >> (8u * j)) & 255u)) * float(r.d);
            v[4 * j] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w;
        }
    }
};
template <uint MODE, typename WL>
inline void pf_dense_rot(device const char *Rp, device const float *x0, device const float *x1, device const float *x2, device float *y,
                         constant PSEG &p, threadgroup float *sm, threadgroup const uint *lut, uint2 tgp, uint tid, uint sg) {
    uint row_tg = tgp.x * PR, tok0 = tgp.y * PT;
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(PR, s.rows - local0) : 0;
    if (nvalid == 0) return;
    WL wl{(device const typename WL::U *)(Rp + s.w_off), local0, p.cols >> 7, nvalid, lut};
    XDense xl{s.in == 0 ? x0 : s.in == 1 ? x1 : x2, p.xts[s.in], p.ntok, tok0};
    gemm_run<MODE>(wl, xl, p.cols, sm, tid, sg, p.ntok - tok0);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (tok0 + t >= p.ntok || r >= nvalid) continue;
        y[(tok0 + t) * p.yts + s.out_off + local0 + r] = sm[t * 64 + r];
    }
}
template <uint MODE>
kernel void pf_dense_t3(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                        device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                        device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    threadgroup uint lut[512];
    for (uint i = tid; i < 512u; i += 128u) lut[i] = as_type<uint>(T3_LUT_U16[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pf_dense_rot<MODE, WT3>(Rp, x0, x1, x2, y, p, sm, lut, tgp, tid, sg);
}
PF_INST(pf_dense_t3, device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint, uint)
template <uint MODE>
kernel void pf_dense_s2(device const char *Rp [[buffer(0)]], device const float *x0 [[buffer(1)]],
                        device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                        device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    pf_dense_rot<MODE, WS2>(Rp, x0, x1, x2, y, p, sm, nullptr, tgp, tid, sg);
}
PF_INST(pf_dense_s2, device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint, uint)

struct WQ4KGluRp {
    device const q4k_sb4 *We; uint j0;
    struct Raw { half d, dmin; uchar s0, s1, s2; uint4 q; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid >> 1, h = tid & 1u;
        uint u = (j0 + (i & 31u)) >> 1, rr = (i >= 32u ? 2u : 0u) + (i & 1u);
        uint sb = k0 >> 8, js = (k0 & 255u) >> 5, g = js >> 1;
        device const q4k_sb4 *sbh = We + ulong(u) * 9u + sb;
        uint4 hd = sbh->hd[rr];
        half2 dd = as_type<half2>(hd.x);
        r.d = dd.x; r.dmin = dd.y;
        uint scw[3] = {hd.y, hd.z, hd.w};
        auto scb = [&](uint idx) -> uchar { return uchar((scw[idx >> 2] >> ((idx & 3u) * 8u)) & 0xFFu); };
        if (js < 4u) { r.s0 = scb(js); r.s1 = scb(js + 4u); r.s2 = 0; }
        else { r.s0 = scb(js + 4u); r.s1 = scb(js - 4u); r.s2 = scb(js); }
        uint2 qa = sbh->qs[rr][g * 4u + h * 2u], qb = sbh->qs[rr][g * 4u + h * 2u + 1u];
        r.q = uint4(qa.x, qa.y, qb.x, qb.y);
    }
    void deq(thread float *v, thread const Raw &r, uint, uint k0) const {
        uint js = (k0 & 255u) >> 5;
        float sc, m;
        if (js < 4u) { sc = float(r.s0 & 63); m = float(r.s1 & 63); }
        else { sc = float((r.s0 & 0xF) | ((r.s1 >> 6) << 4)); m = float((r.s0 >> 4) | ((r.s2 >> 6) << 4)); }
        float d = float(r.d) * sc, dm = float(r.dmin) * m;
        uint sh = (js & 1u) ? 4u : 0u;
        for (uint w = 0; w < 4; w++) {
            uint x = r.q[w];
            for (uint j = 0; j < 4; j++) v[4 * w + j] = d * float((x >> (8 * j + sh)) & 0xF) - dm;
        }
    }
};
struct WQ2_0_RP {
    device const q2_unit2 *We; uint row0;
    struct Raw { half d; uchar4 q; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid >> 1, h = tid & 1u, row = row0 + i;
        device const q2_unit2 *u2 = We + (row >> 1);
        uint rr = row & 1u, ib = k0 >> 6, pp = ib >> 1, half_ = ib & 1u;
        uint b0 = ((k0 & 63u) >> 2) + h * 4u;
        r.d = u2->d[pp][half_ * 2u + rr];
        uint sh = half_ * 16u + rr * 8u;
        r.q = uchar4((u2->q[pp][b0 + 0u] >> sh) & 0xFFu, (u2->q[pp][b0 + 1u] >> sh) & 0xFFu,
                     (u2->q[pp][b0 + 2u] >> sh) & 0xFFu, (u2->q[pp][b0 + 3u] >> sh) & 0xFFu);
    }
    void deq(thread float *v, thread const Raw &r, uint, uint) const {
        float d = float(r.d);
        for (uint j = 0; j < 4; j++) {
            float4 f = q2_unpack4(r.q[j]) * d;
            v[4 * j + 0] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w;
        }
    }
};
struct WIQ4NL_RP {
    device const iq4nl_unit2 *We; uint row0;
    struct Raw { half d; uint4 q; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid >> 1, row = row0 + i;
        device const iq4nl_unit2 *u2 = We + (row >> 1);
        uint rr = row & 1u, ib = k0 >> 5;
        r.d = u2->d[ib][rr];
        r.q = uint4(u2->q[ib][0][rr], u2->q[ib][1][rr], u2->q[ib][2][rr], u2->q[ib][3][rr]);
    }
    void deq(thread float *v, thread const Raw &r, uint tid, uint) const {
        uint h = tid & 1u;
        float d = float(r.d);
        for (uint part = 0; part < 4; part++) {
            uchar4 c = as_type<uchar4>(r.q[part]);
            if (h == 0u) {
                v[4 * part + 0] = d * float(kvalues_iq4nl[c.x & 0xF]);
                v[4 * part + 1] = d * float(kvalues_iq4nl[c.y & 0xF]);
                v[4 * part + 2] = d * float(kvalues_iq4nl[c.z & 0xF]);
                v[4 * part + 3] = d * float(kvalues_iq4nl[c.w & 0xF]);
            } else {
                v[4 * part + 0] = d * float(kvalues_iq4nl[c.x >> 4]);
                v[4 * part + 1] = d * float(kvalues_iq4nl[c.y >> 4]);
                v[4 * part + 2] = d * float(kvalues_iq4nl[c.z >> 4]);
                v[4 * part + 3] = d * float(kvalues_iq4nl[c.w >> 4]);
            }
        }
    }
};
struct WQ5_RP {
    device const q5_unit2 *We; uint row0;
    struct Raw { half d; uint qh; uint4 q; };
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid >> 1, row = row0 + i;
        device const q5_unit2 *u2 = We + (row >> 1);
        uint rr = row & 1u, ib = k0 >> 5;
        r.d = u2->d[ib][rr];
        r.qh = u2->qh[ib][rr];
        r.q = uint4(u2->q[ib][0][rr], u2->q[ib][1][rr], u2->q[ib][2][rr], u2->q[ib][3][rr]);
    }
    void deq(thread float *v, thread const Raw &r, uint tid, uint) const {
        uint h = tid & 1u, qh = h ? (r.qh >> 16) : r.qh;
        float d = float(r.d);
        for (uint part = 0; part < 4; part++) {
            uchar4 c = as_type<uchar4>(r.q[part]);
            uint sh = part * 4u;
            uint n0 = h ? (c.x >> 4) : (c.x & 0xF), n1 = h ? (c.y >> 4) : (c.y & 0xF);
            uint n2 = h ? (c.z >> 4) : (c.z & 0xF), n3 = h ? (c.w >> 4) : (c.w & 0xF);
            v[sh + 0] = d * float(int(n0 | (((qh >> (sh + 0)) & 1u) << 4)) - 16);
            v[sh + 1] = d * float(int(n1 | (((qh >> (sh + 1)) & 1u) << 4)) - 16);
            v[sh + 2] = d * float(int(n2 | (((qh >> (sh + 2)) & 1u) << 4)) - 16);
            v[sh + 3] = d * float(int(n3 | (((qh >> (sh + 3)) & 1u) << 4)) - 16);
        }
    }
};
template <uint MODE>
kernel void pf_gate_up_q4_K_rp(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                               device float *act [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                               device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                               device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                               device const float *lora_gu [[buffer(8)]],
                               uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], j0 = tgp.y * 32;
    device const uint *list = lists + e * p.cap;
    WQ4KGluRp wl{(device const q4k_sb4 *)(W + ulong((p.use_map & 1u) ? slot_map[e] : e) * p.expert_stride), j0};
    XGather xl{x, p.xts, list, start, n, 8};
    gemm_run<MODE>(wl, xl, H, sm, tid, sg);
    for (uint i = tid; i < PT * 32; i += 128) {
        uint t = i / 32, u = i % 32;
        if (start + t >= n) continue;
        uint asgn = list[start + t];
        float g = sm[t * 64 + u], up = sm[t * 64 + 32 + u];
        if (p.use_map & 2u) { g += lora_gu[(asgn * 2u) * p.ff + j0 + u]; up += lora_gu[(asgn * 2u + 1u) * p.ff + j0 + u]; }
        act[asgn * p.ff + j0 + u] = softcap(g, 4.f) * sigm(g) * softcap(up, 25.f);
    }
}
template <uint MODE>
kernel void pf_down_q2_0_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                            device float *z [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                            device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                            device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                            uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], row0 = tgp.y * PR;
    device const uint *list = lists + e * p.cap;
    WQ2_0_RP wl{(device const q2_unit2 *)(W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride), row0};
    XGather xl{act, p.ff, list, start, n, 1};
    gemm_run<MODE>(wl, xl, p.ff, sm, tid, sg);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (start + t < n) z[list[start + t] * H + row0 + r] = sm[t * 64 + r];
    }
}
template <uint MODE>
kernel void pf_down_iq4_nl_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                              device float *z [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                              device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                              device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                              uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], row0 = tgp.y * PR;
    device const uint *list = lists + e * p.cap;
    WIQ4NL_RP wl{(device const iq4nl_unit2 *)(W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride), row0};
    XGather xl{act, p.ff, list, start, n, 1};
    gemm_run<MODE>(wl, xl, p.ff, sm, tid, sg);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (start + t < n) z[list[start + t] * H + row0 + r] = sm[t * 64 + r];
    }
}
template <uint MODE>
kernel void pf_down_q5_0_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                            device float *z [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                            device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                            device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                            uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], row0 = tgp.y * PR;
    device const uint *list = lists + e * p.cap;
    WQ5_RP wl{(device const q5_unit2 *)(W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride), row0};
    XGather xl{act, p.ff, list, start, n, 1};
    gemm_run<MODE>(wl, xl, p.ff, sm, tid, sg);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (start + t < n) z[list[start + t] * H + row0 + r] = sm[t * 64 + r];
    }
}
PF_INST(pf_gate_up_q4_K_rp, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, device const float *, uint2, uint, uint)
PF_INST(pf_down_q2_0_rp, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, uint2, uint, uint)
PF_INST(pf_down_iq4_nl_rp, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, uint2, uint, uint)
PF_INST(pf_down_q5_0_rp, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, uint2, uint, uint)

// Four successive 12-bit indices overlap by six bits. Each thread needs
// just 30 bits, starting at bit 168, 144, ..., 0 of a circular 192-bit row.
struct TQ15Tile {
    half d;
    uint bits;
    void load(half scale, device const ushort *b, uint r, uint tid, uint k0) {
        uint group = ((k0 & 127u) >> 4) + (tid & 1u);
        uint pos = 168u - 24u * group;
        uint word = pos >> 5, shift = pos & 31u;
        uint next = word == 5u ? 0u : word + 1u;
        uint lo = uint(b[TQ15_HALF(r, 2u * word)]) | (uint(b[TQ15_HALF(r, 2u * word + 1u)]) << 16u);
        uint hi = uint(b[TQ15_HALF(r, 2u * next)]) | (uint(b[TQ15_HALF(r, 2u * next + 1u)]) << 16u);
        bits = (lo >> shift) | (shift ? hi << ((32u - shift) & 31u) : 0u);
        d = scale;
    }
    void expand(thread float *v, threadgroup const uint *lut) const {
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint index = (bits >> (18u - 6u * j)) & 0xfffu;
            float4 f = float4(tq15_unpack4_tg512(lut, index)) * float(d);
            v[4 * j + 0] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w;
        }
    }
};
struct WTQ15GluRp {
    device const tq15_gu_unit4 *We; uint j0; threadgroup const uint *tg_lut;
    typedef TQ15Tile Raw;
    void deq(thread float *v, thread const Raw &r, uint, uint) const { r.expand(v, tg_lut); }
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint i = tid >> 1;
        uint j = j0 + (i & 31u);
        uint rr = ((i >= 32u) ? 2u : 0u) + (j & 1u);
        device const tq15_gu_unit4 *u4 = We + (j >> 1);
        uint sb = k0 >> 7;
        r.load(u4->d[sb][rr], u4->b[sb], rr, tid, k0);
    }
};
struct WTQ15DnRp {
    device const tq15_dn_unit4 *We; uint row0; threadgroup const uint *tg_lut;
    typedef TQ15Tile Raw;
    void deq(thread float *v, thread const Raw &r, uint, uint) const { r.expand(v, tg_lut); }
    void fetch(thread Raw &r, uint tid, uint k0) const {
        uint row = row0 + (tid >> 1);
        device const tq15_dn_unit4 *u4 = We + (row >> 2);
        uint rr = row & 3u, sb = k0 >> 7;
        r.load(u4->d[sb][rr], u4->b[sb], rr, tid, k0);
    }
};
// Sparse TQ1_5 tiles. Each simdgroup owns sixteen weight rows and
// stages its own eight inputs, avoiding cross-group barriers in the K loop.
template<typename WL>
inline void tq15_small(thread const WL &wl, thread const XGather &xl, uint K,
                       threadgroup float *sm, uint tid, uint sg) {
    uint lane = tid & 31u;
    threadgroup float *wt = sm + sg * 24u * WS;
    threadgroup float *xt = wt + 16u * WS;
    uint token = xl.start + lane / 4;
    // Repeat this tile's first input in padded lanes. Its output is discarded.
    uint row = xl.list[token < xl.count ? token : xl.start] / xl.div;
    device const float *src = xl.x + row * xl.xts + (lane % 4) * 8;
    simdgroup_float8x8 c0(0.f), c1(0.f);
    typename WL::Raw wr;
    wl.fetch(wr, tid, 0);
    for (uint k = 0; k < K; k += 32) {
        float v[16];
        wl.deq(v, wr, tid, k);
        for (uint i = 0; i < 16; i += 4)
            *(threadgroup float4 *)(wt + (lane / 2) * WS + (lane % 2) * 16 + i) = float4(v[i], v[i + 1], v[i + 2], v[i + 3]);
        threadgroup float4 *dst = (threadgroup float4 *)(xt + (lane / 4) * WS + (lane % 4) * 8);
        dst[0] = *(device const float4 *)(src + k);
        dst[1] = *(device const float4 *)(src + k + 4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (k + 32 < K) wl.fetch(wr, tid, k + 32);
        #pragma unroll
        for (uint i = 0; i < 32; i += 8) {
            simdgroup_float8x8 a, b0, b1;
            simdgroup_load(a, xt + i, WS);
            simdgroup_load(b0, wt + i, WS, ulong2(0), true);
            simdgroup_load(b1, wt + 8 * WS + i, WS, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a, b0, c0);
            simdgroup_multiply_accumulate(c1, a, b1, c1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(c0, sm + sg * 16, 64);
    simdgroup_store(c1, sm + sg * 16 + 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
template <uint MODE>
kernel void pf_gate_up_tq15_rp(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                               device float *act [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                               device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                               device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                               device const float *lora_gu [[buffer(8)]],
                               uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    threadgroup uint tg_lut[512];
    ushort2 lu0 = TQ15_LUT_U16[tid], lu1 = TQ15_LUT_U16[tid + 128u];
    uint pk0 = uint(lu0.x) | (uint(lu0.y) << 16);
    uint pk1 = uint(lu1.x) | (uint(lu1.y) << 16);
    tg_lut[tid] = pk0; tg_lut[tid + 256u] = pk0 ^ 0x80008000u;
    tg_lut[tid + 128u] = pk1; tg_lut[tid + 384u] = pk1 ^ 0x80008000u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], j0 = tgp.y * 32;
    device const uint *list = lists + e * p.cap;
    WTQ15GluRp wl{(device const tq15_gu_unit4 *)(W + ulong((p.use_map & 1u) ? slot_map[e] : e) * p.expert_stride), j0, tg_lut};
    XGather xl{x, p.xts, list, start, n, 8};
#ifdef INK_NEO_TQ15
    if (MODE == PF_F32 && n - start <= 8) tq15_small(wl, xl, H, sm, tid, sg);
    else
#endif
        gemm_run<MODE>(wl, xl, H, sm, tid, sg, n - start);
    for (uint i = tid; i < PT * 32; i += 128) {
        uint t = i / 32, u = i % 32;
        if (start + t >= n) continue;
        uint asgn = list[start + t];
        float g = sm[t * 64 + u], up = sm[t * 64 + 32 + u];
        if (p.use_map & 2u) { g += lora_gu[(asgn * 2u) * p.ff + j0 + u]; up += lora_gu[(asgn * 2u + 1u) * p.ff + j0 + u]; }
        act[asgn * p.ff + j0 + u] = softcap(g, 4.f) * sigm(g) * softcap(up, 25.f);
    }
}
template <uint MODE>
kernel void pf_down_tq15_rp(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                            device float *z [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                            device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                            device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                            uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[tgf_for(MODE)];
    threadgroup uint tg_lut[512];
    ushort2 lu0 = TQ15_LUT_U16[tid], lu1 = TQ15_LUT_U16[tid + 128u];
    uint pk0 = uint(lu0.x) | (uint(lu0.y) << 16);
    uint pk1 = uint(lu1.x) | (uint(lu1.y) << 16);
    tg_lut[tid] = pk0; tg_lut[tid + 256u] = pk0 ^ 0x80008000u;
    tg_lut[tid + 128u] = pk1; tg_lut[tid + 384u] = pk1 ^ 0x80008000u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 tl = tiles[tgp.x];
    uint e = tl.x, start = tl.y, n = counts[e], row0 = tgp.y * PR;
    device const uint *list = lists + e * p.cap;
    WTQ15DnRp wl{(device const tq15_dn_unit4 *)(W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride), row0, tg_lut};
    XGather xl{act, p.ff, list, start, n, 1};
#ifdef INK_NEO_TQ15
    if (MODE == PF_F32 && n - start <= 8) tq15_small(wl, xl, p.ff, sm, tid, sg);
    else
#endif
        gemm_run<MODE>(wl, xl, p.ff, sm, tid, sg, n - start);
    for (uint i = tid; i < PT * PR; i += 128) {
        uint t = i / PR, r = i % PR;
        if (start + t < n) z[list[start + t] * H + row0 + r] = sm[t * 64 + r];
    }
}
#ifdef INK_NEO_TQ15
// Experts that only a few tokens use. A short pass has about four tokens per expert, and the tiles above always pay for
// eight or more. Like the decode kernels, these multiply straight from the codes, for exactly the tokens there are (1 to 8).
// gate/up takes about 20 + 11 us per token on the Neo, against 120 us for up to 8 above. They meet near 20 tokens.
// x holds rotated half inputs, one row per token (gate/up) or per assignment (down). 8 simdgroups, 64 rows per group.
template <uint M>
inline void pf_gate_up_tq15_few_rows(device const char *We, constant PMOE &p, device float *act, device const float *lora_gu,
                                     threadgroup const tq15_wide_lut &lut, device const half4 *x, thread const uint *asgn,
                                     uint j_base, uint lane) {
    tq15_rows_in<M> in;
    for (uint t = 0; t < M; t++) in.x[t] = x + (asgn[t] >> 3) * (H / 4u) + lane;
    tq15_gate_up_rows<M, (M == 1u ? 4u : M == 2u ? 2u : 1u)>(We, p, act, lora_gu, &lut, in, asgn, j_base, lane);
}
template <uint M>
inline void pf_down_tq15_few_rows(device const char *We, device float *z, threadgroup const tq15_wide_lut &lut,
                                  device const half4 *x, thread const uint *asgn, uint row_base, uint lane) {
    tq15_rows_in<M> in;
    for (uint t = 0; t < M; t++) in.x[t] = x + asgn[t] * 288u + lane;
    tq15_down_rows<M, (M <= 2u ? 2u : 1u), 2>(We, z, &lut, in, asgn, row_base, lane);
}
#define PF_FEW(n, fn, ...) switch (n) { \
    case 1: fn<1>(__VA_ARGS__); break; case 2: fn<2>(__VA_ARGS__); break; case 3: fn<3>(__VA_ARGS__); break; \
    case 4: fn<4>(__VA_ARGS__); break; case 5: fn<5>(__VA_ARGS__); break; case 6: fn<6>(__VA_ARGS__); break; \
    case 7: fn<7>(__VA_ARGS__); break; default: fn<8>(__VA_ARGS__); break; }
kernel void pf_gate_up_tq15_few(device const char *W [[buffer(0)]], device const half4 *x [[buffer(1)]],
                                device float *act [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                                device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                                device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                                device const float *lora_gu [[buffer(8)]],
                                uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup tq15_wide_lut lut;
    tq15_wide_init(lut, sg * 32u + lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint e = tiles[tgp.x].x, start = tiles[tgp.x].y, n = min(8u, counts[e] - start);
    uint j_base = (tgp.y * 32u + sg * 4u) * 2u;
    uint asgn[8];
    for (uint k = 0; k < n; k++) asgn[k] = lists[e * p.cap + start + k];
    device const char *We = W + ulong((p.use_map & 1u) ? slot_map[e] : e) * p.expert_stride;
    PF_FEW(n, pf_gate_up_tq15_few_rows, We, p, act, lora_gu, lut, x, asgn, j_base, lane)
}
kernel void pf_down_tq15_few(device const char *W [[buffer(0)]], device const half4 *x [[buffer(1)]],
                             device float *z [[buffer(2)]], constant PMOE &p [[buffer(3)]],
                             device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                             device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]],
                             uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup tq15_wide_lut lut;
    tq15_wide_init(lut, sg * 32u + lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint e = tiles[tgp.x].x, start = tiles[tgp.x].y, n = min(8u, counts[e] - start);
    uint row_base = (tgp.y * 8u + sg) * 8u;
    uint asgn[8];
    for (uint k = 0; k < n; k++) asgn[k] = lists[e * p.cap + start + k];
    device const char *We = W + ulong(p.use_map ? slot_map[e] : e) * p.expert_stride;
    PF_FEW(n, pf_down_tq15_few_rows, We, z, lut, x, asgn, row_base, lane)
}
#undef PF_FEW
#endif
PF_INST(pf_gate_up_tq15_rp, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, device const float *, uint2, uint, uint)
PF_INST(pf_down_tq15_rp, device const char *, device const float *, device float *, constant PMOE &, device const uint *, device const uint *, device const uint2 *, constant uint *, uint2, uint, uint)

// ================================================================ Expert weights stored as XOR codes (tools/xor_trellis)
// A weight is +-0.86 +-0.48 times its row's block scale, or +-0.80 +-0.47 +-0.235 in the 1.5 and 2-bit codes. The signs of every
// weight are parities of the few stored bits around it, so 128 weights unpack with XORs and rotations of whole words. Inputs are rounded to 5 bits (4 for the smaller sign) with one
// step per block and split into bit planes, and a dot product is then XOR and popcount. Lane i of a simdgroup computes
// four rows. A round of up to 8 tokens shares the unpacked weights. Every path runs xor_rows, so they agree bit for bit.
#ifdef INK_XOR_GU
template <uint CODE> struct xor_code;
template <> struct xor_code<100> {   // one stored bit a weight
    enum : uint { WORDS = 4, PLANES = 2 };
    static void unpack(device const uint4 *b, thread uint4 *w) {   // w[0..3] the larger sign, w[4..7] the smaller
      uint4 q0_0_0 = b[0];
      uint4 q0_0_1 = rotate(uint4(b[0]), uint4(1u));
      uint4 q0_0_2 = rotate(uint4(b[0]), uint4(2u));
      uint4 q0_1_0 = b[1];
      uint4 q0_1_1 = rotate(uint4(b[1]), uint4(1u));
      uint4 q0_1_2 = rotate(uint4(b[1]), uint4(2u));
      uint4 q0_2_0 = b[2];
      uint4 q0_2_1 = rotate(uint4(b[2]), uint4(1u));
      uint4 q0_2_2 = rotate(uint4(b[2]), uint4(2u));
      uint4 q0_3_0 = b[3];
      uint4 q0_3_1 = rotate(uint4(b[3]), uint4(1u));
      uint4 q0_3_2 = rotate(uint4(b[3]), uint4(2u));
      uint4 q0_3_3 = rotate(uint4(b[3]), uint4(3u));
      w[0] = q0_0_0 ^ q0_3_1 ^ q0_2_1 ^ q0_3_2 ^ q0_0_2 ^ q0_3_3;
      w[1] = q0_1_0 ^ q0_0_0 ^ q0_3_1 ^ q0_0_1 ^ q0_1_2 ^ q0_0_2;
      w[2] = q0_2_0 ^ q0_1_0 ^ q0_0_0 ^ q0_1_1 ^ q0_2_2 ^ q0_1_2;
      w[3] = q0_3_0 ^ q0_2_0 ^ q0_1_0 ^ q0_2_1 ^ q0_3_2 ^ q0_2_2;
      w[4] = q0_3_1 ^ q0_0_1 ^ q0_3_3;
      w[5] = q0_0_0 ^ q0_1_1 ^ q0_0_2;
      w[6] = q0_1_0 ^ q0_2_1 ^ q0_1_2;
      w[7] = q0_2_0 ^ q0_3_1 ^ q0_2_2;
    }
};
template <> struct xor_code<125> {   // five stored bits per four weights
    enum : uint { WORDS = 5, PLANES = 2 };
    static void unpack(device const uint4 *b, thread uint4 *w) {   // w[0..3] the larger sign, w[4..7] the smaller
      uint4 q0_0_0 = b[0];
      uint4 q0_0_1 = rotate(uint4(b[0]), uint4(1u));
      uint4 q1_0_0 = b[1];
      uint4 q1_0_1 = rotate(uint4(b[1]), uint4(1u));
      uint4 q2_0_0 = b[2];
      uint4 q2_0_1 = rotate(uint4(b[2]), uint4(1u));
      uint4 q3_0_0 = b[3];
      uint4 q3_0_1 = rotate(uint4(b[3]), uint4(1u));
      uint4 q4_0_0 = b[4];
      uint4 q4_0_1 = rotate(uint4(b[4]), uint4(1u));
      w[0] = q1_0_0 ^ q3_0_0 ^ q4_0_0 ^ q0_0_1;
      w[4] = q3_0_0 ^ q0_0_1 ^ q2_0_1 ^ q3_0_1 ^ q4_0_1;
      w[1] = q2_0_0 ^ q4_0_1;
      w[5] = q1_0_0 ^ q2_0_0 ^ q1_0_1 ^ q2_0_1 ^ q4_0_1;
      w[2] = q1_0_0 ^ q3_0_0 ^ q3_0_1 ^ q4_0_1;
      w[6] = q1_0_0 ^ q2_0_0 ^ q3_0_0 ^ q4_0_0 ^ q0_0_1 ^ q2_0_1 ^ q3_0_1 ^ q4_0_1;
      w[3] = q0_0_0 ^ q2_0_0 ^ q3_0_0 ^ q0_0_1 ^ q1_0_1 ^ q2_0_1 ^ q3_0_1;
      w[7] = q3_0_0 ^ q4_0_0 ^ q2_0_1 ^ q4_0_1;
    }
};
template <> struct xor_code<150> {   // three stored bits per two weights
    enum : uint { WORDS = 6, PLANES = 3 };
    static void unpack(device const uint4 *b, thread uint4 *w) {   // four words a sign plane, largest first
      uint4 q0_0_0 = b[0];
      uint4 q0_0_1 = rotate(uint4(b[0]), uint4(1u));
      uint4 q0_1_0 = b[1];
      uint4 q0_1_1 = rotate(uint4(b[1]), uint4(1u));
      uint4 q0_1_2 = rotate(uint4(b[1]), uint4(2u));
      uint4 q1_0_0 = b[2];
      uint4 q1_0_1 = rotate(uint4(b[2]), uint4(1u));
      uint4 q1_1_0 = b[3];
      uint4 q1_1_1 = rotate(uint4(b[3]), uint4(1u));
      uint4 q1_1_2 = rotate(uint4(b[3]), uint4(2u));
      uint4 q2_0_0 = b[4];
      uint4 q2_0_1 = rotate(uint4(b[4]), uint4(1u));
      uint4 q2_1_0 = b[5];
      uint4 q2_1_1 = rotate(uint4(b[5]), uint4(1u));
      w[0] = q1_0_0 ^ q2_0_0 ^ q0_1_2 ^ q2_0_1;
      w[4] = q1_0_0 ^ q0_1_1 ^ q1_0_1 ^ q2_1_1 ^ q2_0_1;
      w[8] = q0_1_1 ^ q2_1_1;
      w[1] = q0_0_0 ^ q1_0_0 ^ q2_0_0 ^ q0_1_1 ^ q0_0_1 ^ q1_1_2;
      w[5] = q1_0_0 ^ q1_1_1 ^ q1_0_1 ^ q2_1_1 ^ q2_0_1;
      w[9] = q0_1_1 ^ q0_0_1 ^ q2_1_1;
      w[2] = q1_1_0 ^ q2_1_0 ^ q0_0_1 ^ q2_1_1;
      w[6] = q1_1_0 ^ q0_0_0 ^ q1_1_1 ^ q2_0_0 ^ q2_1_1;
      w[10] = q0_0_0 ^ q2_0_0;
      w[3] = q0_1_0 ^ q1_1_0 ^ q2_1_0 ^ q0_0_0 ^ q0_1_1 ^ q1_0_1;
      w[7] = q1_1_0 ^ q1_0_0 ^ q1_1_1 ^ q2_0_0 ^ q2_1_1;
      w[11] = q0_0_0 ^ q0_1_1 ^ q2_0_0;
    }
};
template <> struct xor_code<200> {   // two stored bits a weight
    enum : uint { WORDS = 8, PLANES = 3 };
    static void unpack(device const uint4 *b, thread uint4 *w) {   // four words a sign plane, largest first
      uint4 q0_0_0 = b[0];
      uint4 q0_0_1 = rotate(uint4(b[0]), uint4(1u));
      uint4 q0_1_0 = b[1];
      uint4 q0_1_1 = rotate(uint4(b[1]), uint4(1u));
      uint4 q0_2_0 = b[2];
      uint4 q0_2_1 = rotate(uint4(b[2]), uint4(1u));
      uint4 q0_3_0 = b[3];
      uint4 q0_3_1 = rotate(uint4(b[3]), uint4(1u));
      uint4 q1_0_0 = b[4];
      uint4 q1_0_1 = rotate(uint4(b[4]), uint4(1u));
      uint4 q1_1_0 = b[5];
      uint4 q1_1_1 = rotate(uint4(b[5]), uint4(1u));
      uint4 q1_2_0 = b[6];
      uint4 q1_2_1 = rotate(uint4(b[6]), uint4(1u));
      uint4 q1_3_0 = b[7];
      uint4 q1_3_1 = rotate(uint4(b[7]), uint4(1u));
      w[0] = q0_0_0 ^ q1_0_0 ^ q0_3_1 ^ q0_2_1 ^ q0_1_1 ^ q1_3_1 ^ q1_0_1;
      w[4] = q1_0_0 ^ q0_0_1 ^ q1_3_1 ^ q1_2_1 ^ q1_0_1;
      w[8] = q0_3_1 ^ q0_2_1 ^ q0_1_1 ^ q1_3_1 ^ q1_1_1;
      w[1] = q0_1_0 ^ q1_1_0 ^ q0_0_0 ^ q0_3_1 ^ q0_2_1 ^ q1_0_0 ^ q1_1_1;
      w[5] = q1_1_0 ^ q0_1_1 ^ q1_0_0 ^ q1_3_1 ^ q1_1_1;
      w[9] = q0_0_0 ^ q0_3_1 ^ q0_2_1 ^ q1_0_0 ^ q1_2_1;
      w[2] = q0_2_0 ^ q1_2_0 ^ q0_1_0 ^ q0_0_0 ^ q0_3_1 ^ q1_1_0 ^ q1_2_1;
      w[6] = q1_2_0 ^ q0_2_1 ^ q1_1_0 ^ q1_0_0 ^ q1_2_1;
      w[10] = q0_1_0 ^ q0_0_0 ^ q0_3_1 ^ q1_1_0 ^ q1_3_1;
      w[3] = q0_3_0 ^ q1_3_0 ^ q0_2_0 ^ q0_1_0 ^ q0_0_0 ^ q1_2_0 ^ q1_3_1;
      w[7] = q1_3_0 ^ q0_3_1 ^ q1_2_0 ^ q1_1_0 ^ q1_3_1;
      w[11] = q0_2_0 ^ q0_1_0 ^ q0_0_0 ^ q1_2_0 ^ q1_0_0;
    }
};
constant constexpr uint XB = 5u, XTOK = 8u;   // input bit planes, tokens a round
template <uint CODE, uint SB> struct xor_unit { uchar4 d[(SB + 3u) / 4u * 4u]; uint4 b[SB][xor_code<CODE>::WORDS]; };
// An expert's rows are followed by the inverse scale of every column, in 1/63.75 octaves.
template <uint CODE, uint SB> inline device const uchar4 *xor_cols(device const char *We) {
    return (device const uchar4 *)(We + 576u * sizeof(xor_unit<CODE, SB>));
}
template <uint CODE, uint SB> inline device const xor_unit<CODE, SB> &xor_at(device const char *We, uint r4) {
    return ((device const xor_unit<CODE, SB> *)We)[r4];
}
// Files that mix codes (INK_XOR_MIX) store an expert as 4, 5, 6 or 8 pieces of one size, so a cache has no gaps between experts of
// different sizes. A piece holds the same UNITS units of gate/up and of down. The gate's column scales end the first piece and down's
// the second. An expert is known by its first piece and, in the top four bits, its code. In a cache the first piece holds a table of
// where the others are. In memory a layer starts with a page of its experts, whose pieces follow each other.
#ifdef INK_XOR_MIX
constant constexpr uint XOR_PIECE = 270336u, XOR_LAYER = 4096u;
template <uint CODE> struct xor_mix { enum : uint { UNITS = CODE == 100u ? 144u : CODE == 125u ? 116u : CODE == 150u ? 96u : 72u,
    GATE = UNITS * sizeof(xor_unit<CODE, 18u>), DOWN = UNITS * sizeof(xor_unit<CODE, 9u>) }; };
struct XorExpert {
    device const char *W; uint first, code; bool cached;
    device const char *piece(uint k) const {
        return cached ? W + ulong(((device const ushort *)W)[first * 8u + k]) * XOR_PIECE : W + XOR_LAYER + ulong(first + k) * XOR_PIECE;
    }
};
inline XorExpert xor_expert(device const char *W, uint id, bool cached) { return {W, id & 0xFFFFFFFu, id >> 28, cached}; }
template <uint CODE, uint SB> inline device const xor_unit<CODE, SB> &xor_at(XorExpert e, uint r4) {
    return ((device const xor_unit<CODE, SB> *)(e.piece(r4 / xor_mix<CODE>::UNITS) + (SB == 9u ? xor_mix<CODE>::GATE : 0u)))[r4 % xor_mix<CODE>::UNITS];
}
inline uint xor_cols_off(uint code) {
    return code == 0u ? xor_mix<100>::GATE + xor_mix<100>::DOWN : code == 1u ? xor_mix<125>::GATE + xor_mix<125>::DOWN
         : code == 2u ? xor_mix<150>::GATE + xor_mix<150>::DOWN : xor_mix<200>::GATE + xor_mix<200>::DOWN;
}
#define XOR_WE(id, cached) const XorExpert We = xor_expert(W, (cached) ? slot_map[id] : ((device const uint *)W)[id], cached);
#define XOR_COLS(part, SB) ((device const uchar4 *)(We.piece(SB == 9u ? 1u : 0u) + xor_cols_off(We.code)))
#define XOR_CODE(part, ...) switch (We.code) { case 0u: { constexpr uint CODE = 100u; __VA_ARGS__ } break; case 1u: { constexpr uint CODE = 125u; __VA_ARGS__ } break; \
    case 2u: { constexpr uint CODE = 150u; __VA_ARGS__ } break; default: { constexpr uint CODE = 200u; __VA_ARGS__ } break; }
#else
typedef device const char *XorExpert;
#define XOR_WE(id, cached) device const char *We = W + ulong((cached) ? slot_map[id] : (id)) * p.expert_stride;
#define XOR_COLS(part, SB) xor_cols<part, SB>(We)
#define XOR_CODE(part, ...) { constexpr uint CODE = part; __VA_ARGS__ }
#endif
// Scale, rotate and round one block of one token. Bit b of the offset-binary value of column 4 * i + k is bit i of plane[4 * k ...].
inline void xor_split(float4 x, uchar4 col, threadgroup uint *plane, threadgroup float &step, uint lane) {
    float4 v = fwht128_sg(x * exp2(float4(col) * (1.f / 63.75f) - 2.f), lane), a = abs(v);
    float st = max(simd_max(max(max(a.x, a.y), max(a.z, a.w))), 1e-20f) * (1.f / 15.5f);
    uint4 q = uint4(clamp(int4(floor(v / st)) + 16, 0, 31));
    if (lane == 0u) step = st;
    #pragma unroll
    for (uint b = 0; b < XB; b++) {
        uint4 w = simd_or(((q >> b) & 1u) << lane);
        if (lane < 4u) plane[lane * XB + b] = w[lane];
    }
}
// Signs agree in 128 - popcount(w ^ x) of a plane's columns, and the input is half the signed sum of 2^b over its planes.
// Rows of a reply's kernels take a lane each, or four lanes that share the blocks (Q = 4), see INK_WIDE_GPU.
template <uint CODE, uint SB, uint M, uint Q>
inline void xor_rows(thread float4 *acc, device const xor_unit<CODE, SB> &u, threadgroup const uint *xp, threadgroup const float *step, uint lane) {
    #pragma unroll
    for (uint t = 0; t < M; t++) acc[t] = 0.f;
    for (uint sb = Q > 1u ? lane % Q : 0u; sb < SB; sb += Q) {
        uint4 w[4u * xor_code<CODE>::PLANES];
        xor_code<CODE>::unpack(u.b[sb], w);
        float4 d = exp2(float4(u.d[sb]) * 0.0625f - 12.f);
        #pragma unroll
        for (uint t = 0; t < M; t++) {
            threadgroup const uint *x = xp + (t * SB + sb) * 4u * XB;
            uint4 c0 = 0u, c1 = 0u, c2 = 0u;
            #pragma unroll
            for (uint k = 0; k < 4u; k++) {
                c0 += popcount(w[k] ^ x[k * XB]);
                #pragma unroll
                for (uint b = 1; b < XB; b++) {
                    uint xb = x[k * XB + b];
                    c0 += popcount(w[k] ^ xb) << b;
                    c1 += popcount(w[4u + k] ^ xb) << b;
                    if (xor_code<CODE>::PLANES == 3u) c2 += popcount(w[4u * (xor_code<CODE>::PLANES - 1u) + k] ^ xb) << b;
                }
            }
            if (xor_code<CODE>::PLANES == 3u)
                acc[t] += d * step[t * SB + sb] * (float4(1984 - int4(c0)) * 0.80f + float4(1920 - int4(c1)) * 0.47f + float4(1920 - int4(c2)) * 0.235f);
            else acc[t] += d * step[t * SB + sb] * (float4(1984 - int4(c0)) * 0.86f + float4(1920 - int4(c1)) * 0.48f);
        }
    }
    if (Q > 1u) for (uint t = 0; t < M; t++) acc[t] = quad_sum(acc[t]);
}
// F(M, at) runs M tokens from token at. Measured on the A18 Pro: two tokens at once take twice as long as one after the other.
#define XOR_N(n, F) switch (n) { case 1: F(1, 0u) break; case 2: F(1, 0u) F(1, 1u) break; case 3: F(3, 0u) break; case 4: F(4, 0u) break; \
    case 5: F(5, 0u) break; case 6: F(6, 0u) break; case 7: F(7, 0u) break; default: F(8, 0u) break; }
inline ulong moe_act_row(constant MOE &, uint a) { return a; }
inline ulong moe_act_row(constant PMOE &p, uint a) { return moe_zrow(a, p.zs); }
template <uint CODE, uint M, uint Q, typename P>
inline void xor_gate_up(XorExpert We, constant P &p, device float *act, device const float *lora_gu, threadgroup const uint *xp,
                        threadgroup const float *step, thread const uint *asgn, uint r4, uint lane) {
    float4 acc[M];
    xor_rows<CODE, 18u, M, Q>(acc, xor_at<CODE, 18u>(We, r4), xp, step, lane);
    if (Q > 1u && lane % Q) return;
    #pragma unroll
    for (uint t = 0; t < M; t++) {
        uint a = asgn[t], j = r4 * 2u;
        device float *o = act + moe_act_row(p, a) * p.ff + j;
        float2 gt = acc[t].xy, up = acc[t].zw;
        if (p.use_map & 2u) {
            gt += float2(lora_gu[(a * 2u) * p.ff + j], lora_gu[(a * 2u) * p.ff + j + 1u]);
            up += float2(lora_gu[(a * 2u + 1u) * p.ff + j], lora_gu[(a * 2u + 1u) * p.ff + j + 1u]);
        }
        o[0] = softcap(gt.x, 4.f) * sigm(gt.x) * softcap(up.x, 25.f);
        o[1] = softcap(gt.y, 4.f) * sigm(gt.y) * softcap(up.y, 25.f);
    }
}
template <uint CODE, uint M, uint Q>
inline void xor_down(XorExpert We, device float *z, threadgroup const uint *xp, threadgroup const float *step, thread const uint *asgn, uint r4, uint lane) {
    float4 acc[M];
    xor_rows<CODE, 9u, M, Q>(acc, xor_at<CODE, 9u>(We, r4), xp, step, lane);
    if (Q > 1u && lane % Q) return;
    #pragma unroll
    for (uint t = 0; t < M; t++) {
        device float *o = z + asgn[t] * H + r4 * 4u;
        o[0] = acc[t].x; o[1] = acc[t].y; o[2] = acc[t].z; o[3] = acc[t].w;
    }
}
// Threadgroups of six simdgroups, three an expert. A lane waits for memory at every block of its row, so with many GPU cores
// replies give a row to four lanes (INK_WIDE_GPU) and use four times the threadgroups. x_of(t) is the input row of the round's token t.
#ifdef INK_WIDE_GPU
#define XQ 4u
#else
#define XQ 1u
#endif
#define XOR_R4 (tgp.y * (192u / XQ) + (sg * 32u + lane) / XQ)
#define XOR_GROUP uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
#define XOR_SPLIT(CODE, SB, n, x_of) { device const uchar4 *cols = XOR_COLS(CODE, SB); \
    for (uint t = 0; t < (n); t++) { device const float4 *xt = (device const float4 *)(x_of); \
        for (uint sb = sg; sb < SB; sb += 6u) xor_split(xt[sb * 32u + lane], cols[sb * 32u + lane], xp + (t * SB + sb) * 4u * XB, step[t * SB + sb], lane); } \
    threadgroup_barrier(mem_flags::mem_threadgroup); }

kernel void moe_gate_up_xor(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *act [[buffer(2)]],
                            constant MOE &p [[buffer(3)]], device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                            constant uint *slot_map [[buffer(6)]], device const float *lora_gu [[buffer(7)]], XOR_GROUP) {
    uint slot = tgp.x, mask = (p.use_map >> 8) & 0xFFu, r4 = XOR_R4;
    if (mask && !((mask >> slot) & 1u)) return;
    threadgroup uint xp[18u * 4u * XB]; threadgroup float step[18];
    uint ids[8]; float wts[8];
    topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
    XOR_WE(ids[slot], p.use_map & 1u)
    XOR_SPLIT(INK_XOR_GU, 18u, 1u, x)
    XOR_CODE(INK_XOR_GU, xor_gate_up<CODE, 1, XQ>(We, p, act, lora_gu, xp, step, &slot, r4, lane);)
}
kernel void moe_down_xor_z(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]], device float *z [[buffer(2)]],
                           constant MOE &p [[buffer(3)]], device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                           constant uint *slot_map [[buffer(6)]], XOR_GROUP) {
    uint slot = tgp.x, mask = (p.use_map >> 8) & 0xFFu, r4 = XOR_R4;
    if (mask && !((mask >> slot) & 1u)) return;
    threadgroup uint xp[9u * 4u * XB]; threadgroup float step[9];
    uint ids[8]; float wts[8];
    topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts);
    XOR_WE(ids[slot], p.use_map & 1u)
    XOR_SPLIT(INK_XOR_DN, 9u, 1u, act + slot * p.ff)
    XOR_CODE(INK_XOR_DN, xor_down<CODE, 1, XQ>(We, z, xp, step, &slot, r4, lane);)
}
// Several tokens: all of an expert's assignments, in rounds.
kernel void moe_gate_up_xor_b(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *act [[buffer(2)]],
                              constant MOE &p [[buffer(3)]], device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                              device const uint *active [[buffer(6)]], constant uint &xts [[buffer(7)]], constant uint *slot_map [[buffer(8)]],
                              device const float *lora_gu [[buffer(9)]], XOR_GROUP) {
    if (tgp.x >= active[128]) return;
    uint e = active[tgp.x], count = counts[e], r4 = XOR_R4;
    XOR_WE(e, p.use_map & 1u)
    threadgroup uint xp[XTOK * 18u * 4u * XB]; threadgroup float step[XTOK * 18u];
    for (uint base = 0; base < count; base += XTOK) {
        uint n = min(XTOK, count - base), asgn[XTOK];
        for (uint t = 0; t < n; t++) asgn[t] = lists[e * 128u + base + t];
        if (base) threadgroup_barrier(mem_flags::mem_threadgroup);
        XOR_SPLIT(INK_XOR_GU, 18u, n, x + (asgn[t] >> 3) * xts)
        #define F(M, at) xor_gate_up<CODE, M, XQ>(We, p, act, lora_gu, xp + at * 18u * 4u * XB, step + at * 18u, asgn + at, r4, lane);
        XOR_CODE(INK_XOR_GU, XOR_N(n, F))
        #undef F
    }
}
kernel void moe_down_xor_b(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]], device float *z [[buffer(2)]],
                           constant MOE &p [[buffer(3)]], device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                           device const uint *active [[buffer(6)]], constant uint *slot_map [[buffer(7)]], XOR_GROUP) {
    if (tgp.x >= active[128]) return;
    uint e = active[tgp.x], count = counts[e], r4 = XOR_R4;
    XOR_WE(e, p.use_map & 1u)
    threadgroup uint xp[XTOK * 9u * 4u * XB]; threadgroup float step[XTOK * 9u];
    for (uint base = 0; base < count; base += XTOK) {
        uint n = min(XTOK, count - base), asgn[XTOK];
        for (uint t = 0; t < n; t++) asgn[t] = lists[e * 128u + base + t];
        if (base) threadgroup_barrier(mem_flags::mem_threadgroup);
        XOR_SPLIT(INK_XOR_DN, 9u, n, act + asgn[t] * p.ff)
        #define F(M, at) xor_down<CODE, M, XQ>(We, z, xp + at * 9u * 4u * XB, step + at * 9u, asgn + at, r4, lane);
        XOR_CODE(INK_XOR_DN, XOR_N(n, F))
        #undef F
    }
}
// Prefill: a tile is one round.
kernel void pf_gate_up_xor(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *act [[buffer(2)]],
                           constant PMOE &p [[buffer(3)]], device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                           device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]], device const float *lora_gu [[buffer(8)]], XOR_GROUP) {
    uint e = tiles[tgp.x].x, start = tiles[tgp.x].y, n = min(XTOK, counts[e] - start), r4 = tgp.y * 192u + sg * 32u + lane, asgn[XTOK];
    for (uint t = 0; t < n; t++) asgn[t] = lists[e * p.cap + start + t];
    XOR_WE(e, p.use_map & 1u)
    threadgroup uint xp[XTOK * 18u * 4u * XB]; threadgroup float step[XTOK * 18u];
    XOR_SPLIT(INK_XOR_GU, 18u, n, x + moe_xoff(asgn[t] >> 3, p.xts, p.wrap))
    #define F(M, at) xor_gate_up<CODE, M, 1u>(We, p, act, lora_gu, xp + at * 18u * 4u * XB, step + at * 18u, asgn + at, r4, lane);
    XOR_CODE(INK_XOR_GU, XOR_N(n, F))
    #undef F
}
kernel void pf_down_xor(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]], device float *z [[buffer(2)]],
                        constant PMOE &p [[buffer(3)]], device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]],
                        device const uint2 *tiles [[buffer(6)]], constant uint *slot_map [[buffer(7)]], XOR_GROUP) {
    const uint HALF = XTOK / 2u;   // rows 3 to 5 of the grid take the tile's second half: four tokens fit in registers, eight don't
    uint e = tiles[tgp.x].x, start = tiles[tgp.x].y + tgp.y / 3u * HALF, r4 = tgp.y % 3u * 192u + sg * 32u + lane, asgn[HALF];
    if (start >= counts[e]) return;
    uint n = min(HALF, counts[e] - start);
    for (uint t = 0; t < n; t++) asgn[t] = lists[e * p.cap + start + t];
    XOR_WE(e, p.use_map & 1u)
    threadgroup uint xp[HALF * 9u * 4u * XB]; threadgroup float step[HALF * 9u];
    for (uint t = 0; t < n; t++) asgn[t] = uint(moe_zrow(asgn[t], p.zs));
    XOR_SPLIT(INK_XOR_DN, 9u, n, act + asgn[t] * p.xts)
    #define F(M, at) xor_down<CODE, M, 1u>(We, z, xp + at * 9u * 4u * XB, step + at * 9u, asgn + at, r4, lane);
    XOR_CODE(INK_XOR_DN, switch (n) { case 1: F(1, 0u) break; case 2: F(1, 0u) F(1, 1u) break; case 3: F(3, 0u) break; default: F(4, 0u) break; })
    #undef F
}
// Prefill on the matrix units of the M5 and later, for models that are fully in memory. A tile is up to 32 tokens of one expert.
// Its inputs are first scaled and rotated into half precision, tile by tile, with a block's columns in the order of the stored
// words. Then a threadgroup unpacks 64 rows of a block at a time and multiplies. Inputs aren't rounded to 5 bits here.
inline void xor_tc_split(device const uchar4 *cols, device const float4 *xt, device half *out, uint sb, uint lane) {
    float4 v = xt ? fwht128_sg(xt[sb * 32u + lane] * exp2(float4(cols[sb * 32u + lane]) * (1.f / 63.75f) - 2.f), lane) : float4(0.f);
    for (uint k = 0; k < 4u; k++) out[k * 32u + lane] = half(v[k]);
}
template <uint CODE, uint SB>
inline void xor_tc_rows(XorExpert We, device const half *x, threadgroup float *sm, uint unit, uint tid) {
    threadgroup half *Wt = (threadgroup half *)sm;
    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    typedef tensor<device half, extents<int32_t, 128, 32>, tensor_inline> TX;
    auto tW = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(Wt, extents<int32_t, 128, 64>());
    auto cT = op.template get_destination_cooperative_tensor<TX, decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
    const uint r4 = tid >> 3, part = tid & 7u, k = part >> 1, sh = (part & 1u) * 16u;   // 4 rows by 16 columns each
    device const xor_unit<CODE, SB> &u = xor_at<CODE, SB>(We, unit * 16u + r4);
    constexpr bool three = xor_code<CODE>::PLANES == 3u;
    for (uint sb = 0; sb < SB; sb++) {
        uint4 w[4u * xor_code<CODE>::PLANES];
        xor_code<CODE>::unpack(u.b[sb], w);
        const float4 d = exp2(float4(u.d[sb]) * 0.0625f - 12.f);
        const uint4 hi = w[k] >> sh, lo = w[4u + k] >> sh, last = w[4u * (xor_code<CODE>::PLANES - 1u) + k] >> sh;
        #pragma unroll
        for (uint r = 0; r < 4u; r++) {
            const ushort4 a = as_type<ushort4>(half4(half(d[r] * (three ? 0.80f : 0.86f)))), b = as_type<ushort4>(half4(half(d[r] * (three ? 0.47f : 0.48f)))),
                          c3 = as_type<ushort4>(half4(half(d[r] * 0.235f)));
            threadgroup half4 *o = (threadgroup half4 *)(Wt + (r4 * 4u + r) * 128u + part * 16u);
            #pragma unroll
            for (uint c = 0; c < 4u; c++) {   // a stored 1 is a plus
                const ushort4 at = ushort4(c * 4u) + ushort4(0, 1, 2, 3);
                const ushort4 sa = ((ushort4(~ushort(hi[r])) >> at) & 1u) << 15, sb2 = ((ushort4(~ushort(lo[r])) >> at) & 1u) << 15;
                o[c] = as_type<half4>(a ^ sa) + as_type<half4>(b ^ sb2);
                if (three) o[c] += as_type<half4>(c3 ^ (((ushort4(~ushort(last[r])) >> at) & 1u) << 15));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TX tX((device half *)x + sb * 32u * 128u, extents<int32_t, 128, 32>());
        op.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(sm, extents<int32_t, 64, 32>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
constant constexpr uint slot_map[1] = {0u};   // for XOR_WE: these kernels only run models that are fully in memory
#define XOR_TC_ARGS constant PMOE &p [[buffer(3)]], device const uint *counts [[buffer(4)]], device const uint *lists [[buffer(5)]], \
    device const uint2 *tiles [[buffer(6)]], uint2 tgp [[threadgroup_position_in_grid]]
// Grid (tiles, blocks), four simdgroups with eight tokens each.
#define XOR_TC_SPLIT(NAME, CODE, SB, x_of) \
kernel void NAME(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]], device half *out [[buffer(2)]], XOR_TC_ARGS, \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    uint e = tiles[tgp.x].x, start = tiles[tgp.x].y, n = min(32u, counts[e] - start); \
    device half *o = out + ulong(tgp.x * SB + tgp.y) * 4096u; \
    XOR_WE(e, false) \
    device const uchar4 *cols = XOR_COLS(CODE, SB); \
    for (uint t = sg * 8u; t < sg * 8u + 8u; t++) { \
        uint a = t < n ? lists[e * p.cap + start + t] : 0u; \
        xor_tc_split(cols, t < n ? (device const float4 *)(x_of) : nullptr, o + t * 128u, tgp.y, lane); \
    } \
}
XOR_TC_SPLIT(pf_gate_up_xor_x, INK_XOR_GU, 18u, x + ulong(a >> 3) * p.xts)
XOR_TC_SPLIT(pf_down_xor_x, INK_XOR_DN, 9u, x + moe_zrow(a, p.zs) * p.xts)
kernel void pf_gate_up_xor_tc(device const char *W [[buffer(0)]], device const half *x [[buffer(1)]], device float *act [[buffer(2)]], XOR_TC_ARGS,
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[4096];
    uint e = tiles[tgp.x].x, start = tiles[tgp.x].y, n = min(32u, counts[e] - start);
    XOR_WE(e, false)
    XOR_CODE(INK_XOR_GU, xor_tc_rows<CODE, 18u>(We, x + ulong(tgp.x) * 18u * 4096u, sm, tgp.y, tid);)
    for (uint i = tid; i < n * 32u; i += 128u) {   // rows come as two of the gate, then two of up
        uint t = i / 32u, c = i % 32u, at = (c >> 1) * 4u + (c & 1u);
        float g = sm[t * 64u + at], up = sm[t * 64u + at + 2u];
        act[moe_zrow(lists[e * p.cap + start + t], p.zs) * p.ff + tgp.y * 32u + c] = softcap(g, 4.f) * sigm(g) * softcap(up, 25.f);
    }
}
kernel void pf_down_xor_tc(device const char *W [[buffer(0)]], device const half *x [[buffer(1)]], device float *z [[buffer(2)]], XOR_TC_ARGS,
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[4096];
    uint e = tiles[tgp.x].x, start = tiles[tgp.x].y, n = min(32u, counts[e] - start);
    XOR_WE(e, false)
    XOR_CODE(INK_XOR_DN, xor_tc_rows<CODE, 9u>(We, x + ulong(tgp.x) * 9u * 4096u, sm, tgp.y, tid);)
    for (uint i = tid; i < n * 16u; i += 128u) {
        uint t = i / 16u, c = i % 16u;
        *(device float4 *)(z + moe_zrow(lists[e * p.cap + start + t], p.zs) * H + tgp.y * 64u + c * 4u) = *(threadgroup float4 *)(sm + t * 64u + c * 4u);
    }
}
#undef XOR_TC_SPLIT
#undef XOR_TC_ARGS
#undef XOR_N
#undef XOR_SPLIT
#undef XOR_GROUP
#endif

// Keep a group's expert inputs while the next group runs attention, which only uses the first two of a token's four rows.
kernel void pf_keep_x(device float *y [[buffer(0)]], constant uint2 &p [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    device float *row = y + ulong(gid.y) * 4u * H + gid.x;
    if (gid.x < H) row[p.y] = row[p.x];
}
// Routing for prefill: grid (L) x 32. counts must be zeroed first (pf_clear).
kernel void pf_clear(device uint *counts [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i < 128) counts[i] = 0; }
kernel void pf_route(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                     device uint *ids [[buffer(2)]], device float *wts [[buffer(3)]],
                     device atomic_uint *counts [[buffer(4)]], device uint *lists [[buffer(5)]],
                     constant uint &cap_pk [[buffer(6)]], constant uint &first [[buffer(7)]],
                     uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint cap = cap_pk & 0xFFFFu;
    uint K = moe_top_k(cap_pk);
    uint i[8]; float w[8];
    topK(logits + t * 128, bias, lane, K, i, w);
    if (lane < 8u) {
        ids[t * 8 + lane] = i[lane]; wts[t * 8 + lane] = w[lane];
        if (lane < K) {
            uint slot = atomic_fetch_add_explicit(&counts[i[lane]], 1u, memory_order_relaxed);
            lists[i[lane] * cap + slot] = (first + t) * 8 + lane;
        }
    }
}
// Tile plan: tiles of 32 assignments per expert, and the indirect dispatch arguments for the
// gate/up (x 36 unit tiles) and down (x 36 row tiles) GEMMs. Experts with at most few.x assignments
// go in tiles of 8 at few.y instead, for the pf_*_few kernels. Both round differently and the order of a list varies, so
// an expert never uses both: repeated passes stay bit-identical.
kernel void pf_plan(device const uint *counts [[buffer(0)]], device uint2 *tiles [[buffer(1)]],
                    device uint *args [[buffer(2)]], constant uint2 &few [[buffer(3)]], constant uint2 &few_rows [[buffer(4)]],
                    uint t [[thread_position_in_grid]]) {
    if (t != 0) return;
    uint n = 0, m = 0;
    for (uint e = 0; e < 128; e++) {
        uint c = counts[e];
        if (c > few.x) for (uint s0 = 0; s0 < c; s0 += 32) tiles[n++] = uint2(e, s0);
        else for (uint s0 = 0; s0 < c; s0 += 8) tiles[few.y + m++] = uint2(e, s0);
    }
    args[0] = n; args[1] = 36; args[2] = 1;
    args[3] = n; args[4] = 36; args[5] = 1;
    if (few.y == ~0u) m = n;   // no small tiles: these two dispatches prepare the inputs of the big ones
    args[6] = m; args[7] = few_rows.x; args[8] = 1;
    args[9] = m; args[10] = few_rows.y; args[11] = 1;
}
// Add one group's routed tokens per expert to the running totals that decide which experts a reply keeps.
kernel void pf_heat(device const uint *counts [[buffer(0)]], device uint *heat [[buffer(1)]],
                    uint e [[thread_position_in_grid]]) { heat[e] += counts[e]; }
kernel void pf_moe_sum(device const float *z [[buffer(0)]], device const float *wts [[buffer(1)]],
                       device float *m [[buffer(2)]], constant uint &L [[buffer(3)]], constant uint &zs [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x, t = gid.y;
    if (c >= H || t >= L) return;
    float s = 0.f;
    for (uint k = 0; k < zs; k++) { float wk = wts[t * 8 + k]; if (wk != 0.f) s += wk * z[(t * zs + k) * H + c]; }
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

// GPU-side conv-state rollback (linear or arbitrary tree path) and zeroing across all visits.
struct ConvRbParams { uint n_visits; uint L; uint conv_stride; uint hist_stride; uint hidx[3]; uint pad; };
kernel void conv_rollback(device float4 *conv_buf [[buffer(0)]], device const float4 *hist_buf [[buffer(1)]],
                          constant ConvRbParams &p [[buffer(2)]],
                          uint vi [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    if (vi >= p.n_visits) return;
    const uint KV4 = 1024 / 4;          // 256 float4s
    const uint H4 = 2304 / 4;           // 576 float4s
    const uint s_v = 3 * KV4;
    const uint s_a = 6 * KV4;
    const uint s_f = 6 * KV4 + 3 * H4;
    const uint h_v = (3 + p.L) * KV4;
    const uint h_a = 2 * (3 + p.L) * KV4;
    const uint h_f = h_a + (3 + p.L) * H4;
    device float4 *cs = conv_buf + vi * (p.conv_stride / 4);
    device const float4 *hs = hist_buf + vi * (p.hist_stride / 4);
    for (uint r = 0; r < 3; r++) {
        uint hi = p.hidx[r];
        for (uint i = tid; i < KV4; i += 256) {
            cs[r * KV4 + i] = hs[hi * KV4 + i];
            cs[s_v + r * KV4 + i] = hs[h_v + hi * KV4 + i];
        }
        for (uint i = tid; i < H4; i += 256) {
            cs[s_a + r * H4 + i] = hs[h_a + hi * H4 + i];
            cs[s_f + r * H4 + i] = hs[h_f + hi * H4 + i];
        }
    }
}
// Compact accepted non-spine tree KV slots pos+path[k] -> pos+k (for k = 1..n_keep-1, increasing order).
// Grid: 8 KV heads, 64 threads/TG (each thread copies uint2 = 8 B chunks of K and V).
struct KVCompParams { uint pos; uint slot_mod; uint kv_stride; uint n_keep; uint head_u2; uint pad; uint path[16]; };
kernel void kv_compact_visit(device uint2 *K [[buffer(0)]], device uint2 *V [[buffer(1)]],
                             constant KVCompParams &p [[buffer(2)]],
                             uint hk [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint hu2 = p.head_u2;
    ulong hbase = ulong(hk) * p.kv_stride * hu2;
    for (uint k = 1; k < p.n_keep; k++) {
        uint src_pos = p.pos + p.path[k], dst_pos = p.pos + k;
        if (src_pos == dst_pos) continue;
        uint sslot = p.slot_mod ? src_pos % p.slot_mod : src_pos;
        uint dslot = p.slot_mod ? dst_pos % p.slot_mod : dst_pos;
        device uint2 *Kd = K + hbase + ulong(dslot) * hu2;
        device const uint2 *Ks = K + hbase + ulong(sslot) * hu2;
        device uint2 *Vd = V + hbase + ulong(dslot) * hu2;
        device const uint2 *Vs = V + hbase + ulong(sslot) * hu2;
        for (uint i = tid; i < hu2; i += 64) { Kd[i] = Ks[i]; Vd[i] = Vs[i]; }
        threadgroup_barrier(mem_flags::mem_device);
    }
}
kernel void conv_zero(device float4 *conv_buf [[buffer(0)]], constant uint &total_f4 [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < total_f4) conv_buf[gid] = float4(0.f);
}

// Attention prologue for prefill: grid (136 head-roles, L tokens), fully parallel (k/v convs read
// their inputs directly). State is saved afterwards with pf_conv_save.
struct QKVP { uint pos; uint is_global; uint ring; uint L; float conv_scale; uint kv_stride;
              ulong qclip_off, relclip_off, relbias_off, kconv_off, vconv_off; };
template <uint KV_FMT>
kernel void pf_qkv_post(device const char *W [[buffer(0)]], device const float *proj [[buffer(1)]],
                        device const float *state [[buffer(2)]], device char *K [[buffer(3)]], device char *V [[buffer(4)]],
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
        kv_store<KV_FMT>(isk ? K : V, p.kv_stride, hk, slot, lane, o);
    } else {
        uint hr = (h - 40) / 4, quarter = (h - 40) % 4;
        uint max_d = min(p.pos + t + 1, 1024u);
        uint e_lo = quarter * 256;
        if (e_lo >= max_d) return;
        uint e_hi = min(e_lo + 256, max_d);
        device const float *g = (device const float *)(W + p.relclip_off) + hr * 16;
        float v = lane < 16 ? pj[3072 + hr * 16 + lane] * g[lane] : 0.f;
        float n = sqrt(simd_sum(v * v));
        v *= min(8.f / (n + 1e-6f), 1.f) * tau;
        float4 r0 = float4(simd_shuffle(v, 0), simd_shuffle(v, 1), simd_shuffle(v, 2), simd_shuffle(v, 3));
        float4 r1 = float4(simd_shuffle(v, 4), simd_shuffle(v, 5), simd_shuffle(v, 6), simd_shuffle(v, 7));
        float4 r2 = float4(simd_shuffle(v, 8), simd_shuffle(v, 9), simd_shuffle(v, 10), simd_shuffle(v, 11));
        float4 r3 = float4(simd_shuffle(v, 12), simd_shuffle(v, 13), simd_shuffle(v, 14), simd_shuffle(v, 15));
        device const float4 *rb4 = (device const float4 *)(W + p.relbias_off);
        for (uint e = e_lo + lane; e < e_hi; e += 32) {
            rel[t * 24 * 1024 + hr * 1024 + e] = dot(rb4[e * 4], r0) + dot(rb4[e * 4 + 1], r1) + dot(rb4[e * 4 + 2], r2) + dot(rb4[e * 4 + 3], r3);
        }
    }
}
KV_INST(pf_qkv_post, device const char *, device const float *, device const float *, device char *, device char *, device float *, device float *, constant QKVP &, uint2, uint2)

// Flash attention for prefill: one simdgroup per (8-query tile, query head). Scores and P.V use
// 8x8 MMA tiles; the online softmax runs in threadgroup memory. Sink: logit sink, value zero.
struct ATTP { uint pos; uint L; uint slot_mod; uint is_global; uint kv_stride; uint pad; };
template <uint KV_FMT>
kernel void pf_attn(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                    device const char *V [[buffer(2)]], device const float *rel [[buffer(3)]],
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
            KVt[i] = key <= qlast ? kv_load_scalar<KV_FMT>(K, p.kv_stride, hk, slot, d) : 0.f;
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
            KVt[i] = key <= qlast ? kv_load_scalar<KV_FMT>(V, p.kv_stride, hk, slot, d) : 0.f;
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
KV_INST(pf_attn, device const float *, device const char *, device const char *, device const float *, device const float *, device float *, constant ATTP &, uint2, uint)

// Exact 4-SG FP32 Flash Attention v2 using simdgroup_float8x8 (for M1-M4 / INK_PF=f32):
// 32 queries x 32 keys per tile (4x less K/V traffic than pf_attn v1), 4-SG parallel softmax,
// overlapped V loads, diagonal-matrix in-register O rescaling with skip-rescale guard, and branchless interior global path.
template <uint KV_FMT>
kernel void pf_attn2_f32_t(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                           device const char *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                           device const float *proj [[buffer(4)]], device float *o [[buffer(5)]],
                           constant ATTP &p [[buffer(6)]],
                           uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float KVt[32 * 128];   // 16 KB: stages Q once, then K and V tiles
    threadgroup float St[32 * 32];     // 4 KB: S scores then P weights
    threadgroup float Dg[4 * 64];      // 1 KB: 4 per-SG 8x8 diagonal rescale matrices
    threadgroup float fac[32];         // 0.125 KB: final 1/l norm
    uint h = tgp.x, hk = h / 3, g0 = tgp.y * 32;
    const float scale = rsqrt(128.f);
    for (uint i = tid; i < 256; i += 128) Dg[i] = 0.f;
    for (uint r = tid / 32; r < 32; r += 4) {
        uint d4 = (tid % 32) * 4;
        float4 qv = g0 + r < p.L ? *(device const float4 *)(q + (g0 + r) * 3072 + h * 128 + d4) * scale : float4(0.f);
        *(threadgroup float4 *)(KVt + r * 128 + d4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qm[16], om[16];
    #pragma unroll
    for (uint dc = 0; dc < 16; dc++) {
        simdgroup_load(qm[dc], KVt + sg * 8 * 128 + dc * 8, 128);
        om[dc] = simdgroup_float8x8(0.f);
    }
    uint row = tid / 4, part = tid & 3u, kbase = part * 8u;
    bool rowvalid = g0 + row < p.L;
    uint qpos = p.pos + g0 + row;
    float m = -INFINITY, l = 0.f;
    if (rowvalid) { m = proj[(g0 + row) * 8664 + 6528 + h]; l = 1.f; }
    uint qfirst = p.pos + g0, qlast = p.pos + min(g0 + 32u, p.L) - 1u;
    uint lo = p.is_global ? 0u : (qfirst >= 1023u ? qfirst - 1023u : 0u);
    device const float *relq = rowvalid ? (rel + (g0 + row) * 24 * 1024 + h * 1024) : rel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kb = lo & ~31u; kb <= qlast; kb += 32) {
        for (uint ri = 0; ri < 8; ri++) {
            uint r = (tid / 32) + ri * 4;
            uint key = kb + r;
            uint slot = p.slot_mod ? key % p.slot_mod : key;
            uint ln = tid % 32;
            *(threadgroup float4 *)(KVt + r * 128 + ln * 4) =
                key <= qlast ? kv_load<KV_FMT>(K, p.kv_stride, hk, slot, ln) : float4(0.f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0(0.f), s1(0.f), s2(0.f), s3(0.f);
        #pragma unroll
        for (uint dc = 0; dc < 16; dc++) {
            simdgroup_float8x8 k0, k1, k2, k3;
            simdgroup_load(k0, KVt +  0 * 128 + dc * 8, 128, ulong2(0, 0), true);
            simdgroup_load(k1, KVt +  8 * 128 + dc * 8, 128, ulong2(0, 0), true);
            simdgroup_load(k2, KVt + 16 * 128 + dc * 8, 128, ulong2(0, 0), true);
            simdgroup_load(k3, KVt + 24 * 128 + dc * 8, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qm[dc], k0, s0);
            simdgroup_multiply_accumulate(s1, qm[dc], k1, s1);
            simdgroup_multiply_accumulate(s2, qm[dc], k2, s2);
            simdgroup_multiply_accumulate(s3, qm[dc], k3, s3);
            if (dc == 7) simdgroup_barrier(mem_flags::mem_none);
        }
        simdgroup_store(s0, St + sg * 8 * 32 +  0, 32);
        simdgroup_store(s1, St + sg * 8 * 32 +  8, 32);
        simdgroup_store(s2, St + sg * 8 * 32 + 16, 32);
        simdgroup_store(s3, St + sg * 8 * 32 + 24, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Overlap V loads into KVt with reading scores from St into registers.
        for (uint ri = 0; ri < 8; ri++) {
            uint r = (tid / 32) + ri * 4;
            uint key = kb + r;
            uint slot = p.slot_mod ? key % p.slot_mod : key;
            uint ln = tid % 32;
            *(threadgroup float4 *)(KVt + r * 128 + ln * 4) =
                key <= qlast ? kv_load<KV_FMT>(V, p.kv_stride, hk, slot, ln) : float4(0.f);
        }
        float sv[8];
        float bm = -INFINITY;
        bool interior = p.is_global && (kb + 31u <= qfirst) && (qfirst - (kb + 31u) >= 1024u);
        if (rowvalid) {
            if (interior) {
                for (uint j = 0; j < 8; j++) {
                    float x = St[row * 32 + kbase + j];
                    sv[j] = x; bm = max(bm, x);
                }
            } else {
                for (uint j = 0; j < 8; j++) {
                    uint key = kb + kbase + j;
                    bool vis = key <= qpos && key >= lo && (p.is_global || qpos - key < 1024);
                    float x = -INFINITY;
                    if (vis) {
                        uint d = qpos - key;
                        x = St[row * 32 + kbase + j] + (d < 1024 ? relq[d] : 0.f);
                    }
                    sv[j] = x; bm = max(bm, x);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 2));
        float f = 1.f;
        if (rowvalid) {
            float mn = max(m, bm);
            f = exp2((m - mn) * LOG2E);
            float sum = 0.f;
            if (interior) {
                for (uint j = 0; j < 8; j++) {
                    float e = exp2((sv[j] - mn) * LOG2E);
                    St[row * 32 + kbase + j] = e;
                    sum += e;
                }
            } else {
                for (uint j = 0; j < 8; j++) {
                    float e = sv[j] == -INFINITY ? 0.f : exp2((sv[j] - mn) * LOG2E);
                    St[row * 32 + kbase + j] = e;
                    sum += e;
                }
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            l = l * f + sum; m = mn;
        } else {
            for (uint j = 0; j < 8; j++) St[row * 32 + kbase + j] = 0.f;
        }
        bool need_scale = simd_any(f != 1.f);
        if (need_scale && part == 0) Dg[sg * 64 + (row & 7u) * 9u] = f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 p0, p1, p2, p3;
        simdgroup_load(p0, St + sg * 8 * 32 +  0, 32);
        simdgroup_load(p1, St + sg * 8 * 32 +  8, 32);
        simdgroup_load(p2, St + sg * 8 * 32 + 16, 32);
        simdgroup_load(p3, St + sg * 8 * 32 + 24, 32);
        if (need_scale) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, Dg + sg * 64, 8);
            #pragma unroll
            for (uint dc = 0; dc < 16; dc++) simdgroup_multiply(om[dc], dm, om[dc]);
        }
        #pragma unroll
        for (uint dc = 0; dc < 16; dc++) {
            simdgroup_float8x8 v0, v1, v2, v3;
            simdgroup_load(v0, KVt +  0 * 128 + dc * 8, 128);
            simdgroup_load(v1, KVt +  8 * 128 + dc * 8, 128);
            simdgroup_load(v2, KVt + 16 * 128 + dc * 8, 128);
            simdgroup_load(v3, KVt + 24 * 128 + dc * 8, 128);
            simdgroup_multiply_accumulate(om[dc], p0, v0, om[dc]);
            simdgroup_multiply_accumulate(om[dc], p1, v1, om[dc]);
            simdgroup_multiply_accumulate(om[dc], p2, v2, om[dc]);
            simdgroup_multiply_accumulate(om[dc], p3, v3, om[dc]);
            if (dc == 7) simdgroup_barrier(mem_flags::mem_none);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0) fac[row] = rowvalid ? 1.f / l : 0.f;
    #pragma unroll
    for (uint dc = 0; dc < 16; dc++) simdgroup_store(om[dc], KVt + sg * 8 * 128 + dc * 8, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid / 32; r < 32; r += 4) {
        if (g0 + r >= p.L) continue;
        uint d4 = (tid % 32) * 4;
        float4 ov = *(threadgroup float4 *)(KVt + r * 128 + d4) * fac[r];
        float4 gv = *(device const float4 *)(proj + (g0 + r) * 8664 + 3456 + h * 128 + d4);
        *(device float4 *)(o + (g0 + r) * 3072 + h * 128 + d4) = ov / (1.f + exp(-gv));
    }
}
template [[host_name("pf_attn2_f32")]] kernel void pf_attn2_f32_t<KV_F32>(device const float *, device const char *, device const char *, device const float *, device const float *, device float *, constant ATTP &, uint2, uint, uint, uint);
template [[host_name("pf_attn2_f32_f16")]] kernel void pf_attn2_f32_t<KV_F16>(device const float *, device const char *, device const char *, device const float *, device const float *, device float *, constant ATTP &, uint2, uint, uint, uint);
template [[host_name("pf_attn2_f32_q8")]] kernel void pf_attn2_f32_t<KV_Q8>(device const float *, device const char *, device const char *, device const float *, device const float *, device float *, constant ATTP &, uint2, uint, uint, uint);
template [[host_name("pf_attn2_f32_q4")]] kernel void pf_attn2_f32_t<KV_Q4>(device const float *, device const char *, device const char *, device const float *, device const float *, device float *, constant ATTP &, uint2, uint, uint, uint);

// Flash attention v2 on Metal 4 tensor units (matmul2d):
// - EXACT=true (default, INK_PF=exact): 32 queries x 32 keys, hi+lo split (~22 bits, matches FP32),
//   4-SG parallel softmax (4 threads/row), overlapped V loads, branchless interior path.
// - EXACT=false (INK_PF=fast): 64 queries x 32 keys (2x less K/V traffic & dequant, 2x larger
//   tensor matmuls), 4-SG parallel softmax (2 threads/row), overlapped V loads, branchless interior path.
template <bool EXACT, uint KV_FMT>
kernel void pf_attn2_t(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                       device const char *V [[buffer(2)]], device const float *rel [[buffer(3)]],
                       device const float *proj [[buffer(4)]], device float *o [[buffer(5)]],
                       constant ATTP &p [[buffer(6)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint QM = EXACT ? 32u : 64u;
    constexpr uint QN = EXACT ? 2u : 1u;
    constexpr float LOG2E = 1.4426950408889634f;
    // EXACT=true : tg = 24 KB (Qh 8 + Ql 8 + KVt 8) + 4 KB (St/Ph/Pl) + 0.14 KB (fac + sg_scale) = 28.14 KB
    // EXACT=false: tg = 24 KB (Qh 16 + KVt 8) + 8 KB (St; aliased as Ph 4 KB + fac 0.25 KB + sg_scale at St+1088) = 32.0 KB exact
    constexpr uint TG_FLOATS = EXACT ? (3 * 32 * 64 + 32 * 32 + 36) : (3 * 32 * 64 + 64 * 32);
    threadgroup float tg[TG_FLOATS];
    threadgroup float *sm = tg;
    threadgroup float *St = tg + 3 * 32 * 64;
    threadgroup half *Qh = (threadgroup half *)sm;
    threadgroup half *Ql = EXACT ? (Qh + 32 * 128) : Qh;
    threadgroup half *KVt = Qh + (EXACT ? 2 * 32 * 128 : 64 * 128);
    threadgroup half *Ph = (threadgroup half *)St;
    threadgroup half *Pl = EXACT ? (Ph + 32 * 32) : Ph;
    threadgroup float *fac = EXACT ? (St + 32 * 32) : (St + 1024);
    threadgroup float *sg_scale = fac + QM;
    uint h = tgp.x, hk = h / 3, g0 = tgp.y * QM;
    const float scale = rsqrt(128.f);
    for (uint r = tid / 32; r < QM; r += 4) {
        uint d4 = (tid % 32) * 4;
        float4 qv = g0 + r < p.L ? *(device const float4 *)(q + (g0 + r) * 3072 + h * 128 + d4) * scale : float4(0.f);
        half4 qh = half4(qv);
        *(threadgroup half4 *)(Qh + r * 128 + d4) = qh;
        if constexpr (EXACT) *(threadgroup half4 *)(Ql + r * 128 + d4) = half4(qv - float4(qh));
    }
    constexpr auto descQKm = matmul2d_descriptor(QM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descQKa = matmul2d_descriptor(QM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descPV  = matmul2d_descriptor(QM, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQKm, execution_simdgroups<4>> opQKm;
    matmul2d<descQKa, execution_simdgroups<4>> opQKa;
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto tQh = tensor<threadgroup half, extents<int32_t, 128, QM>, tensor_inline>(Qh, extents<int32_t, 128, QM>());
    auto tQl = tensor<threadgroup half, extents<int32_t, 128, QM>, tensor_inline>(Ql, extents<int32_t, 128, QM>());
    auto tK  = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(KVt, extents<int32_t, 128, 32>());
    auto tS  = tensor<threadgroup float, extents<int32_t, 32, QM>, tensor_inline>(St, extents<int32_t, 32, QM>());
    auto tPh = tensor<threadgroup half, extents<int32_t, 32, QM>, tensor_inline>(Ph, extents<int32_t, 32, QM>());
    auto tPl = tensor<threadgroup half, extents<int32_t, 32, QM>, tensor_inline>(Pl, extents<int32_t, 32, QM>());
    auto tV  = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(KVt, extents<int32_t, 128, 32>());
    auto cO  = opPV.template get_destination_cooperative_tensor<decltype(tPh), decltype(tV), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.f;

    // 4-SG parallel softmax mapping: EXACT -> 4 threads/row (8 keys each); FAST -> 2 threads/row (16 keys each)
    constexpr uint TPR = EXACT ? 4u : 2u;
    constexpr uint KPT = 32u / TPR;
    uint row = tid / TPR, part = tid & (TPR - 1u), kbase = part * KPT;
    bool rowvalid = g0 + row < p.L;
    uint qpos = p.pos + g0 + row;
    float m = -INFINITY, l = 0.f;
    if (rowvalid) { m = proj[(g0 + row) * 8664 + 6528 + h]; l = 1.f; }
    uint qfirst = p.pos + g0, qlast = p.pos + min(g0 + QM, p.L) - 1u;
    uint lo = p.is_global ? 0u : (qfirst >= 1023u ? qfirst - 1023u : 0u);
    device const float *relq = rowvalid ? (rel + (g0 + row) * 24 * 1024 + h * 1024) : rel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kb = lo & ~31u; kb <= qlast; kb += 32) {
        float4 kf[8];
        for (uint ri = 0; ri < 8; ri++) {
            uint r = (tid / 32) + ri * 4;
            uint key = kb + r;
            uint slot = p.slot_mod ? key % p.slot_mod : key;
            uint ln = tid % 32, d4 = ln * 4;
            if constexpr (EXACT) {
                float4 kv = key <= qlast ? kv_load<KV_FMT>(K, p.kv_stride, hk, slot, ln) : float4(0.f);
                kf[ri] = kv;
                *(threadgroup half4 *)(KVt + r * 128 + d4) = half4(kv);
            } else {
                *(threadgroup half4 *)(KVt + r * 128 + d4) = key <= qlast ? kv_load_h4<KV_FMT>(K, p.kv_stride, hk, slot, ln) : half4(0.h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (EXACT) {
            auto cS = opQKm.template get_destination_cooperative_tensor<decltype(tQh), decltype(tK), float>();
            opQKm.run(tQh, tK, cS);
            opQKa.run(tQl, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ri = 0; ri < 8; ri++) {
                uint r = (tid / 32) + ri * 4, d4 = (tid % 32) * 4;
                half4 kh = half4(kf[ri]);
                *(threadgroup half4 *)(KVt + r * 128 + d4) = half4(kf[ri] - float4(kh));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            opQKa.run(tQh, tK, cS);
            cS.store(tS);
        } else {
            opQKm.run(tQh, tK, tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Overlap global V loads into KVt with reading scores from St into registers.
        for (uint ri = 0; ri < 8; ri++) {
            uint r = (tid / 32) + ri * 4;
            uint key = kb + r;
            uint slot = p.slot_mod ? key % p.slot_mod : key;
            uint ln = tid % 32, d4 = ln * 4;
            if constexpr (EXACT) {
                float4 vv = key <= qlast ? kv_load<KV_FMT>(V, p.kv_stride, hk, slot, ln) : float4(0.f);
                kf[ri] = vv;
                *(threadgroup half4 *)(KVt + r * 128 + d4) = half4(vv);
            } else {
                *(threadgroup half4 *)(KVt + r * 128 + d4) = key <= qlast ? kv_load_h4<KV_FMT>(V, p.kv_stride, hk, slot, ln) : half4(0.h);
            }
        }
        float sv[KPT];
        float bm = -INFINITY;
        bool interior = p.is_global && (kb + 31u <= qfirst) && (qfirst - (kb + 31u) >= 1024u);
        if (rowvalid) {
            if (interior) {
                for (uint j = 0; j < KPT; j++) {
                    float x = St[row * 32 + kbase + j];
                    sv[j] = x; bm = max(bm, x);
                }
            } else {
                for (uint j = 0; j < KPT; j++) {
                    uint key = kb + kbase + j;
                    bool vis = key <= qpos && key >= lo && (p.is_global || qpos - key < 1024);
                    float x = -INFINITY;
                    if (vis) {
                        uint d = qpos - key;
                        x = St[row * 32 + kbase + j] + (d < 1024 ? relq[d] : 0.f);
                    }
                    sv[j] = x; bm = max(bm, x);
                }
            }
        }
        // Barrier ensures all threads finished reading St before Ph/Pl/fac overwrite St, and V is ready in KVt.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bm = max(bm, simd_shuffle_xor(bm, 1));
        if constexpr (EXACT) bm = max(bm, simd_shuffle_xor(bm, 2));
        float f = 1.f;
        if (rowvalid) {
            float mn = max(m, bm);
            f = exp2((m - mn) * LOG2E);
            float sum = 0.f;
            if (interior) {
                for (uint j = 0; j < KPT; j++) {
                    float e = exp2((sv[j] - mn) * LOG2E);
                    half eh = half(e);
                    Ph[row * 32 + kbase + j] = eh;
                    if constexpr (EXACT) Pl[row * 32 + kbase + j] = half((e - float(eh)) * 256.f);
                    sum += e;
                }
            } else {
                for (uint j = 0; j < KPT; j++) {
                    float e = sv[j] == -INFINITY ? 0.f : exp2((sv[j] - mn) * LOG2E);
                    half eh = half(e);
                    Ph[row * 32 + kbase + j] = eh;
                    if constexpr (EXACT) Pl[row * 32 + kbase + j] = half((e - float(eh)) * 256.f);
                    sum += e;
                }
            }
            sum += simd_shuffle_xor(sum, 1);
            if constexpr (EXACT) sum += simd_shuffle_xor(sum, 2);
            l = l * f + sum; m = mn;
            if (part == 0) fac[row] = f;
        } else {
            for (uint j = 0; j < KPT; j++) {
                Ph[row * 32 + kbase + j] = 0.h;
                if constexpr (EXACT) Pl[row * 32 + kbase + j] = 0.h;
            }
            if (part == 0) fac[row] = 1.f;
        }
        bool sg_chg = simd_any(f != 1.f);
        if (lane == 0) sg_scale[sg] = sg_chg ? 1.f : 0.f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg_scale[0] + sg_scale[1] + sg_scale[2] + sg_scale[3]) != 0.f) {
            #pragma unroll
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= fac[idx[1]];
                }
            }
        }
        opPV.run(tPh, tV, cO);
        if constexpr (EXACT) {
            // Add (1/256) * Pl . Vh and Ph . Vl into cO.
            auto cLo = opPV.template get_destination_cooperative_tensor<decltype(tPl), decltype(tV), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cLo.get_capacity(); ++i) if (cLo.is_valid_element(i)) cLo[i] = 0.f;
            opPV.run(tPl, tV, cLo);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ri = 0; ri < 8; ri++) {
                uint r = (tid / 32) + ri * 4, d4 = (tid % 32) * 4;
                half4 vh = half4(kf[ri]);
                *(threadgroup half4 *)(KVt + r * 128 + d4) = half4((kf[ri] - float4(vh)) * 256.f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            opPV.run(tPh, tV, cLo);
            #pragma unroll
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] += cLo[i] * (1.f / 256.f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0) fac[row] = rowvalid ? 1.f / l : 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (EXACT) {
        #pragma unroll
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= fac[idx[1]];
            }
        }
        auto tO = tensor<threadgroup float, extents<int32_t, 128, 32>, tensor_inline>(sm, extents<int32_t, 128, 32>());
        cO.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = tid / 32; r < 32; r += 4) {
            if (g0 + r >= p.L) continue;
            uint d4 = (tid % 32) * 4;
            float4 ov = *(threadgroup float4 *)(sm + r * 128 + d4);
            float4 gv = *(device const float4 *)(proj + (g0 + r) * 8664 + 3456 + h * 128 + d4);
            *(device float4 *)(o + (g0 + r) * 3072 + h * 128 + d4) = ov / (1.f + exp(-gv));
        }
    } else {
        #pragma unroll
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint d = idx[0], r = idx[1];
                if (g0 + r < p.L) {
                    float gv = proj[(g0 + r) * 8664 + 3456 + h * 128 + d];
                    o[(g0 + r) * 3072 + h * 128 + d] = cO[i] * fac[r] / (1.f + exp(-gv));
                }
            }
        }
    }
}
template [[host_name("pf_attn2")]] kernel void pf_attn2_t<true, KV_F32>(device const float *, device const char *, device const char *, device const float *, device const float *, device float *, constant ATTP &, uint2, uint, uint, uint);
template [[host_name("pf_attn2_f16")]] kernel void pf_attn2_t<true, KV_F16>(device const float *, device const char *, device const char *, device const float *, device const float *, device float *, constant ATTP &, uint2, uint, uint, uint);
template [[host_name("pf_attn2_q8")]] kernel void pf_attn2_t<true, KV_Q8>(device const float *, device const char *, device const char *, device const float *, device const float *, device float *, constant ATTP &, uint2, uint, uint, uint);
template [[host_name("pf_attn2_q4")]] kernel void pf_attn2_t<true, KV_Q4>(device const float *, device const char *, device const char *, device const float *, device const float *, device float *, constant ATTP &, uint2, uint, uint, uint);

// Fast prefill attention: 64 queries x 64 keys a step, 8 simdgroups. The matrix products run near the GPU's peak, so this keeps the rest
// small. Keys and values come from pf_kv_window, which unpacks a slice's window once instead of once per 64 queries and query head.
// The softmax reference moves only when a score passes it by 2^11, so the running sums are rarely rescaled.
// Without WINDOW each step unpacks its own keys, for contexts whose window would take too much memory.
struct KVWIN { uint first, last, mod, kv_stride, out_stride; };
template <uint KV_FMT>
kernel void pf_kv_window(device const char *K [[buffer(0)]], device const char *V [[buffer(1)]], device half4 *ko [[buffer(2)]],
                         device half4 *vo [[buffer(3)]], constant KVWIN &p [[buffer(4)]],
                         uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {   // (16, keys) x 32
    const uint hk = g.x & 7u, key = p.first + g.y, slot = p.mod ? key % p.mod : key;
    device half4 *o = (g.x < 8u ? ko : vo) + (ulong(hk) * p.out_stride + g.y) * 32u + lane;
    *o = key <= p.last ? kv_load_h4<KV_FMT>(g.x < 8u ? K : V, p.kv_stride, hk, slot, lane) : half4(0.h);
}
KV_INST(pf_kv_window, device const char *, device const char *, device half4 *, device half4 *, constant KVWIN &, uint2, uint)

// Position scores of every query and distance as one matrix product, [head][token][distance]: grid (24, tokens / 64) x 128.
kernel void pf_rel(device const char *W [[buffer(0)]], device const float *proj [[buffer(1)]], device half *rel [[buffer(2)]],
                   constant QKVP &p [[buffer(3)]], device half *bias [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half vt[64 * 16];
    const uint h = tgp.x, g0 = tgp.y * 64u, two = lane >> 4, c = lane & 15u;
    device const float *g = (device const float *)(W + p.relclip_off) + h * 16u;
    for (uint r = sg * 2u; r < 64u; r += 8u) {
        const uint t = g0 + r + two;
        const float tau = p.is_global ? 1.f + 0.1f * log(max(float(p.pos + t + 1u) / 8192.f, 1.f)) : 1.f;
        const float v = t < p.L ? proj[ulong(t) * 8664u + 3072u + h * 16u + c] * g[c] : 0.f;
        float n = v * v;
        #pragma unroll
        for (uint m = 1u; m < 16u; m <<= 1) n += simd_shuffle_xor(n, ushort(m));
        vt[(r + two) * 16u + c] = half(v * min(8.f / (sqrt(n) + 1e-6f), 1.f) * tau);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(64, 1024, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a = tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline>(vt, extents<int32_t, 16, 64>());
    auto b = tensor<device half, extents<int32_t, 16, 1024>, tensor_inline>(bias, extents<int32_t, 16, 1024>());
    auto o = tensor<device half, extents<int32_t, 1024, 64>, tensor_inline>(rel + (ulong(h) * ((p.L + 63u) & ~63u) + g0) * 1024u, extents<int32_t, 1024, 64>());
    op.run(a, b, o);
}

template <bool C, typename A, typename B> struct pick { typedef A type; };
template <typename A, typename B> struct pick<false, A, B> { typedef B type; };
template <uint KV_FMT, bool WINDOW>
kernel void pf_attn_fast_t(device const float *q [[buffer(0)]], device char *K [[buffer(1)]], device char *V [[buffer(2)]],
                           device const half *rel [[buffer(3)]], device const float *proj [[buffer(4)]], device float *o [[buffer(5)]],
                           constant ATTP &p [[buffer(6)]], device half *qh_buf [[buffer(7)]], uint2 tgp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    typedef typename pick<WINDOW, float, half>::type score;
    threadgroup score St[64 * 64];
    threadgroup half *Ph = (threadgroup half *)St, KVt[WINDOW ? 1 : 64 * 128];
    threadgroup float fac[64];
    threadgroup uint grew[8];
    const uint h = tgp.x, hk = h / 3u, g0 = tgp.y * 64u;
    device half *Qh = qh_buf + (ulong(h) * p.pad + g0) * 128u;
    const float scale = rsqrt(128.f);
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint r = i / 32u, d = i % 32u;
        ((device half4 *)Qh)[i] = g0 + r < p.L ? half4(((device const float4 *)(q + (g0 + r) * 3072u + h * 128u))[d] * scale) : 0.h;
    }
    threadgroup_barrier(mem_flags::mem_device);
    constexpr auto descQK = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    typedef extents<int32_t, 128, 64> RowsT;
    typedef typename pick<WINDOW, device half, threadgroup half>::type KVMem;
    typedef tensor<KVMem, RowsT, tensor_inline> KVTensor;
    auto tQ = tensor<device half, RowsT, tensor_inline>(Qh, RowsT());
    auto tS = tensor<threadgroup score, extents<int32_t, 64, 64>, tensor_inline>(St, extents<int32_t, 64, 64>());
    auto tP = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(Ph, extents<int32_t, 64, 64>());
    auto cO = opPV.template get_destination_cooperative_tensor<decltype(tP), KVTensor, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.f;

    const uint row = tid >> 2, part = tid & 3u, qpos = p.pos + g0 + row;
    const bool ok = g0 + row < p.L;
    const uint qfirst = p.pos + g0, qlast = p.pos + min(g0 + 64u, p.L) - 1u;
    const uint lo = p.is_global || qfirst < 1023u ? 0u : qfirst - 1023u;
    const uint first = p.is_global || p.pos < 1023u ? 0u : (p.pos - 1023u) & ~127u;   // of the window, as the engine sets it
    device const half *relq = ok ? rel + (ulong(h) * p.pad + g0 + row) * 1024u : rel;
    float m = -INFINITY, l = 0.f;   // the sink
    if (ok) { m = proj[(g0 + row) * 8664u + 6528u + h]; l = 1.f; }
    auto load = [&](device const char *src, uint kb) {
        for (uint i = tid; i < 64u * 32u; i += 256u) {
            const uint key = kb + i / 32u, slot = p.slot_mod ? key % p.slot_mod : key;
            ((threadgroup half4 *)KVt)[i] = key <= qlast ? kv_load_h4<KV_FMT>(src, p.kv_stride, hk, slot, i % 32u) : half4(0.h);
        }
    };
    for (uint kb = lo & ~63u; kb <= qlast; kb += 64u) {
        KVMem *Kb, *Vb;
        if constexpr (WINDOW) {
            const ulong at = (ulong(hk) * p.kv_stride + (kb - first)) * 128u;
            Kb = (device half *)K + at; Vb = (device half *)V + at;
        } else {
            Kb = Vb = KVt;
            load(K, kb);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        KVTensor tK(Kb, RowsT()), tV(Vb, RowsT());
        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (!WINDOW) load(V, kb);
        float sv[16], bm = -INFINITY;
        if (p.is_global && kb + 63u <= qfirst && qfirst - (kb + 63u) >= 1024u) {   // past the position scores
            #pragma unroll
            for (uint j = 0; j < 16u; j++) { float x = ok ? float(St[row * 64u + part * 16u + j]) : -INFINITY; sv[j] = x; bm = max(bm, x); }
        } else {
            #pragma unroll
            for (uint j = 0; j < 16u; j++) {
                const uint d = qpos - (kb + part * 16u + j);   // keys after the query wrap around
                const bool vis = ok && kb + part * 16u + j <= qpos && (p.is_global || d < 1024u);
                float x = vis ? float(St[row * 64u + part * 16u + j]) + (d < 1024u ? float(relq[min(d, 1023u)]) : 0.f) : -INFINITY;
                sv[j] = x; bm = max(bm, x);
            }
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 2));
        float f = 1.f;
        if (bm > m + 8.f) { f = exp2((m - bm) * LOG2E); m = bm; }
        if (part == 0u) fac[row] = f;
        const bool any = simd_any(f != 1.f);
        if (lane == 0u) grew[sg] = any;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0.f;
        #pragma unroll
        for (uint j = 0; j < 16u; j++) { float e = exp2((sv[j] - m) * LOG2E); Ph[row * 64u + part * 16u + j] = half(e); sum += e; }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = l * f + sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (grew[0] + grew[1] + grew[2] + grew[3] + grew[4] + grew[5] + grew[6] + grew[7]) {
            #pragma unroll
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] *= fac[cO.get_multidimensional_index(i)[1]];
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0u) fac[row] = ok ? 1.f / l : 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto idx = cO.get_multidimensional_index(i);
        const uint d = idx[0], r = idx[1];
        if (g0 + r < p.L) o[(g0 + r) * 3072u + h * 128u + d] = cO[i] * fac[r] / (1.f + exp(-proj[(g0 + r) * 8664u + 3456u + h * 128u + d]));
    }
}
#define ATT_FAST(name, FMT, WIN) template [[host_name(name)]] kernel void pf_attn_fast_t<FMT, WIN>(device const float *, device char *, device char *, \
    device const half *, device const float *, device float *, constant ATTP &, device half *, uint2, uint, uint, uint);
ATT_FAST("pf_attn_window", KV_F16, true)
ATT_FAST("pf_attn_fast", KV_F32, false)
ATT_FAST("pf_attn_fast_f16", KV_F16, false)
ATT_FAST("pf_attn_fast_q8", KV_Q8, false)
ATT_FAST("pf_attn_fast_q4", KV_Q4, false)
#undef ATT_FAST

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

// Context mixes: grid (4, L), 192 threads (float4). Supports optional path[] indirection for tree accepts.
struct DMIX { ulong mix_off[4]; ulong norm_off[4]; uint pos; uint ring; uint use_path; uint pad; uint path[16]; };
kernel void d_ctxmix(device const float *feat [[buffer(0)]], device float *ctx [[buffer(1)]],
                     device float *frnn [[buffer(2)]], device const char *W [[buffer(3)]],
                     constant DMIX &p [[buffer(4)]],
                     uint2 g [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    uint j = g.x, tk = g.y, t = t2.x;
    uint ftk = p.use_path ? p.path[tk] : tk;
    const uint H4 = H / 4;
    device const float *mw = (device const float *)(W + p.mix_off[j]);
    device const float4 *nw4 = (device const float4 *)(W + p.norm_off[j]);
    device const float4 *f4 = (device const float4 *)(feat + ftk * 4 * H);
    float4 v[PER4]; float ss = 0.f;
    for (uint k = 0; k < PER4; k++) {
        uint idx4 = t + TGN * k;
        v[k] = mw[0] * f4[idx4] + mw[1] * f4[H4 + idx4] + mw[2] * f4[2 * H4 + idx4] + mw[3] * f4[3 * H4 + idx4];
        ss += dot(v[k], v[k]);
    }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    device float4 *o4 = (device float4 *)(j < 3 ? ctx + tk * 4 * H + j * H : frnn + ((p.pos + tk) % p.ring) * H);
    for (uint k = 0; k < PER4; k++) { uint idx4 = t + TGN * k; o4[idx4] = v[k] * inv * nw4[idx4]; }
}

// RMSNorm over a 128-wide head (threadgroup of 128), then NeoX RoPE at position pos.
inline float head_norm_rope(float x, device const float *nw, uint i, uint pos, threadgroup float *tmp, threadgroup float *red, float theta = 1000000.f) {
    float ss = simd_sum(x * x);
    if (i % 32 == 0) red[i / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.f + EPS);
    float y = x * inv * nw[i];
    tmp[i] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint j = i % 64;
    float ang = float(pos) * pow(theta, -float(2 * j) / 128.f);
    float c = cos(ang), s = sin(ang);
    float r = i < 64 ? y * c - tmp[i + 64] * s : y * c + tmp[i - 64] * s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Draft K/V row of a position: layers 0 and 2 (sliding) use rings, layer 1 (global) keeps every
// position. Cache layout [ring | slots | ring][8] of kv_q8_head (136 B / head-slot, 3.76x smaller than FP32).
inline ulong dslot(uint layer, uint pos, uint ring, uint slots) {
    return layer == 0 ? pos % ring : layer == 1 ? ring + pos : ring + slots + pos % ring;
}
inline void dkv_store_q8(device char *buf, ulong head_idx, uint i, float val) {
    uint sg = i >> 5, lane = i & 31u;
    float m = simd_max(abs(val));
    half sh = half(m / 127.f);
    float sc = float(sh);
    float inv = sc > 0.f ? 1.f / sc : 0.f;
    device kv_q8_head *h = (device kv_q8_head *)buf + head_idx;
    h->q[i] = int8_t(clamp(rint(val * inv), -127.f, 127.f));
    if (lane == 0) h->s[sg] = sh;
}
inline float4 dkv_load_q8(device const char *buf, ulong head_idx, uint lane) {
    device const kv_q8_head *h = (device const kv_q8_head *)buf + head_idx;
    char4 q = *(device const char4 *)(h->q + lane * 4);
    return float4(q) * float(h->s[lane >> 3]);
}

// Context K/V into the draft caches: grid (8 kv heads, 3 layers, L), 128 threads.
// kv[t][layer * 2048 + {0: k, 1024: v}]; K/V caches [2*ring + slots][8] kv_q8_head.
struct DKVC { ulong knorm_off[3]; uint pos; uint ring; uint slots; uint kvts; };
kernel void d_kctx_post(device const float *kv [[buffer(0)]], device char *K [[buffer(1)]], device char *V [[buffer(2)]],
                        device const char *W [[buffer(3)]], constant DKVC &p [[buffer(4)]],
                        uint3 g [[threadgroup_position_in_grid]], uint3 i3 [[thread_position_in_threadgroup]]) {
    threadgroup float tmp[128], red[4];
    uint h = g.x, l = g.y, tk = g.z, pos = p.pos + tk, i = i3.x;
    device const float *src = kv + tk * p.kvts + l * 2048;
    float k = head_norm_rope(src[h * 128 + i], (device const float *)(W + p.knorm_off[l]), i, pos, tmp, red);
    ulong hidx = dslot(l, pos, p.ring, p.slots) * 8 + h;
    dkv_store_q8(K, hidx, i, k);
    dkv_store_q8(V, hidx, i, src[1024 + h * 128 + i]);
}

// Block input: row 0 is set by embed_norm_b (anchor); rows 1..7 are the BF16 mask embeddings.
kernel void d_mask_rows(device const ushort *mask [[buffer(0)]], device float *h [[buffer(1)]],
                        uint2 g [[thread_position_in_grid]]) {
    if (g.x < H) h[(1 + g.y) * H + g.x] = bf16f(mask[g.y * H + g.x]);
}

// out[t] = rms(x[t]) * w: grid (L), 192 threads (float4).
kernel void d_norm(device const float *x [[buffer(0)]], device float *out [[buffer(1)]],
                   device const float *nw [[buffer(2)]],
                   uint tk [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[NSG];
    device const float4 *x4 = (device const float4 *)(x + tk * H);
    device float4 *o4 = (device float4 *)(out + tk * H);
    device const float4 *nw4 = (device const float4 *)nw;
    float4 v[PER4]; float ss = 0.f;
    for (uint k = 0; k < PER4; k++) { v[k] = x4[t + TGN * k]; ss += dot(v[k], v[k]); }
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane) / float(H) + EPS);
    for (uint k = 0; k < PER4; k++) { uint idx4 = t + TGN * k; o4[idx4] = v[k] * inv * nw4[idx4]; }
}

// Block q/k post: grid (24 q heads + 8 k heads, 8 rows), 128 threads. qkv rows [8][5120]
// (q 0, k 3072, v 4096). q -> qo [8][3072]; k, v -> the layer's cache slots at n + t.
struct DQKP { ulong qnorm_off, knorm_off; uint n; uint layer; uint ring; uint slots; };
kernel void d_qk_post(device const float *qkv [[buffer(0)]], device float *qo [[buffer(1)]],
                      device char *K [[buffer(2)]], device char *V [[buffer(3)]],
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
        ulong hidx = dslot(p.layer, pos, p.ring, p.slots) * 8 + hk;
        dkv_store_q8(K, hidx, i, k);
        dkv_store_q8(V, hidx, i, row[4096 + hk * 128 + i]);
    }
}

// Small-M tensor-unit Q8_0 matmul for DSpark (L <= 16): 64 weight rows x DM tokens, DK = 64, plain half
// on Metal 4 matmul2d (aliased TG memory, 2x fewer barriers, 1 full Q8_0 block per thread).
// DM = 8 halves matmul work on M1-M4 (no Neural Accelerators); DM = 16 matches M5 Neural Accelerators.
template <uint DM>
kernel void d_q8_tc_t(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                      device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                      device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint DN = 64, DK = 64;
    threadgroup union {
        struct { half Wt[DN * DK]; half Xt[DM * DK]; } s;
        float Ct[DM * DN];
    } tg;
    uint row_tg = tgp.x * DN, tok0 = tgp.y * DM;
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(DN, s.rows - local0) : 0;
    if (nvalid == 0) return;
    device const char *wbase = W + s.w_off + ulong(local0) * p.row_bytes;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint xts = p.xts[s.in];
    constexpr auto desc = matmul2d_descriptor(DM, DN, DK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, extents<int32_t, DK, DM>, tensor_inline>(tg.s.Xt, extents<int32_t, DK, DM>());
    auto tW = tensor<threadgroup half, extents<int32_t, DK, DN>, tensor_inline>(tg.s.Wt, extents<int32_t, DK, DN>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
    uint wi = tid >> 1, wb = tid & 1;
    for (uint k0 = 0; k0 < p.cols; k0 += DK) {
        if (wi < nvalid) {
            device const block_q8_0 *b = (device const block_q8_0 *)(wbase + ulong(wi) * p.row_bytes) + (k0 >> 5) + wb;
            float d = float(b->d);
            device const packed_char4 *q4 = (device const packed_char4 *)b->qs;
            threadgroup half4 *wd = (threadgroup half4 *)(tg.s.Wt + wi * DK + wb * 32);
            #pragma unroll
            for (uint j = 0; j < 8; j++) wd[j] = half4(float4(char4(q4[j])) * d);
        } else {
            threadgroup half4 *wd = (threadgroup half4 *)(tg.s.Wt + wi * DK + wb * 32);
            #pragma unroll
            for (uint j = 0; j < 8; j++) wd[j] = half4(0.h);
        }
        if constexpr (DM == 8) {
            uint xj = tid >> 4, xc = (tid & 15) * 4;
            threadgroup half4 *xd = (threadgroup half4 *)(tg.s.Xt + xj * DK + xc);
            if (tok0 + xj < p.ntok) {
                xd[0] = half4(*(device const float4 *)(xs + (tok0 + xj) * xts + k0 + xc));
            } else {
                xd[0] = half4(0.h);
            }
        } else {
            uint xj = tid >> 3, xc = (tid & 7) * 8;
            threadgroup half4 *xd = (threadgroup half4 *)(tg.s.Xt + xj * DK + xc);
            if (tok0 + xj < p.ntok) {
                device const float4 *xf = (device const float4 *)(xs + (tok0 + xj) * xts + k0 + xc);
                xd[0] = half4(xf[0]); xd[1] = half4(xf[1]);
            } else {
                xd[0] = half4(0.h); xd[1] = half4(0.h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<threadgroup float, extents<int32_t, DN, DM>, tensor_inline>(tg.Ct, extents<int32_t, DN, DM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < DM * DN; i += 128) {
        uint t = i / DN, r = i % DN;
        if (tok0 + t < p.ntok && r < nvalid) y[(tok0 + t) * p.yts + s.out_off + local0 + r] = tg.Ct[i];
    }
}
template [[host_name("d_q8_tc")]]    kernel void d_q8_tc_t<16>(device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint);
template [[host_name("d_q8_tc_m8")]] kernel void d_q8_tc_t<8>(device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint);

// Higher-occupancy DN=32, DM=8, DK=64 tensor-unit Q8_0 matmul (5 KB TG mem, 2x more TGs on small-N projections).
kernel void d_q8_tc_n32(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                        device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                        device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint DM = 8, DN = 32, DK = 64;
    threadgroup union {
        struct { half Wt[DN * DK]; half Xt[DM * DK]; } s;
        float Ct[DM * DN];
    } tg;
    uint row_tg = tgp.x * DN, tok0 = tgp.y * DM;
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(DN, s.rows - local0) : 0;
    if (nvalid == 0) return;
    device const char *wbase = W + s.w_off + ulong(local0) * p.row_bytes;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint xts = p.xts[s.in];
    constexpr auto desc = matmul2d_descriptor(DM, DN, DK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, extents<int32_t, DK, DM>, tensor_inline>(tg.s.Xt, extents<int32_t, DK, DM>());
    auto tW = tensor<threadgroup half, extents<int32_t, DK, DN>, tensor_inline>(tg.s.Wt, extents<int32_t, DK, DN>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
    uint wi = tid >> 2, wb = (tid >> 1) & 1u, wh = (tid & 1u) * 16u;
    uint xj = tid >> 4, xc = (tid & 15u) * 4u;
    for (uint k0 = 0; k0 < p.cols; k0 += DK) {
        threadgroup half4 *wd = (threadgroup half4 *)(tg.s.Wt + wi * DK + wb * 32u + wh);
        if (wi < nvalid) {
            device const block_q8_0 *b = (device const block_q8_0 *)(wbase + ulong(wi) * p.row_bytes) + (k0 >> 5) + wb;
            half d = b->d;
            device const packed_char4 *q4 = (device const packed_char4 *)(b->qs + wh);
            #pragma unroll
            for (uint j = 0; j < 4; j++) wd[j] = half4(char4(q4[j])) * d;
        } else {
            #pragma unroll
            for (uint j = 0; j < 4; j++) wd[j] = half4(0.h);
        }
        threadgroup half4 *xd = (threadgroup half4 *)(tg.s.Xt + xj * DK + xc);
        xd[0] = (tok0 + xj < p.ntok) ? half4(*(device const float4 *)(xs + (tok0 + xj) * xts + k0 + xc)) : half4(0.h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<threadgroup float, extents<int32_t, DN, DM>, tensor_inline>(tg.Ct, extents<int32_t, DN, DM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < DM * DN; i += 128) {
        uint t = i / DN, r = i % DN;
        if (tok0 + t < p.ntok && r < nvalid) y[(tok0 + t) * p.yts + s.out_off + local0 + r] = tg.Ct[i];
    }
}

// Tensor-unit Q4_K matmul (DM=8, DN=32, DK=64): 1 uint4 header load per 256-weight superblock, 1 uint2 qs load/thread.
kernel void d_q4k_tc(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                     device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                     device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                     uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint DM = 8, DN = 32, DK = 64;
    threadgroup union {
        struct { half Wt[DN * DK]; half Xt[DM * DK]; } s;
        float Ct[DM * DN];
    } tg;
    uint row_tg = tgp.x * DN, tok0 = tgp.y * DM;
    uint k = 0;
    while (k + 1 < p.nseg && row_tg >= p.seg[k + 1].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(DN, s.rows - local0) : 0;
    if (nvalid == 0) return;
    device const char *wbase = W + s.w_off + ulong(local0) * p.row_bytes;
    device const float *xs = s.in == 0 ? x0 : s.in == 1 ? x1 : x2;
    uint xts = p.xts[s.in];
    constexpr auto desc = matmul2d_descriptor(DM, DN, DK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, extents<int32_t, DK, DM>, tensor_inline>(tg.s.Xt, extents<int32_t, DK, DM>());
    auto tW = tensor<threadgroup half, extents<int32_t, DK, DN>, tensor_inline>(tg.s.Wt, extents<int32_t, DK, DN>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
    uint wi = tid >> 2, qoff = (tid & 3u) * 8u;
    uint xj = tid >> 4, xc = (tid & 15u) * 4u;
    uint nsb = p.cols / 256u;
    for (uint sb = 0u; sb < nsb; sb++) {
        device const block_q4_K *bk = (device const block_q4_K *)(wbase + ulong(wi) * p.row_bytes) + sb;
        uint4 hdr = (wi < nvalid) ? *(device const uint4 *)bk : uint4(0u);
        half2 dd = as_type<half2>(hdr.x);
        float d = float(dd.x), dm = float(dd.y);
        #pragma unroll
        for (uint g = 0u; g < 4u; g++) {
            threadgroup half4 *wd = (threadgroup half4 *)(tg.s.Wt + wi * DK + qoff);
            if (wi < nvalid) {
                uint sh = (g & 1u) * 16u;
                uint u0s = hdr.y >> sh, u1s = hdr.z >> sh, u2s = hdr.w >> sh;
                float sc0, mn0, sc1, mn1;
                if (g < 2u) {
                    sc0 = float(u0s & 63u);         sc1 = float((u0s >> 8) & 63u);
                    mn0 = float(u1s & 63u);         mn1 = float((u1s >> 8) & 63u);
                } else {
                    sc0 = float((u2s & 15u) | ((u0s >> 2) & 48u));
                    sc1 = float(((u2s >> 8) & 15u) | ((u0s >> 10) & 48u));
                    mn0 = float(((u2s >> 4) & 15u) | ((u1s >> 2) & 48u));
                    mn1 = float(((u2s >> 12) & 15u) | ((u1s >> 10) & 48u));
                }
                half ds0 = half(d * sc0), dm0 = half(-(dm * mn0));
                half ds1 = half(d * sc1), dm1 = half(-(dm * mn1));
                uint2 q2 = *(device const uint2 *)(bk->qs + g * 32u + qoff);
                uchar4 qa = as_type<uchar4>(q2.x), qb = as_type<uchar4>(q2.y);
                wd[0] = fma(half4(qa & 0xFu), ds0, dm0);
                wd[1] = fma(half4(qb & 0xFu), ds0, dm0);
                wd[8] = fma(half4(qa >> 4),   ds1, dm1);
                wd[9] = fma(half4(qb >> 4),   ds1, dm1);
            } else {
                wd[0] = half4(0.h); wd[1] = half4(0.h); wd[8] = half4(0.h); wd[9] = half4(0.h);
            }
            uint k0 = sb * 256u + g * 64u;
            threadgroup half4 *xd = (threadgroup half4 *)(tg.s.Xt + xj * DK + xc);
            xd[0] = (tok0 + xj < p.ntok) ? half4(*(device const float4 *)(xs + (tok0 + xj) * xts + k0 + xc)) : half4(0.h);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tX, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    auto tC = tensor<threadgroup float, extents<int32_t, DN, DM>, tensor_inline>(tg.Ct, extents<int32_t, DN, DM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < DM * DN; i += 128) {
        uint t = i / DN, r = i % DN;
        if (tok0 + t < p.ntok && r < nvalid) y[(tok0 + t) * p.yts + s.out_off + local0 + r] = tg.Ct[i];
    }
}

// Convert L rows of float x[L, xts] to contiguous half xh[L, cols] + per-32-group sum xs[ng][8].
struct F32ToF16Params { uint cols, xts, L, write_xs; };
kernel void d_f32_to_f16(device const float *x [[buffer(0)]], device half *xh [[buffer(1)]],
                         device float *xs [[buffer(2)]], constant F32ToF16Params &p [[buffer(3)]],
                         uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint r = tgp.y;
    uint c = tgp.x * 256u + tid;
    half hv = (r < p.L && c < p.cols) ? half(x[r * p.xts + c]) : half(0.h);
    if (c < p.cols) xh[r * p.cols + c] = hv;
    if (p.write_xs && r < 8u && c < p.cols) {
        float gsum = simd_sum(float(hv));
        if (lane == 0u) xs[(tgp.x * 8u + sg) * 8u + r] = gsum;
    }
}

// Splash-style zero-barrier register-direct matmul2d(16, 32, 16) on contiguous [r32][st][8] repacked tiles:
// Reads device half x directly (zero threadgroup X staging, ZERO barriers in the K-loop, 1 barrier at end).
// FMT: 0 = q8_step4, 1 = q6_step4, 2 = q4_step4. NSG: 4 or 8 simdgroups along K.
inline ushort2 d_reg_coord(uint lane) {
    return ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u, ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

template <uint FMT, uint NSG>
kernel void d_rp_reg_t(device const char *Rp [[buffer(0)]], device const half *x0 [[buffer(1)]],
                       device const half *x1 [[buffer(2)]], device const half *x2 [[buffer(3)]],
                       device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint RM = 16u, RN = 32u, RK = 16u;
    threadgroup float parts[NSG][RM * RN];
    uint row_tg = tgp.x * RN, tok0 = tgp.y * RM;
    uint k = 0u;
    while (k + 1u < p.nseg && row_tg >= p.seg[k + 1u].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(RN, s.rows - local0) : 0u;
    if (nvalid == 0u) return;
    uint nt = tok0 < p.ntok ? min(RM, p.ntok - tok0) : 0u;
    if (nt == 0u) return;
    device half *xh = const_cast<device half *>(s.in == 0u ? x0 : s.in == 1u ? x1 : x2);
    uint nst = p.cols >> 8;

    constexpr auto desc = matmul2d_descriptor(RM, RN, RK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using LtT = tensor<device half, extents<int, RK, RM>, tensor_inline>;
    using RtT = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    RtT first  = op.template get_right_input_cooperative_tensor<half, half, float>();
    RtT second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto sums  = op.template get_destination_cooperative_tensor<LtT, RtT, float>();
    #pragma unroll
    for (ushort i = 0; i < sums.get_capacity(); ++i) sums[i] = 0.f;

    const ushort2 coord = d_reg_coord(lane);
    const uint sub0 = coord.y >> 2;         // 0 or 1
    const uint rr = coord.y & 3u;
    const uint psub = coord.x >> 3;         // 0 or 1 (part within 16-weight half)
    const uint hi4 = (coord.x >> 2) & 1u;   // 0 (weights 0..3) or 1 (weights 4..7)
    const ulong r32_base = ulong(local0 >> 5) * nst * 8u + sub0;
    const array<int, 2> xstrides{1, int(p.cols)};
    const uint ng = p.cols >> 5;

    for (uint g = sg; g < ng; g += NSG) {
        uint st = g >> 3;
        uint b = (NSG == 8u) ? sg : (g & 7u);
        uint p0 = b * 4u + psub, p1 = p0 + 2u;
        ulong st_base = r32_base + ulong(st) * 8u;
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            half4 lo = half4(0.h), hi = half4(0.h);
            if (coord.y + 8u * j < nvalid) {
                ulong ti = st_base + 2u * j;
                if constexpr (FMT == 0u) {
                    device const q8_step4 &tl = ((device const q8_step4 *)(Rp + s.w_off))[ti];
                    half d = tl.d[rr][b];
                    uint2 q0 = tl.q[rr][p0], q1 = tl.q[rr][p1];
                    lo = half4(as_type<char4>(hi4 ? q0.y : q0.x)) * d;
                    hi = half4(as_type<char4>(hi4 ? q1.y : q1.x)) * d;
                } else if constexpr (FMT == 1u) {
                    device const q6_step4 &tl = ((device const q6_step4 *)(Rp + s.w_off))[ti];
                    half d = tl.d[rr][b];
                    uint ql0 = tl.qlo[rr][p0] >> (hi4 * 16u), ql1 = tl.qlo[rr][p1] >> (hi4 * 16u);
                    uint qh0 = uint(tl.qhi[rr][p0]) >> (hi4 * 8u), qh1 = uint(tl.qhi[rr][p1]) >> (hi4 * 8u);
                    lo = half4(int4(((ql0 >> 0) & 15u) | (((qh0 >> 0) & 3u) << 4),
                                    ((ql0 >> 4) & 15u) | (((qh0 >> 2) & 3u) << 4),
                                    ((ql0 >> 8) & 15u) | (((qh0 >> 4) & 3u) << 4),
                                    ((ql0 >> 12) & 15u) | (((qh0 >> 6) & 3u) << 4)) - 32) * d;
                    hi = half4(int4(((ql1 >> 0) & 15u) | (((qh1 >> 0) & 3u) << 4),
                                    ((ql1 >> 4) & 15u) | (((qh1 >> 2) & 3u) << 4),
                                    ((ql1 >> 8) & 15u) | (((qh1 >> 4) & 3u) << 4),
                                    ((ql1 >> 12) & 15u) | (((qh1 >> 6) & 3u) << 4)) - 32) * d;
                } else {
                    device const q4_step4 &tl = ((device const q4_step4 *)(Rp + s.w_off))[ti];
                    half d = tl.d[rr][b], mn = tl.m[rr][b];
                    uchar4 b0 = as_type<uchar4>(tl.q[rr][p0]), b1 = as_type<uchar4>(tl.q[rr][p1]);
                    uchar2 c0 = hi4 ? b0.zw : b0.xy, c1 = hi4 ? b1.zw : b1.xy;
                    lo = fma(half4(c0.x & 15u, c0.x >> 4, c0.y & 15u, c0.y >> 4), d, mn);
                    hi = fma(half4(c1.x & 15u, c1.x >> 4, c1.y & 15u, c1.y >> 4), d, mn);
                }
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; i++) { first[4u * j + i] = lo[i]; second[4u * j + i] = hi[i]; }
        }
        uint k0 = g * 32u;
        LtT tX0(xh + k0, extents<int, RK, RM>(), xstrides);
        op.run(tX0, first, sums);
        LtT tX1(xh + k0 + 16u, extents<int, RK, RM>(), xstrides);
        op.run(tX1, second, sums);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, RN, RM>, tensor_inline>(parts[sg], extents<int32_t, RN, RM>());
    sums.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot_el = nt * RN;
    for (uint i = tid; i < tot_el; i += NSG * 32u) {
        uint t = i >> 5, r = i & 31u;
        if (r < nvalid) {
            float tot = 0.f;
            #pragma unroll
            for (uint sgi = 0u; sgi < NSG; sgi++) tot += parts[sgi][i];
            y[(tok0 + t) * p.yts + s.out_off + local0 + r] = tot;
        }
    }
}
template [[host_name("d_rp_reg4_q8")]] kernel void d_rp_reg_t<0, 4>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, uint2, uint, uint, uint);
template [[host_name("d_rp_reg4_q6")]] kernel void d_rp_reg_t<1, 4>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, uint2, uint, uint, uint);
template [[host_name("d_rp_reg4_q4")]] kernel void d_rp_reg_t<2, 4>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, uint2, uint, uint, uint);
template [[host_name("d_rp_reg8_q8")]] kernel void d_rp_reg_t<0, 8>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, uint2, uint, uint, uint);
template [[host_name("d_rp_reg8_q6")]] kernel void d_rp_reg_t<1, 8>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, uint2, uint, uint, uint);
template [[host_name("d_rp_reg8_q4")]] kernel void d_rp_reg_t<2, 8>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, uint2, uint, uint, uint);

// TensorFold-style factored-scale half-row (rows <= 8) matmul2d(16, 32, 32) on [r32][st][8] tiles:
// - IEEE-754 FP16 bit-trick (0x64006400u - 1024.0h / 1056.0h) -> zero int->float casts, zero per-weight scale FMAs
// - 1 matmul2d(16, 32, 32, mode::multiply) per 32-weight group; FP32 scale + bias*xsum applied once per group
// - Software weight prefetch (st + 1 fetched before op.run(st))
// - Half-row (rows <= 8) reduction in 8 KB (TG4K=0, 1 barrier) or 4 KB (TG4K=1, 2-half) TG memory
template <uint FMT, uint TG4K>
[[max_total_threads_per_threadgroup(256)]]
kernel void d_rp_tf_t(device const char *Rp [[buffer(0)]],
                      device const half *x0 [[buffer(1)]], device const half *x1 [[buffer(2)]], device const half *x2 [[buffer(3)]],
                      device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                      device const float *xs0 [[buffer(6)]], device const float *xs1 [[buffer(7)]], device const float *xs2 [[buffer(8)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint RN = 32u;
    uint row_tg = tgp.x * RN;
    uint k = 0u;
    while (k + 1u < p.nseg && row_tg >= p.seg[k + 1u].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(RN, s.rows - local0) : 0u;
    if (nvalid == 0u) return;
    uint nt = min(8u, p.ntok);
    if (nt == 0u) return;
    device half *xh = const_cast<device half *>(s.in == 0u ? x0 : s.in == 1u ? x1 : x2);
    device const float *xs = s.in == 0u ? xs0 : s.in == 1u ? xs1 : xs2;
    uint nst = p.cols >> 8;

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> a_all(xh, dextents<int32_t, 2>(int(p.cols), int(nt)));
    auto a_ref = a_all.slice(0, 0);
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();

    const uint nb = ((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u;
    const uint mb = ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
    const uint sub0 = mb >> 2;
    const uint rr = mb & 3u;
    const uint psub = nb >> 3;
    const uint hi4 = (nb >> 2) & 1u;
    const uint sc_sub = nb >> 2;
    const uint b = sg;
    const uint p0 = b * 4u + psub, p1 = p0 + 2u;
    const ulong r32_base0 = ulong(local0 >> 5) * nst * 8u;

    float C[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if constexpr (FMT == 2u) {
        device const q4_step4 *tiles = (device const q4_step4 *)(Rp + s.w_off);
        struct FetchQ4 { uint u0[4], u1[4]; half d0[4], m0[4], d1[4], m1[4]; };
        auto fetch = [&](uint st) -> FetchQ4 {
            FetchQ4 f;
            ulong sb = r32_base0 + ulong(st) * 8u;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                device const q4_step4 &tl = tiles[sb + sub0 + 2u * j];
                f.u0[j] = tl.q[rr][p0];
                f.u1[j] = tl.q[rr][p1];
            }
            device const q4_step4 &ts0 = tiles[sb + sc_sub];
            device const q4_step4 &ts1 = tiles[sb + sc_sub + 4u];
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                f.d0[j] = ts0.d[j][b]; f.m0[j] = ts0.m[j][b];
                f.d1[j] = ts1.d[j][b]; f.m1[j] = ts1.m[j][b];
            }
            return f;
        };
        const half2 bias = half2(1024.0h);
        FetchQ4 next = {};
        if (nst > 0u) next = fetch(0u);
        for (uint st = 0u; st < nst; st++) {
            FetchQ4 cur = next;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint u0 = cur.u0[j] >> (hi4 * 16u);
                uint u1 = cur.u1[j] >> (hi4 * 16u);
                half2 h0a = as_type<half2>(((u0 & 0xFu) | ((u0 & 0xF0u) << 12)) | 0x64006400u) - bias;
                half2 h0b = as_type<half2>((((u0 >> 8) & 0xFu) | (((u0 >> 8) & 0xF0u) << 12)) | 0x64006400u) - bias;
                half2 h1a = as_type<half2>(((u1 & 0xFu) | ((u1 & 0xF0u) << 12)) | 0x64006400u) - bias;
                half2 h1b = as_type<half2>((((u1 >> 8) & 0xFu) | (((u1 >> 8) & 0xF0u) << 12)) | 0x64006400u) - bias;
                cb[4u * j + 0u] = h0a.x; cb[4u * j + 1u] = h0a.y; cb[4u * j + 2u] = h0b.x; cb[4u * j + 3u] = h0b.y;
                cb[16u + 4u * j + 0u] = h1a.x; cb[16u + 4u * j + 1u] = h1a.y; cb[16u + 4u * j + 2u] = h1b.x; cb[16u + 4u * j + 3u] = h1b.y;
            }
            if (st + 1u < nst) next = fetch(st + 1u);
            auto x = a_all.slice(int(st * 256u + b * 32u), 0);
            op.run(x, cb, P);
            float x0 = (mb < nt) ? xs[(st * 8u + b) * 8u + mb] : 0.f;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                C[j]      = fma(float(cur.d0[j]), P[j],      fma(float(cur.m0[j]), x0, C[j]));
                C[4u + j] = fma(float(cur.d1[j]), P[8u + j], fma(float(cur.m1[j]), x0, C[4u + j]));
            }
        }
    } else if constexpr (FMT == 1u) {
        device const q6_step4 *tiles = (device const q6_step4 *)(Rp + s.w_off);
        struct FetchQ6 { uint ql0[4], ql1[4]; ushort qh0[4], qh1[4]; half d0[4], d1[4]; };
        auto fetch = [&](uint st) -> FetchQ6 {
            FetchQ6 f;
            ulong sb = r32_base0 + ulong(st) * 8u;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                device const q6_step4 &tl = tiles[sb + sub0 + 2u * j];
                f.ql0[j] = tl.qlo[rr][p0]; f.ql1[j] = tl.qlo[rr][p1];
                f.qh0[j] = tl.qhi[rr][p0]; f.qh1[j] = tl.qhi[rr][p1];
            }
            device const q6_step4 &ts0 = tiles[sb + sc_sub];
            device const q6_step4 &ts1 = tiles[sb + sc_sub + 4u];
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) { f.d0[j] = ts0.d[j][b]; f.d1[j] = ts1.d[j][b]; }
            return f;
        };
        const half2 bias6 = half2(1056.0h);
        FetchQ6 next = {};
        if (nst > 0u) next = fetch(0u);
        for (uint st = 0u; st < nst; st++) {
            FetchQ6 cur = next;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint ql0 = cur.ql0[j] >> (hi4 * 16u), ql1 = cur.ql1[j] >> (hi4 * 16u);
                uint qh0 = uint(cur.qh0[j]) >> (hi4 * 8u), qh1 = uint(cur.qh1[j]) >> (hi4 * 8u);
                uint a0 = (ql0 & 15u) | ((qh0 & 3u) << 4);
                uint a1 = ((ql0 >> 4) & 15u) | (((qh0 >> 2) & 3u) << 4);
                uint a2 = ((ql0 >> 8) & 15u) | (((qh0 >> 4) & 3u) << 4);
                uint a3 = ((ql0 >> 12) & 15u) | (((qh0 >> 6) & 3u) << 4);
                uint b0 = (ql1 & 15u) | ((qh1 & 3u) << 4);
                uint b1 = ((ql1 >> 4) & 15u) | (((qh1 >> 2) & 3u) << 4);
                uint b2 = ((ql1 >> 8) & 15u) | (((qh1 >> 4) & 3u) << 4);
                uint b3 = ((ql1 >> 12) & 15u) | (((qh1 >> 6) & 3u) << 4);
                half2 h0a = as_type<half2>((a0 | (a1 << 16)) | 0x64006400u) - bias6;
                half2 h0b = as_type<half2>((a2 | (a3 << 16)) | 0x64006400u) - bias6;
                half2 h1a = as_type<half2>((b0 | (b1 << 16)) | 0x64006400u) - bias6;
                half2 h1b = as_type<half2>((b2 | (b3 << 16)) | 0x64006400u) - bias6;
                cb[4u * j + 0u] = h0a.x; cb[4u * j + 1u] = h0a.y; cb[4u * j + 2u] = h0b.x; cb[4u * j + 3u] = h0b.y;
                cb[16u + 4u * j + 0u] = h1a.x; cb[16u + 4u * j + 1u] = h1a.y; cb[16u + 4u * j + 2u] = h1b.x; cb[16u + 4u * j + 3u] = h1b.y;
            }
            if (st + 1u < nst) next = fetch(st + 1u);
            auto x = a_all.slice(int(st * 256u + b * 32u), 0);
            op.run(x, cb, P);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                C[j]      = fma(float(cur.d0[j]), P[j],      C[j]);
                C[4u + j] = fma(float(cur.d1[j]), P[8u + j], C[4u + j]);
            }
        }
    } else {
        device const q8_step4 *tiles = (device const q8_step4 *)(Rp + s.w_off);
        struct FetchQ8 { uint q0[4], q1[4]; half d0[4], d1[4]; };
        auto fetch = [&](uint st) -> FetchQ8 {
            FetchQ8 f;
            ulong sb = r32_base0 + ulong(st) * 8u;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                device const q8_step4 &tl = tiles[sb + sub0 + 2u * j];
                uint2 w0 = tl.q[rr][p0], w1 = tl.q[rr][p1];
                f.q0[j] = hi4 ? w0.y : w0.x;
                f.q1[j] = hi4 ? w1.y : w1.x;
            }
            device const q8_step4 &ts0 = tiles[sb + sc_sub];
            device const q8_step4 &ts1 = tiles[sb + sc_sub + 4u];
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) { f.d0[j] = ts0.d[j][b]; f.d1[j] = ts1.d[j][b]; }
            return f;
        };
        FetchQ8 next = {};
        if (nst > 0u) next = fetch(0u);
        for (uint st = 0u; st < nst; st++) {
            FetchQ8 cur = next;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                half4 lo = half4(as_type<char4>(cur.q0[j]));
                half4 hi = half4(as_type<char4>(cur.q1[j]));
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) { cb[4u * j + i] = lo[i]; cb[16u + 4u * j + i] = hi[i]; }
            }
            if (st + 1u < nst) next = fetch(st + 1u);
            auto x = a_all.slice(int(st * 256u + b * 32u), 0);
            op.run(x, cb, P);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                C[j]      = fma(float(cur.d0[j]), P[j],      C[j]);
                C[4u + j] = fma(float(cur.d1[j]), P[8u + j], C[4u + j]);
            }
        }
    }

    if constexpr (TG4K == 1u) {
        threadgroup float part[8 * 4 * 32]; // 4 KB TG memory
        #pragma unroll
        for (uint h = 0u; h < 2u; h++) {
            #pragma unroll
            for (uint i = 0u; i < 4u; i++) part[(sg * 4u + i) * 32u + lane] = C[h * 4u + i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 4u) {
                uint out_r = nb + h * 16u + sg;
                if (mb < nt && out_r < nvalid) {
                    float tot = part[sg * 32u + lane];
                    #pragma unroll
                    for (uint s2 = 1u; s2 < 8u; s2++) tot += part[(s2 * 4u + sg) * 32u + lane];
                    y[mb * p.yts + s.out_off + local0 + out_r] = tot;
                }
            }
            if (h == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        threadgroup float part[8 * 8 * 32]; // 8 KB TG memory, 1 barrier
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) part[(sg * 8u + i) * 32u + lane] = C[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint out_r = nb + ((sg >= 4u) ? 16u : 0u) + (sg & 3u);
        if (mb < nt && out_r < nvalid) {
            float tot = part[sg * 32u + lane];
            #pragma unroll
            for (uint s2 = 1u; s2 < 8u; s2++) tot += part[(s2 * 8u + sg) * 32u + lane];
            y[mb * p.yts + s.out_off + local0 + out_r] = tot;
        }
    }
}
template [[host_name("d_rp_tf8_q8")]] kernel void d_rp_tf_t<0, 0>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("d_rp_tf8_q6")]] kernel void d_rp_tf_t<1, 0>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("d_rp_tf8_q4")]] kernel void d_rp_tf_t<2, 0>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("d_rp_tf4_q8")]] kernel void d_rp_tf_t<0, 1>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("d_rp_tf4_q6")]] kernel void d_rp_tf_t<1, 1>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("d_rp_tf4_q4")]] kernel void d_rp_tf_t<2, 1>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);

// Convert strided float input [L][xts] -> contiguous half [L][cols] + per-32-group sum xs[cols/32][16] for mvs_b_tf_*.
// Grid (cols/32, L), 32 threads (1 simdgroup per 32-col group x token).
kernel void mvsb_prep_xh(device const float *x [[buffer(0)]], device half *xh [[buffer(1)]],
                         device float *xs [[buffer(2)]], constant uint4 &p [[buffer(3)]], // cols, L, xts, 0
                         uint2 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = tgp.x, tk = tgp.y;
    float v = x[tk * p.z + g * 32u + lane];
    xh[tk * p.x + g * 32u + lane] = half(v);
    float s = simd_sum(v);
    if (lane == 0u) xs[g * 16u + tk] = s;
}

// Target batched dense factored-scale matmul2d(16, 32, 32) over INKX0002 [r4][st] tiles (L = 1..16).
// FMT: 0 = q8_step4, 1 = q6_step4, 2 = q4_step4. Zero sidecar format change; handles partial last tiles (sink=24).
template <uint FMT>
[[max_total_threads_per_threadgroup(256)]]
kernel void mvs_b_tf_t(device const char *Rp [[buffer(0)]],
                       device const half *x0 [[buffer(1)]], device const half *x1 [[buffer(2)]], device const half *x2 [[buffer(3)]],
                       device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                       device const float *xs0 [[buffer(6)]], device const float *xs1 [[buffer(7)]], device const float *xs2 [[buffer(8)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint RN = 32u;
    uint row_tg = tgp.x * RN;
    uint k = 0u;
    while (k + 1u < p.nseg && row_tg >= p.seg[k + 1u].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(RN, s.rows - local0) : 0u;
    if (nvalid == 0u) return;
    uint nt = min(16u, p.ntok);
    if (nt == 0u) return;
    device half *xh = const_cast<device half *>(s.in == 0u ? x0 : s.in == 1u ? x1 : x2);
    device const float *xs = s.in == 0u ? xs0 : s.in == 1u ? xs1 : xs2;
    uint nst = p.cols >> 8;

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> a_all(xh, dextents<int32_t, 2>(int(p.cols), int(nt)));
    auto a_ref = a_all.slice(0, 0);
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto P = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();

    const uint nb = ((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u;
    const uint mb = ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
    const uint sub0 = mb >> 2;
    const uint rr = mb & 3u;
    const uint psub = nb >> 3;
    const uint hi4 = (nb >> 2) & 1u;
    const uint sc_sub = nb >> 2;
    const uint b = sg;
    const uint p0 = b * 4u + psub, p1 = p0 + 2u;
    const uint r4_0 = local0 >> 2;
    const uint r4_max = (s.rows >> 2) - 1u;

    float C[16] = {0.f,0.f,0.f,0.f, 0.f,0.f,0.f,0.f, 0.f,0.f,0.f,0.f, 0.f,0.f,0.f,0.f};

    if constexpr (FMT == 3u) {
        device const q3_step4 *tiles = (device const q3_step4 *)(Rp + s.w_off);
        struct FetchQ3 { ushort ql0[4], ql1[4]; uchar qh0[4], qh1[4]; half d0[4], m0[4], d1[4], m1[4]; };
        auto fetch = [&](uint st) -> FetchQ3 {
            FetchQ3 f;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint r4 = min(r4_0 + sub0 + 2u * j, r4_max);
                device const q3_step4 &tl = tiles[ulong(r4) * nst + st];
                f.ql0[j] = tl.ql[rr][p0]; f.ql1[j] = tl.ql[rr][p1];
                f.qh0[j] = tl.qh[rr][p0]; f.qh1[j] = tl.qh[rr][p1];
            }
            device const q3_step4 &ts0 = tiles[ulong(min(r4_0 + sc_sub, r4_max)) * nst + st];
            device const q3_step4 &ts1 = tiles[ulong(min(r4_0 + sc_sub + 4u, r4_max)) * nst + st];
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                f.d0[j] = ts0.d[j][b]; f.m0[j] = ts0.m[j][b];
                f.d1[j] = ts1.d[j][b]; f.m1[j] = ts1.m[j][b];
            }
            return f;
        };
        const half2 bias = half2(1024.0h);
        FetchQ3 next = {};
        if (nst > 0u) next = fetch(0u);
        for (uint st = 0u; st < nst; st++) {
            FetchQ3 cur = next;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint l0 = uint(cur.ql0[j]) >> (hi4 * 8u), h0 = uint(cur.qh0[j]) >> (hi4 * 4u);
                uint l1 = uint(cur.ql1[j]) >> (hi4 * 8u), h1 = uint(cur.qh1[j]) >> (hi4 * 4u);
                uint a0 = (l0 & 3u) | ((h0 & 1u) << 2);
                uint a1 = ((l0 >> 2) & 3u) | (((h0 >> 1) & 1u) << 2);
                uint a2 = ((l0 >> 4) & 3u) | (((h0 >> 2) & 1u) << 2);
                uint a3 = ((l0 >> 6) & 3u) | (((h0 >> 3) & 1u) << 2);
                uint b0 = (l1 & 3u) | ((h1 & 1u) << 2);
                uint b1 = ((l1 >> 2) & 3u) | (((h1 >> 1) & 1u) << 2);
                uint b2 = ((l1 >> 4) & 3u) | (((h1 >> 2) & 1u) << 2);
                uint b3 = ((l1 >> 6) & 3u) | (((h1 >> 3) & 1u) << 2);
                half2 h0a = as_type<half2>((a0 | (a1 << 16)) | 0x64006400u) - bias;
                half2 h0b = as_type<half2>((a2 | (a3 << 16)) | 0x64006400u) - bias;
                half2 h1a = as_type<half2>((b0 | (b1 << 16)) | 0x64006400u) - bias;
                half2 h1b = as_type<half2>((b2 | (b3 << 16)) | 0x64006400u) - bias;
                cb[4u * j + 0u] = h0a.x; cb[4u * j + 1u] = h0a.y; cb[4u * j + 2u] = h0b.x; cb[4u * j + 3u] = h0b.y;
                cb[16u + 4u * j + 0u] = h1a.x; cb[16u + 4u * j + 1u] = h1a.y; cb[16u + 4u * j + 2u] = h1b.x; cb[16u + 4u * j + 3u] = h1b.y;
            }
            if (st + 1u < nst) next = fetch(st + 1u);
            auto x = a_all.slice(int(st * 256u + b * 32u), 0);
            op.run(x, cb, P);
            uint xsb = (st * 8u + b) * 16u;
            float xv0 = (mb < nt) ? xs[xsb + mb] : 0.f;
            float xv1 = (mb + 8u < nt) ? xs[xsb + mb + 8u] : 0.f;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                float d0 = float(cur.d0[j]), m0 = float(cur.m0[j]);
                float d1 = float(cur.d1[j]), m1 = float(cur.m1[j]);
                C[j]       = fma(d0, P[j],       fma(m0, xv0, C[j]));
                C[4u + j]  = fma(d0, P[4u + j],  fma(m0, xv1, C[4u + j]));
                C[8u + j]  = fma(d1, P[8u + j],  fma(m1, xv0, C[8u + j]));
                C[12u + j] = fma(d1, P[12u + j], fma(m1, xv1, C[12u + j]));
            }
        }
    } else if constexpr (FMT == 2u) {
        device const q4_step4 *tiles = (device const q4_step4 *)(Rp + s.w_off);
        struct FetchQ4 { uint u0[4], u1[4]; half d0[4], m0[4], d1[4], m1[4]; };
        auto fetch = [&](uint st) -> FetchQ4 {
            FetchQ4 f;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint r4 = min(r4_0 + sub0 + 2u * j, r4_max);
                device const q4_step4 &tl = tiles[ulong(r4) * nst + st];
                f.u0[j] = tl.q[rr][p0];
                f.u1[j] = tl.q[rr][p1];
            }
            device const q4_step4 &ts0 = tiles[ulong(min(r4_0 + sc_sub, r4_max)) * nst + st];
            device const q4_step4 &ts1 = tiles[ulong(min(r4_0 + sc_sub + 4u, r4_max)) * nst + st];
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                f.d0[j] = ts0.d[j][b]; f.m0[j] = ts0.m[j][b];
                f.d1[j] = ts1.d[j][b]; f.m1[j] = ts1.m[j][b];
            }
            return f;
        };
        const half2 bias = half2(1024.0h);
        FetchQ4 next = {};
        if (nst > 0u) next = fetch(0u);
        for (uint st = 0u; st < nst; st++) {
            FetchQ4 cur = next;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint u0 = cur.u0[j] >> (hi4 * 16u);
                uint u1 = cur.u1[j] >> (hi4 * 16u);
                half2 h0a = as_type<half2>(((u0 & 0xFu) | ((u0 & 0xF0u) << 12)) | 0x64006400u) - bias;
                half2 h0b = as_type<half2>((((u0 >> 8) & 0xFu) | (((u0 >> 8) & 0xF0u) << 12)) | 0x64006400u) - bias;
                half2 h1a = as_type<half2>(((u1 & 0xFu) | ((u1 & 0xF0u) << 12)) | 0x64006400u) - bias;
                half2 h1b = as_type<half2>((((u1 >> 8) & 0xFu) | (((u1 >> 8) & 0xF0u) << 12)) | 0x64006400u) - bias;
                cb[4u * j + 0u] = h0a.x; cb[4u * j + 1u] = h0a.y; cb[4u * j + 2u] = h0b.x; cb[4u * j + 3u] = h0b.y;
                cb[16u + 4u * j + 0u] = h1a.x; cb[16u + 4u * j + 1u] = h1a.y; cb[16u + 4u * j + 2u] = h1b.x; cb[16u + 4u * j + 3u] = h1b.y;
            }
            if (st + 1u < nst) next = fetch(st + 1u);
            auto x = a_all.slice(int(st * 256u + b * 32u), 0);
            op.run(x, cb, P);
            uint xsb = (st * 8u + b) * 16u;
            float xv0 = (mb < nt) ? xs[xsb + mb] : 0.f;
            float xv1 = (mb + 8u < nt) ? xs[xsb + mb + 8u] : 0.f;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                float d0 = float(cur.d0[j]), m0 = float(cur.m0[j]);
                float d1 = float(cur.d1[j]), m1 = float(cur.m1[j]);
                C[j]       = fma(d0, P[j],       fma(m0, xv0, C[j]));
                C[4u + j]  = fma(d0, P[4u + j],  fma(m0, xv1, C[4u + j]));
                C[8u + j]  = fma(d1, P[8u + j],  fma(m1, xv0, C[8u + j]));
                C[12u + j] = fma(d1, P[12u + j], fma(m1, xv1, C[12u + j]));
            }
        }
    } else if constexpr (FMT == 1u) {
        device const q6_step4 *tiles = (device const q6_step4 *)(Rp + s.w_off);
        struct FetchQ6 { uint ql0[4], ql1[4]; ushort qh0[4], qh1[4]; half d0[4], d1[4]; };
        auto fetch = [&](uint st) -> FetchQ6 {
            FetchQ6 f;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint r4 = min(r4_0 + sub0 + 2u * j, r4_max);
                device const q6_step4 &tl = tiles[ulong(r4) * nst + st];
                f.ql0[j] = tl.qlo[rr][p0]; f.ql1[j] = tl.qlo[rr][p1];
                f.qh0[j] = tl.qhi[rr][p0]; f.qh1[j] = tl.qhi[rr][p1];
            }
            device const q6_step4 &ts0 = tiles[ulong(min(r4_0 + sc_sub, r4_max)) * nst + st];
            device const q6_step4 &ts1 = tiles[ulong(min(r4_0 + sc_sub + 4u, r4_max)) * nst + st];
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) { f.d0[j] = ts0.d[j][b]; f.d1[j] = ts1.d[j][b]; }
            return f;
        };
        const half2 bias6 = half2(1056.0h);
        FetchQ6 next = {};
        if (nst > 0u) next = fetch(0u);
        for (uint st = 0u; st < nst; st++) {
            FetchQ6 cur = next;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint ql0 = cur.ql0[j] >> (hi4 * 16u), ql1 = cur.ql1[j] >> (hi4 * 16u);
                uint qh0 = uint(cur.qh0[j]) >> (hi4 * 8u), qh1 = uint(cur.qh1[j]) >> (hi4 * 8u);
                uint a0 = (ql0 & 15u) | ((qh0 & 3u) << 4);
                uint a1 = ((ql0 >> 4) & 15u) | (((qh0 >> 2) & 3u) << 4);
                uint a2 = ((ql0 >> 8) & 15u) | (((qh0 >> 4) & 3u) << 4);
                uint a3 = ((ql0 >> 12) & 15u) | (((qh0 >> 6) & 3u) << 4);
                uint b0 = (ql1 & 15u) | ((qh1 & 3u) << 4);
                uint b1 = ((ql1 >> 4) & 15u) | (((qh1 >> 2) & 3u) << 4);
                uint b2 = ((ql1 >> 8) & 15u) | (((qh1 >> 4) & 3u) << 4);
                uint b3 = ((ql1 >> 12) & 15u) | (((qh1 >> 6) & 3u) << 4);
                half2 h0a = as_type<half2>((a0 | (a1 << 16)) | 0x64006400u) - bias6;
                half2 h0b = as_type<half2>((a2 | (a3 << 16)) | 0x64006400u) - bias6;
                half2 h1a = as_type<half2>((b0 | (b1 << 16)) | 0x64006400u) - bias6;
                half2 h1b = as_type<half2>((b2 | (b3 << 16)) | 0x64006400u) - bias6;
                cb[4u * j + 0u] = h0a.x; cb[4u * j + 1u] = h0a.y; cb[4u * j + 2u] = h0b.x; cb[4u * j + 3u] = h0b.y;
                cb[16u + 4u * j + 0u] = h1a.x; cb[16u + 4u * j + 1u] = h1a.y; cb[16u + 4u * j + 2u] = h1b.x; cb[16u + 4u * j + 3u] = h1b.y;
            }
            if (st + 1u < nst) next = fetch(st + 1u);
            auto x = a_all.slice(int(st * 256u + b * 32u), 0);
            op.run(x, cb, P);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                float d0 = float(cur.d0[j]), d1 = float(cur.d1[j]);
                C[j]       = fma(d0, P[j],       C[j]);
                C[4u + j]  = fma(d0, P[4u + j],  C[4u + j]);
                C[8u + j]  = fma(d1, P[8u + j],  C[8u + j]);
                C[12u + j] = fma(d1, P[12u + j], C[12u + j]);
            }
        }
    } else {
        device const q8_step4 *tiles = (device const q8_step4 *)(Rp + s.w_off);
        struct FetchQ8 { uint q0[4], q1[4]; half d0[4], d1[4]; };
        auto fetch = [&](uint st) -> FetchQ8 {
            FetchQ8 f;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                uint r4 = min(r4_0 + sub0 + 2u * j, r4_max);
                device const q8_step4 &tl = tiles[ulong(r4) * nst + st];
                uint2 w0 = tl.q[rr][p0], w1 = tl.q[rr][p1];
                f.q0[j] = hi4 ? w0.y : w0.x;
                f.q1[j] = hi4 ? w1.y : w1.x;
            }
            device const q8_step4 &ts0 = tiles[ulong(min(r4_0 + sc_sub, r4_max)) * nst + st];
            device const q8_step4 &ts1 = tiles[ulong(min(r4_0 + sc_sub + 4u, r4_max)) * nst + st];
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) { f.d0[j] = ts0.d[j][b]; f.d1[j] = ts1.d[j][b]; }
            return f;
        };
        FetchQ8 next = {};
        if (nst > 0u) next = fetch(0u);
        for (uint st = 0u; st < nst; st++) {
            FetchQ8 cur = next;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                half4 lo = half4(as_type<char4>(cur.q0[j]));
                half4 hi = half4(as_type<char4>(cur.q1[j]));
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) { cb[4u * j + i] = lo[i]; cb[16u + 4u * j + i] = hi[i]; }
            }
            if (st + 1u < nst) next = fetch(st + 1u);
            auto x = a_all.slice(int(st * 256u + b * 32u), 0);
            op.run(x, cb, P);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                float d0 = float(cur.d0[j]), d1 = float(cur.d1[j]);
                C[j]       = fma(d0, P[j],       C[j]);
                C[4u + j]  = fma(d0, P[4u + j],  C[4u + j]);
                C[8u + j]  = fma(d1, P[8u + j],  C[8u + j]);
                C[12u + j] = fma(d1, P[12u + j], C[12u + j]);
            }
        }
    }

    // 8 KB TG reduction: Half 0 reduces rows 0..7; Half 1 (only when nt > 8) reduces rows 8..15.
    threadgroup float part[8 * 8 * 32];
    uint out_r = nb + ((sg >= 4u) ? 16u : 0u) + (sg & 3u);
    #pragma unroll
    for (uint j = 0u; j < 4u; j++) {
        part[(sg * 8u + j) * 32u + lane]      = C[j];
        part[(sg * 8u + 4u + j) * 32u + lane] = C[8u + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mb < nt && out_r < nvalid) {
        float tot = part[sg * 32u + lane];
        #pragma unroll
        for (uint s2 = 1u; s2 < 8u; s2++) tot += part[(s2 * 8u + sg) * 32u + lane];
        y[mb * p.yts + s.out_off + local0 + out_r] = tot;
    }
    if (nt > 8u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            part[(sg * 8u + j) * 32u + lane]      = C[4u + j];
            part[(sg * 8u + 4u + j) * 32u + lane] = C[12u + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mb1 = mb + 8u;
        if (mb1 < nt && out_r < nvalid) {
            float tot = part[sg * 32u + lane];
            #pragma unroll
            for (uint s2 = 1u; s2 < 8u; s2++) tot += part[(s2 * 8u + sg) * 32u + lane];
            y[mb1 * p.yts + s.out_off + local0 + out_r] = tot;
        }
    }
}
template [[host_name("mvs_b_tf_q8")]] kernel void mvs_b_tf_t<0>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("mvs_b_tf_q6")]] kernel void mvs_b_tf_t<1>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("mvs_b_tf_q4")]] kernel void mvs_b_tf_t<2>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("mvs_b_tf_q3")]] kernel void mvs_b_tf_t<3>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);

// Universal simdgroup_half8x8 factored-scale batched dense GEMM over INKX0002 [r4][st] tiles (L = 1..16).
// Hardware matrix-unit path for non-Apple10 GPUs (A18 Pro / Mac Neo, M1-M4): 4 SGs (128 threads), 32 rows x 8 tokens/TG.
template <uint FMT>
kernel void mvs_b_sg_t(device const char *Rp [[buffer(0)]],
                       device const half *x0 [[buffer(1)]], device const half *x1 [[buffer(2)]], device const half *x2 [[buffer(3)]],
                       device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                       device const float *xs0 [[buffer(6)]], device const float *xs1 [[buffer(7)]], device const float *xs2 [[buffer(8)]],
                       uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint RN = 32u;
    uint row_tg = tgp.x * RN;
    uint k = 0u;
    while (k + 1u < p.nseg && row_tg >= p.seg[k + 1u].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(RN, s.rows - local0) : 0u;
    if (nvalid == 0u) return;
    uint t0 = tgp.y * 8u;
    if (t0 >= p.ntok) return;
    uint nt = min(8u, p.ntok - t0);
    device const half *xh = s.in == 0u ? x0 : s.in == 1u ? x1 : x2;
    device const float *xs = s.in == 0u ? xs0 : s.in == 1u ? xs1 : xs2;
    uint nst = p.cols >> 8;
    const uint r4_0 = local0 >> 2;
    const uint r4_max = (s.rows >> 2) - 1u;

    threadgroup half  B_tg[4][32 * 32];   // 8 KB: per-SG unpacked [32 rows][32 cols]
    threadgroup half  A_tg[4][8 * 32];    // 2 KB: per-SG input [8 tokens][32 cols]
    threadgroup float C_tg[4][8 * 32];    // 4 KB: per-SG partial [8 tokens][32 rows]

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint sub_r = lane >> 2;
    const uint col0  = (lane & 3u) * 8u;
    const uint r_sub = lane >> 2;
    const uint r_rr  = lane & 3u;
    const uint r4_u  = min(r4_0 + sub_r, r4_max);
    const uint r4_s  = min(r4_0 + r_sub, r4_max);
    const half2 bias4 = half2(1024.0h);
    const half2 bias6 = half2(1056.0h);

    for (uint st = 0u; st < nst; st++) {
        #pragma unroll
        for (uint gpass = 0u; gpass < 2u; gpass++) {
            uint b = sg + gpass * 4u;
            uint pidx = b * 4u + (lane & 3u);

            uint x_col = st * 256u + b * 32u + lane;
            #pragma unroll
            for (uint m = 0u; m < 8u; m++) {
                A_tg[sg][m * 32u + lane] = (m < nt) ? xh[(t0 + m) * p.cols + x_col] : 0.0h;
            }

            if constexpr (FMT == 3u) {
                device const q3_step4 &tl = ((device const q3_step4 *)(Rp + s.w_off))[ulong(r4_u) * nst + st];
                #pragma unroll
                for (uint rr = 0u; rr < 4u; rr++) {
                    uint lo = uint(tl.ql[rr][pidx]), hi = uint(tl.qh[rr][pidx]);
                    uint u0 = ((lo & 3u) | ((hi & 1u) << 2)) | (((lo & 0xCu) << 14) | ((hi & 2u) << 17));
                    uint u1 = (((lo >> 4) & 3u) | (hi & 4u)) | ((((lo >> 4) & 0xCu) << 14) | ((hi & 8u) << 15));
                    uint u2 = (((lo >> 8) & 3u) | ((hi >> 2) & 4u)) | ((((lo >> 8) & 0xCu) << 14) | ((hi & 32u) << 13));
                    uint u3 = (((lo >> 12) & 3u) | ((hi >> 4) & 4u)) | ((((lo >> 12) & 0xCu) << 14) | ((hi & 128u) << 11));
                    half2 h0 = as_type<half2>(u0 | 0x64006400u) - bias4;
                    half2 h1 = as_type<half2>(u1 | 0x64006400u) - bias4;
                    half2 h2 = as_type<half2>(u2 | 0x64006400u) - bias4;
                    half2 h3 = as_type<half2>(u3 | 0x64006400u) - bias4;
                    uint off = (sub_r * 4u + rr) * 32u + col0;
                    B_tg[sg][off + 0u] = h0.x; B_tg[sg][off + 1u] = h0.y;
                    B_tg[sg][off + 2u] = h1.x; B_tg[sg][off + 3u] = h1.y;
                    B_tg[sg][off + 4u] = h2.x; B_tg[sg][off + 5u] = h2.y;
                    B_tg[sg][off + 6u] = h3.x; B_tg[sg][off + 7u] = h3.y;
                }
            } else if constexpr (FMT == 2u) {
                device const q4_step4 &tl = ((device const q4_step4 *)(Rp + s.w_off))[ulong(r4_u) * nst + st];
                #pragma unroll
                for (uint rr = 0u; rr < 4u; rr++) {
                    uint u = tl.q[rr][pidx];
                    half2 h0 = as_type<half2>(((u & 0xFu) | ((u & 0xF0u) << 12)) | 0x64006400u) - bias4;
                    half2 h1 = as_type<half2>((((u >> 8) & 0xFu) | (((u >> 8) & 0xF0u) << 12)) | 0x64006400u) - bias4;
                    half2 h2 = as_type<half2>((((u >> 16) & 0xFu) | (((u >> 16) & 0xF0u) << 12)) | 0x64006400u) - bias4;
                    half2 h3 = as_type<half2>((((u >> 24) & 0xFu) | (((u >> 24) & 0xF0u) << 12)) | 0x64006400u) - bias4;
                    uint off = (sub_r * 4u + rr) * 32u + col0;
                    B_tg[sg][off + 0u] = h0.x; B_tg[sg][off + 1u] = h0.y;
                    B_tg[sg][off + 2u] = h1.x; B_tg[sg][off + 3u] = h1.y;
                    B_tg[sg][off + 4u] = h2.x; B_tg[sg][off + 5u] = h2.y;
                    B_tg[sg][off + 6u] = h3.x; B_tg[sg][off + 7u] = h3.y;
                }
            } else if constexpr (FMT == 1u) {
                device const q6_step4 &tl = ((device const q6_step4 *)(Rp + s.w_off))[ulong(r4_u) * nst + st];
                #pragma unroll
                for (uint rr = 0u; rr < 4u; rr++) {
                    uint ql = tl.qlo[rr][pidx], qh = uint(tl.qhi[rr][pidx]);
                    uint off = (sub_r * 4u + rr) * 32u + col0;
                    #pragma unroll
                    for (uint p2 = 0u; p2 < 4u; p2++) {
                        uint c0 = ((ql >> (p2 * 8u)) & 15u) | (((qh >> (p2 * 4u)) & 3u) << 4);
                        uint c1 = ((ql >> (p2 * 8u + 4u)) & 15u) | (((qh >> (p2 * 4u + 2u)) & 3u) << 4);
                        half2 hv = as_type<half2>((c0 | (c1 << 16)) | 0x64006400u) - bias6;
                        B_tg[sg][off + p2 * 2u] = hv.x; B_tg[sg][off + p2 * 2u + 1u] = hv.y;
                    }
                }
            } else {
                device const q8_step4 &tl = ((device const q8_step4 *)(Rp + s.w_off))[ulong(r4_u) * nst + st];
                #pragma unroll
                for (uint rr = 0u; rr < 4u; rr++) {
                    uint2 w = tl.q[rr][pidx];
                    half4 lo = half4(as_type<char4>(w.x));
                    half4 hi = half4(as_type<char4>(w.y));
                    uint off = (sub_r * 4u + rr) * 32u + col0;
                    B_tg[sg][off + 0u] = lo.x; B_tg[sg][off + 1u] = lo.y; B_tg[sg][off + 2u] = lo.z; B_tg[sg][off + 3u] = lo.w;
                    B_tg[sg][off + 4u] = hi.x; B_tg[sg][off + 5u] = hi.y; B_tg[sg][off + 6u] = hi.z; B_tg[sg][off + 7u] = hi.w;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 a8[4];
            #pragma unroll
            for (uint kk = 0u; kk < 4u; kk++) simdgroup_load(a8[kk], &A_tg[sg][kk * 8u], 32u);
            #pragma unroll
            for (uint n8 = 0u; n8 < 4u; n8++) {
                simdgroup_float8x8 p8 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
                #pragma unroll
                for (uint kk = 0u; kk < 4u; kk++) {
                    simdgroup_half8x8 b8;
                    simdgroup_load(b8, &B_tg[sg][(n8 * 8u) * 32u + kk * 8u], 32u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(p8, a8[kk], b8, p8);
                }
                simdgroup_store(p8, &C_tg[sg][n8 * 8u], 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if constexpr (FMT == 3u) {
                device const q3_step4 &ts = ((device const q3_step4 *)(Rp + s.w_off))[ulong(r4_s) * nst + st];
                float d = float(ts.d[r_rr][b]), mv = float(ts.m[r_rr][b]);
                uint xsb = (st * 8u + b) * 16u + t0;
                #pragma unroll
                for (uint m = 0u; m < 8u; m++) {
                    if (m < nt) acc[m] = fma(d, C_tg[sg][m * 32u + lane], fma(mv, xs[xsb + m], acc[m]));
                }
            } else if constexpr (FMT == 2u) {
                device const q4_step4 &ts = ((device const q4_step4 *)(Rp + s.w_off))[ulong(r4_s) * nst + st];
                float d = float(ts.d[r_rr][b]), mv = float(ts.m[r_rr][b]);
                uint xsb = (st * 8u + b) * 16u + t0;
                #pragma unroll
                for (uint m = 0u; m < 8u; m++) {
                    if (m < nt) acc[m] = fma(d, C_tg[sg][m * 32u + lane], fma(mv, xs[xsb + m], acc[m]));
                }
            } else if constexpr (FMT == 1u) {
                device const q6_step4 &ts = ((device const q6_step4 *)(Rp + s.w_off))[ulong(r4_s) * nst + st];
                float d = float(ts.d[r_rr][b]);
                #pragma unroll
                for (uint m = 0u; m < 8u; m++) {
                    if (m < nt) acc[m] = fma(d, C_tg[sg][m * 32u + lane], acc[m]);
                }
            } else {
                device const q8_step4 &ts = ((device const q8_step4 *)(Rp + s.w_off))[ulong(r4_s) * nst + st];
                float d = float(ts.d[r_rr][b]);
                #pragma unroll
                for (uint m = 0u; m < 8u; m++) {
                    if (m < nt) acc[m] = fma(d, C_tg[sg][m * 32u + lane], acc[m]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint m = 0u; m < 8u; m++) C_tg[sg][m * 32u + lane] = acc[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < nvalid) {
        for (uint m = 0u; m < nt; m++) {
            float tot = C_tg[0][m * 32u + lane] + C_tg[1][m * 32u + lane] +
                        C_tg[2][m * 32u + lane] + C_tg[3][m * 32u + lane];
            y[(t0 + m) * p.yts + s.out_off + local0 + lane] = tot;
        }
    }
}
template [[host_name("mvs_b_sg_q8")]] kernel void mvs_b_sg_t<0>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("mvs_b_sg_q6")]] kernel void mvs_b_sg_t<1>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("mvs_b_sg_q4")]] kernel void mvs_b_sg_t<2>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("mvs_b_sg_q3")]] kernel void mvs_b_sg_t<3>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);

// Universal simdgroup_half8x8 factored-scale drafter matmul over INKD0001 tile32 [r32][st][8] (L = 1..8).
// Hardware matrix-unit path for non-Apple10 GPUs (M1-M4, A18 Pro / Mac Neo) with 0x6400 FP16 bit-trick + precomputed xsum.
// 4 simdgroups (128 threads/TG), 32 output rows, 14 KB TG memory, zero cross-SG barriers inside K loop.
template <uint FMT>
kernel void d_rp_sg_t(device const char *Rp [[buffer(0)]],
                      device const half *x0 [[buffer(1)]], device const half *x1 [[buffer(2)]], device const half *x2 [[buffer(3)]],
                      device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                      device const float *xs0 [[buffer(6)]], device const float *xs1 [[buffer(7)]], device const float *xs2 [[buffer(8)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint RN = 32u;
    uint row_tg = tgp.x * RN;
    uint k = 0u;
    while (k + 1u < p.nseg && row_tg >= p.seg[k + 1u].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(RN, s.rows - local0) : 0u;
    if (nvalid == 0u) return;
    uint nt = min(8u, p.ntok);
    if (nt == 0u) return;
    device const half *xh = s.in == 0u ? x0 : s.in == 1u ? x1 : x2;
    device const float *xs = s.in == 0u ? xs0 : s.in == 1u ? xs1 : xs2;
    uint nst = p.cols >> 8;
    const ulong r32_base0 = ulong(local0 >> 5) * nst * 8u;

    threadgroup half  B_tg[4][32 * 32];   // 8 KB: per-SG unpacked [32 rows][32 cols]
    threadgroup half  A_tg[4][8 * 32];    // 2 KB: per-SG input [8 tokens][32 cols]
    threadgroup float C_tg[4][8 * 32];    // 4 KB: per-SG partial [8 tokens][32 rows] (reused for final SG sum)

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint sub_r = lane >> 2;
    const uint col0  = (lane & 3u) * 8u;
    const uint r_sub = lane >> 2;
    const uint r_rr  = lane & 3u;
    const half2 bias4 = half2(1024.0h);
    const half2 bias6 = half2(1056.0h);

    for (uint st = 0u; st < nst; st++) {
        ulong sb = r32_base0 + ulong(st) * 8u;
        #pragma unroll
        for (uint gpass = 0u; gpass < 2u; gpass++) {
            uint b = sg + gpass * 4u;
            uint pidx = b * 4u + (lane & 3u);

            // Stage A [nt x 32] into A_tg[sg]
            uint x_col = st * 256u + b * 32u + lane;
            #pragma unroll
            for (uint m = 0u; m < 8u; m++) {
                A_tg[sg][m * 32u + lane] = (m < nt) ? xh[m * p.cols + x_col] : 0.0h;
            }

            // Unpack B [32 rows x 32 cols] directly into B_tg[sg]
            if constexpr (FMT == 2u) {
                device const q4_step4 &tl = ((device const q4_step4 *)(Rp + s.w_off))[sb + sub_r];
                #pragma unroll
                for (uint rr = 0u; rr < 4u; rr++) {
                    uint u = tl.q[rr][pidx];
                    half2 h0 = as_type<half2>(((u & 0xFu) | ((u & 0xF0u) << 12)) | 0x64006400u) - bias4;
                    half2 h1 = as_type<half2>((((u >> 8) & 0xFu) | (((u >> 8) & 0xF0u) << 12)) | 0x64006400u) - bias4;
                    half2 h2 = as_type<half2>((((u >> 16) & 0xFu) | (((u >> 16) & 0xF0u) << 12)) | 0x64006400u) - bias4;
                    half2 h3 = as_type<half2>((((u >> 24) & 0xFu) | (((u >> 24) & 0xF0u) << 12)) | 0x64006400u) - bias4;
                    uint off = (sub_r * 4u + rr) * 32u + col0;
                    B_tg[sg][off + 0u] = h0.x; B_tg[sg][off + 1u] = h0.y;
                    B_tg[sg][off + 2u] = h1.x; B_tg[sg][off + 3u] = h1.y;
                    B_tg[sg][off + 4u] = h2.x; B_tg[sg][off + 5u] = h2.y;
                    B_tg[sg][off + 6u] = h3.x; B_tg[sg][off + 7u] = h3.y;
                }
            } else if constexpr (FMT == 1u) {
                device const q6_step4 &tl = ((device const q6_step4 *)(Rp + s.w_off))[sb + sub_r];
                #pragma unroll
                for (uint rr = 0u; rr < 4u; rr++) {
                    uint ql = tl.qlo[rr][pidx], qh = uint(tl.qhi[rr][pidx]);
                    uint off = (sub_r * 4u + rr) * 32u + col0;
                    #pragma unroll
                    for (uint p2 = 0u; p2 < 4u; p2++) {
                        uint c0 = ((ql >> (p2 * 8u)) & 15u) | (((qh >> (p2 * 4u)) & 3u) << 4);
                        uint c1 = ((ql >> (p2 * 8u + 4u)) & 15u) | (((qh >> (p2 * 4u + 2u)) & 3u) << 4);
                        half2 hv = as_type<half2>((c0 | (c1 << 16)) | 0x64006400u) - bias6;
                        B_tg[sg][off + p2 * 2u] = hv.x; B_tg[sg][off + p2 * 2u + 1u] = hv.y;
                    }
                }
            } else {
                device const q8_step4 &tl = ((device const q8_step4 *)(Rp + s.w_off))[sb + sub_r];
                #pragma unroll
                for (uint rr = 0u; rr < 4u; rr++) {
                    uint2 w = tl.q[rr][pidx];
                    half4 lo = half4(as_type<char4>(w.x));
                    half4 hi = half4(as_type<char4>(w.y));
                    uint off = (sub_r * 4u + rr) * 32u + col0;
                    B_tg[sg][off + 0u] = lo.x; B_tg[sg][off + 1u] = lo.y; B_tg[sg][off + 2u] = lo.z; B_tg[sg][off + 3u] = lo.w;
                    B_tg[sg][off + 4u] = hi.x; B_tg[sg][off + 5u] = hi.y; B_tg[sg][off + 6u] = hi.z; B_tg[sg][off + 7u] = hi.w;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // 8x32 = (8x32) * (32x32)^T via 4x4 simdgroup_half8x8 -> float8x8
            simdgroup_half8x8 a8[4];
            #pragma unroll
            for (uint kk = 0u; kk < 4u; kk++) {
                simdgroup_load(a8[kk], &A_tg[sg][kk * 8u], 32u);
            }
            #pragma unroll
            for (uint n8 = 0u; n8 < 4u; n8++) {
                simdgroup_float8x8 p8 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
                #pragma unroll
                for (uint kk = 0u; kk < 4u; kk++) {
                    simdgroup_half8x8 b8;
                    simdgroup_load(b8, &B_tg[sg][(n8 * 8u) * 32u + kk * 8u], 32u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(p8, a8[kk], b8, p8);
                }
                simdgroup_store(p8, &C_tg[sg][n8 * 8u], 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Apply per-32-group scale (and affine min*xsum for Q4) in FP32; lane owns output row `lane` (0..31).
            if constexpr (FMT == 2u) {
                device const q4_step4 &ts = ((device const q4_step4 *)(Rp + s.w_off))[sb + r_sub];
                float d = float(ts.d[r_rr][b]), mv = float(ts.m[r_rr][b]);
                uint xsb = (st * 8u + b) * 8u;
                #pragma unroll
                for (uint m = 0u; m < 8u; m++) {
                    if (m < nt) acc[m] = fma(d, C_tg[sg][m * 32u + lane], fma(mv, xs[xsb + m], acc[m]));
                }
            } else if constexpr (FMT == 1u) {
                device const q6_step4 &ts = ((device const q6_step4 *)(Rp + s.w_off))[sb + r_sub];
                float d = float(ts.d[r_rr][b]);
                #pragma unroll
                for (uint m = 0u; m < 8u; m++) {
                    if (m < nt) acc[m] = fma(d, C_tg[sg][m * 32u + lane], acc[m]);
                }
            } else {
                device const q8_step4 &ts = ((device const q8_step4 *)(Rp + s.w_off))[sb + r_sub];
                float d = float(ts.d[r_rr][b]);
                #pragma unroll
                for (uint m = 0u; m < 8u; m++) {
                    if (m < nt) acc[m] = fma(d, C_tg[sg][m * 32u + lane], acc[m]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Final 4-SG reduction in C_tg[4][8*32]
    #pragma unroll
    for (uint m = 0u; m < 8u; m++) C_tg[sg][m * 32u + lane] = acc[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < nvalid) {
        for (uint m = 0u; m < nt; m++) {
            float tot = C_tg[0][m * 32u + lane] + C_tg[1][m * 32u + lane] +
                        C_tg[2][m * 32u + lane] + C_tg[3][m * 32u + lane];
            y[m * p.yts + s.out_off + local0 + lane] = tot;
        }
    }
}
template [[host_name("d_rp_sg_q8")]] kernel void d_rp_sg_t<0>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("d_rp_sg_q6")]] kernel void d_rp_sg_t<1>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);
template [[host_name("d_rp_sg_q4")]] kernel void d_rp_sg_t<2>(device const char *, device const half *, device const half *, device const half *, device float *, constant PSEG &, device const float *, device const float *, device const float *, uint2, uint, uint, uint);

// Apple9 / MacBook Neo N-split persistent-MMA Q4_1 drafter matmul over INKD0001 tile32 [r32][st][8] (L = 1..8).
// 4 simdgroups (128 threads/TG), 32 output rows/TG (8 rows/SG = 1 simdgroup_float8x8 acc), 6 KB TG memory,
// shared A_tg[8][256] loaded once per 256 cols via half4, zero final cross-SG reduction.
kernel void d_rp_neo_q4(device const char *Rp [[buffer(0)]],
                        device const half *x0 [[buffer(1)]], device const half *x1 [[buffer(2)]], device const half *x2 [[buffer(3)]],
                        device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                        device const float *xs0 [[buffer(6)]], device const float *xs1 [[buffer(7)]], device const float *xs2 [[buffer(8)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    (void)xs0; (void)xs1; (void)xs2;
    constexpr uint RN = 32u;
    uint row_tg = tgp.x * RN;
    uint k = 0u;
    while (k + 1u < p.nseg && row_tg >= p.seg[k + 1u].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(RN, s.rows - local0) : 0u;
    if (nvalid == 0u) return;
    uint nt = min(8u, p.ntok);
    if (nt == 0u) return;
    device const half *xh = s.in == 0u ? x0 : s.in == 1u ? x1 : x2;
    uint nst = p.cols >> 8;
    const uint r_loc = lane >> 2u;          // 0..7 row within this SG's 8 rows
    const uint c4    = lane & 3u;           // 0..3 -> 8 cols within 32-col group b
    const uint sub_r = sg * 2u + (r_loc >> 2u);
    const uint rr    = r_loc & 3u;
    const ulong r32_base0 = ulong(local0 >> 5u) * nst * 8u + sub_r;

    threadgroup union {
        struct {
            half A[8 * 256];     // 4 KB: shared input [8 tokens][256 cols]
            half B[4][8 * 32];   // 2 KB: per-SG dequantized [8 rows][32 cols]
        } s;
        float C[4][8 * 8];       // 1 KB: per-SG final [8 tokens][8 rows]
    } tg;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const half2 bias4 = half2(1024.0h);
    device const q4_step4 *W = (device const q4_step4 *)(Rp + s.w_off);
    const uint xm0 = (tid >> 6u) * 4u, xc = tid & 63u;

    for (uint st = 0u; st < nst; st++) {
        uint xoff = st * 256u;
        #pragma unroll
        for (uint dm = 0u; dm < 4u; dm++) {
            uint m = xm0 + dm;
            ((threadgroup half4 *)tg.s.A)[m * 64u + xc] =
                (m < nt) ? ((device const half4 *)(xh + m * p.cols + xoff))[xc] : half4(0.h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const q4_step4 &tl = W[r32_base0 + ulong(st) * 8u];
        #pragma unroll
        for (uint b = 0u; b < 8u; b++) {
            uint u = tl.q[rr][b * 4u + c4];
            half dv = tl.d[rr][b], mv = tl.m[rr][b];
            half2 h0 = fma(as_type<half2>(((u & 0xFu) | ((u & 0xF0u) << 12)) | 0x64006400u) - bias4, dv, mv);
            half2 h1 = fma(as_type<half2>((((u >> 8) & 0xFu) | (((u >> 8) & 0xF0u) << 12)) | 0x64006400u) - bias4, dv, mv);
            half2 h2 = fma(as_type<half2>((((u >> 16) & 0xFu) | (((u >> 16) & 0xF0u) << 12)) | 0x64006400u) - bias4, dv, mv);
            half2 h3 = fma(as_type<half2>((((u >> 24) & 0xFu) | (((u >> 24) & 0xF0u) << 12)) | 0x64006400u) - bias4, dv, mv);
            uint off = r_loc * 32u + c4 * 8u;
            *(threadgroup half4 *)(&tg.s.B[sg][off + 0u]) = half4(h0, h1);
            *(threadgroup half4 *)(&tg.s.B[sg][off + 4u]) = half4(h2, h3);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 4u; kk++) {
                simdgroup_half8x8 a8, b8;
                simdgroup_load(a8, &tg.s.A[b * 32u + kk * 8u], 256u);
                simdgroup_load(b8, &tg.s.B[sg][kk * 8u], 32u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a8, b8, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (st + 1u < nst) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, &tg.C[sg][0], 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < nt * 8u; i += 32u) {
        uint m = i >> 3u, rl = i & 7u;
        uint row_out = sg * 8u + rl;
        if (row_out < nvalid) y[m * p.yts + s.out_off + local0 + row_out] = tg.C[sg][i];
    }
}

// Small-M tensor-unit Q6_K matmul for DSpark target lm_head (L = 4..16), DK = 64.
template <uint DM>
kernel void d_q6_tc_t(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                      device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                      device float *y [[buffer(4)]], constant PSEG &p [[buffer(5)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint DN = 64, DK = 64;
    threadgroup union {
        struct { half Wt[DN * DK]; half Xt[DM * DK]; } s;
        float Ct[DM * DN];
    } tg;
    uint row_tg = tgp.x * DN, tok0 = tgp.y * DM;
    SEG s = p.seg[0];
    uint local0 = row_tg - s.row0;
    uint nvalid = local0 < s.rows ? min(DN, s.rows - local0) : 0;
    if (nvalid == 0) return;
    WQ6K wl{W + s.w_off + ulong(local0) * p.row_bytes, p.row_bytes, nvalid};
    device const float *xs = x0;
    uint xts = p.xts[0];
    constexpr auto desc = matmul2d_descriptor(DM, DN, DK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, extents<int32_t, DK, DM>, tensor_inline>(tg.s.Xt, extents<int32_t, DK, DM>());
    auto tW = tensor<threadgroup half, extents<int32_t, DK, DN>, tensor_inline>(tg.s.Wt, extents<int32_t, DK, DN>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
    uint wi = tid >> 1, wh = (tid & 1) * 16;
    for (uint k0 = 0; k0 < p.cols; k0 += DK) {
        WQ6K::Raw wr0, wr1;
        wl.fetch(wr0, tid, k0);
        wl.fetch(wr1, tid, k0 + 32);
        float v0[16], v1[16];
        wl.deq(v0, wr0, tid, k0);
        wl.deq(v1, wr1, tid, k0 + 32);
        threadgroup half4 *wd0 = (threadgroup half4 *)(tg.s.Wt + wi * DK + wh);
        threadgroup half4 *wd1 = (threadgroup half4 *)(tg.s.Wt + wi * DK + 32 + wh);
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            wd0[j] = half4(v0[4 * j], v0[4 * j + 1], v0[4 * j + 2], v0[4 * j + 3]);
            wd1[j] = half4(v1[4 * j], v1[4 * j + 1], v1[4 * j + 2], v1[4 * j + 3]);
        }
        if constexpr (DM == 8) {
            uint xj = tid >> 4, xc = (tid & 15) * 4;
            threadgroup half4 *xd = (threadgroup half4 *)(tg.s.Xt + xj * DK + xc);
            if (tok0 + xj < p.ntok) {
                xd[0] = half4(*(device const float4 *)(xs + (tok0 + xj) * xts + k0 + xc));
            } else {
                xd[0] = half4(0.h);
            }
        } else {
            uint xj = tid >> 3, xc = (tid & 7) * 8;
            threadgroup half4 *xd = (threadgroup half4 *)(tg.s.Xt + xj * DK + xc);
            if (tok0 + xj < p.ntok) {
                device const float4 *xf = (device const float4 *)(xs + (tok0 + xj) * xts + k0 + xc);
                xd[0] = half4(xf[0]); xd[1] = half4(xf[1]);
            } else {
                xd[0] = half4(0.h); xd[1] = half4(0.h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<threadgroup float, extents<int32_t, DN, DM>, tensor_inline>(tg.Ct, extents<int32_t, DN, DM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < DM * DN; i += 128) {
        uint t = i / DN, r = i % DN;
        if (tok0 + t < p.ntok && r < nvalid) y[(tok0 + t) * p.yts + s.out_off + local0 + r] = tg.Ct[i];
    }
}
template [[host_name("d_q6_tc")]]    kernel void d_q6_tc_t<16>(device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint);
template [[host_name("d_q6_tc_m8")]] kernel void d_q6_tc_t<8>(device const char *, device const float *, device const float *, device const float *, device float *, constant PSEG &, uint2, uint);

// Small-M tensor-unit 2-bit matmul + w2_b bias + per-TG max screen for DSpark shortlist (138 MiB vs 380 MiB Q6_K).
template <uint DM>
kernel void d_q2_tc_screen_t(device const q2_lm_step4 *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                             device const char *DW [[buffer(2)]], device float *y [[buffer(3)]],
                             device float2 *tg_max [[buffer(4)]], constant uint4 &p [[buffer(5)]], // total_rows, cols, ntok, xts
                             constant ulong &b_off [[buffer(6)]],
                             uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint DN = 64, DK = 64;
    constexpr uint A_STR = 132u, B_STR = 68u;
    constexpr uint A_SZ = (DM == 8) ? (8u * A_STR) : (DM * DK);
    constexpr uint B_SZ = (DM == 8) ? (4u * 16u * B_STR) : (DN * DK);
    threadgroup union {
        struct { half Wt[B_SZ]; half Xt[A_SZ]; } s;
        float Ct[DM * DN];
    } tg;
    threadgroup float smx[(DM == 8) ? 1 : 4];
    threadgroup half4 q2_lut[(DM == 8) ? 1 : 256];
    if constexpr (DM != 8) {
        q2_lut[tid] = half4(half(int(tid & 3u) * 2 - 3), half(int((tid >> 2u) & 3u) * 2 - 3),
                            half(int((tid >> 4u) & 3u) * 2 - 3), half(int((tid >> 6u) & 3u) * 2 - 3));
        uint t2 = tid + 128u;
        q2_lut[t2] = half4(half(int(t2 & 3u) * 2 - 3), half(int((t2 >> 2u) & 3u) * 2 - 3),
                           half(int((t2 >> 4u) & 3u) * 2 - 3), half(int((t2 >> 6u) & 3u) * 2 - 3));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row0 = tgp.x * DN, tok0 = tgp.y * DM;
    uint nvalid = row0 < p.x ? min(DN, p.x - row0) : 0u;
    if (nvalid == 0u) return;
    uint nsb = p.y >> 8;
    if constexpr (DM == 8) {
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        uint r_loc = lane >> 1u, c_half = lane & 1u;
        uint row_local = sg * 16u + r_loc;
        uint row = row0 + row_local;
        uint g4 = row >> 2u, rr = row & 3u;
        device const q2_lm_step4 *wrow = W + ulong(g4) * nsb;
        uint xm0 = (tid >> 5u) * 2u, xc4 = tid & 31u;
        threadgroup half *B_sg = &tg.s.Wt[sg * (16u * B_STR)];
        threadgroup half4 *wd = (threadgroup half4 *)(B_sg + r_loc * B_STR + c_half * 32u);
        uint4 qv = uint4(0u);
        half2 dv2 = half2(0.h);
        if (row_local < nvalid) {
            device const q2_lm_step4 &tl0 = wrow[0];
            qv = *(device const uint4 *)&tl0.q[rr][c_half * 8u];
            dv2 = *(device const half2 *)&tl0.d[rr][c_half * 2u];
        }
        for (uint k0 = 0u; k0 < p.y; k0 += 128u) {
            uint kbase = k0 + xc4 * 4u;
            #pragma unroll
            for (uint dm = 0u; dm < 2u; dm++) {
                uint m = xm0 + dm;
                ((threadgroup half4 *)(tg.s.Xt + m * A_STR))[xc4] =
                    (tok0 + m < p.z) ? half4(*(device const float4 *)(x0 + (tok0 + m) * p.w + kbase)) : half4(0.h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_local < nvalid) {
                unpack_q2_16(qv.x, dv2.x, wd);
                unpack_q2_16(qv.y, dv2.x, wd + 4u);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; j++) wd[j] = half4(0.h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 4u; kk++) {
                simdgroup_half8x8 a8, b0, b1;
                simdgroup_load(a8, &tg.s.Xt[kk * 8u], A_STR);
                simdgroup_load(b0, B_sg + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a8, b0, acc0);
                simdgroup_load(b1, B_sg + 8u * B_STR + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, a8, b1, acc1);
                simdgroup_load(a8, &tg.s.Xt[64u + kk * 8u], A_STR);
                simdgroup_load(b0, B_sg + 32u + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a8, b0, acc0);
                simdgroup_load(b1, B_sg + 8u * B_STR + 32u + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, a8, b1, acc1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (row_local < nvalid) {
                unpack_q2_16(qv.z, dv2.y, wd);
                unpack_q2_16(qv.w, dv2.y, wd + 4u);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; j++) wd[j] = half4(0.h);
            }
            uint k1 = k0 + 128u;
            if (k1 < p.y && row_local < nvalid) {
                device const q2_lm_step4 &tl = wrow[k1 >> 8u];
                uint ib1 = ((k1 >> 7u) & 1u) * 4u;
                qv = *(device const uint4 *)&tl.q[rr][ib1 * 4u + c_half * 8u];
                dv2 = *(device const half2 *)&tl.d[rr][ib1 + c_half * 2u];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 4u; kk++) {
                simdgroup_half8x8 a8, b0, b1;
                simdgroup_load(a8, &tg.s.Xt[32u + kk * 8u], A_STR);
                simdgroup_load(b0, B_sg + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a8, b0, acc0);
                simdgroup_load(b1, B_sg + 8u * B_STR + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, a8, b1, acc1);
                simdgroup_load(a8, &tg.s.Xt[96u + kk * 8u], A_STR);
                simdgroup_load(b0, B_sg + 32u + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a8, b0, acc0);
                simdgroup_load(b1, B_sg + 8u * B_STR + 32u + kk * 8u, B_STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, a8, b1, acc1);
            }
            if (k1 < p.y) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc0, &tg.Ct[sg * 16u], DN);
        simdgroup_store(acc1, &tg.Ct[sg * 16u + 8u], DN);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        constexpr auto desc = matmul2d_descriptor(DM, DN, DK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto tX = tensor<threadgroup half, extents<int32_t, DK, DM>, tensor_inline>(tg.s.Xt, extents<int32_t, DK, DM>());
        auto tW = tensor<threadgroup half, extents<int32_t, DK, DN>, tensor_inline>(tg.s.Wt, extents<int32_t, DK, DN>());
        auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
        uint wi = tid >> 1, wh = tid & 1;
        uint row = row0 + wi;
        uint g4 = row >> 2, rr = row & 3;
        device const q2_lm_step4 *wrow = W + ulong(g4) * nsb;
        for (uint k0 = 0; k0 < p.y; k0 += DK) {
            threadgroup half4 *wd = (threadgroup half4 *)(tg.s.Wt + wi * DK + wh * 32);
            if (wi < nvalid) {
                uint sb = k0 >> 8;
                uint ib = ((k0 & 255u) >> 5) + wh;
                device const q2_lm_step4 &tl = wrow[sb];
                half dv = tl.d[rr][ib];
                ushort4 qv = ((device const ushort4 *)&tl.q[rr][ib * 4])[0];
                wd[0] = q2_lut[qv.x & 0xFFu] * dv; wd[1] = q2_lut[qv.x >> 8u] * dv;
                wd[2] = q2_lut[qv.y & 0xFFu] * dv; wd[3] = q2_lut[qv.y >> 8u] * dv;
                wd[4] = q2_lut[qv.z & 0xFFu] * dv; wd[5] = q2_lut[qv.z >> 8u] * dv;
                wd[6] = q2_lut[qv.w & 0xFFu] * dv; wd[7] = q2_lut[qv.w >> 8u] * dv;
            } else {
                #pragma unroll
                for (uint j = 0; j < 8; j++) wd[j] = half4(0.h);
            }
            uint xj = tid >> 3, xc = (tid & 7) * 8;
            threadgroup half4 *xd = (threadgroup half4 *)(tg.s.Xt + xj * DK + xc);
            if (tok0 + xj < p.z) {
                device const float4 *xf = (device const float4 *)(x0 + (tok0 + xj) * p.w + k0 + xc);
                xd[0] = half4(xf[0]); xd[1] = half4(xf[1]);
            } else {
                xd[0] = half4(0.h); xd[1] = half4(0.h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tX, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tC = tensor<threadgroup float, extents<int32_t, DN, DM>, tensor_inline>(tg.Ct, extents<int32_t, DN, DM>());
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint nparts = (p.x + DN - 1u) / DN;
    uint nt = min(DM, p.z - tok0);
    if constexpr (DM == 8) {
        (void)smx;
        float bva = 0.f, bvb = 0.f;
        uint ra = row0 + lane, rb = ra + 32u;
        if (b_off != 0ul) {
            if (ra < 200058u) bva = ((device const float *)(DW + b_off))[ra];
            if (rb < 200058u) bvb = ((device const float *)(DW + b_off))[rb];
        }
        #pragma unroll
        for (uint pass = 0u; pass < 2u; pass++) {
            uint t = sg + pass * 4u;
            if (t >= nt) break;
            float va = -INFINITY, vb = -INFINITY;
            if (ra < 200058u) {
                va = tg.Ct[t * DN + lane] + bva;
                y[(tok0 + t) * 201024u + ra] = va;
            }
            if (rb < 200058u) {
                vb = tg.Ct[t * DN + lane + 32u] + bvb;
                y[(tok0 + t) * 201024u + rb] = vb;
            }
            float m = simd_max(max(va, vb));
            if (lane == 0u) tg_max[ulong(tok0 + t) * nparts + tgp.x] = float2(m, 0.f);
        }
    } else {
        float bv = 0.f;
        if (b_off != 0ul && tid < DN && (row0 + tid) < 200058u) {
            bv = ((device const float *)(DW + b_off))[row0 + tid];
        }
        for (uint t = 0; t < nt; t++) {
            float v = -INFINITY;
            if (tid < DN) {
                uint r = row0 + tid;
                if (r < 200058u) {
                    v = tg.Ct[t * DN + tid] + bv;
                    y[(tok0 + t) * 201024u + r] = v;
                }
            }
            float m = simd_max(v);
            if (lane == 0) smx[sg] = m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) tg_max[ulong(tok0 + t) * nparts + tgp.x] = float2(max(smx[0], smx[1]), 0.f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
template [[host_name("d_q2_tc_screen")]]    kernel void d_q2_tc_screen_t<16>(device const q2_lm_step4 *, device const float *, device const char *, device float *, device float2 *, constant uint4 &, constant ulong &, uint2, uint, uint, uint);
template [[host_name("d_q2_tc_screen_m8")]] kernel void d_q2_tc_screen_t<8>(device const q2_lm_step4 *, device const float *, device const char *, device float *, device float2 *, constant uint4 &, constant ulong &, uint2, uint, uint, uint);

// DSpark 2-stage shortlist helpers: grid (1, D), 1024 threads
kernel void d_q2_max(device const float2 *tg_max [[buffer(0)]], device uint *meta [[buffer(1)]],
                     constant uint &nparts [[buffer(2)]],
                     uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32];
    uint row = tgp.y;
    device const float2 *pt = tg_max + ulong(row) * nparts;
    float B = -INFINITY;
    for (uint k = tid; k < nparts; k += 1024u) B = max(B, pt[k].x);
    float M = simd_max(B);
    if (lane == 0) bv[sg] = M;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float BB = bv[0];
        for (uint k = 1; k < 32; k++) BB = max(BB, bv[k]);
        device uint *m = meta + row * 8;
        m[0] = as_type<uint>(BB);
        for (uint k = 1; k < 8; k++) m[k] = 0u;
    }
}

// 3-tier priority bucket filter per draft row: grid (196, D), 256 threads -> raw_ids[row*4096 + ...]
kernel void d_q2_filter(device const float *scores [[buffer(0)]], device atomic_uint *meta [[buffer(1)]],
                        device uint *raw_ids [[buffer(2)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = tgp.y;
    device atomic_uint *m = meta + row * 8;
    float gmax = as_type<float>(atomic_load_explicit(&m[0], memory_order_relaxed));
    float t0 = gmax - 6.0f, t1 = gmax - 10.0f, t2 = gmax - 15.0f;
    device const float *sc = scores + ulong(row) * 201024u;
    device uint *out = raw_ids + ulong(row) * 4096u;
    uint base = (tgp.x * 256u + tid) * 4u;
    for (uint j = 0; j < 4u; j++) {
        uint id = base + j;
        if (id >= 200058u) break;
        float v = sc[id];
        if (v < t2) continue;
        if (v >= t0) {
            uint pos = atomic_fetch_add_explicit(&m[1], 1u, memory_order_relaxed);
            if (pos < 512u) out[pos] = id;
        } else if (v >= t1) {
            uint pos = atomic_fetch_add_explicit(&m[2], 1u, memory_order_relaxed);
            if (pos < 1024u) out[512u + pos] = id;
        } else {
            uint pos = atomic_fetch_add_explicit(&m[3], 1u, memory_order_relaxed);
            if (pos < 1536u) out[1536u + pos] = id;
        }
    }
}

// Clamp tier counts to <= 2048 candidates per draft row: grid (1, D), 32 threads.
kernel void d_q2_plan(device uint *meta [[buffer(0)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;
    device uint *m = meta + tgp.y * 8;
    uint c0 = min(m[1], 512u);
    uint c1 = min(m[2], 1024u);
    uint c2 = min(m[3], 1536u);
    uint n1 = min(c1, 2048u - c0);
    uint n2 = min(c2, 2048u - c0 - n1);
    m[1] = c0; m[2] = n1; m[3] = n2;
    m[4] = c0 + n1 + n2;
}

// Exact Q6_K lm_head + w2_b on the <= 2048 shortlisted candidates per draft row: grid (512, D), 128 threads.
struct DCANDP { ulong w_off; ulong b_off; uint cols; uint row_bytes; };
kernel void d_q6_cand(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                      device const char *DW [[buffer(2)]], device const uint *meta [[buffer(3)]],
                      device const uint *raw_ids [[buffer(4)]], device uint *cand_rows [[buffer(5)]],
                      device float *cand_base [[buffer(6)]], constant DCANDP &p [[buffer(7)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint t = tgp.y;
    device const uint *m = meta + t * 8;
    uint c0 = m[1], n1 = m[2], tot = m[4];
    uint cidx = tgp.x * 4u + sg;
    if (cidx >= tot) return;
    device const uint *rids = raw_ids + ulong(t) * 4096u;
    uint row = cidx < c0 ? rids[cidx]
             : cidx < c0 + n1 ? rids[512u + (cidx - c0)]
             : rids[1536u + (cidx - c0 - n1)];
    uint n = lane >> 4, qp = (lane >> 3) & 1, l = (lane & 7) * 4, is = (lane >> 2) & 1;
    uint ql_off = 64 * n + 32 * qp + l, qh_off = 32 * n + l, sc_off = 8 * n + is + 2 * qp;
    uint qh_sh0 = 2 * qp, qh_sh1 = 4 + 2 * qp;
    uint nsb = p.cols / 256u;
    device const block_q6_K *bks = (device const block_q6_K *)(W + p.w_off + ulong(row) * p.row_bytes);
    device const float *xt = x0 + ulong(t) * H;
    float acc = 0.f;
    for (uint sb = 0; sb < nsb; sb++) {
        device const float *xb = xt + sb * 256 + n * 128 + 32 * qp + l;
        float4 xa = *(device const float4 *)(xb);
        float4 xb4 = *(device const float4 *)(xb + 64);
        device const block_q6_K *bk = bks + sb;
        float d = float(bk->d);
        uchar4 ql = uchar4(*(device const packed_uchar4 *)(bk->ql + ql_off));
        uchar4 qh = uchar4(*(device const packed_uchar4 *)(bk->qh + qh_off));
        float ds0 = d * float(bk->scales[sc_off]);
        float ds1 = d * float(bk->scales[sc_off + 4]);
        float4 wa = float4(int4((ql & 0xF) | (((qh >> qh_sh0) & 3) << 4)) - 32) * ds0;
        float4 wb = float4(int4((ql >>  4) | (((qh >> qh_sh1) & 3) << 4)) - 32) * ds1;
        acc += dot(wa, xa) + dot(wb, xb4);
    }
    float v = simd_sum(acc);
    if (lane == 0) {
        float bv = (p.b_off != 0ul) ? ((device const float *)(DW + p.b_off))[row] : 0.f;
        cand_rows[ulong(t) * 2048u + cidx] = row;
        cand_base[ulong(t) * 2048u + cidx] = v + bv;
    }
}

// Exact Q8_0 lm_head + w2_b on <= 2048 shortlisted candidates per draft row: grid (512, D), 128 threads.
kernel void d_q8_cand(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                      device const char *DW [[buffer(2)]], device const uint *meta [[buffer(3)]],
                      device const uint *raw_ids [[buffer(4)]], device uint *cand_rows [[buffer(5)]],
                      device float *cand_base [[buffer(6)]], constant DCANDP &p [[buffer(7)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint t = tgp.y;
    device const uint *m = meta + t * 8;
    uint c0 = m[1], n1 = m[2], tot = m[4];
    uint cidx = tgp.x * 4u + sg;
    if (cidx >= tot) return;
    device const uint *rids = raw_ids + ulong(t) * 4096u;
    uint row = cidx < c0 ? rids[cidx]
             : cidx < c0 + n1 ? rids[512u + (cidx - c0)]
             : rids[1536u + (cidx - c0 - n1)];
    uint nb = p.cols / 32u;
    device const block_q8_0 *bks = (device const block_q8_0 *)(W + p.w_off + ulong(row) * p.row_bytes);
    device const float *xt = x0 + ulong(t) * H;
    uint ib_sub = lane >> 2, pt = lane & 3;
    float acc = 0.f;
    for (uint ib = ib_sub; ib < nb; ib += 8u) {
        device const block_q8_0 *bk = bks + ib;
        device const packed_char4 *qq = (device const packed_char4 *)(bk->qs + pt * 8);
        device const float4 *xf = (device const float4 *)(xt + ib * 32 + pt * 8);
        acc += float(bk->d) * (dot(float4(char4(qq[0])), xf[0]) + dot(float4(char4(qq[1])), xf[1]));
    }
    float v = simd_sum(acc);
    if (lane == 0) {
        float bv = (p.b_off != 0ul) ? ((device const float *)(DW + p.b_off))[row] : 0.f;
        cand_rows[ulong(t) * 2048u + cidx] = row;
        cand_base[ulong(t) * 2048u + cidx] = v + bv;
    }
}

// Block attention: grid (8 KV heads, nch), 256 threads (8 simdgroups = 8 block rows). Each SG holds
// all 3 GQA heads of its block row, sharing cooperatively-loaded 8-key K/V tiles (24x less KV reads).
struct DATT { uint n; uint lo; uint layer; uint ring; uint slots; uint chunk; uint nchunks; uint pad; };
kernel void d_attn_split(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                         device const char *V [[buffer(2)]], device float *scratch [[buffer(3)]],
                         device float *o [[buffer(4)]], constant DATT &p [[buffer(5)]],
                         uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 kv_buf[8][32];
    uint hk = g.x, c = g.y, tk = sg;
    uint h0 = hk * 3, h1 = h0 + 1, h2 = h0 + 2;
    const float scale = rsqrt(128.f);
    device const float *qt = q + tk * 3072;
    float4 q0 = *(device const float4 *)(qt + h0 * 128 + lane * 4) * scale;
    float4 q1 = *(device const float4 *)(qt + h1 * 128 + lane * 4) * scale;
    float4 q2 = *(device const float4 *)(qt + h2 * 128 + lane * 4) * scale;
    uint end = p.n + 8;
    uint t0 = p.lo + c * p.chunk, t1 = min(t0 + p.chunk, end);
    float m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f, m2 = -INFINITY, l2 = 0.f;
    float4 acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    for (uint b = t0; b < t1; b += 8) {
        uint nk = min(8u, t1 - b);
        if (sg < nk) {
            ulong hidx = dslot(p.layer, b + sg, p.ring, p.slots) * 8 + hk;
            kv_buf[sg][lane] = dkv_load_q8(K, hidx, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s0[8], s1[8], s2[8];
        float bm0 = -INFINITY, bm1 = -INFINITY, bm2 = -INFINITY;
        for (uint kk = 0; kk < nk; kk++) {
            float4 kv = kv_buf[kk][lane];
            s0[kk] = simd_sum(dot(q0, kv)); bm0 = max(bm0, s0[kk]);
            s1[kk] = simd_sum(dot(q1, kv)); bm1 = max(bm1, s1[kk]);
            s2[kk] = simd_sum(dot(q2, kv)); bm2 = max(bm2, s2[kk]);
        }
        float mn0 = max(m0, bm0), a0 = m0 == -INFINITY ? 0.f : exp(m0 - mn0); acc0 *= a0; l0 *= a0; m0 = mn0;
        float mn1 = max(m1, bm1), a1 = m1 == -INFINITY ? 0.f : exp(m1 - mn1); acc1 *= a1; l1 *= a1; m1 = mn1;
        float mn2 = max(m2, bm2), a2 = m2 == -INFINITY ? 0.f : exp(m2 - mn2); acc2 *= a2; l2 *= a2; m2 = mn2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < nk) {
            ulong hidx = dslot(p.layer, b + sg, p.ring, p.slots) * 8 + hk;
            kv_buf[sg][lane] = dkv_load_q8(V, hidx, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < nk; kk++) {
            float w0 = exp(s0[kk] - m0), w1 = exp(s1[kk] - m1), w2 = exp(s2[kk] - m2);
            l0 += w0; l1 += w1; l2 += w2;
            float4 vv = kv_buf[kk][lane];
            acc0 += w0 * vv; acc1 += w1 * vv; acc2 += w2 * vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.nchunks == 1) {
        *(device float4 *)(o + tk * 3072 + h0 * 128 + lane * 4) = acc0 / l0;
        *(device float4 *)(o + tk * 3072 + h1 * 128 + lane * 4) = acc1 / l1;
        *(device float4 *)(o + tk * 3072 + h2 * 128 + lane * 4) = acc2 / l2;
        return;
    }
    device float *o0 = scratch + ((tk * 24 + h0) * p.nchunks + c) * 132;
    device float *o1 = scratch + ((tk * 24 + h1) * p.nchunks + c) * 132;
    device float *o2 = scratch + ((tk * 24 + h2) * p.nchunks + c) * 132;
    if (lane == 0) { o0[0] = m0; o0[1] = l0; o1[0] = m1; o1[1] = l1; o2[0] = m2; o2[1] = l2; }
    *(device float4 *)(o0 + 4 + lane * 4) = acc0;
    *(device float4 *)(o1 + 4 + lane * 4) = acc1;
    *(device float4 *)(o2 + 4 + lane * 4) = acc2;
}
kernel void d_attn_combine(device const float *scratch [[buffer(0)]], device float *o [[buffer(1)]],
                           constant DATT &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint h = g.x, tk = g.y;
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint c = 0; c < p.nchunks; c++) {
        device const float *pc = scratch + ((tk * 24 + h) * p.nchunks + c) * 132;
        float mc = pc[0], lc = pc[1];
        if (lc == 0.f) continue;
        float mn = max(m, mc);
        float a = m == -INFINITY ? 0.f : exp(m - mn), b = exp(mc - mn);
        acc = acc * a + *(device const float4 *)(pc + 4 + lane * 4) * b;
        l = l * a + lc * b;
        m = mn;
    }
    *(device float4 *)(o + tk * 3072 + h * 128 + lane * 4) = acc / l;
}

kernel void d_add(device float *h [[buffer(0)]], device const float *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    h[i] += y[i];
}

// act[t][j] = silu(g) * u from gu rows [8][18432] (gate 0, up 9216), vectorized float4.
kernel void d_swiglu(device const float *gu [[buffer(0)]], device float *act [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    uint i = g.x * 4;
    if (i >= 9216) return;
    float4 a = *(device const float4 *)(gu + g.y * 18432 + i);
    float4 u = *(device const float4 *)(gu + g.y * 18432 + 9216 + i);
    *(device float4 *)(act + g.y * 9216 + i) = a / (1.f + exp(-a)) * u;
}

// Precompute the state/prev-independent 90% of joint_proj (cols 512..5119: hid[1..n] and f_rnn)
// once per draft block: 256 TGs x 32 threads (3 rows/TG: j, 256+j, 512+j, sharing f_rnn & hid loads).
struct DJPRE { ulong w_off, b_off; uint n, fslot; };
kernel void d_joint_pre(device const char *W [[buffer(0)]], device const float *hid [[buffer(1)]],
                        device const float *frnn [[buffer(2)]], device float *jconst [[buffer(3)]],
                        constant DJPRE &p [[buffer(4)]],
                        uint j [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const ushort *jw = (device const ushort *)(W + p.w_off);
    device const float *fv = frnn + ulong(p.fslot) * H;
    device const float *bias = (device const float *)(W + p.b_off);
    uint rows[3] = {j, 256 + j, 512 + j};
    float base[3];
    // Part 1: f_rnn (cols 2816..5119)
    {
        device const uint4 *r0 = (device const uint4 *)(jw + ulong(rows[0]) * 5120 + 2816);
        device const uint4 *r1 = (device const uint4 *)(jw + ulong(rows[1]) * 5120 + 2816);
        device const uint4 *r2 = (device const uint4 *)(jw + ulong(rows[2]) * 5120 + 2816);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f;
        for (uint c8 = lane; c8 < 288; c8 += 32) {
            device const float4 *f4 = (device const float4 *)(fv + c8 * 8);
            float4 fa = f4[0], fb = f4[1];
            uint4 w0 = r0[c8], w1 = r1[c8], w2 = r2[c8];
            a0 += dot(float4(as_type<float>(w0.x << 16), as_type<float>(w0.x & 0xFFFF0000u),
                             as_type<float>(w0.y << 16), as_type<float>(w0.y & 0xFFFF0000u)), fa)
                + dot(float4(as_type<float>(w0.z << 16), as_type<float>(w0.z & 0xFFFF0000u),
                             as_type<float>(w0.w << 16), as_type<float>(w0.w & 0xFFFF0000u)), fb);
            a1 += dot(float4(as_type<float>(w1.x << 16), as_type<float>(w1.x & 0xFFFF0000u),
                             as_type<float>(w1.y << 16), as_type<float>(w1.y & 0xFFFF0000u)), fa)
                + dot(float4(as_type<float>(w1.z << 16), as_type<float>(w1.z & 0xFFFF0000u),
                             as_type<float>(w1.w << 16), as_type<float>(w1.w & 0xFFFF0000u)), fb);
            a2 += dot(float4(as_type<float>(w2.x << 16), as_type<float>(w2.x & 0xFFFF0000u),
                             as_type<float>(w2.y << 16), as_type<float>(w2.y & 0xFFFF0000u)), fa)
                + dot(float4(as_type<float>(w2.z << 16), as_type<float>(w2.z & 0xFFFF0000u),
                             as_type<float>(w2.w << 16), as_type<float>(w2.w & 0xFFFF0000u)), fb);
        }
        base[0] = simd_sum(a0) + bias[rows[0]];
        base[1] = simd_sum(a1) + bias[rows[1]];
        base[2] = simd_sum(a2) + bias[rows[2]];
    }
    // Part 2: hid[1..n] (cols 512..2815) — one row at a time keeps accumulators in registers
    uint n = p.n;
    #pragma unroll
    for (uint k = 0; k < 3; k++) {
        device const uint4 *rh = (device const uint4 *)(jw + ulong(rows[k]) * 5120 + 512);
        float ah0 = 0.f, ah1 = 0.f, ah2 = 0.f, ah3 = 0.f, ah4 = 0.f, ah5 = 0.f, ah6 = 0.f;
        for (uint c8 = lane; c8 < 288; c8 += 32) {
            uint4 wh = rh[c8];
            float4 wa = float4(as_type<float>(wh.x << 16), as_type<float>(wh.x & 0xFFFF0000u),
                               as_type<float>(wh.y << 16), as_type<float>(wh.y & 0xFFFF0000u));
            float4 wb = float4(as_type<float>(wh.z << 16), as_type<float>(wh.z & 0xFFFF0000u),
                               as_type<float>(wh.w << 16), as_type<float>(wh.w & 0xFFFF0000u));
            uint co = c8 * 8;
            if (n > 0) { device const float4 *h = (device const float4 *)(hid + 1 * H + co); ah0 += dot(wa, h[0]) + dot(wb, h[1]); }
            if (n > 1) { device const float4 *h = (device const float4 *)(hid + 2 * H + co); ah1 += dot(wa, h[0]) + dot(wb, h[1]); }
            if (n > 2) { device const float4 *h = (device const float4 *)(hid + 3 * H + co); ah2 += dot(wa, h[0]) + dot(wb, h[1]); }
            if (n > 3) { device const float4 *h = (device const float4 *)(hid + 4 * H + co); ah3 += dot(wa, h[0]) + dot(wb, h[1]); }
            if (n > 4) { device const float4 *h = (device const float4 *)(hid + 5 * H + co); ah4 += dot(wa, h[0]) + dot(wb, h[1]); }
            if (n > 5) { device const float4 *h = (device const float4 *)(hid + 6 * H + co); ah5 += dot(wa, h[0]) + dot(wb, h[1]); }
            if (n > 6) { device const float4 *h = (device const float4 *)(hid + 7 * H + co); ah6 += dot(wa, h[0]) + dot(wb, h[1]); }
        }
        uint r = rows[k];
        float b = base[k];
        if (n > 0) { float v = simd_sum(ah0) + b; if (lane == 0) jconst[0 * 768 + r] = v; }
        if (n > 1) { float v = simd_sum(ah1) + b; if (lane == 0) jconst[1 * 768 + r] = v; }
        if (n > 2) { float v = simd_sum(ah2) + b; if (lane == 0) jconst[2 * 768 + r] = v; }
        if (n > 3) { float v = simd_sum(ah3) + b; if (lane == 0) jconst[3 * 768 + r] = v; }
        if (n > 4) { float v = simd_sum(ah4) + b; if (lane == 0) jconst[4 * 768 + r] = v; }
        if (n > 5) { float v = simd_sum(ah5) + b; if (lane == 0) jconst[5 * 768 + r] = v; }
        if (n > 6) { float v = simd_sum(ah6) + b; if (lane == 0) jconst[6 * 768 + r] = v; }
    }
}

// Recurrent head step i: only reads the contiguous 768 x 512 BF16 [state | w1[prev]] slice (0.78 MB)
// and adds precomputed jconst[step - 1]. 256 TGs x 32 threads (2 iterations per lane).
struct DJNT { ulong w1_off; uint step; uint pad; };
kernel void d_joint_step(device const ushort *Js [[buffer(0)]], device const char *W [[buffer(1)]],
                         device const float *st_in [[buffer(2)]], device float *st_out [[buffer(3)]],
                         device float *lat [[buffer(4)]], device const float *jconst [[buffer(5)]],
                         device const int *tok [[buffer(6)]], constant DJNT &p [[buffer(7)]],
                         uint j [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const ushort *w1 = (device const ushort *)(W + p.w1_off) + ulong(tok[p.step - 1]) * 256;
    device const uint4 *r0 = (device const uint4 *)(Js + ulong(j) * 512);
    device const uint4 *r1 = (device const uint4 *)(Js + ulong(256 + j) * 512);
    device const uint4 *r2 = (device const uint4 *)(Js + ulong(512 + j) * 512);
    // Iteration 0: state[0..255] (c8 = lane)
    device const float4 *s4 = (device const float4 *)(st_in + lane * 8);
    float4 sa = s4[0], sb = s4[1];
    uint4 w0 = r0[lane], w1v = r1[lane], w2 = r2[lane];
    float a0 = dot(float4(as_type<float>(w0.x << 16), as_type<float>(w0.x & 0xFFFF0000u),
                          as_type<float>(w0.y << 16), as_type<float>(w0.y & 0xFFFF0000u)), sa)
             + dot(float4(as_type<float>(w0.z << 16), as_type<float>(w0.z & 0xFFFF0000u),
                          as_type<float>(w0.w << 16), as_type<float>(w0.w & 0xFFFF0000u)), sb);
    float a1 = dot(float4(as_type<float>(w1v.x << 16), as_type<float>(w1v.x & 0xFFFF0000u),
                          as_type<float>(w1v.y << 16), as_type<float>(w1v.y & 0xFFFF0000u)), sa)
             + dot(float4(as_type<float>(w1v.z << 16), as_type<float>(w1v.z & 0xFFFF0000u),
                          as_type<float>(w1v.w << 16), as_type<float>(w1v.w & 0xFFFF0000u)), sb);
    float a2 = dot(float4(as_type<float>(w2.x << 16), as_type<float>(w2.x & 0xFFFF0000u),
                          as_type<float>(w2.y << 16), as_type<float>(w2.y & 0xFFFF0000u)), sa)
             + dot(float4(as_type<float>(w2.z << 16), as_type<float>(w2.z & 0xFFFF0000u),
                          as_type<float>(w2.w << 16), as_type<float>(w2.w & 0xFFFF0000u)), sb);
    // Iteration 1: w1[prev][0..255] (c8 = 32 + lane)
    uint4 tw = ((device const uint4 *)w1)[lane];
    float4 ta = float4(as_type<float>(tw.x << 16), as_type<float>(tw.x & 0xFFFF0000u),
                       as_type<float>(tw.y << 16), as_type<float>(tw.y & 0xFFFF0000u));
    float4 tb = float4(as_type<float>(tw.z << 16), as_type<float>(tw.z & 0xFFFF0000u),
                       as_type<float>(tw.w << 16), as_type<float>(tw.w & 0xFFFF0000u));
    uint c1 = 32 + lane;
    w0 = r0[c1]; w1v = r1[c1]; w2 = r2[c1];
    a0 += dot(float4(as_type<float>(w0.x << 16), as_type<float>(w0.x & 0xFFFF0000u),
                     as_type<float>(w0.y << 16), as_type<float>(w0.y & 0xFFFF0000u)), ta)
        + dot(float4(as_type<float>(w0.z << 16), as_type<float>(w0.z & 0xFFFF0000u),
                     as_type<float>(w0.w << 16), as_type<float>(w0.w & 0xFFFF0000u)), tb);
    a1 += dot(float4(as_type<float>(w1v.x << 16), as_type<float>(w1v.x & 0xFFFF0000u),
                     as_type<float>(w1v.y << 16), as_type<float>(w1v.y & 0xFFFF0000u)), ta)
        + dot(float4(as_type<float>(w1v.z << 16), as_type<float>(w1v.z & 0xFFFF0000u),
                     as_type<float>(w1v.w << 16), as_type<float>(w1v.w & 0xFFFF0000u)), tb);
    a2 += dot(float4(as_type<float>(w2.x << 16), as_type<float>(w2.x & 0xFFFF0000u),
                     as_type<float>(w2.y << 16), as_type<float>(w2.y & 0xFFFF0000u)), ta)
        + dot(float4(as_type<float>(w2.z << 16), as_type<float>(w2.z & 0xFFFF0000u),
                     as_type<float>(w2.w << 16), as_type<float>(w2.w & 0xFFFF0000u)), tb);
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (lane != 0) return;
    device const float *jc = jconst + (p.step - 1) * 768;
    float gate = 1.f / (1.f + exp(-(a0 + jc[j]))), cand = tanh(a1 + jc[256 + j]);
    st_out[j] = cand + gate * (st_in[j] - cand);
    lat[j] = tanh(a2 + jc[512 + j]);
}

// Step logits (16-byte-aligned Q4_0 markov_w2, 144 B/row = 28.8 MB): softcap(base + w2 . lat + b2)
// for 64 rows/TG (8 SGs x 8 rows, pre-issued 4-row batches). Only lane 0 runs softcap/exp/argmax.
struct w2_q4_row { half d[8]; uint qs[32]; };
struct DW2 { ulong b_off; uint nrows; uint write_logits; };
kernel void d_w2_q4(device const w2_q4_row *W2q [[buffer(0)]], device const char *W [[buffer(1)]],
                    device const float *lat [[buffer(2)]], device const float *base [[buffer(3)]],
                    device float *logits [[buffer(4)]], device float4 *part [[buffer(5)]],
                    constant DW2 &p [[buffer(6)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8], bs[8]; threadgroup uint bi[8];
    uint ib = lane >> 2, pt = lane & 3;
    device const float4 *lv = (device const float4 *)(lat + ib * 32 + pt * 8);
    float4 la = lv[0], lb = lv[1];
    float s_lat = dot(la + lb, float4(1.f));
    device const float *b2 = (device const float *)(W + p.b_off);
    float best = -INFINITY, sum = 0.f; uint bidx = 0xFFFFFFFFu;
    uint row0 = tg * 64 + sg * 8;
    for (uint rb = 0; rb < 8; rb += 4) {
        half ds[4]; uint qs[4];
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            uint row = row0 + rb + k;
            if (row < p.nrows) {
                ds[k] = W2q[row].d[ib];
                qs[k] = W2q[row].qs[lane];
            } else {
                ds[k] = 0.h; qs[k] = 0x88888888u;
            }
        }
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            uint row = row0 + rb + k;
            if (row >= p.nrows) break;
            uint q = qs[k];
            float4 wa = float4(q & 0xFu, (q >> 4) & 0xFu, (q >> 8) & 0xFu, (q >> 12) & 0xFu);
            float4 wb = float4((q >> 16) & 0xFu, (q >> 20) & 0xFu, (q >> 24) & 0xFu, q >> 28);
            float a = simd_sum(float(ds[k]) * (dot(wa, la) + dot(wb, lb) - 8.f * s_lat));
            if (lane == 0) {
                float v = softcap(base[row] + a + b2[row], 30.f);
                if (p.write_logits) logits[row] = v;
                if (v > best) { sum = sum * exp(best - v) + 1.f; best = v; bidx = row; }
                else sum += exp(v - best);
            }
        }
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

// Step logits (Q8_0-quantized markov_w2, 256 cols = 8 blocks/row): softcap(base + w2 . lat + b2)
// for 64 rows per threadgroup (8 simdgroups x 8 rows), with per-TG max, index, and softmax sum.
// Skips writing full logits when p.write_logits == 0.
kernel void d_w2_q8(device const char *W2q [[buffer(0)]], device const char *W [[buffer(1)]],
                    device const float *lat [[buffer(2)]], device const float *base [[buffer(3)]],
                    device float *logits [[buffer(4)]], device float4 *part [[buffer(5)]],
                    constant DW2 &p [[buffer(6)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8], bs[8]; threadgroup uint bi[8];
    uint ib = lane >> 2, pt = lane & 3;
    device const float4 *lv = (device const float4 *)(lat + ib * 32 + pt * 8);
    float4 la = lv[0], lb = lv[1];
    device const float *b2 = (device const float *)(W + p.b_off);
    float best = -INFINITY, sum = 0.f; uint bidx = 0xFFFFFFFFu;
    for (uint r = 0; r < 8; r++) {
        uint row = tg * 64 + sg * 8 + r;
        if (row >= p.nrows) break;
        device const block_q8_0 *bk = (device const block_q8_0 *)(W2q + ulong(row) * 272) + ib;
        device const packed_char4 *qq = (device const packed_char4 *)(bk->qs + pt * 8);
        float a = simd_sum(float(bk->d) * (dot(float4(char4(qq[0])), la) + dot(float4(char4(qq[1])), lb)));
        if (lane == 0) {
            float v = softcap(base[row] + a + b2[row], 30.f);
            if (p.write_logits) logits[row] = v;
            if (v > best) { sum = sum * exp(best - v) + 1.f; best = v; bidx = row; }
            else sum += exp(v - best);
        }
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

// ================================================================ Adaptive Tree DSpark
struct DTreeNode { int tok; int parent; uint depth; uint rank; uint st_slot; float conf; float cum_q; uint pad; };
struct DFront { uint n_active; uint n_nodes; uint active_idx[4]; };
struct Top4Part { float v[4]; uint idx[4]; float sum; float pad[3]; };
struct Top4Out { int tok[4]; float prob[4]; };

inline void top4_insert(thread float bv[4], thread uint bi[4], float v, uint idx) {
    if (v < bv[3] || (v == bv[3] && idx >= bi[3])) return;
    int pos = 3;
    while (pos > 0 && (v > bv[pos - 1] || (v == bv[pos - 1] && idx < bi[pos - 1]))) {
        bv[pos] = bv[pos - 1]; bi[pos] = bi[pos - 1]; pos--;
    }
    bv[pos] = v; bi[pos] = idx;
}

// Batched recurrent step for B active tree parents (grid (256, B), 32 threads/TG).
struct DJTREE { ulong w1_off; uint step; uint out_st_base; };
kernel void d_joint_step_tree(device const ushort *Js [[buffer(0)]], device const char *W [[buffer(1)]],
                              device float *st_buf [[buffer(2)]], device float *lat_buf [[buffer(3)]],
                              device const float *jconst [[buffer(4)]], device const DTreeNode *nodes [[buffer(5)]],
                              device const DFront *front [[buffer(6)]], constant DJTREE &p [[buffer(7)]],
                              uint2 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint j = tgp.x, b = tgp.y;
    if (b >= front->n_active) return;
    DTreeNode nd = nodes[front->active_idx[b]];
    device const float *st_in = st_buf + ulong(nd.st_slot) * 256;
    device float *st_out = st_buf + ulong(p.out_st_base + b) * 256;
    device float *lat = lat_buf + ulong(b) * 256;
    device const ushort *w1 = (device const ushort *)(W + p.w1_off) + ulong(nd.tok) * 256;
    device const uint4 *r0 = (device const uint4 *)(Js + ulong(j) * 512);
    device const uint4 *r1 = (device const uint4 *)(Js + ulong(256 + j) * 512);
    device const uint4 *r2 = (device const uint4 *)(Js + ulong(512 + j) * 512);
    device const float4 *s4 = (device const float4 *)(st_in + lane * 8);
    float4 sa = s4[0], sb = s4[1];
    uint4 w0 = r0[lane], w1v = r1[lane], w2 = r2[lane];
    float a0 = dot(float4(as_type<float>(w0.x << 16), as_type<float>(w0.x & 0xFFFF0000u),
                          as_type<float>(w0.y << 16), as_type<float>(w0.y & 0xFFFF0000u)), sa)
             + dot(float4(as_type<float>(w0.z << 16), as_type<float>(w0.z & 0xFFFF0000u),
                          as_type<float>(w0.w << 16), as_type<float>(w0.w & 0xFFFF0000u)), sb);
    float a1 = dot(float4(as_type<float>(w1v.x << 16), as_type<float>(w1v.x & 0xFFFF0000u),
                          as_type<float>(w1v.y << 16), as_type<float>(w1v.y & 0xFFFF0000u)), sa)
             + dot(float4(as_type<float>(w1v.z << 16), as_type<float>(w1v.z & 0xFFFF0000u),
                          as_type<float>(w1v.w << 16), as_type<float>(w1v.w & 0xFFFF0000u)), sb);
    float a2 = dot(float4(as_type<float>(w2.x << 16), as_type<float>(w2.x & 0xFFFF0000u),
                          as_type<float>(w2.y << 16), as_type<float>(w2.y & 0xFFFF0000u)), sa)
             + dot(float4(as_type<float>(w2.z << 16), as_type<float>(w2.z & 0xFFFF0000u),
                          as_type<float>(w2.w << 16), as_type<float>(w2.w & 0xFFFF0000u)), sb);
    uint4 tw = ((device const uint4 *)w1)[lane];
    float4 ta = float4(as_type<float>(tw.x << 16), as_type<float>(tw.x & 0xFFFF0000u),
                       as_type<float>(tw.y << 16), as_type<float>(tw.y & 0xFFFF0000u));
    float4 tb = float4(as_type<float>(tw.z << 16), as_type<float>(tw.z & 0xFFFF0000u),
                       as_type<float>(tw.w << 16), as_type<float>(tw.w & 0xFFFF0000u));
    uint c1 = 32 + lane;
    w0 = r0[c1]; w1v = r1[c1]; w2 = r2[c1];
    a0 += dot(float4(as_type<float>(w0.x << 16), as_type<float>(w0.x & 0xFFFF0000u),
                     as_type<float>(w0.y << 16), as_type<float>(w0.y & 0xFFFF0000u)), ta)
        + dot(float4(as_type<float>(w0.z << 16), as_type<float>(w0.z & 0xFFFF0000u),
                     as_type<float>(w0.w << 16), as_type<float>(w0.w & 0xFFFF0000u)), tb);
    a1 += dot(float4(as_type<float>(w1v.x << 16), as_type<float>(w1v.x & 0xFFFF0000u),
                     as_type<float>(w1v.y << 16), as_type<float>(w1v.y & 0xFFFF0000u)), ta)
        + dot(float4(as_type<float>(w1v.z << 16), as_type<float>(w1v.z & 0xFFFF0000u),
                     as_type<float>(w1v.w << 16), as_type<float>(w1v.w & 0xFFFF0000u)), tb);
    a2 += dot(float4(as_type<float>(w2.x << 16), as_type<float>(w2.x & 0xFFFF0000u),
                     as_type<float>(w2.y << 16), as_type<float>(w2.y & 0xFFFF0000u)), ta)
        + dot(float4(as_type<float>(w2.z << 16), as_type<float>(w2.z & 0xFFFF0000u),
                     as_type<float>(w2.w << 16), as_type<float>(w2.w & 0xFFFF0000u)), tb);
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (lane != 0) return;
    device const float *jc = jconst + (p.step - 1) * 768;
    float gate = 1.f / (1.f + exp(-(a0 + jc[j]))), cand = tanh(a1 + jc[256 + j]);
    st_out[j] = cand + gate * (st_in[j] - cand);
    lat[j] = tanh(a2 + jc[512 + j]);
}

// Batched Q4_0 markov_w2 top-4 kernel for B = 1 or 2 tree parents sharing one pass over W2q (28.8 MB).
struct DW2T { ulong b_off; uint nrows; uint dparts; };
template <uint B>
kernel void d_w2_q4_tree(device const w2_q4_row *W2q [[buffer(0)]], device const char *W [[buffer(1)]],
                         device const float *lat [[buffer(2)]], device const float *base [[buffer(3)]],
                         device Top4Part *part [[buffer(4)]], device const DFront *front [[buffer(5)]],
                         constant DW2T &p [[buffer(6)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_v[B][8][4];
    threadgroup uint sg_i[B][8][4];
    threadgroup float sg_s[B][8];
    uint nact = min(B, front->n_active);
    uint ib = lane >> 2, pt = lane & 3;
    float4 la[B], lb[B]; float s_lat[B];
    #pragma unroll
    for (uint b = 0; b < B; b++) {
        device const float4 *lv = (device const float4 *)(lat + b * 256 + ib * 32 + pt * 8);
        la[b] = lv[0]; lb[b] = lv[1];
        s_lat[b] = dot(la[b] + lb[b], float4(1.f));
    }
    device const float *b2 = (device const float *)(W + p.b_off);
    float bv[B][4]; uint bi[B][4]; float sum[B];
    #pragma unroll
    for (uint b = 0; b < B; b++) {
        sum[b] = 0.f;
        #pragma unroll
        for (uint k = 0; k < 4; k++) { bv[b][k] = -INFINITY; bi[b][k] = 0xFFFFFFFFu; }
    }
    uint row0 = tg * 64 + sg * 8;
    for (uint rb = 0; rb < 8; rb += 4) {
        half ds[4]; uint qs[4];
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            uint row = row0 + rb + k;
            if (row < p.nrows) { ds[k] = W2q[row].d[ib]; qs[k] = W2q[row].qs[lane]; }
            else { ds[k] = 0.h; qs[k] = 0x88888888u; }
        }
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            uint row = row0 + rb + k;
            if (row >= p.nrows) break;
            uint q = qs[k];
            float4 wa = float4(q & 0xFu, (q >> 4) & 0xFu, (q >> 8) & 0xFu, (q >> 12) & 0xFu);
            float4 wb = float4((q >> 16) & 0xFu, (q >> 20) & 0xFu, (q >> 24) & 0xFu, q >> 28);
            float d = float(ds[k]);
            float base_b = lane == 0 ? (base[row] + b2[row]) : 0.f;
            #pragma unroll
            for (uint b = 0; b < B; b++) {
                if (b >= nact) break;
                float a = simd_sum(d * (dot(wa, la[b]) + dot(wb, lb[b]) - 8.f * s_lat[b]));
                if (lane == 0) {
                    float v = softcap(base_b + a, 30.f);
                    float mx = bv[b][0];
                    if (v > mx) { sum[b] = sum[b] * exp(mx - v) + 1.f; }
                    else { sum[b] += exp(v - mx); }
                    top4_insert(bv[b], bi[b], v, row);
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint b = 0; b < B; b++) {
            sg_s[b][sg] = sum[b];
            #pragma unroll
            for (uint k = 0; k < 4; k++) { sg_v[b][sg][k] = bv[b][k]; sg_i[b][sg][k] = bi[b][k]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < nact) {
        uint b = lane;
        float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        for (uint s = 0; s < 8; s++)
            for (uint k = 0; k < 4; k++)
                if (sg_i[b][s][k] != 0xFFFFFFFFu) top4_insert(tv, ti, sg_v[b][s][k], sg_i[b][s][k]);
        float S = 0.f, B0 = tv[0];
        for (uint s = 0; s < 8; s++) if (sg_v[b][s][0] > -INFINITY) S += sg_s[b][s] * exp(sg_v[b][s][0] - B0);
        Top4Part out;
        for (uint k = 0; k < 4; k++) { out.v[k] = tv[k]; out.idx[k] = ti[k]; }
        out.sum = S; out.pad[0] = out.pad[1] = out.pad[2] = 0.f;
        part[b * p.dparts + tg] = out;
    }
}
template [[host_name("d_w2_q4_tree1")]] kernel void d_w2_q4_tree<1>(device const w2_q4_row *, device const char *, device const float *, device const float *, device Top4Part *, device const DFront *, constant DW2T &, uint, uint, uint);
template [[host_name("d_w2_q4_tree2")]] kernel void d_w2_q4_tree<2>(device const w2_q4_row *, device const char *, device const float *, device const float *, device Top4Part *, device const DFront *, constant DW2T &, uint, uint, uint);

// Shortlist-restricted Q4_0 markov_w2 top-4 kernel: scans ONLY <= 2048 candidates (32 TGs x 64 cands)
// instead of 200,058 rows (3126 TGs), reading < 0.3 MB instead of 28.8 MB per depth step.
struct DW2TC { uint step_idx; uint dparts; };
template <uint B>
kernel void d_w2_q4_tree_cand(device const w2_q4_row *W2q [[buffer(0)]], device const uint *meta [[buffer(1)]],
                              device const uint *cand_rows [[buffer(2)]], device const float *cand_base [[buffer(3)]],
                              device const float *lat [[buffer(4)]], device Top4Part *part [[buffer(5)]],
                              device const DFront *front [[buffer(6)]], constant DW2TC &p [[buffer(7)]],
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_v[B][8][4];
    threadgroup uint sg_i[B][8][4];
    threadgroup float sg_s[B][8];
    uint nact = min(B, front->n_active);
    uint tot = meta[p.step_idx * 8u + 4u];
    uint c_tg0 = tg * 64u;
    if (c_tg0 >= tot) {
        if (sg == 0 && lane < nact) {
            Top4Part out;
            for (uint k = 0; k < 4; k++) { out.v[k] = -INFINITY; out.idx[k] = 0xFFFFFFFFu; }
            out.sum = 0.f; out.pad[0] = out.pad[1] = out.pad[2] = 0.f;
            part[lane * p.dparts + tg] = out;
        }
        return;
    }
    uint ib = lane >> 2, pt = lane & 3;
    float4 la[B], lb[B]; float s_lat[B];
    #pragma unroll
    for (uint b = 0; b < B; b++) {
        device const float4 *lv = (device const float4 *)(lat + b * 256 + ib * 32 + pt * 8);
        la[b] = lv[0]; lb[b] = lv[1];
        s_lat[b] = dot(la[b] + lb[b], float4(1.f));
    }
    device const uint *crows = cand_rows + ulong(p.step_idx) * 2048u;
    device const float *cbase = cand_base + ulong(p.step_idx) * 2048u;
    float bv[B][4]; uint bi[B][4]; float sum[B];
    #pragma unroll
    for (uint b = 0; b < B; b++) {
        sum[b] = 0.f;
        #pragma unroll
        for (uint k = 0; k < 4; k++) { bv[b][k] = -INFINITY; bi[b][k] = 0xFFFFFFFFu; }
    }
    uint c0 = c_tg0 + sg * 8u;
    for (uint rb = 0; rb < 8; rb += 4) {
        uint rows[4]; half ds[4]; uint qs[4];
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            uint ci = c0 + rb + k;
            if (ci < tot) {
                uint r = crows[ci];
                rows[k] = r;
                ds[k] = W2q[r].d[ib];
                qs[k] = W2q[r].qs[lane];
            } else {
                rows[k] = 0xFFFFFFFFu; ds[k] = 0.h; qs[k] = 0x88888888u;
            }
        }
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            uint ci = c0 + rb + k;
            if (ci >= tot) break;
            uint q = qs[k];
            float4 wa = float4(q & 0xFu, (q >> 4) & 0xFu, (q >> 8) & 0xFu, (q >> 12) & 0xFu);
            float4 wb = float4((q >> 16) & 0xFu, (q >> 20) & 0xFu, (q >> 24) & 0xFu, q >> 28);
            float d = float(ds[k]);
            float cbv = lane == 0 ? cbase[ci] : 0.f;
            #pragma unroll
            for (uint b = 0; b < B; b++) {
                float a = simd_sum(d * (dot(wa, la[b]) + dot(wb, lb[b]) - 8.f * s_lat[b]));
                if (lane == 0 && b < nact) {
                    float v = softcap(cbv + a, 30.f);
                    float mx = bv[b][0];
                    if (v > mx) { sum[b] = (mx > -INFINITY ? sum[b] * exp(mx - v) : 0.f) + 1.f; }
                    else { sum[b] += exp(v - mx); }
                    top4_insert(bv[b], bi[b], v, rows[k]);
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint b = 0; b < B; b++) {
            sg_s[b][sg] = sum[b];
            #pragma unroll
            for (uint k = 0; k < 4; k++) { sg_v[b][sg][k] = bv[b][k]; sg_i[b][sg][k] = bi[b][k]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < nact) {
        uint b = lane;
        float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        for (uint s = 0; s < 8; s++)
            for (uint k = 0; k < 4; k++)
                if (sg_i[b][s][k] != 0xFFFFFFFFu) top4_insert(tv, ti, sg_v[b][s][k], sg_i[b][s][k]);
        float S = 0.f, B0 = tv[0];
        for (uint s = 0; s < 8; s++) if (sg_v[b][s][0] > -INFINITY) S += sg_s[b][s] * exp(sg_v[b][s][0] - B0);
        Top4Part out;
        for (uint k = 0; k < 4; k++) { out.v[k] = tv[k]; out.idx[k] = ti[k]; }
        out.sum = S; out.pad[0] = out.pad[1] = out.pad[2] = 0.f;
        part[b * p.dparts + tg] = out;
    }
}
template [[host_name("d_w2_q4_tree_cand1")]] kernel void d_w2_q4_tree_cand<1>(device const w2_q4_row *, device const uint *, device const uint *, device const float *, device const float *, device Top4Part *, device const DFront *, constant DW2TC &, uint, uint, uint);
template [[host_name("d_w2_q4_tree_cand2")]] kernel void d_w2_q4_tree_cand<2>(device const w2_q4_row *, device const uint *, device const uint *, device const float *, device const float *, device Top4Part *, device const DFront *, constant DW2TC &, uint, uint, uint);

// Fill buffer with -INFINITY (used before shortlist scatter for stochastic DSpark): grid1((n+3)/4), 256 threads.
kernel void d_fill_neginf(device float *dst [[buffer(0)]], constant uint &n [[buffer(1)]],
                          uint gid [[thread_position_in_grid]]) {
    uint i = gid * 4u;
    if (i + 3u < n) {
        ((device float4 *)dst)[gid] = float4(-INFINITY);
    } else {
        for (uint k = 0; k < 4u && i + k < n; k++) dst[i + k] = -INFINITY;
    }
}

// Shortlist-restricted Q4_0 markov_w2 for linear ink_draft / ink_draft_sample: 32 TGs x 256 threads (<=2048 cands).
struct DW2C { uint step_idx; uint write_logits; };
kernel void d_w2_q4_cand(device const w2_q4_row *W2q [[buffer(0)]], device const uint *meta [[buffer(1)]],
                         device const uint *cand_rows [[buffer(2)]], device const float *cand_base [[buffer(3)]],
                         device const float *lat [[buffer(4)]], device float *logits [[buffer(5)]],
                         device float4 *part [[buffer(6)]], constant DW2C &p [[buffer(7)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8], bs[8]; threadgroup uint bi[8];
    uint tot = meta[p.step_idx * 8u + 4u];
    uint c_tg0 = tg * 64u;
    if (c_tg0 >= tot) {
        if (sg == 0 && lane == 0) part[tg] = float4(-INFINITY, as_type<float>(0xFFFFFFFFu), 0.f, 0.f);
        return;
    }
    uint ib = lane >> 2, pt = lane & 3;
    device const float4 *lv = (device const float4 *)(lat + ib * 32 + pt * 8);
    float4 la = lv[0], lb = lv[1];
    float s_lat = dot(la + lb, float4(1.f));
    device const uint *crows = cand_rows + ulong(p.step_idx) * 2048u;
    device const float *cbase = cand_base + ulong(p.step_idx) * 2048u;
    float best = -INFINITY, sum = 0.f; uint bidx = 0xFFFFFFFFu;
    uint c0 = c_tg0 + sg * 8u;
    for (uint rb = 0; rb < 8; rb += 4) {
        uint rows[4]; half ds[4]; uint qs[4];
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            uint ci = c0 + rb + k;
            if (ci < tot) {
                uint r = crows[ci];
                rows[k] = r;
                ds[k] = W2q[r].d[ib];
                qs[k] = W2q[r].qs[lane];
            } else {
                rows[k] = 0xFFFFFFFFu; ds[k] = 0.h; qs[k] = 0x88888888u;
            }
        }
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            uint ci = c0 + rb + k;
            if (ci >= tot) break;
            uint q = qs[k];
            float4 wa = float4(q & 0xFu, (q >> 4) & 0xFu, (q >> 8) & 0xFu, (q >> 12) & 0xFu);
            float4 wb = float4((q >> 16) & 0xFu, (q >> 20) & 0xFu, (q >> 24) & 0xFu, q >> 28);
            float a = simd_sum(float(ds[k]) * (dot(wa, la) + dot(wb, lb) - 8.f * s_lat));
            if (lane == 0) {
                float v = softcap(cbase[ci] + a, 30.f);
                if (p.write_logits) logits[rows[k]] = v;
                if (v > best) { sum = (best > -INFINITY ? sum * exp(best - v) : 0.f) + 1.f; best = v; bidx = rows[k]; }
                else sum += exp(v - best);
            }
        }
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

// Reduce DPARTS Top4Part entries per active branch: grid B TGs x 128 threads.
kernel void d_topk_reduce(device const Top4Part *part [[buffer(0)]], device Top4Out *out [[buffer(1)]],
                          device const DFront *front [[buffer(2)]], constant uint &dparts [[buffer(3)]],
                          uint b [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float tv[128][4];
    threadgroup uint ti[128][4];
    threadgroup float ts[128];
    if (b >= front->n_active) return;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint li[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float ls = 0.f;
    device const Top4Part *pb = part + ulong(b) * dparts;
    for (uint k = t; k < dparts; k += 128) {
        Top4Part pk = pb[k];
        if (pk.v[0] > -INFINITY) {
            float oldm = lv[0];
            if (pk.v[0] > oldm) { ls = (oldm > -INFINITY ? ls * exp(oldm - pk.v[0]) : 0.f) + pk.sum; }
            else { ls += pk.sum * exp(pk.v[0] - oldm); }
            for (uint j = 0; j < 4; j++) if (pk.idx[j] != 0xFFFFFFFFu) top4_insert(lv, li, pk.v[j], pk.idx[j]);
        }
    }
    for (uint j = 0; j < 4; j++) { tv[t][j] = lv[j]; ti[t][j] = li[j]; }
    ts[t] = ls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32) {
        float mv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint mi[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        for (uint s = t; s < 128; s += 32)
            for (uint j = 0; j < 4; j++) if (ti[s][j] != 0xFFFFFFFFu) top4_insert(mv, mi, tv[s][j], ti[s][j]);
        float ms = 0.f;
        for (uint s = t; s < 128; s += 32) if (tv[s][0] > -INFINITY) ms += ts[s] * exp(tv[s][0] - mv[0]);
        for (uint j = 0; j < 4; j++) { tv[t][j] = mv[j]; ti[t][j] = mi[j]; }
        ts[t] = ms;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float fv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint fi[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        for (uint s = 0; s < 32; s++)
            for (uint j = 0; j < 4; j++) if (ti[s][j] != 0xFFFFFFFFu) top4_insert(fv, fi, tv[s][j], ti[s][j]);
        float fs = 0.f;
        for (uint s = 0; s < 32; s++) if (tv[s][0] > -INFINITY) fs += ts[s] * exp(tv[s][0] - fv[0]);
        Top4Out res;
        for (uint j = 0; j < 4; j++) {
            res.tok[j] = int(fi[j]);
            res.prob[j] = (fi[j] != 0xFFFFFFFFu && fs > 0.f) ? exp(fv[j] - fv[0]) / fs : 0.f;
        }
        out[b] = res;
    }
}

// Append top-k children of each active branch to nodes[] and select top B_next frontier nodes by cum_q.
struct DTEXP { uint step; uint out_st_base; uint keep_k; uint b_next; };
kernel void d_tree_expand(device const Top4Out *topk [[buffer(0)]], device DTreeNode *nodes [[buffer(1)]],
                          device DFront *front [[buffer(2)]], constant DTEXP &p [[buffer(3)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    uint nact = front->n_active;
    uint start = front->n_nodes;
    uint cur = start;
    for (uint b = 0; b < nact; b++) {
        uint pidx = front->active_idx[b];
        float pq = nodes[pidx].cum_q;
        Top4Out tk = topk[b];
        for (uint r = 0; r < p.keep_k; r++) {
            if (tk.tok[r] < 0) break;
            DTreeNode nd;
            nd.tok = tk.tok[r]; nd.parent = int(pidx); nd.depth = p.step; nd.rank = r;
            nd.st_slot = p.out_st_base + b; nd.conf = tk.prob[r]; nd.cum_q = pq * tk.prob[r]; nd.pad = 0;
            nodes[cur++] = nd;
        }
    }
    front->n_nodes = cur;
    uint added = cur - start;
    uint next_n = min(p.b_next, added);
    uint kept = 0;
    bool used[16] = {false};
    for (uint k = 0; k < next_n; k++) {
        float best_q = -1.f; uint best_i = 0;
        for (uint i = 0; i < added; i++) {
            if (used[i]) continue;
            float q = nodes[start + i].cum_q;
            if (q > best_q) { best_q = q; best_i = i; }
        }
        if (k > 0 && best_q < 0.08f) break;
        used[best_i] = true;
        front->active_idx[kept++] = start + best_i;
    }
    front->n_active = kept;
}

// ================================================================ Dynamic Q8 t32 LoRA kernels
// Empirically optimal layout on Apple Silicon (M5 Max):
//   A: q8_step4 (4 rank rows x 256 cols, 1088 B, 100% lane-contiguous)
//   B: q8_b32   (32 output rows x 32 rank cols, 1088 B, 100% unit-stride coalesced, 0 simd_sum)
// 3.0x faster than row-major FP16 on dense (0.29 ms/tok for 48 visits, 6 projs, r=32) and 6.8x faster
// on batched-8 MoE (0.50 ms/tok), half the RAM, ~0.64% delta L2 error (<0.05% layer output error).
struct q8_b32 { half d[32]; char4 q[8][32]; };

struct LORA_A_SEG { uint r_off; uint r_pad4; uint in_idx; uint mid_off; ulong a_off; };
struct LORA_A_P { uint nseg; uint cols; uint nst; uint total_r; uint L; uint xts[3]; uint mts; uint pad; LORA_A_SEG seg[8]; };
kernel void lora_a_q8_seg(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                          device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                          device float *mid [[buffer(4)]], constant LORA_A_P &p [[buffer(5)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (tgp.x * 4 + sg) * 4;
    if (r0 >= p.total_r) return;
    uint t0 = tgp.y * 4, cnt = min(4u, p.L - t0);
    uint k = 0;
    while (k + 1 < p.nseg && r0 >= p.seg[k].r_off + p.seg[k].r_pad4) k++;
    LORA_A_SEG s = p.seg[k];
    uint local0 = r0 - s.r_off;
    device const float *xs = s.in_idx == 0 ? x0 : s.in_idx == 1 ? x1 : x2;
    uint xts = p.xts[s.in_idx], bl = lane >> 2;
    device const q8_step4 *tbase = (device const q8_step4 *)(W + s.a_off) + ulong(local0 >> 2) * p.nst;
    float acc[4][4];
    #pragma unroll
    for (uint r = 0; r < 4; r++) {
        #pragma unroll
        for (uint t = 0; t < 4; t++) acc[r][t] = 0.f;
    }
    for (uint st = 0; st < p.nst; st++) {
        device const q8_step4 *tl = tbase + st;
        uint col = st * 256 + lane * 8;
        bool valid = col < p.cols;
        float wd[4]; float4 wa[4], wb[4];
        #pragma unroll
        for (uint r = 0; r < 4; r++) {
            wd[r] = float(tl->d[r][bl]);
            uint2 qq = tl->q[r][lane];
            wa[r] = float4(as_type<char4>(qq.x));
            wb[r] = float4(as_type<char4>(qq.y));
        }
        for (uint t = 0; t < cnt; t++) {
            float4 xa = valid ? *(device const float4 *)(xs + ulong(t0 + t) * xts + col) : float4(0.f);
            float4 xb = valid ? *(device const float4 *)(xs + ulong(t0 + t) * xts + col + 4) : float4(0.f);
            #pragma unroll
            for (uint r = 0; r < 4; r++) acc[r][t] += wd[r] * (dot(wa[r], xa) + dot(wb[r], xb));
        }
    }
    for (uint t = 0; t < cnt; t++) {
        float v0 = simd_sum(acc[0][t]), v1 = simd_sum(acc[1][t]), v2 = simd_sum(acc[2][t]), v3 = simd_sum(acc[3][t]);
        if (lane == 0) {
            device float *dst = mid + ulong(t0 + t) * p.mts + s.mid_off + local0;
            dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
        }
    }
}

struct LORA_B_SEG { uint t32_0; uint n_t32; uint rows; uint r_off; uint r_blks; uint out_off; ulong b_off; };
struct LORA_B_P { uint nseg; uint total_t32; uint L; uint mts; uint yts; float scale; uint add_mode; uint pad; LORA_B_SEG seg[8]; };
kernel void lora_b_q8_seg(device const char *W [[buffer(0)]], device const float *mid [[buffer(1)]],
                          device float *y [[buffer(2)]], constant LORA_B_P &p [[buffer(3)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint gt32 = tgp.x * 4 + sg;
    if (gt32 >= p.total_t32) return;
    uint t0 = tgp.y * 8, cnt = min(8u, p.L - t0);
    uint k = 0;
    while (k + 1 < p.nseg && gt32 >= p.seg[k].t32_0 + p.seg[k].n_t32) k++;
    LORA_B_SEG s = p.seg[k];
    uint lt32 = gt32 - s.t32_0;
    uint row = lt32 * 32 + lane;
    if (row >= s.rows) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    device const q8_b32 *bbase = (device const q8_b32 *)(W + s.b_off) + ulong(lt32) * s.r_blks;
    for (uint rb = 0; rb < s.r_blks; rb++) {
        device const q8_b32 &tl = bbase[rb];
        float d = float(tl.d[lane]) * p.scale;
        float4 w[8];
        #pragma unroll
        for (uint j = 0; j < 8; j++) w[j] = float4(tl.q[j][lane]);
        for (uint t = 0; t < cnt; t++) {
            device const float4 *m4 = (device const float4 *)(mid + ulong(t0 + t) * p.mts + s.r_off + rb * 32);
            float dotv = 0.f;
            #pragma unroll
            for (uint j = 0; j < 8; j++) dotv += dot(w[j], m4[j]);
            acc[t] += d * dotv;
        }
    }
    for (uint t = 0; t < cnt; t++) {
        uint idx = (t0 + t) * p.yts + s.out_off + row;
        if (p.add_mode) y[idx] += acc[t];
        else y[idx] = acc[t];
    }
}

// MoE LoRA (gate/up and down): operates over all 8 routed experts per token in one dispatch.
// For L == 1 (use_ids == 0), computes top8(logits, bias) inline; for L >= 1 (use_ids == 1), reads ids[L][8].
struct LORA_MOE_P {
    uint cols; uint nst; uint r_g; uint r_u; uint r_g_blks; uint r_u_blks;
    uint rows; uint L; uint xts; uint use_ids; float scale; uint pad;
    ulong a_g_stride; ulong a_u_stride; ulong b_g_stride; ulong b_u_stride;
    ulong a_g_off; ulong a_u_off; ulong b_g_off; ulong b_u_off;
    ulong conv_off; float conv_scale; uint pad2;
};

kernel void lora_moe_gu_a_q8(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]],
                             device float *mid [[buffer(2)]], device const float *logits [[buffer(3)]],
                             device const float *bias [[buffer(4)]], device const uint *ids_in [[buffer(5)]],
                             constant LORA_MOE_P &p [[buffer(6)]],
                             uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint tk = tgp.y;
    uint r_tot = p.r_g + p.r_u;
    uint tgs_per_s = (r_tot + 15u) / 16u;
    uint slot = tgp.x / tgs_per_s, lt = tgp.x % tgs_per_s;
    if (slot >= 8u) return;
    threadgroup uint tg_ids[8];
    if (sg == 0) {
        if (p.use_ids) {
            if (lane < 8) tg_ids[lane] = ids_in[tk * 8 + lane];
        } else {
            uint ids[8]; float wts[8];
            top8(logits, bias, lane, ids, wts);
            if (lane < 8) tg_ids[lane] = ids[lane];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = (lt * 4 + sg) * 4;
    if (r0 >= r_tot) return;
    uint eid = tg_ids[slot];
    bool is_u = r0 >= p.r_g;
    uint local0 = is_u ? (r0 - p.r_g) : r0;
    ulong a_off = is_u ? (p.a_u_off + ulong(eid) * p.a_u_stride) : (p.a_g_off + ulong(eid) * p.a_g_stride);
    device const q8_step4 *tbase = (device const q8_step4 *)(W + a_off) + ulong(local0 >> 2) * p.nst;
    device const float *xs = x + ulong(tk) * p.xts;
    uint bl = lane >> 2;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (uint st = 0; st < p.nst; st++) {
        uint col = st * 256 + lane * 8;
        bool valid = col < p.cols;
        float4 xa = valid ? *(device const float4 *)(xs + col) : float4(0.f);
        float4 xb = valid ? *(device const float4 *)(xs + col + 4) : float4(0.f);
        device const q8_step4 *tl = tbase + st;
        uint2 q0 = tl->q[0][lane], q1 = tl->q[1][lane], q2 = tl->q[2][lane], q3 = tl->q[3][lane];
        a0 += float(tl->d[0][bl]) * (dot(float4(as_type<char4>(q0.x)), xa) + dot(float4(as_type<char4>(q0.y)), xb));
        a1 += float(tl->d[1][bl]) * (dot(float4(as_type<char4>(q1.x)), xa) + dot(float4(as_type<char4>(q1.y)), xb));
        a2 += float(tl->d[2][bl]) * (dot(float4(as_type<char4>(q2.x)), xa) + dot(float4(as_type<char4>(q2.y)), xb));
        a3 += float(tl->d[3][bl]) * (dot(float4(as_type<char4>(q3.x)), xa) + dot(float4(as_type<char4>(q3.y)), xb));
    }
    float v0 = simd_sum(a0), v1 = simd_sum(a1), v2 = simd_sum(a2), v3 = simd_sum(a3);
    if (lane == 0) {
        uint base_m = (tk * 8 + slot) * 128 + (is_u ? (64u + local0) : local0);
        mid[base_m] = v0; mid[base_m + 1] = v1; mid[base_m + 2] = v2; mid[base_m + 3] = v3;
    }
}

kernel void lora_moe_gu_b_q8(device const char *W [[buffer(0)]], device const float *mid [[buffer(1)]],
                             device float *lora_gu [[buffer(2)]], device const float *logits [[buffer(3)]],
                             device const float *bias [[buffer(4)]], device const uint *ids_in [[buffer(5)]],
                             constant LORA_MOE_P &p [[buffer(6)]],
                             uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint tk = tgp.y;
    uint n_t32_one = (p.rows + 31u) / 32u;
    uint tgs_per_s = (2u * n_t32_one + 3u) / 4u;
    uint slot = tgp.x / tgs_per_s, lt = tgp.x % tgs_per_s;
    if (slot >= 8u) return;
    threadgroup uint tg_ids[8];
    if (sg == 0) {
        if (p.use_ids) {
            if (lane < 8) tg_ids[lane] = ids_in[tk * 8 + lane];
        } else {
            uint ids[8]; float wts[8];
            top8(logits, bias, lane, ids, wts);
            if (lane < 8) tg_ids[lane] = ids[lane];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gt32 = lt * 4 + sg;
    if (gt32 >= 2u * n_t32_one) return;
    bool is_u = gt32 >= n_t32_one;
    uint lt32 = is_u ? (gt32 - n_t32_one) : gt32;
    uint row = lt32 * 32 + lane;
    if (row >= p.rows) return;
    uint r_blks = is_u ? p.r_u_blks : p.r_g_blks;
    uint asgn = tk * 8 + slot;
    uint out_idx = (asgn * 2u + (is_u ? 1u : 0u)) * p.rows + row;
    if (r_blks == 0u) { lora_gu[out_idx] = 0.f; return; }
    uint eid = tg_ids[slot];
    ulong b_off = is_u ? (p.b_u_off + ulong(eid) * p.b_u_stride) : (p.b_g_off + ulong(eid) * p.b_g_stride);
    device const q8_b32 *bbase = (device const q8_b32 *)(W + b_off) + ulong(lt32) * r_blks;
    float acc = 0.f;
    for (uint rb = 0; rb < r_blks; rb++) {
        device const q8_b32 &tl = bbase[rb];
        device const float4 *m4 = (device const float4 *)(mid + ulong(asgn) * 128 + (is_u ? 64u : 0u) + rb * 32);
        float dotv = 0.f;
        #pragma unroll
        for (uint j = 0; j < 8; j++) dotv += dot(float4(tl.q[j][lane]), m4[j]);
        acc += float(tl.d[lane]) * p.scale * dotv;
    }
    lora_gu[out_idx] = acc;
}

kernel void lora_moe_dn_a_q8(device const char *W [[buffer(0)]], device const float *act [[buffer(1)]],
                             device float *mid [[buffer(2)]], device const float *logits [[buffer(3)]],
                             device const float *bias [[buffer(4)]], device const uint *ids_in [[buffer(5)]],
                             constant LORA_MOE_P &p [[buffer(6)]],
                             uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint tk = tgp.y;
    uint tgs_per_s = (p.r_g + 15u) / 16u;
    uint slot = tgp.x / tgs_per_s, lt = tgp.x % tgs_per_s;
    if (slot >= 8u) return;
    threadgroup uint tg_ids[8];
    if (sg == 0) {
        if (p.use_ids) {
            if (lane < 8) tg_ids[lane] = ids_in[tk * 8 + lane];
        } else {
            uint ids[8]; float wts[8];
            top8(logits, bias, lane, ids, wts);
            if (lane < 8) tg_ids[lane] = ids[lane];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = (lt * 4 + sg) * 4;
    if (r0 >= p.r_g) return;
    uint eid = tg_ids[slot];
    device const q8_step4 *tbase = (device const q8_step4 *)(W + p.a_g_off + ulong(eid) * p.a_g_stride) + ulong(r0 >> 2) * p.nst;
    uint asgn = tk * 8 + slot;
    device const float *xs = act + ulong(asgn) * p.cols;
    uint bl = lane >> 2;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (uint st = 0; st < p.nst; st++) {
        uint col = st * 256 + lane * 8;
        bool valid = col < p.cols;
        float4 xa = valid ? *(device const float4 *)(xs + col) : float4(0.f);
        float4 xb = valid ? *(device const float4 *)(xs + col + 4) : float4(0.f);
        device const q8_step4 *tl = tbase + st;
        uint2 q0 = tl->q[0][lane], q1 = tl->q[1][lane], q2 = tl->q[2][lane], q3 = tl->q[3][lane];
        a0 += float(tl->d[0][bl]) * (dot(float4(as_type<char4>(q0.x)), xa) + dot(float4(as_type<char4>(q0.y)), xb));
        a1 += float(tl->d[1][bl]) * (dot(float4(as_type<char4>(q1.x)), xa) + dot(float4(as_type<char4>(q1.y)), xb));
        a2 += float(tl->d[2][bl]) * (dot(float4(as_type<char4>(q2.x)), xa) + dot(float4(as_type<char4>(q2.y)), xb));
        a3 += float(tl->d[3][bl]) * (dot(float4(as_type<char4>(q3.x)), xa) + dot(float4(as_type<char4>(q3.y)), xb));
    }
    float v0 = simd_sum(a0), v1 = simd_sum(a1), v2 = simd_sum(a2), v3 = simd_sum(a3);
    if (lane == 0) {
        device float *o = mid + ulong(asgn) * 64 + r0;
        o[0] = v0; o[1] = v1; o[2] = v2; o[3] = v3;
    }
}

// Batched/prefill MoE down LoRA B: adds B_dn[eid] * mid[asgn] directly onto raw pre-conv z[asgn * H + row].
kernel void lora_moe_dn_b_q8(device const char *W [[buffer(0)]], device const float *mid [[buffer(1)]],
                             device float *z [[buffer(2)]], device const uint *ids_in [[buffer(3)]],
                             constant LORA_MOE_P &p [[buffer(4)]],
                             uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint tk = tgp.y;
    uint n_t32 = (p.rows + 31u) / 32u;
    uint tgs_per_s = (n_t32 + 3u) / 4u;
    uint slot = tgp.x / tgs_per_s, lt = tgp.x % tgs_per_s;
    if (slot >= 8u) return;
    uint lt32 = lt * 4 + sg;
    uint row = lt32 * 32 + lane;
    if (row >= p.rows) return;
    uint asgn = tk * 8 + slot;
    uint eid = ids_in[asgn];
    device const q8_b32 *bbase = (device const q8_b32 *)(W + p.b_g_off + ulong(eid) * p.b_g_stride) + ulong(lt32) * p.r_g_blks;
    float acc = 0.f;
    for (uint rb = 0; rb < p.r_g_blks; rb++) {
        device const q8_b32 &tl = bbase[rb];
        device const float4 *m4 = (device const float4 *)(mid + ulong(asgn) * 64 + rb * 32);
        float dotv = 0.f;
        #pragma unroll
        for (uint j = 0; j < 8; j++) dotv += dot(float4(tl.q[j][lane]), m4[j]);
        acc += float(tl.d[lane]) * p.scale * dotv;
    }
    z[ulong(asgn) * p.rows + row] += acc;
}

// Single-token decode MoE down LoRA B: weighted sum across 8 slots + linear ffn_post_conv fixup.
kernel void lora_moe_dn_b_dec_q8(device const char *W [[buffer(0)]], device const float *mid [[buffer(1)]],
                                 device float *hout [[buffer(2)]], device float *state [[buffer(3)]],
                                 device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]],
                                 device const char *Wall [[buffer(6)]], constant LORA_MOE_P &p [[buffer(7)]],
                                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_ids[8];
    threadgroup float tg_wts[8];
    if (sg == 0) {
        uint ids[8]; float wts[8];
        top8(logits, bias, lane, ids, wts);
        if (lane < 8) { tg_ids[lane] = ids[lane]; tg_wts[lane] = wts[lane]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lt32 = tg * 4 + sg;
    uint row = lt32 * 32 + lane;
    if (row >= p.rows) return;
    float delta = 0.f;
    for (uint s = 0; s < 8; s++) {
        uint eid = tg_ids[s];
        device const q8_b32 *bbase = (device const q8_b32 *)(W + p.b_g_off + ulong(eid) * p.b_g_stride) + ulong(lt32) * p.r_g_blks;
        float acc = 0.f;
        for (uint rb = 0; rb < p.r_g_blks; rb++) {
            device const q8_b32 &tl = bbase[rb];
            device const float4 *m4 = (device const float4 *)(mid + ulong(s) * 64 + rb * 32);
            float dotv = 0.f;
            #pragma unroll
            for (uint j = 0; j < 8; j++) dotv += dot(float4(tl.q[j][lane]), m4[j]);
            acc += float(tl.d[lane]) * p.scale * dotv;
        }
        delta += tg_wts[s] * acc;
    }
    device const float *cw = (device const float *)(Wall + p.conv_off) + row * 4;
    state[2 * H + row] += delta;
    hout[row] += (cw[3] + 1.f) * delta * p.conv_scale;
}

// ================================================================ GPU Stochastic Sampling & Ratio Verify
// Stateless Philox-4x32-10 PRNG + Gumbel/Exponential race + sort-free 256-bin histogram top-p/top-k/min-p
// + exact Leviathan-Chen min(1, p/q) acceptance & max(p - q, 0) residual resampling on GPU.

struct SampLaw {
    float mx;          // max logit over [0..nrows)
    float logZ;        // log(sum_{v in S} exp((logit[v] - mx) * inv_t))
    float d_cut;       // max allowed scaled distance d = (mx - logit) * inv_t
    uint  tie_id;      // at d == d_cut, token v is kept iff v <= tie_id
    float inv_t;       // 1.0f / temperature
    uint  b_cut;       // histogram boundary bin (or 0xFFFFFFFEu if already sampled in gather_cut)
    uint  cnt_below;   // count in bins < b_cut (Case B only)
    float mass_below;  // sum exp(-d) in bins < b_cut (Case B only)
};

struct SampP {
    uint  nrows;       // VOCAB_REAL (200058)
    uint  row_stride;  // INK_VOCAB or VOCAB_REAL
    uint  L;           // number of rows in batch
    uint  top_k;       // 0 = disabled
    float inv_t;       // 1.0f / temperature
    float top_p;       // >= 1.0 = disabled
    float min_p_cut;   // min_p > 0 ? -log(min_p) : 1e30f
    uint  do_sample;   // 1 = write sampled token to out_tok[row + out_off]
    uint  seed_lo;
    uint  seed_hi;
    uint  pos_base;
    uint  purpose;
    uint  out_off;     // offset into out_tok
    uint  law_off;     // offset into laws[]
    uint  ratio_mode;  // for decide/residual: 1 = min(1,p/q), 0 = point-mass p(x)
    uint  nd;          // number of draft tokens (L - 1)
};

inline uint4 philox4x32_10(uint4 ctr, uint2 key) {
    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; r++) {
        uint hi0 = mulhi(M0, ctr.x), lo0 = M0 * ctr.x;
        uint hi1 = mulhi(M1, ctr.z), lo1 = M1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0; key.y += W1;
    }
    return ctr;
}

inline float philox_u01(uint r) {
    return (float(r) + 0.5f) * (1.0f / 4294967296.0f);
}

inline float philox_log_exp1(uint r) {
    float E;
    if (r < 0x80000000u) {
        float u = (float(r) + 0.5f) * (1.0f / 4294967296.0f);
        E = -log(u);
    } else {
        float uc = (float(~r) + 0.5f) * (1.0f / 4294967296.0f);
        if (uc < 1e-3f) E = uc * (1.0f + uc * (0.5f + uc * (0.33333334f + uc * 0.25f)));
        else E = -log(1.0f - uc);
    }
    return log(E);
}

// 1. Per-row max logit: grid (64, L), 256 threads -> part[row * 64 + tg].x
kernel void samp_max_part(device const float *logits [[buffer(0)]], device float4 *part [[buffer(1)]],
                          constant SampP &p [[buffer(2)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8];
    uint tg = tgp.x, row = tgp.y;
    device const float *lg = logits + ulong(row) * p.row_stride;
    float mx = -INFINITY;
    uint n4 = p.nrows >> 2;
    device const float4 *lg4 = (device const float4 *)lg;
    for (uint i = tg * 256 + tid; i < n4; i += 64 * 256) {
        float4 v = lg4[i];
        mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
    }
    if (tg == 0 && tid < (p.nrows & 3u)) {
        mx = max(mx, lg[(n4 << 2) + tid]);
    }
    mx = simd_max(mx);
    if (lane == 0) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = sm[0];
        for (uint k = 1; k < 8; k++) m = max(m, sm[k]);
        part[row * 64 + tg] = float4(m, 0.f, 0.f, 0.f);
    }
}

// Reduce 64 max partials -> laws[law_off + row]: grid (1, L), 64 threads.
kernel void samp_max_reduce(device const float4 *part [[buffer(0)]], device SampLaw *laws [[buffer(1)]],
                            constant SampP &p [[buffer(2)]],
                            uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[2];
    uint row = tgp.y;
    float m = simd_max(part[row * 64 + tid].x);
    if (lane == 0) sm[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        SampLaw L;
        L.mx = max(sm[0], sm[1]);
        L.logZ = 0.f;
        L.d_cut = p.min_p_cut;
        L.tie_id = 0xFFFFFFFFu;
        L.inv_t = p.inv_t;
        L.b_cut = 0u;
        L.cnt_below = 0u;
        L.mass_below = 0.f;
        laws[p.law_off + row] = L;
    }
}

// 2. Histogram for top-p / top-k: 256 bins of 1/16 nat over [0, 15.9375), bin 255 = overflow.
// Grid (64, L), 256 threads -> hist_cnt[row*64*256 + tg*256 + b], hist_mass[...]
kernel void samp_hist_part(device const float *logits [[buffer(0)]], device const SampLaw *laws [[buffer(1)]],
                           device uint *hist_cnt [[buffer(2)]], device float *hist_mass [[buffer(3)]],
                           constant SampP &p [[buffer(4)]],
                           uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_mass[256];
    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_mass[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tg = tgp.x, row = tgp.y;
    SampLaw lw = laws[p.law_off + row];
    device const float *lg = logits + ulong(row) * p.row_stride;
    float cut = min(p.min_p_cut, 24.f);
    for (uint i = tg * 256 + tid; i < p.nrows; i += 64 * 256) {
        float v = lg[i];
        if (!isfinite(v)) continue;
        float d = (lw.mx - v) * lw.inv_t;
        if (d > cut) continue;
        uint b = d < 15.9375f ? uint(d * 16.f) : 255u;
        if (b > 255u) b = 255u;
        float w = exp(-d);
        uint wf = uint(w * 524288.f + 0.5f);
        atomic_fetch_add_explicit(&tg_cnt[b], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_mass[b], wf, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong dst = (ulong(row) * 64 + tg) * 256 + tid;
    hist_cnt[dst] = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
    hist_mass[dst] = float(atomic_load_explicit(&tg_mass[tid], memory_order_relaxed)) * (1.0f / 524288.f);
}

// Reduce 64 histogram partials across 256 bins -> determine b_cut and Case A (gather 0..b_cut) vs Case B (gather b_cut only).
// Grid (1, L), 256 threads. Writes cand_cnt[row] = 0 and sets laws[law_off + row].{b_cut, cnt_below, mass_below, logZ}.
// Uses bit 31 of b_cut to flag Case B (boundary-only gather); bits 0..7 hold bin index.
kernel void samp_hist_cut(device const uint *hist_cnt [[buffer(0)]], device const float *hist_mass [[buffer(1)]],
                          device SampLaw *laws [[buffer(2)]], device uint *cand_cnt [[buffer(3)]],
                          constant SampP &p [[buffer(4)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_c[8];
    threadgroup float sg_m[8];
    threadgroup uint pref_c[256];
    threadgroup float pref_m[256];
    uint row = tgp.y;
    uint c = 0u;
    float m = 0.f;
    ulong base = ulong(row) * 64 * 256 + tid;
    for (uint g = 0; g < 64; g++) {
        c += hist_cnt[base + ulong(g) * 256];
        m += hist_mass[base + ulong(g) * 256];
    }
    uint pc = simd_prefix_inclusive_sum(c);
    float pm = simd_prefix_inclusive_sum(m);
    if (lane == 31) { sg_c[sg] = pc; sg_m[sg] = pm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint sc = lane < 8 ? sg_c[lane] : 0u;
        float sm = lane < 8 ? sg_m[lane] : 0.f;
        sc = simd_prefix_exclusive_sum(sc);
        sm = simd_prefix_exclusive_sum(sm);
        if (lane < 8) { sg_c[lane] = sc; sg_m[lane] = sm; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pref_c[tid] = pc + sg_c[sg];
    pref_m[tid] = pm + sg_m[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        cand_cnt[row] = 0u;
        float tot_m = max(pref_m[255], 1e-30f);
        uint bk = 255u, bp = 255u;
        if (p.top_k > 0u) {
            for (uint b = 0; b < 256; b++) { if (pref_c[b] >= p.top_k) { bk = b; break; } }
        }
        if (p.top_p < 1.f) {
            float target_m = p.top_p * tot_m;
            for (uint b = 0; b < 256; b++) { if (pref_m[b] >= target_m) { bp = b; break; } }
        }
        // With both set, top_p applies to the mass of the top k, so gather all of those if they fit.
        uint bc = p.top_k > 0u && pref_c[bk] <= 2048u ? bk : min(bk, bp);
        uint tot_in_bc = pref_c[bc];
        SampLaw lw = laws[p.law_off + row];
        if (tot_in_bc <= 2048u) {
            // Case A: gather ALL tokens in bins 0..bc -> exact bitonic sort handles top_k + top_p exactly
            lw.b_cut = bc;
            lw.cnt_below = 0u;
            lw.mass_below = 0.f;
            lw.logZ = log(tot_m);
        } else {
            // Case B: gather ONLY boundary bin bc (bit 31 = 1)
            lw.b_cut = bc | 0x80000000u;
            lw.cnt_below = bc > 0u ? pref_c[bc - 1] : 0u;
            lw.mass_below = bc > 0u ? pref_m[bc - 1] : 0.f;
            lw.logZ = log(tot_m); // temporarily store full mass_pref[255] for top_p target
        }
        laws[p.law_off + row] = lw;
    }
}

// Gather candidate tokens from bins 0..bc (Case A) or bin bc only (Case B): grid (64, L), 256 threads.
kernel void samp_gather_part(device const float *logits [[buffer(0)]], device const SampLaw *laws [[buffer(1)]],
                             device atomic_uint *cand_cnt [[buffer(2)]], device float *cand_d [[buffer(3)]],
                             device uint *cand_id [[buffer(4)]], constant SampP &p [[buffer(5)]],
                             uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint tg = tgp.x, row = tgp.y;
    SampLaw lw = laws[p.law_off + row];
    bool case_b = (lw.b_cut & 0x80000000u) != 0u;
    uint bc = lw.b_cut & 0xFFu;
    device const float *lg = logits + ulong(row) * p.row_stride;
    float cut = min(p.min_p_cut, 24.f);
    ulong base = ulong(row) * 2048u;
    for (uint i = tg * 256 + tid; i < p.nrows; i += 64 * 256) {
        float v = lg[i];
        if (!isfinite(v)) continue;
        float d = (lw.mx - v) * lw.inv_t;
        if (d > cut) continue;
        uint b = d < 15.9375f ? uint(d * 16.f) : 255u;
        if (b > 255u) b = 255u;
        bool take = case_b ? (b == bc) : (b <= bc);
        if (!take) continue;
        uint idx = atomic_fetch_add_explicit(&cand_cnt[row], 1u, memory_order_relaxed);
        if (idx < 2048u) {
            cand_d[base + idx] = d;
            cand_id[base + idx] = i;
        }
    }
}

// Bitonic sort <= 2048 gathered candidates, compute exact (d_cut, tie_id, logZ), and for Case A sample in TG!
// Grid (1, L), 1024 threads.
kernel void samp_gather_cut(device SampLaw *laws [[buffer(0)]], device const uint *cand_cnt [[buffer(1)]],
                            device const float *cand_d [[buffer(2)]], device const uint *cand_id [[buffer(3)]],
                            device int *out_tok [[buffer(4)]], constant SampP &p [[buffer(5)]],
                            uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float td[2048];
    threadgroup uint ti[2048];
    threadgroup uint tg_keep;
    threadgroup float tg_best_sc[32];
    threadgroup uint tg_best_id[32];

    uint row = tgp.y;
    SampLaw lw = laws[p.law_off + row];
    bool case_b = (lw.b_cut & 0x80000000u) != 0u;
    uint bc = lw.b_cut & 0xFFu;
    uint raw_n = cand_cnt[row];
    if (raw_n == 0u || raw_n > 2048u) {
        if (tid == 0) {
            lw.d_cut = min(p.min_p_cut, bc < 255u ? float(bc + 1u) * (1.0f / 16.f) : 24.f);
            lw.tie_id = 0xFFFFFFFFu;
            lw.b_cut = bc; // let samp_z_race_part recompute exact logZ + sample
            laws[p.law_off + row] = lw;
        }
        return;
    }

    uint M = 1u;
    while (M < raw_n) M <<= 1;
    ulong base = ulong(row) * 2048u;
    for (uint i = tid; i < M; i += 1024u) {
        if (i < raw_n) { td[i] = cand_d[base + i]; ti[i] = cand_id[base + i]; }
        else           { td[i] = INFINITY;          ti[i] = 0xFFFFFFFFu; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel bitonic sort of M <= 2048 items with 1024 threads
    for (uint k = 2u; k <= M; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (tid < (M >> 1)) {
                uint i0 = ((tid & ~(j - 1u)) << 1) | (tid & (j - 1u));
                uint i1 = i0 + j;
                bool asc = (i0 & k) == 0u;
                float d0 = td[i0], d1 = td[i1];
                uint id0 = ti[i0], id1 = ti[i1];
                bool gt = (d0 > d1) || (d0 == d1 && id0 > id1);
                if (gt == asc) {
                    td[i0] = d1; ti[i0] = id1;
                    td[i1] = d0; ti[i1] = id0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0) {
        uint keep = raw_n;
        float logZ = 0.f;
        if (!case_b) {
            // Case A: all tokens in bins 0..bc are sorted here
            uint lim = (p.top_k > 0u && p.top_k < raw_n) ? p.top_k : raw_n;
            float tot = 0.f, comp = 0.f;
            for (uint i = 0; i < lim; i++) {
                float w = exp(-td[i]);
                float y = w - comp; float t = tot + y; comp = (t - tot) - y; tot = t;
            }
            if (p.top_p < 1.f && lim > 1u) {
                // Top-p is a share of everything top-k leaves. Without top-k that includes the bins not gathered here.
                float target = p.top_p * (p.top_k > 0u ? tot : exp(lw.logZ));
                float acc = 0.f, acomp = 0.f;
                keep = lim;
                for (uint i = 0; i < lim; i++) {
                    float w = exp(-td[i]);
                    float y = w - acomp; float t = acc + y; acomp = (t - acc) - y; acc = t;
                    if (acc >= target) { keep = i + 1u; break; }
                }
                logZ = log(max(acc, 1e-30f));
            } else {
                keep = lim;
                logZ = log(max(tot, 1e-30f));
            }
            lw.d_cut = td[keep - 1u];
            lw.tie_id = ti[keep - 1u];
            lw.logZ = logZ;
            lw.b_cut = p.do_sample ? 0xFFFFFFFEu : 0xFFFFFFFDu; // exact logZ already computed!
            laws[p.law_off + row] = lw;
            tg_keep = keep;
        } else {
            // Case B: only boundary bin bc is sorted here
            float tot_m = exp(lw.logZ);
            float target = p.top_p < 1.f ? p.top_p * tot_m : INFINITY;
            float acc = lw.mass_below, acomp = 0.f;
            keep = raw_n;
            for (uint i = 0; i < raw_n; i++) {
                float w = exp(-td[i]);
                float y = w - acomp; float t = acc + y; acomp = (t - acc) - y; acc = t;
                uint cnt = lw.cnt_below + i + 1u;
                if ((p.top_k > 0u && cnt >= p.top_k) || (p.top_p < 1.f && acc >= target)) {
                    keep = i + 1u;
                    break;
                }
            }
            lw.d_cut = td[keep - 1u];
            lw.tie_id = ti[keep - 1u];
            lw.logZ = log(max(acc, 1e-30f));
            lw.b_cut = bc; // let samp_z_race_part recompute exact logZ + sample over bins 0..bc
            laws[p.law_off + row] = lw;
            tg_keep = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // For Case A with do_sample == 1: run Philox Gumbel race right here in TG memory!
    if (!case_b && p.do_sample) {
        uint keep = tg_keep;
        uint2 key = uint2(p.seed_lo, p.seed_hi);
        float best_sc = -INFINITY;
        uint best_id = ti[0];
        for (uint i = tid; i < keep; i += 1024u) {
            uint id = ti[i];
            uint4 r = philox4x32_10(uint4(p.pos_base + row, p.purpose, id, 0u), key);
            float sc = -td[i] - philox_log_exp1(r.x);
            if (sc > best_sc || (sc == best_sc && id < best_id)) { best_sc = sc; best_id = id; }
        }
        float ms = simd_max(best_sc);
        uint mi = simd_min(best_sc == ms ? best_id : 0xFFFFFFFFu);
        if (lane == 0) { tg_best_sc[sg] = ms; tg_best_id[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float bs = tg_best_sc[0]; uint bi = tg_best_id[0];
            for (uint k = 1; k < 32; k++)
                if (tg_best_sc[k] > bs || (tg_best_sc[k] == bs && tg_best_id[k] < bi)) { bs = tg_best_sc[k]; bi = tg_best_id[k]; }
            out_tok[p.out_off + row] = int(bi);
        }
    }
}

// 3. Exact Z + optional Philox Gumbel race over [0..nrows): skips rows already finished by Case A.
// Grid (64, L), 256 threads -> part[row * 64 + tg] = float4(sum_exp, best_sc, as_type<float>(best_id), 0)
kernel void samp_z_race_part(device const float *logits [[buffer(0)]], device const SampLaw *laws [[buffer(1)]],
                             device float4 *part [[buffer(2)]], constant SampP &p [[buffer(3)]],
                             uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint tg = tgp.x, row = tgp.y;
    SampLaw lw = laws[p.law_off + row];
    if (lw.b_cut >= 0xFFFFFFFDu) return; // already finalized in Case A

    threadgroup float sm_z[8], sm_sc[8];
    threadgroup uint sm_id[8];
    device const float *lg = logits + ulong(row) * p.row_stride;
    uint2 key = uint2(p.seed_lo, p.seed_hi);
    float sum = 0.f, best_sc = -INFINITY;
    uint best_id = 0xFFFFFFFFu;
    for (uint i = tg * 256 + tid; i < p.nrows; i += 64 * 256) {
        float v = lg[i];
        if (!isfinite(v)) continue;
        float d = (lw.mx - v) * lw.inv_t;
        if (d > lw.d_cut || (d == lw.d_cut && i > lw.tie_id)) continue;
        sum += exp(-d);
        if (p.do_sample) {
            uint4 r = philox4x32_10(uint4(p.pos_base + row, p.purpose, i, 0u), key);
            float sc = -d - philox_log_exp1(r.x);
            if (sc > best_sc || (sc == best_sc && i < best_id)) { best_sc = sc; best_id = i; }
        }
    }
    float sz = simd_sum(sum);
    float ms = simd_max(best_sc);
    uint mi = simd_min(best_sc == ms ? best_id : 0xFFFFFFFFu);
    if (lane == 0) { sm_z[sg] = sz; sm_sc[sg] = ms; sm_id[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float Z = 0.f, bs = -INFINITY; uint bi = 0xFFFFFFFFu;
        for (uint k = 0; k < 8; k++) {
            Z += sm_z[k];
            if (sm_sc[k] > bs || (sm_sc[k] == bs && sm_id[k] < bi)) { bs = sm_sc[k]; bi = sm_id[k]; }
        }
        part[row * 64 + tg] = float4(Z, bs, as_type<float>(bi), 0.f);
    }
}

// Reduce 64 Z+race partials -> update laws[law_off + row].logZ and optionally write out_tok[out_off + row].
// Grid (1, L), 64 threads.
kernel void samp_z_race_reduce(device const float4 *part [[buffer(0)]], device SampLaw *laws [[buffer(1)]],
                               device int *out_tok [[buffer(2)]], constant SampP &p [[buffer(3)]],
                               uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = tgp.y;
    SampLaw lw = laws[p.law_off + row];
    if (lw.b_cut >= 0xFFFFFFFDu) return;

    threadgroup float sm_z[2], sm_sc[2];
    threadgroup uint sm_id[2];
    float4 v = part[row * 64 + tid];
    float z = simd_sum(v.x);
    float ms = simd_max(v.y);
    uint mi = simd_min(v.y == ms ? as_type<uint>(v.z) : 0xFFFFFFFFu);
    if (lane == 0) { sm_z[sg] = z; sm_sc[sg] = ms; sm_id[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float Z = max(sm_z[0] + sm_z[1], 1e-30f);
        laws[p.law_off + row].logZ = log(Z);
        if (p.do_sample) {
            uint bi = (sm_sc[0] > sm_sc[1] || (sm_sc[0] == sm_sc[1] && sm_id[0] <= sm_id[1])) ? sm_id[0] : sm_id[1];
            out_tok[p.out_off + row] = int(bi);
        }
    }
}

// 4. Speculative acceptance walk (1 TG, 32 threads): decides first_reject in [0..nd] -> out_res[0].
kernel void samp_decide_accept(device const float *t_logits [[buffer(0)]], device const SampLaw *t_laws [[buffer(1)]],
                               device const float *d_logits [[buffer(2)]], device const SampLaw *d_laws [[buffer(3)]],
                               device const int *batch_toks [[buffer(4)]], device int *out_res [[buffer(5)]],
                               constant SampP &p [[buffer(6)]], uint tid [[thread_position_in_threadgroup]]) {
    if (tid != 0u) return;
    uint2 key = uint2(p.seed_lo, p.seed_hi);
    uint acc = 0u;
    for (uint k = 0; k < p.nd; k++) {
        uint tok = uint(batch_toks[k + 1u]);
        SampLaw tl = t_laws[k];
        float tv = t_logits[ulong(k) * p.row_stride + tok];
        float dp = isfinite(tv) ? (tl.mx - tv) * tl.inv_t : INFINITY;
        bool in_p = (dp < tl.d_cut) || (dp == tl.d_cut && tok <= tl.tie_id);
        float lp = in_p ? (-dp - tl.logZ) : -INFINITY;
        float ratio = 0.f;
        if (in_p) {
            if (p.ratio_mode) {
                SampLaw dl = d_laws[k];
                float dv = d_logits[ulong(k) * p.nrows + tok];
                float dq = isfinite(dv) ? (dl.mx - dv) * dl.inv_t : INFINITY;
                bool in_q = (dq < dl.d_cut) || (dq == dl.d_cut && tok <= dl.tie_id);
                float lq = in_q ? (-dq - dl.logZ) : -INFINITY;
                ratio = in_q ? exp(min(0.f, lp - lq)) : 1.f;
            } else {
                ratio = exp(lp);
            }
        }
        uint4 r = philox4x32_10(uint4(p.pos_base + k, p.purpose + 1u, 0u, 0u), key);
        float u = philox_u01(r.x);
        if (u < ratio) acc++;
        else break;
    }
    out_res[0] = int(acc);
}

// 5. Residual / bonus Gumbel race on ONLY row k = out_res[0]: grid (64), 256 threads.
// Writes part[tg] = float4(best_rem_sc, as_type<float>(best_rem_id), best_plain_sc, as_type<float>(best_plain_id)).
kernel void samp_residual_part(device const float *t_logits [[buffer(0)]], device const SampLaw *t_laws [[buffer(1)]],
                               device const float *d_logits [[buffer(2)]], device const SampLaw *d_laws [[buffer(3)]],
                               device const int *batch_toks [[buffer(4)]], device const int *out_res [[buffer(5)]],
                               device float4 *part [[buffer(6)]], constant SampP &p [[buffer(7)]],
                               uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_rs[8], sm_ps[8];
    threadgroup uint sm_ri[8], sm_pi[8];
    uint k = uint(out_res[0]);
    bool is_bonus = (k >= p.nd);
    uint rej_tok = is_bonus ? 0xFFFFFFFFu : uint(batch_toks[k + 1u]);
    SampLaw tl = t_laws[k];
    SampLaw dl = (p.ratio_mode && !is_bonus) ? d_laws[k] : tl;
    device const float *tlg = t_logits + ulong(k) * p.row_stride;
    device const float *dlg = (p.ratio_mode && !is_bonus) ? (d_logits + ulong(k) * p.nrows) : tlg;
    uint2 key = uint2(p.seed_lo, p.seed_hi);

    float brs = -INFINITY, bps = -INFINITY;
    uint bri = 0xFFFFFFFFu, bpi = 0xFFFFFFFFu;
    for (uint i = tg * 256 + tid; i < p.nrows; i += 64 * 256) {
        float tv = tlg[i];
        if (!isfinite(tv)) continue;
        float dp = (tl.mx - tv) * tl.inv_t;
        if (dp > tl.d_cut || (dp == tl.d_cut && i > tl.tie_id)) continue;
        float lp = -dp - tl.logZ;
        uint4 r = philox4x32_10(uint4(p.pos_base + k, p.purpose + 2u, i, 0u), key);
        float g = philox_log_exp1(r.x);
        float psc = lp - g;
        if (psc > bps || (psc == bps && i < bpi)) { bps = psc; bpi = i; }

        if (is_bonus) {
            if (psc > brs || (psc == brs && i < bri)) { brs = psc; bri = i; }
        } else if (p.ratio_mode) {
            float dv = dlg[i];
            float dq = isfinite(dv) ? (dl.mx - dv) * dl.inv_t : INFINITY;
            bool in_q = (dq < dl.d_cut) || (dq == dl.d_cut && i <= dl.tie_id);
            float lq = in_q ? (-dq - dl.logZ) : -INFINITY;
            if (lp > lq) {
                float delta = lq - lp; // < 0
                float log_rem;
                if (delta < -15.f) log_rem = lp;
                else if (delta > -1e-3f) {
                    float m1 = -delta * (1.f + delta * (0.5f + delta * 0.16666667f));
                    log_rem = lp + log(max(m1, 1e-30f));
                } else {
                    log_rem = lp + log(max(1.f - exp(delta), 1e-30f));
                }
                float rsc = log_rem - g;
                if (rsc > brs || (rsc == brs && i < bri)) { brs = rsc; bri = i; }
            }
        } else {
            if (i != rej_tok) {
                if (psc > brs || (psc == brs && i < bri)) { brs = psc; bri = i; }
            }
        }
    }
    float mrs = simd_max(brs); uint mri = simd_min(brs == mrs ? bri : 0xFFFFFFFFu);
    float mps = simd_max(bps); uint mpi = simd_min(bps == mps ? bpi : 0xFFFFFFFFu);
    if (lane == 0) { sm_rs[sg] = mrs; sm_ri[sg] = mri; sm_ps[sg] = mps; sm_pi[sg] = mpi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float rs = -INFINITY, ps = -INFINITY; uint ri = 0xFFFFFFFFu, pi = 0xFFFFFFFFu;
        for (uint j = 0; j < 8; j++) {
            if (sm_rs[j] > rs || (sm_rs[j] == rs && sm_ri[j] < ri)) { rs = sm_rs[j]; ri = sm_ri[j]; }
            if (sm_ps[j] > ps || (sm_ps[j] == ps && sm_pi[j] < pi)) { ps = sm_ps[j]; pi = sm_pi[j]; }
        }
        part[tg] = float4(rs, as_type<float>(ri), ps, as_type<float>(pi));
    }
}

// Reduce 64 residual partials -> out_res[1] (next/corrected token): grid (1), 64 threads.
kernel void samp_residual_reduce(device const float4 *part [[buffer(0)]], device int *out_res [[buffer(1)]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_rs[2], sm_ps[2];
    threadgroup uint sm_ri[2], sm_pi[2];
    float4 v = part[tid];
    float mrs = simd_max(v.x); uint mri = simd_min(v.x == mrs ? as_type<uint>(v.y) : 0xFFFFFFFFu);
    float mps = simd_max(v.z); uint mpi = simd_min(v.z == mps ? as_type<uint>(v.w) : 0xFFFFFFFFu);
    if (lane == 0) { sm_rs[sg] = mrs; sm_ri[sg] = mri; sm_ps[sg] = mps; sm_pi[sg] = mpi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float rs = sm_rs[0]; uint ri = sm_ri[0];
        if (sm_rs[1] > rs || (sm_rs[1] == rs && sm_ri[1] < ri)) { rs = sm_rs[1]; ri = sm_ri[1]; }
        if (ri != 0xFFFFFFFFu) {
            out_res[1] = int(ri);
        } else {
            uint pi = (sm_ps[0] > sm_ps[1] || (sm_ps[0] == sm_ps[1] && sm_pi[0] <= sm_pi[1])) ? sm_pi[0] : sm_pi[1];
            out_res[1] = int(pi);
        }
    }
}

// ================================================================ DFlash 2 drafter kernels
// Block-diffusion drafter (5 sliding-window layers, two-tap grouped dynamic causal conv,
// 32Q/8KV non-causal block attention, rank-256 top-16 candidate path selector).

struct D2GatherP { uint L; uint path[16]; };
kernel void d2_gather_feat(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                           constant D2GatherP &p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    uint c = g.x, tk = g.y;
    if (c < 4u * H && tk < p.L) dst[ulong(tk) * (4u * H) + c] = src[ulong(p.path[tk]) * (4u * H) + c];
}

// DFlash 2 context K/V post: grid (8 kv heads, nlayers, sl), 128 threads.
// Stores Q8 K/V into 5 x 2048 sliding rings with NeoX RoPE (theta = 10000).
struct D2KVC { ulong knorm_off[3]; uint pos; uint ring; uint layer0; uint kvts; float theta; uint pad; };
kernel void d2_kctx_post(device const float *kv [[buffer(0)]], device char *K [[buffer(1)]], device char *V [[buffer(2)]],
                         device const char *W [[buffer(3)]], constant D2KVC &p [[buffer(4)]],
                         uint3 g [[threadgroup_position_in_grid]], uint3 i3 [[thread_position_in_threadgroup]]) {
    threadgroup float tmp[128], red[4];
    uint h = g.x, ll = g.y, tk = g.z, pos = p.pos + tk, i = i3.x;
    device const float *src = kv + ulong(tk) * p.kvts + ulong(ll) * 2048u;
    float k = head_norm_rope(src[h * 128u + i], (device const float *)(W + p.knorm_off[ll]), i, pos, tmp, red, p.theta);
    ulong hidx = (ulong(p.layer0 + ll) * p.ring + (pos % p.ring)) * 8u + h;
    dkv_store_q8(K, hidx, i, k);
    dkv_store_q8(V, hidx, i, src[1024u + h * 128u + i]);
}

// Two-tap grouped dynamic causal conv (kernel_size=2, group_size=16, groups=144): grid (9, 8), 256 threads.
struct D2ConvP { ulong base_off; uint side; uint D; };
kernel void d2_conv(device const float *x [[buffer(0)]], device const float *dyn [[buffer(1)]],
                    device const char *W [[buffer(2)]], device float *out [[buffer(3)]],
                    constant D2ConvP &p [[buffer(4)]],
                    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint c = tgp.x * 256u + tid, t = tgp.y;
    if (c >= H || t >= p.D) return;
    uint g = c >> 4;
    device const float *bs = (device const float *)(W + p.base_off) + ulong(p.side) * 4608u;
    device const float *dy = dyn + ulong(t) * 576u + ulong(p.side) * 288u;
    float w0 = bs[c] + dy[g];
    float w1 = bs[2304u + c] + dy[144u + g];
    float val = w0 * x[ulong(t) * H + c];
    if (t > 0u) val += w1 * x[ulong(t - 1u) * H + c];
    if (p.side == 1u) out[ulong(t) * H + c] += val;
    else out[ulong(t) * H + c] = val;
}

// DFlash 2 block Q/K/V post: grid (32 Q + 8 KV = 40, DBLOCK=8), 128 threads.
// qkv rows [8][6144] (4096 Q + 1024 K + 1024 V) -> d_q [8][4096], d_live_K/V [8][1024].
struct D2QKP { ulong qnorm_off; ulong knorm_off; uint pos; float theta; };
kernel void d2_qk_post(device const float *qkv [[buffer(0)]], device float *qo [[buffer(1)]],
                       device float *liveK [[buffer(2)]], device float *liveV [[buffer(3)]],
                       device const char *W [[buffer(4)]], constant D2QKP &p [[buffer(5)]],
                       uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[128], red[4];
    uint h = g.x, tk = g.y, pos = p.pos + tk, i = tid;
    device const float *row = qkv + ulong(tk) * 6144u;
    if (h < 32u) {
        qo[ulong(tk) * 4096u + h * 128u + i] =
            head_norm_rope(row[h * 128u + i], (device const float *)(W + p.qnorm_off), i, pos, tmp, red, p.theta);
    } else {
        uint hk = h - 32u;
        liveK[ulong(tk) * 1024u + hk * 128u + i] =
            head_norm_rope(row[4096u + hk * 128u + i], (device const float *)(W + p.knorm_off), i, pos, tmp, red, p.theta);
        liveV[ulong(tk) * 1024u + hk * 128u + i] = row[5120u + hk * 128u + i];
    }
}

// DFlash 2 non-causal sliding-window attention (32 Q / 8 KV = 4:1 GQA, window 2048):
// Grid (8 KV heads, nchunks, DBLOCK=8), 128 threads = 4 SGs (1 SG per GQA query head).
struct D2AttP { uint pos; uint lo_min; uint layer; uint ring; uint chunk; uint nchunks; uint D; uint pad; };
kernel void d2_attn_split(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                          device const char *V [[buffer(2)]], device const float *liveK [[buffer(3)]],
                          device const float *liveV [[buffer(4)]], device float *scratch [[buffer(5)]],
                          device float *o [[buffer(6)]], constant D2AttP &p [[buffer(7)]],
                          uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float4 k_buf[8][32];
    threadgroup float4 v_buf[8][32];
    uint hk = tgp.x, c = tgp.y, tq = tgp.z, h = hk * 4u + sg;
    const float scale = rsqrt(128.f);
    float4 qv = *(device const float4 *)(q + ulong(tq) * 4096u + h * 128u + lane * 4u) * scale;
    uint qpos = p.pos + tq;
    uint lo = qpos >= 2047u ? qpos - 2047u : 0u;
    uint c_beg = p.lo_min + c * p.chunk;
    uint c_end = min(p.pos, c_beg + p.chunk);
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint b = c_beg; b < c_end; b += 8u) {
        for (uint kk = sg; kk < 8u; kk += 4u) {
            uint tk = b + kk;
            if (tk < c_end && tk >= lo) {
                ulong hidx = (ulong(p.layer) * p.ring + (tk % p.ring)) * 8u + hk;
                k_buf[kk][lane] = dkv_load_q8(K, hidx, lane);
                v_buf[kk][lane] = dkv_load_q8(V, hidx, lane);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sv[8];
        float bm = -INFINITY;
        for (uint kk = 0u; kk < 8u; kk++) {
            uint tk = b + kk;
            if (tk >= c_end || tk < lo) { sv[kk] = -INFINITY; continue; }
            float x = simd_sum(dot(qv, k_buf[kk][lane]));
            sv[kk] = x; bm = max(bm, x);
        }
        if (bm > m) {
            float a = m == -INFINITY ? 0.f : exp2((m - bm) * LOG2E);
            acc *= a; l *= a; m = bm;
        }
        for (uint kk = 0u; kk < 8u; kk++) {
            uint tk = b + kk;
            if (tk >= c_end || tk < lo) continue;
            float w = exp2((sv[kk] - m) * LOG2E);
            l += w;
            acc += w * v_buf[kk][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Last chunk also attends to all D live block keys (non-causal)
    if (c == p.nchunks - 1u) {
        for (uint kk = sg; kk < p.D; kk += 4u) {
            k_buf[kk][lane] = *(device const float4 *)(liveK + ulong(kk) * 1024u + hk * 128u + lane * 4u);
            v_buf[kk][lane] = *(device const float4 *)(liveV + ulong(kk) * 1024u + hk * 128u + lane * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sv[8];
        float bm = -INFINITY;
        for (uint kk = 0u; kk < p.D; kk++) {
            float x = simd_sum(dot(qv, k_buf[kk][lane]));
            sv[kk] = x; bm = max(bm, x);
        }
        if (bm > m) {
            float a = m == -INFINITY ? 0.f : exp2((m - bm) * LOG2E);
            acc *= a; l *= a; m = bm;
        }
        for (uint kk = 0u; kk < p.D; kk++) {
            float w = exp2((sv[kk] - m) * LOG2E);
            l += w;
            acc += w * v_buf[kk][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.nchunks == 1u) {
        *(device float4 *)(o + ulong(tq) * 4096u + h * 128u + lane * 4u) = l > 0.f ? (acc / l) : float4(0.f);
        return;
    }
    device float *out = scratch + ((ulong(tq) * 32u + h) * p.nchunks + c) * 132u;
    if (lane == 0u) { out[0] = m; out[1] = l; }
    *(device float4 *)(out + 4u + lane * 4u) = acc;
}

kernel void d2_attn_combine(device const float *scratch [[buffer(0)]], device float *o [[buffer(1)]],
                            constant D2AttP &p [[buffer(2)]],
                            uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint h = g.x, tq = g.y;
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint c = 0u; c < p.nchunks; c++) {
        device const float *pc = scratch + ((ulong(tq) * 32u + h) * p.nchunks + c) * 132u;
        float mc = pc[0], lc = pc[1];
        if (lc == 0.f) continue;
        float mn = max(m, mc);
        float a = m == -INFINITY ? 0.f : exp2((m - mn) * LOG2E), b = exp2((mc - mn) * LOG2E);
        acc = acc * a + *(device const float4 *)(pc + 4u + lane * 4u) * b;
        l = l * a + lc * b;
        m = mn;
    }
    *(device float4 *)(o + ulong(tq) * 4096u + h * 128u + lane * 4u) = l > 0.f ? (acc / l) : float4(0.f);
}

// DFlash 2 fused norm -> float out + half xh + per-32-group sum xs: grid (D), 256 threads (8 SGs).
kernel void d_norm_xh(device const float *x [[buffer(0)]], device float *out [[buffer(1)]],
                      device const float *nw [[buffer(2)]], device half *xh [[buffer(3)]],
                      device float *xs [[buffer(4)]],
                      uint tk [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[8];
    device const float *xr = x + ulong(tk) * H;
    device float *orow = out + ulong(tk) * H;
    device half *xhr = xh + ulong(tk) * H;
    float vals[9];
    float ss = 0.f;
    #pragma unroll
    for (uint st = 0u; st < 9u; st++) {
        float v = xr[st * 256u + tid];
        vals[st] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) scratch[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    #pragma unroll
    for (uint s = 0u; s < 8u; s++) tot += scratch[s];
    float inv = rsqrt(tot / float(H) + EPS);
    #pragma unroll
    for (uint st = 0u; st < 9u; st++) {
        uint c = st * 256u + tid;
        float ov = vals[st] * inv * nw[c];
        orow[c] = ov;
        half hv = half(ov);
        xhr[c] = hv;
        float gs = simd_sum(float(hv));
        if (lane == 0u) xs[(st * 8u + sg) * 8u + tk] = gs;
    }
}

// DFlash 2 fused conv(side 0) -> half xh + per-32-group sum xs (skips float d_y): grid (9, D), 256 threads.
kernel void d2_conv0_xh(device const float *x [[buffer(0)]], device const float *dyn [[buffer(1)]],
                        device const char *W [[buffer(2)]], device half *xh [[buffer(3)]],
                        device float *xs [[buffer(4)]], constant D2ConvP &p [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint c = tgp.x * 256u + tid, t = tgp.y;
    if (c >= H || t >= p.D) return;
    uint g = c >> 4;
    device const float *bs = (device const float *)(W + p.base_off);
    device const float *dy = dyn + ulong(t) * 576u;
    float w0 = bs[c] + dy[g];
    float w1 = bs[2304u + c] + dy[144u + g];
    float val = w0 * x[ulong(t) * H + c];
    if (t > 0u) val += w1 * x[ulong(t - 1u) * H + c];
    half hv = half(val);
    xh[ulong(t) * H + c] = hv;
    float gs = simd_sum(float(hv));
    if (lane == 0u) xs[(tgp.x * 8u + sg) * 8u + t] = gs;
}

// DFlash 2 fused conv(side 1) + residual add into h + next RMSNorm -> out_f32 + half xh + xs: grid (D), 256 threads.
struct D2ConvNormP { ulong base_off; ulong norm_off; uint D; uint xh_row0; };
kernel void d2_conv1_norm_xh(device const float *x [[buffer(0)]], device const float *dyn [[buffer(1)]],
                             device const char *W [[buffer(2)]], device float *h [[buffer(3)]],
                             device float *out_f32 [[buffer(4)]], device half *xh [[buffer(5)]],
                             device float *xs [[buffer(6)]], constant D2ConvNormP &p [[buffer(7)]],
                             uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[8];
    device const float *bs = (device const float *)(W + p.base_off) + 4608u;
    device const float *dy = dyn + ulong(t) * 576u + 288u;
    device const float *nw = (device const float *)(W + p.norm_off);
    device const float *xt = x + ulong(t) * H;
    device const float *xp = t > 0u ? (x + ulong(t - 1u) * H) : xt;
    device float *ht = h + ulong(t) * H;
    float vals[9];
    float ss = 0.f;
    #pragma unroll
    for (uint st = 0u; st < 9u; st++) {
        uint c = st * 256u + tid;
        uint g = c >> 4;
        float w0 = bs[c] + dy[g];
        float w1 = bs[2304u + c] + dy[144u + g];
        float val = w0 * xt[c];
        if (t > 0u) val += w1 * xp[c];
        float rv = ht[c] + val;
        ht[c] = rv;
        vals[st] = rv;
        ss = fma(rv, rv, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) scratch[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    #pragma unroll
    for (uint s = 0u; s < 8u; s++) tot += scratch[s];
    float inv = rsqrt(tot / float(H) + EPS);
    device float *orow = out_f32 + ulong(t) * H;
    bool write_xh = (t >= p.xh_row0);
    uint xr = t - p.xh_row0;
    device half *xhr = xh + ulong(xr) * H;
    #pragma unroll
    for (uint st = 0u; st < 9u; st++) {
        uint c = st * 256u + tid;
        float ov = vals[st] * inv * nw[c];
        orow[c] = ov;
        if (write_xh) {
            half hv = half(ov);
            xhr[c] = hv;
            float gs = simd_sum(float(hv));
            if (lane == 0u) xs[(st * 8u + sg) * 8u + xr] = gs;
        }
    }
}

// DFlash 2 fused attention output (nchunks == 1) -> half xh + per-32-group sum xs (skips float d_o).
kernel void d2_attn_split_xh(device const float *q [[buffer(0)]], device const char *K [[buffer(1)]],
                             device const char *V [[buffer(2)]], device const float *liveK [[buffer(3)]],
                             device const float *liveV [[buffer(4)]], device float *scratch [[buffer(5)]],
                             device half *xh [[buffer(6)]], device float *xs [[buffer(7)]],
                             constant D2AttP &p [[buffer(8)]],
                             uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup float4 k_buf[8][32];
    threadgroup float4 v_buf[8][32];
    uint hk = tgp.x, c = tgp.y, tq = tgp.z, h = hk * 4u + sg;
    const float scale = rsqrt(128.f);
    float4 qv = *(device const float4 *)(q + ulong(tq) * 4096u + h * 128u + lane * 4u) * scale;
    uint qpos = p.pos + tq;
    uint lo = qpos >= 2047u ? qpos - 2047u : 0u;
    uint c_beg = p.lo_min + c * p.chunk;
    uint c_end = min(p.pos, c_beg + p.chunk);
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint b = c_beg; b < c_end; b += 8u) {
        for (uint kk = sg; kk < 8u; kk += 4u) {
            uint tk = b + kk;
            if (tk < c_end && tk >= lo) {
                ulong hidx = (ulong(p.layer) * p.ring + (tk % p.ring)) * 8u + hk;
                k_buf[kk][lane] = dkv_load_q8(K, hidx, lane);
                v_buf[kk][lane] = dkv_load_q8(V, hidx, lane);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sv[8];
        float bm = -INFINITY;
        for (uint kk = 0u; kk < 8u; kk++) {
            uint tk = b + kk;
            if (tk >= c_end || tk < lo) { sv[kk] = -INFINITY; continue; }
            float x = simd_sum(dot(qv, k_buf[kk][lane]));
            sv[kk] = x; bm = max(bm, x);
        }
        if (bm > m) {
            float a = m == -INFINITY ? 0.f : exp2((m - bm) * LOG2E);
            acc *= a; l *= a; m = bm;
        }
        for (uint kk = 0u; kk < 8u; kk++) {
            uint tk = b + kk;
            if (tk >= c_end || tk < lo) continue;
            float w = exp2((sv[kk] - m) * LOG2E);
            l += w;
            acc += w * v_buf[kk][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (c == p.nchunks - 1u) {
        for (uint kk = sg; kk < p.D; kk += 4u) {
            k_buf[kk][lane] = *(device const float4 *)(liveK + ulong(kk) * 1024u + hk * 128u + lane * 4u);
            v_buf[kk][lane] = *(device const float4 *)(liveV + ulong(kk) * 1024u + hk * 128u + lane * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sv[8];
        float bm = -INFINITY;
        for (uint kk = 0u; kk < p.D; kk++) {
            float x = simd_sum(dot(qv, k_buf[kk][lane]));
            sv[kk] = x; bm = max(bm, x);
        }
        if (bm > m) {
            float a = m == -INFINITY ? 0.f : exp2((m - bm) * LOG2E);
            acc *= a; l *= a; m = bm;
        }
        for (uint kk = 0u; kk < p.D; kk++) {
            float w = exp2((sv[kk] - m) * LOG2E);
            l += w;
            acc += w * v_buf[kk][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.nchunks == 1u) {
        half4 h4 = half4(l > 0.f ? (acc / l) : float4(0.f));
        *(device half4 *)(xh + ulong(tq) * 4096u + h * 128u + lane * 4u) = h4;
        float gs = float(h4.x) + float(h4.y) + float(h4.z) + float(h4.w);
        gs += simd_shuffle_xor(gs, 1);
        gs += simd_shuffle_xor(gs, 2);
        gs += simd_shuffle_xor(gs, 4);
        if ((lane & 7u) == 0u) xs[(h * 4u + (lane >> 3)) * 8u + tq] = gs;
        return;
    }
    device float *out = scratch + ((ulong(tq) * 32u + h) * p.nchunks + c) * 132u;
    if (lane == 0u) { out[0] = m; out[1] = l; }
    *(device float4 *)(out + 4u + lane * 4u) = acc;
}

kernel void d2_attn_combine_xh(device const float *scratch [[buffer(0)]], device half *xh [[buffer(1)]],
                               device float *xs [[buffer(2)]], constant D2AttP &p [[buffer(3)]],
                               uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint h = g.x, tq = g.y;
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    for (uint c = 0u; c < p.nchunks; c++) {
        device const float *pc = scratch + ((ulong(tq) * 32u + h) * p.nchunks + c) * 132u;
        float mc = pc[0], lc = pc[1];
        if (lc == 0.f) continue;
        float mn = max(m, mc);
        float a = m == -INFINITY ? 0.f : exp2((m - mn) * LOG2E), b = exp2((mc - mn) * LOG2E);
        acc = acc * a + *(device const float4 *)(pc + 4u + lane * 4u) * b;
        l = l * a + lc * b;
        m = mn;
    }
    half4 h4 = half4(l > 0.f ? (acc / l) : float4(0.f));
    *(device half4 *)(xh + ulong(tq) * 4096u + h * 128u + lane * 4u) = h4;
    float gs = float(h4.x) + float(h4.y) + float(h4.z) + float(h4.w);
    gs += simd_shuffle_xor(gs, 1);
    gs += simd_shuffle_xor(gs, 2);
    gs += simd_shuffle_xor(gs, 4);
    if ((lane & 7u) == 0u) xs[(h * 4u + (lane >> 3)) * 8u + tq] = gs;
}

// DFlash 2 fused SwiGLU (6912) -> half xh + per-32-group sum xs (skips float d_act): grid (27, D), 256 threads.
kernel void d2_swiglu_xh(device const float *gu [[buffer(0)]], device half *xh [[buffer(1)]],
                         device float *xs [[buffer(2)]],
                         uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint c = tgp.x * 256u + tid, t = tgp.y;
    if (c >= 6912u) return;
    float g = gu[ulong(t) * 13824u + c];
    float u = gu[ulong(t) * 13824u + 6912u + c];
    half hv = half((g / (1.f + exp(-g))) * u);
    xh[ulong(t) * 6912u + c] = hv;
    float gs = simd_sum(float(hv));
    if (lane == 0u) xs[(tgp.x * 8u + sg) * 8u + t] = gs;
}

// DFlash 2 SwiGLU for intermediate_size = 6912 (1728 float4s): grid (7, DBLOCK), 256 threads.
kernel void d2_swiglu(device const float *gu [[buffer(0)]], device float *act [[buffer(1)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint i4 = tgp.x * 256u + tid, tk = tgp.y;
    if (i4 >= 1728u) return;
    float4 g = *(device const float4 *)(gu + ulong(tk) * 13824u + i4 * 4u);
    float4 u = *(device const float4 *)(gu + ulong(tk) * 13824u + 6912u + i4 * 4u);
    *(device float4 *)(act + ulong(tk) * 6912u + i4 * 4u) = (g / (1.f + exp(-g))) * u;
}

// Extract exact top-16 (cand_id, unary_logit) per draft row from <= 2048 shortlisted candidates:
// Grid (1, D), 256 threads (8 SGs).
kernel void d2_topk16_cand(device const uint *meta [[buffer(0)]], device const uint *cand_rows [[buffer(1)]],
                           device const float *cand_base [[buffer(2)]], device uint *out_ids [[buffer(3)]],
                           device float *out_vals [[buffer(4)]],
                           uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup uint picked[16];
    uint row = tgp.y;
    uint tot = meta[row * 8u + 4u];
    device const uint *rids = cand_rows + ulong(row) * 2048u;
    device const float *rval = cand_base + ulong(row) * 2048u;
    for (uint k = 0u; k < 16u; k++) {
        float best = -INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint c = tid; c < tot; c += 256u) {
            uint id = rids[c];
            bool used = false;
            for (uint j = 0u; j < k; j++) if (picked[j] == id) { used = true; break; }
            if (used) continue;
            float v = rval[c];
            if (v > best || (v == best && id < bidx)) { best = v; bidx = id; }
        }
        float sm = simd_max(best);
        uint mi = simd_min(best == sm ? bidx : 0xFFFFFFFFu);
        if (lane == 0u) { sv[sg] = sm; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = -INFINITY; uint gi = 0u;
            for (uint j = 0u; j < 8u; j++) {
                if (sv[j] > gm || (sv[j] == gm && si[j] < gi)) { gm = sv[j]; gi = si[j]; }
            }
            picked[k] = gi;
            out_ids[row * 16u + k] = gi;
            out_vals[row * 16u + k] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fallback full-vocab top-16 extraction: grid (1, D), 1024 threads (32 SGs).
kernel void d2_topk16_full(device const float *base [[buffer(0)]], device uint *out_ids [[buffer(1)]],
                           device float *out_vals [[buffer(2)]],
                           uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    threadgroup uint picked[16];
    uint row = tgp.y;
    device const float *sc = base + ulong(row) * 201024u;
    for (uint k = 0u; k < 16u; k++) {
        float best = -INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint id = tid; id < 200058u; id += 1024u) {
            bool used = false;
            for (uint j = 0u; j < k; j++) if (picked[j] == id) { used = true; break; }
            if (used) continue;
            float v = sc[id];
            if (v > best || (v == best && id < bidx)) { best = v; bidx = id; }
        }
        float sm = simd_max(best);
        uint mi = simd_min(best == sm ? bidx : 0xFFFFFFFFu);
        if (lane == 0u) { sv[sg] = sm; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = -INFINITY; uint gi = 0u;
            for (uint j = 0u; j < 32u; j++) {
                if (sv[j] > gm || (sv[j] == gm && si[j] < gi)) { gm = sv[j]; gi = si[j]; }
            }
            picked[k] = gi;
            out_ids[row * 16u + k] = gi;
            out_vals[row * 16u + k] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Segmented Q4_K / Q6_K batched matmul for quantized DFlash 2 drafters (L <= 8, 8 rows/TG, 100% coalesced).
kernel void mvs_b_q4k_8(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                        device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                        device float *y [[buffer(4)]], constant MVSB &p [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = 2u, MAXT = 8u;
    uint row_tg = tg * (4u * R);
    uint k = 0u;
    while (k + 1u < p.nseg && row_tg >= p.seg[k + 1u].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0 + sg * R;
    if (local0 >= s.rows) return;
    device const float *xs = s.in == 0u ? x0 : s.in == 1u ? x1 : x2;
    uint xts = p.xts[s.in], L = p.L, nsb = p.cols / 256u;
    uint g = lane >> 3, l0 = (lane & 7u) * 4u, sh = (g & 1u) * 16u;
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0u; r < R; r++) {
        #pragma unroll
        for (uint t = 0u; t < MAXT; t++) acc[r][t] = 0.f;
    }
    device const char *wbase = W + s.w_off + ulong(local0) * p.row_bytes;
    for (uint sb = 0u; sb < nsb; sb++) {
        float4 wa[R], wb[R];
        #pragma unroll
        for (uint r = 0u; r < R; r++) {
            device const block_q4_K *bk = (device const block_q4_K *)(wbase + ulong(r) * p.row_bytes) + sb;
            uint4 hdr = *(device const uint4 *)bk;
            half2 dd = as_type<half2>(hdr.x);
            float d = float(dd.x), dm = float(dd.y);
            uint u0s = hdr.y >> sh, u1s = hdr.z >> sh, u2s = hdr.w >> sh;
            float sc0, mn0, sc1, mn1;
            if (g < 2u) {
                sc0 = float(u0s & 63u);         sc1 = float((u0s >> 8) & 63u);
                mn0 = float(u1s & 63u);         mn1 = float((u1s >> 8) & 63u);
            } else {
                sc0 = float((u2s & 15u) | ((u0s >> 2) & 48u));
                sc1 = float(((u2s >> 8) & 15u) | ((u0s >> 10) & 48u));
                mn0 = float(((u2s >> 4) & 15u) | ((u1s >> 2) & 48u));
                mn1 = float(((u2s >> 12) & 15u) | ((u1s >> 10) & 48u));
            }
            uchar4 q = as_type<uchar4>(*(device const uint *)(bk->qs + g * 32u + l0));
            wa[r] = fma(float4(q & 0xFu), d * sc0, -(dm * mn0));
            wb[r] = fma(float4(q >> 4),   d * sc1, -(dm * mn1));
        }
        uint xoff = sb * 256u + g * 64u + l0;
        #pragma unroll
        for (uint t = 0u; t < MAXT; t++) {
            if (t >= L) break;
            float4 xa = *(device const float4 *)(xs + t * xts + xoff);
            float4 xb = *(device const float4 *)(xs + t * xts + xoff + 32u);
            #pragma unroll
            for (uint r = 0u; r < R; r++) acc[r][t] += dot(wa[r], xa) + dot(wb[r], xb);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; r++) {
        #pragma unroll
        for (uint t = 0u; t < MAXT; t++) {
            if (t >= L) break;
            acc[r][t] = simd_sum(acc[r][t]);
        }
    }
    if (lane == 0u) {
        for (uint r = 0u; r < R; r++) {
            uint row = local0 + r;
            if (row < s.rows) {
                for (uint t = 0u; t < L; t++) y[t * p.yts + s.out_off + row] = acc[r][t];
            }
        }
    }
}

kernel void mvs_b_q6k_8(device const char *W [[buffer(0)]], device const float *x0 [[buffer(1)]],
                        device const float *x1 [[buffer(2)]], device const float *x2 [[buffer(3)]],
                        device float *y [[buffer(4)]], constant MVSB &p [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = 2u, MAXT = 8u;
    uint row_tg = tg * (4u * R);
    uint k = 0u;
    while (k + 1u < p.nseg && row_tg >= p.seg[k + 1u].row0) k++;
    SEG s = p.seg[k];
    uint local0 = row_tg - s.row0 + sg * R;
    if (local0 >= s.rows) return;
    device const float *xs = s.in == 0u ? x0 : s.in == 1u ? x1 : x2;
    uint xts = p.xts[s.in], L = p.L, nsb = p.cols / 256u;
    uint n = lane >> 4, qp = (lane >> 3) & 1u, l = (lane & 7u) * 4u, is = (lane >> 2) & 1u;
    uint ql_off = 64u * n + 32u * qp + l, qh_off = 32u * n + l, sc_off = 8u * n + is + 2u * qp;
    uint qh_sh0 = 2u * qp, qh_sh1 = 4u + 2u * qp;
    float acc[R][MAXT];
    #pragma unroll
    for (uint r = 0u; r < R; r++) {
        #pragma unroll
        for (uint t = 0u; t < MAXT; t++) acc[r][t] = 0.f;
    }
    device const char *wbase = W + s.w_off + ulong(local0) * p.row_bytes;
    for (uint sb = 0u; sb < nsb; sb++) {
        float4 wa[R], wb[R];
        #pragma unroll
        for (uint r = 0u; r < R; r++) {
            device const block_q6_K *bk = (device const block_q6_K *)(wbase + ulong(r) * p.row_bytes) + sb;
            float d = float(bk->d);
            uchar4 ql = uchar4(*(device const packed_uchar4 *)(bk->ql + ql_off));
            uchar4 qh = uchar4(*(device const packed_uchar4 *)(bk->qh + qh_off));
            float ds0 = d * float(bk->scales[sc_off]);
            float ds1 = d * float(bk->scales[sc_off + 4u]);
            wa[r] = float4(int4((ql & 0xFu) | (((qh >> qh_sh0) & 3u) << 4)) - 32) * ds0;
            wb[r] = float4(int4((ql >> 4)   | (((qh >> qh_sh1) & 3u) << 4)) - 32) * ds1;
        }
        uint xoff = sb * 256u + n * 128u + 32u * qp + l;
        #pragma unroll
        for (uint t = 0u; t < MAXT; t++) {
            if (t >= L) break;
            float4 xa = *(device const float4 *)(xs + t * xts + xoff);
            float4 xb = *(device const float4 *)(xs + t * xts + xoff + 64u);
            #pragma unroll
            for (uint r = 0u; r < R; r++) acc[r][t] += dot(wa[r], xa) + dot(wb[r], xb);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; r++) {
        #pragma unroll
        for (uint t = 0u; t < MAXT; t++) {
            if (t >= L) break;
            acc[r][t] = simd_sum(acc[r][t]);
        }
    }
    if (lane == 0u) {
        for (uint r = 0u; r < R; r++) {
            uint row = local0 + r;
            if (row < s.rows) {
                for (uint t = 0u; t < L; t++) y[t * p.yts + s.out_off + row] = acc[r][t];
            }
        }
    }
}

// Helper: rank-256 bilinear transition score dot(prev_cb[prev_id] * gate, succ_cb[cand_id]) on 1 SG (32 lanes).
// sel_type: 0 = Q8_0 (272 B/row), 1 = Q4_K (144 B/row), 2 = Q6_K (210 B/row).
inline float d2_rank256_dot(device const char *W, ulong prev_off, ulong succ_off,
                            uint prev_id, uint cand_id, device const float *gate_row, uint sel_type, uint lane) {
    if (sel_type == 1u) {
        uint g = lane >> 3, l0 = (lane & 7u) * 4u;
        uint js0 = 2u * g, js1 = js0 + 1u;
        device const block_q4_K *pb = (device const block_q4_K *)(W + prev_off + ulong(prev_id) * 144u);
        device const block_q4_K *sb = (device const block_q4_K *)(W + succ_off + ulong(cand_id) * 144u);
        float psc0, pmn0, psc1, pmn1, ssc0, smn0, ssc1, smn1;
        if (g < 2u) {
            psc0 = float(pb->scales[js0] & 63u); pmn0 = float(pb->scales[js0 + 4u] & 63u);
            psc1 = float(pb->scales[js1] & 63u); pmn1 = float(pb->scales[js1 + 4u] & 63u);
            ssc0 = float(sb->scales[js0] & 63u); smn0 = float(sb->scales[js0 + 4u] & 63u);
            ssc1 = float(sb->scales[js1] & 63u); smn1 = float(sb->scales[js1 + 4u] & 63u);
        } else {
            psc0 = float((pb->scales[js0 + 4u] & 0xFu) | ((pb->scales[js0 - 4u] >> 6) << 4));
            pmn0 = float((pb->scales[js0 + 4u] >> 4)  | ((pb->scales[js0] >> 6) << 4));
            psc1 = float((pb->scales[js1 + 4u] & 0xFu) | ((pb->scales[js1 - 4u] >> 6) << 4));
            pmn1 = float((pb->scales[js1 + 4u] >> 4)  | ((pb->scales[js1] >> 6) << 4));
            ssc0 = float((sb->scales[js0 + 4u] & 0xFu) | ((sb->scales[js0 - 4u] >> 6) << 4));
            smn0 = float((sb->scales[js0 + 4u] >> 4)  | ((sb->scales[js0] >> 6) << 4));
            ssc1 = float((sb->scales[js1 + 4u] & 0xFu) | ((sb->scales[js1 - 4u] >> 6) << 4));
            smn1 = float((sb->scales[js1 + 4u] >> 4)  | ((sb->scales[js1] >> 6) << 4));
        }
        uchar4 pq = uchar4(*(device const packed_uchar4 *)(pb->qs + g * 32u + l0));
        uchar4 sq = uchar4(*(device const packed_uchar4 *)(sb->qs + g * 32u + l0));
        float pd = float(pb->d), pdm = float(pb->dmin);
        float sd = float(sb->d), sdm = float(sb->dmin);
        float4 p0 = float4(pq & 0xFu) * (pd * psc0) - (pdm * pmn0);
        float4 p1 = float4(pq >> 4)   * (pd * psc1) - (pdm * pmn1);
        float4 s0 = float4(sq & 0xFu) * (sd * ssc0) - (sdm * smn0);
        float4 s1 = float4(sq >> 4)   * (sd * ssc1) - (sdm * smn1);
        float4 g0 = *(device const float4 *)(gate_row + g * 64u + l0);
        float4 g1 = *(device const float4 *)(gate_row + g * 64u + 32u + l0);
        return simd_sum(dot(p0 * g0, s0) + dot(p1 * g1, s1));
    } else if (sel_type == 2u) {
        uint n = lane >> 4, qp = (lane >> 3) & 1u, l = (lane & 7u) * 4u, is = (lane >> 2) & 1u;
        uint ql_off = 64u * n + 32u * qp + l, qh_off = 32u * n + l, sc_off = 8u * n + is + 2u * qp;
        uint qh_sh0 = 2u * qp, qh_sh1 = 4u + 2u * qp;
        device const block_q6_K *pb = (device const block_q6_K *)(W + prev_off + ulong(prev_id) * 210u);
        device const block_q6_K *sb = (device const block_q6_K *)(W + succ_off + ulong(cand_id) * 210u);
        uchar4 pql = uchar4(*(device const packed_uchar4 *)(pb->ql + ql_off));
        uchar4 pqh = uchar4(*(device const packed_uchar4 *)(pb->qh + qh_off));
        uchar4 sql = uchar4(*(device const packed_uchar4 *)(sb->ql + ql_off));
        uchar4 sqh = uchar4(*(device const packed_uchar4 *)(sb->qh + qh_off));
        float pd = float(pb->d), sd = float(sb->d);
        float4 p0 = float4(int4((pql & 0xFu) | (((pqh >> qh_sh0) & 3u) << 4)) - 32) * (pd * float(pb->scales[sc_off]));
        float4 p1 = float4(int4((pql >> 4)   | (((pqh >> qh_sh1) & 3u) << 4)) - 32) * (pd * float(pb->scales[sc_off + 4u]));
        float4 s0 = float4(int4((sql & 0xFu) | (((sqh >> qh_sh0) & 3u) << 4)) - 32) * (sd * float(sb->scales[sc_off]));
        float4 s1 = float4(int4((sql >> 4)   | (((sqh >> qh_sh1) & 3u) << 4)) - 32) * (sd * float(sb->scales[sc_off + 4u]));
        uint goff = n * 128u + 32u * qp + l;
        float4 g0 = *(device const float4 *)(gate_row + goff);
        float4 g1 = *(device const float4 *)(gate_row + goff + 64u);
        return simd_sum(dot(p0 * g0, s0) + dot(p1 * g1, s1));
    } else {
        uint blk = lane >> 2;
        uint sub = (lane & 3u) * 8u;
        device const block_q8_0 *pb = (device const block_q8_0 *)(W + prev_off + ulong(prev_id) * 272u) + blk;
        device const block_q8_0 *sb = (device const block_q8_0 *)(W + succ_off + ulong(cand_id) * 272u) + blk;
        device const float4 *g4 = (device const float4 *)(gate_row + blk * 32u + sub);
        float4 g0 = g4[0], g1 = g4[1];
        float4 p0 = float4(int4(pb->qs[sub + 0], pb->qs[sub + 1], pb->qs[sub + 2], pb->qs[sub + 3]));
        float4 p1 = float4(int4(pb->qs[sub + 4], pb->qs[sub + 5], pb->qs[sub + 6], pb->qs[sub + 7]));
        float4 s0 = float4(int4(sb->qs[sub + 0], sb->qs[sub + 1], sb->qs[sub + 2], sb->qs[sub + 3]));
        float4 s1 = float4(int4(sb->qs[sub + 4], sb->qs[sub + 5], sb->qs[sub + 6], sb->qs[sub + 7]));
        float ps = float(pb->d) * float(sb->d);
        return simd_sum((dot(p0 * g0, s0) + dot(p1 * g1, s1)) * ps);
    }
}

// DFlash 2 candidate path selector (chain mode, greedy or stochastic): grid (1), 512 threads (16 SGs = 1 SG/candidate).
struct D2SelP {
    ulong prev_off, succ_off;
    uint n; uint softcap_post; float softcap;
    uint stoch; float inv_t; uint sel_type;
    ulong seed; uint base_pos; uint salt;
};
kernel void d2_select_chain(device const char *W [[buffer(0)]], device const float *gate [[buffer(1)]],
                            device const uint *cids [[buffer(2)]], device const float *cval [[buffer(3)]],
                            device int *tok [[buffer(4)]], device float *conf [[buffer(5)]],
                            device float *dlg [[buffer(6)]], device SampLaw *dlaw [[buffer(7)]],
                            constant D2SelP &p [[buffer(8)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[16];
    threadgroup uint prev_shared;
    if (tid == 0u) prev_shared = uint(tok[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pos = 0u; pos < p.n; pos++) {
        uint prev_id = prev_shared;
        uint cid = cids[pos * 16u + sg];
        float cv = cval[pos * 16u + sg];
        float d = isfinite(cv) ? d2_rank256_dot(W, p.prev_off, p.succ_off, prev_id, cid, gate + ulong(pos) * 256u, p.sel_type, lane) : 0.f;
        float sc = -INFINITY;
        if (isfinite(cv)) {
            float raw = cv + d;
            sc = (p.softcap_post && p.softcap > 0.f) ? (p.softcap * tanh(raw / p.softcap)) : raw;
        }
        if (lane == 0u) scores[sg] = sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mx = scores[0];
            uint best_k = 0u;
            for (uint k = 1u; k < 16u; k++) {
                if (scores[k] > mx) { mx = scores[k]; best_k = k; }
            }
            if (p.stoch) {
                float sum = 0.f;
                float pr[16];
                for (uint k = 0u; k < 16u; k++) {
                    float e = isfinite(scores[k]) ? exp((scores[k] - mx) * p.inv_t) : 0.f;
                    pr[k] = e; sum += e;
                }
                float logZ = log(max(sum, 1e-30f));
                // Sample from the 16-candidate softmax using Philox-4x32-10
                uint4 rng = philox4x32_10(uint4(p.base_pos + pos + 1u, p.salt, 0xD2D2D2D2u, 0u),
                                          uint2(uint(p.seed), uint(p.seed >> 32)));
                float u = philox_u01(rng.x);
                float target = u * sum, cum = 0.f;
                uint pick = best_k;
                for (uint k = 0u; k < 16u; k++) {
                    cum += pr[k];
                    if (cum >= target) { pick = k; break; }
                }
                uint chosen = cids[pos * 16u + pick];
                tok[pos + 1u] = int(chosen);
                prev_shared = chosen;
                SampLaw sl{};
                sl.mx = mx; sl.logZ = logZ; sl.d_cut = 1e30f; sl.tie_id = 0xFFFFFFFFu;
                sl.inv_t = p.inv_t; sl.b_cut = 0xFFFFFFFEu; sl.cnt_below = 0u; sl.mass_below = 0.f;
                dlaw[pos] = sl;
                device float *row_lg = dlg + ulong(pos) * 200058u;
                for (uint k = 0u; k < 16u; k++) if (isfinite(scores[k])) row_lg[cids[pos * 16u + k]] = scores[k];
            } else {
                float sum = 0.f;
                for (uint k = 0u; k < 16u; k++) if (isfinite(scores[k])) sum += exp(scores[k] - mx);
                uint chosen = cids[pos * 16u + best_k];
                tok[pos + 1u] = int(chosen);
                conf[pos + 1u] = 1.f / max(sum, 1.f);
                prev_shared = chosen;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// DFlash 2 Splash-style best-first priority tree expansion over top-16 candidates (depth 1..15, up to 32 nodes).
// Grid (1), 512 threads (16 SGs): evaluates all 16 candidates of the popped node in parallel, pushes top-4
// children by cum_q into a threadgroup priority queue, and emits nodes in parent-before-child best-first order.
kernel void d2_select_tree(device const char *W [[buffer(0)]], device const float *gate [[buffer(1)]],
                           device const uint *cids [[buffer(2)]], device const float *cval [[buffer(3)]],
                           device DTreeNode *nodes [[buffer(4)]], device DFront *front [[buffer(5)]],
                           constant D2SelP &p [[buffer(6)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float  scores[16];
    threadgroup float  pq_cumq[128];
    threadgroup float  pq_conf[128];
    threadgroup uint   pq_tok[128];
    threadgroup ushort pq_par[128];
    threadgroup uchar  pq_pos[128];
    threadgroup uchar  pq_rank[128];
    threadgroup uint   sh_cur_node, sh_cur_tok, sh_cur_pos, sh_pq_sz, sh_n_nodes, sh_done;
    threadgroup float  sh_cur_cumq;

    if (tid == 0u) {
        sh_cur_node = 0u;
        sh_cur_tok  = uint(nodes[0].tok);
        sh_cur_pos  = 0u;
        sh_cur_cumq = 1.f;
        sh_pq_sz    = 0u;
        sh_n_nodes  = 1u;
        sh_done     = 0u;
    }

    for (uint iter = 0u; iter < 31u; iter++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_done) break;
        uint cur_pos = sh_cur_pos;
        bool can_exp = cur_pos < p.n;
        if (can_exp) {
            uint cur_tok = sh_cur_tok;
            uint cid = cids[cur_pos * 16u + sg];
            float uval = cval[cur_pos * 16u + sg];
            float sc = -INFINITY;
            if (isfinite(uval)) {
                float d = d2_rank256_dot(W, p.prev_off, p.succ_off, cur_tok, cid, gate + ulong(cur_pos) * 256u, p.sel_type, lane);
                float raw = uval + d;
                sc = (p.softcap_post && p.softcap > 0.f) ? (p.softcap * tanh(raw / p.softcap)) : raw;
            }
            if (lane == 0u) scores[sg] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            if (can_exp) {
                float mx = scores[0];
                for (uint k = 1u; k < 16u; k++) mx = max(mx, scores[k]);
                float sum = 0.f;
                for (uint k = 0u; k < 16u; k++) if (isfinite(scores[k])) sum += exp(scores[k] - mx);
                float inv_sum = 1.f / max(sum, 1e-30f);
                uint used_mask = 0u;
                for (uint r = 0u; r < 4u; r++) {
                    float bs = -INFINITY;
                    uint bk = 16u;
                    for (uint k = 0u; k < 16u; k++) {
                        if (used_mask & (1u << k)) continue;
                        if (scores[k] > bs) { bs = scores[k]; bk = k; }
                    }
                    if (bk >= 16u) break;
                    used_mask |= (1u << bk);
                    float pr = exp(bs - mx) * inv_sum;
                    float cq = sh_cur_cumq * pr;
                    if (r > 0u && cq < 0.01f) break;
                    if (sh_pq_sz < 128u) {
                        uint pi = sh_pq_sz++;
                        pq_cumq[pi] = cq;
                        pq_conf[pi] = pr;
                        pq_tok[pi]  = cids[cur_pos * 16u + bk];
                        pq_par[pi]  = ushort(sh_cur_node);
                        pq_pos[pi]  = uchar(cur_pos);
                        pq_rank[pi] = uchar(r);
                    }
                }
            }
            float bq = -1.f;
            int bi = -1;
            uint psz = sh_pq_sz;
            for (uint i = 0u; i < psz; i++) {
                if (pq_cumq[i] > bq) { bq = pq_cumq[i]; bi = int(i); }
            }
            if (bi < 0 || bq <= 0.f) {
                sh_done = 1u;
            } else {
                pq_cumq[bi] = -1.f;
                uint nidx = sh_n_nodes;
                uint npos = uint(pq_pos[bi]) + 1u;
                nodes[nidx] = DTreeNode{int(pq_tok[bi]), int(pq_par[bi]), npos, uint(pq_rank[bi]), 0u, pq_conf[bi], bq, 0u};
                sh_n_nodes  = nidx + 1u;
                sh_cur_node = nidx;
                sh_cur_tok  = pq_tok[bi];
                sh_cur_pos  = npos;
                sh_cur_cumq = bq;
                if (sh_n_nodes >= 32u) sh_done = 1u;
            }
        }
    }
    if (tid == 0u) front->n_nodes = sh_n_nodes;
}

// Zero-sync speculative GPU cache streaming helpers (for SSD-streamed decode & batched verify).
struct SpecMiss {
    uint missed;
    uint visit;
    uint layer;
    uint total_disps;
    uint n_ids;
    uint avoided;   // visits that went on without their missing experts
    uint pad[2];
    uint ids[8];
};
struct SpecCheckP { uint visit; uint layer; uint gate_from; uint pad; float budget; };

kernel void spec_zero_u3_if_miss(device uint *dst [[buffer(0)]], device const SpecMiss *miss [[buffer(1)]],
                                 constant uint &L [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (miss->missed == 0u) return;
    uint t = tid / 3u, c = tid % 3u;
    if (t < L) dst[t * 8192u + 3u + c] = 0u; // byte offset t*32768 + 12
}

// Whether a visit can go on without waiting for its missing experts: the best K resident ones score at most `budget` less in
// total. If so, the scores of absent experts are cleared, so every later kernel of the visit picks the resident ones too.
// Runs on one simdgroup.
inline bool avoid_stall(device float *logits, device const float *bias, device const int *sm, uint lane, uint K, float budget,
                        thread uint *ids) {
    float sc[4], key[4], absent = -1e38f;
    uint here = 0;
    for (uint j = 0; j < 4; j++) {
        uint e = lane + 32 * j;
        bool in = sm[e] >= 0;
        sc[j] = sigm(logits[e]) + bias[e];
        key[j] = in ? sc[j] : -1e38f;
        if (in) here++; else absent = max(absent, bias[e]);
    }
    if (simd_sum(here) < K) return false;
    absent = simd_max(absent);
    float want = 0.f, have = 0.f, last = 0.f;
    for (uint k = 0; k < K; k++) want += simd_sum((lane == ids[k] % 32) ? sc[ids[k] / 32] : 0.f);
    uint alt[8];
    for (uint k = 0; k < K; k++) {
        float best = key[0]; uint bj = 0;
        for (uint j = 1; j < 4; j++) if (key[j] > best) { best = key[j]; bj = j; }
        last = simd_max(best);
        uint win = simd_min((best == last) ? (lane + 32 * bj) : 0xFFFFFFFFu);
        if (lane == win % 32) key[win / 32] = -1e38f;
        alt[k] = win; have += last;
    }
    // A cleared score still leaves the bias, which must not beat a chosen expert.
    if (want - have >= budget || absent >= last) return false;
    for (uint j = 0; j < 4; j++) if (sm[lane + 32 * j] < 0) logits[lane + 32 * j] = -1e30f;
    for (uint k = 0; k < K; k++) ids[k] = alt[k];
    return true;
}

// Single-token decode cache check (1 TG x 256 threads): runs right after router (mv_f32).
// On 8/8 hit: sets visit's 128-bit hit mask and lets subsequent indirect dispatches run uninterrupted.
// On any miss: records miss->visit/layer/ids and zeroes grids[gate_from .. total_disps) in parallel.
kernel void spec_check_cache(device float *logits [[buffer(0)]],
                             device const float *bias [[buffer(1)]],
                             device const int *gpu_slot_of [[buffer(2)]],
                             device SpecMiss *miss [[buffer(3)]],
                             device uint *grids [[buffer(4)]],
                             device uint *hit_mask [[buffer(5)]],
                             constant SpecCheckP &p [[buffer(6)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_ids[8];
    threadgroup uint tg_miss;
    if (tid == 0u) tg_miss = miss->missed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_miss != 0u) return;
    uint K = (p.pad >= 1u && p.pad <= 8u) ? p.pad : 8u;
    if (sg == 0u) {
        uint ids[8]; float wts[8];
        topK(logits, bias, lane, K, ids, wts);
        if (p.budget > 0.f) {
            device const int *slots = gpu_slot_of + p.layer * 128u;
            bool cold = false;
            for (uint k = 0u; k < K; k++) cold = cold || slots[ids[k]] < 0;
            if (cold && avoid_stall(logits, bias, slots, lane, K, p.budget, ids) && lane == 0u) miss->avoided++;
        }
        if (lane < 8u) tg_ids[lane] = ids[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint any_miss = 0u;
        device const int *sm = gpu_slot_of + p.layer * 128u;
        for (uint k = 0u; k < K; k++) if (sm[tg_ids[k]] < 0) any_miss = 1u;
        tg_miss = any_miss;
        if (any_miss) {
            miss->missed = 1u;
            miss->visit = p.visit;
            miss->layer = p.layer;
            miss->n_ids = K;
            for (uint k = 0u; k < K; k++) miss->ids[k] = tg_ids[k];
        } else {
            uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
            for (uint k = 0u; k < K; k++) {
                uint e = tg_ids[k], b = 1u << (e & 31u);
                if (e < 32u) m0 |= b; else if (e < 64u) m1 |= b; else if (e < 96u) m2 |= b; else m3 |= b;
            }
            device uint *hm = hit_mask + p.visit * 4u;
            hm[0] = m0; hm[1] = m1; hm[2] = m2; hm[3] = m3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_miss != 0u) {
        uint total = miss->total_disps;
        for (uint g = p.gate_from + tid; g < total; g += 256u) {
            grids[g * 3u + 0u] = 0u;
            grids[g * 3u + 1u] = 0u;
            grids[g * 3u + 2u] = 0u;
        }
    }
}

// Batched verify cache check (1 TG x 256 threads): runs right after route_group_b.
// Reads active experts from b_active[0..nact-1] (nact = b_active[128]).
kernel void spec_check_cache_b(device const uint *active [[buffer(0)]],
                               device const int *gpu_slot_of [[buffer(1)]],
                               device SpecMiss *miss [[buffer(2)]],
                               device uint *grids [[buffer(3)]],
                               device uint *hit_mask [[buffer(4)]],
                               constant SpecCheckP &p [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    // Two flags: thread 0 may set tg_miss before slower threads have read tg_done. With one flag those threads returned
    // without clearing their share of the grids, and later visits ran on after the miss and overwrote this one's routing.
    threadgroup uint tg_done, tg_miss;
    if (tid == 0u) tg_done = miss->missed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_done != 0u) return;
    if (tid == 0u) {
        uint nact = min(active[128], 128u);
        uint any_miss = 0u;
        device const int *sm = gpu_slot_of + p.layer * 128u;
        for (uint k = 0u; k < nact; k++) if (sm[active[k]] < 0) { any_miss = 1u; break; }
        tg_miss = any_miss;
        if (any_miss) {
            miss->missed = 1u;
            miss->visit = p.visit;
            miss->layer = p.layer;
            miss->n_ids = nact;
        } else {
            uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
            for (uint k = 0u; k < nact; k++) {
                uint e = active[k], b = 1u << (e & 31u);
                if (e < 32u) m0 |= b; else if (e < 64u) m1 |= b; else if (e < 96u) m2 |= b; else m3 |= b;
            }
            device uint *hm = hit_mask + p.visit * 4u;
            hm[0] = m0; hm[1] = m1; hm[2] = m2; hm[3] = m3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_miss != 0u) {
        uint total = miss->total_disps;
        for (uint g = p.gate_from + tid; g < total; g += 256u) {
            grids[g * 3u + 0u] = 0u;
            grids[g * 3u + 1u] = 0u;
            grids[g * 3u + 2u] = 0u;
        }
    }
}

// ------------------------------------------------------------------ ANE Prefill Helpers (FP16 dynamic-weight matmul)
struct AneWSeg { ulong w_off; uint row0; uint rows; };
struct AneQuantWP {
    AneWSeg seg[8];
    uint nseg;
    uint cols;
    uint w_stride_h;
    uint s_stride_h;
    uint total_rows;
    uint pad1;
};

template <uint FMT>
kernel void ane_pack_w_fp16_rp_t(device const char *Rp [[buffer(0)]],
                                 device half *w_out [[buffer(1)]],
                                 constant AneQuantWP &p [[buffer(2)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    if (tg >= p.total_rows) return;
    ulong seg_off = ~0ul;
    uint local_row = 0;
    for (uint s = 0; s < p.nseg; s++) {
        if (tg >= p.seg[s].row0 && tg < p.seg[s].row0 + p.seg[s].rows) {
            seg_off = p.seg[s].w_off;
            local_row = tg - p.seg[s].row0;
            break;
        }
    }
    device half4 *wo4 = (device half4 *)(w_out + ulong(tg) * p.w_stride_h);
    if (seg_off == ~0ul) {
        for (uint c4 = tid; c4 < (p.cols >> 2); c4 += 128u) wo4[c4] = half4(0.h);
        return;
    }
    const uint nst = p.cols >> 8;
    const uint rt = local_row >> 2, rr = local_row & 3u;
    const uint nln = nst * 32u;
    for (uint idx = tid; idx < nln; idx += 128u) {
        uint st = idx >> 5, ln = idx & 31u, bl = ln >> 2;
        uint c4 = (st * 256u + ln * 8u) >> 2;
        float4 f0, f1;
        if (FMT == 0u) {
            device const q8_step4 *tl = (device const q8_step4 *)(Rp + seg_off) + ulong(rt) * nst + st;
            float d = float(tl->d[rr][bl]);
            uint2 q = tl->q[rr][ln];
            f0 = float4(as_type<char4>(q.x)) * d;
            f1 = float4(as_type<char4>(q.y)) * d;
        } else if (FMT == 1u) {
            device const q6_step4 *tl = (device const q6_step4 *)(Rp + seg_off) + ulong(rt) * nst + st;
            float d = float(tl->d[rr][bl]);
            q6_unpack8(tl->qlo[rr][ln], uint(tl->qhi[rr][ln]), f0, f1);
            f0 *= d; f1 *= d;
        } else if (FMT == 2u) {
            device const q4_step4 *tl = (device const q4_step4 *)(Rp + seg_off) + ulong(rt) * nst + st;
            float d = float(tl->d[rr][bl]), mn = float(tl->m[rr][bl]);
            uint qa = tl->q[rr][ln];
            f0 = float4(float(qa & 0xFu), float((qa >> 4) & 0xFu), float((qa >> 8) & 0xFu), float((qa >> 12) & 0xFu)) * d + mn;
            f1 = float4(float((qa >> 16) & 0xFu), float((qa >> 20) & 0xFu), float((qa >> 24) & 0xFu), float(qa >> 28)) * d + mn;
        } else {
            device const q3_step4 *tl = (device const q3_step4 *)(Rp + seg_off) + ulong(rt) * nst + st;
            float d = float(tl->d[rr][bl]), mn = float(tl->m[rr][bl]);
            q3_unpack8(uint(tl->ql[rr][ln]), uint(tl->qh[rr][ln]), f0, f1);
            f0 = f0 * d + mn; f1 = f1 * d + mn;
        }
        wo4[c4] = half4(f0);
        wo4[c4 + 1u] = half4(f1);
    }
}
template [[host_name("ane_pack_w_fp16_rp_q8")]] kernel void ane_pack_w_fp16_rp_t<0u>(device const char *, device half *, constant AneQuantWP &, uint, uint);
template [[host_name("ane_pack_w_fp16_rp_q6")]] kernel void ane_pack_w_fp16_rp_t<1u>(device const char *, device half *, constant AneQuantWP &, uint, uint);
template [[host_name("ane_pack_w_fp16_rp_q4")]] kernel void ane_pack_w_fp16_rp_t<2u>(device const char *, device half *, constant AneQuantWP &, uint, uint);
template [[host_name("ane_pack_w_fp16_rp_q3")]] kernel void ane_pack_w_fp16_rp_t<3u>(device const char *, device half *, constant AneQuantWP &, uint, uint);

struct AneQuantXP { uint L; uint N; uint K; uint x_ts; uint x_stride_h; uint pad; };

kernel void ane_pack_x_fp16_t(device const float *x [[buffer(0)]],
                              device half *x_out [[buffer(1)]],
                              constant AneQuantXP &p [[buffer(2)]],
                              uint2 tgp [[threadgroup_position_in_grid]],
                              uint2 tid2 [[thread_position_in_threadgroup]]) {
    threadgroup half tile[32][33];
    uint t0 = tgp.x * 32u, k0 = tgp.y * 32u;
    for (uint j = 0; j < 32u; j += 8u) {
        uint t = t0 + tid2.y + j;
        uint k = k0 + tid2.x;
        tile[tid2.x][tid2.y + j] = (t < p.L && k < p.K) ? half(x[ulong(t) * p.x_ts + k]) : 0.h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 32u; j += 8u) {
        uint k = k0 + tid2.y + j;
        uint t = t0 + tid2.x;
        if (k < p.K && t < p.N) x_out[ulong(k) * p.x_stride_h + t] = tile[tid2.y + j][tid2.x];
    }
}

struct AneScatterP { uint M; uint L; uint y_stride_h; uint y_ts; uint mode; uint pad; };

kernel void ane_scatter_y(device const half *y_in [[buffer(0)]],
                          device float *y_out [[buffer(1)]],
                          constant AneScatterP &p [[buffer(2)]],
                          uint2 tgp [[threadgroup_position_in_grid]],
                          uint2 tid2 [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    uint r0 = tgp.x * 32u, t0 = tgp.y * 32u;
    for (uint j = 0; j < 32u; j += 8u) {
        uint r = r0 + tid2.y + j;
        uint t = t0 + tid2.x;
        tile[tid2.x][tid2.y + j] = (r < p.M && t < p.L) ? float(y_in[ulong(r) * p.y_stride_h + t]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 32u; j += 8u) {
        uint t = t0 + tid2.y + j;
        uint r = r0 + tid2.x;
        if (t >= p.L || r >= p.M) continue;
        uint dst = r;
        if (p.mode >= 1u) {
            // Remap ANE packed layout [q/rel/gate/sink(6552), k(1024), dk(32), v(1024), dv(32)]
            // into Inkling P_END layout [q/rel/gate/sink(6552), k(1024), v(1024), dk(32), dv(32)].
            if (r >= 7576u && r < 7608u) {
                if (p.mode == 1u) continue;
                dst = 8600u + (r - 7576u);
            } else if (r >= 7608u && r < 8632u) {
                dst = 7576u + (r - 7608u);
            } else if (r >= 8632u) {
                if (p.mode == 1u) continue;
                dst = 8632u + (r - 8632u);
            }
        }
        y_out[ulong(t) * p.y_ts + dst] = tile[tid2.y + j][tid2.x];
    }
}

// Per-row symmetric INT8 weight packer for A18 Pro ANE W8A16 dense prefill (scale = (amax/127)*64 matching MIL dequantize 1/64).
template <uint FMT>
kernel void ane_pack_w_i8_rp_t(device const char *Rp [[buffer(0)]],
                               device char *w_out [[buffer(1)]],
                               device half *s_out [[buffer(2)]],
                               constant AneQuantWP &p [[buffer(3)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= p.total_rows) return;
    uint tid = sg * 32u + lane;
    ulong seg_off = ~0ul;
    uint local_row = 0;
    for (uint s = 0; s < p.nseg; s++) {
        if (tg >= p.seg[s].row0 && tg < p.seg[s].row0 + p.seg[s].rows) {
            seg_off = p.seg[s].w_off;
            local_row = tg - p.seg[s].row0;
            break;
        }
    }
    device char4 *wo4 = (device char4 *)(w_out + ulong(tg) * p.w_stride_h);
    if (seg_off == ~0ul) {
        for (uint c4 = tid; c4 < (p.cols >> 2); c4 += 128u) wo4[c4] = char4(0);
        if (tid == 0u) s_out[ulong(tg) * p.s_stride_h] = 0.h;
        return;
    }
    threadgroup float row_buf[3072];
    threadgroup float sg_max[4];
    const uint nst = p.cols >> 8;
    const uint rt = local_row >> 2, rr = local_row & 3u;
    const uint nln = nst * 32u;
    float amax = 0.0f;
    for (uint idx = tid; idx < nln; idx += 128u) {
        uint st = idx >> 5, ln = idx & 31u, bl = ln >> 2;
        uint c0 = st * 256u + ln * 8u;
        float4 f0, f1;
        if (FMT == 0u) {
            device const q8_step4 *tl = (device const q8_step4 *)(Rp + seg_off) + ulong(rt) * nst + st;
            float d = float(tl->d[rr][bl]);
            uint2 q = tl->q[rr][ln];
            f0 = float4(as_type<char4>(q.x)) * d;
            f1 = float4(as_type<char4>(q.y)) * d;
        } else if (FMT == 1u) {
            device const q6_step4 *tl = (device const q6_step4 *)(Rp + seg_off) + ulong(rt) * nst + st;
            float d = float(tl->d[rr][bl]);
            q6_unpack8(tl->qlo[rr][ln], uint(tl->qhi[rr][ln]), f0, f1);
            f0 *= d; f1 *= d;
        } else if (FMT == 2u) {
            device const q4_step4 *tl = (device const q4_step4 *)(Rp + seg_off) + ulong(rt) * nst + st;
            float d = float(tl->d[rr][bl]), mn = float(tl->m[rr][bl]);
            uint qa = tl->q[rr][ln];
            f0 = float4(float(qa & 0xFu), float((qa >> 4) & 0xFu), float((qa >> 8) & 0xFu), float((qa >> 12) & 0xFu)) * d + mn;
            f1 = float4(float((qa >> 16) & 0xFu), float((qa >> 20) & 0xFu), float((qa >> 24) & 0xFu), float(qa >> 28)) * d + mn;
        } else {
            device const q3_step4 *tl = (device const q3_step4 *)(Rp + seg_off) + ulong(rt) * nst + st;
            float d = float(tl->d[rr][bl]), mn = float(tl->m[rr][bl]);
            q3_unpack8(uint(tl->ql[rr][ln]), uint(tl->qh[rr][ln]), f0, f1);
            f0 = f0 * d + mn; f1 = f1 * d + mn;
        }
        *(threadgroup float4 *)(row_buf + c0) = f0;
        *(threadgroup float4 *)(row_buf + c0 + 4u) = f1;
        float4 a4 = max(abs(f0), abs(f1));
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) sg_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float inv_sc = rmax > 1e-12f ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) s_out[ulong(tg) * p.s_stride_h] = half((rmax > 1e-12f ? (rmax / 127.0f) : 0.0f) * 64.0f);
    for (uint c4 = tid; c4 < (p.cols >> 2); c4 += 128u) {
        float4 v = *(threadgroup float4 *)(row_buf + (c4 << 2));
        float4 q = clamp(rint(v * inv_sc), -127.0f, 127.0f);
        wo4[c4] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
}
template [[host_name("ane_pack_w_i8_rp_q8")]] kernel void ane_pack_w_i8_rp_t<0u>(device const char *, device char *, device half *, constant AneQuantWP &, uint, uint, uint);
template [[host_name("ane_pack_w_i8_rp_q6")]] kernel void ane_pack_w_i8_rp_t<1u>(device const char *, device char *, device half *, constant AneQuantWP &, uint, uint, uint);
template [[host_name("ane_pack_w_i8_rp_q4")]] kernel void ane_pack_w_i8_rp_t<2u>(device const char *, device char *, device half *, constant AneQuantWP &, uint, uint, uint);
template [[host_name("ane_pack_w_i8_rp_q3")]] kernel void ane_pack_w_i8_rp_t<3u>(device const char *, device char *, device half *, constant AneQuantWP &, uint, uint, uint);

// Concurrent Hybrid GPU+ANE MoE Prefill kernels (W8A16 expert weight packing + gather/scatter).
struct AneMoePackWP { uint eid; uint use_map; uint w_stride_b; uint s_stride_h; ulong expert_stride; };

kernel void ane_pack_moe_gu_iq2_rp(device const char *W [[buffer(0)]],
                                   constant uint *slot_map [[buffer(1)]],
                                   device char *w_out [[buffer(2)]],
                                   device half *s_out [[buffer(3)]],
                                   constant AneMoePackWP &p [[buffer(4)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= 2u * 1152u) return;
    uint tid = sg * 32u + lane;
    uint j2 = (tg >= 1152u ? (tg - 1152u) : tg) >> 1;
    uint r = (tg >= 1152u ? 2u : 0u) + (tg & 1u);
    device const char *We = W + ulong(p.use_map ? slot_map[p.eid] : p.eid) * p.expert_stride;
    device const iq2_unit4 *u4 = (device const iq2_unit4 *)We + j2;
    threadgroup float row_buf[2304];
    threadgroup float sg_max[4];
    float amax = 0.0f;
    for (uint idx = tid; idx < 288u; idx += 128u) {
        uint sb = idx >> 5, ln = idx & 31u, ib32 = ln >> 2, l = ln & 3u;
        float d = float(u4->d[sb][r]);
        uint2 qr = u4->q[sb][r][ib32];
        float db = d * (0.5f + float(qr.y >> 28)) * 0.25f;
        float4 w0, w1;
        iq2_unpack8(qr.x, qr.y, l, w0, w1);
        w0 *= db; w1 *= db;
        uint c0 = sb * 256u + ln * 8u;
        *(threadgroup float4 *)(row_buf + c0) = w0;
        *(threadgroup float4 *)(row_buf + c0 + 4u) = w1;
        float4 a4 = max(abs(w0), abs(w1));
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) sg_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float inv_sc = rmax > 1e-12f ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) s_out[ulong(tg) * p.s_stride_h] = half((rmax > 1e-12f ? (rmax / 127.0f) : 0.0f) * 64.0f);
    device char4 *wo4 = (device char4 *)(w_out + ulong(tg) * p.w_stride_b);
    for (uint c4 = tid; c4 < 576u; c4 += 128u) {
        float4 v = *(threadgroup float4 *)(row_buf + (c4 << 2));
        float4 q = clamp(rint(v * inv_sc), -127.0f, 127.0f);
        wo4[c4] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
}

kernel void ane_pack_moe_dn_q2_rp(device const char *W [[buffer(0)]],
                                  constant uint *slot_map [[buffer(1)]],
                                  device char *w_out [[buffer(2)]],
                                  device half *s_out [[buffer(3)]],
                                  constant AneMoePackWP &p [[buffer(4)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= H) return;
    uint tid = sg * 32u + lane;
    uint rr = tg & 1u;
    device const char *We = W + ulong(p.use_map ? slot_map[p.eid] : p.eid) * p.expert_stride;
    device const q2_unit2 *u2 = (device const q2_unit2 *)We + (tg >> 1);
    threadgroup float row_buf[1152];
    threadgroup float sg_max[4];
    float amax = 0.0f;
    for (uint idx = tid; idx < 288u; idx += 128u) {
        uint pp = idx >> 5, ln = idx & 31u, half_ = ln >> 4, b = ln & 15u;
        float d = float(u2->d[pp][half_ * 2u + rr]);
        uint q8 = (u2->q[pp][b] >> (half_ * 16u + rr * 8u)) & 0xFFu;
        float4 w = q2_unpack4(q8) * d;
        uint c0 = (pp * 2u + half_) * 64u + b * 4u;
        *(threadgroup float4 *)(row_buf + c0) = w;
        float4 a4 = abs(w);
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) sg_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float inv_sc = rmax > 1e-12f ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) s_out[ulong(tg) * p.s_stride_h] = half((rmax > 1e-12f ? (rmax / 127.0f) : 0.0f) * 64.0f);
    device char4 *wo4 = (device char4 *)(w_out + ulong(tg) * p.w_stride_b);
    for (uint c4 = tid; c4 < 288u; c4 += 128u) {
        float4 v = *(threadgroup float4 *)(row_buf + (c4 << 2));
        float4 q = clamp(rint(v * inv_sc), -127.0f, 127.0f);
        wo4[c4] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
}

kernel void ane_pack_moe_dn_iq4_rp(device const char *W [[buffer(0)]],
                                   constant uint *slot_map [[buffer(1)]],
                                   device char *w_out [[buffer(2)]],
                                   device half *s_out [[buffer(3)]],
                                   constant AneMoePackWP &p [[buffer(4)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= H) return;
    uint tid = sg * 32u + lane;
    uint rr = tg & 1u;
    device const char *We = W + ulong(p.use_map ? slot_map[p.eid] : p.eid) * p.expert_stride;
    device const iq4nl_unit2 *u2 = (device const iq4nl_unit2 *)We + (tg >> 1);
    threadgroup float row_buf[1152];
    threadgroup float sg_max[4];
    float amax = 0.0f;
    for (uint idx = tid; idx < 144u; idx += 128u) {
        uint ib = idx >> 2, part = idx & 3u;
        float d = float(u2->d[ib][rr]);
        uint q32 = u2->q[ib][part][rr];
        uchar4 q = as_type<uchar4>(q32);
        float4 lo = float4(kvalues_iq4nl[q.x & 0xF], kvalues_iq4nl[q.y & 0xF], kvalues_iq4nl[q.z & 0xF], kvalues_iq4nl[q.w & 0xF]) * d;
        float4 hi = float4(kvalues_iq4nl[q.x >> 4],  kvalues_iq4nl[q.y >> 4],  kvalues_iq4nl[q.z >> 4],  kvalues_iq4nl[q.w >> 4]) * d;
        *(threadgroup float4 *)(row_buf + ib * 32u + part * 4u) = lo;
        *(threadgroup float4 *)(row_buf + ib * 32u + 16u + part * 4u) = hi;
        float4 a4 = max(abs(lo), abs(hi));
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) sg_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float inv_sc = rmax > 1e-12f ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) s_out[ulong(tg) * p.s_stride_h] = half((rmax > 1e-12f ? (rmax / 127.0f) : 0.0f) * 64.0f);
    device char4 *wo4 = (device char4 *)(w_out + ulong(tg) * p.w_stride_b);
    for (uint c4 = tid; c4 < 288u; c4 += 128u) {
        float4 v = *(threadgroup float4 *)(row_buf + (c4 << 2));
        float4 q = clamp(rint(v * inv_sc), -127.0f, 127.0f);
        wo4[c4] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
}

// Pack TQ1_5 gate/up expert weights into W8A16 IOSurface (stays in FWHT-128 rotated domain matching rotated p_y).
kernel void ane_pack_moe_gu_tq15_rp(device const char *W [[buffer(0)]],
                                    constant uint *slot_map [[buffer(1)]],
                                    device char *w_out [[buffer(2)]],
                                    device half *s_out [[buffer(3)]],
                                    constant AneMoePackWP &p [[buffer(4)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= 2u * 1152u) return;
    uint tid = sg * 32u + lane;
    uint j2 = (tg >= 1152u ? (tg - 1152u) : tg) >> 1;
    uint r = (tg >= 1152u ? 2u : 0u) + (tg & 1u);
    device const char *We = W + ulong(p.use_map ? slot_map[p.eid] : p.eid) * p.expert_stride;
    device const tq15_gu_unit4 *u4 = (device const tq15_gu_unit4 *)We + j2;
    threadgroup float row_buf[2304];
    threadgroup uint tg_lut[512];
    threadgroup float sg_max[4];
    ushort2 lu0 = TQ15_LUT_U16[tid], lu1 = TQ15_LUT_U16[tid + 128u];
    uint pk0 = uint(lu0.x) | (uint(lu0.y) << 16);
    uint pk1 = uint(lu1.x) | (uint(lu1.y) << 16);
    tg_lut[tid] = pk0; tg_lut[tid + 256u] = pk0 ^ 0x80008000u;
    tg_lut[tid + 128u] = pk1; tg_lut[tid + 384u] = pk1 ^ 0x80008000u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const tq15_lane tl(lane);
    float amax = 0.0f;
    for (uint sb = sg; sb < 18u; sb += 4u) {
        float d = float(u4->d[sb][r]);
        uint win12 = tq15_code(u4->b[sb], r, tl);
        float4 w = float4(tq15_unpack4_tg512(tg_lut, win12)) * d;
        *(threadgroup float4 *)(row_buf + sb * 128u + lane * 4u) = w;
        float4 a4 = abs(w);
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) sg_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float inv_sc = rmax > 1e-12f ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) s_out[ulong(tg) * p.s_stride_h] = half((rmax > 1e-12f ? (rmax / 127.0f) : 0.0f) * 64.0f);
    device char4 *wo4 = (device char4 *)(w_out + ulong(tg) * p.w_stride_b);
    for (uint c4 = tid; c4 < 576u; c4 += 128u) {
        float4 v = *(threadgroup float4 *)(row_buf + (c4 << 2));
        float4 q = clamp(rint(v * inv_sc), -127.0f, 127.0f);
        wo4[c4] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
}

// Pack TQ1_5 down expert weights into W8A16 IOSurface, applying inverse FWHT-128 in registers
// so fused ANE SwiGLU activations (in standard unrotated space) multiply exact W_dn = W_dn_rot @ H_128.
kernel void ane_pack_moe_dn_tq15_rp(device const char *W [[buffer(0)]],
                                    constant uint *slot_map [[buffer(1)]],
                                    device char *w_out [[buffer(2)]],
                                    device half *s_out [[buffer(3)]],
                                    constant AneMoePackWP &p [[buffer(4)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= H) return;
    uint tid = sg * 32u + lane;
    uint r = tg & 3u;
    device const char *We = W + ulong(p.use_map ? slot_map[p.eid] : p.eid) * p.expert_stride;
    device const tq15_dn_unit4 *u4 = (device const tq15_dn_unit4 *)We + (tg >> 2);
    threadgroup float row_buf[1152];
    threadgroup uint tg_lut[512];
    threadgroup float sg_max[4];
    ushort2 lu0 = TQ15_LUT_U16[tid], lu1 = TQ15_LUT_U16[tid + 128u];
    uint pk0 = uint(lu0.x) | (uint(lu0.y) << 16);
    uint pk1 = uint(lu1.x) | (uint(lu1.y) << 16);
    tg_lut[tid] = pk0; tg_lut[tid + 256u] = pk0 ^ 0x80008000u;
    tg_lut[tid + 128u] = pk1; tg_lut[tid + 384u] = pk1 ^ 0x80008000u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const tq15_lane tl(lane);
    float amax = 0.0f;
    for (uint sb = sg; sb < 9u; sb += 4u) {
        float d = float(u4->d[sb][r]);
        uint win12 = tq15_code(u4->b[sb], r, tl);
        float4 w_rot = float4(tq15_unpack4_tg512(tg_lut, win12)) * d;
        float4 w = fwht128_sg(w_rot, lane);
        *(threadgroup float4 *)(row_buf + sb * 128u + lane * 4u) = w;
        float4 a4 = abs(w);
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) sg_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float inv_sc = rmax > 1e-12f ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) s_out[ulong(tg) * p.s_stride_h] = half((rmax > 1e-12f ? (rmax / 127.0f) : 0.0f) * 64.0f);
    device char4 *wo4 = (device char4 *)(w_out + ulong(tg) * p.w_stride_b);
    for (uint c4 = tid; c4 < 288u; c4 += 128u) {
        float4 v = *(threadgroup float4 *)(row_buf + (c4 << 2));
        float4 q = clamp(rint(v * inv_sc), -127.0f, 127.0f);
        wo4[c4] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
}

// The same for XOR codes. Gate/up stays rotated: ane_pack_moe_x_xor applies the column scales and the rotation to the inputs instead,
// and a row's largest weight follows from its largest scale. Down's inputs only exist inside the ANE graph, so its weights are
// written out plain. A threadgroup writes one unit, four rows.
#ifdef INK_XOR_GU
#define XOR_PACK_ARGS device const char *W [[buffer(0)]], constant uint *slot_map [[buffer(1)]], device char *w_out [[buffer(2)]], \
    device half *s_out [[buffer(3)]], constant AneMoePackWP &p [[buffer(4)]], uint r4 [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <uint CODE>
inline void ane_pack_gu(device const xor_unit<CODE, 18u> &u, device char *w_out, device half *s_out, constant AneMoePackWP &p, uint r4, uint sg, uint lane) {
    constexpr bool three = xor_code<CODE>::PLANES == 3u;
    constexpr float most = three ? 1.505f : 1.34f;
    const uint j = r4 * 2u;
    const uint4 rows(j, j + 1u, 1152u + j, 1153u + j);
    const float4 top = float4(simd_max(lane < 18u ? u.d[lane] : uchar4(0)));
    if (sg == 0u && lane < 4u) s_out[ulong(rows[lane]) * p.s_stride_h] = half(exp2(top[lane] * 0.0625f - 12.f) * (most / 127.f * 64.f));
    for (uint sb = sg; sb < 18u; sb += 6u) {
        uint4 w[4u * xor_code<CODE>::PLANES];
        xor_code<CODE>::unpack(u.b[sb], w);
        // With two signs a weight is +-0.86 +-0.48 times its block's scale, so 1.34 or 0.38 of it. With three, 1.505, 1.035, 0.565 or 0.095.
        const float4 f = exp2((float4(u.d[sb]) - top) * 0.0625f);
        const short4 same = short4(rint(f * 127.f)), diff = short4(rint(f * (three ? 127.f * 0.565f / 1.505f : 127.f * 0.38f / 1.34f)));
        const short4 same2 = short4(rint(f * (127.f * 1.035f / 1.505f))), diff2 = short4(rint(f * (127.f * 0.095f / 1.505f)));
        #pragma unroll
        for (uint r = 0; r < 4u; r++) {
            uint4 big = (uint4(w[0][r], w[1][r], w[2][r], w[3][r]) >> lane) & 1u, small = (uint4(w[4][r], w[5][r], w[6][r], w[7][r]) >> lane) & 1u;
            short4 v = select(short4(diff[r]), short4(same[r]), big == small);
            if (three) {
                constexpr uint z = 4u * (xor_code<CODE>::PLANES - 1u);
                uint4 last = (uint4(w[z][r], w[z + 1u][r], w[z + 2u][r], w[z + 3u][r]) >> lane) & 1u;
                v = select(select(short4(diff2[r]), short4(same2[r]), big == small), v, big == last);
            }
            ((device char4 *)(w_out + ulong(rows[r]) * p.w_stride_b))[sb * 32u + lane] = char4(select(-v, v, big != 0u));
        }
    }
}
kernel void ane_pack_moe_gu_xor(XOR_PACK_ARGS) {   // 576 threadgroups of 192
    XOR_WE(p.eid, p.use_map != 0u)
    XOR_CODE(INK_XOR_GU, ane_pack_gu<CODE>(xor_at<CODE, 18u>(We, r4), w_out, s_out, p, r4, sg, lane);)
}
// fwht128_sg without its final 1 / sqrt(128). Inputs up to 1.505 stay below 193.
inline half4 fwht128_half(half4 v, uint lane) {
    half a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v = half4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (uint m = 1u; m <= 16u; m <<= 1) {
        half4 o = simd_shuffle_xor(v, ushort(m));
        v = (lane & m) ? (o - v) : (v + o);
    }
    return v;
}
template <uint CODE>
inline void ane_pack_dn(device const xor_unit<CODE, 9u> &u, device const uchar4 *cols, threadgroup half4 *buf, threadgroup half4 *sg_max,
                        device char *w_out, device half *s_out, constant AneMoePackWP &p, uint r4, uint sg, uint lane) {
    constexpr bool three = xor_code<CODE>::PLANES == 3u;
    // Relative to the row's largest scale everything fits in half.
    const float4 base = float4(simd_max(lane < 9u ? u.d[lane] : uchar4(0)));
    half4 top = 0.h;
    for (uint sb = sg; sb < 9u; sb += 3u) {
        uint4 w[4u * xor_code<CODE>::PLANES];
        xor_code<CODE>::unpack(u.b[sb], w);
        const half4 f = half4(exp2((float4(u.d[sb]) - base) * 0.0625f));
        const half4 c = half4(exp2(float4(cols[sb * 32u + lane]) * (1.f / 63.75f) - 2.f) * 0.08838834764831845f);
        #pragma unroll
        for (uint r = 0; r < 4u; r++) {
            bool4 big = bool4((uint4(w[0][r], w[1][r], w[2][r], w[3][r]) >> lane) & 1u), small = bool4((uint4(w[4][r], w[5][r], w[6][r], w[7][r]) >> lane) & 1u);
            half4 v = three ? select(half4(-0.80h), half4(0.80h), big) + select(half4(-0.47h), half4(0.47h), small)
                            : select(half4(-0.86h), half4(0.86h), big) + select(half4(-0.48h), half4(0.48h), small);
            if (three) {
                constexpr uint z = 4u * (xor_code<CODE>::PLANES - 1u);
                v += select(half4(-0.235h), half4(0.235h), bool4((uint4(w[z][r], w[z + 1u][r], w[z + 2u][r], w[z + 3u][r]) >> lane) & 1u));
            }
            v = fwht128_half(v, lane) * (c * f[r]);
            half4 a = abs(v);
            buf[(r * 9u + sb) * 32u + lane] = v;
            top[r] = max(top[r], max(max(a.x, a.y), max(a.z, a.w)));
        }
    }
    top = simd_max(top);
    if (lane == 0u) sg_max[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = max(max(sg_max[0], sg_max[1]), max(sg_max[2], half4(1e-3h)));
    const half4 inv = 127.h / top;
    #pragma unroll
    for (uint r = 0; r < 4u; r++) {
        const ulong row = r4 * 4u + r;
        if (sg == 0u && lane == 0u) s_out[row * p.s_stride_h] = half(float(top[r]) * exp2(base[r] * 0.0625f - 12.f) * (64.f / 127.f));
        device char4 *o = (device char4 *)(w_out + row * p.w_stride_b);
        for (uint i = sg * 32u + lane; i < 288u; i += 96u) o[i] = char4(clamp(rint(buf[r * 288u + i] * inv[r]), -127.h, 127.h));
    }
}
kernel void ane_pack_moe_dn_xor(XOR_PACK_ARGS) {   // 576 threadgroups of 96
    threadgroup half4 buf[4u * 9u * 32u], sg_max[3];
    XOR_WE(p.eid, p.use_map != 0u)
    device const uchar4 *cols = XOR_COLS(INK_XOR_DN, 9u);
    XOR_CODE(INK_XOR_DN, ane_pack_dn<CODE>(xor_at<CODE, 9u>(We, r4), cols, buf, sg_max, w_out, s_out, p, r4, sg, lane);)
}
#undef XOR_PACK_ARGS
#endif

struct AneMoeXP { uint eid; uint s0; uint cnt; uint N; uint B; uint x_ts; uint stride_h; uint zs; uint wrap; };

kernel void ane_pack_moe_x_fp16(device const float *x [[buffer(0)]],
                                device const uint *lists [[buffer(1)]],
                                device half *x_out [[buffer(2)]],
                                constant AneMoeXP &p [[buffer(3)]],
                                uint2 tgp [[threadgroup_position_in_grid]],
                                uint2 tid2 [[thread_position_in_threadgroup]]) {
    threadgroup half tile[32][33];
    uint t0 = tgp.x * 32u, k0 = tgp.y * 32u;
    for (uint j = 0; j < 32u; j += 8u) {
        uint t = t0 + tid2.y + j;
        uint k = k0 + tid2.x;
        half v = 0.h;
        if (t < p.cnt && k < H) {
            uint tok = lists[p.eid * p.B + p.s0 + t] >> 3;
            v = half(x[ulong(tok) * p.x_ts + k]);
        }
        tile[tid2.x][tid2.y + j] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 32u; j += 8u) {
        uint k = k0 + tid2.y + j;
        uint t = t0 + tid2.x;
        if (k < H && t < p.N) x_out[ulong(k) * p.stride_h + t] = tile[tid2.y + j][tid2.x];
    }
}

#ifdef INK_XOR_GU
// The same for ane_pack_moe_gu_xor: one expert's column scales and the rotation, 32 tokens by 128 values a threadgroup of 256.
kernel void ane_pack_moe_x_xor(device const float *x [[buffer(0)]], device const uint *lists [[buffer(1)]], device half *x_out [[buffer(2)]],
                               constant AneMoeXP &p [[buffer(3)]], device const char *We [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 tile[128][8];
    const uint sb = tgp.y, t0 = tgp.x * 32u;
#ifdef INK_XOR_MIX
    device const uchar4 *cols = (device const uchar4 *)We;   // bound where the scales are
#else
    device const uchar4 *cols = xor_cols<INK_XOR_GU, 18u>(We);
#endif
    const float4 c = exp2(float4(cols[sb * 32u + lane]) * (1.f / 63.75f) - 2.f);
    for (uint j = sg; j < 32u; j += 8u) {
        half4 v = 0.h;
        if (t0 + j < p.cnt) {
            uint tok = lists[p.eid * p.B + p.s0 + t0 + j] >> 3;
            v = half4(fwht128_sg(((device const float4 *)(x + moe_xoff(tok, p.x_ts, p.wrap)))[sb * 32u + lane] * c, lane));
        }
        #pragma unroll
        for (uint k = 0; k < 4u; k++) ((threadgroup half *)tile[lane * 4u + k])[j] = v[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg * 32u + lane; i < 1024u; i += 256u)
        *(device half4 *)(x_out + ulong(sb * 128u + (i >> 3)) * p.stride_h + t0 + (i & 7u) * 4u) = tile[i >> 3][i & 7u];
}
#endif

kernel void ane_scatter_moe_z(device const half *y_in [[buffer(0)]],
                              device const uint *lists [[buffer(1)]],
                              device float *z_out [[buffer(2)]],
                              constant AneMoeXP &p [[buffer(3)]],
                              uint2 tgp [[threadgroup_position_in_grid]],
                              uint2 tid2 [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    uint r0 = tgp.x * 32u, t0 = tgp.y * 32u;
    for (uint j = 0; j < 32u; j += 8u) {
        uint r = r0 + tid2.y + j;
        uint t = t0 + tid2.x;
        tile[tid2.x][tid2.y + j] = (r < H && t < p.cnt) ? float(y_in[ulong(r) * p.stride_h + t]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 32u; j += 8u) {
        uint t = t0 + tid2.y + j;
        uint r = r0 + tid2.x;
        if (t < p.cnt && r < H) {
            uint asgn = lists[p.eid * p.B + p.s0 + t];
            z_out[moe_zrow(asgn, p.zs) * H + r] = tile[tid2.y + j][tid2.x];
        }
    }
}

)INKMETAL"
