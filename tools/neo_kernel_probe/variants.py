"""Writes variants.h for probe.mm: cut-down copies of the shipped kernels, and dense trellis kernels at 2-3 bits a weight."""
import re
src=open('../../Sources/Ink/ink_kernels_metal.h').read()
def kern(n):
    a=src.index('kernel void '+n+'('); return src[a:src.index('\n}',a)+3]
out='''
kernel void k_nop(device float *z [[buffer(0)]], uint t [[thread_position_in_grid]]) { if (t == 0) z[0] = 1.f; }
kernel void k_read(device const uint4 *w [[buffer(0)]], device uint4 *y [[buffer(1)]], uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  uint4 a = 0; for (uint i = 0; i < 8; i++) a ^= w[tg * 1024u + i * 128u + t]; if (all(a == 12345u)) y[t] = a; }
'''
b=kern('mvs_q3_rp')
out+=b.replace('mvs_q3_rp','mvs_q3_reuse').replace('ulong(local0 >> 2) * nst','ulong((local0 >> 2) & 15u) * nst')
t=b.replace('mvs_q3_rp','mvs_q3_touch')
t=re.sub(r'q3_dot8_h\((ql\d), (qh\d), float\((d\d)\), float\((m\d)\), hxa, hxb, sx\)',r'as_type<float>(((\1 ^ \2) & 0xFFFFu) | 0x3f000000u) + float(\3) + float(\4)',t)
out+=t

# Dense trellis kernels: K bits per two weights, LB-bit code window, NU units of four rows per input load.
def mk(name,K,LB,NU,SGS=8,look='pair'):
    hw=K*4; step=2*K; win=LB+K; rows=SGS*NU*4   # LB = bits per pair window
    return f'''//DENSE {name} {rows} {SGS*32}
struct {name}_u {{ half d[4]; ushort4 b[{hw}]; }};
kernel void {name}(device const char *Rp [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *y [[buffer(4)]], constant MVS &p [[buffer(8)]],
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  threadgroup uint lut[{1<<LB}]; threadgroup half4 sx[576]; uint tid = sg * 32u + lane;
  for (uint i = tid; i < {1<<LB}u; i += {SGS*32}u) lut[i] = as_type<uint>(TQ15_LUT_U16[i & 255u]) ^ ((i >> 8) * 0x10001u);
  for (uint sb = sg; sb < 18u; sb += {SGS}u) sx[sb * 32u + lane] = half4(fwht128_sg(x[sb * 32u + lane], lane));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint r0 = (tg * {SGS}u + sg) * {NU*4}u; if (r0 >= p.total_rows) return;
  uint bit = {step}u * (31u - lane), h0 = bit >> 4u, h1 = h0 == {hw-1}u ? 0u : h0 + 1u, sh = bit & 15u;
  device const {name}_u *u = (device const {name}_u *)Rp + (r0 >> 2u) * 18u;
  float4 acc[{NU}]; for (uint k = 0; k < {NU}u; k++) acc[k] = 0.f;
  for (uint sb = 0; sb < 18u; sb++) {{
    half4 xv = sx[sb * 32u + lane];
    #pragma unroll
    for (uint k = 0; k < {NU}u; k++) {{
      device const {name}_u &t = u[k * 18u + sb];
      uint4 c = (uint4(t.b[h0]) | (uint4(t.b[h1]) << 16u)) >> sh;
      uint4 a = (c >> {K}u) & {(1<<LB)-1}u, b = c & {(1<<LB)-1}u;
      half4 dd = *(device const half4 *)t.d;
      #define W4(i) half4(as_type<half2>(lut[a[i]]), as_type<half2>(lut[b[i]]))
      acc[k] += float4(dd) * float4(half4(dot(W4(0), xv), dot(W4(1), xv), dot(W4(2), xv), dot(W4(3), xv)));
      #undef W4
    }}
  }}
  for (uint k = 0; k < {NU}u; k++) {{ float4 v = simd_sum(acc[k]); if (lane < 4u && r0 + k * 4u < p.total_rows) y[r0 + k * 4u + lane] = v[lane]; }}
}}
'''
# The same with R rows interleaved per half-word. mode picks how a code is cut out of its two half-words.
def mr(name,R,SGS=8,TILES=1,mode='uint',K=6,LB=10):
    hw=K*4; step=2*K; G=R//4; rows=SGS*R*TILES
    if mode=='uint': idx='uint4 c = (uint4(q0) | (uint4(q1) << 16u)) >> sh; uint4 a = (c >> %du) & M, b = c & M;'%K
    if mode=='u16': idx='ushort4 b = ushort4((q0 >> s16) | ushort4(uint4(q1) << (16u - sh))) & ushort(M); ushort4 a = ushort4((uint4(q0) | (uint4(q1) << 16u)) >> (sh + %du)) & ushort(M);'%K
    if mode=='sel': idx='uint4 c = (uint4(q0) | (uint4(q1) << 16u)); uint4 a = extract_bits(c, sh + %du, %du), b = extract_bits(c, sh, %du);'%(K,LB,LB)
    lt='threadgroup half2 lut[%d];'%(1<<LB) if mode!='uint' else 'threadgroup uint lut[%d];'%(1<<LB)
    ini='lut[i] = as_type<half2>(as_type<uint>(TQ15_LUT_U16[i & 255u]) ^ ((i >> 8) * 0x10001u));' if mode!='uint' else 'lut[i] = as_type<uint>(TQ15_LUT_U16[i & 255u]) ^ ((i >> 8) * 0x10001u);'
    w4='half4(lut[a[i]], lut[b[i]])' if mode!='uint' else 'half4(as_type<half2>(lut[a[i]]), as_type<half2>(lut[b[i]]))'
    return f'''//DENSE {name} {rows} {SGS*32}
struct {name}_u {{ half4 d[{G}]; ushort4 b[{hw}][{G}]; }};
kernel void {name}(device const char *Rp [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *y [[buffer(4)]], constant MVS &p [[buffer(8)]],
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  {lt} threadgroup half4 sx[576]; uint tid = sg * 32u + lane;
  for (uint i = tid; i < {1<<LB}u; i += {SGS*32}u) {ini}
  for (uint sb = sg; sb < 18u; sb += {SGS}u) sx[sb * 32u + lane] = half4(fwht128_sg(x[sb * 32u + lane], lane));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint bit = {step}u * (31u - lane), h0 = bit >> 4u, h1 = h0 == {hw-1}u ? 0u : h0 + 1u, sh = bit & 15u; const uint M = {(1<<LB)-1}u; const ushort s16 = ushort(sh); (void)M; (void)s16;
  for (uint tl = 0; tl < {TILES}u; tl++) {{
  uint r0 = ((tg * {SGS}u + sg) * {TILES}u + tl) * {R}u; if (r0 >= p.total_rows) return;
  device const {name}_u *u = (device const {name}_u *)Rp + (r0 / {R}u) * 18u;
  float4 acc[{G}]; for (uint k = 0; k < {G}u; k++) acc[k] = 0.f;
  for (uint sb = 0; sb < 18u; sb++) {{
    half4 xv = sx[sb * 32u + lane]; device const {name}_u &t = u[sb];
    #pragma unroll
    for (uint k = 0; k < {G}u; k++) {{
      ushort4 q0 = t.b[h0][k], q1 = t.b[h1][k];
      {idx}
      #define W4(i) {w4}
      acc[k] += float4(t.d[k]) * float4(half4(dot(W4(0), xv), dot(W4(1), xv), dot(W4(2), xv), dot(W4(3), xv)));
      #undef W4
    }}
  }}
  for (uint k = 0; k < {G}u; k++) {{ float4 v = simd_sum(acc[k]); if (lane < 4u && r0 + k * 4u < p.total_rows) y[r0 + k * 4u + lane] = v[lane]; }}
  }}
}}
'''
extra=mk('t3_nu4',6,10,4)+mk('t3_nu2',6,10,2)+mk('t25_nu4',5,10,4)+mk('t25_S4_nu4',5,9,4)+mk('t2_nu4',4,9,4)
extra+=mr('t3_r8',8)+mr('t3_r16',16)+mr('t3_r8_u16',8,mode='u16')
# What limits the dense kernel, with rotated inputs. _reuse reads the same few units each time (arithmetic only), _touch reads
# without decoding (memory only). L_2bit is plain {-3,-1,1,3} codes, L_T2 a 2-bit trellis. Compare p10, which skips throttled runs.
def lim(name,mode='',SGS=8,NU=2,HW=24):
    rows=SGS*NU*4; twobit=mode.startswith('2bit'); cheap=mode=='nolut'
    idx = '((r0/4u) & 15u)' if mode.endswith('reuse') else '(r0/4u)'
    lutdef = '' if twobit or mode=='touch' or cheap else f"""threadgroup uint lut[1024]; for (uint i = sg*32u+lane; i < 1024u; i += {SGS*32}u) lut[i] = as_type<uint>(TQ15_LUT_U16[i & 255u]) ^ ((i >> 8) * 0x10001u); threadgroup_barrier(mem_flags::mem_threadgroup);"""
    if mode=='touch': body='acc[k] += float4((w.b[h0] ^ w.b[h1]) & 1u) + float4(w.d);'
    elif cheap: body='uint4 c = (uint4(w.b[h0]) | (uint4(w.b[h1]) << 16u)) >> sh; float4 d=float4(w.d); acc[k] += d * float4(half4(dot(half4(as_type<uchar4>(c.x)),xv),dot(half4(as_type<uchar4>(c.y)),xv),dot(half4(as_type<uchar4>(c.z)),xv),dot(half4(as_type<uchar4>(c.w)),xv)));'
    elif twobit: body="""uint4 c = uint4(w.b[lane >> 1] >> ((lane & 1u) * 8u)) & 255u; float4 d=float4(w.d); const half4 bs = half4(1027.h);
#define DD(q) dot(as_type<half4>(((ulong(q) * 0x0000040010004001ULL) & 0x0003000300030003ULL) | 0x6400640064006400ULL) - half4(1025.5h), xv)
 acc[k] += d * float4(half4(DD(c.x),DD(c.y),DD(c.z),DD(c.w)));
#undef DD
"""
    else: body='uint4 c = (uint4(w.b[h0]) | (uint4(w.b[h1]) << 16u)) >> sh; uint4 a = (c >> 6u) & 1023u, b = c & 1023u; float4 d=float4(w.d); half4 w0 = half4(as_type<half2>(lut[a.x]), as_type<half2>(lut[b.x])), w1 = half4(as_type<half2>(lut[a.y]), as_type<half2>(lut[b.y])), w2 = half4(as_type<half2>(lut[a.z]), as_type<half2>(lut[b.z])), w3 = half4(as_type<half2>(lut[a.w]), as_type<half2>(lut[b.w])); acc[k] += d * float4(half4(dot(w0,xv),dot(w1,xv),dot(w2,xv),dot(w3,xv)));'
    return f"""//DENSE {name} {rows} {SGS*32}
struct {name}_u {{ half4 d; ushort4 b[{HW}]; }};
kernel void {name}(device const char *Rp [[buffer(0)]], device const half4 *x [[buffer(1)]], device float *y [[buffer(4)]], constant MVS &p [[buffer(8)]],
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  {lutdef}
  uint r0 = (tg * {SGS}u + sg) * {NU*4}u; if (r0 >= p.total_rows) return;
  const uint bit = 12u * (31u - lane), h0 = bit >> 4u, h1 = h0 == 23u ? 0u : h0 + 1u, sh = bit & 15u;
  device const {name}_u *u = (device const {name}_u *)Rp + {idx} * 18u;
  float4 acc[{NU}]; for (uint k = 0; k < {NU}u; k++) acc[k] = 0.f;
  for (uint sb = 0; sb < 18u; sb++) {{ half4 xv = x[sb * 32u + lane];
    _Pragma("unroll") for (uint k = 0; k < {NU}u; k++) {{ device const {name}_u &w = u[k * 18u + sb]; {body} }} }}
  for (uint k = 0; k < {NU}u; k++) {{ float4 v = simd_sum(acc[k]); if (lane < 4u && r0 + k * 4u < p.total_rows) y[r0 + k * 4u + lane] = v[lane]; }}
}}
"""
def t2(name,SGS,NU,reuse=False):
    rows=SGS*NU*4; idx='((r0/4u) & 15u)' if reuse else '(r0/4u)'
    return f"""//DENSE {name} {rows} {SGS*32}
struct {name}_u {{ half4 d; ushort4 b[16]; }};
kernel void {name}(device const char *Rp [[buffer(0)]], device const half4 *x [[buffer(1)]], device float *y [[buffer(4)]], constant MVS &p [[buffer(8)]],
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  threadgroup uint lut[256]; for (uint i = sg*32u+lane; i < 256u; i += {SGS*32}u) lut[i] = as_type<uint>(TQ15_LUT_U16[i]); threadgroup_barrier(mem_flags::mem_threadgroup);
  uint r0 = (tg * {SGS}u + sg) * {NU*4}u; if (r0 >= p.total_rows) return;
  const uint bit = 8u * (31u - lane), h0 = bit >> 4u, h1 = (h0 + 1u) & 15u, sh = bit & 15u;
  device const {name}_u *u = (device const {name}_u *)Rp + {idx} * 18u;
  float4 acc[{NU}]; for (uint k = 0; k < {NU}u; k++) acc[k] = 0.f;
  for (uint sb = 0; sb < 18u; sb++) {{ half4 xv = x[sb * 32u + lane];
    _Pragma("unroll") for (uint k = 0; k < {NU}u; k++) {{ device const {name}_u &w = u[k * 18u + sb];
      uint4 c = (uint4(w.b[h0]) | (uint4(w.b[h1]) << 16u)) >> sh; uint4 a = (c >> 4u) & 255u, b = c & 255u; float4 d = float4(w.d);
      acc[k] += d * float4(half4(dot(half4(as_type<half2>(lut[a.x]), as_type<half2>(lut[b.x])),xv),dot(half4(as_type<half2>(lut[a.y]), as_type<half2>(lut[b.y])),xv),dot(half4(as_type<half2>(lut[a.z]), as_type<half2>(lut[b.z])),xv),dot(half4(as_type<half2>(lut[a.w]), as_type<half2>(lut[b.w])),xv))); }} }}
  for (uint k = 0; k < {NU}u; k++) {{ float4 v = simd_sum(acc[k]); if (lane < 4u && r0 + k * 4u < p.total_rows) y[r0 + k * 4u + lane] = v[lane]; }}
}}
"""
extra+=lim('L_t3')+lim('L_t3_reuse','reuse')+lim('L_t3_touch','touch')+lim('L_t3_nolut','nolut')+lim('L_2bit','2bit',8,2,16)+lim('L_2bit_reuse','2bitreuse',8,2,16)
extra+=t2('L_T2',8,2)+t2('L_T2_reuse',8,2,True)
dv=re.findall(r'//DENSE (\w+) (\d+) (\d+)',extra); mv=re.findall(r'//MOE (\w+) (\d) (\d+) (\d+) (\d+)',extra)
open('variants.h','w').write('static const string variants = '+'\n'.join('R"KKK('+(out+extra)[i:i+12000]+')KKK"' for i in range(0,len(out+extra),12000))+';\nstruct DV{string k;int rows,thr;}; static vector<DV> denseVariants={'+','.join('{"%s",%s,%s}'%v for v in dv)+'};\nstruct MV{string k;bool down;int gyMul,gyDiv,thr;}; static vector<MV> moeVariants={'+','.join('{"%s",%s,%s,%s,%s}'%v for v in mv)+'};\n')
