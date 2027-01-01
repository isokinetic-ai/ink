"""Metal expert kernels for XOR codes, complete with input scaling, rotation and rounding, for tools/neo_kernel_probe (append all_kernels()).

One thread computes four rows. A stored stream holds one bit per step; step t sits in word t % N, bit t / N, so a delay is another
word or a rotation. Weight v of step t is matched by an input word with the same order.
"""
def decode(K,V,P,mem,masks,down):
    nw=128//V//32; fld={b:(b,0) for b in range(K)}; sh=K; used=set(); L=[]
    for i,m in enumerate(mem):
        for d in range(m): fld[sh]=(i,d+1); sh+=1
    for v in range(V):
        for p in range(P):
            for w in range(nw):
                T=[]
                for b in [b for b in range(32) if masks[v*P+p]>>b&1]:
                    i,d=fld[b]; ix=w-d; r=0
                    while ix<0: ix+=nw; r+=1
                    used.add((i,ix,r)); T.append(f'q{i}_{ix}_{r}')
                L.append(f'uint4 w{p}{v*nw+w} = '+' ^ '.join(T)+';')
    return '\n      '.join([f'uint4 q{i}_{w}_{r} = '+(f'u.b[sb][{i*nw+w}]' if r==0 else f'rotate(uint4(u.b[sb][{i*nw+w}]), uint4({r}u))')+';' for i,w,r in sorted(used)]+L)
def kernel(name,down,K,V,P,mem,masks,bits,levels,thr=192,touch=False):
    SB=9 if down else 18; nb=bits[0]; SGS=thr//32; words=K*(128//V//32); C=SB*128
    acc=''
    for w in range(4):
        for b in range(nb):
            acc+=f'      {{ uint4 xb = xp[sb * {nb*4}u + {w*nb+b}u];'
            for p in range(P):
                if b>=nb-bits[p]: acc+=f' c{p} {"-" if b==nb-1 else "+"}= popcount(w{p}{w} & xb) << {b};'
            acc+=' }\n'
    tot=' + '.join(f'float4(as_type<int4>(c{p})) * {levels[p]}f' for p in range(P))
    body=f'{decode(K,V,P,mem,masks,down)}\n      uint4 '+', '.join(f'c{p} = 0u' for p in range(P))+f';\n{acc}      acc += exp2(float4(u.d[sb]) * 0.0625f - 8.f) * bs[sb] * ({tot});'
    if touch: body='uint4 s = 0u; '+' '.join(f's ^= u.b[sb][{i}];' for i in range(words))+' acc += float4(s & 1u) + float4(u.d[sb]);'
    out='uint r = r4 * 4u; z[slot * H + r] = acc.x; z[slot * H + r + 1u] = acc.y; z[slot * H + r + 2u] = acc.z; z[slot * H + r + 3u] = acc.w;' if down else 'uint j = r4 * 2u; act[slot * p.ff + j] = softcap(acc.x, 4.f) * sigm(acc.x) * softcap(acc.z, 25.f); act[slot * p.ff + j + 1u] = softcap(acc.y, 4.f) * sigm(acc.y) * softcap(acc.w, 25.f);'
    return f'''//MOE {name} {int(down)} {576//thr} {36 if down else 18} {thr}
struct {name}_u {{ uchar4 d[{(SB+3)//4*4}]; uint4 b[{SB}][{words}]; }};
kernel void {name}(device const char *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *{'z' if down else 'act'} [[buffer(2)]], constant MOE &p [[buffer(3)]],
  device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]], constant uint *slot_map [[buffer(6)]], device const float4 *cs [[buffer(7)]],
  uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint slot = tgp.x; threadgroup uint tg_eid; threadgroup uint xp[{SB*4*nb}]; threadgroup float bs[{SB}];
  if (sg == 0) {{ uint ids[8]; float wts[8]; topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts); if (lane == slot) tg_eid = ids[slot]; }}
  device const float4 *xs = (device const float4 *)(x{' + slot * p.ff' if down else ''});
  for (uint sb = sg; sb < {SB}u; sb += {SGS}u) {{   // scale, rotate, round to {nb} bits with one step a block, split into bit planes
    float4 v = fwht128_sg(xs[sb * 32u + lane] * cs[sb * 32u + lane], lane); float4 a = abs(v); float M = max(simd_max(max(max(a.x, a.y), max(a.z, a.w))), 1e-20f), st = M / {(1<<(nb-1))-.5}f;
    if (lane == 0) bs[sb] = st; uint4 q = as_type<uint4>(int4(floor(v / st)));
    _Pragma("unroll") for (uint b = 0; b < {nb}u; b++) {{ uint4 w = simd_or(((q >> b) & 1u) << lane); if (lane < 4u) xp[(sb * 4u + lane) * {nb}u + b] = w[lane]; }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint eid = tg_eid, r4 = tgp.y * {thr}u + sg * 32u + lane; if (r4 >= 576u) return;
  device const {name}_u &u = *((device const {name}_u *)(W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride) + r4); float4 acc = 0.f;
  for (uint sb = 0; sb < {SB}u; sb++) {{
      {body}
  }}
  {out}
}}
'''
L3,L2,L1=(.80,.47,.235),(.86,.48),(.8,)
C={'x15p3':(3,2,3,(3,3,2),(1062,1674,520,287,1730,536),L3),'x15p2':(3,2,2,(2,2,2),(398,74,253,106),L2),'x125p2':(5,4,2,(2,2,1,1,1),(1276,2157,1292,1534,1866,505,308,3561),L2),
   'x10p3':(1,1,3,(8,),(481,134,42),L3),'x10p2':(1,1,2,(8,),(287,162),L2),'sign':(1,1,1,(8,),(1,),L1),'x20p3':(2,1,3,(4,4),(607,738,348),L3),
   'plain2':(2,1,2,(0,0),(1,2),(2.,1.)),'plain3':(3,1,3,(0,0,0),(1,2,4),(4.,2.,1.)),'plain4':(4,1,4,(0,0,0,0),(1,2,4,8),(8.,4.,2.,1.))}   # plain: the stored bits are the weight's bits
def all_kernels(names=C,bits={3:((5,5,4),(6,5,4)),2:((5,5),(5,4),(4,4)),1:((5,),),4:((6,6,5,5),(5,5,5,4))}):
    s=''
    for d in (0,1):
        for n in names:
            *c,l=C[n]
            for b in bits[c[2]]: s+=kernel(f"{'gd'[d]}z_{n}_{''.join(map(str,b))}",d,*c,b,l)
            if n in('x15p3','x125p2','x10p2'): s+=kernel(f"{'gd'[d]}z_{n}_touch",d,*c,bits[c[2]][0],l,touch=True)
    return s
