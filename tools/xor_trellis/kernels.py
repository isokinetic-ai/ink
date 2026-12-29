# XOR-trellis expert kernels: one thread computes four rows. Info streams x0,x1,x2 hold 64 bits (two words) per 128 weights.
def ctz(m): return [b for b in range(16) if m>>b&1]
def decode(mem,masks):
    fld=[]; sh=3
    for i in range(3):
        for d in range(mem[i]): fld.append((sh,i,d+1)); sh+=1
    fld={b:(i,d) for b,i,d in fld}
    used=set(); 
    def term(b,w):
        i,d=(b,0) if b<3 else fld[b]
        idx=w-d; rot=0
        while idx<0: idx+=2; rot+=1
        used.add((i,idx,rot)); return f'q{i}{idx}r{rot}'
    lines=[]
    for o,m in zip(('s0','m0','s1','m1'),masks):
        for w in range(2): lines.append(f'uint4 {o}{w} = '+' ^ '.join(term(b,w) for b in ctz(m))+';')
    pre=[f'uint4 q{i}{w}r{r} = '+(f'u.b[sb][{i*2+w}]' if r==0 else f'rotate(uint4(u.b[sb][{i*2+w}]), uint4({r}u))')+';' for i,w,r in sorted(used)]
    return '\n      '.join(pre+lines)
def kernel(name,down,mem,masks,nb,mode='xt',thr=192):
    SB=9 if down else 18; full=36 if down else 18; per=576//thr
    dec=decode(mem,masks) if mode=='xt' else '\n      '.join(f'uint4 {o}{w} = u.b[sb][{k*2+w}];' for k,o in enumerate(('s0','m0','s1','m1') if mode=='two' else ('s0','s1')) for w in range(2))
    W=8 if mode=='two' else 4 if mode=='sign' else 6
    if mode=='touch': dec='uint4 s00=0; '+' '.join(f's00 ^= u.b[sb][{i}];' for i in range(6))
    acc=''
    for w,(a,b) in enumerate((('s00','m00'),('s01','m01'),('s10','m10'),('s11','m11'))):
        for bit in range(nb):
            acc+=f'      {{ uint4 xb = xp[sb * {nb*4}u + {w*nb+bit}u]; c{bit+1} += popcount({a} & xb);'+('' if mode=='sign' else f' c{bit} += popcount({b} & xb);')+' }\n'
    if mode=='touch': acc='      c0 += s00 & 1u;\n'
    tot=' + '.join(f'(int4(c{i}) << {i})' if i<nb else f'- (int4(c{i}) << {i})' for i in range(nb+1)).replace('+ -','-')
    out='z[slot * H + r4 * 4u + 0u] = acc.x; z[slot * H + r4 * 4u + 1u] = acc.y; z[slot * H + r4 * 4u + 2u] = acc.z; z[slot * H + r4 * 4u + 3u] = acc.w;' if down else '''uint j = r4 * 2u;
    act[slot * p.ff + j] = softcap(acc.x, 4.f) * sigm(acc.x) * softcap(acc.z, 25.f); act[slot * p.ff + j + 1u] = softcap(acc.y, 4.f) * sigm(acc.y) * softcap(acc.w, 25.f);'''
    return f'''//MOE {name} {int(down)} {per} {full} {thr}
struct {name}_u {{ half4 d[{SB}]; uint4 b[{SB}][{W}]; }};
kernel void {name}(device const char *W [[buffer(0)]], device const uint *xp [[buffer(1)]], device float *{'z' if down else 'act'} [[buffer(2)]], constant MOE &p [[buffer(3)]],
  device const float *logits [[buffer(4)]], device const float *bias [[buffer(5)]], constant uint *slot_map [[buffer(6)]],
  uint2 tgp [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  uint slot = tgp.x; uint ids[8]; float wts[8]; topK(logits, bias, lane, moe_top_k(p.use_map), ids, wts); uint eid = simd_broadcast_first(simd_max(lane == slot ? ids[slot] : 0u));
  device const char *We = W + ulong((p.use_map & 1u) ? slot_map[eid] : eid) * p.expert_stride; uint r4 = tgp.y * {thr}u + t; if (r4 >= 576u) return;
  device const {name}_u &u = *((device const {name}_u *)We + r4); float4 acc = 0.f;
  for (uint sb = 0; sb < {SB}u; sb++) {{
      {dec}
      uint4 {', '.join(f'c{i} = 0u' for i in range(nb+1))};
{acc}      acc += float4(u.d[sb]) * float4({tot});
  }}
    {out}
}}
'''
A=((2,2,2),(0x1bc,0x61,0x1aa,0x41)); C=((3,3,3),(0x8b7,0xc59,0x974,0xa05)); Y=((2,2,4),(1,0x404,2,0x57c))
def allk():
    s=''
    for d in (0,1):
        n='gd'[d]
        for nb in (4,5): s+=kernel(f'{n}x_nu6_b{nb}',d,*A,nb)
        s+=kernel(f'{n}x_nu9_b4',d,*C,4)+kernel(f'{n}x_sys_b4',d,*Y,4)+kernel(f'{n}x_nu6_b4_t64',d,*A,4,'xt',64)
        s+=kernel(f'{n}x_two_b4',d,*A,4,'two')+kernel(f'{n}x_sign_b4',d,*A,4,'sign')+kernel(f'{n}x_touch',d,*A,4,'touch')
    return s

def kernel3(name,down,mem,masks,bits,ops=True):
    # bits[p]: input bits used by plane p (highest plane first), taken from the top of the rounded input
    nb=bits[0]; k=kernel(name,down,mem,masks,nb,'xt',64); a=k.index('      uint4 s00 ='.strip()) if 0 else None
    SB=9 if down else 18
    lines=decode6(mem,masks); i=k.index('uint4 q0'); j=k.index('  }}'.replace('}}','}'),i)
    acc='';n=['s','m','l']
    for h in range(2):
        for w in range(2):
            wi=h*2+w
            for bit in range(nb):
                acc+=f'      {{ uint4 xb = xp[sb * {nb*4}u + {wi*nb+bit}u];'
                for p in range(3):
                    if bit>=nb-bits[p]: acc+=f' c{p} += popcount({n[p]}{h}{w} & xb) << {bit};' if bit<nb-1 else f' c{p} -= popcount({n[p]}{h}{w} & xb) << {bit};'
                acc+=' }\n'
    body=lines+'\n      uint4 c0 = 0u, c1 = 0u, c2 = 0u;\n'+acc+'      acc += float4(u.d[sb]) * (float4(as_type<int4>(c0)) * 1.7f + float4(as_type<int4>(c1)) + float4(as_type<int4>(c2)) * 0.5f);\n'
    return k[:i]+body+k[j:]
def decode6(mem,masks):
    a=decode(mem,masks[:4]); 
    def d(mem,ms,names):
        fld={};sh=3
        for i in range(3):
            for q in range(mem[i]): fld[sh]=(i,q+1); sh+=1
        used=set();L=[]
        for o,m in zip(names,ms):
            for w in range(2):
                T=[]
                for b in ctz(m):
                    i,q=(b,0) if b<3 else fld[b]; ix=w-q;r=0
                    while ix<0: ix+=2;r+=1
                    used.add((i,ix,r));T.append(f'q{i}{ix}r{r}')
                L.append(f'uint4 {o}{w} = '+' ^ '.join(T)+';')
        P=[f'uint4 q{i}{w}r{r} = '+(f'u.b[sb][{i*2+w}]' if r==0 else f'rotate(uint4(u.b[sb][{i*2+w}]), uint4({r}u))')+';' for i,w,r in sorted(used)]
        return '\n      '.join(P+L)
    return d(mem,masks,('s0','m0','l0','s1','m1','l1'))
B6=((2,2,2),(0xf3,0x132,0x10,0x1d4,0x14a,0xd8)); B9=((3,3,3),(0xfe2,0x81e,8,0x863,0x888,0x122))
def all3():
    s=''
    for d in (0,1):
        n='gd'[d]
        for t,b in (('554',(5,5,4)),('555',(5,5,5)),('654',(6,5,4))): s+=kernel3(f'{n}y_nu9_{t}',d,*B9,b)
        s+=kernel3(f'{n}y_nu6_554',d,*B6,(5,5,4))+kernel(f'{n}y_touch',d,*A,4,'touch',64)
    return s
