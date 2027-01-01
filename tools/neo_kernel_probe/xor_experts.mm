// Times the 1 and 1.25-bit expert kernels on real packed experts, on the Mac it runs on.
//
//   cd tools/neo_kernel_probe && clang++ -O2 -std=c++17 -fobjc-arc -I ../../Sources/Ink -framework Metal -framework Foundation \
//     xor_experts.mm -o /tmp/xor-probe && /tmp/xor-probe MODEL.gguf.inkx [rounds] [name filter]      (CODE=125 for X125)
//
// To try a variant, add its source to `extra` and its name to a list below. Two traps: a kernel dispatched with fewer threads than its
// loops expect skips work and looks fast, and register use counts every branch in a kernel, taken or not.
#import <Metal/Metal.h>
#include <algorithm>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
static const char *source =
#include "ink_kernels_metal.h"
;
static const char *extra = R"V(
kernel void v_nop(device float *z [[buffer(2)]], uint t [[thread_position_in_grid]]) { if (t == 0) z[0] = 1.f; }
kernel void v_read(device const uint4 *w [[buffer(0)]], device uint4 *y [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  uint4 a = 0; for (uint i = 0; i < 8; i++) a ^= w[tg * 1024u + i * 128u + t]; if (all(a == 12345u)) y[t] = a; }
kernel void v_write(device uint4 *y [[buffer(2)]], uint t [[thread_position_in_grid]]) { y[t] = uint4(t); }
)V";
struct Moe { uint32_t ff,cols; uint64_t row,stride,conv; float scale; uint32_t flags; };
struct Pack { uint32_t eid,map,wst,sst; uint64_t stride; };
#define B(n) [dev newBufferWithLength:(n) options:MTLResourceStorageModeShared]
int main(int c,char**v){ @autoreleasepool {
  int rounds=c>2?atoi(v[2]):15; string only=c>3?v[3]:""; int fd=open(v[1],O_RDONLY); uint64_t hd[512]; pread(fd,hd,sizeof hd,0);
  int code=getenv("CODE")?atoi(getenv("CODE")):100; int words=code==100?4:5; uint64_t gu=576*(5*16+18*words*16)+2304, dn=576*(3*16+9*words*16)+1152, dnoff=(gu+4095)/4096*4096, stride=(dnoff+dn+16383)/16384*16384;
  off_t end=lseek(fd,0,SEEK_END); const int NE=96; auto dev=MTLCreateSystemDefaultDevice(); auto q=[dev newCommandQueue]; auto M=B(NE*stride); pread(fd,M.contents,NE*stride,end-NE*stride);
  auto dh=(uint8_t*)M.contents; printf("stride %llu dn %llu, first scales %d %d %d\n",stride,dnoff,dh[0],dh[1],dh[2]);
  MTLCompileOptions*o=[MTLCompileOptions new]; o.mathMode=MTLMathModeSafe; o.languageVersion=MTLLanguageVersion4_1; o.preprocessorMacros=@{@"INK_NEO_TQ15":@1,@"INK_TQ15_INTERLEAVED":@1,@"INK_XOR_GU":@(code),@"INK_XOR_DN":@(code)};
  NSError*e=nil; auto lib=[dev newLibraryWithSource:@((string(source)+extra).c_str()) options:o error:&e]; if(!lib){puts(e.localizedDescription.UTF8String);return 1;}
  map<string,id<MTLComputePipelineState>> pc; auto pso=[&](string n){auto&p=pc[n]; if(!p){p=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n.c_str())] error:&e]; if(!p){printf("no %s\n",n.c_str());exit(1);}}return p;};
  auto x=B(4*4096*16),z=B(1<<22),lg=B(512),zero=B(4096),w8=B(NE*2304*2304/4),s8=B(1<<20); mt19937 rg(3); normal_distribution<float> nd; for(int i=0;i<4096*16;i++)((float*)x.contents)[i]=nd(rg); for(int i=0;i<128;i++)((float*)lg.contents)[i]=-.05f*i;
  auto cnt=B(512),lst=B(128*128*4),act=B(4*129); for(int i=0;i<128;i++){((uint32_t*)cnt.contents)[i]=0;((uint32_t*)act.contents)[i]=i;}
  typedef function<void(id<MTLComputeCommandEncoder>)> Fn; struct Ex{string name;int n;Fn f;}; vector<Ex> ex; auto add=[&](string n,int k,Fn f){ if(only.empty()||n.find(only)!=string::npos)ex.push_back({n,k,f}); };
  add("nop",200,[=](id<MTLComputeCommandEncoder> en){[en setComputePipelineState:pso("v_nop")];[en setBuffer:z offset:0 atIndex:2];for(int i=0;i<200;i++)[en dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];});
  const int L=NE/4; for(int d=0;d<2;d++){ add(d?"read 4 down":"read 4 gate",L,[=](id<MTLComputeCommandEncoder> en){[en setComputePipelineState:pso("v_read")];[en setBuffer:z offset:0 atIndex:2]; for(int l=0;l<L;l++)for(int k=0;k<4;k++){[en setBuffer:M offset:(l*4+k)*stride+(d?dnoff:0) atIndex:0];[en dispatchThreadgroups:MTLSizeMake((d?dn:gu)/16384,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];}});
   for(string k:d?vector<string>{"moe_down_xor_z"}:vector<string>{"moe_gate_up_xor"}) add("decode "+k,L,[=](id<MTLComputeCommandEncoder> en){[en setComputePipelineState:pso(k)]; Moe p{1152,d?1152u:2304u,0,stride,0,0,4u<<16}; [en setBytes:&p length:sizeof p atIndex:3]; [en setBuffer:x offset:0 atIndex:1];[en setBuffer:z offset:0 atIndex:2];[en setBuffer:lg offset:0 atIndex:4];[en setBuffer:zero offset:0 atIndex:5];[en setBuffer:zero offset:0 atIndex:6];[en setBuffer:zero offset:0 atIndex:7];
     for(int l=0;l<L;l++){[en setBuffer:M offset:l*4*stride+(d?dnoff:0) atIndex:0];[en dispatchThreadgroups:MTLSizeMake(4,3,1) threadsPerThreadgroup:MTLSizeMake(192,1,1)];}});
   struct K{string n;int g,t;}; for(K k:d?vector<K>{{"ane_pack_moe_dn_xor",576,96}}:vector<K>{{"ane_pack_moe_gu_xor",576,192}}) add("pack "+k.n+" "+to_string(k.t),NE,[=](id<MTLComputeCommandEncoder> en){[en setComputePipelineState:pso(k.n)];[en setBuffer:zero offset:0 atIndex:1];[en setBuffer:s8 offset:0 atIndex:3];
     for(int l=0;l<NE;l++){Pack p{0,0,d?1152u:2304u,32,stride};[en setBytes:&p length:sizeof p atIndex:4];[en setBuffer:M offset:l*stride+(d?dnoff:0) atIndex:0];[en setBuffer:w8 offset:(l%16)*2304*2304 atIndex:2];[en dispatchThreadgroups:MTLSizeMake(k.g,1,1) threadsPerThreadgroup:MTLSizeMake(k.t,1,1)];}}); }
  add("write 5.3 MB",NE,[=](id<MTLComputeCommandEncoder> en){[en setComputePipelineState:pso("v_write")];for(int l=0;l<NE;l++){[en setBuffer:w8 offset:(l%16)*2304*2304 atIndex:2];[en dispatchThreads:MTLSizeMake(2304*144,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];}});
  struct Pm{uint32_t ff,xts;uint64_t rb,stride;uint32_t cap,map,zs=8,wrap=0;}; auto tl=B(8*4096);
  for(int n:{8,7,6,5,4,3,2,1}) for(int d=0;d<2;d++) add(string("tile ")+(d?"down ":"gate ")+to_string(n),NE,[=](id<MTLComputeCommandEncoder> en){ auto c=(uint32_t*)cnt.contents; auto T=(uint32_t*)tl.contents; auto li=(uint32_t*)lst.contents; auto cb=B(512); for(int i=0;i<128;i++)((uint32_t*)cb.contents)[i]=n; for(int e=0;e<NE;e++){T[2*e]=e;T[2*e+1]=0;for(int k=0;k<n;k++)li[e*128+k]=((e*3+k)%14)*8+k%4;}
     [en setComputePipelineState:pso(d?"pf_down_xor":"pf_gate_up_xor")];[en setBuffer:M offset:d?dnoff:0 atIndex:0];[en setBuffer:x offset:0 atIndex:1];[en setBuffer:z offset:0 atIndex:2];Pm p{1152,d?1152u:2304u,0,stride,128,0};[en setBytes:&p length:sizeof p atIndex:3];[en setBuffer:cb offset:0 atIndex:4];[en setBuffer:lst offset:0 atIndex:5];[en setBuffer:tl offset:0 atIndex:6];[en setBuffer:zero offset:0 atIndex:7];[en setBuffer:x offset:0 atIndex:8];[en dispatchThreadgroups:MTLSizeMake(NE,d?6:3,1) threadsPerThreadgroup:MTLSizeMake(192,1,1)];});
  struct Xp{uint32_t eid,s0,cnt,N,B,ts,sh,zs,wrap;};
  for(int rot=0;rot<2;rot++) for(uint32_t n:{256u,128u,64u}) add(string("inputs ")+(rot?"rotated ":"plain ")+to_string(n),NE,[=](id<MTLComputeCommandEncoder> en){ [en setComputePipelineState:pso(rot?"ane_pack_moe_x_xor":"ane_pack_moe_x_fp16")]; auto yb=w8; [en setBuffer:s8 offset:0 atIndex:0];[en setBuffer:zero offset:0 atIndex:1]; Xp p{0,0,n,n,128,0,n,8,0};
     for(int l=0;l<NE;l++){ [en setBuffer:yb offset:(l%16)*2304*2304 atIndex:2];[en setBytes:&p length:sizeof p atIndex:3];[en setBuffer:M offset:l*stride atIndex:4]; if(rot)[en dispatchThreadgroups:MTLSizeMake(n/32,18,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; else [en dispatchThreadgroups:MTLSizeMake(n/32,72,1) threadsPerThreadgroup:MTLSizeMake(32,8,1)]; }});
  vector<vector<double>> t(ex.size()); vector<int> od(ex.size()); for(size_t i=0;i<od.size();i++)od[i]=i;
  for(int r=-1;r<rounds;r++){shuffle(od.begin(),od.end(),rg);for(int i:od)@autoreleasepool{auto cb=[q commandBuffer];auto en=[cb computeCommandEncoder];ex[i].f(en);[en endEncoding];[cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted){puts(cb.error.localizedDescription.UTF8String);return 1;}if(r>=0)t[i].push_back((cb.GPUEndTime-cb.GPUStartTime)*1e6/ex[i].n);}}
  for(size_t i=0;i<ex.size();i++){auto a=t[i];sort(a.begin(),a.end());printf("%-36s %8.2f us (p10 %.2f p90 %.2f)\n",ex[i].name.c_str(),a[a.size()/2],a[a.size()/10],a[a.size()*9/10]);}
}}
