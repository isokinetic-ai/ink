// Times one kernel at a time on the MacBook Neo: launch cost, raw reads, the dense projection, the top-4 expert
// kernels, and the experimental variants that variants.py writes. Weights are random, so it compares speed, not output.
//
//   cd tools/neo_kernel_probe && python3 variants.py
//   clang++ -O2 -std=c++17 -fobjc-arc -I ../../Sources/Ink -I . -framework Metal -framework Foundation probe.mm -o /tmp/neo-kernel-probe
//   /tmp/neo-kernel-probe [rounds] [name filter]
#import <Metal/Metal.h>
#include <algorithm>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
using namespace std;
static const char *source =
#include "ink_kernels_metal.h"
;
#include "variants.h"
struct Moe { uint32_t ff,cols; uint64_t row,stride,conv; float scale; uint32_t flags; };
struct Seg { uint32_t row0,rows,in,out; uint64_t off; };
struct Mvs { uint32_t nseg,cols,total,ep; uint64_t rb,ec; float es; uint32_t pad; Seg seg[8]; };
#define B(n) [dev newBufferWithLength:(n) options:MTLResourceStorageModeShared]
int main(int argc,char**argv){ @autoreleasepool {
  int rounds=argc>1?atoi(argv[1]):12; string only=argc>2?argv[2]:"";
  auto dev=MTLCreateSystemDefaultDevice(); auto q=[dev newCommandQueue];
  MTLCompileOptions*o=[MTLCompileOptions new]; o.mathMode=MTLMathModeSafe; o.languageVersion=MTLLanguageVersion4_1; o.preprocessorMacros=@{@"INK_NEO_TQ15":@1,@"INK_TQ15_INTERLEAVED":@1};
  NSError*e=nil; string src=string(source)+variants;
  auto lib=[dev newLibraryWithSource:@(src.c_str()) options:o error:&e]; if(!lib){puts(e.localizedDescription.UTF8String);return 1;}
  map<string,id<MTLComputePipelineState>> pc;
  auto pso=[&](string n){ auto &p=pc[n]; if(!p){ auto d=[MTLComputePipelineDescriptor new]; d.computeFunction=[lib newFunctionWithName:@(n.c_str())]; if(!d.computeFunction){printf("no %s\n",n.c_str());exit(1);} d.threadGroupSizeIsMultipleOfThreadExecutionWidth=YES; d.supportIndirectCommandBuffers=NO; p=[dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e]; if(!p){puts(e.localizedDescription.UTF8String);exit(1);} } return p; };
  const int NL=12; const uint64_t dstep=8664ull*2304/2; const uint64_t gstep=1078272ull, xst=1622016ull;   // dense qkv bytes, gate_up bytes, expert stride
  auto W=B(NL*dstep), M=B(NL*8*xst);
  { mt19937_64 r(1); for(auto b:{W,M}){auto p=(uint64_t*)b.contents; for(size_t i=0;i<b.length/8;i++)p[i]=r();} }
  // sane half scales are irrelevant to timing except NaN/denormals, which Apple GPUs run at full speed
  auto x=B(4*3072*4), y=B(4*9216*8), z=B(4*2304*8), lg=B(512), zero=B(1<<16), grids=B(12*4096);
  for(int i=0;i<4*3072;i++)((float*)x.contents)[i]=sinf(i*.31f); for(int i=0;i<128;i++)((float*)lg.contents)[i]=-.05f*i;
  auto tex=[&](bool tq){ auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:64 height:64 mipmapped:NO]; d.usage=MTLTextureUsageShaderRead; d.storageMode=MTLStorageModeShared; auto t=[dev newTextureWithDescriptor:d];
    vector<__fp16> v(4096*4); auto cb16=(id<MTLBuffer>)nil; (void)cb16;
    for(int w=0;w<4096;w++) for(int k=0;k<4;k++) v[w*4+k]= tq ? (__fp16)(sin(w*1.7+k)) : (__fp16)(((w>>(2*k))&3)+4*((w>>(8+k))&1)-4);
    [t replaceRegion:MTLRegionMake2D(0,0,64,64) mipmapLevel:0 withBytes:v.data() bytesPerRow:64*8]; return t; };
  id<MTLTexture> T0=tex(true), T1=tex(false);
  typedef function<void(id<MTLComputeCommandEncoder>)> Fn;
  struct Ex{string name;int n;Fn f;bool conc;}; vector<Ex> ex;
  auto add=[&](string n,int c,Fn f,bool conc=false){ if(only.empty()||n.find(only)!=string::npos) ex.push_back({n,c,f,conc}); };
  // 1. launch cost
  for(int ind=0;ind<2;ind++)for(int c=0;c<2;c++) add(string("launch ")+(ind?"indirect ":"direct ")+(c?"concurrent":"serial"),600,[=,&grids](id<MTLComputeCommandEncoder> en){
      auto p=pso("k_nop"); auto g=(uint32_t*)grids.contents; for(int i=0;i<600*3;i++)g[i]=1;
      [en setComputePipelineState:p]; [en setBuffer:z offset:0 atIndex:0];
      for(int i=0;i<600;i++){ if(ind)[en dispatchThreadgroupsWithIndirectBuffer:grids indirectBufferOffset:12*i threadsPerThreadgroup:MTLSizeMake(32,1,1)]; else [en dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; } },c);
  // 2. raw bandwidth
  add("read W (MB/s in us)",NL,[=](id<MTLComputeCommandEncoder> en){ [en setComputePipelineState:pso("k_read")]; [en setBuffer:y offset:0 atIndex:1];
      for(int l=0;l<NL;l++){[en setBuffer:W offset:l*dstep atIndex:0]; [en dispatchThreadgroups:MTLSizeMake(dstep/16384,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];}});
  // 3. dense
  auto dense=[&](string k,string label,bool reuse,bool conc,int rowsTG=16,int thr=128){ add("dense "+label,NL,[=](id<MTLComputeCommandEncoder> en){
      [en setComputePipelineState:pso(k)]; for(int b=1;b<=3;b++)[en setBuffer:x offset:0 atIndex:b]; for(int b=4;b<=7;b++)[en setBuffer:y offset:0 atIndex:b]; [en setBuffer:zero offset:0 atIndex:9];
      Mvs p{}; p.nseg=1;p.cols=2304;p.total=8664;p.seg[0]={0,8664,0,0,0}; [en setBytes:&p length:sizeof p atIndex:8];
      for(int l=0;l<NL;l++){[en setBuffer:W offset:reuse?0:l*dstep atIndex:0]; [en dispatchThreadgroups:MTLSizeMake((8664+rowsTG-1)/rowsTG,1,1) threadsPerThreadgroup:MTLSizeMake(thr,1,1)];}},conc); };
  dense("mvs_q3_rp","base",false,false); dense("mvs_q3_rp","base concurrent",false,true); dense("mvs_q3_reuse","small-weights",true,false); dense("mvs_q3_touch","touch-only",false,false);
  for(auto &v:denseVariants) dense(v.k,v.k,false,false,v.rows,v.thr);
  // 4. experts, top-4
  auto moe=[&](string k,bool down,string label,bool conc,int gy,int thr=256){ add(string(down?"down ":"gate ")+label,NL*2,[=](id<MTLComputeCommandEncoder> en){
      [en setComputePipelineState:pso(k)]; [en setBuffer:x offset:0 atIndex:1]; [en setBuffer:z offset:0 atIndex:2]; Moe p{1152,down?1152u:2304u,0,xst,0,0,4u<<16}; [en setBytes:&p length:sizeof p atIndex:3];
      [en setBuffer:lg offset:0 atIndex:4]; [en setBuffer:zero offset:0 atIndex:5]; [en setBuffer:zero offset:0 atIndex:6]; [en setBuffer:x offset:0 atIndex:7];
      for(int l=0;l<NL*2;l++){[en setBuffer:M offset:l*4*xst+(down?gstep:0) atIndex:0]; [en dispatchThreadgroups:MTLSizeMake(4,gy,1) threadsPerThreadgroup:MTLSizeMake(thr,1,1)];}},conc); };
  for(int d=0;d<2;d++){ string k=d?"moe_down_tq15_rp_z":"moe_gate_up_tq15_rp"; int gy=d?36:18; moe(k,d,"base",false,gy); moe(k,d,"base concurrent",true,gy);
    for(auto &v:moeVariants) if(v.down==d) moe(v.k,d,v.k,false,gy*v.gyMul/v.gyDiv,v.thr); }
  mt19937 rng(7); vector<vector<double>> t(ex.size()); vector<int> ord(ex.size()); for(int i=0;i<(int)ord.size();i++)ord[i]=i;
  for(int r=-1;r<rounds;r++){ shuffle(ord.begin(),ord.end(),rng); for(int i:ord)@autoreleasepool{
      auto cb=[q commandBuffer]; auto en=[cb computeCommandEncoderWithDispatchType:ex[i].conc?MTLDispatchTypeConcurrent:MTLDispatchTypeSerial]; [en setTexture:T0 atIndex:0]; [en setTexture:T1 atIndex:1]; ex[i].f(en); [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
      if(cb.status!=MTLCommandBufferStatusCompleted){printf("%s: %s\n",ex[i].name.c_str(),cb.error.localizedDescription.UTF8String);return 1;}
      if(r>=0)t[i].push_back((cb.GPUEndTime-cb.GPUStartTime)*1e6/ex[i].n);} }
  for(size_t i=0;i<ex.size();i++){auto v=t[i]; sort(v.begin(),v.end()); printf("%-36s %9.2f us  (p10 %.2f p90 %.2f)\n",ex[i].name.c_str(),v[v.size()/2],v[v.size()/10],v[v.size()*9/10]);}
  printf("dense dispatch %.2f MB, gate %.2f MB, down %.2f MB\n",dstep/1e6,4*gstep/1e6,4*543744/1e6);
}}
