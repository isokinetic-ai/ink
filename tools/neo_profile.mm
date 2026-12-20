// Standalone L=1 diagnostic. Default probes change outputs. --lut tests exact replacements.
// clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation tools/neo_profile.mm -o /tmp/neo-profile
#import <Metal/Metal.h>
#include "neo_lut.h"
#include <algorithm>
#include <random>
#include <string>
#include <vector>
using namespace std;
static const char *source =
#include "../Sources/Ink/ink_kernels_metal.h"
;
struct Params { uint32_t ff,cols; uint64_t row,stride,conv; float scale; uint32_t flags; };
static void check(bool ok, const char *msg) {
    if (!ok) { fprintf(stderr,"%s\n",msg); exit(1); }
}
static void sub(string &s, string from, string to) {
    auto i=s.find(from);
    check(i!=string::npos,"kernel source changed");
    s.replace(i,from.size(),to);
}
int main(int argc,char **argv) {
  @autoreleasepool {
    bool init=argc==3 && string(argv[2])=="--init";
    bool exact=init || (argc==3 && string(argv[2])=="--lut");
    check(argc==2 || exact,"usage: neo-profile Neo-2GB.gguf.inkx [--lut|--init]");
    FILE *file=fopen(argv[1],"rb");
    // INKX0003 prefix through dn_bytes.
    struct { char magic[8]; uint64_t size,dn,blob[24],off[24],stride[24],guBytes[24],dnBytes[24]; } h;
    check(file && fread(&h,sizeof h,1,file)==1 && !memcmp(h.magic,"INKX0003",8),"expected INKX0003");
    auto dev=MTLCreateSystemDefaultDevice();
    check(dev!=nil,"Metal unavailable");
    auto queue=[dev newCommandQueue];
    auto buf=[&](size_t n){return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];};
    constexpr int layers=16, rounds=40;
    size_t step=8*h.stride[0];
    check(step && step<=16*1024*1024,"unexpected expert stride");
    auto weights=buf(step*layers), x=buf(8*1152*4), y=buf(8*2304*4);
    auto logits=buf(128*4), zeros=buf(512);
    for(int l=0;l<layers;l++) {
        check(h.guBytes[l]==1078272 && h.dnBytes[l]==543744 && h.stride[l]==step/8 &&
              h.dn>=h.guBytes[l] && h.dn+h.dnBytes[l]<=step/8,"expected Neo TQ1_5 layout");
        check(!fseek(file,h.off[l],SEEK_SET) && fread((char*)weights.contents+l*step,step,1,file)==1,"short read");
    }
    fclose(file);
    for(int i=0;i<128;i++) ((float*)logits.contents)[i]=-0.05f*i;
    for(int i=0;i<8*1152;i++) ((float*)x.contents)[i]=sinf(i*0.31f);
    string src=source;
    vector<string> probes={"base","reuse","no_route","no_fwht","no_cross","scalar_code","one_lookup","short_loop"};
    if(exact){
        probes={"base","full","constant512","tg256","tg2048"};
        if(init) probes={"base","tg2048","unrolled","wide","pairs","wide_pairs","neo_default"};
        src+=neo_lut::tables(src);
    }
    vector<string> names;
    for(int down=0;down<2;down++){
        string name=down?"moe_down_tq15_rp_z":"moe_gate_up_tq15_rp";
        auto a=src.find("kernel void "+name+"(");
        check(a!=string::npos,"missing kernel");
        string body=src.substr(a,src.find("\n}",a)+2-a);
        for(auto p:probes){
            string k=body, n=name+"_"+p;
            if(p=="base"){names.push_back(name);continue;}
            sub(k,name,n);
            // Leave INK_NEO_TQ15 undefined for the 512-entry baseline and
            // exercise the production wide helpers directly in the same library.
            if(p=="neo_default"){
                sub(k,"tq15_decode_lut","tq15_wide_lut");
                sub(k,"tq15_decode_init","tq15_wide_init");
                for(int r=0;r<4;r++) sub(k,"tq15_decode_lookup","tq15_wide_lookup");
            } else if(exact) k=neo_lut::transform(k,p);
            if(p=="reuse") sub(k,down?"(row0 >> 2u)":"(j >> 1)",down?"((row0 >> 2u) & 15u)":"((j >> 1) & 15u)");
            if(p=="no_route") {
                auto start=k.find("    if (sg == 0) {");
                check(start!=string::npos,"missing routing block");
                k.erase(start,k.find("\n    }",start)+6-start);
                sub(k,"uint eid = tg_eid;","uint eid = slot;");
            }
            if(p=="no_fwht") sub(k,down?"fwht128_sg(xs[sb * 32u + lane], lane)":"fwht128_sg(xp[sb * 32u + lane], lane)",
                                  down?"xs[sb * 32u + lane]":"xp[sb * 32u + lane]");
            if(p=="no_cross") sub(k,"if (cross)","if (false)");
            if(p=="scalar_code" || p=="one_lookup") for(int r=0;r<4;r++){
                string w="w"+to_string(r)+"_12";
                string replacement=p=="one_lookup" ? "as_type<half2>(tg_lut[("+w+" ^ ("+w+" >> 3u)) & 511u]).xyxy"
                                                   : "half4(half("+w+") * 0.000244140625h)";
                sub(k,"tq15_decode_lookup(tg_lut, "+w+")",replacement);
            }
            if(p=="short_loop") sub(k,down?"sb < 9u; sb++":"sb < 18; sb++",down?"sb < 5u; sb++":"sb < 9; sb++");
            names.push_back(n);
            src+="\n"+k+"\n";
        }
    }
    MTLCompileOptions *opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
    if (@available(macOS 27.0,*)) opts.languageVersion=MTLLanguageVersion4_1;
    else opts.languageVersion=MTLLanguageVersion4_0;
    NSError *err=nil;
    auto lib=[dev newLibraryWithSource:@(src.c_str()) options:opts error:&err];
    check(lib!=nil,err.localizedDescription.UTF8String);
    NSMutableArray<id<MTLComputePipelineState>> *psos=[NSMutableArray new];
    vector<int> order;
    for(auto &n:names){
        auto d=[MTLComputePipelineDescriptor new];
        d.computeFunction=[lib newFunctionWithName:@(n.c_str())];
        d.threadGroupSizeIsMultipleOfThreadExecutionWidth=YES;
        auto ps=[dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&err];
        check(ps!=nil,err.localizedDescription.UTF8String);
        order.push_back(psos.count);
        [psos addObject:ps];
    }
    // Compare the output of every layer in the first untimed round.
    auto allY=buf(layers*y.length);
    vector<unsigned char> reference[2];
    mt19937 rng(getenv("NEO_SEED") ? atoi(getenv("NEO_SEED")) : 42);
    puts("round,kernel,probe,us_per_dispatch");
    for(int r=-2;r<rounds;r++){
        if(!exact || r!=-2) shuffle(order.begin(),order.end(),rng);
        for(int i:order) @autoreleasepool {
            bool down=i>=probes.size();
            Params params{1152,down?1152u:2304u,0,step/8,0,0,0};
            bool verify=exact && r==-2;
            size_t bytes=8*(down?2304:1152)*sizeof(float);
            auto cb=[queue commandBuffer];
            auto e=[cb computeCommandEncoder];
            [e setComputePipelineState:psos[i]];
            [e setBuffer:x offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&params length:sizeof params atIndex:3];
            [e setBuffer:logits offset:0 atIndex:4];
            [e setBuffer:zeros offset:0 atIndex:5];
            [e setBuffer:zeros offset:0 atIndex:6];
            if(!down) [e setBuffer:x offset:0 atIndex:7];
            for(int l=0;l<layers;l++){
                if(verify) [e setBuffer:allY offset:l*bytes atIndex:2];
                [e setBuffer:weights offset:l*step+(down?h.dn:0) atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake(8,down?36:18,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            check(cb.status==MTLCommandBufferStatusCompleted,cb.error.localizedDescription.UTF8String);
            if(verify){
                auto first=(unsigned char*)allY.contents;
                auto &ref=reference[down];
                if(i%probes.size()==0) ref.assign(first,first+layers*bytes);
                else check(ref.size()==layers*bytes && !memcmp(first,ref.data(),ref.size()),names[i].c_str());
            }
            if(r>=0) printf("%d,%s,%s,%.3f\n",r,down?"down":"gate_up",probes[i%probes.size()].c_str(),
                            (cb.GPUEndTime-cb.GPUStartTime)*1e6/layers);
        }
    }
  }
}
