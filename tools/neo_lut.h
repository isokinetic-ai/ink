// Experimental Metal source transformations for the two single-token kernels.
#pragma once
#include <string>
#include <cstdio>
#include <stdexcept>
namespace neo_lut {
using std::string;
inline string tables(const string &src) {
    auto pos=src.find("constant ushort2 TQ15_LUT_U16[256] = {");
    if(pos==string::npos) throw std::runtime_error("missing TQ codebook");
    unsigned pair[512];
    string small="constant uint neo_pairs[512]={", full="constant uint2 neo_full[4096]={";
    for(int i=0;i<256;i++){
        pos=src.find("{0x",pos+1);
        unsigned a,b;
        if(pos==string::npos || sscanf(src.c_str()+pos,"{0x%xu,0x%xu}",&a,&b)!=2)
            throw std::runtime_error("bad TQ codebook");
        pair[i]=a|(b<<16);
        pair[i+256]=pair[i]^0x80008000u;
    }
    for(auto v:pair) small+=std::to_string(v)+"u,";
    for(unsigned w=0;w<4096;w++){
        unsigned a=pair[w>>3],b=pair[w&511];
        if(a!=(pair[(w>>3)&255]^((w&2048)?0x80008000u:0u)) ||
           b!=(pair[w&255]^((w&256)?0x80008000u:0u)))
            throw std::runtime_error("sign mismatch");
        full+="uint2("+std::to_string(a)+"u,"+std::to_string(b)+"u),";
    }
    return small+"};\n"+full+"};\n";
}
inline string transform(string k,const string &layout){
    if(layout=="base") return k;
    auto a=k.find("    threadgroup tq15_decode_lut tg_lut;");
    auto b=k.find("    threadgroup half4 ",a);
    auto c=k.find("    tq15_decode_init(",b);
    auto d=k.find("    if (sg == 0)",c);
    if(d==string::npos) throw std::runtime_error("unexpected kernel");
    string decl,init;
    bool expanded=layout=="tg2048" || layout=="unrolled" || layout=="wide" ||
                  layout=="pairs" || layout=="wide_pairs";
    if(layout=="tg256"){
        decl="    threadgroup uint pairs[256];\n";
        init="    uint t=sg*32u+lane; pairs[t]=neo_pairs[t];\n";
    } else if(expanded){
        decl="    threadgroup uint2 halves[2048];\n";
        init="    for(uint t=sg*32u+lane;t<2048;t+=256) halves[t]=neo_full[t];\n";
        if(layout=="unrolled") init="    #pragma unroll\n"+init;
        // For t + 256*i the low pair alternates sign, the high pair advances by 32.
        if(layout=="pairs") init=R"(
    uint t=sg*32u+lane, low=neo_pairs[t];
    #pragma unroll
    for(uint i=0;i<8;i++)
        halves[t+256*i]=uint2(neo_pairs[(t>>3)+32*i],low^((i&1u)*0x80008000u));
)";
        if(layout=="wide" || layout=="wide_pairs"){
            decl=R"(
    threadgroup uint4 wide[1024];
    threadgroup uint2 *halves=(threadgroup uint2 *)wide;
)";
            init=layout=="wide" ? R"(
    #pragma unroll
    for(uint t=sg*32u+lane;t<1024;t+=256)
        wide[t]=uint4(neo_full[2*t],neo_full[2*t+1]);
)" : R"(
    uint t=sg*32u+lane;
    uint lo0=neo_pairs[2*t], lo1=neo_pairs[2*t+1];
    #pragma unroll
    for(uint i=0;i<4;i++){
        uint hi=neo_pairs[(t>>2)+64*i];
        wide[t+256*i]=uint4(hi,lo0,hi,lo1);
    }
)";
        }
    }
    k.replace(c,d-c,init);
    k.replace(a,b-a,decl);
    for(int r=0;r<4;r++){
        string w="w"+std::to_string(r)+"_12";
        string old="tq15_decode_lookup(tg_lut, "+w+")", v;
        if(layout=="full") v="neo_full["+w+"]";
        else if(layout=="constant512") v="uint2(neo_pairs["+w+">>3],neo_pairs["+w+"&511u])";
        else if(expanded) v="(halves["+w+"&2047u]^uint2(("+w+">>11)*0x80008000u,0u))";
        else if(layout=="tg256") v="(uint2(pairs[("+w+">>3)&255u],pairs["+w+"&255u])^uint2("+w+">>11,("+w+">>8)&1u)*0x80008000u)";
        else throw std::runtime_error("unknown LUT layout");
        k.replace(k.find(old),old.size(),"as_type<half4>("+v+")");
    }
    return k;
}
}
