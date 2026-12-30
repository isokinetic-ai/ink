#include "core_cache.cpp"
#define start legacy_start
#define finish legacy_finish
#define step legacy_step
#define stats legacy_stats
#define Batch LegacyBatch
#include "live.cpp"
#undef step
#include <random>
#include <cstdio>
int main(){
    std::mt19937 rng(192);
    for(int cap:{534,867,1199}){
        Row ref;
        ref.cap=cap;ref.bias=.12;ref.prior=0;ref.threshold=.64;ref.quota=1;
        Cache base,mixed;
        base.cap=mixed.cap=cap;
        for(int k=0;k<3072;k++)mixed.low[k]=k%2;
        for(int t=0;t<4096;t++){
            unsigned e[8];float w[8],a[8],b[8],c[8];
            for(int j=0;j<8;j++){
                do{e[j]=rng()%128;}while(std::find(e,e+j,e[j])!=e+j);
                w[j]=.001f*(rng()%150);
            }
            int l=rng()%24;
            ref.legacy_step(l,0,e,w,a);
            base.step(l,e,w,b);mixed.step(l,e,w,c);
            assert(base.reads==ref.reads && base.traffic==13*base.reads);
            assert(!memcmp(a,b,sizeof a) && !memcmp(ref.pos,base.pos,sizeof base.pos));
            long bytes=0;
            for(int j=0;j<mixed.n;j++){
                assert(mixed.pos[mixed.ids[j]]==j);
                bytes+=mixed.size(mixed.ids[j]);
            }
            assert(bytes==mixed.used && bytes<=13*cap);
        }
    }
    puts("PASS full precision parity, weighted capacity and cache mapping");
}
