// Standalone replay of the engine's blend32 policy on stored top-8 traces.
#include "../../Sources/Ink/ink_blend.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

#ifndef INK_WINDOW
#define INK_WINDOW 128
#endif
constexpr int small=867, large=1199, block=INK_WINDOW;
struct Cache {
    InkBlend blend;
    uint16_t ids[3072];
    int pos[3072], n=0, cap;
    explicit Cache(int slots):cap(slots) { std::fill_n(pos,3072,-1); }
    void resize(int slots) {
        if (n>slots) {
            std::sort(ids,ids+n,[&](int a,int b){return blend.score(a,cap)>blend.score(b,cap);});
            for(int j=0;j<n;j++) pos[ids[j]]=j<slots?j:-1;
            n=slots;
        }
        cap=slots;
    }
    bool access(int k,bool skip=false) {
        bool cold=pos[k]<0;
        blend.record(k);
        if(cold && !skip) {
            int j=n;
            if(n==cap) {
                j=blend.victim(0,n,cap,ids,[](int){return true;});
                pos[ids[j]]=-1;
            } else ++n;
            ids[j]=k;
            pos[k]=j;
        }
        return cold;
    }
};

int main(int argc,char **argv) {
    if(argc<3) return 1;
    // Binary input: actual student rank IDs followed by two drop bits per visit.
    if(std::string(argv[1])=="audit") {
        Cache live(small);
        unsigned char buf[480];
        long reads=0, skipped_hits=0, n=0;
        size_t bytes;
        while((bytes=fread(buf,1,sizeof buf,stdin))) {
            if(bytes!=sizeof buf) return 3;
            ++n;
            for(int v=0;v<48;v++) {
                int layer=v<6?v:v<42?6+(v-6)%12:v-24;
                ++live.blend.visit;
                for(int j=0;j<8;j++) {
                    int e=buf[v*8+j];
                    if(e>=128) return 4;
                    bool skip=j>=6 && buf[384+v*2+j-6];
                    if(skip) {
                        skipped_hits+=live.pos[layer*128+e]>=0;
                        continue;
                    }
                    reads+=live.access(layer*128+e);
                }
            }
        }
        if(ferror(stdin) || !n) return 6;
        printf("%ld %ld\n",reads,skipped_hits);
        return 0;
    }
    bool mask=std::string(argv[1])=="mask";
    bool adapt=std::string(argv[1])=="adapt";
    bool smooth=std::string(argv[1])=="smooth";
    bool fixed=std::string(argv[1])=="fixed";
    if(adapt && (!std::getenv("GROW") || !std::getenv("SHRINK"))) return 7;
    if(smooth && !std::getenv("CENTER")) return 7;
    if(fixed && !std::getenv("SLOTS")) return 7;
    int initial=fixed?std::atoi(std::getenv("SLOTS")):small;
    if(initial<small || initial>large) return 7;
    if(!mask) puts("session,block,small,large,live,slots");
    for(int arg=2;arg<argc;arg++) {
        FILE *fp=fopen(argv[arg],"rb");
        if(!fp) return 2;
        Cache lo(small),hi(large),live(initial);
        unsigned char buf[385],flags[96];
        int a=0,b=0,c=0,t=0;
        size_t bytes;
        while((bytes=fread(buf,1,sizeof buf,fp))) {
            if(bytes!=sizeof buf) return 3;
            for(int v=0;v<48;v++) {
                int layer=v<6?v:v<42?6+(v-6)%12:v-24;
                ++lo.blend.visit; ++hi.blend.visit; ++live.blend.visit;
                for(int j=0;j<8;j++) {
                    int e=buf[1+v*8+j];
                    if(e>=128) return 4;
                    int k=layer*128+e;
                    bool miss=lo.access(k);
                    if(j>=6) flags[2*v+j-6]=miss;
                    if(mask) continue;
                    a+=miss;
                    b+=hi.access(k);
                    if(adapt || fixed || smooth) c+=live.access(k);
                }
            }
            if(mask) { if(fwrite(flags,1,96,stdout)!=96) return 5; continue; }
            if(++t%block==0) {
                printf("%s,%d,%d,%d,%d,%d\n",argv[arg],t/block-1,a,b,c,live.cap);
                if(smooth) {
                    // Forecast pressure continuously and damp resizing oscillations.
                    double center=std::atof(std::getenv("CENTER"));
                    int target=int(966+6*(double(a)/block-center));
                    int next=std::max(small,std::min(large,(target+live.cap)/2));
                    if(std::abs(next-live.cap)>=16) live.resize(next);
                }
                if(adapt) {
                    // A metadata-only small shadow gives pressure even while expanded.
                    double rate=double(a)/block;
                    if(rate>std::atof(std::getenv("GROW"))) live.resize(large);
                    else if(rate<std::atof(std::getenv("SHRINK"))) live.resize(small);
                }
                a=b=c=0;
            }
        }
        if(ferror(fp)) return 6;
        fclose(fp);
    }
}
