// Top-four routing, no tail suppression. Padded IDs are never admitted.
#include "../../Sources/Ink/ink_blend.h"
#include <vector>
#include <cassert>
struct Cache{
    InkBlend h;
    int pos[3072],n=0,cap=0;
    uint16_t ids[3072];
    long reads=0,hits=0;
    Cache(){std::fill_n(pos,3072,-1);}
    void step(int l,const unsigned *e){
        if(!cap)return;
        ++h.visit;
        for(int j=0;j<4;j++){
            assert(e[j]<128);
            int key=l*128+e[j];
            h.record(key);
            if(pos[key]>=0){hits++;continue;}
            reads++;
            int s=n;
            if(n==cap){
                auto ok=[&](int i){return ids[i]/128!=l||std::find(e,e+4,ids[i]%128)==e+4;};
                s=h.victim(0,n,cap,ids,ok);
                if(s<0){s=0;while(s<n&&!ok(s))s++;}
                assert(s<n);
                pos[ids[s]]=-1;
            }else n++;
            pos[key]=s;ids[s]=key;
        }
    }
};
using Batch=std::vector<Cache>;
extern "C" Batch *start(int n,const float *cfg){
    auto b=new Batch(n);
    for(auto &r:*b){r.cap=int(*cfg);cfg+=5;}
    return b;
}
extern "C" void finish(Batch *b){delete b;}
extern "C" void step(Batch *b,int l,int v,const unsigned *e,const float *,float *){
    for(auto &r:*b){r.step(l,e);e+=8;}
}
extern "C" void stats(Batch *b,long *out){
    for(auto &r:*b){*out++=r.reads;*out++=r.hits;*out++=0;}
}
extern "C" void resident(Batch *b,int l,float *hot){
    for(auto &r:*b)for(int j=0;j<128;j++)*hot++=r.pos[l*128+j]>=0;
}
extern "C" void history(int cap,int tokens,const unsigned char *ids,unsigned char *hot){
    Cache r;r.cap=cap;
    for(int t=0;t<tokens;t++)for(int v=0;v<48;v++){
        int l=v<6?v:v<42?6+(v-6)%12:v-24;
        for(int j=0;j<128;j++)*hot++=r.pos[l*128+j]>=0;
        unsigned e[4];for(auto &a:e)a=*ids++;
        r.step(l,e);
    }
}
