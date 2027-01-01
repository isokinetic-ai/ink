// Byte-constrained Blend32. 13 or 11 units per physical expert (26/22 bytes per block).
#include "../../Sources/Ink/ink_blend.h"
#include <vector>
#include <cassert>
#include <cstring>
struct Cache {
    InkBlend h;
    int pos[3072],n=0,cap=0,used=0;
    uint16_t ids[3072];
    unsigned char low[3072]={};
    long reads=0,hits=0,skips=0,traffic=0;
    int debt=0;
    Cache(){std::fill_n(pos,3072,-1);}
    int size(int k)const{return 13-2*low[k];}
    void step(int l,const unsigned *e,const float *w,float *keep,long *miss=nullptr){
        ++h.visit;
        bool present[8];
        int start=128*l;
        for(int j=0;j<8;j++){
            assert(e[j]<128);
            present[j]=pos[start+e[j]]>=0;
            keep[j]=1;
        }
        if(!cap)return;
        float cut=.64f+.06f*debt;
        for(int j=6;j<8;j++)if(!present[j] && w[j]*8+(j==6?.12f:0)<cut)keep[j]=0;
        debt=std::clamp(debt+int(!present[7])-int(2-keep[6]-keep[7]),-10,10);
        for(int j=0;j<8;j++){
            int k=start+e[j];
            if(!keep[j]){assert(pos[k]<0);skips++;continue;}
            h.record(k);
            if(present[j]){assert(pos[k]>=0);hits++;continue;}
            assert(pos[k]<0);
            reads++;traffic+=size(k);
            if(miss)miss[k]++;
            int slot=-1;
            while(used+size(k)>cap*13){
                auto ok=[&](int a){
                    int id=ids[a];
                    return id/128!=l || std::find(e,e+8,unsigned(id%128))==e+8;
                };
                int s=h.victim(0,n,cap,ids,ok);
                if(s<0){s=0;while(s<n&&!ok(s))s++;}
                assert(s<n);
                used-=size(ids[s]);pos[ids[s]]=-1;
                if(used+size(k)<=cap*13){slot=s;break;}
                --n;
                if(s<n){ids[s]=ids[n];pos[ids[s]]=s;}
            }
            if(slot<0)slot=n++;
            ids[slot]=k;pos[k]=slot;used+=size(k);
            assert(n<=3072 && used<=cap*13);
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
extern "C" void step(Batch *b,int l,int v,const unsigned *e,const float *w,float *keep){
    for(auto &r:*b){r.step(l,e,w,keep);e+=8;w+=8;keep+=8;}
}
extern "C" void stats(Batch *b,long *out){
    for(auto &r:*b){*out++=r.reads;*out++=r.hits;*out++=r.skips;}
}
extern "C" void traffic(Batch *b,long *out){for(auto &r:*b)*out++=r.traffic;}
extern "C" void init_low(Batch *b,const unsigned char *low){
    for(auto &r:*b){memcpy(r.low,low,3072);low+=3072;}
}
extern "C" void resident(Batch *b,int l,float *hot){
    for(auto &r:*b)for(int j=0;j<128;j++)*hot++=r.pos[l*128+j]>=0;
}
extern "C" void replay(int cap,int tokens,const unsigned char *ids,const float *w,unsigned char *hot,long *miss){
    Cache r;r.cap=cap;
    for(int t=0;t<tokens;t++)for(int v=0;v<48;v++){
        int l=v<6?v:v<42?6+(v-6)%12:v-24;
        for(int j=0;j<128;j++)*hot++=r.pos[l*128+j]>=0;
        unsigned e[8];float keep[8];
        for(auto &a:e)a=*ids++;
        r.step(l,e,w,keep,t>=64?miss:nullptr);
        w+=8;
    }
}
