// One independent expert cache per batch row. MLX supplies only the current visit.
#include "../../Sources/Ink/ink_blend.h"
#include <vector>
#include <cassert>
#include <cstring>
// Optional 10 -> 8 -> 1 residual gate; weights copied at batch setup.
struct Neural {
    float a[8][10],b[8],c[8],offset;
    float operator()(const float *x) const {
        float y=offset;
        for(int i=0;i<8;i++){
            float z=b[i];
            for(int j=0;j<10;j++) z+=a[i][j]*x[j];
            y+=c[i]*std::max(z,0.f);
        }
        return y;
    }
};
static_assert(sizeof(Neural)==97*sizeof(float));
struct Row {
    InkBlend h;
    int pos[3072],n=0,cap=0;
    uint16_t ids[3072];
    float bias,prior,threshold,quota,debt=0;
    Neural net{};
    bool neural=false;
    float pressure=0;
    long reads=0,skips=0,hits=0;
    Row(){std::fill_n(pos,3072,-1);}
    void step(int layer,int visit,const unsigned *e,const float *w,float *keep){
        ++h.visit;
        bool present[8];
        for(int j=0;j<8;j++) {
            assert(e[j]<128);
            present[j]=pos[128*layer+e[j]]>=0;
            keep[j]=1;
        }
        if(neural) {
            int cold=0;
            for(bool hit:present) cold+=!hit;
            pressure+=.04f*(cold*.125f-pressure);
        }
        if(cap && bias<0) keep[7]=present[7];
        else if(cap) {
            // An integral controller tracks this row's own cold eighth-rank rate.
            const float cost[]={-.238f,.465f,.503f,.184f,.167f,-.034f,-.130f,-.906f};
            float cut=threshold+.06f*debt;
            for(int j=6;j<8;j++) if(!present[j]){
                float score=w[j]*8+(j==6?bias:0)+prior*cost[visit/6];
                if(neural){
                    const auto &hist=h.entries[layer*128+e[j]];
                    const float x[]={w[j]*8-.6f,j==6?1.f:-1.f,w[0]*4-1,
                        (w[6]-w[7])*8,cost[visit/6],(cap-867)/333.f,
                        std::min(hist.slow*.25f,1.f),hist.last?1.f/(1.f+h.age(hist)*.05f):0.f,
                        pressure*4-1,present[13-j]?1.f:0.f};
                    score+=net(x);
                }
                if(score<cut) keep[j]=0;
            }
            debt=std::max(-10.f,std::min(10.f,debt+quota*(!present[7])-(2-keep[6]-keep[7])));
        }
        if(!cap) return;
        for(int j=0;j<8;j++) {
            int key=layer*128+e[j];
            if(!keep[j]) { assert(!present[j] && pos[key]<0); ++skips; continue; }
            h.record(key);
            if(present[j]) {assert(pos[key]>=0); ++hits; continue;}
            ++reads;
            int slot=n;
            if(n==cap) {
                auto eligible=[&](int s){
                    int k=ids[s];
                    return k/128!=layer || std::find(e,e+8,unsigned(k%128))==e+8;
                };
                slot=h.victim(0,n,cap,ids,eligible);
                if(slot<0) {slot=0;while(slot<n && !eligible(slot))++slot;}
                assert(slot<n);
                pos[ids[slot]]=-1;
            } else ++n;
            ids[slot]=key;
            pos[key]=slot;
        }
    }
};
using Batch=std::vector<Row>;
extern "C" Batch *start(int n,const float *cfg){
    auto b=new Batch(n);
    for(auto &r:*b) {
        r.cap=int(cfg[0]); r.bias=cfg[1]; r.prior=cfg[2]; r.threshold=cfg[3]; r.quota=cfg[4]; cfg+=5;
        assert(r.cap==0 || (r.cap>=8 && r.cap<=3072));
    }
    return b;
}
extern "C" void step(Batch *b,int l,int v,const unsigned *e,const float *w,float *keep){
    for(auto &r:*b){ r.step(l,v,e,w,keep);e+=8;w+=8;keep+=8; }
}
extern "C" void stats(Batch *b,long *out){
    for(auto &r:*b){ *out++=r.reads; *out++=r.hits; *out++=r.skips; }
}
extern "C" void finish(Batch *b){delete b;}

extern "C" void attach(Batch *b,int row,const float *weights){
    auto &r=b->at(row);
    r.neural=true;
    std::memcpy(&r.net,weights,sizeof(Neural));
}

extern "C" void quotas(Batch *b,const float *values){
    for(auto &r:*b) r.quota=*values++;
}
