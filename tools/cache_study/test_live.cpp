// Compile standalone. Deliberately force divergent histories on identical requests.
#include "live.cpp"
#include <cstdio>
#include <random>

int main(){
    const float cfg[]={534,-1,0,0,1, 534,0,0,-100,1, 534,0,0,100,1};
    auto rows=start(3,cfg);
    unsigned e[24];float w[24],keep[24];
    for(int i=0;i<24;++i){ e[i]=i%8; w[i]=.125f; }
    step(rows,0,0,e,w,keep);
    auto &rank=rows->at(0), &all=rows->at(1), &drop=rows->at(2);
    assert(rank.reads==7 && rank.skips==1 && rank.pos[7]<0 && rank.h.entries[7].slow==0);
    assert(all.reads==8 && all.pos[7]>=0 && all.skips==0);
    assert(drop.reads==6 && drop.pos[6]<0 && drop.pos[7]<0);
    step(rows,0,0,e,w,keep);
    assert(rank.hits==7 && rank.skips==2 && all.hits==8 && drop.hits==6 && drop.skips==4);
    // Promote the skipped expert into rank one. Only rows that skipped it must read.
    for(int i=0;i<3;i++) std::swap(e[8*i],e[8*i+7]);
    step(rows,0,0,e,w,keep);
    assert(rank.reads==8 && rank.skips==2 && all.reads==8 && drop.reads==7);
    assert(keep[7]==1 && keep[23]==1); // Previously loaded expert in last rank stays on.
    finish(rows);
    std::mt19937 rng(415);
    for(int cap:{8,534,867,1199}){
        Row a;
        a.cap=cap;a.bias=.15f;a.prior=.12f;a.threshold=.65f;a.quota=1;
        unsigned pool[128];
        for(unsigned i=0;i<128;i++) pool[i]=i;
        for(int i=0;i<8000;i++) {
            std::shuffle(pool,pool+128,rng);
            int layer=i%24;
            a.step(layer,i%48,pool,w,keep);
            for(int j=0;j<8;j++){
                int key=128*layer+pool[j];
                assert((a.pos[key]>=0)==bool(keep[j]));
                if(j<6) assert(keep[j]);
            }
            assert(a.n<=cap && a.hits+a.reads+a.skips==(i+1)*8);
            if(i%100==0) for(int j=0;j<a.n;j++) assert(a.pos[a.ids[j]]==j);
        }
    }
    puts("PASS: independent rows, cold skip, no phantom admission, promotion, pins, eviction and accounting");
}
