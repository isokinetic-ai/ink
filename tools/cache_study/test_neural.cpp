#include "live.cpp"
#include <random>
#include <cstdio>

int main() {
    // Activating a zero correction must reproduce every decision of the current gate.
    float cfg[]={867,.12f,0,.64f,1,867,.12f,0,.64f,1};
    auto batch=start(2,cfg);
    float net[97]={};
    attach(batch,1,net);
    unsigned e[16],pool[128];
    for(int i=0;i<128;i++) pool[i]=i;
    float w[16],keep[16];
    std::mt19937 rng(823);
    for(int i=0;i<8000;i++) {
        std::shuffle(pool,pool+128,rng);
        for(int j=0;j<8;j++){
            e[j]=e[j+8]=pool[j];
            w[j]=w[j+8]=float(1+rng()%20)/100.f;
        }
        step(batch,i%24,i%48,e,w,keep);
        for(int j=0;j<8;j++) assert(keep[j]==keep[j+8]);
    }
    assert(batch->at(0).reads==batch->at(1).reads);
    finish(batch);
    // High and low neural outputs on the same cold expert IDs leave different histories.
    batch=start(2,cfg);
    net[96]=10; attach(batch,0,net);
    net[96]=-10; attach(batch,1,net);
    step(batch,0,0,e,w,keep);
    assert(batch->at(0).reads==8 && batch->at(1).reads==6);
    assert(batch->at(0).pos[e[7]]>=0 && batch->at(1).pos[e[7]]==-1);
    net[96]=-10; attach(batch,0,net);
    step(batch,0,0,e,w,keep);
    assert(keep[7]==1 && keep[15]==0);
    finish(batch);
    puts("PASS: zero network parity, independent neural histories, retained hits");
}
