#include "live.cpp"
extern "C" void residency(Batch *b,int layer,float *hot){
    for(const auto &r:*b)
        for(int i=0;i<128;i++) *hot++=r.pos[layer*128+i]>=0;
}
