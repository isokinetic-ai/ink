#include "live.cpp"
// Only offer residents that survive the original admissions. No new reads.
extern "C" void options(Batch *b,int l,int v,const unsigned *e,const float *w,float *keep,float *valid){
    for(auto &r:*b){
        r.step(l,v,e,w,keep);
        for(int j=0;j<128;j++) valid[j]=r.pos[l*128+j]>=0 && std::find(e,e+8,unsigned(j))==e+8;
        e+=8;w+=8;keep+=8;valid+=128;
    }
}
extern "C" void record_sub(Batch *b,int l,const int *choice){
    for(auto &r:*b){
        int j=*choice++;
        if(j<0) continue;
        assert(j<128 && r.pos[l*128+j]>=0);
        r.h.record(l*128+j);
    }
}
