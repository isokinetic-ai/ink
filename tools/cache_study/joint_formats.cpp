// Fixed routes isolate payload and cache capacity. Units are 1/16 bit per weight.
#include "joint_cache.cpp"
#include <cstdio>
int main(){
    constexpr int sizes[]={17,22,26,27,33,34};
    for(int i=0;i<24;i++){
        std::vector<Cache> rows(18);
        for(int t=0;t<1024;t++){
            if(t==256)for(auto &r:rows)r.reads=r.hits=0;
            for(int v=0;v<48;v++){
                int l=v<6?v:v<42?6+(v-6)%12:v-24;
                unsigned e[4];for(auto &id:e){id=getchar();assert(id<128);}
                int j=0;
                for(int cap:{534,867,1199})for(int size:sizes){
                    auto &r=rows[j++];r.cap=cap*26/size;
                    r.step(l,e);
                }
            }
        }
        for(auto &r:rows){assert(r.reads+r.hits==768*192);printf("%ld ",r.reads);}
        puts("");
    }
    assert(getchar()==EOF);
}
