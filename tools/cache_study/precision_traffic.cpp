// Per-expert traffic on frozen full top-eight traces, no mixed-precision inference.
#include "live.cpp"
#include <cstdio>
int main(int argc,char **argv){
    long count[3072][5]={};
    for(int i=1;i<argc;i++){
        auto f=fopen(argv[i],"rb");assert(f);
        Row rows[3];
        int c=0;
        for(int cap:{534,867,1199}){
            auto &r=rows[c++];
            r.cap=cap;r.threshold=-100;r.prior=r.bias=0;r.quota=1;
        }
        unsigned char buf[385];int t=0;
        while(auto n=fread(buf,1,sizeof buf,f)){
            assert(n==385);
            for(int v=0;v<48;v++){
                int l=v<6?v:v<42?6+(v-6)%12:v-24;
                auto p=buf+1+8*v;
                unsigned e[8];float keep[8],w[8];
                for(int j=0;j<8;j++){
                    e[j]=p[j];w[j]=.125f;
                    assert(e[j]<128);
                    if(t<128)continue;
                    int k=128*l+e[j];
                    if(v>=6 && v<30){
                        count[k][0]++;
                        count[k][1]+=std::find(p+96,p+104,e[j])!=p+104;
                    }
                    for(int a=0;a<3;a++)count[k][2+a]+=rows[a].pos[k]<0;
                }
                for(auto &r:rows)r.step(l,v,e,w,keep);
            }
            ++t;
        }
        assert(t==4096);fclose(f);
    }
    for(auto &k:count)printf("%ld %ld %ld %ld %ld\n",k[0],k[1],k[2],k[3],k[4]);
}
