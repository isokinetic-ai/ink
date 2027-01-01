// Exact top-8 trace replay. Protect current visit in every policy.
#include "live.cpp"
#include <cstdio>
#include <array>
struct Replay {
    Row row;
    int until[3072]={};
    long misses[5]={},lost=0;
    Replay(int cap){row.cap=cap;}
    void run(int t,int v,int layer,const unsigned char *e,int policy){
        int start=128*layer;
        bool repeat=v>=18 && v<42;
        bool again=v>=6 && v<30;
        auto &r=row;
        ++r.h.visit;
        for(int j=0;j<8;j++){
            int k=start+e[j];
            assert(e[j]<128);
            r.h.record(k);
            if(r.pos[k]<0){
                if(t>=128){
                    ++misses[v<6?0:v>=42?4:1+(v-6)/12];
                    if(repeat && std::find(e-96,e-88,e[j])!=e-88) ++lost;
                }
                int slot=r.n;
                if(r.n==r.cap){
                    auto eligible=[&](int s){
                        int id=r.ids[s];
                        return id/128!=layer || std::find(e,e+8,id%128)==e+8;
                    };
                    slot=r.h.victim(0,r.n,r.cap,r.ids,[&](int s){return until[r.ids[s]]<int(r.h.visit) && eligible(s);});
                    if(slot<0){slot=0;while(slot<r.n&&!eligible(slot))++slot;}
                    assert(slot<r.n);
                    r.pos[r.ids[slot]]=-1;
                }else ++r.n;
                r.ids[slot]=k;
                r.pos[k]=slot;
            }
            if(again && (policy==1 || (policy==2 && std::find(e+96,e+104,e[j])!=e+104)))
                until[k]=r.h.visit+12;
        }
    }
};
int main(int argc,char **argv){
    for(int i=1;i<argc;i++){
        auto f=fopen(argv[i],"rb");assert(f);
        std::vector<Replay> rows;rows.reserve(9);
        for(int c:{534,867,1199})for(int p=0;p<3;p++)rows.emplace_back(c);
        unsigned char buf[385];int t=0;long overlap[2]={};
        while(auto n=fread(buf,1,sizeof buf,f)){
            assert(n==385);
            for(int v=0;v<48;v++){
                auto e=buf+1+8*v;
                int layer=v<6?v:v<42?6+(v-6)%12:v-24;
                if(t>=128 && v>=18 && v<42) for(int j=0;j<8;j++)
                    overlap[(v-18)/12]+=std::find(e-96,e-88,e[j])!=e-88;
                for(int j=0;j<9;j++)rows[j].run(t,v,layer,e,j%3);
            }
            ++t;
        }
        fclose(f);assert(t>128);
        for(int j=0;j<9;j++){
            auto &r=rows[j];
            printf("%s %d %d %d %ld %ld %ld",argv[i],t-128,r.row.cap,j%3,overlap[0],overlap[1],r.lost);
            for(auto m:r.misses)printf(" %ld",m);
            puts("");
        }
        fflush(stdout);
    }
}
