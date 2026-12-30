// Replay teacher route IDs with the matching stored router weights. Host policy cost only.
#include "live.cpp"
#include <chrono>
#include <cstdio>
struct Visit { unsigned e[8]; float w[8]; };
int main(){
    Neural net;
    if(fread(&net,sizeof(net),1,stdin)!=1) return 1;
    std::vector<Visit> data(20*256*48);
    if(fread(data.data(),sizeof(Visit),data.size(),stdin)!=data.size()) return 2;
    fprintf(stderr,"weights %zu bytes, whole row %zu bytes\n",sizeof(net),sizeof(Row));
    puts("slots,policy,rep,us_per_token,reads,skips");
    for(int cap:{534,867,1199}) for(int rep=0;rep<10;rep++) for(int j=0;j<3;j++) {
        int mode=(j+rep)%3;
        long reads=0,skips=0;
        auto begin=std::chrono::steady_clock::now();
        for(int i=0;i<20;i++){
            Row r;
            r.cap=cap; r.neural=mode==2; r.net=net;
            r.bias=mode==0?-1:.12f; r.prior=0; r.threshold=.64f; r.quota=1;
            for(int t=0;t<256;t++) for(int v=0;v<48;v++){
                auto &item=data[(256*i+t)*48+v];
                float keep[8];
                int l=v<6?v:v<42?6+(v-6)%12:v-24;
                r.step(l,v,item.e,item.w,keep);
            }
            reads+=r.reads;
            skips+=r.skips;
        }
        double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()/5120;
        printf("%d,%s,%d,%.4f,%ld,%ld\n",cap,mode==0?"rank8":mode==1?"current":"neural",rep,us,reads,skips);
    }
}
