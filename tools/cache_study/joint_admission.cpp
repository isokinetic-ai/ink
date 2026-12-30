// Frozen top-four replay. Reserve room for four transient calls on every bypass policy.
#include "joint_cache.cpp"
#include <cstdio>
struct Admission:Cache{
    long bypass=0;
    void run(int capacity,int mode,int l,const unsigned *e){
        cap=capacity;
        if(!mode){step(l,e);return;}
        ++h.visit;
        for(int j=0;j<4;j++){
            int k=l*128+e[j];
            float old=h.score(k,cap);
            h.record(k);
            if(pos[k]>=0){++hits;continue;}
            ++reads;
            int s=n;
            if(n==cap-4){
                auto ok=[&](int i){return ids[i]/128!=l||std::find(e,e+4,ids[i]%128)==e+4;};
                s=h.victim(0,n,cap,ids,ok);
                if(s<0){s=0;while(s<n&&!ok(s))s++;}
                assert(s<n);
                float score=mode==1?h.score(k,cap):old;
                if(score<h.score(ids[s],cap)){bypass++;continue;}
                pos[ids[s]]=-1;
            }else ++n;
            ids[s]=k;pos[k]=s;
        }
    }
};
int main(){
    for(int i=0;i<24;i++){
        std::vector<Admission> a(9);
        for(int t=0;t<1024;t++){
            if(t==256)for(auto &r:a)r.reads=r.hits=r.bypass=0;
            for(int v=0;v<48;v++){
                int l=v<6?v:v<42?6+(v-6)%12:v-24;
                unsigned e[4];for(auto &id:e){id=getchar();assert(id<128);}
                int j=0;
                for(int c:{534,867,1199})for(int m=0;m<3;m++)a[j++].run(c,m,l,e);
            }
        }
        for(auto &r:a){assert(r.reads+r.hits==768*192);printf("%ld %ld ",r.reads,r.bypass);}
        puts("");
    }
    assert(getchar()==EOF);
}
