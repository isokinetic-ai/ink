// Offline replay. Only fit() and the oracle may see future accesses.
#include "route_heap.h"
#include <type_traits>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Trace {
    std::vector<int> key, next;
    std::vector<int> assistant;
    explicit Trace(const char *path) {
        FILE *f=fopen(path,"rb");
        if (!f) { perror(path); exit(1); }
        unsigned char buf[refs+1];
        size_t n;
        while ((n=fread(buf,1,sizeof buf,f))) {
            if(n!=sizeof buf) exit(2);
            assistant.push_back(buf[0]!=0);
            for(int j=0;j<refs;++j) {
                int v=j/8, layer=v<6?v:v<42?6+(v-6)%12:v-24;
                if(buf[j+1]>=128) exit(3);
                key.push_back(layer*128+buf[j+1]);
            }
        }
        if(ferror(f)||key.empty()||key.size()>100000000) exit(4);
        fclose(f);
        int last[keys];
        std::fill_n(last,keys,int(key.size()));
        next.resize(key.size());
        for(int i=int(key.size())-1;i>=0;--i) {
            next[i]=last[key[i]];
            last[key[i]]=i;
        }
    }
};

// Time in eighths of a token. Decay tables saturate after 512 tokens.
constexpr int ages=4097;
float decay[ages], quick[ages];
int bucket[ages];
void init() {
    for(int i=0;i<ages;++i) {
        decay[i]=std::exp2(-i/256.0);
        quick[i]=std::exp2(-i/16.0);
        bucket[i]=int(std::log2(i+1));
    }
}
struct History {
    int last=-100000, feature=0;
    float slow=0, fast=0;
    int age(int t) const { return std::min(ages-1,t-last); }
    void update(int t,int rank,int k) {
        int a=age(t);
        slow=slow*decay[a]+1;
        fast=fast*quick[a]+1;
        last=t;
        int s=std::min(31,int(4*std::log2(slow)));
        int f=std::min(7,int(2*(fast-1)));
        feature=(((s*8+f)*2+(rank>=4))*2+(k>=768 && k<2304));
    }
};

// Fit conditional probability of reuse in the next 8 tokens given survival to age a.
constexpr int features=32*8*2*2, bins=13;
struct Table { float p[features][bins]; };
struct Counts {
    long seen[features][bins]={}, reused[features][bins]={};
    void fit(const Trace &r) {
        History h[keys];
        for(int i=0;i<int(r.key.size());i++) {
            int k=r.key[i], t=i/48;
            h[k].update(t,i%8,k);
            int f=h[k].feature;
            for(int b=0;b<bins;b++) {
                int start=t+(1<<b)-1;
                if(start+64>=int(r.key.size())/48 || r.next[i]/48<start) break;
                seen[f][b]++;
                reused[f][b]+=r.next[i]/48<start+64;
            }
        }
    }
    Table finish() {
        Table out;
        for(int f=0;f<features;f++) for(int b=0;b<bins;b++) {
            long s=0,r=0;
            for(int j=(f/32)*32;j<(f/32+1)*32;j++) { s+=seen[j][b]; r+=reused[j][b]; }
            out.p[f][b]=(reused[f][b]+32.*(r+1)/(s+2))/(seen[f][b]+32);
        }
        return out;
    }
};

struct Results {
    long misses=0,am=0,tail=0,skips=0,warm=0;
    void add(int i,bool miss,bool assistant,bool skip=false) {
        misses+=miss;
        if(assistant) {
            am+=miss;
            tail+=miss && i%8>=6;
            skips+=skip;
            warm+=miss && i>=1024*refs;
        }
    }
};

// Intrusive linked list for a constant-time LRU comparison.
struct LRU {
    int prev[keys+1],next[keys+1],size=0;
    LRU() {
        std::fill_n(prev,keys,-1);
        prev[keys]=next[keys]=keys;
    }
    void unlink(int k) {
        next[prev[k]]=next[k];
        prev[next[k]]=prev[k];
        prev[k]=-1;
    }
    bool access(int k,int slots) {
        bool miss=prev[k]<0;
        if(!miss) unlink(k);
        else if(size==slots) unlink(prev[keys]);
        else size++;
        prev[k]=keys;
        next[k]=next[keys];
        prev[next[k]]=k;
        next[keys]=k;
        return miss;
    }
};
// One-pool scalar version of the engine's ARC decode rule. Lists 0,1 are
// probation/protected. Lists 2,3 remember recently evicted keys from each.
struct Arc {
    int prev[keys+4],next[keys+4],which[keys],count[4]={},target=0;
    Arc() {
        std::fill_n(which,keys,-1);
        for(int j=keys;j<keys+4;j++) prev[j]=next[j]=j;
    }
    void remove(int k) {
        next[prev[k]]=next[k];
        prev[next[k]]=prev[k];
        --count[which[k]];
        which[k]=-1;
    }
    void add(int k,int list) {
        which[k]=list;
        ++count[list];
        int end=keys+list;
        prev[k]=prev[end];
        next[k]=end;
        next[prev[k]]=k;
        prev[end]=k;
    }
    bool access(int k,int slots) {
        int list=which[k];
        if(list==0 || list==1) {
            remove(k);
            add(k,1);
            return false;
        }
        if(list>=2) {
            int delta=std::max(1,count[5-list]/count[list]);
            target=std::clamp(target+(list==2?delta:-delta),0,slots);
            remove(k);
        }
        if(count[0]+count[1]==slots) {
            bool probation=count[0] && (count[0]>target || (list==3 && count[0]==target));
            int from=probation || !count[1]?0:1;
            int victim=next[keys+from];
            remove(victim);
            if(count[2]+count[3]==slots)
                remove(next[keys+(count[2+from]?2+from:3-from)]);
            add(victim,from+2);
        }
        add(k,list>=2?1:0);
        return true;
    }
};
Results arc_replay(const Trace &r,int slots) {
    Arc c;
    Results res;
    for(int i=0;i<int(r.key.size());i++)
        res.add(i,c.access(r.key[i],slots),r.assistant[i/refs]);
    return res;
}

Results baseline(const Trace &r,int slots,bool oracle) {
    Cache c;
    LRU lru;
    Results res;
    for(int i=0;i<int(r.key.size());i++) {
        bool miss=oracle?c.access(r.key[i],r.next[i],slots):lru.access(r.key[i],slots);
        res.add(i,miss,r.assistant[i/refs]);
    }
    return res;
}

// Sample uniformly from resident slots only when an eviction is needed.
struct Resident {
    int key[keys],pos[keys],n=0;
    unsigned state=713;
    Resident() { std::fill_n(pos,keys,-1); }
    int sample() {
        state=state*1664525u+1013904223u;
        return int((uint64_t(state)*n)>>32);
    }
};
// At the end of visit six, retrieve similar past tokens. Use their remaining
// routes as hints until this token ends. No current or future suffix is read.
struct Neighbors {
    static constexpr int window=256;
    uint64_t bits[window][12]={};
    unsigned short history[window][refs-48]={};
    float bonus[keys]={};
    void start(int token,const int *prefix) {
        int slot=token%window;
        auto &row=bits[slot];
        std::fill_n(row,12,0);
        std::fill_n(bonus,keys,0.f);
        for(int i=0;i<48;i++) row[prefix[i]/64]|=1ull<<(prefix[i]%64);
        int best[3]={},idx[3]={};
        for(int t=1;t<=std::min(token,window-1);t++) {
            int j=(token-t)%window, score=0;
            for(int i=0;i<12;i++) score+=__builtin_popcountll(row[i]&bits[j][i]);
            for(int b=0;b<3;b++) if(score>best[b]) {
                for(int u=2;u>b;u--) { best[u]=best[u-1]; idx[u]=idx[u-1]; }
                best[b]=score; idx[b]=j;
                break;
            }
        }
        for(int b=0;b<3;b++) {
            float weight=std::max(0,best[b]-10)*0.4f;
            for(int k:history[idx[b]]) bonus[k]+=weight;
        }
    }
};
template<bool learned,bool context=false>
Results replay(const Trace &r,int slots,const Table &table,int draws,float weight,int fetch,unsigned char *keep=nullptr) {
    Resident c;
    std::conditional_t<context,Neighbors,int> nn{};
    History h[keys];
    Results res;
    for(int i=0;i<int(r.key.size());i++) {
        int k=r.key[i],t=i/48;
        if constexpr(context) {
            if(i%refs==48) nn.start(i/refs,&r.key[i-48]);
            if(i%refs>=48) nn.history[i/refs%Neighbors::window][i%refs-48]=k;
        }
        bool miss=c.pos[k]<0;
        bool skip=miss && i%8>=fetch;
        if(keep) keep[i]=!skip;
        if(miss && !skip) {
            int v=c.n;
            if(c.n==slots) {
                float low=1e10;
                for(int j=0;j<draws;j++) {
                    int idx=c.sample();
                    auto &x=h[c.key[idx]];
                    int a=x.age(t);
                    float score;
                    if constexpr(learned) score=table.p[x.feature][bucket[a]];
                    else score=x.slow*decay[a]+weight*x.fast*quick[a];
                    if constexpr(context) if(i%refs>=48) score+=nn.bonus[c.key[idx]];
                    if(score<low) { v=idx; low=score; }
                }
                c.pos[c.key[v]]=-1;
            } else ++c.n;
            c.key[v]=k;
            c.pos[k]=v;
        }
        if constexpr(learned) h[k].update(t,i%8,k);
        else {
            auto &x=h[k];
            int a=x.age(t);
            x.slow=x.slow*decay[a]+1;
            x.fast=x.fast*quick[a]+1;
            x.last=t;
        }
        res.add(i,miss&&!skip,r.assistant[i/refs],skip);
    }
    return res;
}

#include "route_forest.h"

int main(int argc,char **argv) {
    if(argc<4) return 1;
    init();
    if(std::string(argv[1])=="examples") {
        for(int i=3;i<argc;i++) examples(Trace(argv[i]));
        return 0;
    }
    if(std::string(argv[1])=="mask") {
        Trace r(argv[3]);
        std::vector<unsigned char> keep(r.key.size());
        Table unused{};
        replay<false>(r,867,unused,32,16,6,keep.data());
        return fwrite(keep.data(),1,keep.size(),stdout)==keep.size()?0:1;
    }
    Forest forest;
    if(const char *path=std::getenv("INK_FOREST")) forest.load(path);
    Table table;
    if(std::string(argv[1])=="fit") {
        Counts counts;
        for(int i=3;i<argc;i++) counts.fit(Trace(argv[i]));
        table=counts.finish();
        FILE *f=fopen(argv[2],"wb");
        if(!f || fwrite(&table,sizeof table,1,f)!=1 || fclose(f)) return 2;
        return 0;
    }
    FILE *f=fopen(argv[2],"rb");
    if(!f || fread(&table,sizeof table,1,f)!=1) return 2;
    fclose(f);
    bool tune=std::string(argv[1])=="tune";
    puts("path,gib,policy,tokens,assistant,warm_tokens,misses,am,tail,skips,warm,us,kib");
    for(int arg=3;arg<argc;arg++) {
        Trace r(argv[arg]);
        int a=std::count(r.assistant.begin(),r.assistant.end(),1);
        int w=std::count(r.assistant.begin()+std::min(size_t(1024),r.assistant.size()),r.assistant.end(),1);
        for(double gib:{1.5,2.,2.5,3.,3.5}) {
            if(tune && gib!=2 && gib!=3) continue;
            int slots=int((gib*1024-711)*1048576/1617000);
            auto run=[&](const char *name,int bytes,auto fn) {
                auto start=std::chrono::steady_clock::now();
                Results z=fn();
                double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/r.assistant.size();
                printf("%s,%.1f,%s,%zu,%d,%d,%ld,%ld,%ld,%ld,%ld,%.3f,%.2f\n",argv[arg],gib,name,r.assistant.size(),a,w,z.misses,z.am,z.tail,z.skips,z.warm,us,bytes/1024.);
            };
            run("arc",sizeof(Arc),[&]{return arc_replay(r,slots);});
            if(std::string(argv[1])=="arc") continue;
            if(!forest.nodes.empty()) {
                int bytes=sizeof(Resident)+sizeof(State)*keys+forest.nodes.size()*sizeof(Node)+forest.roots.size()*sizeof(int);
                run("trees",bytes,[&]{return boosted(r,slots,forest,24);});
                if(std::string(argv[1])=="trees") continue;
            }
            run("lru",sizeof(LRU),[&]{return baseline(r,slots,false);});
            run("oracle",sizeof(Cache),[&]{return baseline(r,slots,true);});
            int mem=sizeof(Resident)+sizeof(History)*keys+sizeof(decay)+sizeof(quick);
            auto cheap=[&](const char *name,int draws,float weight,int fetch=8){
                run(name,mem,[&]{return replay<false>(r,slots,table,draws,weight,fetch);});
            };
            auto learned=[&](const char *name,int draws){
                run(name,mem+sizeof(table)+sizeof(bucket),[&]{return replay<true>(r,slots,table,draws,0,8);});
            };
            float mix=gib<=2?16:4;
            cheap("blend8",8,mix);
            cheap("blend32",32,mix);
            learned("learn32",32);
            run("context",mem+sizeof(Neighbors),[&]{return replay<false,true>(r,slots,table,32,gib<=2?16:4,8);});
            if(tune) {
                cheap("slow32",32,0);
                cheap("fixed4",32,4);
                cheap("fast32",32,16);
                learned("learn8",8);
                learned("learn64",64);
            } else {
                cheap("cold6",32,mix,6);
                cheap("cold7",32,mix,7);
            }
        }
        fflush(stdout);
    }
}
