// Cold-start, demand-loaded, fully associative cache. One file per session.
// Heap priority is next use (Belady) or negative last use (LRU).
#include <algorithm>
#include <cstdio>
#include <vector>
#include <climits>

#include "route_heap.h"

int main(int argc,char**argv) {
    puts("path,gib,slots,tokens,assistant,lru,oracle,lru_assistant,oracle_assistant");
    for(int arg=1;arg<argc;++arg) {
        FILE *f=fopen(argv[arg],"rb");
        if (!f) return 1;
        std::vector<int> ids,assistant;
        unsigned char buf[refs+1];
        size_t nr;
        while ((nr=fread(buf,1,sizeof buf,f))) {
            if(nr!=sizeof buf) return 2;
            assistant.push_back(buf[0]!=0);
            for(int j=0;j<refs;++j) {
                int v=j/8, layer=v<6?v:v<42?6+(v-6)%12:v-24;
                if(buf[j+1]>=128) return 3;
                ids.push_back(layer*128+buf[j+1]);
            }
        }
        if(ferror(f)||ids.empty()||ids.size()>INT_MAX) return 4;
        fclose(f);
        int last[keys];
        std::fill_n(last,keys,INT_MAX);
        std::vector<int> next(ids.size());
        for(int i=int(ids.size())-1;i>=0;--i) {
            next[i]=last[ids[i]];
            last[ids[i]]=i;
        }
        for(double gib: {1.5,2.,2.5,3.,3.5,4.,4.5,5.,5.5,6.}) {
            int slots=std::min(keys,int((gib*1024-711)*1048576/1617000));
            Cache lru,oracle;
            int a=0,b=0,c=0,d=0;
            for(int i=0;i<int(ids.size());++i) {
                int x=lru.access(ids[i],-i,slots),y=oracle.access(ids[i],next[i],slots);
                a+=x; b+=y;
                if(assistant[i/refs]) { c+=x; d+=y; }
            }
            if(b>a || (slots==keys && a!=b)) return 5;
            printf("%s,%.1f,%d,%zu,%ld,%d,%d,%d,%d\n",argv[arg],gib,slots,assistant.size(),
                   long(std::count(assistant.begin(),assistant.end(),1)),a,b,c,d);
        }
    }
}
