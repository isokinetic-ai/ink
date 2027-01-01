#pragma once
// Online features for a sampled victim. Times are in visits (48 per token).
struct State {
    int last=-100000, gap=0, rank=0, total=0;
    float short_count=0,medium=0,long_count=0,rank_avg=0;
    void record(int v,int r) {
        gap=v-last;
        last=v;
        rank=r;
        ++total;
        short_count=short_count*std::exp2(-gap/48.f)+1;
        medium=medium*std::exp2(-gap/384.f)+1;
        long_count=long_count*std::exp2(-gap/6144.f)+1;
        rank_avg+=.25f*(rank-rank_avg);
    }
    void features(int v,int k,float *x) const {
        int layer=k/128, now=v%48;
        int delay=layer<6?layer:layer<18?layer:layer+24;
        if(layer>=6 && layer<18) {
            while(delay<=now && delay<30) delay+=12;
        }
        if(delay<=now) delay+=48;
        x[0]=v-last;
        x[1]=gap;
        x[2]=rank;
        x[3]=short_count;
        x[4]=medium;
        x[5]=long_count;
        x[6]=rank_avg;
        x[7]=layer;
        x[8]=delay-now;
        x[9]=total*48.f/(v+48);
        x[10]=last%48;
        x[11]=layer>=6 && layer<18;
    }
};

// Negative feature marks a leaf. Indices are absolute in the flattened forest.
struct Node { int feature,left,right; float value; };
struct Forest {
    std::vector<Node> nodes;
    std::vector<int> roots;
    void load(const char *path) {
        FILE *f=fopen(path,"r");
        int trees,n;
        if(!f || fscanf(f,"%d%d",&trees,&n)!=2 || n<=0 || trees<=0) exit(8);
        nodes.resize(n);
        roots.resize(trees);
        for(int &i:roots) if(fscanf(f,"%d",&i)!=1 || i<0 || i>=n) exit(8);
        for(auto &x:nodes) {
            if(fscanf(f,"%d%d%d%f",&x.feature,&x.left,&x.right,&x.value)!=4 ||
               x.feature>=12 || (x.feature>=0 && (x.left<0 || x.right<0 || x.left>=n || x.right>=n))) exit(8);
        }
        fclose(f);
    }
    float predict(const float *x) const {
        float score=0;
        for(int i:roots) {
            while(nodes[i].feature>=0) {
                auto &node=nodes[i];
                i=x[node.feature]<=node.value?node.left:node.right;
            }
            score+=nodes[i].value;
        }
        return score;
    }
};

// Training only. Draw a recent key and label by discounted time to its next use.
void examples(const Trace &r) {
    State state[keys];
    int upcoming[keys];
    std::fill_n(upcoming,keys,int(r.key.size()));
    unsigned rng=713;
    for(int i=0;i<int(r.key.size())-64*refs;i++) {
        int k=r.key[i];
        state[k].record(i/8,i%8);
        upcoming[k]=r.next[i];
        if(i%32 || i<64*refs) continue;
        rng=rng*1664525u+1013904223u;
        int j=r.key[i-1-rng%(32*refs)];
        float x[13];
        state[j].features(i/8,j,x);
        x[12]=std::exp2(-(upcoming[j]-i)/(6.f*refs));
        if(fwrite(x,sizeof x,1,stdout)!=1) exit(9);
    }
}

Results boosted(const Trace &r,int slots,const Forest &model,int draws) {
    State h[keys];
    Resident c;
    Results res;
    for(int i=0;i<int(r.key.size());i++) {
        int k=r.key[i];
        bool miss=c.pos[k]<0;
        if(miss) {
            int v=c.n;
            if(c.n==slots) {
                float low=1e10;
                for(int j=0;j<draws;j++) {
                    int idx=c.sample(), victim=c.key[idx];
                    float x[12];
                    h[victim].features(i/8,victim,x);
                    float score=model.predict(x);
                    if(score<low) { low=score; v=idx; }
                }
                c.pos[c.key[v]]=-1;
            } else ++c.n;
            c.key[v]=k;
            c.pos[k]=v;
        }
        h[k].record(i/8,i%8);
        res.add(i,miss,r.assistant[i/refs]);
    }
    return res;
}
