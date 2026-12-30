#pragma once
#include <algorithm>

constexpr int keys = 3072, refs = 48*8;
struct Cache {
    int heap[keys], pos[keys], priority[keys], n=0;
    Cache() { std::fill_n(pos,keys,-1); }
    void put(int i,int k) { heap[i]=k; pos[k]=i; }
    bool access(int key,int value,int slots) {
        int i=pos[key];
        bool miss=i<0;
        if (miss && n==slots) {
            pos[heap[0]]=-1;
            i=0;
        } else if (miss) i=n++;
        priority[key]=value;
        while (i && priority[heap[(i-1)/2]]<value) {
            put(i,heap[(i-1)/2]);
            i=(i-1)/2;
        }
        while (2*i+1<n) {
            int j=2*i+1;
            if (j+1<n && priority[heap[j+1]]>priority[heap[j]]) ++j;
            if (priority[heap[j]]<=value) break;
            put(i,heap[j]);
            i=j;
        }
        put(i,key);
        return miss;
    }
};

