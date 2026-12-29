#include "../../Sources/Ink/ink_blend.h"
#include <cassert>
#include <cstdio>

int main() {
    InkBlend h;
    h.record(0);
    assert(h.score(0,867)==17 && h.score(0,1199)==5);
    h.visit=96;
    assert(std::abs(h.score(0,867)-(std::exp2(-1./16)+8))<1e-5);
    h.record(0);
    h.record(1);
    assert(h.score(0,867)>h.score(1,867));
    uint16_t keys[]={0,1,2,3};
    for(int i=0;i<1000;i++){
        int v=h.victim(100,4,867,keys,[](int cs){return cs==100 || cs==101;});
        assert(v==-1 || v==0 || v==1);
    }
    assert(h.victim(100,4,867,keys,[](int){return false;})==-1);
    keys[2]=keys[3]=65535;
    assert(h.victim(0,4,867,keys,[](int cs){return cs>=2;})==-1);
    h.visit=uint64_t(1)<<40;
    assert(h.score(0,867)<.001f);
    puts("blend32 decay, capacity, pool offset, pin exclusion and fallback passed");
}
