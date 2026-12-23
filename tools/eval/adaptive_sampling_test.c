#include <assert.h>
#include "../../Sources/InkServerCore/adaptive_sampling.h"

enum { MODEL = 1, THINK, TEXT, TOOL, END, EOS };
static int32_t seq[512];
static int n;

static float emit(sampling_policy *p, int token) {
    seq[n++] = token;
    return sampling_advance(p, seq, n, MODEL, THINK, TEXT, TOOL, END, EOS);
}

static void trigger(sampling_policy *p) {
    assert(emit(p, MODEL) == p->base);
    assert(emit(p, THINK) == p->base);
    for (int i = 0; i < 15; ++i) assert(emit(p, 20 + i%8) == p->base);
    assert(emit(p, 27) == p->loop);
}

int main(void) {
    sampling_policy p = {.base=.6f, .tool=0, .loop=1};
    trigger(&p);
    for (int i = 0; i < 31; ++i) assert(emit(&p, 50+i) == p.loop);
    assert(emit(&p, 81) == p.base);
    assert(p.boosts == 1 && p.boosted_tokens == 32);
    trigger(&p);
    assert(emit(&p, END) == p.base);
    assert(emit(&p, MODEL) == p.base);
    assert(emit(&p, 99) == 0);
    assert(emit(&p, TOOL) == 0);
    for (int i = 0; i < 24; ++i) assert(emit(&p, 20+i%8) == 0);
    assert(emit(&p, END) == p.base);
    assert(p.tool_tokens == 26 && p.boosts == 2 && p.boosted_tokens == 33);
    emit(&p, MODEL);
    emit(&p, TEXT);
    for (int i = 0; i < 24; ++i) assert(emit(&p, 20+i%8) == p.base);
    emit(&p, THINK);
    for (int i = 0; i < 8; ++i) assert(emit(&p, 20+i) == p.base);
    for (int i = 0; i < 192; ++i) assert(emit(&p, 100+i) == p.base);
    for (int i = 0; i < 8; ++i) assert(emit(&p, 20+i) == p.base);
    assert(p.boosts == 2);
    sampling_policy other = {.base=.6f, .tool=-1, .loop=-1};
    assert(!sampling_dynamic(&other));
    assert(!other.boosts && !other.tool_tokens);
    // A temperature burst resets its own window but not the penalty history.
    sampling_policy q = {.base=.6f, .tool=-1, .loop=1, .repeat_margin=.6f};
    n = 0;
    trigger(&q);
    for (int i = 0; i < 7; ++i) {
        assert(!reasoning_repeat(&q, seq, n, 20+i));
        emit(&q, 20+i);
    }
    assert(reasoning_repeat(&q, seq, n, 27));
    assert(repeat_boundary(&q, seq, n, 27) == 10); // second copy, after MODEL + THINK
    assert(!repeat_boundary(&q, seq, n, 99));
    assert(!reasoning_repeat(&q, seq, n, 99));
    q.repeat_margin = 0;
    assert(!reasoning_repeat(&q, seq, n, 27));
    assert(repeat_boundary(&q, seq, n, 27) == 10);
    q.repeat_margin = .6f;
    emit(&q, END);
    emit(&q, THINK);
    for (int i = 0; i < 7; ++i) emit(&q, 20+i);
    assert(!reasoning_repeat(&q, seq, n, 27));
    assert(!repeat_boundary(&q, seq, n, 27));
    emit(&q, TEXT);
    for (int i = 0; i < 23; ++i) emit(&q, 20+i%8);
    assert(!reasoning_repeat(&q, seq, n, 27));
    assert(!repeat_boundary(&q, seq, n, 27));
    emit(&q, TOOL);
    for (int i = 0; i < 23; ++i) emit(&q, 20+i%8);
    assert(!reasoning_repeat(&q, seq, n, 27));
    assert(!repeat_boundary(&q, seq, n, 27));
    emit(&q, THINK);
    for (int i = 0; i < 16; ++i) emit(&q, 20+i%8);
    for (int i = 0; i < 192; ++i) emit(&q, 100+i);
    for (int i = 0; i < 7; ++i) emit(&q, 20+i);
    assert(!reasoning_repeat(&q, seq, n, 27));
    assert(!repeat_boundary(&q, seq, n, 27));
    return 0;
}
