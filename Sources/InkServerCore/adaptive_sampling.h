#pragma once
#include <stdint.h>
#include <string.h>

// Per completion. A generated assistant header can introduce thought, text,
// or a tool name. Leave that first choice at the ordinary temperature.
typedef enum { AS_NORMAL, AS_HEADER, AS_REASONING, AS_TOOL } sampling_channel;
typedef struct {
    float base, tool, loop; // negative optional temperatures mean disabled
    float repeat_margin;
    int reasoning_start, repeat_penalties;
    int rewind_enabled, rewinds, discarded;
    sampling_channel channel;
    int start, remaining;
    int boosts, boosted_tokens, tool_tokens;
} sampling_policy;

static inline int sampling_dynamic(const sampling_policy *p) {
    return p->tool >= 0 || p->loop >= 0 || p->repeat_margin > 0;
}

static inline int repeated_span(const int32_t *tokens, int n, int start) {
    enum { span = 8, window = 192 };
    if (n - start < 2 * span) return 0;
    if (start < n - window) start = n - window;
    const int32_t *tail = tokens + n - span;
    for (int i = n - 2 * span; i >= start; --i)
        if (tokens[i] == tail[0] && !memcmp(tokens+i, tail, span * sizeof(*tokens))) return 1;
    return 0;
}

// Return the start of the second copy when a candidate completes a third
// non-overlapping copy. Zero is unambiguous because the first copy precedes it.
static inline int repeat_boundary(const sampling_policy *p, const int32_t *tokens, int n, int candidate) {
    enum { span = 8, window = 192 };
    if (p->channel != AS_REASONING ||
        n - p->reasoning_start < 3 * span - 1) return 0;
    int start = p->reasoning_start;
    if (start < n + 1 - window) start = n + 1 - window;
    const int32_t *tail = tokens + n + 1 - span;
    int previous = 0;
    for (int i = n + 1 - 2 * span; i >= start; --i) {
        if (tokens[i+span-1] == candidate && !memcmp(tokens+i, tail, (span-1)*sizeof(*tokens))) {
            if (previous) return previous;
            previous = i;
            i -= span - 1;
        }
    }
    return 0;
}

static inline int reasoning_repeat(const sampling_policy *p, const int32_t *tokens, int n, int candidate) {
    return p->repeat_margin > 0 && repeat_boundary(p, tokens, n, candidate) != 0;
}

// Consume only committed tokens. The return value controls the NEXT draw.
static inline float sampling_advance(sampling_policy *p, const int32_t *tokens, int n,
                                     int model, int think, int text, int tool, int end, int eos) {
    int32_t t = tokens[n-1];
    if (p->remaining) { p->boosted_tokens++; p->remaining--; }
    if (p->channel == AS_TOOL && p->tool >= 0) p->tool_tokens++;
    if (t == model || t == think || t == text || t == tool || t == end || t == eos) {
        p->remaining = 0;
        p->reasoning_start = n;
        p->start = n;
        p->channel = t == model ? AS_HEADER : t == think ? AS_REASONING :
                     t == tool ? AS_TOOL : AS_NORMAL;
    } else if (p->channel == AS_HEADER) {
        p->channel = AS_TOOL;
    } else if (p->channel == AS_REASONING && p->loop > p->base && !p->remaining &&
               repeated_span(tokens, n, p->start)) {
        p->remaining = 32;
        p->boosts++;
        p->start = n; // require new evidence before another burst
    }
    if (p->channel == AS_TOOL && p->tool >= 0) return p->tool;
    return p->remaining ? p->loop : p->base;
}
