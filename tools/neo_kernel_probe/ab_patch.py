"""Patch a scratch checkout so decode alternates old and new kernels token by token. Never commit the result.

  git worktree add /tmp/ab HEAD && cd /tmp/ab && python3 tools/neo_kernel_probe/ab_patch.py && swift build -c release
  INK_AB=att,head .build/release/ink-server ...      prints medians of clean single-token passes every 100 tokens
  INK_AB=att,head,fake .build/release/ink-tool bench MODEL --n 160 --fill 2000 --in text.txt

att and head pick which kernels alternate (attn_rows, lm_sp_scan). fake treats every expert as loaded, so timings hold no SSD
waits (and the text is nonsense). Edits are exact string matches: if an assert fires, the engine has moved on.
"""
p='Sources/Ink/ink_engine.mm'; s=open(p).read()
def sub(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
sub('static bool att_rows(int kv_fmt) {','''static int g_ab = 1; static std::vector<double> g_abt[2];
static bool ab_is(const char *w) { static const char *e = getenv("INK_AB"); return e && strstr(e, w); }
static void ab_print() { for (int k = 0; k < 2; k++) { auto &v = g_abt[k]; std::sort(v.begin(), v.end()); if (v.size()) fprintf(stderr, "AB %s: median %.2f p25 %.2f ms over %zu clean tokens\\n", k ? "new" : "old", v[v.size()/2]*1e3, v[v.size()/4]*1e3, v.size()); } }
static bool att_rows(int kv_fmt) {
    if (ab_is("att")) return kv_fmt == KV_Q4 && g_ab;''')
sub('        if (m->lm_sp_buf && x_shared && sp_x) { lm_head_planes(x, xoff,','        if (m->lm_sp_buf && x_shared && sp_x && (g_ab || !ab_is("head"))) { lm_head_planes(x, xoff,')
i=s.rindex('static int decode_impl('); j=s.index('\n',s.index('    ink_model *m = s->m;',i))+1
s=s[:j]+'''    if (ab_is("")) { static int n = 0; if (!n) { atexit(ab_print); if (ab_is("head")) ensure_lm_q2(m, true); } g_ab = ((n >> 1) ^ n) & 1; n++; }
'''+s[j:]
j=s.index('        s->gpu_seconds = gpu_total;\n',s.index('st_gpu += gpu_total;',i))
s=s[:j]+'        if (ab_is("") && !resume_moe) g_abt[g_ab].push_back(gpu_total);\n'+s[j:]
s=s.replace('static void ensure_lm_q2(ink_model *m, bool tiles = false) {','static void ensure_lm_q2(ink_model *m, bool tiles) {',1)
s=s.replace('constexpr uint32_t LMSP_STRIDE = 5376','static void ensure_lm_q2(ink_model *m, bool tiles = false);\nconstexpr uint32_t LMSP_STRIDE = 5376',1)
open(p,'w').write(s)
s=open(p).read(); i=s.rindex('static int decode_impl('); x='        while (true) {\n            if (spec_stream) publish_early_reads(m);'; j=s.index(x,i)
s=s[:j]+'''        if (ab_is("") && spec_stream) { int32_t *g = (int32_t *)m->gpu_slot_of.contents; for (int k = 0; k < N_LAYERS * 128; k++) if (g[k] < 0) g[k] = k % (int)m->cache_slots; }
'''+s[j:]
open(p,'w').write(s)

s=open(p).read()
s=s.replace('    return all || !(window > 0.f && window <= 4.f);','    if (ab_is("head") && !g_ab) return true;\n    return all || !(window > 0.f && window <= 4.f);',1)
s=s.replace('static int g_ab = 1;','static std::vector<double> g_abw[2]; static int g_ab = 1;',1)
i=s.rindex('static int decode_impl('); j=s.index('    if (ab_is("")) { static int n = 0;',i); s=s[:j]+'    const double ab_t0 = SsdPool::mono_s();\n'+s[j:]
old='        if (ab_is("") && !resume_moe) g_abt[g_ab].push_back(gpu_total);\n'; assert s.count(old)==1
s=s.replace(old,'        if (ab_is("") && !resume_moe) { /*ab_note*/ g_abt[g_ab].push_back(gpu_total); g_abw[g_ab].push_back(SsdPool::mono_s() - ab_t0); if (g_abt[0].size() % 100 == 0 && !g_ab) { ab_print(); for (int k = 0; k < 2; k++) { auto v = g_abw[k]; std::sort(v.begin(), v.end()); if (v.size()) fprintf(stderr, "AB wall %s: median %.2f ms\\n", k ? "new" : "old", v[v.size()/2]*1e3); } } }\n')
open(p,'w').write(s)
