// Hash-indexed variable-length Suffix Tree speculative drafter (vLLM 0.34 / SuffixDecoding style).
// Zero model weights, O(1) ring-buffer append (~5 ns/token), ~10-25 us per tree proposal.
//
// Algorithm:
// 1. Maintain a fixed power-of-2 ring corpus of tokens with sequence-boundary IDs and dual
//    2-gram / 4-gram singly-linked recency-ordered hash chains (newest first).
// 2. Given the live query history hist[0..n_hist-1], probe 4-gram (and 2-gram if needed) entry
//    points in both `local` (active request) and `global` (cross-request server corpus), then
//    extend backwards up to MAX_MATCH_EXT tokens to find the true longest suffix match L_p.
// 3. Build a frequency-weighted, probability-calibrated candidate tree via priority-first
//    expansion (up to 2 children per node, recency + match-length tie-breaking) returning
//    ink_tree_node[0..max_out-1] compatible with ink_forward_tree & online extra[M] selection.

#include "ink.h"
#include "ink_tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static constexpr uint32_t HASH_BITS = 16;
static constexpr uint32_t HASH_SIZE = 1u << HASH_BITS;
static constexpr uint32_t HASH_MASK = HASH_SIZE - 1u;
static constexpr uint64_t EMPTY_POS = UINT64_MAX;
static constexpr int MAX_MATCH_EXT  = 32;
static constexpr int MAX_SCAN_CHAIN = 64;
static constexpr int MAX_CANDS      = 64;

static inline uint32_t hash2(int32_t a, int32_t b) {
    uint64_t x = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL);
    x ^= x >> 30;
    x *= 0x94D049BB133111EBULL;
    return (uint32_t)((x >> 32) & HASH_MASK);
}

static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = hash2(a, b);
    h = (h * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(uint32_t)c * 0xBF58476D1CE4E5B9ULL) ^ (uint64_t)(uint32_t)d;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return (uint32_t)((h >> 32) & HASH_MASK);
}

struct ink_suffix_cache {
    uint64_t cap = 0;       // power of 2
    uint64_t mask = 0;      // cap - 1
    uint64_t total = 0;     // monotonic appended token count
    uint32_t cur_seq = 1;   // increments on new_seq=1

    std::vector<int32_t> tok;
    std::vector<uint32_t> seq;
    std::vector<uint64_t> prev2;
    std::vector<uint64_t> prev4;
    std::vector<uint64_t> head2;
    std::vector<uint64_t> head4;
};

ink_suffix_cache *ink_suffix_new(int capacity) {
    if (capacity < 1024) capacity = 1024;
    uint64_t cap = 1024;
    while (cap < (uint64_t)capacity && cap < (1ULL << 22)) cap <<= 1;
    ink_suffix_cache *sc = new ink_suffix_cache();
    sc->cap = cap;
    sc->mask = cap - 1;
    sc->tok.assign(cap, -1);
    sc->seq.assign(cap, 0);
    sc->prev2.assign(cap, EMPTY_POS);
    sc->prev4.assign(cap, EMPTY_POS);
    sc->head2.assign(HASH_SIZE, EMPTY_POS);
    sc->head4.assign(HASH_SIZE, EMPTY_POS);
    return sc;
}

void ink_suffix_free(ink_suffix_cache *sc) {
    delete sc;
}

void ink_suffix_reset(ink_suffix_cache *sc) {
    if (!sc) return;
    sc->total = 0;
    sc->cur_seq = 1;
    std::fill(sc->head2.begin(), sc->head2.end(), EMPTY_POS);
    std::fill(sc->head4.begin(), sc->head4.end(), EMPTY_POS);
}

void ink_suffix_add(ink_suffix_cache *sc, const int32_t *tokens, int n, int new_seq) {
    if (!sc || !tokens || n <= 0) return;
    if (new_seq) {
        sc->cur_seq++;
        if (sc->cur_seq == 0) sc->cur_seq = 1;
    }
    const uint64_t mask = sc->mask;
    const uint32_t sid = sc->cur_seq;
    for (int i = 0; i < n; i++) {
        uint64_t gp = sc->total++;
        uint64_t slot = gp & mask;
        int32_t t = tokens[i];
        sc->tok[slot] = t;
        sc->seq[slot] = sid;
        sc->prev2[slot] = EMPTY_POS;
        sc->prev4[slot] = EMPTY_POS;
        if (gp >= 1 && sc->seq[(gp - 1) & mask] == sid) {
            int32_t t1 = sc->tok[(gp - 1) & mask];
            uint32_t h2 = hash2(t1, t);
            sc->prev2[slot] = sc->head2[h2];
            sc->head2[h2] = gp;
            if (gp >= 3 && sc->seq[(gp - 3) & mask] == sid) {
                int32_t t3 = sc->tok[(gp - 3) & mask];
                int32_t t2 = sc->tok[(gp - 2) & mask];
                uint32_t h4 = hash4(t3, t2, t1, t);
                sc->prev4[slot] = sc->head4[h4];
                sc->head4[h4] = gp;
            }
        }
    }
}

struct InksHeader {
    char magic[8];     // "INKS0001"
    uint32_t count;
    uint32_t pad;
    uint64_t reserved;
};

int ink_suffix_save(const ink_suffix_cache *sc, const char *path) {
    if (!sc || !path || !path[0]) return -1;
    uint64_t n64 = sc->total < sc->cap ? sc->total : sc->cap;
    uint32_t count = (uint32_t)n64;
    uint64_t start = sc->total - n64;
    std::vector<int32_t> toks(count);
    std::vector<uint32_t> seqs(count);
    for (uint32_t i = 0; i < count; i++) {
        uint64_t slot = (start + i) & sc->mask;
        toks[i] = sc->tok[slot];
        seqs[i] = sc->seq[slot];
    }
    std::string tmp = std::string(path) + ".tmp." + std::to_string((long long)getpid());
    FILE *fp = fopen(tmp.c_str(), "wb");
    if (!fp) return -1;
    InksHeader hdr{};
    memcpy(hdr.magic, "INKS0001", 8);
    hdr.count = count;
    bool ok = fwrite(&hdr, sizeof hdr, 1, fp) == 1 &&
              (count == 0 || (fwrite(toks.data(), sizeof(int32_t), count, fp) == count &&
                              fwrite(seqs.data(), sizeof(uint32_t), count, fp) == count));
    if (fclose(fp) != 0) ok = false;
    if (!ok || rename(tmp.c_str(), path) != 0) {
        unlink(tmp.c_str());
        return -1;
    }
    return 0;
}

int ink_suffix_load(ink_suffix_cache *sc, const char *path) {
    if (!sc || !path || !path[0]) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    InksHeader hdr{};
    if (fread(&hdr, sizeof hdr, 1, fp) != 1 || memcmp(hdr.magic, "INKS0001", 8) != 0 ||
        hdr.count > (1u << 22)) {
        fclose(fp);
        return -1;
    }
    uint32_t count = hdr.count;
    std::vector<int32_t> toks(count);
    std::vector<uint32_t> seqs(count);
    bool ok = count == 0 || (fread(toks.data(), sizeof(int32_t), count, fp) == count &&
                             fread(seqs.data(), sizeof(uint32_t), count, fp) == count);
    fclose(fp);
    if (!ok) return -1;
    ink_suffix_reset(sc);
    uint32_t i = 0;
    while (i < count) {
        uint32_t j = i + 1;
        while (j < count && seqs[j] == seqs[i]) j++;
        ink_suffix_add(sc, toks.data() + i, (int)(j - i), 1);
        i = j;
    }
    return (int)count;
}

namespace {

struct MatchCand {
    const ink_suffix_cache *sc;
    uint64_t end_gp;    // corpus position matching hist[n_hist - 1]; continuation starts at end_gp + 1
    uint32_t seq_id;
    int match_len;
    float weight;       // recency * source bonus
};

static inline bool pos_alive(const ink_suffix_cache *sc, uint64_t gp) {
    return gp < sc->total && (sc->total - gp) <= sc->cap;
}

static void gather_from_cache(const ink_suffix_cache *sc, bool is_local,
                              const int32_t *hist, int n_hist, int min_match,
                              std::vector<MatchCand> &out) {
    if (!sc || sc->total < 3 || n_hist < 2) return;
    const uint64_t mask = sc->mask;
    const uint64_t max_end = is_local ? (sc->total >= 2 ? sc->total - 2 : 0) : (sc->total - 1);
    if (is_local && sc->total < 2) return;

    int32_t q0 = hist[n_hist - 1];
    int32_t q1 = hist[n_hist - 2];

    uint64_t seen[MAX_CANDS];
    int n_seen = 0;
    auto already_seen = [&](uint64_t gp) {
        for (int i = 0; i < n_seen; i++) if (seen[i] == gp) return true;
        return false;
    };

    auto eval_cand = [&](uint64_t gp, int recency_rank) {
        if (gp > max_end || !pos_alive(sc, gp)) return;
        // Must have at least 1 continuation token in the same sequence!
        if (gp + 1 >= sc->total) return;
        uint32_t sid = sc->seq[gp & mask];
        if (sc->seq[(gp + 1) & mask] != sid) return;
        if (sc->tok[gp & mask] != q0) return;
        if (gp == 0 || !pos_alive(sc, gp - 1) || sc->seq[(gp - 1) & mask] != sid || sc->tok[(gp - 1) & mask] != q1) return;
        if (already_seen(gp)) return;

        // Extend backwards up to MAX_MATCH_EXT to find true longest suffix match
        int ext_lim = std::min(MAX_MATCH_EXT, n_hist);
        int L = 2;
        while (L < ext_lim) {
            if (gp < (uint64_t)L) break;
            uint64_t bgp = gp - (uint64_t)L;
            if (!pos_alive(sc, bgp)) break;
            if (sc->seq[bgp & mask] != sid) break;
            if (sc->tok[bgp & mask] != hist[n_hist - 1 - L]) break;
            L++;
        }
        if (L < min_match) return;
        if (n_seen < MAX_CANDS) seen[n_seen++] = gp;
        // Recency decay + local-context preference (1.5x)
        float w = (is_local ? 1.5f : 1.0f) * expf(-0.04f * (float)recency_rank);
        out.push_back(MatchCand{sc, gp, sid, L, w});
    };

    // 1. Probe 4-gram chain first (fastest path to long matches)
    int n_long = 0;
    if (n_hist >= 4) {
        uint32_t h4 = hash4(hist[n_hist - 4], hist[n_hist - 3], q1, q0);
        uint64_t cur = sc->head4[h4];
        int scanned = 0;
        while (cur != EMPTY_POS && scanned < MAX_SCAN_CHAIN && (int)out.size() < MAX_CANDS) {
            if (!pos_alive(sc, cur)) break;
            size_t before = out.size();
            eval_cand(cur, scanned);
            if (out.size() > before) n_long++;
            cur = sc->prev4[cur & mask];
            scanned++;
        }
    }

    // 2. If few 4-gram matches and min_match <= 3, probe 2-gram chain for 2..3-gram matches
    if (min_match <= 3 && n_long < 8) {
        uint32_t h2 = hash2(q1, q0);
        uint64_t cur = sc->head2[h2];
        int scanned = 0;
        while (cur != EMPTY_POS && scanned < MAX_SCAN_CHAIN && (int)out.size() < MAX_CANDS) {
            if (!pos_alive(sc, cur)) break;
            eval_cand(cur, scanned);
            cur = sc->prev2[cur & mask];
            scanned++;
        }
    }
}

static inline float len_prior(int L, float total_w) {
    if (L >= 10) return 0.96f;
    if (L >= 7)  return 0.93f;
    if (L >= 5)  return 0.89f;
    if (L == 4)  return total_w >= 2.0f ? 0.85f : 0.79f;
    if (L == 3)  return total_w >= 2.5f ? 0.74f : 0.64f;
    // 2-gram matches need repetition to be trustworthy
    return total_w >= 3.0f ? 0.56f : 0.36f;
}

struct ActiveNode {
    int node_idx;
    std::vector<int> cands;   // indices into active_cands whose prefix matched up to this node
};

}  // namespace

int ink_suffix_draft_tree(const ink_suffix_cache *local, const ink_suffix_cache *global,
                          const int32_t *hist, int n_hist,
                          int max_depth, int max_out, int min_match,
                          ink_tree_node *out) {
    if (!out || max_out < 1 || !hist || n_hist < 1) return 0;
    out[0] = ink_tree_node{hist[n_hist - 1], -1, 0u, 0u, 1.0f, 1.0f};
    if (max_out == 1 || max_depth < 1 || n_hist < 2) return 1;
    if (min_match < 2) min_match = 2;
    if (max_out > 32) max_out = 32;
    if (max_depth > 15) max_depth = 15;

    std::vector<MatchCand> cands;
    cands.reserve(MAX_CANDS);
    gather_from_cache(local, true, hist, n_hist, min_match, cands);
    gather_from_cache(global, false, hist, n_hist, min_match, cands);
    if (cands.empty()) return 1;

    // Find longest match and filter to matches close to best_L (vLLM longest-match-first + voting)
    int best_L = 0;
    for (const auto &c : cands) if (c.match_len > best_L) best_L = c.match_len;
    int keep_L = best_L >= 6 ? std::max(4, best_L - 2) : (best_L >= 4 ? best_L - 1 : best_L);
    if (keep_L < min_match) keep_L = min_match;

    std::vector<MatchCand> active;
    active.reserve(cands.size());
    for (const auto &c : cands) {
        if (c.match_len >= keep_L) {
            MatchCand mc = c;
            // Weight longer matches exponentially higher in frequency voting
            mc.weight *= powf(1.35f, (float)(c.match_len - keep_L));
            active.push_back(mc);
        }
    }
    if (active.empty()) return 1;

    // Adaptive depth cap (Snowflake SuffixDecoding alpha * best_L, clamped to max_depth)
    int eff_depth = std::min(max_depth, std::max(2, best_L * 2));

    // Priority-first BFS tree expansion: each node tracks its matching candidate subset
    std::vector<ActiveNode> nodes;
    nodes.reserve(max_out);
    ActiveNode root;
    root.node_idx = 0;
    root.cands.resize(active.size());
    for (size_t i = 0; i < active.size(); i++) root.cands[i] = (int)i;
    nodes.push_back(std::move(root));

    std::vector<bool> expanded(max_out, false);
    int n_out = 1;

    while (n_out < max_out) {
        // Pick unexpanded node with highest cum_q and depth < eff_depth
        int pick = -1;
        float best_q = 0.14f;   // don't expand very low-probability leaves
        for (int u = 0; u < n_out; u++) {
            if (expanded[u]) continue;
            if ((int)out[u].depth >= eff_depth) continue;
            if (out[u].cum_q > best_q) { best_q = out[u].cum_q; pick = u; }
        }
        if (pick < 0) break;
        expanded[pick] = true;

        uint32_t d_next = out[pick].depth + 1u;
        const auto &ucands = nodes[pick].cands;

        // Frequency-weighted vote over continuation token at offset d_next
        struct Vote {
            int32_t tok;
            float w;
            int max_L;
            uint64_t best_recency;   // index order (lower = newer in active)
            std::vector<int> sub;
        };
        std::vector<Vote> votes;
        float w_tot = 0.f;
        for (int ci : ucands) {
            const MatchCand &mc = active[ci];
            uint64_t ngp = mc.end_gp + d_next;
            if (!pos_alive(mc.sc, ngp)) continue;
            if (mc.sc->seq[ngp & mc.sc->mask] != mc.seq_id) continue;
            int32_t nt = mc.sc->tok[ngp & mc.sc->mask];
            w_tot += mc.weight;
            int found = -1;
            for (size_t vi = 0; vi < votes.size(); vi++) {
                if (votes[vi].tok == nt) { found = (int)vi; break; }
            }
            if (found >= 0) {
                votes[found].w += mc.weight;
                if (mc.match_len > votes[found].max_L) votes[found].max_L = mc.match_len;
                votes[found].sub.push_back(ci);
            } else {
                Vote v{nt, mc.weight, mc.match_len, (uint64_t)ci, {ci}};
                votes.push_back(std::move(v));
            }
        }
        if (votes.empty() || w_tot <= 0.f) continue;

        std::sort(votes.begin(), votes.end(), [](const Vote &a, const Vote &b) {
            if (fabsf(a.w - b.w) > 1e-5f) return a.w > b.w;
            if (a.max_L != b.max_L) return a.max_L > b.max_L;
            return a.best_recency < b.best_recency;
        });

        // Emit up to 2 branches (rank 0 always; rank 1 if runner-up has meaningful share)
        int max_br = std::min((int)votes.size(), std::min(2, max_out - n_out));
        for (int b = 0; b < max_br; b++) {
            const Vote &v = votes[b];
            float share = v.w / w_tot;
            if (b > 0 && share < 0.22f) break;
            float prior = len_prior(v.max_L, v.w);
            // Slight depth discount along long chains
            float depth_disc = d_next <= 4 ? 1.0f : powf(0.97f, (float)(d_next - 4));
            float p_cond = std::min(0.97f, std::max(0.05f, share * prior * depth_disc));
            float cq = out[pick].cum_q * p_cond;
            if (b > 0 && cq < 0.16f) break;

            int cid = n_out++;
            out[cid] = ink_tree_node{v.tok, pick, d_next, (uint32_t)b, p_cond, cq};
            ActiveNode an;
            an.node_idx = cid;
            an.cands = v.sub;
            nodes.push_back(std::move(an));
        }
    }
    return n_out;
}

// ------------------------------------------------------------------ Workspace Suffix Indexing

namespace {

static bool skip_dir_name(const char *name) {
    if (name[0] == '.') return true; // skips ., .., .git, .build, .swiftpm, .venv, .cache, .next
    static const char *kSkip[] = {
        "node_modules", "build", "dist", "target", "__pycache__", "venv", "Pods", "DerivedData", "vendor"
    };
    for (const char *s : kSkip) if (!strcmp(name, s)) return true;
    return false;
}

static bool skip_file_ext(const char *name) {
    const char *dot = strrchr(name, '.');
    if (!dot) return false;
    static const char *kBin[] = {
        ".gguf", ".inkx", ".inks", ".inkkv", ".safetensors", ".pt", ".pth", ".onnx", ".bin", ".dat",
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".pdf", ".mp4", ".mov", ".wav", ".mp3",
        ".zip", ".tar", ".gz", ".xz", ".bz2", ".zst", ".dmg", ".pkg", ".jar", ".wasm",
        ".o", ".a", ".so", ".dylib", ".dll", ".exe", ".pyc", ".class", ".swiftmodule", ".lock"
    };
    for (const char *e : kBin) if (!strcasecmp(dot, e)) return true;
    return false;
}

struct FileCand {
    std::string path;
    time_t mtime;
    size_t size;
};

static void walk_dir(const std::string &dir, size_t max_bytes, int cap_scan,
                     std::vector<FileCand> &out, int &skipped) {
    if ((int)out.size() >= cap_scan) return;
    DIR *d = opendir(dir.c_str());
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != nullptr && (int)out.size() < cap_scan) {
        if (de->d_name[0] == '.' && (de->d_name[1] == '\0' || (de->d_name[1] == '.' && de->d_name[2] == '\0')))
            continue;
        std::string full = dir + "/" + de->d_name;
        struct stat st;
        if (lstat(full.c_str(), &st) != 0) continue;
        if (S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            if (!skip_dir_name(de->d_name)) walk_dir(full, max_bytes, cap_scan, out, skipped);
        } else if (S_ISREG(st.st_mode)) {
            if (st.st_size <= 0 || (size_t)st.st_size > max_bytes || skip_file_ext(de->d_name)) {
                skipped++;
                continue;
            }
            out.push_back(FileCand{std::move(full), st.st_mtime, (size_t)st.st_size});
        }
    }
    closedir(d);
}

static bool looks_binary(const char *buf, size_t len) {
    size_t n = len < 4096 ? len : 4096;
    for (size_t i = 0; i < n; i++) if (buf[i] == '\0') return true;
    return false;
}

}  // namespace

void ink_suffix_get_stats(const ink_suffix_cache *sc, ink_suffix_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!sc) return;
    out->total_tokens = (int)(sc->total < sc->cap ? sc->total : sc->cap);
    out->capacity = (int)sc->cap;
}

int ink_suffix_seed_text(ink_suffix_cache *sc, const struct ink_tokenizer *tok, const char *text, size_t len) {
    if (!sc || !tok || !text || len == 0) return 0;
    int need = ink_tokenize(tok, text, len, 0, nullptr, 0);
    if (need <= 0) return 0;
    std::vector<int32_t> ids((size_t)need);
    int got = ink_tokenize(tok, text, len, 0, ids.data(), need);
    if (got <= 0) return 0;
    ink_suffix_add(sc, ids.data(), got, 1);
    return got;
}

int ink_suffix_seed_file(ink_suffix_cache *sc, const struct ink_tokenizer *tok, const char *path, size_t max_file_bytes) {
    if (!sc || !tok || !path) return -1;
    if (max_file_bytes == 0) max_file_bytes = 512 * 1024;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) return -1;
    if (st.st_size <= 0 || (size_t)st.st_size > max_file_bytes) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    std::string buf((size_t)st.st_size, '\0');
    size_t nr = fread(&buf[0], 1, buf.size(), f);
    fclose(f);
    if (nr == 0 || looks_binary(buf.data(), nr)) return 0;
    return ink_suffix_seed_text(sc, tok, buf.data(), nr);
}

int ink_suffix_seed_dir(ink_suffix_cache *sc, const struct ink_tokenizer *tok, const char *path,
                        int max_files, size_t max_file_bytes, ink_suffix_stats *stats) {
    if (!sc || !tok || !path) return -1;
    if (max_files <= 0) max_files = 2000;
    if (max_file_bytes == 0) max_file_bytes = 512 * 1024;
    ink_suffix_stats local{};
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    if (S_ISREG(st.st_mode)) {
        int added = ink_suffix_seed_file(sc, tok, path, max_file_bytes);
        if (added > 0) { local.files_indexed = 1; local.tokens_added = added; }
        else local.files_skipped = 1;
    } else if (S_ISDIR(st.st_mode)) {
        std::vector<FileCand> cands;
        walk_dir(path, max_file_bytes, max_files * 2, cands, local.files_skipped);
        // Sort by mtime ascending so the most recently edited files sit at the newest head of the ring!
        std::sort(cands.begin(), cands.end(), [](const FileCand &a, const FileCand &b) {
            return a.mtime < b.mtime;
        });
        size_t start = (int)cands.size() > max_files ? (cands.size() - (size_t)max_files) : 0;
        local.files_skipped += (int)start;
        for (size_t i = start; i < cands.size(); i++) {
            int added = ink_suffix_seed_file(sc, tok, cands[i].path.c_str(), max_file_bytes);
            if (added > 0) { local.files_indexed++; local.tokens_added += added; }
            else local.files_skipped++;
        }
    } else {
        return -1;
    }
    ink_suffix_stats cur{};
    ink_suffix_get_stats(sc, &cur);
    local.total_tokens = cur.total_tokens;
    local.capacity = cur.capacity;
    if (stats) *stats = local;
    return local.tokens_added;
}
