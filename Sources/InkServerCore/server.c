// ink-server: an OpenAI-compatible HTTP server for Inkling 2 Mini on ink.
//   ink-server MODEL.gguf [--host 127.0.0.1] [--port 8080] [--ctx 32768]
//                         [--reasoning-effort high] [--name inkling-2-mini]
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions,
//            POST /tokenize, POST /detokenize, POST /apply-template.
// One model, N session slots (--slots, default 4): concurrent requests are batched on the GPU.
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "grammar.h"
#include "ink.h"
#include "ink_server.h"
#include "ink_tokenizer.h"
#include "json.h"
#include "kvcache.h"

// ------------------------------------------------------------------ globals

static ink_model *g_model;
// With a helper, one of two compressions of the same model is in memory: 0 = the usual one, 1 = the larger one.
static char g_paths[2][2048];
static int g_rep;
static ink_model_opts g_mopts;
static char g_context_dir[1024];   // for the contexts they hand over, if the caller gave no cache directory; removed at the end
static ink_drafter *g_drafter;
typedef struct { char name[64]; char desc[160]; ink_lora *lora; uint64_t id; } lora_entry;
static lora_entry g_loras[16];
static int g_n_loras = 0, g_default_lora = -1;
static ink_tokenizer *g_tok;
static ink_vocab_idx *g_vidx;
static int g_ctx = 32768, g_vocab, g_spec = 0, g_slots = 4, g_dflash2 = 0;
static char g_name_buf[128] = "inkling-2-mini";
static const char *g_name = g_name_buf;
static char g_effort_buf[64] = "";
static const char *g_effort = NULL;
static int g_verbose, g_suppress_request_log;
static volatile int g_stop = 0;

static kvcache *g_kv;
static ink_suffix_cache *g_suffix;   // rolling 256K cross-request token corpus for Suffix Tree speculation
static pthread_mutex_t g_suffix_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_suffix_path[1024];     // optional <cache-dir>/suffix.inks persistence file
static float *g_work;      // sampling scratch (scheduler thread only), g_vocab floats
static int32_t *g_counts;  // per-token counts scratch (scheduler thread only), g_vocab ints

typedef struct {
    int have_dec_ms;   // 0 = unset, 1 = measured single-slot ink_decode, 2 = bootstrapped from batch
    int neo;
    int has_na;        // 1 = Apple10+ Neural Accelerators (M5+), 0 = M1-M4
    double dec_ms_ema;
    double draft_ms_ema;
    float extra[17];
    float rank_hit[4];
    float rank_pred[4];
    float depth_hit[8];
    float depth_pred[8];
} spec_cal_t;
static spec_cal_t g_cal;

static void spec_cal_init(const ink_model *m) {
    static const float kM5[17] = {
        0.f, 0.00f, 0.31f, 0.56f, 0.80f, 1.05f, 1.34f, 1.45f, 1.86f,
        2.10f, 2.35f, 2.60f, 2.85f, 3.10f, 3.35f, 3.60f, 3.85f
    };
    static const float kM4[17] = {
        0.f, 0.00f, 0.47f, 0.84f, 1.21f, 1.70f, 2.18f, 2.63f, 3.08f,
        3.60f, 4.12f, 4.65f, 5.20f, 5.72f, 6.25f, 6.77f, 7.30f
    };
    static const float kNeo[17] = {
        0.f, 0.00f, 0.25f, 0.46f, 0.74f, 1.08f, 1.33f, 1.73f, 2.08f,
        2.43f, 2.78f, 3.13f, 3.48f, 3.83f, 4.18f, 4.53f, 4.88f
    };
    static const float kNeo6[17] = {
        0.f, 0.00f, 0.39f, 0.51f, 0.88f, 1.26f, 1.53f, 2.02f, 2.29f,
        2.64f, 2.99f, 3.34f, 3.69f, 4.04f, 4.39f, 4.74f, 5.09f
    };
    static const float kNeo4[17] = {
        0.f, 0.00f, 0.46f, 0.58f, 0.99f, 1.32f, 1.62f, 2.11f, 2.48f,
        2.85f, 3.22f, 3.59f, 3.96f, 4.33f, 4.70f, 5.07f, 5.44f
    };
    int na = ink_model_has_neural_accel(m);
    int tk = ink_model_top_k(m);
    memset(&g_cal, 0, sizeof g_cal);
    g_cal.has_na = na;
    g_cal.neo = ink_model_is_neo_hybrid(m);
    g_cal.draft_ms_ema = na ? 3.0 : (g_cal.neo ? 15.0 : 13.0);
    if (g_cal.neo && !na) {
        g_cal.dec_ms_ema = tk <= 4 ? 38.0 : (tk <= 6 ? 46.0 : 56.5);
        g_cal.have_dec_ms = 2;
    }
    const float *neo_extra = tk <= 4 ? kNeo4 : (tk <= 6 ? kNeo6 : kNeo);
    memcpy(g_cal.extra, na ? kM5 : (g_cal.neo ? neo_extra : kM4), sizeof g_cal.extra);
    g_cal.rank_hit[0] = g_cal.rank_pred[0] = 4.f;
    g_cal.rank_hit[1] = g_cal.rank_pred[1] = 2.f;
    g_cal.rank_hit[2] = g_cal.rank_pred[2] = 1.f;
    g_cal.rank_hit[3] = g_cal.rank_pred[3] = 0.5f;
    g_cal.depth_hit[1] = 4.5f; g_cal.depth_pred[1] = 3.5f;
    for (int d = 2; d < 8; d++) { g_cal.depth_hit[d] = 3.0f; g_cal.depth_pred[d] = 3.0f; }
}

static int32_t T_USER, T_MODEL, T_SYSTEM, T_TOOL, T_TEXT, T_THINK, T_END, T_EOS, T_EOT, T_XML, T_TOOLJSON;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t splitmix(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static void rand_id(char *out, const char *prefix) {
    static uint64_t s;
    static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&m);
    if (!s) s = (uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32);
    uint64_t a = splitmix(&s), b = splitmix(&s);
    pthread_mutex_unlock(&m);
    sprintf(out, "%s%016llx%08llx", prefix, (unsigned long long)a, (unsigned long long)(b & 0xffffffffu));
}

// ------------------------------------------------------------------ HTTP

typedef struct {
    int fd;
    char *buf;
    size_t n, cap;
} conn;

typedef struct {
    char method[16], path[512];
    char *body;
    size_t body_len;
    int keep_alive;
} http_req;

static int write_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static const char *status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default: return "Error";
    }
}

static const char *CORS = "Access-Control-Allow-Origin: *\r\n"
                          "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                          "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

static int send_response(int fd, int code, const char *ctype, const char *body, size_t n, int keep_alive) {
    char head[1024];
    int h = snprintf(head, sizeof head, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%sConnection: %s\r\n\r\n",
                     code, status_text(code), ctype, n, CORS, keep_alive ? "keep-alive" : "close");
    if (write_all(fd, head, (size_t)h)) return -1;
    return n ? write_all(fd, body, n) : 0;
}

static int send_json(int fd, int code, sbuf *b, int keep_alive) {
    return send_response(fd, code, "application/json", b->p ? b->p : "", b->n, keep_alive);
}

static int send_error(int fd, int code, const char *type, const char *msg, int keep_alive) {
    sbuf b = {0};
    sb_puts(&b, "{\"error\":{\"message\":");
    sb_json_str(&b, msg, strlen(msg));
    sb_puts(&b, ",\"type\":");
    sb_json_str(&b, type, strlen(type));
    sb_printf(&b, ",\"code\":%d}}", code);
    int r = send_json(fd, code, &b, keep_alive);
    sb_free(&b);
    return r;
}

static char *find_crlf2(char *p, size_t n) {
    for (size_t i = 0; i + 3 < n; i++)
        if (p[i] == '\r' && p[i + 1] == '\n' && p[i + 2] == '\r' && p[i + 3] == '\n') return p + i;
    return NULL;
}

static int conn_fill(conn *c) {
    if (c->n + 65536 > c->cap) {
        c->cap = c->cap ? c->cap * 2 : 131072;
        c->buf = realloc(c->buf, c->cap);
    }
    ssize_t r;
    do r = read(c->fd, c->buf + c->n, c->cap - c->n - 1);
    while (r < 0 && errno == EINTR);
    if (r <= 0) return -1;
    c->n += (size_t)r;
    return 0;
}

// Reads one request. Returns 0, -1 on a closed or broken connection, or an HTTP status to reply with.
static int read_request(conn *c, http_req *r) {
    memset(r, 0, sizeof *r);
    char *end;
    while (!(end = find_crlf2(c->buf, c->n))) {
        if (c->n > 65536) return 413;
        if (conn_fill(c)) return -1;
    }
    size_t head_len = (size_t)(end - c->buf) + 4;
    *end = 0;
    char *line = c->buf, *nl = strstr(line, "\r\n");
    if (nl) *nl = 0;
    char version[16] = "";
    if (sscanf(line, "%15s %511s %15s", r->method, r->path, version) < 2) return 400;
    r->keep_alive = strcmp(version, "HTTP/1.0") != 0;
    size_t clen = 0;
    for (char *h = nl ? nl + 2 : NULL; h && *h;) {
        char *e = strstr(h, "\r\n");
        if (e) *e = 0;
        char *colon = strchr(h, ':');
        if (colon) {
            *colon = 0;
            char *v = colon + 1;
            while (*v == ' ' || *v == '\t') v++;
            if (!strcasecmp(h, "content-length")) clen = (size_t)strtoull(v, NULL, 10);
            else if (!strcasecmp(h, "connection")) r->keep_alive = strcasecmp(v, "close") != 0;
            else if (!strcasecmp(h, "transfer-encoding") && strcasecmp(v, "identity")) return 400;
        }
        h = e ? e + 2 : NULL;
    }
    if (clen > (64u << 20)) return 413;
    while (c->n < head_len + clen)
        if (conn_fill(c)) return -1;
    r->body = malloc(clen + 1);
    memcpy(r->body, c->buf + head_len, clen);
    r->body[clen] = 0;
    r->body_len = clen;
    memmove(c->buf, c->buf + head_len + clen, c->n - head_len - clen);
    c->n -= head_len + clen;
    return 0;
}

// ------------------------------------------------------------------ prompt building

// A prompt is built from control tokens and text runs; adjacent text is tokenized together, and
// text is never scanned for control tokens, so message content cannot inject them.
typedef struct {
    sbuf text;       // the rendered prompt as a string (for /apply-template and logs)
    sbuf pending;    // text not yet tokenized
    int32_t *toks;
    int n, cap;
    int last_msg;    // token index where the last message starts (a checkpoint boundary)
    int allow_think; // 1 when reasoning_effort > 0
} prompt_t;

static void pt_push(prompt_t *p, int32_t t) {
    if (p->n == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 1024;
        p->toks = realloc(p->toks, (size_t)p->cap * sizeof *p->toks);
    }
    p->toks[p->n++] = t;
}

static void pt_flush(prompt_t *p) {
    if (!p->pending.n) return;
    int need = ink_tokenize(g_tok, p->pending.p, p->pending.n, 0, NULL, 0);
    while (p->n + need > p->cap) {
        p->cap = p->cap ? p->cap * 2 : 1024;
        p->toks = realloc(p->toks, (size_t)p->cap * sizeof *p->toks);
    }
    p->n += ink_tokenize(g_tok, p->pending.p, p->pending.n, 0, p->toks + p->n, p->cap - p->n);
    p->pending.n = 0;
}

static void pt_text(prompt_t *p, const char *s, size_t n) {
    sb_put(&p->text, s, n);
    sb_put(&p->pending, s, n);
}
static void pt_texts(prompt_t *p, const char *s) { pt_text(p, s, strlen(s)); }

static void pt_special(prompt_t *p, int32_t id) {
    pt_flush(p);
    size_t n;
    const char *s = ink_token_piece(g_tok, id, &n);
    sb_put(&p->text, s, n);
    pt_push(p, id);
}

static void pt_free(prompt_t *p) {
    sb_free(&p->text);
    sb_free(&p->pending);
    free(p->toks);
}

// Shortest decimal that round-trips, as Python prints floats.
static void fmt_float(char *out, size_t n, double v) {
    for (int prec = 1; prec <= 17; prec++) {
        snprintf(out, n, "%.*g", prec, v);
        if (strtod(out, NULL) == v) break;
    }
    if (!strchr(out, '.') && !strchr(out, 'e')) strncat(out, ".0", n - strlen(out) - 1);
}

// The reasoning effort: a name or a number in [0, 0.99]. Writes the template's text for it.
static int effort_text(const jval *v, const char *server_default, char *out, size_t n, char *err, size_t errlen) {
    static const struct { const char *k; double v; } map[] = {
        {"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7}, {"high", 0.9}, {"xhigh", 0.99}, {"max", 0.99}};
    double num = 0.9;
    const char *name = v && v->t == J_STR ? v->str : (!v || v->t == J_NULL) ? server_default : NULL;
    if (name) {
        char key[32];
        size_t a = 0, b = strlen(name);
        while (a < b && (name[a] == ' ' || name[a] == '\t' || name[a] == '\n')) a++;
        while (b > a && (name[b - 1] == ' ' || name[b - 1] == '\t' || name[b - 1] == '\n')) b--;
        snprintf(key, sizeof key, "%.*s", (int)(b - a), name + a);
        int found = 0;
        for (size_t i = 0; i < sizeof map / sizeof map[0]; i++)
            if (!strcmp(map[i].k, key)) { num = map[i].v; found = 1; }
        if (!found) {
            char *e;
            num = strtod(key, &e);
            if (!key[0] || *e) { snprintf(err, errlen, "Unknown reasoning_effort: %s", name); return -1; }
        }
    } else if (v && v->t == J_NUM) {
        num = v->num;
    } else if (v) {
        snprintf(err, errlen, "reasoning_effort must be a string or a number");
        return -1;
    }
    if (num < 0.0 || num > 0.99) { snprintf(err, errlen, "reasoning_effort must be in [0.0, 0.99]"); return -1; }
    if (num == 0.0) snprintf(out, n, "0");
    else fmt_float(out, n, num);
    return 0;
}

static const jval *msg_tool_calls(const jval *m) {
    const jval *tc = json_get(m, "tool_calls");
    return tc && tc->t == J_ARR && tc->n ? tc : NULL;
}

static int nonempty_str(const jval *v) { return v && v->t == J_STR && v->len; }

// Renders the Inkling 2 chat template (tokenizer.chat_template in the GGUF).
static int render_chat(const jval *req, prompt_t *p, char *err, size_t errlen) {
    const jval *msgs = json_get(req, "messages");
    if (!msgs || msgs->t != J_ARR) { snprintf(err, errlen, "messages must be an array"); return -1; }
    const jval *kw = json_get(req, "chat_template_kwargs");
    const jval *eff = json_get(req, "reasoning_effort");
    if (!eff || eff->t == J_NULL) eff = json_get(kw, "reasoning_effort");
    char efftxt[48];
    if (effort_text(eff, g_effort, efftxt, sizeof efftxt, err, errlen)) return -1;
    p->allow_think = strcmp(efftxt, "0") != 0;
    const int goes_on = json_bool(json_get(req, "continue_thought"), 0);     // from the thought in the last message, maybe another model's
    // With a response format, "response_only" allows no thinking and no tool calls. The prompt stays the same, so its
    // cache still matches, which a different effort or tool list would prevent.
    if (json_bool(json_get(req, "response_only"), 0)) p->allow_think = 0;

    const jval *tools = json_get(req, "tools");
    const char *choice = json_str(json_get(req, "tool_choice"), "auto");
    if (tools && tools->t == J_ARR && tools->n && strcmp(choice, "none")) {
        pt_special(p, T_SYSTEM);
        pt_texts(p, "tool_declare");
        pt_special(p, T_XML);
        pt_texts(p, "[");
        for (size_t i = 0; i < tools->n; i++) {
            const jval *tool = tools->items[i], *fn = json_get(tool, "function");
            if (!fn) fn = tool;
            const char *name = json_str(json_get(fn, "name"), NULL);
            if (!name) { snprintf(err, errlen, "tools[%zu] has no function name", i); return -1; }
            const jval *desc = json_get(fn, "description"), *params = json_get(fn, "parameters");
            const char *type = json_str(json_get(tool, "type"), "");
            // Keys in sorted order: description, name, parameters, type.
            pt_texts(p, i ? ",{\"description\":" : "{\"description\":");
            sbuf b = {0};
            sb_json_str(&b, nonempty_str(desc) ? desc->str : "", nonempty_str(desc) ? desc->len : 0);
            sb_puts(&b, ",\"name\":");
            sb_json_str(&b, name, strlen(name));
            sb_puts(&b, ",\"parameters\":");
            if (params && params->t != J_NULL && !(params->t == J_OBJ && !params->n)) json_write(&b, params, 1);
            else sb_puts(&b, "{}");
            sb_puts(&b, ",\"type\":");
            sb_json_str(&b, type[0] ? type : "function", type[0] ? strlen(type) : 8);
            sb_puts(&b, "}");
            pt_text(p, b.p, b.n);
            sb_free(&b);
        }
        pt_texts(p, "]");
        pt_special(p, T_END);
    }

    int effort_emitted = 0;
    if (goes_on && !(msgs->n && !strcmp(json_str(json_get(msgs->items[msgs->n - 1], "role"), ""), "assistant"))) {
        snprintf(err, errlen, "continue_thought needs a last message with only a thought");
        return -1;
    }
    for (size_t i = 0; i < msgs->n; i++) {
        const jval *m = msgs->items[i];
        const char *role = json_str(json_get(m, "role"), "");
        int32_t rt;
        if (!strcmp(role, "user")) rt = T_USER;
        else if (!strcmp(role, "assistant")) rt = T_MODEL;
        else if (!strcmp(role, "system") || !strcmp(role, "developer")) rt = T_SYSTEM;
        else if (!strcmp(role, "tool")) rt = T_TOOL;
        else { snprintf(err, errlen, "Unknown message role: %s", role); return -1; }
        int is_asst = rt == T_MODEL;
        if (!effort_emitted && rt != T_SYSTEM) {
            pt_special(p, T_SYSTEM);
            pt_special(p, T_TEXT);
            pt_texts(p, "Thinking effort level: ");
            pt_texts(p, efftxt);
            pt_special(p, T_END);
            effort_emitted = 1;
        }
        // Header: the role token, plus the tool's or assistant's name.
        const char *hname = NULL;
        if (rt == T_TOOL) {
            hname = nonempty_str(json_get(m, "name")) ? json_get(m, "name")->str : NULL;
            const char *id = json_str(json_get(m, "tool_call_id"), NULL);
            for (size_t k = 0; !hname && id && id[0] && k < msgs->n; k++) {
                const jval *prev = msgs->items[k], *tcs = msg_tool_calls(prev);
                if (!tcs || strcmp(json_str(json_get(prev, "role"), ""), "assistant")) continue;
                for (size_t q = 0; q < tcs->n; q++) {
                    const jval *tc = tcs->items[q];
                    const char *fname = json_str(json_get(json_get(tc, "function"), "name"), NULL);
                    if (fname && !strcmp(json_str(json_get(tc, "id"), ""), id)) hname = fname;
                }
            }
        } else if (is_asst && nonempty_str(json_get(m, "name"))) {
            hname = json_get(m, "name")->str;
        }
        pt_flush(p);
        p->last_msg = p->n;
#define HEADER() do { pt_special(p, rt); if (hname) pt_texts(p, hname); } while (0)
        const jval *rc = json_get(m, "reasoning_content");
        if (!nonempty_str(rc)) rc = json_get(m, "reasoning");
        const jval *tcs = is_asst ? msg_tool_calls(m) : NULL;
        if (is_asst && nonempty_str(rc)) {
            HEADER();
            pt_special(p, T_THINK);
            pt_text(p, rc->str, rc->len);
            pt_special(p, T_END);
        }
        const jval *content = json_get(m, "content");
        if (content && content->t == J_STR) {
            if (content->len || !(is_asst && (tcs || nonempty_str(rc)))) {
                HEADER();
                pt_special(p, T_TEXT);
                pt_text(p, content->str, content->len);
                pt_special(p, T_END);
            }
        } else if (content && content->t == J_ARR) {
            for (size_t k = 0; k < content->n; k++) {
                const jval *part = content->items[k];
                const char *type = json_str(json_get(part, "type"), NULL);
                if (part->t == J_STR || !type || !strcmp(type, "text") || !strcmp(type, "input_text")) {
                    const jval *tx = part->t == J_STR ? part : json_get(part, "text");
                    HEADER();
                    pt_special(p, T_TEXT);
                    if (tx && tx->t == J_STR) pt_text(p, tx->str, tx->len);
                    pt_special(p, T_END);
                } else if (!strcmp(type, "image") || !strcmp(type, "input_image") || !strcmp(type, "image_url")) {
                    snprintf(err, errlen, "image input is not supported by ink");
                    return -1;
                } else {
                    snprintf(err, errlen, "Unsupported content part type: %s", type);
                    return -1;
                }
            }
        }
        for (size_t k = 0; tcs && k < tcs->n; k++) {
            const jval *fn = json_get(tcs->items[k], "function");
            const char *fname = json_str(json_get(fn, "name"), NULL);
            if (!fname) { snprintf(err, errlen, "tool call function name must be a string"); return -1; }
            if (hname && strcmp(hname, fname)) {
                snprintf(err, errlen, "assistant name %s does not match its tool call %s", hname, fname);
                return -1;
            }
            const jval *args = json_get(fn, "arguments");
            jval *parsed = NULL;
            if (args && args->t == J_STR) {   // OpenAI sends arguments as a JSON string
                char perr[128];
                parsed = args->len ? json_parse(args->str, args->len, perr, sizeof perr) : NULL;
                if (args->len && !parsed) { snprintf(err, errlen, "tool call arguments are not valid JSON: %s", perr); return -1; }
                args = parsed;
            }
            if (args && args->t != J_NULL && args->t != J_OBJ) {
                json_free(parsed);
                snprintf(err, errlen, "tool call arguments must be an object");
                return -1;
            }
            pt_special(p, T_MODEL);
            pt_texts(p, fname);
            pt_special(p, T_TOOLJSON);
            sbuf b = {0};
            sb_puts(&b, "{\"name\":");
            sb_json_str(&b, fname, strlen(fname));
            sb_puts(&b, ",\"args\":{");
            size_t na = args && args->t == J_OBJ ? args->n : 0;
            size_t *ord = malloc((na ? na : 1) * sizeof *ord);
            for (size_t q = 0; q < na; q++) ord[q] = q;
            for (size_t q = 1; q < na; q++)   // top-level keys sorted (dictsort), values as given
                for (size_t r = q; r > 0 && strcmp(args->keys[ord[r]], args->keys[ord[r - 1]]) < 0; r--) {
                    size_t x = ord[r]; ord[r] = ord[r - 1]; ord[r - 1] = x;
                }
            for (size_t q = 0; q < na; q++) {
                if (q) sb_puts(&b, ",");
                sb_json_str(&b, args->keys[ord[q]], strlen(args->keys[ord[q]]));
                sb_puts(&b, ":");
                json_write(&b, args->items[ord[q]], 0);
            }
            free(ord);
            sb_puts(&b, "}}");
            pt_text(p, b.p, b.n);
            sb_free(&b);
            json_free(parsed);
            pt_special(p, T_END);
        }
        if (is_asst && goes_on && i + 1 == msgs->n) {
            if (!nonempty_str(rc) || tcs || nonempty_str(content)) { snprintf(err, errlen, "continue_thought needs a last message with only a thought"); return -1; }
            pt_special(p, T_MODEL);
        } else if (is_asst) pt_special(p, T_EOS);
#undef HEADER
    }
    if (!effort_emitted) {
        pt_special(p, T_SYSTEM);
        pt_special(p, T_TEXT);
        pt_texts(p, "Thinking effort level: ");
        pt_texts(p, efftxt);
        pt_special(p, T_END);
    }
    pt_flush(p);
    return 0;
}

// ------------------------------------------------------------------ sampling
#include "adaptive_sampling.h"

typedef struct {
    sampling_policy policy;
    float temperature, top_p, min_p, presence, frequency;
    int top_k;
    int think_budget;  // tokens of thinking after which the thought is closed, 0 = no limit
    int blocked_first; // token ID plus one, only for the replacement draw
    uint64_t rng;
    const jval *logit_bias;
    int helper;        // answer with the larger compression of the model
    int unsure;        // tokens of its thoughts so far at which the model had no clear choice
    int thinking;      // the token drawn next belongs to a thought
    int stop_thought;  // end the reply after a thought with this many unsure tokens in it and before it. -1: after any thought
    int halt;          // set once that has happened
} samp_t;

typedef struct { int32_t id; float p; } cand;

static int cmp_cand(const void *a, const void *b) {
    float x = ((const cand *)a)->p, y = ((const cand *)b)->p;
    return x < y ? 1 : x > y ? -1 : 0;
}

static double rand01(uint64_t *rng) {
    return (double)(splitmix(rng) >> 11) * (1.0 / 9007199254740992.0);
}

// Samples one token from `logits` under `sp`. When draft_tok >= 0, performs exact lossless
// speculative rejection sampling against the point-mass draft distribution q = delta_{draft_tok}:
// accepts draft_tok with probability p(draft_tok), otherwise samples from p(v) / (1 - p(draft_tok))
// over v != draft_tok. The resulting token distribution is mathematically identical to plain sample().
// Many of these within one turn mark the turns that sink a task (docs/NEO_FULL_MODEL.md, "Borrowing a larger model"). Only thoughts
// count: calls are written with confidence even when the plan behind them is wrong.
static const float k_unsure = 1.8f;
static void note_drawn(samp_t *sp, const ink_session *s, int rows) {
    for (int i = 0; sp->thinking && i < rows; i++) sp->unsure += ink_drawn_doubt(s, i) > k_unsure;
}
static int sample_or_accept(const float *logits, samp_t *sp, const int32_t *gen, int n_gen,
                            int32_t draft_tok, int *accepted, int32_t gpu_argmax, const ink_grammar *gr) {
    if (accepted) *accepted = 0;
    if (sp->blocked_first && !n_gen) {
        memcpy(g_work, logits, (size_t)g_vocab * sizeof *logits);
        g_work[sp->blocked_first - 1] = -INFINITY;
        logits = g_work;
        gpu_argmax = -1;
    }
    const int has_bias = sp->logit_bias && sp->logit_bias->t == J_OBJ && sp->logit_bias->n > 0;
    const int has_pen = sp->presence != 0 || sp->frequency != 0;
    const int greedy = sp->temperature <= 0 || sp->top_k == 1;
    if (greedy && sp->policy.repeat_margin <= 0 && !has_bias && !has_pen && gpu_argmax >= 0 && (!gr || ink_grammar_accepts(gr, gpu_argmax))) {
        if (accepted && draft_tok >= 0 && gpu_argmax == draft_tok) *accepted = 1;
        return gpu_argmax;
    }
    if (sp->thinking) sp->unsure += ink_logits_doubt(logits) > k_unsure;
    const float *w = logits;
    if (has_bias || has_pen) {
        float *mw = g_work;
        memcpy(mw, logits, (size_t)g_vocab * sizeof *mw);
        if (has_bias)
            for (size_t i = 0; i < sp->logit_bias->n; i++) {
                long id = strtol(sp->logit_bias->keys[i], NULL, 10);
                if (id >= 0 && id < g_vocab) mw[id] += (float)json_num(sp->logit_bias->items[i], 0);
            }
        if (has_pen) {
            for (int i = 0; i < n_gen; i++) g_counts[gen[i]]++;
            for (int i = 0; i < n_gen; i++) {
                int32_t t = gen[i];
                if (g_counts[t] <= 0) continue;
                mw[t] -= sp->presence + sp->frequency * (float)g_counts[t];
                g_counts[t] = 0;
            }
        }
        w = mw;
    }
    int best = -1;
    if (!has_bias && !has_pen && gpu_argmax >= 0 && (!gr || ink_grammar_accepts(gr, gpu_argmax))) {
        best = gpu_argmax;
    } else if (!gr) {
        best = 0;
        for (int i = 1; i < g_vocab; i++) if (w[i] > w[best]) best = i;
    } else {
        float best_v = -INFINITY;
        for (int i = 0; i < g_vocab; i++) {
            if (w[i] > best_v && ink_grammar_accepts(gr, i)) {
                best_v = w[i];
                best = i;
            }
        }
        if (best < 0) best = 0;
    }
    if (reasoning_repeat(&sp->policy, gen, n_gen, best)) {
        // Close even an extreme logit gap before min-p and nucleus filtering.
        // Leave the distribution alone when the grammar forces one token.
        int alt = -1;
        float second = -INFINITY;
        for (int i = 0; i < g_vocab; ++i) {
            if (i != best && w[i] > second && (!gr || ink_grammar_accepts(gr, i))) {
                second = w[i];
                alt = i;
            }
        }
        if (alt >= 0) {
            if (w != g_work) memcpy(g_work, w, (size_t)g_vocab * sizeof *w);
            g_work[best] = second - sp->policy.repeat_margin;
            w = g_work;
            best = alt;
            sp->policy.repeat_penalties++;
        }
    }
    if (greedy) {
        if (accepted && draft_tok >= 0 && best == draft_tok) *accepted = 1;
        return best;
    }

    const float inv = 1.f / sp->temperature, mx = w[best];
    const int trunc = sp->top_k > 0 || sp->top_p < 1.f;
    // Tokens below e^-cut of the top token are dropped; their total mass is negligible.
    const float cut = trunc ? 12.f : 40.f;
    static cand *c;
    if (!c) c = malloc((size_t)g_vocab * sizeof *c);
    int n = 0;
    double sum = 0;
    for (int i = 0; i < g_vocab; i++) {
        float z = (w[i] - mx) * inv;
        if (!(z > -cut)) continue;
        if (gr && !ink_grammar_accepts(gr, i)) continue;
        float p = expf(z);
        if (p < sp->min_p) continue;
        c[n].id = i;
        c[n].p = p;
        sum += p;
        n++;
    }
    if (trunc) {
        qsort(c, (size_t)n, sizeof *c, cmp_cand);
        if (sp->top_k > 0 && n > sp->top_k) n = sp->top_k;
        double tot = 0;
        for (int i = 0; i < n; i++) tot += c[i].p;
        if (sp->top_p < 1.f) {
            double acc = 0;
            for (int i = 0; i < n; i++) {
                acc += c[i].p;
                if (acc >= sp->top_p * tot) { n = i + 1; break; }
            }
        }
        sum = 0;
        for (int i = 0; i < n; i++) sum += c[i].p;
    }
    if (draft_tok >= 0 && sum > 0) {
        int di = -1;
        for (int i = 0; i < n; i++) if (c[i].id == draft_tok) { di = i; break; }
        double pd = di >= 0 ? (double)c[di].p / sum : 0.0;
        if (rand01(&sp->rng) < pd) {
            if (accepted) *accepted = 1;
            return draft_tok;
        }
        double rem = sum - (di >= 0 ? (double)c[di].p : 0.0);
        if (rem <= 0.0) {
            if (accepted) *accepted = 1;
            return draft_tok;
        }
        double r = rand01(&sp->rng) * rem;
        int last = -1;
        for (int i = 0; i < n; i++) {
            if (i == di) continue;
            last = i;
            r -= c[i].p;
            if (r <= 0) return c[i].id;
        }
        return last >= 0 ? c[last].id : best;
    }
    double r = rand01(&sp->rng) * sum;
    for (int i = 0; i < n; i++) {
        r -= c[i].p;
        if (r <= 0) return c[i].id;
    }
    return n ? c[n - 1].id : best;
}

static int lookup_draft(const int32_t *hist, int n_hist, int want, int32_t *out, int min_n) {
    if (want <= 0 || n_hist < min_n + 1) return 0;
    for (int ng = 4; ng >= min_n; ng--) {
        if (n_hist < ng + 1) continue;
        const int32_t *tail = hist + n_hist - ng;
        for (int p = n_hist - ng - 1; p >= 0; p--) {
            int ok = 1;
            for (int k = 0; k < ng; k++) if (hist[p + k] != tail[k]) { ok = 0; break; }
            if (!ok) continue;
            int avail = n_hist - (p + ng);
            int take = avail < want ? avail : want;
            memcpy(out, hist + p + ng, (size_t)take * sizeof *out);
            return take;
        }
    }
    return 0;
}

// ------------------------------------------------------------------ output parsing and streaming

enum { ST_IDLE, ST_HEAD, ST_THINK, ST_TEXT, ST_TOOL };

typedef struct {
    int fd, stream, chat, include_usage;
    char id[64];
    const char *model;
    long created;
    int state;
    sbuf content, reasoning, toolbuf, toolname, tool_calls;   // tool_calls: JSON array items
    size_t content_sent, reasoning_sent;
    int n_tools;
    const char **stops;
    int n_stops;
    size_t max_stop;
    int client_gone, stopped;
    const char *finish;
} gen_ctx;

static size_t utf8_safe(const char *s, size_t n) {
    // Back off an incomplete trailing UTF-8 sequence.
    for (size_t k = 1; k <= 4 && k <= n; k++) {
        unsigned char c = (unsigned char)s[n - k];
        if ((c & 0xC0) == 0x80) continue;
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        return (size_t)len > k ? n - k : n;
    }
    return n;
}

static void sse_chunk(gen_ctx *g, const char *delta_json, const char *finish) {
    if (g->client_gone) return;
    sbuf b = {0};
    if (g->chat) {
        sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", g->id, g->created);
        sb_json_str(&b, g->model, strlen(g->model));
        sb_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":%s,\"finish_reason\":", delta_json);
    } else {
        sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":", g->id, g->created);
        sb_json_str(&b, g->model, strlen(g->model));
        sb_printf(&b, ",\"choices\":[{\"index\":0,\"text\":%s,\"logprobs\":null,\"finish_reason\":", delta_json);
    }
    if (finish) sb_printf(&b, "\"%s\"}]}\n\n", finish);
    else sb_puts(&b, "null}]}\n\n");
    if (write_all(g->fd, b.p, b.n)) g->client_gone = 1;
    sb_free(&b);
}

static void sse_text(gen_ctx *g, const char *field, const char *s, size_t n) {
    if (!n) return;
    sbuf d = {0};
    if (g->chat) {
        sb_printf(&d, "{\"%s\":", field);
        sb_json_str(&d, s, n);
        sb_puts(&d, "}");
    } else {
        sb_json_str(&d, s, n);
    }
    sse_chunk(g, d.p, NULL);
    sb_free(&d);
}

// Checks content for stop strings; streams what can no longer be part of one.
static void flush_text(gen_ctx *g, int final) {
    if (g->n_stops && !g->stopped) {
        size_t from = g->content_sent > g->max_stop ? g->content_sent - g->max_stop : 0;
        for (int i = 0; i < g->n_stops; i++) {
            size_t sl = strlen(g->stops[i]);
            if (!sl) continue;
            for (size_t k = from; k + sl <= g->content.n; k++)
                if (!memcmp(g->content.p + k, g->stops[i], sl)) {
                    g->content.n = k;
                    g->content.p[k] = 0;
                    g->stopped = 1;
                    final = 1;
                    break;
                }
            if (g->stopped) break;
        }
    }
    if (!g->stream) return;
    if (g->reasoning.n > g->reasoning_sent) {
        size_t end = final ? g->reasoning.n : utf8_safe(g->reasoning.p, g->reasoning.n);
        if (end > g->reasoning_sent) sse_text(g, "reasoning_content", g->reasoning.p + g->reasoning_sent, end - g->reasoning_sent);
        g->reasoning_sent = end > g->reasoning_sent ? end : g->reasoning_sent;
    }
    if (g->content.n > g->content_sent) {
        size_t end = g->content.n;
        if (!final) {
            if (g->max_stop > 1) end = end > g->max_stop - 1 ? end - (g->max_stop - 1) : 0;
            while (end > g->content_sent && end < g->content.n && ((unsigned char)g->content.p[end] & 0xC0) == 0x80) end--;
            end = utf8_safe(g->content.p, end);
        }
        if (end > g->content_sent) {
            sse_text(g, "content", g->content.p + g->content_sent, end - g->content_sent);
            g->content_sent = end;
        }
    }
}

static void finish_tool(gen_ctx *g) {
    char perr[128], callid[48];
    jval *v = json_parse(g->toolbuf.p ? g->toolbuf.p : "", g->toolbuf.n, perr, sizeof perr);
    const char *name = json_str(json_get(v, "name"), NULL);
    sbuf nm = {0};
    if (name) sb_puts(&nm, name);
    else if (g->toolname.n) sb_put(&nm, g->toolname.p, g->toolname.n);
    sbuf args = {0};
    const jval *a = json_get(v, "args");
    if (a) json_write(&args, a, 0);
    else if (!v) sb_put(&args, g->toolbuf.p ? g->toolbuf.p : "", g->toolbuf.n);   // pass malformed output through
    else sb_puts(&args, "{}");
    rand_id(callid, "call_");
    sbuf call = {0};
    sb_printf(&call, "{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":", callid);
    sb_json_str(&call, nm.p ? nm.p : "", nm.n);
    sb_puts(&call, ",\"arguments\":");
    sb_json_str(&call, args.p ? args.p : "", args.n);
    sb_puts(&call, "}}");
    if (g->stream) {
        flush_text(g, 1);
        sbuf d = {0};
        sb_printf(&d, "{\"tool_calls\":[{\"index\":%d,", g->n_tools);
        sb_put(&d, call.p + 1, call.n - 1);
        sb_puts(&d, "]}");
        sse_chunk(g, d.p, NULL);
        sb_free(&d);
    }
    if (g->n_tools) sb_puts(&g->tool_calls, ",");
    sb_put(&g->tool_calls, call.p, call.n);
    g->n_tools++;
    sb_free(&call);
    sb_free(&args);
    sb_free(&nm);
    json_free(v);
}

// Feeds one sampled token through the output parser. Returns 1 when generation should stop.
static int on_token(gen_ctx *g, int32_t t) {
    if (t == T_EOS || t == T_EOT) { g->finish = "stop"; return 1; }
    size_t n;
    const char *piece = ink_token_piece(g_tok, t, &n);
    if (!g->chat) {
        sb_put(&g->content, piece, n);
    } else if (ink_token_is_control(g_tok, t)) {
        if (t == T_MODEL) {
            if (g->state == ST_TOOL) finish_tool(g);
            g->state = ST_HEAD;
            g->toolname.n = 0;
        } else if (t == T_THINK) {
            g->state = ST_THINK;
        } else if (t == T_TEXT) {
            g->state = ST_TEXT;
        } else if (t == T_TOOLJSON) {
            g->state = ST_TOOL;
            g->toolbuf.n = 0;
        } else if (t == T_END) {
            if (g->state == ST_TOOL) finish_tool(g);
            g->state = ST_IDLE;
        } else if (t == T_USER || t == T_SYSTEM || t == T_TOOL) {
            g->finish = "stop";
            return 1;
        }
    } else {
        switch (g->state) {
            case ST_HEAD: sb_put(&g->toolname, piece, n); break;
            case ST_THINK: sb_put(&g->reasoning, piece, n); break;
            case ST_TOOL: sb_put(&g->toolbuf, piece, n); break;
            default: sb_put(&g->content, piece, n); break;
        }
    }
    flush_text(g, 0);
    if (g->stopped) { g->finish = "stop"; return 1; }
    return g->client_gone;
}

// ------------------------------------------------------------------ continuous-batching scheduler

typedef struct {
    sampling_policy policy;
    int prompt, cached, completion;
    int passes, drafted, accepted, batched_steps;
    int d2_passes, d2_drafted, d2_accepted, d2_hits;
    int root_alternates, root_recovered, root_missed;
    int thoughts_closed;    // by the thinking budget
    int unsure;
    double prefill_s, decode_s;
    kvcache_stats kv;
} gen_stats;

typedef struct req_job {
    const int32_t *prompt;
    int n_prompt, split, max_new, chat;
    samp_t sp;
    ink_grammar *gram;
    const ink_lora *lora;
    float lora_scale;
    uint64_t lora_tag;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int32_t *out;
    int out_head, out_tail, out_cap;
    int cancel, done, rc;
    char err[512];
    gen_stats st;
    struct req_job *next;
} req_job;

enum { SL_FREE = 0, SL_PREFILL, SL_DECODE };

typedef struct {
    int state;
    int kv_slot;
    ink_session *s;
    req_job *job;
    int at;
    double dec_t0;
    int32_t *gen;
    int n_gen;
    int32_t *hist;
    int n_hist;
    ink_suffix_cache *local_sc;
    int32_t next;
    int k_now, misses, cooldown, backoff;
    int cur_ch;          // protocol channel: 0 = THINK, 1 = TEXT, 2 = TOOL
    float ch_depth[3];   // per-channel accepted depth EMA (greedy Adaptive Tree DSpark)
    float ch_rate[3];    // per-channel net rate EMA (greedy/CPU-stoch DSpark)
    float ch_acc[3];     // decayed per-proposal acceptance rate per channel (GPU-stoch DSpark)
    float ch_w[3];       // decayed observation weight per channel
    float sf_acc_ema;    // suffix-copy prefix-window acceptance EMA
    int sf_wcap;         // smooth suffix-copy width cap (4..15)
} active_slot;

static pthread_mutex_t g_sched_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_sched_cv = PTHREAD_COND_INITIALIZER;
static req_job *g_q_head, *g_q_tail;
static int g_q_len;
static char g_health_kv[384] = "{}";

static void refresh_health_kv(void) {
    char buf[384];
    kvcache_describe(g_kv, buf, sizeof buf);
    pthread_mutex_lock(&g_sched_mu);
    snprintf(g_health_kv, sizeof g_health_kv, "%s", buf);
    pthread_mutex_unlock(&g_sched_mu);
}

static int is_stop_tok(int chat, int32_t t) {
    if (t == T_EOS || t == T_EOT) return 1;
    if (chat && (t == T_USER || t == T_SYSTEM || t == T_TOOL)) return 1;
    return 0;
}

static void job_push_tok(req_job *j, int32_t tok) {
    if (tok == T_THINK) j->sp.thinking = 1;
    else if (tok == T_END && j->sp.thinking) {
        j->sp.thinking = 0;
        if (j->sp.stop_thought < 0 || (j->sp.stop_thought && j->sp.unsure >= j->sp.stop_thought)) j->sp.halt = 1;
    }
    pthread_mutex_lock(&j->mu);
    if (j->out_head == j->out_tail) j->out_head = j->out_tail = 0;
    if (j->out_tail == j->out_cap) {
        if (j->out_head > 0) {
            int rem = j->out_tail - j->out_head;
            memmove(j->out, j->out + j->out_head, (size_t)rem * sizeof *j->out);
            j->out_head = 0;
            j->out_tail = rem;
        } else {
            j->out_cap = j->out_cap ? j->out_cap * 2 : 64;
            j->out = realloc(j->out, (size_t)j->out_cap * sizeof *j->out);
        }
    }
    j->out[j->out_tail++] = tok;
    pthread_cond_signal(&j->cv);
    pthread_mutex_unlock(&j->mu);
}

static int job_is_cancelled(req_job *j) {
    pthread_mutex_lock(&j->mu);
    int c = j->cancel;
    pthread_mutex_unlock(&j->mu);
    return c;
}

static int is_fast_greedy(const req_job *j) {
    const samp_t *sp = &j->sp;
    int has_bias = sp->logit_bias && sp->logit_bias->t == J_OBJ && sp->logit_bias->n > 0;
    int has_pen = sp->presence != 0 || sp->frequency != 0;
    int greedy = sp->temperature <= 0 || sp->top_k == 1;
    return !sp->blocked_first && !sampling_dynamic(&sp->policy) && greedy && !has_bias && !has_pen && !j->gram;
}

static int is_gpu_stoch(const req_job *j) {
    const samp_t *sp = &j->sp;
    // Fused verification samples a whole speculative block at one temperature.
    // Dynamic requests must rescore after every accepted token.
    if (sp->blocked_first || sampling_dynamic(&sp->policy) || sp->temperature <= 0.f || sp->top_k == 1) return 0;
    int has_bias = sp->logit_bias && sp->logit_bias->t == J_OBJ && sp->logit_bias->n > 0;
    int has_pen = sp->presence != 0 || sp->frequency != 0;
    if (has_bias || has_pen || j->gram) return 0;
    return !getenv("INK_NO_GPU_SAMP");
}

// How close to the best token this request's logits must be exact. Zero means everywhere: a bias, a penalty or a
// grammar can pick a token that the model itself ranks far down.
static float screen_window(const req_job *j) {
    const samp_t *sp = &j->sp;
    if ((sp->logit_bias && sp->logit_bias->t == J_OBJ && sp->logit_bias->n > 0) || sp->presence != 0 || sp->frequency != 0 ||
        sp->blocked_first || j->gram) return 0;
    float t = sp->policy.base;
    if (sp->temperature > t) t = sp->temperature;
    if (sp->policy.tool > t) t = sp->policy.tool;
    if (sp->policy.loop > t) t = sp->policy.loop;
    const float nats = sp->min_p > 0 && sp->min_p < 1 && -logf(sp->min_p) < 11 ? -logf(sp->min_p) : 11;
    return nats * t + sp->policy.repeat_margin + 1e-3f;
}

static ink_sample_cfg make_gpu_samp_cfg(const req_job *j) {
    ink_sample_cfg c;
    c.temperature = j->sp.temperature;
    c.top_p = j->sp.top_p;
    c.min_p = j->sp.min_p;
    c.top_k = j->sp.top_k;
    c.seed = j->sp.rng;
    return c;
}

static void slot_track_channel(active_slot *a, int32_t tok) {
    samp_t *sp = &a->job->sp;
    if (sampling_dynamic(&sp->policy))
        sp->temperature = sampling_advance(&sp->policy, a->gen, a->n_gen,
                                           T_MODEL, T_THINK, T_TEXT, T_TOOLJSON, T_END, T_EOS);
    int nc = a->cur_ch;
    if (tok == T_THINK) nc = 0;
    else if (tok == T_TEXT) nc = 1;
    else if (tok == T_TOOLJSON) nc = 2;
    if (nc != a->cur_ch) {
        a->cur_ch = nc;
        // Reset backoff/cooldown when entering a new channel (e.g. reasoning -> tool JSON or text).
        a->cooldown = 0;
        a->backoff = 0;
        if (a->ch_rate[nc] < 1.05f) a->ch_rate[nc] = 1.10f;
    }
}

static void record_acceptance(req_job *j, int from_lookup, int nd, int acc) {
    j->st.accepted += acc;
    if (g_dflash2 && !from_lookup) {
        j->st.d2_passes++;
        j->st.d2_drafted += nd;
        j->st.d2_accepted += acc;
        j->st.d2_hits += acc > 0;
    }
}

static void slot_observe_suffix(active_slot *a, int nd, int acc) {
    if (nd <= 0) return;
    float obs = (float)acc / (float)nd;
    a->sf_acc_ema = 0.70f * a->sf_acc_ema + 0.30f * obs;
    if (acc == nd) {
        a->sf_wcap += 3;
        if (a->sf_wcap > 15) a->sf_wcap = 15;
    } else if (obs >= 0.60f) {
        if (a->sf_wcap < 15) a->sf_wcap++;
    } else if (obs < 0.25f) {
        a->sf_wcap -= 3;
        if (a->sf_wcap < 4) a->sf_wcap = 4;
    } else {
        if (a->sf_wcap > 5) a->sf_wcap--;
    }
}

static int g_gpu_failed;   // scheduler thread only: 1 after a GPU error, 2 if it ran out of memory

static void slot_retire(active_slot *a, int rc, const char *err) {
    req_job *j = a->job;
    if (rc && err && *err) {
        fprintf(stderr, "ink-server: request failed: %s\n", err);
        if (strstr(err, "GPU error")) g_gpu_failed = strstr(err, "Insufficient Memory") ? 2 : g_gpu_failed ? g_gpu_failed : 1;
    }
    if (a->s) { ink_session_set_greedy(a->s, 0); ink_session_set_screened(a->s, 0); }
    if (a->kv_slot >= 0) kvcache_release(g_kv, a->kv_slot, rc != 0);
    if (a->dec_t0 > 0) j->st.decode_s = now_s() - a->dec_t0;
    j->st.cached = j->st.kv.reused;
    j->st.prefill_s = j->st.kv.prefill_s;
    j->st.completion = a->n_gen;
    int suffix_dirty = 0;
    if (g_suffix && rc == 0 && a->hist && a->n_hist > 4) {
        pthread_mutex_lock(&g_suffix_mu);
        ink_suffix_add(g_suffix, a->hist, a->n_hist, 1);
        pthread_mutex_unlock(&g_suffix_mu);
        suffix_dirty = 1;
    }
    if (a->local_sc) ink_suffix_free(a->local_sc);
    free(a->gen);
    free(a->hist);
    memset(a, 0, sizeof *a);
    a->kv_slot = -1;
    pthread_mutex_lock(&j->mu);
    j->rc = rc;
    if (err && err[0]) snprintf(j->err, sizeof j->err, "%s", err);
    j->done = 1;
    pthread_cond_signal(&j->cv);
    pthread_mutex_unlock(&j->mu);
    if (suffix_dirty && g_suffix_path[0]) {
        pthread_mutex_lock(&g_suffix_mu);
        ink_suffix_save(g_suffix, g_suffix_path);
        pthread_mutex_unlock(&g_suffix_mu);
    }
    refresh_health_kv();
}

// Emits one sampled token for `a`. Returns 1 if the slot finished (and was retired).
static int slot_emit(active_slot *a, int32_t tok) {
    a->gen[a->n_gen++] = tok;
    if (a->hist) a->hist[a->n_hist++] = tok;
    if (a->local_sc) ink_suffix_add(a->local_sc, &tok, 1, 0);
    if (a->job->gram) ink_grammar_advance(a->job->gram, tok);
    slot_track_channel(a, tok);
    job_push_tok(a->job, tok);
    if (a->job->sp.blocked_first) {     // it is past the only draw that needed every logit
        a->job->sp.blocked_first = 0;
        ink_session_set_greedy(a->s, is_fast_greedy(a->job));
        ink_session_set_screened(a->s, screen_window(a->job));
    }
    if (a->job->sp.halt || is_stop_tok(a->job->chat, tok) || a->n_gen >= a->job->max_new || ink_session_pos(a->s) + 1 > g_ctx) {
        slot_retire(a, 0, NULL);
        return 1;
    }
    return 0;
}

static int pick_suffix_draft(const ink_suffix_cache *local_sc, const ink_suffix_cache *global_sc,
                             const int32_t *hist, int n_hist, int max_d, int soft_d, int max_m_lim, int min_m,
                             float min_rate, int allow_tree,
                             int32_t *batch, int32_t *t_par, uint32_t *t_rank, float *t_conf, int *out_is_tree) {
    *out_is_tree = 0;
    if ((!local_sc && !global_sc) || max_d < 1 || max_m_lim < 2) return 0;
    ink_tree_node pool[32];
    if (global_sc) pthread_mutex_lock(&g_suffix_mu);
    int nn = ink_suffix_draft_tree(local_sc, global_sc, hist, n_hist,
                                   max_d, max_m_lim + 8 < 32 ? max_m_lim + 8 : 32, min_m, pool);
    if (global_sc) pthread_mutex_unlock(&g_suffix_mu);
    if (nn <= 1) return 0;
    // Apply smooth width cap unless a high-confidence (>=5-gram) prefix copy match appears at the cursor.
    int eff_d = (soft_d > 0 && soft_d < max_d && pool[1].conf < 0.89f) ? soft_d : max_d;
    int eff_m_lim = 1 + eff_d < max_m_lim ? 1 + eff_d : max_m_lim;
    if (!allow_tree) {
        // Extract top-1 linear spine (rank == 0) for stochastic / grammar-constrained verification.
        int cur = 0, nd = 0, best_nd = 0;
        float gain = 0.f, best_rate = min_rate;
        while (nd < eff_d && nd + 1 < eff_m_lim) {
            int nxt = -1;
            for (int i = 1; i < nn; i++) {
                if (pool[i].parent == cur && pool[i].rank == 0) { nxt = i; break; }
            }
            if (nxt < 0) break;
            nd++;
            batch[nd] = pool[nxt].token;
            t_par[nd] = nd - 1;
            t_rank[nd] = 0;
            t_conf[nd] = pool[nxt].conf;
            gain += pool[nxt].cum_q;
            float rate = (1.0f + gain) / (1.0f + g_cal.extra[1 + nd]);
            if (rate > best_rate) { best_rate = rate; best_nd = nd; }
            cur = nxt;
        }
        return best_nd;
    }
    int pool_to_sel[32];
    for (int i = 0; i < nn; i++) pool_to_sel[i] = -1;
    pool_to_sel[0] = 0;
    int max_m = eff_m_lim < nn ? eff_m_lim : nn;
    float gain = 0.f, best_rate = min_rate;
    int best_m = 1, cur_m = 1;
    for (int k = 1; k < max_m; k++) {
        float bq = -1.f; int bi = -1;
        for (int i = 1; i < nn; i++) {
            if (pool_to_sel[i] >= 0 || pool_to_sel[pool[i].parent] < 0) continue;
            if ((int)pool[i].depth > eff_d) continue;
            if (pool[i].cum_q > bq) { bq = pool[i].cum_q; bi = i; }
        }
        if (bi < 0) break;
        pool_to_sel[bi] = cur_m;
        batch[cur_m] = pool[bi].token;
        t_par[cur_m] = pool_to_sel[pool[bi].parent];
        t_rank[cur_m] = pool[bi].rank;
        t_conf[cur_m] = pool[bi].conf;
        cur_m++;
        gain += bq;
        float rate = (1.0f + gain) / (1.0f + g_cal.extra[cur_m]);
        if (rate > best_rate) { best_rate = rate; best_m = cur_m; }
    }
    if (best_m > 1) *out_is_tree = 1;
    return best_m - 1;
}

static void neo_draft_miss(active_slot *a) {
    a->cooldown = 1 << a->backoff;
    if (a->backoff < 3) a->backoff++;
}

static void slot_step_single_spec(active_slot *a, int spec_k) {
    req_job *j = a->job;
    char err[512] = "";
    int pos = ink_session_pos(a->s);
    int32_t batch[16], t_par[16];
    uint32_t t_rank[16] = {0};
    float t_conf[16] = {1.f};
    batch[0] = a->next;
    t_par[0] = -1;
    int nd = 0, from_lookup = 0, is_tree_step = 0;
    ink_tree_node pool[32];
    int nn = 0;
    const int use_gpu_stoch = is_gpu_stoch(j);
    const int allow_tree = !sampling_dynamic(&j->sp.policy) && (j->sp.temperature <= 0.f || (use_gpu_stoch && getenv("INK_STOCH_TREE") != NULL)) && !j->gram && !getenv("INK_NO_TREE");
    const int use_tree = g_drafter && allow_tree;
    const int neo = g_cal.neo && g_dflash2 && use_tree && is_fast_greedy(j);
    const ink_sample_cfg scfg = use_gpu_stoch ? make_gpu_samp_cfg(j) : (ink_sample_cfg){0};
    const int use_suffix = !getenv("INK_NO_SUFFIX");
    int used_dspark_ratio = 0;
    int rem_new = j->max_new - a->n_gen;
    int rem_ctx = g_ctx - (pos + 1);
    int max_rem = rem_new < rem_ctx ? rem_new : rem_ctx;
    int max_draft = max_rem < spec_k ? max_rem : spec_k;

    if (max_draft > 0) {
        int want = a->k_now < max_draft ? a->k_now : max_draft;
        if (g_drafter) {
            int sf_nd = 0, sf_tree = 0;
            if (use_suffix) {
                int sf_lim = 15;
                int sf_d = max_rem < sf_lim ? max_rem : sf_lim;
                if (pos + 1 + sf_d > g_ctx) sf_d = g_ctx - (pos + 1);
                sf_nd = pick_suffix_draft(a->local_sc, g_suffix, a->hist, a->n_hist,
                                          sf_d, a->sf_wcap, 1 + sf_d < 16 ? 1 + sf_d : 16,
                                          g_cal.has_na ? 4 : 3, g_cal.has_na ? 1.25f : 1.15f, allow_tree,
                                          batch, t_par, t_rank, t_conf, &sf_tree);
                if (sf_nd < (g_cal.has_na ? 3 : 2)) { sf_nd = 0; sf_tree = 0; }
            } else if (a->cooldown == 0) {
                int lk = lookup_draft(a->hist, a->n_hist, max_draft, batch + 1, 3);
                if (lk >= 2) sf_nd = lk;
            }
            // Keep strong copies free. Let a weak suffix compete with the
            // neural draft, but still use it during DFlash cooldown.
            const int compete = neo && use_suffix && sf_nd > 0 && t_conf[1] < 0.89f && !a->cooldown;
            if (sf_nd > 0 && !compete) {
                nd = sf_nd;
                from_lookup = 1;
                is_tree_step = sf_tree;
            } else if (a->cooldown == 0 && pos + 2 <= g_ctx && use_tree) {
                int32_t sf_batch[16], sf_par[16];
                float sf_rate = 0.f;
                if (compete) {
                    float mass[16] = {1.f}, expected = 1.f;
                    for (int i = 1; i <= sf_nd; i++) {
                        mass[i] = mass[t_par[i]] * t_conf[i];
                        expected += mass[i];
                    }
                    sf_rate = expected / (1.f + g_cal.extra[1 + sf_nd]);
                    memcpy(sf_batch, batch, (1 + sf_nd) * sizeof *batch);
                    memcpy(sf_par, t_par, (1 + sf_nd) * sizeof *t_par);
                }
                int ch = a->cur_ch;
                int want_d = g_dflash2
                    ? (a->backoff >= 2 ? 6 : ((int)ceilf(a->ch_depth[ch]) + 4))
                    : (a->backoff >= 2 ? 4 : ((int)ceilf(a->ch_depth[ch]) + 2));
                if (want_d < (g_dflash2 ? 4 : 3)) want_d = g_dflash2 ? 4 : 3;
                if (want_d > max_draft) want_d = max_draft;
                if (want_d < 1) want_d = 1;
                double dt0 = now_s();
                nn = ink_draft_tree(a->s, a->next, want_d, pool, 32, err, sizeof err);
                if (nn < 0) { slot_retire(a, -1, err); return; }
                double dr_ms = (now_s() - dt0) * 1e3;
                // First draft can include lazy construction of the LM shortlist.
                if (!neo || dr_ms < 4 * g_cal.draft_ms_ema)
                    g_cal.draft_ms_ema = 0.7 * g_cal.draft_ms_ema + 0.3 * dr_ms;
                float dr_ratio = (g_cal.have_dec_ms && g_cal.dec_ms_ema > 0.1) ? (float)(g_cal.draft_ms_ema / g_cal.dec_ms_ema) : (g_cal.has_na ? 0.28f : 0.45f);
                // Amortize the draft over all verified rows, including a
                // single-row fallback. The draft has already been paid for.
                float cost = neo ? dr_ratio : 0.f;
                float cal_q[32];
                cal_q[0] = 1.f;
                for (int i = 1; i < nn; i++) {
                    uint32_t rk = pool[i].rank < 4u ? pool[i].rank : 3u;
                    float sc;
                    if (neo && rk == 0u) {
                        uint32_t dp = pool[i].depth < 8u ? pool[i].depth : 7u;
                        sc = g_cal.depth_pred[dp] > 1e-4f ? g_cal.depth_hit[dp] / g_cal.depth_pred[dp] : 1.f;
                        float hi = dp == 1u ? 1.50f : 1.15f;
                        if (sc < 0.25f) sc = 0.25f; else if (sc > hi) sc = hi;
                    } else {
                        sc = g_cal.rank_pred[rk] > 1e-4f ? g_cal.rank_hit[rk] / g_cal.rank_pred[rk] : 1.f;
                        if (sc < 0.25f) sc = 0.25f; else if (sc > 1.5f) sc = 1.5f;
                    }
                    float pc = pool[i].conf * sc;
                    if (pc < 0.f) pc = 0.f; else if (pc > 0.99f) pc = 0.99f;
                    cal_q[i] = cal_q[pool[i].parent] * pc;
                }
                int pool_to_sel[32];
                for (int i = 0; i < nn; i++) pool_to_sel[i] = -1;
                pool_to_sel[0] = 0;
                int max_m = g_dflash2
                    ? (nn < 16 ? nn : 16)
                    : (1 + (max_draft < nn - 1 ? max_draft : nn - 1));
                if (!g_dflash2 && max_m > 8) max_m = 8;
                if (pos + max_m > g_ctx) max_m = g_ctx - pos;
                float gain = 0.f, best_gain = 0.f, best_rate = 1.f / (1.f + cost);
                int best_m = 1, cur_m = 1;
                if (neo) {
                    // Place the rank-0 linear spine first (slot == depth, always 8-key block-aligned),
                    // then append high-value block-aligned siblings after the optimal spine.
                    int cur_p = 0;
                    while (cur_m < max_m && cur_m <= max_draft) {
                        int nxt = -1;
                        for (int i = 1; i < nn; i++) {
                            if (pool[i].parent == cur_p && pool[i].rank == 0u) { nxt = i; break; }
                        }
                        if (nxt < 0) break;
                        pool_to_sel[nxt] = cur_m;
                        batch[cur_m] = pool[nxt].token;
                        t_par[cur_m] = pool_to_sel[pool[nxt].parent];
                        t_rank[cur_m] = pool[nxt].rank;
                        t_conf[cur_m] = pool[nxt].conf;
                        cur_m++;
                        gain += cal_q[nxt];
                        float rate = (1.0f + gain) / (1.0f + g_cal.extra[cur_m] + cost);
                        if (rate > best_rate) { best_rate = rate; best_gain = gain; best_m = cur_m; }
                        cur_p = nxt;
                    }
                    for (int i = 1; i < nn; i++) if (pool_to_sel[i] >= best_m) pool_to_sel[i] = -1;
                    cur_m = best_m;
                    gain = best_gain;
                    while (cur_m < max_m && cur_m < 8) {
                        float bq = -1.f; int bi = -1;
                        for (int i = 1; i < nn; i++) {
                            if (pool_to_sel[i] >= 0 || pool_to_sel[pool[i].parent] < 0) continue;
                            if ((int)pool[i].depth > max_draft) continue;
                            if ((pos + cur_m) / 8 != (pos + (int)pool[i].depth) / 8) continue;
                            if (cal_q[i] > bq) { bq = cal_q[i]; bi = i; }
                        }
                        if (bi < 0) break;
                        float cand_rate = (1.0f + gain + bq) / (1.0f + g_cal.extra[cur_m + 1] + cost);
                        if (cand_rate <= best_rate) break;
                        pool_to_sel[bi] = cur_m;
                        batch[cur_m] = pool[bi].token;
                        t_par[cur_m] = pool_to_sel[pool[bi].parent];
                        t_rank[cur_m] = pool[bi].rank;
                        t_conf[cur_m] = pool[bi].conf;
                        cur_m++;
                        gain += bq;
                        best_rate = cand_rate;
                        best_gain = gain;
                        best_m = cur_m;
                    }
                } else {
                    for (int k = 1; k < max_m; k++) {
                        float bq = -1.f; int bi = -1;
                        for (int i = 1; i < nn; i++) {
                            if (pool_to_sel[i] >= 0 || pool_to_sel[pool[i].parent] < 0) continue;
                            if ((int)pool[i].depth > max_draft) continue;
                            if (cal_q[i] > bq) { bq = cal_q[i]; bi = i; }
                        }
                        if (bi < 0) break;
                        pool_to_sel[bi] = cur_m;
                        batch[cur_m] = pool[bi].token;
                        t_par[cur_m] = pool_to_sel[pool[bi].parent];
                        t_rank[cur_m] = pool[bi].rank;
                        t_conf[cur_m] = pool[bi].conf;
                        cur_m++;
                        gain += bq;
                        float rate = (1.0f + gain) / (1.0f + g_cal.extra[cur_m] + cost);
                        if (rate > best_rate) { best_rate = rate; best_gain = gain; best_m = cur_m; }
                    }
                }
                nd = best_m - 1;
                is_tree_step = nd > 0;
                float full_rate = (1.0f + best_gain) / (1.0f + g_cal.extra[best_m] + dr_ratio);
                a->ch_rate[ch] = 0.65f * a->ch_rate[ch] + 0.35f * full_rate;
                if (compete && sf_rate > (1.f + best_gain) / (1.f + g_cal.extra[best_m])) {
                    nd = sf_nd;
                    from_lookup = 1;
                    is_tree_step = sf_tree;
                    memcpy(batch, sf_batch, (1 + nd) * sizeof *batch);
                    memcpy(t_par, sf_par, (1 + nd) * sizeof *t_par);
                } else if (neo) {
                    if (!nd) neo_draft_miss(a);
                } else if (nd == 0 || a->ch_rate[ch] < 1.03f) {
                    a->cooldown = 1 << (a->backoff < 4 ? a->backoff : 4);
                    if (a->backoff < 5) a->backoff++;
                } else if (full_rate < 0.92f) {
                    a->cooldown = 1;
                } else if (full_rate >= 1.06f) {
                    a->backoff = 0;
                }
            } else if (a->cooldown == 0 && pos + 2 <= g_ctx && use_gpu_stoch) {
                // Pre-draft depth selection from per-channel empirical acceptance rate (DepthByYield style)
                int ch = a->cur_ch;
                float acc_p = a->ch_acc[ch];
                float dr_ratio = (g_cal.have_dec_ms && g_cal.dec_ms_ema > 0.1)
                    ? (float)(g_cal.draft_ms_ema / g_cal.dec_ms_ema)
                    : (g_cal.has_na ? 0.28f : 0.45f);
                int max_k = max_draft < 7 ? max_draft : 7;
                if (a->backoff >= 2 && max_k > 4) max_k = 4;
                int best_k = 0;
                float best_rate = 1.04f, cum = 1.f, gain = 0.f;
                for (int k = 1; k <= max_k; k++) {
                    cum *= acc_p;
                    gain += cum;
                    float rate = (1.0f + gain) / (1.0f + g_cal.extra[1 + k] + dr_ratio);
                    if (rate > best_rate) { best_rate = rate; best_k = k; }
                }
                // Probe on cooldown expiry (depth 3) so ch_acc can recover when the text becomes predictable.
                int is_probe = 0;
                if (best_k == 0) {
                    best_k = max_k < 3 ? max_k : 3;
                    is_probe = 1;
                }
                if (best_k > 0) {
                    double dt0 = now_s();
                    nd = ink_draft_sample(a->s, a->next, best_k, &scfg, batch + 1, err, sizeof err);
                    if (nd < 0) { slot_retire(a, -1, err); return; }
                    double dr_ms = (now_s() - dt0) * 1e3;
                    g_cal.draft_ms_ema = 0.7 * g_cal.draft_ms_ema + 0.3 * dr_ms;
                    used_dspark_ratio = is_probe ? 2 : 1;
                }
            } else if (a->cooldown == 0 && pos + 2 <= g_ctx) {
                int ch = a->cur_ch;
                if (a->backoff >= 2 && want > 4) want = 4;
                float conf[16];
                double dt0 = now_s();
                nd = ink_draft(a->s, a->next, want, batch + 1, conf, NULL, err, sizeof err);
                if (nd < 0) { slot_retire(a, -1, err); return; }
                double dr_ms = (now_s() - dt0) * 1e3;
                g_cal.draft_ms_ema = 0.7 * g_cal.draft_ms_ema + 0.3 * dr_ms;
                float cum = 1.f, gain = 0.f, best_gain = 0.f, best_rate = 1.0f;
                int keep = 0;
                float tpow = j->sp.temperature > 1.0f ? j->sp.temperature : 1.0f;
                for (int k = 0; k < nd; k++) {
                    float pj = tpow > 1.0f ? powf(conf[k], tpow) : conf[k];
                    cum *= pj;
                    gain += cum;
                    float rate = (1.0f + gain) / (1.0f + g_cal.extra[1 + k + 1]);
                    if (rate > best_rate) { best_rate = rate; best_gain = gain; keep = k + 1; }
                }
                nd = keep;
                float dr_ratio = (g_cal.have_dec_ms && g_cal.dec_ms_ema > 0.1) ? (float)(g_cal.draft_ms_ema / g_cal.dec_ms_ema) : (g_cal.has_na ? 0.28f : 0.45f);
                float full_rate = (1.0f + best_gain) / (1.0f + g_cal.extra[1 + nd] + dr_ratio);
                a->ch_rate[ch] = 0.65f * a->ch_rate[ch] + 0.35f * full_rate;
                if (nd == 0 || a->ch_rate[ch] < 1.03f) {
                    a->cooldown = 1 << (a->backoff < 4 ? a->backoff : 4);
                    if (a->backoff < 5) a->backoff++;
                } else if (full_rate < 0.92f) {
                    a->cooldown = 1;
                } else if (full_rate >= 1.06f) {
                    a->backoff = 0;
                }
            }
        } else if (use_suffix) {
            int sf_tree = 0;
            int sf_lim = max_draft > 15 ? 15 : max_draft;
            if (max_rem > sf_lim && sf_lim < 15) sf_lim = max_rem < 15 ? max_rem : 15;
            nd = pick_suffix_draft(a->local_sc, g_suffix, a->hist, a->n_hist,
                                   sf_lim, a->sf_wcap, 1 + sf_lim < 16 ? 1 + sf_lim : 16, 2, 1.03f, allow_tree,
                                   batch, t_par, t_rank, t_conf, &sf_tree);
            from_lookup = nd > 0;
            is_tree_step = sf_tree;
        } else if (a->cooldown == 0) {
            nd = lookup_draft(a->hist, a->n_hist, want, batch + 1, 2);
            from_lookup = nd > 0;
        }
    }
    if (a->cooldown > 0) a->cooldown--;
    if (neo && is_tree_step) {
        // Attention reduces eight keys at a time. A sibling that shifts
        // a path into another block changes rounding vs serial decode.
        int depth[16] = {0};
        for (int i = 1; i <= nd; i++) {
            depth[i] = depth[t_par[i]] + 1;
            if ((pos + i) / 8 != (pos + depth[i]) / 8) {
                nd = i - 1;
                break;
            }
        }
    }

    // Prune draft tokens at the first grammatically invalid token before wasting verify compute.
    if (nd > 0 && j->gram) {
        ink_grammar *tmp = ink_grammar_clone(j->gram);
        for (int k = 0; k < nd; k++) {
            if (ink_grammar_advance(tmp, batch[1 + k]) != 0) { nd = k; break; }
        }
        ink_grammar_free(tmp);
    }

    if (nd == 0) {
        double dt0 = now_s();
        if (use_gpu_stoch) {
            int32_t next_tok = 0;
            if (ink_decode_sample(a->s, a->next, &scfg, &next_tok, err, sizeof err)) { slot_retire(a, -1, err); return; }
            double dt_ms = (now_s() - dt0) * 1e3;
            g_cal.dec_ms_ema = (g_cal.have_dec_ms == 1) ? (0.7 * g_cal.dec_ms_ema + 0.3 * dt_ms) : dt_ms;
            g_cal.have_dec_ms = 1;
            j->st.passes++;
            note_drawn(&j->sp, a->s, 1);
            a->next = next_tok;
            slot_emit(a, a->next);
            return;
        }
        if (ink_decode(a->s, a->next, err, sizeof err)) { slot_retire(a, -1, err); return; }
        double dt_ms = (now_s() - dt0) * 1e3;
        g_cal.dec_ms_ema = (g_cal.have_dec_ms == 1) ? (0.7 * g_cal.dec_ms_ema + 0.3 * dt_ms) : dt_ms;
        g_cal.have_dec_ms = 1;
        j->st.passes++;
        a->next = sample_or_accept(ink_logits(a->s), &j->sp, a->gen, a->n_gen, -1, NULL, ink_argmax(a->s), j->gram);
        slot_emit(a, a->next);
        return;
    }

    if (use_gpu_stoch && !is_tree_step) {
        int32_t acc = 0, pred = 0;
        double ft0 = now_s();
        int frc = ink_forward_verify_sample(a->s, batch, 1 + nd, &scfg, used_dspark_ratio != 0, &acc, &pred, err, sizeof err);
        if (frc) { slot_retire(a, -1, err); return; }
        note_drawn(&j->sp, a->s, 1 + acc);
        double ft_ms = (now_s() - ft0) * 1e3;
        if (1 + nd <= 16 && g_cal.have_dec_ms && g_cal.dec_ms_ema > 0.1) {
            double obs = ft_ms / g_cal.dec_ms_ema - 1.0;
            if (obs < 0.05) obs = 0.05;
            if (obs > 9.0) obs = 9.0;
            g_cal.extra[1 + nd] = 0.75f * g_cal.extra[1 + nd] + 0.25f * (float)obs;
        }
        j->st.passes++;
        j->st.drafted += nd;
        record_acceptance(j, from_lookup, nd, acc);
        if (from_lookup) slot_observe_suffix(a, nd, acc);
        if (used_dspark_ratio) {
            int ch = a->cur_ch;
            // Geometric acceptance estimator: observed `acc` accepts + (acc < nd ? 1 reject : 0) trials
            int trials = acc < nd ? acc + 1 : nd;
            a->ch_w[ch] = 0.80f * a->ch_w[ch] + (float)trials;
            float num = a->ch_acc[ch] * (a->ch_w[ch] - (float)trials) + (float)acc;
            float est = num / (a->ch_w[ch] > 1e-3f ? a->ch_w[ch] : 1.f);
            if (est < 0.10f) est = 0.10f; else if (est > 0.96f) est = 0.96f;
            a->ch_acc[ch] = est;
            if (acc >= 2 && est >= 0.56f) {
                a->backoff = 0;
            } else if (used_dspark_ratio == 2 || est < 0.56f) {
                a->cooldown = 1 << (a->backoff < 4 ? a->backoff : 4);
                if (a->backoff < 5) a->backoff++;
            }
        }
        int stopped = 0;
        for (int k = 0; k < acc; k++) {
            int32_t tok = batch[1 + k];
            a->gen[a->n_gen++] = tok;
            if (a->hist) a->hist[a->n_hist++] = tok;
            if (a->local_sc) ink_suffix_add(a->local_sc, &tok, 1, 0);
            slot_track_channel(a, tok);
            job_push_tok(j, tok);
            if (j->sp.halt || is_stop_tok(j->chat, tok) || a->n_gen >= j->max_new) { stopped = 1; break; }
        }
        if (ink_rollback(a->s, 1 + acc, err, sizeof err)) { slot_retire(a, -1, err); return; }
        if (stopped) { slot_retire(a, 0, NULL); return; }
        a->next = pred;
        slot_emit(a, a->next);
        return;
    }

    double ft0 = now_s();
    int32_t tree_samp[16];
    const int use_gpu_tree = is_tree_step && use_gpu_stoch;
    int frc = use_gpu_tree ? ink_forward_tree_sample(a->s, batch, t_par, 1 + nd, &scfg, tree_samp, err, sizeof err)
            : is_tree_step ? ink_forward_tree(a->s, batch, t_par, 1 + nd, err, sizeof err)
                           : ink_forward(a->s, batch, 1 + nd, err, sizeof err);
    if (frc) { slot_retire(a, -1, err); return; }
    double ft_ms = (now_s() - ft0) * 1e3;
    if (1 + nd <= 16 && g_cal.have_dec_ms && g_cal.dec_ms_ema > 0.1) {
        double obs = ft_ms / g_cal.dec_ms_ema - 1.0;
        if (obs < 0.05) obs = 0.05;
        if (obs > 9.0) obs = 9.0;
        g_cal.extra[1 + nd] = 0.75f * g_cal.extra[1 + nd] + 0.25f * (float)obs;
    }
    j->st.passes++;
    j->st.drafted += nd;

    const float *bl = use_gpu_tree ? NULL : ink_batch_logits(a->s);
    const int32_t *ba = use_gpu_tree ? tree_samp : ink_batch_argmax(a->s);
    int acc = 0, stopped = 0;
    int32_t pred = 0;
    if (is_tree_step) {
        int32_t path[16];
        path[0] = 0;
        int n_keep = 1, cur_node = 0;
        pred = use_gpu_tree ? tree_samp[0] : sample_or_accept(bl, &j->sp, a->gen, a->n_gen, -1, NULL, ba[0], NULL);
        for (;;) {
            int matched = -1;
            for (int c = 1; c <= nd; c++) {
                if (t_par[c] != cur_node) continue;
                if (!from_lookup) {
                    uint32_t rk = t_rank[c] < 4u ? t_rank[c] : 3u;
                    float hit = batch[c] == pred ? 1.f : 0.f;
                    g_cal.rank_pred[rk] = 0.92f * g_cal.rank_pred[rk] + t_conf[c];
                    g_cal.rank_hit[rk] = 0.92f * g_cal.rank_hit[rk] + hit;
                    if (neo && rk == 0u) {
                        uint32_t dp = (uint32_t)(n_keep < 8 ? n_keep : 7);
                        g_cal.depth_pred[dp] = 0.92f * g_cal.depth_pred[dp] + t_conf[c];
                        g_cal.depth_hit[dp] = 0.92f * g_cal.depth_hit[dp] + hit;
                    }
                }
                if (batch[c] == pred && matched < 0) matched = c;
            }
            // The root prediction is already known. Score unverified options
            // against it without another target pass or any change to sampling.
            if (!cur_node && neo && !from_lookup) {
                for (int c = 1; c <= nd; c++)
                    if (!t_par[c] && t_rank[c]) j->st.root_alternates++;
                if (matched > 0 && t_rank[matched]) j->st.root_recovered++;
                if (matched < 0) {
                    for (int i = 1; i < nn; i++) {
                        if (!pool[i].parent && pool[i].rank && pool[i].token == pred) {
                            j->st.root_missed++;
                            break;
                        }
                    }
                }
            }
            if (matched < 0) break;
            acc++;
            a->gen[a->n_gen++] = pred;
            if (a->hist) a->hist[a->n_hist++] = pred;
            if (a->local_sc) ink_suffix_add(a->local_sc, &pred, 1, 0);
            slot_track_channel(a, pred);
            job_push_tok(j, pred);
            path[n_keep++] = matched;
            cur_node = matched;
            if (j->sp.halt || is_stop_tok(j->chat, pred) || a->n_gen >= j->max_new) { stopped = 1; break; }
            pred = use_gpu_tree ? tree_samp[cur_node] : sample_or_accept(bl + (size_t)cur_node * INK_VOCAB, &j->sp, a->gen, a->n_gen, -1, NULL, ba[cur_node], NULL);
        }
        record_acceptance(j, from_lookup, nd, acc);
        if (from_lookup) slot_observe_suffix(a, nd, acc);
        else a->ch_depth[a->cur_ch] = 0.75f * a->ch_depth[a->cur_ch] + 0.25f * (float)acc;
        if (neo && !from_lookup) {
            // Observed acceptance supersedes the pre-verification prediction.
            if (acc == nd || acc >= 3) a->backoff = a->cooldown = 0;
            else if (!acc) neo_draft_miss(a);
        }
        if (ink_rollback_tree(a->s, path, n_keep, err, sizeof err)) { slot_retire(a, -1, err); return; }
        if (stopped) { slot_retire(a, 0, NULL); return; }
        a->next = pred;
        slot_emit(a, a->next);
        return;
    }
    for (int k = 0; k < nd; k++) {
        int ok = 0;
        pred = sample_or_accept(bl + (size_t)k * INK_VOCAB, &j->sp, a->gen, a->n_gen, batch[1 + k], &ok, ba[k], j->gram);
        if (!ok) break;
        acc++;
        a->gen[a->n_gen++] = pred;
        if (a->hist) a->hist[a->n_hist++] = pred;
        if (a->local_sc) ink_suffix_add(a->local_sc, &pred, 1, 0);
        if (j->gram) ink_grammar_advance(j->gram, pred);
        slot_track_channel(a, pred);
        job_push_tok(j, pred);
        if (j->sp.halt || is_stop_tok(j->chat, pred) || a->n_gen >= j->max_new) { stopped = 1; break; }
    }
    if (!stopped && acc == nd) {
        pred = sample_or_accept(bl + (size_t)nd * INK_VOCAB, &j->sp, a->gen, a->n_gen, -1, NULL, ba[nd], j->gram);
    }
    record_acceptance(j, from_lookup, nd, acc);
    if (from_lookup) slot_observe_suffix(a, nd, acc);
    if (ink_rollback(a->s, 1 + acc, err, sizeof err)) { slot_retire(a, -1, err); return; }
    if (stopped) { slot_retire(a, 0, NULL); return; }

    if (g_drafter && !from_lookup) {
        a->k_now = (acc == nd) ? spec_k : (acc + 2 > 3 ? acc + 2 : 3);
    } else if (!g_drafter && !use_suffix) {
        if (acc == nd) { a->k_now = a->k_now * 2 < spec_k ? a->k_now * 2 : spec_k; a->misses = 0; }
        else {
            a->k_now = acc + 1 > 2 ? acc + 1 : 2;
            if (acc == 0 && ++a->misses >= 2) a->cooldown = 8 << ((a->misses - 2) < 3 ? (a->misses - 2) : 3);
            if (acc > 0) a->misses = 0;
        }
    }
    a->next = pred;
    slot_emit(a, a->next);
}

// Streamed models keep gigabytes of experts in memory. A tool such as a compiler may need that memory while the model
// waits for it, and macOS would otherwise swap the experts out, although they are already on disk. So give most of the
// cache back when memory runs short while idle, and take back what is free when the next request arrives.
#define YIELD_IDLE_MS 1000   // most tool calls finish sooner and keep the whole cache
#define YIELD_POLL_MS 250

static int sysctl_int(const char *name, int fallback) {
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname(name, &v, &n, NULL, 0) ? fallback : v;
}

// Returns 1 while there is still memory to give back.
static int yield_memory(int idle_ms) {
    uint64_t full = 0;
    const uint64_t now = getenv("INK_KEEP_MEMORY") ? 0 : ink_model_cache_bytes(g_model, &full);
    if (!now || now <= full / 4) return 0;
    if (idle_ms < YIELD_IDLE_MS || sysctl_int("kern.memorystatus_vm_pressure_level", 1) < 2) return 1;
    const int64_t freed = ink_model_resize_cache(g_model, full / 4);
    if (freed > 0) fprintf(stderr, "ink-server: memory is short; gave back %.2f GB of expert cache\n", freed / 1e9);
    return 0;
}

static void reclaim_memory(void) {
    uint64_t full = 0, phys = 0;
    const uint64_t now = ink_model_cache_bytes(g_model, &full);
    if (!now || now >= full) return;
    size_t n = sizeof phys;
    if (sysctlbyname("hw.memsize", &phys, &n, NULL, 0)) return;
    // Leave a tenth of the memory for whatever is still running.
    const int64_t spare = (int64_t)(phys / 100) * (sysctl_int("kern.memorystatus_level", 100) - 10);
    if (spare <= 0) return;
    const uint64_t want = now + (uint64_t)spare < full ? now + (uint64_t)spare : full;
    if (ink_model_resize_cache(g_model, want))
        fprintf(stderr, "ink-server: expert cache back to %.2f of %.2f GB\n", want / 1e9, full / 1e9);
}

static pthread_mutex_t g_awake_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_awake_n;
static IOPMAssertionID g_awake_id[2];

void ink_keep_awake_begin(void) {
    // The first does nothing in a dark wake, where a Mac used over SSH often runs. The second covers that, on AC power.
    const CFStringRef type[2] = {kIOPMAssertPreventUserIdleSystemSleep, kIOPMAssertNetworkClientActive};
    pthread_mutex_lock(&g_awake_mu);
    if (g_awake_n++ == 0 && !getenv("INK_ALLOW_SLEEP"))
        for (int i = 0; i < 2; i++)
            if (IOPMAssertionCreateWithName(type[i], kIOPMAssertionLevelOn, CFSTR("ink is working"), &g_awake_id[i]) != kIOReturnSuccess)
                g_awake_id[i] = kIOPMNullAssertionID;
    pthread_mutex_unlock(&g_awake_mu);
}

void ink_keep_awake_end(void) {
    pthread_mutex_lock(&g_awake_mu);
    if (g_awake_n > 0 && --g_awake_n == 0)
        for (int i = 0; i < 2; i++) {
            if (g_awake_id[i] != kIOPMNullAssertionID) IOPMAssertionRelease(g_awake_id[i]);
            g_awake_id[i] = kIOPMNullAssertionID;
        }
    pthread_mutex_unlock(&g_awake_mu);
}

static kvcache_opts g_kvo;

static int open_representation(int rep, char *err, size_t errlen) {
    // The 2-bit dense layers are trained for the small model alone and come with its .inkx file.
    ink_model_opts o = g_mopts;
    if (rep && (o.dense_bits == INK_DENSE_S2 || (o.dense_bits == 0 && strstr(g_paths[0], "-Full-U26-")))) o.dense_bits = 4;
    g_model = ink_model_open_ex(g_paths[rep], &o, err, errlen);
    if (!g_model) return -1;
    spec_cal_init(g_model);
    ink_model_prepare_server(g_model, 0);
    ink_context_share(g_model);
    g_kv = kvcache_new(g_model, &g_kvo, err, errlen);
    if (!g_kv) { ink_model_close(g_model); g_model = NULL; return -1; }
    g_rep = rep;
    return 0;
}

// Replaces the model in memory with its other compression, which goes on from the same contexts. Nothing may be running.
static int switch_representation(const req_job *j, char *err, size_t errlen) {
    const int from = g_rep, to = j->sp.helper;
    const double t0 = now_s();
    kvcache_hand_over(g_kv, j->prompt, j->n_prompt);
    const double t1 = now_s();
    kvcache_free(g_kv); g_kv = NULL;
    ink_model_close(g_model); g_model = NULL;
    if (!open_representation(to, err, errlen)) {
        fprintf(stderr, "ink-server: switched to %s: contexts saved in %.2fs, opened in %.2fs\n", g_paths[to], t1 - t0, now_s() - t1);
        return 0;
    }
    char again[512] = "";
    if (open_representation(from, again, sizeof again)) { fprintf(stderr, "ink-server: neither model opens any more: %s\n", again); abort(); }
    return -1;
}

static void *sched_thread(void *arg) {
    (void)arg;
    int awake = 0;
    // Run on performance cores so Metal command encoding runs at full speed.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    active_slot slots[16];
    memset(slots, 0, sizeof slots);
    for (int i = 0; i < 16; i++) slots[i].kv_slot = -1;

    for (;;) {
        const int spec_k = g_spec > 0 ? (g_drafter ? (g_spec < 7 ? g_spec : 7) : (g_spec < 15 ? g_spec : 15)) : 0;
        // 1. Retire cancelled slots, then admit queued jobs into free slots.
        for (int i = 0; i < g_slots; i++) {
            if (slots[i].state != SL_FREE && job_is_cancelled(slots[i].job))
                slot_retire(&slots[i], 0, NULL);
        }

        int n_active = 0;
        for (int i = 0; i < g_slots; i++) if (slots[i].state != SL_FREE) n_active++;

        pthread_mutex_lock(&g_sched_mu);
        if (awake && n_active == 0 && !g_q_head) {
            pthread_mutex_unlock(&g_sched_mu);
            ink_keep_awake_end();
            awake = 0;
            pthread_mutex_lock(&g_sched_mu);
        }
        for (int idle_ms = 0, more = 1; n_active == 0 && !g_q_head && !g_stop;) {
            if (!more) { pthread_cond_wait(&g_sched_cv, &g_sched_mu); continue; }
            const int ms = idle_ms < 10000 ? YIELD_POLL_MS : 1000;   // tools start soon after a reply; later, wake up less
            const struct timespec poll = {ms / 1000, ms % 1000 * 1000000L};
            if (pthread_cond_timedwait_relative_np(&g_sched_cv, &g_sched_mu, &poll) != ETIMEDOUT) continue;
            if (idle_ms < 10000) idle_ms += ms;
            pthread_mutex_unlock(&g_sched_mu);
            more = yield_memory(idle_ms);
            pthread_mutex_lock(&g_sched_mu);
        }
        if (n_active == 0 && g_q_head) {
            pthread_mutex_unlock(&g_sched_mu);
            if (g_gpu_failed) {
                uint64_t full = 0;
                ink_model_recover_gpu(g_model);
                if (g_gpu_failed == 2 && ink_model_cache_bytes(g_model, &full)) ink_model_resize_cache(g_model, full / 4);
                g_gpu_failed = 0;
            }
            reclaim_memory();
            pthread_mutex_lock(&g_sched_mu);
        }
        if (g_stop && n_active == 0 && !g_q_head) {
            pthread_mutex_unlock(&g_sched_mu);
            break;
        }

        if (!awake && g_q_head) {
            pthread_mutex_unlock(&g_sched_mu);
            ink_keep_awake_begin();
            awake = 1;
            pthread_mutex_lock(&g_sched_mu);
        }
        while (g_q_head && n_active < g_slots) {
            req_job *j = g_q_head;
            if (j->sp.helper != g_rep && n_active > 0) break;   // first let the running replies finish
            g_q_head = j->next;
            if (!g_q_head) g_q_tail = NULL;
            g_q_len--;
            pthread_mutex_unlock(&g_sched_mu);

            if (job_is_cancelled(j)) {
                pthread_mutex_lock(&j->mu);
                j->done = 1;
                pthread_cond_signal(&j->cv);
                pthread_mutex_unlock(&j->mu);
                pthread_mutex_lock(&g_sched_mu);
                continue;
            }
            int idx = -1;
            for (int i = 0; i < g_slots; i++) if (slots[i].state == SL_FREE) { idx = i; break; }
            active_slot *a = &slots[idx];
            char err[512] = "";
            int at = 0;
            const int ready = j->sp.helper == g_rep || !switch_representation(j, err, sizeof err);
            int kv_sl = !ready ? -1 : kvcache_acquire_ex(g_kv, j->prompt, j->n_prompt, j->lora, j->lora_scale, j->lora_tag,
                                           &at, &j->st.kv, err, sizeof err);
            if (kv_sl < 0) {
                pthread_mutex_lock(&j->mu);
                j->rc = -1;
                snprintf(j->err, sizeof j->err, "%s", err[0] ? err : "failed to acquire session slot");
                j->done = 1;
                pthread_cond_signal(&j->cv);
                pthread_mutex_unlock(&j->mu);
                pthread_mutex_lock(&g_sched_mu);
                continue;
            }
            a->state = SL_PREFILL;
            a->kv_slot = kv_sl;
            a->s = kvcache_session(g_kv, kv_sl);
            ink_session_set_greedy(a->s, 0);
            ink_session_set_screened(a->s, 0);
            a->job = j;
            a->at = at;
            a->dec_t0 = 0;
            a->gen = malloc((size_t)(j->max_new > 0 ? j->max_new : 1) * sizeof *a->gen);
            a->n_gen = 0;
            if (spec_k > 0) {
                int hcap = j->n_prompt + (j->max_new > 0 ? j->max_new : 1);
                a->hist = malloc((size_t)hcap * sizeof *a->hist);
                memcpy(a->hist, j->prompt, (size_t)j->n_prompt * sizeof *a->hist);
                a->n_hist = j->n_prompt;
                if (!getenv("INK_NO_SUFFIX")) {
                    a->local_sc = ink_suffix_new(hcap + 256 > 16384 ? hcap + 256 : 16384);
                    ink_suffix_add(a->local_sc, j->prompt, j->n_prompt, 1);
                }
            }
            a->k_now = g_drafter ? spec_k : (spec_k < 4 ? spec_k : 4);
            a->misses = a->cooldown = a->backoff = 0;
            a->cur_ch = 1; // default TEXT; prompt tail updates if inside THINK
            for (int pi = j->n_prompt - 1; pi >= 0 && pi >= j->n_prompt - 16; pi--) {
                if (j->prompt[pi] == T_THINK) { a->cur_ch = 0; break; }
                if (j->prompt[pi] == T_TEXT) { a->cur_ch = 1; break; }
                if (j->prompt[pi] == T_TOOLJSON) { a->cur_ch = 2; break; }
            }
            a->ch_depth[0] = 4.0f; a->ch_depth[1] = 5.0f; a->ch_depth[2] = 6.0f;
            a->ch_rate[0] = 1.12f; a->ch_rate[1] = 1.15f; a->ch_rate[2] = 1.20f;
            a->ch_acc[0] = 0.68f;  a->ch_acc[1] = 0.74f;  a->ch_acc[2] = 0.86f;
            a->ch_w[0] = 2.5f;     a->ch_w[1] = 2.5f;     a->ch_w[2] = 2.5f;
            a->sf_acc_ema = 0.75f;
            a->sf_wcap = 15;
            n_active++;
            refresh_health_kv();
            pthread_mutex_lock(&g_sched_mu);
        }
        pthread_mutex_unlock(&g_sched_mu);

        // 2. Promote any cache-hit prefill slots (0 tokens left) immediately so they batch on step 1,
        //    then count remaining prefill vs decoding slots.
        int pf_idx = -1, n_dec = 0;
        active_slot *dec[16];
        for (int i = 0; i < g_slots; i++) {
            if (slots[i].state == SL_PREFILL && slots[i].at >= slots[i].job->n_prompt) {
                active_slot *a = &slots[i];
                req_job *j = a->job;
                char err[512] = "";
                int prc = kvcache_prefill_step(g_kv, a->kv_slot, j->prompt, j->n_prompt, j->split,
                                               &a->at, 0, 0, &j->st.kv, err, sizeof err);
                if (prc < 0) {
                    slot_retire(a, -1, err);
                } else {
                    refresh_health_kv();
                    a->dec_t0 = now_s();
                    if (j->max_new <= 0) {
                        slot_retire(a, 0, NULL);
                    } else {
                        if (is_gpu_stoch(j)) {
                            ink_sample_cfg sc = make_gpu_samp_cfg(j);
                            if (ink_sample_last(a->s, &sc, &a->next, err, sizeof err)) { slot_retire(a, -1, err); continue; }
                            note_drawn(&j->sp, a->s, 1);
                        } else {
                            a->next = sample_or_accept(ink_logits(a->s), &j->sp, a->gen, a->n_gen, -1, NULL, ink_argmax(a->s), j->gram);
                        }
                        ink_session_set_greedy(a->s, is_fast_greedy(j));
                        ink_session_set_screened(a->s, screen_window(j));
                        if (!slot_emit(a, a->next)) a->state = SL_DECODE;
                    }
                }
            }
            if (slots[i].state == SL_PREFILL && pf_idx < 0) pf_idx = i;
            else if (slots[i].state == SL_DECODE) dec[n_dec++] = &slots[i];
        }

        // 3. Advance one prefill chunk (512 tokens if other requests are decoding, 2048 if alone).
        if (pf_idx >= 0) {
            active_slot *a = &slots[pf_idx];
            req_job *j = a->job;
            char err[512] = "";
            int chunk = n_dec > 0 ? 512 : 2048;
            int prc = kvcache_prefill_step(g_kv, a->kv_slot, j->prompt, j->n_prompt, j->split,
                                           &a->at, chunk, is_fast_greedy(j) ? 1e-3f : screen_window(j), &j->st.kv, err, sizeof err);
            if (prc < 0) {
                slot_retire(a, -1, err);
            } else if (prc > 0) {
                refresh_health_kv();
                a->dec_t0 = now_s();
                if (j->max_new <= 0) {
                    slot_retire(a, 0, NULL);
                } else {
                    int s_rc = 0;
                    if (is_gpu_stoch(j)) {
                        ink_sample_cfg sc = make_gpu_samp_cfg(j);
                        s_rc = ink_sample_last(a->s, &sc, &a->next, err, sizeof err);
                        if (!s_rc) note_drawn(&j->sp, a->s, 1);
                    } else {
                        a->next = sample_or_accept(ink_logits(a->s), &j->sp, a->gen, a->n_gen, -1, NULL, ink_argmax(a->s), j->gram);
                    }
                    if (s_rc) {
                        slot_retire(a, -1, err);
                    } else {
                        ink_session_set_greedy(a->s, is_fast_greedy(j));
                        ink_session_set_screened(a->s, screen_window(j));
                        if (!slot_emit(a, a->next)) {
                            a->state = SL_DECODE;
                            dec[n_dec++] = a;
                        }
                    }
                }
            }
        }

        // 4. Advance all decoding slots: single-slot speculative or multi-slot speculative/batched.
        if (n_dec == 1) {
            active_slot *a = dec[0];
            if (spec_k > 0) {
                slot_step_single_spec(a, spec_k);
            } else {
                char err[512] = "";
                if (is_gpu_stoch(a->job)) {
                    ink_sample_cfg sc = make_gpu_samp_cfg(a->job);
                    int32_t next_tok = 0;
                    if (ink_decode_sample(a->s, a->next, &sc, &next_tok, err, sizeof err)) {
                        slot_retire(a, -1, err);
                    } else {
                        a->job->st.passes++;
                        note_drawn(&a->job->sp, a->s, 1);
                        a->next = next_tok;
                        slot_emit(a, a->next);
                    }
                } else if (ink_decode(a->s, a->next, err, sizeof err)) {
                    slot_retire(a, -1, err);
                } else {
                    a->job->st.passes++;
                    a->next = sample_or_accept(ink_logits(a->s), &a->job->sp, a->gen, a->n_gen, -1, NULL, ink_argmax(a->s), a->job->gram);
                    slot_emit(a, a->next);
                }
            }
        } else if (n_dec >= 2) {
            ink_session *ss[16];
            int32_t root_toks[16];
            int nd_want[16] = {0}, nd_use[16] = {0};
            int32_t drafts[16][16];
            float draft_q[16][16];
            int any_draft = 0;
            for (int k = 0; k < n_dec; k++) {
                ss[k] = dec[k]->s;
                root_toks[k] = dec[k]->next;
            }
            if (spec_k > 0 && n_dec < 16) {
                int budget = 16 - n_dec;
                for (int k = 0; k < n_dec; k++) {
                    active_slot *a = dec[k];
                    req_job *j = a->job;
                    int pos = ink_session_pos(a->s);
                    int avail = j->max_new - a->n_gen - 1;
                    if (g_ctx - pos - 1 < avail) avail = g_ctx - pos - 1;
                    int cap = spec_k < avail ? spec_k : avail;
                    if (cap > budget) cap = budget;
                    if (cap < 1) continue;
                    int got = 0;
                    if (a->local_sc || g_suffix) {
                        ink_tree_node pool[32];
                        if (g_suffix) pthread_mutex_lock(&g_suffix_mu);
                        int nn = ink_suffix_draft_tree(a->local_sc, g_suffix, a->hist, a->n_hist,
                                                       cap, cap + 8 < 32 ? cap + 8 : 32, 3, pool);
                        if (g_suffix) pthread_mutex_unlock(&g_suffix_mu);
                        int cur = 0;
                        while (got < cap) {
                            int nxt = -1;
                            for (int i = 1; i < nn; i++) {
                                if (pool[i].parent == cur && pool[i].rank == 0) { nxt = i; break; }
                            }
                            if (nxt < 0) break;
                            drafts[k][got] = pool[nxt].token;
                            draft_q[k][got] = pool[nxt].cum_q;
                            got++;
                            cur = nxt;
                        }
                    } else if (a->hist) {
                        got = lookup_draft(a->hist, a->n_hist, cap, drafts[k], 3);
                        float cq = 1.0f;
                        for (int d = 0; d < got; d++) { cq *= 0.78f; draft_q[k][d] = cq; }
                    }
                    if (got > 0 && j->gram) {
                        ink_grammar *tg = ink_grammar_clone(j->gram);
                        for (int d = 0; d < got; d++) {
                            if (ink_grammar_advance(tg, drafts[k][d]) != 0) { got = d; break; }
                        }
                        ink_grammar_free(tg);
                    }
                    nd_want[k] = got;
                }
                // Greedy marginal-gain allocation across all active slots using true multi-slot batch cost:
                //   rate = ((n_dec + sum(cum_q)) / n_dec) / ((1 + extra[n_dec + d]) / (1 + extra[n_dec]))
                // Only engage speculative verify when expected aggregate throughput beats plain n_dec batching.
                int cur_idx[16] = {0}, pick_slot[16];
                float base_cost = 1.0f + g_cal.extra[n_dec];
                float tot_gain = 0.f, best_rate = 1.04f;
                int best_d = 0;
                for (int d = 1; d <= budget; d++) {
                    int bk = -1;
                    float bq = -1.f;
                    for (int k = 0; k < n_dec; k++) {
                        if (cur_idx[k] < nd_want[k] && draft_q[k][cur_idx[k]] > bq) {
                            bq = draft_q[k][cur_idx[k]];
                            bk = k;
                        }
                    }
                    if (bk < 0) break;
                    pick_slot[d - 1] = bk;
                    cur_idx[bk]++;
                    tot_gain += bq;
                    float new_cost = 1.0f + g_cal.extra[n_dec + d];
                    float rate = (((float)n_dec + tot_gain) / (float)n_dec) * (base_cost / new_cost);
                    if (rate > best_rate) { best_rate = rate; best_d = d; }
                }
                if (best_d > 0) {
                    for (int i = 0; i < best_d; i++) nd_use[pick_slot[i]]++;
                    any_draft = 1;
                }
            }
            char err[512] = "";
            if (any_draft) {
                int32_t flat_toks[16];
                int lens[16], total_L = 0;
                for (int k = 0; k < n_dec; k++) {
                    flat_toks[total_L++] = root_toks[k];
                    for (int d = 0; d < nd_use[k]; d++) flat_toks[total_L++] = drafts[k][d];
                    lens[k] = 1 + nd_use[k];
                }
                double ft0 = now_s();
                if (ink_forward_batch(ss, flat_toks, lens, n_dec, err, sizeof err)) {
                    for (int k = 0; k < n_dec; k++) slot_retire(dec[k], -1, err);
                } else {
                    double ft_ms = (now_s() - ft0) * 1e3;
                    if (total_L <= 16 && g_cal.have_dec_ms && g_cal.dec_ms_ema > 0.1) {
                        double obs = ft_ms / g_cal.dec_ms_ema - 1.0;
                        if (obs < 0.05) obs = 0.05;
                        if (obs > 9.0) obs = 9.0;
                        g_cal.extra[total_L] = 0.80f * g_cal.extra[total_L] + 0.20f * (float)obs;
                    }
                    for (int k = 0; k < n_dec; k++) {
                        active_slot *a = dec[k];
                        req_job *j = a->job;
                        const int nd = nd_use[k];
                        const float *bl = ink_batch_logits(a->s);
                        const int32_t *ba = ink_batch_argmax(a->s);
                        j->st.passes++;
                        j->st.batched_steps++;
                        j->st.drafted += nd;
                        int acc = 0, stopped = 0;
                        int32_t pred = 0;
                        for (int d = 0; d < nd; d++) {
                            int ok = 0;
                            pred = sample_or_accept(bl + (size_t)d * INK_VOCAB, &j->sp, a->gen, a->n_gen,
                                                    drafts[k][d], &ok, ba[d], j->gram);
                            if (!ok) break;
                            acc++;
                            a->gen[a->n_gen++] = pred;
                            if (a->hist) a->hist[a->n_hist++] = pred;
                            if (a->local_sc) ink_suffix_add(a->local_sc, &pred, 1, 0);
                            if (j->gram) ink_grammar_advance(j->gram, pred);
                            if (sampling_dynamic(&j->sp.policy)) slot_track_channel(a, pred);
                            job_push_tok(j, pred);
                            if (j->sp.halt || is_stop_tok(j->chat, pred) || a->n_gen >= j->max_new) { stopped = 1; break; }
                        }
                        if (!stopped && acc == nd) {
                            pred = sample_or_accept(bl + (size_t)nd * INK_VOCAB, &j->sp, a->gen, a->n_gen,
                                                    -1, NULL, ba[nd], j->gram);
                        }
                        j->st.accepted += acc;
                        if (ink_rollback(a->s, 1 + acc, err, sizeof err)) {
                            slot_retire(a, -1, err);
                            continue;
                        }
                        if (stopped) { slot_retire(a, 0, NULL); continue; }
                        a->next = pred;
                        slot_emit(a, a->next);
                    }
                }
            } else {
                double bt0 = now_s();
                if (ink_decode_batch(ss, root_toks, n_dec, err, sizeof err)) {
                    for (int k = 0; k < n_dec; k++) slot_retire(dec[k], -1, err);
                } else {
                    double bt_ms = (now_s() - bt0) * 1e3;
                    if (n_dec <= 16) {
                        if (g_cal.have_dec_ms == 0) {
                            g_cal.dec_ms_ema = bt_ms / (1.0 + g_cal.extra[n_dec]);
                            g_cal.have_dec_ms = 2;
                        } else if (g_cal.have_dec_ms == 1 && g_cal.dec_ms_ema > 0.1) {
                            double obs = bt_ms / g_cal.dec_ms_ema - 1.0;
                            if (obs < 0.05) obs = 0.05;
                            if (obs > 9.0) obs = 9.0;
                            g_cal.extra[n_dec] = 0.80f * g_cal.extra[n_dec] + 0.20f * (float)obs;
                        }
                    }
                    for (int k = 0; k < n_dec; k++) {
                        active_slot *a = dec[k];
                        a->job->st.passes++;
                        a->job->st.batched_steps++;
                        a->next = sample_or_accept(ink_logits(a->s), &a->job->sp, a->gen, a->n_gen, -1, NULL, ink_argmax(a->s), a->job->gram);
                        slot_emit(a, a->next);
                    }
                }
            }
        }
    }
    return NULL;
}

static int generate(gen_ctx *g, const int32_t *prompt, int n_prompt, int split, int max_new, samp_t *sp,
                    ink_grammar *gram, const ink_lora *lora, float lora_scale, uint64_t lora_tag,
                    gen_stats *st, char *err, size_t errlen) {
    // Hold back only the rewindable reasoning suffix. Never retract streamed tokens.
    // Also kept with a thinking budget, to continue from the same tokens once the thought is closed.
    const int budget = g->chat && !gram ? sp->think_budget : 0;
    const int keep = sp->policy.rewind_enabled || budget;
    int32_t *history = keep ? malloc((size_t)(n_prompt + max_new + 2) * sizeof *history) : NULL;
    if (keep && !history) { snprintf(err, errlen, "history allocation failed"); return -1; }
    if (history) memcpy(history, prompt, (size_t)n_prompt * sizeof *history);
    int32_t *generated = history ? history + n_prompt : NULL;
    sampling_policy detector = sp->policy;
    int sent = 0, cut = 0, thought = 0, closed = 0;
    req_job job;
    memset(&job, 0, sizeof job);
    job.prompt = prompt;
    job.n_prompt = n_prompt;
    job.split = split;
    job.max_new = max_new;
    job.chat = g->chat;
    job.sp = *sp;
    job.gram = gram;
    job.lora = lora;
    job.lora_scale = lora_scale;
    job.lora_tag = lora_tag;
    job.st.prompt = n_prompt;
    pthread_mutex_init(&job.mu, NULL);
    pthread_cond_init(&job.cv, NULL);

    pthread_mutex_lock(&g_sched_mu);
    if (g_q_tail) g_q_tail->next = &job;
    else g_q_head = &job;
    g_q_tail = &job;
    g_q_len++;
    pthread_cond_signal(&g_sched_cv);
    pthread_mutex_unlock(&g_sched_mu);

    g->finish = "length";
    int emitted = 0, local_stop = 0;
    for (;;) {
        int32_t tok = 0;
        int have = 0, done = 0;
        pthread_mutex_lock(&job.mu);
        while (job.out_head == job.out_tail && !job.done)
            pthread_cond_wait(&job.cv, &job.mu);
        if (job.out_head < job.out_tail) {
            tok = job.out[job.out_head++];
            have = 1;
        } else {
            done = job.done;
        }
        pthread_mutex_unlock(&job.mu);

        if (have && !local_stop) {
            emitted++;
            if (generated) {
                generated[emitted-1] = tok;
                if (sp->policy.rewind_enabled && emitted < max_new)
                    cut = repeat_boundary(&detector, generated, emitted-1, tok);
                if (ink_token_is_control(g_tok, tok)) {
                    detector.channel = tok == T_THINK ? AS_REASONING : AS_NORMAL;
                    detector.reasoning_start = emitted;
                }
                if (detector.channel == AS_REASONING) thought++;
                closed = budget && !cut && detector.channel == AS_REASONING && thought >= budget && max_new - emitted > 64;
                int limit = cut ? cut : sp->policy.rewind_enabled && !closed && detector.channel == AS_REASONING ? emitted - 192 : emitted;
                while (sent < limit && !local_stop) local_stop = on_token(g, generated[sent++]);
                if (local_stop) closed = 0;
            } else local_stop = on_token(g, tok);
            if (cut || closed || local_stop) {
                local_stop = 1;
                pthread_mutex_lock(&job.mu);
                job.cancel = 1;
                pthread_mutex_unlock(&job.mu);
                pthread_mutex_lock(&g_sched_mu);
                pthread_cond_signal(&g_sched_cv);
                pthread_mutex_unlock(&g_sched_mu);
            }
        } else if (done) {
            break;
        }
    }

    if (generated && !cut && !closed)
        while (sent < emitted && !local_stop) local_stop = on_token(g, generated[sent++]);
    *st = job.st;
    st->policy = job.sp.policy;
    st->unsure = job.sp.unsure;
    st->completion = emitted;
    int rc = job.rc;
    if (closed && sp->stop_thought && (sp->stop_thought < 0 || job.sp.unsure >= sp->stop_thought)) { job.sp.halt = 1; closed = 0; }
    if (job.sp.halt) g->finish = "thought";
    if (rc && err && errlen) snprintf(err, errlen, "%s", job.err[0] ? job.err : "generation error");
    free(job.out);
    pthread_cond_destroy(&job.cv);
    pthread_mutex_destroy(&job.mu);
    if ((cut || closed) && !rc) {
        // Re-submit the exact retained IDs so the KV cache matches the new branch.
        // Debit all draws, including the abandoned branch, from the original budget.
        samp_t retry = *sp;
        retry.policy.rewind_enabled = 0;
        if (cut) {
            retry.policy.channel = AS_REASONING;
            retry.blocked_first = generated[cut] + 1;
        } else {
            // End the thought and open the next message, which must be a tool call or text. A later thought gets little room.
            generated[emitted] = T_END;
            generated[emitted + 1] = T_MODEL;
            on_token(g, T_END);
            on_token(g, T_MODEL);
            cut = emitted + 2;
            retry.blocked_first = T_THINK + 1;
            retry.think_budget = 128;
        }
        retry.rng = job.sp.rng;
        retry.thinking = !closed;
        retry.unsure = job.sp.unsure;   // goes on counting
        gen_stats tail = {0};
        rc = generate(g, history, n_prompt + cut, split, max_new - (closed ? cut : emitted), &retry,
                      NULL, lora, lora_scale, lora_tag, &tail, err, errlen);
        st->completion += tail.completion;
        st->unsure = tail.unsure;
        st->decode_s += tail.decode_s;
        st->prefill_s += tail.prefill_s;
        st->passes += tail.passes;
        st->drafted += tail.drafted;
        st->accepted += tail.accepted;
        st->batched_steps += tail.batched_steps;
        st->policy.tool_tokens += tail.policy.tool_tokens;
        if (closed) {
            st->thoughts_closed = 1 + tail.thoughts_closed;
        } else {
            st->policy.rewinds = 1;
            st->policy.discarded = emitted - cut;
            st->thoughts_closed = tail.thoughts_closed;
        }
    }
    free(history);
    return rc;
}

// ------------------------------------------------------------------ handlers

static void stats_json(sbuf *b, const gen_stats *st) {
    sb_printf(b, "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                 "\"prompt_tokens_details\":{\"cached_tokens\":%d}",
              st->prompt, st->completion, st->prompt + st->completion, st->cached);
    if (st->decode_s > 0) sb_printf(b, ",\"completion_seconds\":%.3f", st->decode_s);
    if (st->unsure) sb_printf(b, ",\"unsure_tokens\":%d", st->unsure);
    if (st->thoughts_closed) sb_printf(b, ",\"thoughts_closed\":%d", st->thoughts_closed);
    if (st->policy.rewind_enabled)
        sb_printf(b, ",\"reasoning_rewinds\":%d,\"rewound_tokens\":%d", st->policy.rewinds, st->policy.discarded);
    if (st->policy.repeat_margin > 0)
        sb_printf(b, ",\"reasoning_penalties\":%d", st->policy.repeat_penalties);
    if (sampling_dynamic(&st->policy))
        sb_printf(b, ",\"reasoning_boosts\":%d,\"boosted_tokens\":%d,\"tool_temperature_tokens\":%d",
                  st->policy.boosts, st->policy.boosted_tokens, st->policy.tool_tokens);
    sb_puts(b, "}");
}

static int parse_sampling(const jval *req, samp_t *sp, char *err, size_t errlen) {
    memset(sp, 0, sizeof *sp);
    sp->temperature = (float)json_num(json_get(req, "temperature"), 1.0);
    sp->policy.base = sp->temperature;
    const jval *rewind_opt = json_get(req, "reasoning_rewind");
    if (rewind_opt && rewind_opt->t != J_BOOL) {
        snprintf(err, errlen, "reasoning_rewind must be a boolean");
        return -1;
    }
    sp->policy.rewind_enabled = json_bool(rewind_opt, 0);
    sp->helper = json_bool(json_get(req, "helper"), 0) && g_paths[1][0];
    const jval *stop = json_get(req, "stop_after_thought");     // true, or only after this many unsure tokens
    sp->stop_thought = stop && stop->t == J_NUM ? (int)stop->num : json_bool(stop, 0) ? -1 : 0;
    if (stop && stop->t == J_NUM && !(stop->num >= 1 && stop->num <= 1e6)) {
        snprintf(err, errlen, "stop_after_thought must be true or a number of unsure tokens");
        return -1;
    }
    const jval *think = json_get(req, "reasoning_budget");
    sp->think_budget = (int)json_num(think, 0);
    if (think && think->t != J_NULL && !(think->t == J_NUM && think->num >= 1 && think->num <= 1e6)) {
        snprintf(err, errlen, "reasoning_budget must be a number of tokens");
        return -1;
    }
    sp->policy.repeat_margin = (float)json_num(json_get(req, "reasoning_repeat_margin"), 0);
    if (json_get(req, "reasoning_repeat_margin") &&
        !(sp->policy.repeat_margin > 0 && sp->policy.repeat_margin <= 5)) {
        snprintf(err, errlen, "reasoning_repeat_margin must be in (0,5]");
        return -1;
    }
    const jval *tool = json_get(req, "tool_temperature"), *loop = json_get(req, "reasoning_loop_temperature");
    sp->policy.tool = (float)json_num(tool, -1);
    sp->policy.loop = (float)json_num(loop, -1);
    if ((tool && !(sp->policy.tool >= 0 && sp->policy.tool <= 2)) ||
        (loop && !(sp->policy.loop > sp->temperature && sp->policy.loop <= 2))) {
        snprintf(err, errlen, "tool_temperature must be in [0,2] and reasoning_loop_temperature in (temperature,2]");
        return -1;
    }
    sp->top_p = (float)json_num(json_get(req, "top_p"), 1.0);
    sp->top_k = (int)json_num(json_get(req, "top_k"), 0);
    sp->min_p = (float)json_num(json_get(req, "min_p"), 0.0);
    sp->presence = (float)json_num(json_get(req, "presence_penalty"), 0.0);
    sp->frequency = (float)json_num(json_get(req, "frequency_penalty"), 0.0);
    sp->logit_bias = json_get(req, "logit_bias");
    const jval *seed = json_get(req, "seed");
    sp->rng = seed && seed->t == J_NUM ? (uint64_t)(int64_t)seed->num : (uint64_t)time(NULL) ^ (uint64_t)(uintptr_t)sp;
    if (sp->temperature < 0 || sp->temperature > 2.0f) { snprintf(err, errlen, "temperature must be in [0, 2]"); return -1; }
    if (sp->top_p <= 0 || sp->top_p > 1) { snprintf(err, errlen, "top_p must be in (0, 1]"); return -1; }
    if (json_num(json_get(req, "n"), 1) != 1) { snprintf(err, errlen, "only n = 1 is supported"); return -1; }
    return 0;
}

static int parse_stops(const jval *req, const char **stops, int *n, size_t *max) {
    const jval *s = json_get(req, "stop");
    *n = 0;
    *max = 0;
    if (s && s->t == J_STR && s->len) stops[(*n)++] = s->str;
    else if (s && s->t == J_ARR)
        for (size_t i = 0; i < s->n && *n < 8; i++)
            if (s->items[i]->t == J_STR && s->items[i]->len) stops[(*n)++] = s->items[i]->str;
    for (int i = 0; i < *n; i++) if (strlen(stops[i]) > *max) *max = strlen(stops[i]);
    return 0;
}

static void handle_generate(int fd, const jval *req, int chat, int keep_alive) {
    char err[512] = "";
    prompt_t p = {0};
    if (chat) {
        if (render_chat(req, &p, err, sizeof err)) { send_error(fd, 400, "invalid_request_error", err, keep_alive); pt_free(&p); return; }
    } else {
        const jval *pr = json_get(req, "prompt");
        if (pr && pr->t == J_ARR && pr->n == 1 && pr->items[0]->t == J_STR) pr = pr->items[0];
        if (pr && pr->t == J_STR) {
            // Raw completions read control tokens written in the prompt.
            sb_put(&p.text, pr->str, pr->len);
            int need = ink_tokenize(g_tok, pr->str, pr->len, 1, NULL, 0);
            p.toks = malloc((size_t)(need ? need : 1) * sizeof *p.toks);
            p.n = p.cap = ink_tokenize(g_tok, pr->str, pr->len, 1, p.toks, need);
        } else if (pr && pr->t == J_ARR) {
            for (size_t i = 0; i < pr->n; i++) {
                double v = json_num(pr->items[i], -1);
                if (v < 0 || v >= ink_tokenizer_n_vocab(g_tok)) { snprintf(err, sizeof err, "prompt must be a string or an array of token ids"); break; }
                pt_push(&p, (int32_t)v);
            }
        } else {
            snprintf(err, sizeof err, "prompt must be a string or an array of token ids");
        }
        if (err[0]) { send_error(fd, 400, "invalid_request_error", err, keep_alive); pt_free(&p); return; }
    }
    if (p.n == 0) { send_error(fd, 400, "invalid_request_error", "empty prompt", keep_alive); pt_free(&p); return; }
    if (p.n >= g_ctx) {
        snprintf(err, sizeof err, "prompt is %d tokens; the server context is %d", p.n, g_ctx);
        send_error(fd, 400, "context_length_exceeded", err, keep_alive);
        pt_free(&p);
        return;
    }
    samp_t sp;
    if (parse_sampling(req, &sp, err, sizeof err)) { send_error(fd, 400, "invalid_request_error", err, keep_alive); pt_free(&p); return; }
    // Raw replay may resume an unfinished reasoning span. Count repeats only
    // among newly generated tokens, never in the supplied history.
    if (!chat && (sp.policy.rewind_enabled || sampling_dynamic(&sp.policy))) {
        for (int i = p.n - 1; i >= 0; --i) {
            int32_t t = p.toks[i];
            if (t == T_THINK) { sp.policy.channel = AS_REASONING; sp.thinking = 1; break; }
            if (t == T_TOOLJSON) { sp.policy.channel = AS_TOOL; sp.temperature = sp.policy.tool >= 0 ? sp.policy.tool : sp.policy.base; break; }
            if (t == T_MODEL || t == T_USER || t == T_SYSTEM || t == T_TOOL ||
                t == T_TEXT || t == T_END || t == T_EOS || t == T_EOT) break;
        }
    }
    const jval *tools_v = chat ? json_get(req, "tools") : NULL;
    ink_grammar_chat_cfg gcfg = {
        T_MODEL, T_THINK, T_TEXT, T_END, T_EOS, T_EOT, T_TOOLJSON,
        chat, (tools_v && tools_v->t == J_ARR && tools_v->n > 0 && !json_bool(json_get(req, "response_only"), 0)) ? 1 : 0, chat ? p.allow_think : 0,
    };
    err[0] = '\0';
    ink_grammar *gram = ink_grammar_from_response_format(json_get(req, "response_format"), g_vidx, &gcfg, err, sizeof err);
    if (!gram && err[0]) { send_error(fd, 400, "invalid_request_error", err, keep_alive); pt_free(&p); return; }
    if (sp.policy.rewind_enabled && (gram || sp.policy.loop >= 0 || sp.policy.repeat_margin > 0 ||
            sp.presence || sp.frequency || sp.logit_bias)) {
        ink_grammar_free(gram);
        send_error(fd, 400, "invalid_request_error", "reasoning_rewind requires unconstrained sampling without penalties, bias or adaptive temperature", keep_alive);
        pt_free(&p);
        return;
    }
    const jval *mt = json_get(req, "max_completion_tokens");
    if (!mt || mt->t != J_NUM) mt = json_get(req, "max_tokens");
    int max_new = g_ctx - p.n;
    if (mt && mt->t == J_NUM && mt->num >= 1 && mt->num < max_new) max_new = (int)mt->num;

    // Resolve optional LoRA adapter ("lora": "name" | "none", "lora_scale": float, or "model": "<adapter-name>")
    const ink_lora *req_lora = NULL;
    float req_lora_scale = (float)json_num(json_get(req, "lora_scale"), 1.0);
    uint64_t req_lora_tag = 0;
    {
        const jval *lv = json_get(req, "lora");
        const char *mstr = json_str(json_get(req, "model"), NULL);
        int chosen = -1;
        if (lv && lv->t == J_STR) {
            if (lv->len == 0 || !strcmp(lv->str, "none") || !strcmp(lv->str, "base")) {
                chosen = -1;
            } else {
                for (int i = 0; i < g_n_loras; i++)
                    if (!strcmp(g_loras[i].name, lv->str)) { chosen = i; break; }
                if (chosen < 0) {
                    snprintf(err, sizeof err, "unknown lora adapter '%s'", lv->str);
                    ink_grammar_free(gram);
                    send_error(fd, 400, "invalid_request_error", err, keep_alive);
                    pt_free(&p);
                    return;
                }
            }
        } else if (mstr) {
            const char *nm = !strncmp(mstr, "lora:", 5) ? mstr + 5 : mstr;
            for (int i = 0; i < g_n_loras; i++)
                if (!strcmp(g_loras[i].name, nm)) { chosen = i; break; }
            if (chosen < 0 && g_default_lora >= 0 && strcmp(mstr, "base")) chosen = g_default_lora;
        } else if (g_default_lora >= 0) {
            chosen = g_default_lora;
        }
        if (chosen >= 0 && req_lora_scale != 0.0f) {
            req_lora = g_loras[chosen].lora;
            uint32_t sb = 0; memcpy(&sb, &req_lora_scale, 4);
            req_lora_tag = (g_loras[chosen].id << 32) ^ (uint64_t)sb ^ 0x9e3779b97f4a7c15ull;
            if (req_lora_tag == 0) req_lora_tag = 1;
        }
    }

    gen_ctx g = {0};
    g.fd = fd;
    g.chat = chat;
    g.stream = json_bool(json_get(req, "stream"), 0);
    g.include_usage = json_bool(json_get(json_get(req, "stream_options"), "include_usage"), 0);
    g.model = json_str(json_get(req, "model"), g_name);
    g.created = (long)time(NULL);
    rand_id(g.id, chat ? "chatcmpl-" : "cmpl-");
    const char *stops[8];
    g.stops = stops;
    parse_stops(req, stops, &g.n_stops, &g.max_stop);
    if (g_verbose) fprintf(stderr, "--- prompt (%d tokens)\n%s\n---\n", p.n, p.text.p ? p.text.p : "");

    if (g.stream) {
        char head[512];
        int h = snprintf(head, sizeof head, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%sConnection: close\r\n\r\n", CORS);
        if (write_all(fd, head, (size_t)h)) g.client_gone = 1;
        if (chat) sse_chunk(&g, "{\"role\":\"assistant\",\"content\":\"\"}", NULL);
    }

    if (chat && json_bool(json_get(req, "continue_thought"), 0)) {     // what comes next is a call or text
        on_token(&g, T_MODEL);
        sp.blocked_first = T_THINK + 1;
        sp.think_budget = 128;
    }
    gen_stats st = {0};
    int rc = g.client_gone ? 0 : generate(&g, p.toks, p.n, chat ? p.last_msg : -1, max_new, &sp, gram,
                                          req_lora, req_lora_scale, req_lora_tag, &st, err, sizeof err);
    ink_grammar_free(gram);
    if (g.state == ST_TOOL && rc == 0) finish_tool(&g);   // tool call cut off by max_tokens
    if (g.n_tools && !strcmp(g.finish ? g.finish : "", "stop")) g.finish = "tool_calls";
    char saved[64] = "", extra[320] = "";
    if (st.kv.saved) snprintf(saved, sizeof saved, ", %d saved to disk in %.0f ms", st.kv.saved, st.kv.save_s * 1e3);
    if (st.drafted > 0 && st.passes > 0 && st.batched_steps > 0)
        snprintf(extra, sizeof extra, ", spec %d/%d acc, %d batched", st.accepted, st.drafted, st.batched_steps);
    else if (st.drafted > 0 && st.passes > 0)
        snprintf(extra, sizeof extra, ", spec %d/%d acc, %.2f tok/pass", st.accepted, st.drafted, (double)st.completion / st.passes);
    else if (st.batched_steps > 0)
        snprintf(extra, sizeof extra, ", %d batched", st.batched_steps);
    if (g_dflash2 && st.drafted > 0) {
        size_t len = strlen(extra);
        snprintf(extra + len, sizeof extra - len, ", dflash2 %d/%d acc, %d/%d first hits, lookup %d/%d acc",
                 st.d2_accepted, st.d2_drafted, st.d2_hits, st.d2_passes,
                 st.accepted - st.d2_accepted, st.drafted - st.d2_drafted);
    }
    if (sp.helper) { size_t len = strlen(extra); snprintf(extra + len, sizeof extra - len, ", helper"); }
    if (st.root_alternates || st.root_missed) {
        size_t len = strlen(extra);
        snprintf(extra + len, sizeof extra - len, ", root alternatives %d/%d hit, %d omitted matches",
                 st.root_recovered, st.root_alternates, st.root_missed);
    }
    if (!g_suppress_request_log) fprintf(stderr, "%s: prompt %d tokens (%d from %s cache in %.0f ms%s), prefill %.2fs (%.0f tok/s), %d generated in %.2fs (%.1f tok/s%s), %s%s\n",
            g.id, st.prompt, st.cached, st.kv.source ? st.kv.source : "no", st.kv.restore_s * 1e3,
            saved, st.prefill_s, st.prefill_s > 0 ? (st.prompt - st.cached) / st.prefill_s : 0,
            st.completion, st.decode_s, st.decode_s > 0 ? st.completion / st.decode_s : 0, extra, g.finish ? g.finish : "?",
            g.client_gone ? " (client disconnected)" : "");

    if (g.stream) {
        if (rc) {
            sbuf b = {0};
            sb_puts(&b, "data: {\"error\":{\"message\":");
            sb_json_str(&b, err, strlen(err));
            sb_puts(&b, ",\"type\":\"server_error\"}}\n\n");
            if (!g.client_gone) write_all(fd, b.p, b.n);
            sb_free(&b);
        } else {
            flush_text(&g, 1);
            sse_chunk(&g, chat ? "{}" : "\"\"", g.finish);
            if (g.include_usage && !g.client_gone) {
                sbuf b = {0};
                sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":", g.id,
                          chat ? "chat.completion.chunk" : "text_completion", g.created);
                sb_json_str(&b, g.model, strlen(g.model));
                sb_puts(&b, ",\"choices\":[],\"usage\":");
                stats_json(&b, &st);
                sb_puts(&b, "}\n\n");
                write_all(fd, b.p, b.n);
                sb_free(&b);
            }
        }
        if (!g.client_gone) write_all(fd, "data: [DONE]\n\n", 14);
    } else if (rc) {
        send_error(fd, 500, "server_error", err, keep_alive);
    } else {
        sbuf b = {0};
        sb_printf(&b, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":", g.id, chat ? "chat.completion" : "text_completion", g.created);
        sb_json_str(&b, g.model, strlen(g.model));
        if (chat) {
            sb_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (g.content.n || !g.n_tools) sb_json_str(&b, g.content.p ? g.content.p : "", g.content.n);
            else sb_puts(&b, "null");
            if (g.reasoning.n) {
                sb_puts(&b, ",\"reasoning_content\":");
                sb_json_str(&b, g.reasoning.p, g.reasoning.n);
            }
            if (g.n_tools) {
                sb_puts(&b, ",\"tool_calls\":[");
                sb_put(&b, g.tool_calls.p, g.tool_calls.n);
                sb_puts(&b, "]");
            }
            sb_printf(&b, "},\"finish_reason\":\"%s\"}],\"usage\":", g.finish);
        } else {
            sb_puts(&b, ",\"choices\":[{\"index\":0,\"text\":");
            sb_json_str(&b, g.content.p ? g.content.p : "", g.content.n);
            sb_printf(&b, ",\"logprobs\":null,\"finish_reason\":\"%s\"}],\"usage\":", g.finish);
        }
        stats_json(&b, &st);
        sb_puts(&b, "}");
        send_json(fd, 200, &b, keep_alive);
        sb_free(&b);
    }
    sb_free(&g.content);
    sb_free(&g.reasoning);
    sb_free(&g.toolbuf);
    sb_free(&g.toolname);
    sb_free(&g.tool_calls);
    pt_free(&p);
}

static void handle_tokenize(int fd, const jval *req, int keep_alive) {
    const char *s = json_str(json_get(req, "content"), NULL);
    if (!s) { send_error(fd, 400, "invalid_request_error", "content must be a string", keep_alive); return; }
    size_t n = json_get(req, "content")->len;
    int special = json_bool(json_get(req, "parse_special"), 1);
    int k = ink_tokenize(g_tok, s, n, special, NULL, 0);
    int32_t *ids = malloc((size_t)(k ? k : 1) * sizeof *ids);
    ink_tokenize(g_tok, s, n, special, ids, k);
    sbuf b = {0};
    sb_puts(&b, "{\"tokens\":[");
    for (int i = 0; i < k; i++) sb_printf(&b, i ? ",%d" : "%d", ids[i]);
    sb_puts(&b, "]}");
    send_json(fd, 200, &b, keep_alive);
    sb_free(&b);
    free(ids);
}

static void handle_detokenize(int fd, const jval *req, int keep_alive) {
    const jval *t = json_get(req, "tokens");
    if (!t || t->t != J_ARR) { send_error(fd, 400, "invalid_request_error", "tokens must be an array", keep_alive); return; }
    sbuf text = {0};
    sb_put(&text, "", 0);
    for (size_t i = 0; i < t->n; i++) {
        size_t n;
        const char *p = ink_token_piece(g_tok, (int32_t)json_num(t->items[i], -1), &n);
        sb_put(&text, p, n);
    }
    sbuf b = {0};
    sb_puts(&b, "{\"content\":");
    sb_json_str(&b, text.p, text.n);
    sb_puts(&b, "}");
    send_json(fd, 200, &b, keep_alive);
    sb_free(&b);
    sb_free(&text);
}

static void handle_template(int fd, const jval *req, int keep_alive) {
    char err[512];
    prompt_t p = {0};
    if (render_chat(req, &p, err, sizeof err)) { send_error(fd, 400, "invalid_request_error", err, keep_alive); pt_free(&p); return; }
    sbuf b = {0};
    sb_puts(&b, "{\"prompt\":");
    sb_json_str(&b, p.text.p ? p.text.p : "", p.text.n);
    sb_puts(&b, ",\"tokens\":[");
    for (int i = 0; i < p.n; i++) sb_printf(&b, i ? ",%d" : "%d", p.toks[i]);
    sb_puts(&b, "]}");
    send_json(fd, 200, &b, keep_alive);
    sb_free(&b);
    pt_free(&p);
}

static void handle_suffix_seed(int fd, const jval *req, int keep_alive) {
    pthread_mutex_lock(&g_suffix_mu);
    if (!g_suffix) g_suffix = ink_suffix_new(262144);
    if (g_spec == 0) g_spec = 12;
    if (json_bool(json_get(req, "reset"), 0)) ink_suffix_reset(g_suffix);
    int files_indexed = 0, files_skipped = 0, tokens_added = 0;
    int max_files = (int)json_num(json_get(req, "max_files"), 2000);
    size_t max_bytes = (size_t)json_num(json_get(req, "max_file_bytes"), 512 * 1024);
    const jval *paths = json_get(req, "paths");
    if (paths && paths->t == J_ARR) {
        for (size_t i = 0; i < paths->n; i++) {
            const char *p = json_str(paths->items[i], NULL);
            if (!p || !p[0]) continue;
            ink_suffix_stats st = {0};
            if (ink_suffix_seed_dir(g_suffix, g_tok, p, max_files, max_bytes, &st) >= 0) {
                files_indexed += st.files_indexed;
                files_skipped += st.files_skipped;
                tokens_added += st.tokens_added;
            } else {
                files_skipped++;
            }
        }
    }
    const jval *txt = json_get(req, "text");
    if (txt && txt->t == J_STR && txt->len > 0) {
        int added = ink_suffix_seed_text(g_suffix, g_tok, txt->str, txt->len);
        if (added > 0) tokens_added += added;
    }
    ink_suffix_stats cur = {0};
    ink_suffix_get_stats(g_suffix, &cur);
    if (g_suffix_path[0] && tokens_added > 0) ink_suffix_save(g_suffix, g_suffix_path);
    pthread_mutex_unlock(&g_suffix_mu);

    sbuf b = {0};
    sb_printf(&b, "{\"files_indexed\":%d,\"files_skipped\":%d,\"tokens_added\":%d,\"total_tokens\":%d,\"capacity\":%d}",
              files_indexed, files_skipped, tokens_added, cur.total_tokens, cur.capacity);
    send_json(fd, 200, &b, keep_alive);
    sb_free(&b);
}

static int route(int fd, http_req *r) {
    int ka = r->keep_alive;
    char *q = strchr(r->path, '?');
    if (q) *q = 0;
    if (!strcmp(r->method, "OPTIONS")) return send_response(fd, 204, "text/plain", "", 0, ka);
    if (!strcmp(r->path, "/v1/suffix/stats") || !strcmp(r->path, "/suffix/stats")) {
        ink_suffix_stats st = {0};
        pthread_mutex_lock(&g_suffix_mu);
        if (g_suffix) ink_suffix_get_stats(g_suffix, &st);
        pthread_mutex_unlock(&g_suffix_mu);
        sbuf b = {0};
        sb_printf(&b, "{\"enabled\":%s,\"tokens\":%d,\"capacity\":%d,\"spec\":%d}",
                  (g_suffix && g_spec > 0) ? "true" : "false", st.total_tokens, st.capacity, g_spec);
        send_json(fd, 200, &b, ka);
        sb_free(&b);
        return 0;
    }
    if (!strcmp(r->path, "/health")) {
        sbuf b = {0};
        char kv[384];
        int qlen;
        pthread_mutex_lock(&g_sched_mu);
        snprintf(kv, sizeof kv, "%s", g_health_kv);
        qlen = g_q_len;
        pthread_mutex_unlock(&g_sched_mu);
        sb_printf(&b, "{\"status\":\"ok\",\"helper\":%s,\"queued\":%d,\"speculative\":{\"dspark\":%s,\"suffix\":%s,\"spec\":%d},\"loras\":[",
                  g_paths[1][0] ? "true" : "false", qlen, g_drafter ? "true" : "false", (g_suffix && g_spec > 0) ? "true" : "false", g_spec);
        for (int i = 0; i < g_n_loras; i++) {
            if (i) sb_puts(&b, ",");
            sb_puts(&b, "{\"name\":"); sb_json_str(&b, g_loras[i].name, strlen(g_loras[i].name));
            sb_puts(&b, ",\"info\":"); sb_json_str(&b, g_loras[i].desc, strlen(g_loras[i].desc));
            sb_printf(&b, ",\"default\":%s}", i == g_default_lora ? "true" : "false");
        }
        sb_printf(&b, "],\"cache\":%s}", kv);
        send_json(fd, 200, &b, ka);
        sb_free(&b);
        return 0;
    }
    if (!strcmp(r->path, "/v1/models") || !strcmp(r->path, "/models")) {
        sbuf b = {0};
        long ts = (long)time(NULL);
        sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        sb_json_str(&b, g_name, strlen(g_name));
        sb_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"ink\",\"meta\":{\"n_ctx\":%d}}", ts, g_ctx);
        for (int i = 0; i < g_n_loras; i++) {
            sb_puts(&b, ",{\"id\":");
            sb_json_str(&b, g_loras[i].name, strlen(g_loras[i].name));
            sb_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"ink-lora\",\"meta\":{\"n_ctx\":%d,\"lora\":", ts, g_ctx);
            sb_json_str(&b, g_loras[i].desc, strlen(g_loras[i].desc));
            sb_puts(&b, "}}");
        }
        sb_puts(&b, "]}");
        send_json(fd, 200, &b, ka);
        sb_free(&b);
        return 0;
    }
    static const char *posts[] = {"/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions",
                                  "/tokenize", "/detokenize", "/apply-template", "/v1/suffix/seed", "/suffix/seed"};
    int which = -1;
    for (int i = 0; i < 9; i++) if (!strcmp(r->path, posts[i])) which = i;
    if (which < 0) return send_error(fd, 404, "not_found_error", "unknown endpoint", ka);
    if (strcmp(r->method, "POST")) return send_error(fd, 405, "invalid_request_error", "use POST", ka);
    char err[256];
    jval *req = json_parse(r->body, r->body_len, err, sizeof err);
    if (!req || req->t != J_OBJ) {
        json_free(req);
        return send_error(fd, 400, "invalid_request_error", req ? "request body must be a JSON object" : err, ka);
    }
    switch (which) {
        case 0: case 1: handle_generate(fd, req, 1, ka); break;
        case 2: case 3: handle_generate(fd, req, 0, ka); break;
        case 4: handle_tokenize(fd, req, ka); break;
        case 5: handle_detokenize(fd, req, ka); break;
        case 6: handle_template(fd, req, ka); break;
        case 7: case 8: handle_suffix_seed(fd, req, ka); break;
    }
    int streamed = which <= 3 && json_bool(json_get(req, "stream"), 0);
    json_free(req);
    return streamed ? -1 : 0;   // a stream ends the connection
}

static void *conn_thread(void *arg) {
    // Default-QoS threads run on the efficiency cores and encode Metal work about 3x slower.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    conn c = { (int)(intptr_t)arg, NULL, 0, 0 };
    for (;;) {
        http_req r;
        int rc = read_request(&c, &r);
        if (rc < 0) break;
        if (rc > 0) { send_error(c.fd, rc, "invalid_request_error", status_text(rc), 0); break; }
        if (g_verbose) fprintf(stderr, "%s %s (%zu bytes)\n", r.method, r.path, r.body_len);
        int keep = r.keep_alive;
        int res = route(c.fd, &r);
        free(r.body);
        if (res < 0 || !keep) break;
    }
    close(c.fd);
    free(c.buf);
    return NULL;
}

// ------------------------------------------------------------------ embeddable server lifecycle

struct ink_server {
    int listen_fd;
    int port;
    char host[64];
    pthread_t sched_th;
    pthread_t accept_th;
    int accept_started;
};

static pthread_mutex_t g_srv_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_srv_active = 0;

void ink_server_config_default(ink_server_config *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    cfg->host = "127.0.0.1";
    cfg->port = 8080;
    cfg->ctx = 32768;
    cfg->slots = 4;
    cfg->name = "inkling-2-mini";
    cfg->checkpoints = 4;
    cfg->cache_max_bytes = 20ull << 30;
    cfg->cache_min_tokens = 512;
}

static void *accept_thread(void *arg) {
    struct ink_server *srv = (struct ink_server *)arg;
    int one = 1;
    for (;;) {
        int fd = accept(srv->listen_fd, NULL, NULL);
        if (fd < 0) {
            if (g_stop) break;
            if (errno == EINTR) continue;
            break;
        }
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct timeval tv = { 300, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        pthread_t th;
        if (pthread_create(&th, NULL, conn_thread, (void *)(intptr_t)fd)) { close(fd); continue; }
        pthread_detach(th);
    }
    return NULL;
}

static void remove_contexts(const char *dir) {
    DIR *d = opendir(dir);
    char file[2048];
    for (struct dirent *e; d && (e = readdir(d));)
        if (strstr(e->d_name, ".ink")) {   // contexts and the suffix index
            snprintf(file, sizeof file, "%s/%s", dir, e->d_name); unlink(file); }
    if (d) closedir(d);
    rmdir(dir);
}

// Makes the folder for contexts handed over between two compressions. Its name has the process ID, so that those of killed
// servers can go.
static int make_context_dir(char *out, size_t n) {
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !tmp[0]) tmp = "/tmp";
    DIR *d = opendir(tmp);
    char old[2048];
    for (struct dirent *e; d && (e = readdir(d));) {
        int pid = 0;
        if (sscanf(e->d_name, "ink-contexts-%d-", &pid) != 1 || pid <= 0 || !kill(pid, 0) || errno != ESRCH) continue;
        snprintf(old, sizeof old, "%s/%s", tmp, e->d_name);
        remove_contexts(old);
    }
    if (d) closedir(d);
    snprintf(out, n, "%s/ink-contexts-%d-XXXXXX", tmp, (int)getpid());
    if (mkdtemp(out)) return 0;
    out[0] = 0;
    return -1;
}

static void cleanup_globals(void) {
    if (g_suffix) { ink_suffix_free(g_suffix); g_suffix = NULL; }
    g_suffix_path[0] = '\0';
    if (g_kv) { kvcache_free(g_kv); g_kv = NULL; }
    for (int i = 0; i < g_n_loras; i++) { ink_lora_close(g_loras[i].lora); g_loras[i].lora = NULL; }
    g_n_loras = 0; g_default_lora = -1;
    if (g_drafter) { ink_drafter_close(g_drafter); g_drafter = NULL; }
    if (g_model) { ink_model_close(g_model); g_model = NULL; }
    if (g_context_dir[0]) { remove_contexts(g_context_dir); g_context_dir[0] = 0; }
    g_paths[0][0] = g_paths[1][0] = 0;
    g_rep = 0;
    if (g_vidx) { ink_vocab_idx_free(g_vidx); g_vidx = NULL; }
    if (g_tok) { ink_tokenizer_free(g_tok); g_tok = NULL; }
    free(g_work); g_work = NULL;
    free(g_counts); g_counts = NULL;
    g_q_head = g_q_tail = NULL; g_q_len = 0;
}

// The engine identifies a saved prompt by the GGUF's layout alone, so new weights in the same layout, or a repacked
// .inkx sidecar, would silently reuse state computed with the old ones.
static uint64_t weights_tag(const char *path, int dense_bits) {
    char sidecar[4096];
    const char *sc = getenv("INK_SIDECAR"), *dense = getenv("INK_DENSE");
    if (sc && sc[0]) snprintf(sidecar, sizeof sidecar, "%s", sc);
    else snprintf(sidecar, sizeof sidecar, "%s.inkx", path);
    const char *files[2] = { path, getenv("INK_NO_SIDECAR") || dense_bits < 0 ? NULL : sidecar };
    char id[256];
    int n = snprintf(id, sizeof id, "%d/%.32s", dense_bits, dense ? dense : "");
    for (int i = 0; i < 2; i++) {
        struct stat st;
        if (files[i] && !stat(files[i], &st))
            n += snprintf(id + n, sizeof id - (size_t)n, "/%lld.%lld.%ld", (long long)st.st_size,
                          (long long)st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec);
        else n += snprintf(id + n, sizeof id - (size_t)n, "/-");
    }
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) { h ^= (uint8_t)id[i]; h *= 1099511628211ull; }
    return h;
}

ink_server *ink_server_start(const ink_server_config *cfg, char *err, size_t errlen) {
    if (!cfg || !cfg->model_path) {
        if (err && errlen) snprintf(err, errlen, "model_path is required");
        return NULL;
    }
    pthread_mutex_lock(&g_srv_mu);
    if (g_srv_active) {
        pthread_mutex_unlock(&g_srv_mu);
        if (err && errlen) snprintf(err, errlen, "an ink_server instance is already running in this process");
        return NULL;
    }
    g_srv_active = 1;
    pthread_mutex_unlock(&g_srv_mu);

    g_stop = 0;
    const char *path = cfg->model_path;
    const char *host = (cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1";
    int port = cfg->port >= 0 ? cfg->port : 0;
    g_ctx = cfg->ctx > 0 ? cfg->ctx : 32768;
    g_slots = cfg->slots < 1 ? 1 : (cfg->slots > 16 ? 16 : cfg->slots);
    snprintf(g_name_buf, sizeof g_name_buf, "%s", (cfg->name && cfg->name[0]) ? cfg->name : "inkling-2-mini");
    g_name = g_name_buf;
    if (cfg->reasoning_effort && cfg->reasoning_effort[0]) {
        snprintf(g_effort_buf, sizeof g_effort_buf, "%s", cfg->reasoning_effort);
        g_effort = g_effort_buf;
    } else {
        g_effort_buf[0] = '\0';
        g_effort = NULL;
    }
    g_verbose = cfg->verbose;
    g_suppress_request_log = cfg->suppress_request_log;
    if (cfg->kv_sparse_k > 0) {
        char kbuf[32]; snprintf(kbuf, sizeof kbuf, "%d", cfg->kv_sparse_k);
        setenv("INK_KV_SPARSE", kbuf, 1);
    }

    int spec = cfg->spec;
    if ((cfg->suffix || cfg->n_seed_dirs > 0 || cfg->suffix_file) && !cfg->dspark_path && spec == 0) spec = 12;
    if (spec < 0) spec = 0;
    if (spec > 15) spec = 15;
    g_spec = spec;
    g_dflash2 = 0;

    kvcache_opts kvo = {
        g_slots, g_ctx, cfg->checkpoints >= 0 ? cfg->checkpoints : 4,
        cfg->cache_dir, cfg->cache_max_bytes ? cfg->cache_max_bytes : (20ull << 30),
        0,   // weights_tag: set once the sidecar exists
        cfg->cache_min_tokens > 0 ? cfg->cache_min_tokens : 512, NULL
    };

    char lerr[512] = "", efftxt[48];
    char *eb = (err && errlen) ? err : lerr;
    size_t el = (err && errlen) ? errlen : sizeof lerr;

    if (g_effort && effort_text(NULL, g_effort, efftxt, sizeof efftxt, eb, el)) goto fail;
    if (cfg->helper_path) {
        if (cfg->dspark_path || cfg->n_lora_specs > 0) { snprintf(eb, el, "a helper model can't be combined with a drafter or LoRA"); goto fail; }
        if (access(cfg->helper_path, R_OK)) { snprintf(eb, el, "cannot read %s", cfg->helper_path); goto fail; }
        snprintf(g_paths[0], sizeof g_paths[0], "%s", path);
        snprintf(g_paths[1], sizeof g_paths[1], "%s", cfg->helper_path);
        if (!kvo.dir) {
            if (make_context_dir(g_context_dir, sizeof g_context_dir)) { snprintf(eb, el, "cannot make a temporary folder"); goto fail; }
            kvo.dir = g_context_dir;
            kvo.max_disk_bytes = 4ull << 30;
        }
    }
    signal(SIGPIPE, SIG_IGN);

    double t0 = now_s();
    g_tok = ink_tokenizer_open(path, eb, el);
    if (!g_tok) goto fail;
    g_vidx = ink_vocab_idx_new(g_tok);
    g_vocab = ink_tokenizer_n_vocab(g_tok);
    struct { int32_t *id; const char *s; } specials[] = {
        {&T_USER, "<|message_user|>"}, {&T_MODEL, "<|message_model|>"}, {&T_SYSTEM, "<|message_system|>"},
        {&T_TOOL, "<|message_tool|>"}, {&T_TEXT, "<|content_text|>"}, {&T_THINK, "<|content_thinking|>"},
        {&T_END, "<|end_message|>"}, {&T_EOS, "<|content_model_end_sampling|>"}, {&T_EOT, "<|endoftext|>"},
        {&T_XML, "<|content_xml|>"}, {&T_TOOLJSON, "<|content_invoke_tool_json|>"}};
    for (size_t i = 0; i < sizeof specials / sizeof specials[0]; i++) {
        if ((*specials[i].id = ink_token_lookup(g_tok, specials[i].s)) < 0) {
            snprintf(eb, el, "tokenizer has no %s", specials[i].s);
            goto fail;
        }
    }

    ink_model_opts mopts = { cfg->dense_bits, cfg->auto_pack, NULL, 0 };
    if (cfg->dspark_path) {
        char sidecar[4096];
        struct stat st;
        snprintf(sidecar, sizeof sidecar, "%s.inkx", cfg->dspark_path);
        if (!stat(cfg->dspark_path, &st)) mopts.reserve_mb += (int)(st.st_size >> 20);
        if (!stat(sidecar, &st)) mopts.reserve_mb += (int)(st.st_size >> 20);
    }
    g_model = ink_model_open_ex(path, &mopts, eb, el);
    if (!g_model) goto fail;
    kvo.weights_tag = weights_tag(path, cfg->dense_bits);
    spec_cal_init(g_model);
    ink_model_prepare_server(g_model, cfg->dspark_path != NULL);
    if (cfg->helper_path) ink_context_share(g_model);
    if (cfg->dspark_path) {
        g_drafter = ink_drafter_open(g_model, cfg->dspark_path, eb, el);
        if (!g_drafter) goto fail;
        kvo.drafter = g_drafter;
        g_dflash2 = !strcmp(ink_drafter_kind(g_drafter), "dflash2");
        if (g_spec == 0) g_spec = 7;
        else if (g_spec > 7) g_spec = 7;
    }
    for (int i = 0; i < cfg->n_lora_specs && g_n_loras < 16; i++) {
        const char *arg = cfg->lora_specs[i];
        if (!arg || !arg[0]) continue;
        const char *eq = strchr(arg, '=');
        const char *lpath = eq ? eq + 1 : arg;
        char lname[64];
        if (eq) {
            size_t nl = (size_t)(eq - arg);
            if (nl >= sizeof lname) nl = sizeof lname - 1;
            memcpy(lname, arg, nl); lname[nl] = '\0';
        } else {
            const char *sl = strrchr(lpath, '/');
            const char *bn = sl ? sl + 1 : lpath;
            snprintf(lname, sizeof lname, "%s", bn);
            char *dot = strrchr(lname, '.');
            if (dot && !strcmp(dot, ".gguf")) *dot = '\0';
        }
        ink_lora *lo = ink_lora_open(g_model, lpath, eb, el);
        if (!lo) goto fail;
        lora_entry *ent = &g_loras[g_n_loras];
        snprintf(ent->name, sizeof ent->name, "%s", lname);
        ink_lora_describe(lo, ent->desc, sizeof ent->desc);
        ent->lora = lo;
        ent->id = (uint64_t)(g_n_loras + 1);
        if (!eq && g_default_lora < 0) g_default_lora = g_n_loras;
        fprintf(stderr, "ink-server: loaded lora '%s' (%s)%s\n", ent->name, ent->desc,
                g_n_loras == g_default_lora ? " [default]" : "");
        g_n_loras++;
    }
    if (cfg->helper_path) {
        static char dir[2048];   // the options outlive the caller's strings
        snprintf(dir, sizeof dir, "%s", kvo.dir);
        g_kvo = kvo; g_kvo.dir = dir; g_mopts = mopts;
    }
    g_kv = kvcache_new(g_model, &kvo, eb, el);
    if (!g_kv) goto fail;
    int suffix_loaded = 0;
    if ((g_spec > 0 || cfg->n_seed_dirs > 0 || cfg->suffix_file) && !getenv("INK_NO_SUFFIX")) {
        g_suffix = ink_suffix_new(262144);
        if (cfg->suffix_file) {
            snprintf(g_suffix_path, sizeof g_suffix_path, "%s", cfg->suffix_file);
            int nl = ink_suffix_load(g_suffix, g_suffix_path);
            if (nl > 0) suffix_loaded += nl;
        } else if (kvo.dir && kvo.dir[0]) {
            snprintf(g_suffix_path, sizeof g_suffix_path, "%s/suffix.inks", kvo.dir);
            int nl = ink_suffix_load(g_suffix, g_suffix_path);
            if (nl > 0) suffix_loaded += nl;
        }
        for (int i = 0; i < cfg->n_seed_dirs; i++) {
            ink_suffix_stats sst = {0};
            if (ink_suffix_seed_dir(g_suffix, g_tok, cfg->seed_dirs[i], 2000, 512 * 1024, &sst) >= 0) {
                suffix_loaded = sst.total_tokens;
                fprintf(stderr, "ink-server: seeded suffix from %s (%d files, %d tokens)\n",
                        cfg->seed_dirs[i], sst.files_indexed, sst.tokens_added);
            }
        }
    }
    g_work = malloc((size_t)g_vocab * sizeof *g_work);
    g_counts = calloc((size_t)g_vocab, sizeof *g_counts);
    refresh_health_kv();

    int ls = socket(AF_INET, SOCK_STREAM, 0);
    if (ls < 0) { snprintf(eb, el, "socket failed: %s", strerror(errno)); goto fail; }
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        close(ls); snprintf(eb, el, "bad host %s (IPv4 address)", host); goto fail;
    }
    if (bind(ls, (struct sockaddr *)&addr, sizeof addr) || listen(ls, 64)) {
        close(ls); snprintf(eb, el, "cannot listen on %s:%d: %s", host, port, strerror(errno)); goto fail;
    }
    socklen_t alen = sizeof addr;
    if (getsockname(ls, (struct sockaddr *)&addr, &alen) == 0)
        port = ntohs(addr.sin_port);

    ink_server *srv = calloc(1, sizeof *srv);
    srv->listen_fd = ls;
    srv->port = port;
    snprintf(srv->host, sizeof srv->host, "%s", host);
    if (pthread_create(&srv->sched_th, NULL, sched_thread, NULL)) {
        close(ls); free(srv); snprintf(eb, el, "cannot start scheduler thread"); goto fail;
    }
    if (pthread_create(&srv->accept_th, NULL, accept_thread, srv)) {
        g_stop = 1;
        pthread_mutex_lock(&g_sched_mu); pthread_cond_signal(&g_sched_cv); pthread_mutex_unlock(&g_sched_mu);
        pthread_join(srv->sched_th, NULL);
        close(ls); free(srv); snprintf(eb, el, "cannot start accept thread"); goto fail;
    }
    srv->accept_started = 1;

    char specd[128] = "";
    const char *dk = g_drafter ? ink_drafter_kind(g_drafter) : "";
    if (g_drafter && g_suffix) snprintf(specd, sizeof specd, ", suffix+%s spec=%d", dk, g_spec);
    else if (g_drafter) snprintf(specd, sizeof specd, ", %s spec=%d", dk, g_spec);
    else if (g_spec > 0 && g_suffix) snprintf(specd, sizeof specd, ", suffix spec=%d", g_spec);
    else if (g_spec > 0) snprintf(specd, sizeof specd, ", lookup spec=%d", g_spec);
    if (suffix_loaded > 0) {
        size_t sl = strlen(specd);
        snprintf(specd + sl, sizeof specd - sl, " (restored %d suffix tok)", suffix_loaded);
    }
    fprintf(stderr, "ink-server: loaded %s in %.2fs (context %d, slots %d%s, cache %s%s%s)\n", path, now_s() - t0, g_ctx,
            g_slots, specd, g_health_kv, kvo.dir ? " in " : "", kvo.dir ? kvo.dir : "");
    fprintf(stderr, "ink-server: listening on http://%s:%d (model \"%s\")\n", srv->host, srv->port, g_name);
    return srv;

fail:
    cleanup_globals();
    pthread_mutex_lock(&g_srv_mu);
    g_srv_active = 0;
    pthread_mutex_unlock(&g_srv_mu);
    return NULL;
}

int ink_server_port(const ink_server *srv) { return srv ? srv->port : 0; }
const char *ink_server_host(const ink_server *srv) { return srv ? srv->host : ""; }

int ink_server_seed_dir(ink_server *srv, const char *path, ink_suffix_stats *stats) {
    if (!srv || !path || !g_tok) return -1;
    pthread_mutex_lock(&g_suffix_mu);
    if (!g_suffix) g_suffix = ink_suffix_new(262144);
    if (g_spec == 0) g_spec = 12;
    int rc = ink_suffix_seed_dir(g_suffix, g_tok, path, 2000, 512 * 1024, stats);
    if (rc > 0 && g_suffix_path[0]) ink_suffix_save(g_suffix, g_suffix_path);
    pthread_mutex_unlock(&g_suffix_mu);
    return rc;
}

int ink_server_seed_text(ink_server *srv, const char *text, size_t len) {
    if (!srv || !text || !len || !g_tok) return 0;
    pthread_mutex_lock(&g_suffix_mu);
    if (!g_suffix) g_suffix = ink_suffix_new(262144);
    if (g_spec == 0) g_spec = 12;
    int rc = ink_suffix_seed_text(g_suffix, g_tok, text, len);
    pthread_mutex_unlock(&g_suffix_mu);
    return rc;
}

void ink_server_suffix_stats(ink_server *srv, ink_suffix_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!srv) return;
    pthread_mutex_lock(&g_suffix_mu);
    if (g_suffix) ink_suffix_get_stats(g_suffix, out);
    pthread_mutex_unlock(&g_suffix_mu);
}

void ink_server_stop(ink_server *srv) {
    if (!srv) return;
    g_stop = 1;
    if (srv->listen_fd >= 0) {
        shutdown(srv->listen_fd, SHUT_RDWR);
        close(srv->listen_fd);
        srv->listen_fd = -1;
    }
    if (srv->accept_started) pthread_join(srv->accept_th, NULL);
    pthread_mutex_lock(&g_sched_mu);
    pthread_cond_signal(&g_sched_cv);
    pthread_mutex_unlock(&g_sched_mu);
    pthread_join(srv->sched_th, NULL);
    cleanup_globals();
    free(srv);
    pthread_mutex_lock(&g_srv_mu);
    g_srv_active = 0;
    pthread_mutex_unlock(&g_srv_mu);
}

// ------------------------------------------------------------------ CLI main

static int usage(void) {
    fprintf(stderr, "usage: ink-server [MODEL.gguf] [--setup 8gb|16gb|32gb] [--host 127.0.0.1] [--port 8080] [--ctx 32768] [--slots 4] [--name NAME]\n"
                    "                  [--dspark|--dflash DRAFTER.gguf] [--suffix] [--seed-dir DIR] [--suffix-file FILE] [--spec K]\n"
                    "                  [--dense q8|q6|q4|q3|t3|s2|off] [--auto-pack] [--helper LARGER.gguf] [--lora [NAME=]LORA.gguf ...] [--kv-sparse K]\n"
                    "                  [--reasoning-effort none|minimal|low|medium|high|xhigh|0.0-0.99]\n"
                    "                  [--checkpoints 4] [--cache-dir DIR] [--cache-max-gb 20] [--cache-min-tokens 512] [-v]\n"
                    "Without MODEL.gguf, the model and its settings fit this Mac's chip and memory. --setup tries another size.\n");
    return 2;
}

// What a bare ink-server runs, by memory. Tested on an 8 GB MacBook Neo, a 32 GB Mac mini and an M5 Max.
typedef struct { const char *name, *model, *target; int min_gb, ram_mb, ctx, slots; } setup;
static const setup k_setups[] = {
    {"8gb", "Inkling-2-Mini-Full-X100-k4.gguf", NULL, 0, 2560, 16384, 1},   // 1-bit experts, streamed from the SSD
    {"16gb", "Inkling-2-Mini-AD-IQ2_M.gguf", "iq2_m", 16, 0, 32768, 4},
    {"32gb", "Inkling-2-Mini-AD-Q4_K.gguf", "q4_k", 32, 0, 32768, 4},
};
static const setup *setup_for_memory(uint64_t bytes) {
    const setup *s = k_setups;
    for (size_t i = 0; i < sizeof k_setups / sizeof *k_setups; i++) if (bytes >> 30 >= (uint64_t)k_setups[i].min_gb) s = &k_setups[i];
    return s;
}
static const setup *setup_named(const char *name) {
    for (size_t i = 0; i < sizeof k_setups / sizeof *k_setups; i++) if (!strcmp(k_setups[i].name, name)) return &k_setups[i];
    return NULL;
}
// Experts of 1 to 2 bits live in the .inkx beside the GGUF. Without it the GGUF would run as another model.
static int is_mixed_model(const char *path) { return strstr(path, "-Full-U26-") != NULL; }   // a size per expert, packed with 2-bit, 4-bit or both kinds of dense weights
static int is_small_model(const char *path) { return strstr(path, "-Full-X100-") || strstr(path, "-Full-X125-") || is_mixed_model(path); }
static int setup_installed(const char *path, const setup *s) {
    char side[4200];
    snprintf(side, sizeof side, "%s.inkx", path);
    const char *other = getenv("INK_SIDECAR");
    const char *missing = access(path, R_OK) ? path : is_small_model(path) && access(other && *other ? other : side, R_OK) ? side : NULL;
    if (!missing) return 1;
    fprintf(stderr, "ink-server: %s is not installed.\n", missing);
    if (is_small_model(path))
        fprintf(stderr, "  It can't be downloaded. Copy the .gguf and its .inkx from the Mac that built them, or build them\n"
                        "  on a Mac with 128 GB: docs/NEO_FULL_MODEL.md, \"1 and 1.25-bit experts in the engine\".\n");
    else fprintf(stderr, "  Install it with: tools/download-models.sh %s\n", s->target);
    fprintf(stderr, "  Or name another model: ink-server MODEL.gguf, or set INK_MODELS_DIR if it is elsewhere.\n");
    return 0;
}

int ink_server_cli_main(int argc, char **argv) {
    ink_server_config cfg;
    ink_server_config_default(&cfg);
    const int implicit = argc < 2 || argv[1][0] == '-';
    char chip[128] = "", path[4096];
    uint64_t memory = 0;
    size_t len = sizeof chip - 1, mem_len = sizeof memory;
    sysctlbyname("machdep.cpu.brand_string", chip, &len, NULL, 0);
    sysctlbyname("hw.memsize", &memory, &mem_len, NULL, 0);
    const setup *own = setup_for_memory(memory), *use = own;
    for (int i = implicit ? 1 : 2; i < argc; i++)
        if (!strcmp(argv[i], "--setup")) {
            use = i + 1 < argc ? setup_named(argv[i + 1]) : NULL;
            if (!use) return usage();
        }
    if (implicit) {
        const char *dir = getenv("INK_MODELS_DIR");
        snprintf(path, sizeof path, "%s/%s", dir && *dir ? dir : "models", use->model);
        cfg.model_path = path;
        fprintf(stderr, "ink-server: %s, %.0f GB: %s setup, %s\n", chip, (double)memory / (1ull << 30), use->name, path);
    } else cfg.model_path = argv[1];
    if (implicit || is_small_model(cfg.model_path)) {
        if (!setup_installed(cfg.model_path, use)) return 1;
        if (is_small_model(cfg.model_path) && !getenv("INK_DENSE")) cfg.dense_bits = is_mixed_model(cfg.model_path) ? 0 : INK_DENSE_S2;   // 0: whatever its .inkx was packed with
    }
    if (implicit || (use->ram_mb && is_small_model(cfg.model_path))) {
        // Drafting from earlier text gains nothing on the A18, and the 8 GB setup is for trying what the Neo does.
        cfg.ctx = use->ctx; cfg.slots = use->slots; cfg.suffix = !use->ram_mb || (own == use && strncmp(chip, "Apple A", 7) != 0);
        if (use->ram_mb && !getenv("INK_CACHE_MB")) {
            char mb[16];
            snprintf(mb, sizeof mb, "%d", use->ram_mb);
            setenv("INK_RAM_MB", mb, 0);
        }
        if (use->ram_mb && own != use) {   // prompts on the Neural Engine, which only the A18 Pro uses by itself
            setenv("INK_ANE_STATIC", "dense", 0); setenv("INK_ANE_MOE", "36", 0); setenv("INK_ANE_MIN_L", "320", 0);
        }
    }
    const char *lora_args[16]; int n_lora_args = 0;
    const char *seed_dirs[16]; int n_seed_dirs = 0;
    for (int i = implicit ? 1 : 2; i < argc; i++) {
        if (!strcmp(argv[i], "--host") && i + 1 < argc) cfg.host = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) cfg.port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) cfg.ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--slots") && i + 1 < argc) cfg.slots = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--name") && i + 1 < argc) cfg.name = argv[++i];
        else if (!strcmp(argv[i], "--helper") && i + 1 < argc) cfg.helper_path = argv[++i];
        else if ((!strcmp(argv[i], "--dspark") || !strcmp(argv[i], "--dflash") || !strcmp(argv[i], "--drafter")) && i + 1 < argc) cfg.dspark_path = argv[++i];
        else if (!strcmp(argv[i], "--lora") && i + 1 < argc && n_lora_args < 16) lora_args[n_lora_args++] = argv[++i];
        else if (!strcmp(argv[i], "--seed-dir") && i + 1 < argc && n_seed_dirs < 16) {
            seed_dirs[n_seed_dirs++] = argv[++i];
            cfg.suffix = 1;
        }
        else if (!strcmp(argv[i], "--suffix-file") && i + 1 < argc) {
            cfg.suffix_file = argv[++i];
            cfg.suffix = 1;
        }
        else if (!strcmp(argv[i], "--spec") && i + 1 < argc) cfg.spec = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--suffix")) cfg.suffix = 1;
        else if (!strcmp(argv[i], "--setup") && i + 1 < argc) i++;   // read above
        else if (!strcmp(argv[i], "--dense") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "q8") || !strcmp(v, "8")) cfg.dense_bits = 8;
            else if (!strcmp(v, "q6") || !strcmp(v, "6")) cfg.dense_bits = 6;
            else if (!strcmp(v, "q4") || !strcmp(v, "4")) cfg.dense_bits = 4;
            else if (!strcmp(v, "q3") || !strcmp(v, "3")) cfg.dense_bits = 3;
            else if (!strcmp(v, "t3")) cfg.dense_bits = INK_DENSE_T3;
            else if (!strcmp(v, "s2")) cfg.dense_bits = INK_DENSE_S2;
            else if (!strcmp(v, "off") || !strcmp(v, "none") || !strcmp(v, "raw")) cfg.dense_bits = -1;
            else return usage();
        }
        else if (!strcmp(argv[i], "--auto-pack")) cfg.auto_pack = 1;
        else if (!strcmp(argv[i], "--kv-sparse") && i + 1 < argc) cfg.kv_sparse_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reasoning-effort") && i + 1 < argc) cfg.reasoning_effort = argv[++i];
        else if (!strcmp(argv[i], "--checkpoints") && i + 1 < argc) cfg.checkpoints = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cache-dir") && i + 1 < argc) cfg.cache_dir = argv[++i];
        else if (!strcmp(argv[i], "--cache-max-gb") && i + 1 < argc) cfg.cache_max_bytes = (uint64_t)(atof(argv[++i]) * (1ull << 30));
        else if (!strcmp(argv[i], "--cache-min-tokens") && i + 1 < argc) cfg.cache_min_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-v")) cfg.verbose = 1;
        else return usage();
    }
    cfg.lora_specs = lora_args; cfg.n_lora_specs = n_lora_args;
    cfg.seed_dirs = seed_dirs; cfg.n_seed_dirs = n_seed_dirs;
    char err[512] = "";
    ink_server *srv = ink_server_start(&cfg, err, sizeof err);
    if (!srv) { fprintf(stderr, "ink-server: %s\n", err); return 1; }
    pthread_join(srv->accept_th, NULL);
    ink_server_stop(srv);
    return 0;
}
