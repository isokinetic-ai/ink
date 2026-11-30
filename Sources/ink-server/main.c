// ink-server: an OpenAI-compatible HTTP server for Inkling 2 Mini on ink.
//   ink-server MODEL.gguf [--host 127.0.0.1] [--port 8080] [--ctx 32768]
//                         [--reasoning-effort high] [--name inkling-2-mini]
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions,
//            POST /tokenize, POST /detokenize, POST /apply-template.
// One model and one session: requests are served one at a time, in arrival order.
#include <arpa/inet.h>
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
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "ink.h"
#include "ink_tokenizer.h"
#include "json.h"
#include "kvcache.h"

// ------------------------------------------------------------------ globals

static ink_model *g_model;
static ink_drafter *g_drafter;
static ink_session *g_sess;
static ink_tokenizer *g_tok;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_ctx = 32768, g_vocab, g_spec = 0;
static const char *g_name = "inkling-2-mini", *g_effort = NULL;
static int g_verbose;

static kvcache *g_kv;
static float *g_work;      // sampling scratch, g_vocab floats
static int32_t *g_counts;  // per-token counts of generated tokens, for penalties

typedef struct {
    int have_dec_ms;
    double dec_ms_ema;
    float extra[9];
} spec_cal_t;
static spec_cal_t g_cal = { 0, 0.0, {0, 0.12f, 0.35f, 0.60f, 0.85f, 1.15f, 1.45f, 1.75f, 2.05f} };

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
        if (is_asst) pt_special(p, T_EOS);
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

typedef struct {
    float temperature, top_p, min_p, presence, frequency;
    int top_k;
    uint64_t rng;
    const jval *logit_bias;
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
static int sample_or_accept(const float *logits, samp_t *sp, const int32_t *gen, int n_gen,
                            int32_t draft_tok, int *accepted) {
    if (accepted) *accepted = 0;
    float *w = g_work;
    memcpy(w, logits, (size_t)g_vocab * sizeof *w);
    if (sp->logit_bias && sp->logit_bias->t == J_OBJ)
        for (size_t i = 0; i < sp->logit_bias->n; i++) {
            long id = strtol(sp->logit_bias->keys[i], NULL, 10);
            if (id >= 0 && id < g_vocab) w[id] += (float)json_num(sp->logit_bias->items[i], 0);
        }
    if (sp->presence != 0 || sp->frequency != 0)
        for (int i = 0; i < n_gen; i++) {
            int32_t t = gen[i];
            if (g_counts[t] < 0) continue;   // already applied
            w[t] -= sp->presence + sp->frequency * (float)g_counts[t];
            g_counts[t] = -g_counts[t];
        }
    if (sp->presence != 0 || sp->frequency != 0)
        for (int i = 0; i < n_gen; i++) if (g_counts[gen[i]] < 0) g_counts[gen[i]] = -g_counts[gen[i]];
    int best = 0;
    for (int i = 1; i < g_vocab; i++) if (w[i] > w[best]) best = i;
    if (sp->temperature <= 0 || sp->top_k == 1) {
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

// ------------------------------------------------------------------ generation

typedef struct {
    int prompt, cached, completion;
    int passes, drafted, accepted;
    double prefill_s, decode_s;
    kvcache_stats kv;
} gen_stats;

static int generate(gen_ctx *g, const int32_t *prompt, int n_prompt, int split, int max_new, samp_t *sp, gen_stats *st,
                    char *err, size_t errlen) {
    st->prompt = n_prompt;
    if (kvcache_feed(g_kv, prompt, n_prompt, split, &st->kv, err, errlen)) return -1;
    st->cached = st->kv.reused;
    st->prefill_s = st->kv.prefill_s;
    int32_t *gen = malloc((size_t)(max_new > 0 ? max_new : 1) * sizeof *gen);
    int n_gen = 0, rc = 0;
    double t0 = now_s();
    g->finish = "length";

    const int spec_k = g_spec > 0 ? (g_drafter ? (g_spec < 7 ? g_spec : 7) : (g_spec < 15 ? g_spec : 15)) : 0;
    if (spec_k == 0) {
        while (n_gen < max_new) {
            int32_t t = sample_or_accept(ink_logits(g_sess), sp, gen, n_gen, -1, NULL);
            g_counts[t]++;
            gen[n_gen++] = t;
            if (on_token(g, t)) break;
            if (n_gen >= max_new || ink_session_pos(g_sess) + 1 > g_ctx) { g->finish = "length"; break; }
            if (ink_decode(g_sess, t, err, errlen)) { ink_session_reset(g_sess); rc = -1; break; }
            st->passes++;
        }
    } else {
        int hist_cap = n_prompt + (max_new > 0 ? max_new : 1);
        int32_t *hist = malloc((size_t)hist_cap * sizeof *hist);
        memcpy(hist, prompt, (size_t)n_prompt * sizeof *hist);
        int n_hist = n_prompt;
        int k_now = g_drafter ? spec_k : (spec_k < 4 ? spec_k : 4);
        int misses = 0, cooldown = 0, backoff = 0;
        int32_t next = max_new > 0 ? sample_or_accept(ink_logits(g_sess), sp, gen, n_gen, -1, NULL) : 0;
        while (n_gen < max_new) {
            g_counts[next]++;
            gen[n_gen++] = next;
            hist[n_hist++] = next;
            if (on_token(g, next)) break;
            int pos = ink_session_pos(g_sess);
            if (n_gen >= max_new || pos + 1 > g_ctx) { g->finish = "length"; break; }

            int32_t batch[16];
            batch[0] = next;
            int nd = 0, from_lookup = 0;
            int rem_new = max_new - n_gen;
            int rem_ctx = g_ctx - (pos + 1);
            int max_draft = rem_new < rem_ctx ? rem_new : rem_ctx;
            if (max_draft > spec_k) max_draft = spec_k;

            if (cooldown == 0 && max_draft > 0) {
                int want = k_now < max_draft ? k_now : max_draft;
                if (g_drafter) {
                    int lk = lookup_draft(hist, n_hist, max_draft, batch + 1, 3);
                    if (lk >= 2) {
                        nd = lk;
                        from_lookup = 1;
                    } else if (pos + 8 <= g_ctx) {
                        if (backoff > 0 && want > 3) want = 3;
                        float conf[8];
                        nd = ink_draft(g_sess, next, want, batch + 1, conf, NULL, err, errlen);
                        if (nd < 0) { ink_session_reset(g_sess); rc = -1; break; }
                        float cum = 1.f, gain = 0.f, best_rate = 1.0f;
                        int keep = 0;
                        float tpow = sp->temperature > 1.0f ? sp->temperature : 1.0f;
                        for (int j = 0; j < nd; j++) {
                            float pj = tpow > 1.0f ? powf(conf[j], tpow) : conf[j];
                            cum *= pj;
                            gain += cum;
                            float rate = (1.0f + gain) / (1.0f + g_cal.extra[1 + j + 1]);
                            if (rate > best_rate) { best_rate = rate; keep = j + 1; }
                        }
                        nd = keep;
                        if (nd == 0) { cooldown = 1 << (backoff < 4 ? backoff : 4); backoff++; }
                        else backoff = 0;
                    }
                } else {
                    nd = lookup_draft(hist, n_hist, want, batch + 1, 2);
                    from_lookup = nd > 0;
                }
            }
            if (cooldown > 0) cooldown--;

            if (nd == 0) {
                double dt0 = now_s();
                if (ink_decode(g_sess, next, err, errlen)) { ink_session_reset(g_sess); rc = -1; break; }
                double dt_ms = (now_s() - dt0) * 1e3;
                g_cal.dec_ms_ema = g_cal.have_dec_ms ? (0.7 * g_cal.dec_ms_ema + 0.3 * dt_ms) : dt_ms;
                g_cal.have_dec_ms = 1;
                st->passes++;
                next = sample_or_accept(ink_logits(g_sess), sp, gen, n_gen, -1, NULL);
                continue;
            }

            double ft0 = now_s();
            if (ink_forward(g_sess, batch, 1 + nd, err, errlen)) { ink_session_reset(g_sess); rc = -1; break; }
            double ft_ms = (now_s() - ft0) * 1e3;
            if (1 + nd <= 8 && g_cal.have_dec_ms && g_cal.dec_ms_ema > 0.1) {
                double obs = ft_ms / g_cal.dec_ms_ema - 1.0;
                if (obs < 0.05) obs = 0.05;
                if (obs > 4.0) obs = 4.0;
                g_cal.extra[1 + nd] = 0.75f * g_cal.extra[1 + nd] + 0.25f * (float)obs;
            }
            st->passes++;
            st->drafted += nd;

            const float *bl = ink_batch_logits(g_sess);
            int acc = 0, stopped = 0;
            int32_t pred = 0;
            for (int j = 0; j < nd; j++) {
                int ok = 0;
                pred = sample_or_accept(bl + (size_t)j * INK_VOCAB, sp, gen, n_gen, batch[1 + j], &ok);
                if (!ok) break;
                acc++;
                g_counts[pred]++;
                gen[n_gen++] = pred;
                hist[n_hist++] = pred;
                if (on_token(g, pred)) { stopped = 1; break; }
                if (n_gen >= max_new) { g->finish = "length"; stopped = 1; break; }
            }
            if (!stopped && acc == nd) {
                pred = sample_or_accept(bl + (size_t)nd * INK_VOCAB, sp, gen, n_gen, -1, NULL);
            }
            st->accepted += acc;
            if (ink_rollback(g_sess, 1 + acc, err, errlen)) { ink_session_reset(g_sess); rc = -1; break; }
            if (stopped) break;

            if (g_drafter && !from_lookup) {
                k_now = (acc == nd) ? spec_k : (acc + 2 > 3 ? acc + 2 : 3);
            } else if (!g_drafter) {
                if (acc == nd) { k_now = k_now * 2 < spec_k ? k_now * 2 : spec_k; misses = 0; }
                else {
                    k_now = acc + 1 > 2 ? acc + 1 : 2;
                    if (acc == 0 && ++misses >= 2) cooldown = 8 << ((misses - 2) < 3 ? (misses - 2) : 3);
                    if (acc > 0) misses = 0;
                }
            }
            next = pred;
        }
        free(hist);
    }
    for (int i = 0; i < n_gen; i++) g_counts[gen[i]] = 0;
    free(gen);
    st->completion = n_gen;
    st->decode_s = now_s() - t0;
    return rc;
}

// ------------------------------------------------------------------ handlers

static void stats_json(sbuf *b, const gen_stats *st) {
    sb_printf(b, "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                 "\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
              st->prompt, st->completion, st->prompt + st->completion, st->cached);
}

static int parse_sampling(const jval *req, samp_t *sp, char *err, size_t errlen) {
    memset(sp, 0, sizeof *sp);
    sp->temperature = (float)json_num(json_get(req, "temperature"), 1.0);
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
    const jval *mt = json_get(req, "max_completion_tokens");
    if (!mt || mt->t != J_NUM) mt = json_get(req, "max_tokens");
    int max_new = g_ctx - p.n;
    if (mt && mt->t == J_NUM && mt->num >= 1 && mt->num < max_new) max_new = (int)mt->num;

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

    gen_stats st = {0};
    pthread_mutex_lock(&g_lock);
    int rc = g.client_gone ? 0 : generate(&g, p.toks, p.n, chat ? p.last_msg : -1, max_new, &sp, &st, err, sizeof err);
    pthread_mutex_unlock(&g_lock);
    if (g.state == ST_TOOL && rc == 0) finish_tool(&g);   // tool call cut off by max_tokens
    if (g.n_tools && !strcmp(g.finish ? g.finish : "", "stop")) g.finish = "tool_calls";
    char saved[64] = "", spec[80] = "";
    if (st.kv.saved) snprintf(saved, sizeof saved, ", %d saved to disk in %.0f ms", st.kv.saved, st.kv.save_s * 1e3);
    if (st.drafted > 0 && st.passes > 0)
        snprintf(spec, sizeof spec, ", spec %d/%d acc, %.2f tok/pass", st.accepted, st.drafted, (double)st.completion / st.passes);
    fprintf(stderr, "%s: prompt %d tokens (%d from %s cache in %.0f ms%s), prefill %.2fs (%.0f tok/s), %d generated in %.2fs (%.1f tok/s%s), %s%s\n",
            g.id, st.prompt, st.cached, st.kv.source ? st.kv.source : "no", st.kv.restore_s * 1e3,
            saved, st.prefill_s, st.prefill_s > 0 ? (st.prompt - st.cached) / st.prefill_s : 0,
            st.completion, st.decode_s, st.decode_s > 0 ? st.completion / st.decode_s : 0, spec, g.finish ? g.finish : "?",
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

static int route(int fd, http_req *r) {
    int ka = r->keep_alive;
    char *q = strchr(r->path, '?');
    if (q) *q = 0;
    if (!strcmp(r->method, "OPTIONS")) return send_response(fd, 204, "text/plain", "", 0, ka);
    if (!strcmp(r->path, "/health")) {
        sbuf b = {0};
        char kv[256];
        pthread_mutex_lock(&g_lock);
        kvcache_describe(g_kv, kv, sizeof kv);
        pthread_mutex_unlock(&g_lock);
        sb_printf(&b, "{\"status\":\"ok\",\"speculative\":{\"dspark\":%s,\"spec\":%d},\"cache\":%s}",
                  g_drafter ? "true" : "false", g_spec, kv);
        send_json(fd, 200, &b, ka);
        sb_free(&b);
        return 0;
    }
    if (!strcmp(r->path, "/v1/models") || !strcmp(r->path, "/models")) {
        sbuf b = {0};
        sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        sb_json_str(&b, g_name, strlen(g_name));
        sb_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"ink\",\"meta\":{\"n_ctx\":%d}}]}", (long)time(NULL), g_ctx);
        send_json(fd, 200, &b, ka);
        sb_free(&b);
        return 0;
    }
    static const char *posts[] = {"/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions",
                                  "/tokenize", "/detokenize", "/apply-template"};
    int which = -1;
    for (int i = 0; i < 7; i++) if (!strcmp(r->path, posts[i])) which = i;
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

// ------------------------------------------------------------------ main

static int usage(void) {
    fprintf(stderr, "usage: ink-server MODEL.gguf [--host 127.0.0.1] [--port 8080] [--ctx 32768] [--name NAME]\n"
                    "                  [--dspark DSPARK.gguf] [--spec K]\n"
                    "                  [--reasoning-effort none|minimal|low|medium|high|xhigh|0.0-0.99]\n"
                    "                  [--checkpoints 4] [--cache-dir DIR] [--cache-max-gb 20] [--cache-min-tokens 512] [-v]\n");
    return 2;
}

int main(int argc, char **argv) {
    if (argc < 2) return usage();
    const char *path = argv[1], *host = "127.0.0.1", *dspark_path = NULL;
    int port = 8080, spec_set = 0;
    kvcache_opts kvo = { 4, NULL, 20ull << 30, 512, 0 };
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) g_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--name") && i + 1 < argc) g_name = argv[++i];
        else if (!strcmp(argv[i], "--dspark") && i + 1 < argc) dspark_path = argv[++i];
        else if (!strcmp(argv[i], "--spec") && i + 1 < argc) { g_spec = atoi(argv[++i]); spec_set = 1; }
        else if (!strcmp(argv[i], "--reasoning-effort") && i + 1 < argc) g_effort = argv[++i];
        else if (!strcmp(argv[i], "--checkpoints") && i + 1 < argc) kvo.max_checkpoints = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cache-dir") && i + 1 < argc) kvo.dir = argv[++i];
        else if (!strcmp(argv[i], "--cache-max-gb") && i + 1 < argc) kvo.max_disk_bytes = (uint64_t)(atof(argv[++i]) * (1ull << 30));
        else if (!strcmp(argv[i], "--cache-min-tokens") && i + 1 < argc) kvo.min_save_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-v")) g_verbose = 1;
        else return usage();
    }
    if (dspark_path && !spec_set) g_spec = 7;
    if (g_spec < 0) g_spec = 0;
    if (dspark_path && g_spec > 7) g_spec = 7;
    if (!dspark_path && g_spec > 15) g_spec = 15;
    char err[512] = "", efftxt[48];
    if (g_effort && effort_text(NULL, g_effort, efftxt, sizeof efftxt, err, sizeof err)) { fprintf(stderr, "ink-server: %s\n", err); return 2; }
    signal(SIGPIPE, SIG_IGN);

    double t0 = now_s();
    g_tok = ink_tokenizer_open(path, err, sizeof err);
    if (!g_tok) { fprintf(stderr, "ink-server: %s\n", err); return 1; }
    g_vocab = ink_tokenizer_n_vocab(g_tok);
    struct { int32_t *id; const char *s; } specials[] = {
        {&T_USER, "<|message_user|>"}, {&T_MODEL, "<|message_model|>"}, {&T_SYSTEM, "<|message_system|>"},
        {&T_TOOL, "<|message_tool|>"}, {&T_TEXT, "<|content_text|>"}, {&T_THINK, "<|content_thinking|>"},
        {&T_END, "<|end_message|>"}, {&T_EOS, "<|content_model_end_sampling|>"}, {&T_EOT, "<|endoftext|>"},
        {&T_XML, "<|content_xml|>"}, {&T_TOOLJSON, "<|content_invoke_tool_json|>"}};
    for (size_t i = 0; i < sizeof specials / sizeof specials[0]; i++)
        if ((*specials[i].id = ink_token_lookup(g_tok, specials[i].s)) < 0) {
            fprintf(stderr, "ink-server: tokenizer has no %s\n", specials[i].s);
            return 1;
        }
    g_model = ink_model_open(path, err, sizeof err);
    if (!g_model) { fprintf(stderr, "ink-server: %s\n", err); return 1; }
    g_sess = ink_session_new(g_model, g_ctx, err, sizeof err);
    if (!g_sess) { fprintf(stderr, "ink-server: %s\n", err); return 1; }
    if (dspark_path) {
        g_drafter = ink_drafter_open(g_model, dspark_path, err, sizeof err);
        if (!g_drafter) { fprintf(stderr, "ink-server: %s\n", err); return 1; }
        if (ink_session_set_drafter(g_sess, g_drafter, err, sizeof err)) { fprintf(stderr, "ink-server: %s\n", err); return 1; }
        kvo.has_drafter = 1;
    }
    g_kv = kvcache_new(g_model, g_sess, &kvo);
    g_work = malloc((size_t)g_vocab * sizeof *g_work);
    g_counts = calloc((size_t)g_vocab, sizeof *g_counts);
    char kvd[256], specd[64] = "";
    kvcache_describe(g_kv, kvd, sizeof kvd);
    if (g_drafter) snprintf(specd, sizeof specd, ", dspark spec=%d", g_spec);
    else if (g_spec > 0) snprintf(specd, sizeof specd, ", lookup spec=%d", g_spec);
    fprintf(stderr, "ink-server: loaded %s in %.2fs (context %d%s, cache %s%s%s)\n", path, now_s() - t0, g_ctx, specd, kvd,
            kvo.dir ? " in " : "", kvo.dir ? kvo.dir : "");

    int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) { fprintf(stderr, "ink-server: bad host %s (IPv4 address)\n", host); return 1; }
    if (bind(ls, (struct sockaddr *)&addr, sizeof addr) || listen(ls, 64)) {
        fprintf(stderr, "ink-server: cannot listen on %s:%d: %s\n", host, port, strerror(errno));
        return 1;
    }
    fprintf(stderr, "ink-server: listening on http://%s:%d (model \"%s\")\n", host, port, g_name);
    for (;;) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) { if (errno == EINTR) continue; perror("accept"); continue; }
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct timeval tv = { 300, 0 };   // idle keep-alive connections are dropped after 5 minutes
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        pthread_t th;
        if (pthread_create(&th, NULL, conn_thread, (void *)(intptr_t)fd)) { close(fd); continue; }
        pthread_detach(th);
    }
}
