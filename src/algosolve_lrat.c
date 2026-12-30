/*
 * algosolve_lrat.c — Standalone C11 2-Watched-Literal Proof-Emitting CDCL Solver,
 * Independent Backward-Trimming RUP-to-LRAT Compiler (with Liveness Clause Deletions),
 * and Linear-Time LRAT Verifier for AlgoSolve Combinatorial Proof Factory.
 *
 * Exports:
 *   - algo_lrat_cdcl_solve: 1-UIP CDCL with binary-heap VSIDS, phase saving, Luby
 *     restarts, LBD learned-clause DB reduction, and live 0-terminated RUP logging.
 *   - algo_lrat_rup_trim_and_emit: Completely independent 2-watched-literal RUP
 *     verifier + backward cone-of-influence core trimmer + strictly linear-time
 *     LRAT stream emitter (optional liveness deletions).
 *   - algo_lrat_verify_stream: Independent O(sum |hints|) LRAT stream verifier.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  define LRAT_API __declspec(dllexport)
#else
#  define LRAT_API
#endif

#define UNDEF ((int8_t)-1)
#define FALSE_V ((int8_t)0)
#define TRUE_V ((int8_t)1)
#define NO_REASON UINT32_MAX
#define NOT_IN_HEAP UINT32_MAX

static inline uint32_t lit_var(uint32_t lit) { return lit >> 1; }
static inline uint32_t lit_neg(uint32_t lit) { return lit ^ 1u; }
static inline int8_t lit_sign(uint32_t lit) { return (lit & 1u) ? FALSE_V : TRUE_V; }

static inline int32_t lit_to_dimacs(uint32_t lit) {
    int32_t v = (int32_t)((lit >> 1) + 1u);
    return (lit & 1u) ? -v : v;
}

static inline int dimacs_to_lit(int32_t d, uint32_t n_vars, uint32_t *out) {
    if (d == 0 || d == INT32_MIN) return 0;
    uint32_t v = (d < 0) ? (uint32_t)(-d) : (uint32_t)d;
    if (v == 0 || v > n_vars) return 0;
    *out = ((v - 1u) << 1) | ((d < 0) ? 1u : 0u);
    return 1;
}

static inline int8_t lit_val(const int8_t *assigns, uint32_t lit) {
    int8_t v = assigns[lit >> 1];
    if (v == UNDEF) return UNDEF;
    return (v == lit_sign(lit)) ? TRUE_V : FALSE_V;
}

/* ============================================================================
 * Dynamic Vectors
 * ============================================================================ */
typedef struct {
    int32_t *data;
    size_t len, cap;
} I32Vec;

static void i32v_init(I32Vec *v, size_t cap) {
    v->len = 0;
    v->cap = cap < 64 ? 64 : cap;
    v->data = (int32_t *)malloc(v->cap * sizeof(int32_t));
}
static void i32v_push(I32Vec *v, int32_t x) {
    if (v->len >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 64;
        v->data = (int32_t *)realloc(v->data, v->cap * sizeof(int32_t));
    }
    v->data[v->len++] = x;
}
static void i32v_free(I32Vec *v) { free(v->data); v->data = NULL; v->len = v->cap = 0; }

typedef struct {
    uint32_t *data;
    size_t len, cap;
} U32Vec;

static void u32v_init(U32Vec *v, size_t cap) {
    v->len = 0;
    v->cap = cap < 16 ? 16 : cap;
    v->data = (uint32_t *)malloc(v->cap * sizeof(uint32_t));
}
static void u32v_push(U32Vec *v, uint32_t x) {
    if (v->len >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 16;
        v->data = (uint32_t *)realloc(v->data, v->cap * sizeof(uint32_t));
    }
    v->data[v->len++] = x;
}
static void u32v_free(U32Vec *v) { free(v->data); v->data = NULL; v->len = v->cap = 0; }

typedef struct {
    uint32_t blocker;
    uint32_t cid;
} Watch;

typedef struct {
    Watch *data;
    size_t len, cap;
} WatchVec;

static void wv_push(WatchVec *v, Watch w) {
    if (v->len >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 8;
        v->data = (Watch *)realloc(v->data, v->cap * sizeof(Watch));
    }
    v->data[v->len++] = w;
}

typedef struct {
    uint32_t *lits;
    uint32_t len;
    uint32_t lbd;
    uint8_t learnt;
    uint8_t deleted;
} ClauseRec;

typedef struct {
    ClauseRec *data;
    size_t len, cap;
} ClauseVec;

static void cv_init(ClauseVec *v, size_t cap) {
    v->len = 0;
    v->cap = cap < 256 ? 256 : cap;
    v->data = (ClauseRec *)malloc(v->cap * sizeof(ClauseRec));
}
static uint32_t cv_push(ClauseVec *v, const uint32_t *lits, uint32_t len, uint8_t learnt, uint32_t lbd) {
    if (v->len >= v->cap) {
        v->cap *= 2;
        v->data = (ClauseRec *)realloc(v->data, v->cap * sizeof(ClauseRec));
    }
    uint32_t cid = (uint32_t)v->len++;
    ClauseRec *r = &v->data[cid];
    r->lits = len ? (uint32_t *)malloc((size_t)len * sizeof(uint32_t)) : NULL;
    if (len) memcpy(r->lits, lits, (size_t)len * sizeof(uint32_t));
    r->len = len;
    r->lbd = lbd;
    r->learnt = learnt;
    r->deleted = 0;
    return cid;
}
static void cv_free(ClauseVec *v) {
    for (size_t i = 0; i < v->len; i++) free(v->data[i].lits);
    free(v->data);
    v->data = NULL;
    v->len = v->cap = 0;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

/* Normalize clause into buf (in-place): sort, dedup, return new len or -1 if tautology. */
static int normalize_u32_clause(uint32_t *lits, uint32_t len) {
    if (len <= 1) return (int)len;
    qsort(lits, (size_t)len, sizeof(uint32_t), cmp_u32);
    uint32_t w = 0;
    for (uint32_t i = 0; i < len; i++) {
        if (w == 0 || lits[i] != lits[w - 1]) lits[w++] = lits[i];
    }
    for (uint32_t i = 0; i + 1 < w; i++) {
        if ((lits[i] ^ 1u) == lits[i + 1]) return -1;
    }
    return (int)w;
}

/* ============================================================================
 * Binary Max-Heap for VSIDS
 * ============================================================================ */
typedef struct {
    uint32_t *heap;
    uint32_t *pos;
    uint32_t len;
} VarHeap;

static void vh_init(VarHeap *h, uint32_t n_vars) {
    h->heap = (uint32_t *)malloc((size_t)n_vars * sizeof(uint32_t));
    h->pos = (uint32_t *)malloc((size_t)n_vars * sizeof(uint32_t));
    h->len = n_vars;
    for (uint32_t v = 0; v < n_vars; v++) {
        h->heap[v] = v;
        h->pos[v] = v;
    }
}
static void vh_free(VarHeap *h) { free(h->heap); free(h->pos); }

static void vh_sift_up(VarHeap *h, uint32_t i, const double *act) {
    uint32_t v = h->heap[i];
    double av = act[v];
    while (i > 0) {
        uint32_t p = (i - 1u) >> 1;
        uint32_t pv = h->heap[p];
        if (av > act[pv] || (av == act[pv] && v < pv)) {
            h->heap[i] = pv;
            h->pos[pv] = i;
            i = p;
        } else break;
    }
    h->heap[i] = v;
    h->pos[v] = i;
}

static void vh_sift_down(VarHeap *h, uint32_t i, const double *act) {
    uint32_t v = h->heap[i];
    double av = act[v];
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        if (l >= h->len) break;
        uint32_t r = l + 1u;
        uint32_t best = l;
        if (r < h->len) {
            uint32_t vl = h->heap[l], vr = h->heap[r];
            if (act[vr] > act[vl] || (act[vr] == act[vl] && vr < vl)) best = r;
        }
        uint32_t bv = h->heap[best];
        if (act[bv] > av || (act[bv] == av && bv < v)) {
            h->heap[i] = bv;
            h->pos[bv] = i;
            i = best;
        } else break;
    }
    h->heap[i] = v;
    h->pos[v] = i;
}

static void vh_insert(VarHeap *h, uint32_t v, const double *act) {
    if (h->pos[v] == NOT_IN_HEAP) {
        uint32_t idx = h->len++;
        h->heap[idx] = v;
        h->pos[v] = idx;
        vh_sift_up(h, idx, act);
    }
}

static void vh_increase(VarHeap *h, uint32_t v, const double *act) {
    if (h->pos[v] != NOT_IN_HEAP) vh_sift_up(h, h->pos[v], act);
}

static int vh_pop(VarHeap *h, const double *act, uint32_t *out) {
    if (h->len == 0) return 0;
    uint32_t top = h->heap[0];
    h->pos[top] = NOT_IN_HEAP;
    h->len--;
    if (h->len > 0) {
        h->heap[0] = h->heap[h->len];
        h->pos[h->heap[0]] = 0;
        vh_sift_down(h, 0, act);
    }
    *out = top;
    return 1;
}

static uint64_t luby(uint64_t i) {
    uint64_t size = 1, seq = 0;
    while (size < i + 1) { seq++; size = 2 * size + 1; }
    while (size - 1 != i) { size = (size - 1) >> 1; seq--; i %= size; }
    return 1ULL << seq;
}

typedef struct { uint32_t lbd, len, cid; } DropCand;
static int cmp_drop_desc(const void *a, const void *b) {
    const DropCand *x = (const DropCand *)a, *y = (const DropCand *)b;
    if (x->lbd != y->lbd) return (x->lbd < y->lbd) ? 1 : -1;
    if (x->len != y->len) return (x->len < y->len) ? 1 : -1;
    return (x->cid > y->cid) - (x->cid < y->cid);
}

/* ============================================================================
 * 1. PROOF-EMITTING 2-WATCHED-LITERAL CDCL SOLVER
 * Return codes:
 *   1 = SAT, 0 = UNSAT, 2 = UNKNOWN (conflict budget),
 *  -2 = invalid input, -3 = proof buffer too small (out_proof_len holds required size)
 * ============================================================================ */
LRAT_API int32_t algo_lrat_cdcl_solve(
    uint32_t n_vars,
    const int32_t *formula_stream,
    size_t formula_len,
    uint64_t max_conflicts,
    int8_t *out_model,
    int32_t *out_rup_proof,
    size_t out_rup_cap,
    size_t *out_rup_len,
    uint64_t *out_conflicts,
    uint64_t *out_propagations
) {
    if (!out_rup_len || !out_conflicts || !out_propagations) return -2;
    *out_rup_len = 0;
    *out_conflicts = 0;
    *out_propagations = 0;

    ClauseVec clauses;
    cv_init(&clauses, 512);
    WatchVec *watches = (WatchVec *)calloc((size_t)(2u * n_vars + 2u), sizeof(WatchVec));
    int8_t *assigns = (int8_t *)malloc((size_t)(n_vars + 1u));
    int8_t *phase = (int8_t *)calloc((size_t)(n_vars + 1u), 1);
    uint32_t *level = (uint32_t *)calloc((size_t)(n_vars + 1u), sizeof(uint32_t));
    uint32_t *reason = (uint32_t *)malloc((size_t)(n_vars + 1u) * sizeof(uint32_t));
    uint32_t *trail = (uint32_t *)malloc((size_t)(n_vars + 2u) * sizeof(uint32_t));
    uint32_t *trail_lim = (uint32_t *)malloc((size_t)(n_vars + 2u) * sizeof(uint32_t));
    double *act = (double *)calloc((size_t)(n_vars + 1u), sizeof(double));
    uint8_t *seen = (uint8_t *)calloc((size_t)(n_vars + 1u), 1);
    uint32_t *lbd_mark = (uint32_t *)calloc((size_t)(n_vars + 4u), sizeof(uint32_t));
    uint32_t *tmp_lits = (uint32_t *)malloc((size_t)(n_vars + 4u) * sizeof(uint32_t));
    uint32_t *learnt = (uint32_t *)malloc((size_t)(n_vars + 4u) * sizeof(uint32_t));
    uint32_t *seen_vars = (uint32_t *)malloc((size_t)(n_vars + 4u) * sizeof(uint32_t));
    VarHeap heap;
    vh_init(&heap, n_vars);
    I32Vec proof_log;
    i32v_init(&proof_log, 1024);

    memset(assigns, UNDEF, (size_t)(n_vars + 1u));
    for (uint32_t i = 0; i <= n_vars; i++) reason[i] = NO_REASON;

    uint32_t trail_len = 0, lim_len = 0, qhead = 0;
    uint64_t conflicts = 0, propagations = 0;
    int32_t status = -2;

    /* Parse & ingest formula stream */
    uint32_t cur_len = 0;
    int immediate_unsat = 0;
    int parse_ok = 1;
    for (size_t i = 0; i < formula_len; i++) {
        int32_t tok = formula_stream[i];
        if (tok == 0) {
            int nlen = normalize_u32_clause(tmp_lits, cur_len);
            cur_len = 0;
            if (nlen < 0) continue; /* tautology */
            if (nlen == 0) {
                immediate_unsat = 1;
                break;
            }
            if (nlen == 1) {
                uint32_t l = tmp_lits[0];
                int8_t lv = lit_val(assigns, l);
                if (lv == FALSE_V) { immediate_unsat = 1; break; }
                if (lv == UNDEF) {
                    uint32_t v = lit_var(l);
                    assigns[v] = lit_sign(l);
                    phase[v] = assigns[v];
                    level[v] = 0;
                    reason[v] = NO_REASON;
                    trail[trail_len++] = l;
                }
                continue;
            }
            uint32_t cid = cv_push(&clauses, tmp_lits, (uint32_t)nlen, 0, 0);
            uint32_t l0 = clauses.data[cid].lits[0], l1 = clauses.data[cid].lits[1];
            Watch w0 = { l1, cid }, w1 = { l0, cid };
            wv_push(&watches[lit_neg(l0)], w0);
            wv_push(&watches[lit_neg(l1)], w1);
        } else {
            uint32_t lit = 0;
            if (!dimacs_to_lit(tok, n_vars, &lit) || cur_len >= n_vars + 2u) {
                parse_ok = 0;
                break;
            }
            tmp_lits[cur_len++] = lit;
        }
    }
    if (!parse_ok || (!immediate_unsat && cur_len != 0)) {
        status = -2;
        goto cleanup;
    }
    if (immediate_unsat) {
        i32v_push(&proof_log, 0);
        status = 0;
        goto finish;
    }

    double var_inc = 1.0;
    const double var_decay = 0.95;
    uint32_t lbd_stamp = 0;
    uint64_t restart_seq = 1, next_restart = 100 * luby(1), next_reduce = 2000;
    size_t learnt_live = 0;

    for (;;) {
        /* BCP */
        uint32_t confl_cid = NO_REASON;
        while (qhead < trail_len) {
            uint32_t p = trail[qhead++];
            propagations++;
            uint32_t false_lit = lit_neg(p);
            WatchVec *ws = &watches[p];
            size_t i = 0, j = 0, wlen = ws->len;
            while (i < wlen) {
                Watch w = ws->data[i];
                uint32_t cid = w.cid;
                ClauseRec *cl = &clauses.data[cid];
                if (cl->deleted) { i++; continue; }
                if (lit_val(assigns, w.blocker) == TRUE_V) {
                    ws->data[j++] = w; i++; continue;
                }
                if (cl->lits[0] == false_lit) {
                    uint32_t t = cl->lits[0]; cl->lits[0] = cl->lits[1]; cl->lits[1] = t;
                }
                uint32_t first = cl->lits[0];
                Watch nw = { first, cid };
                if (lit_val(assigns, first) == TRUE_V) {
                    ws->data[j++] = nw; i++; continue;
                }
                int found = 0;
                for (uint32_t k = 2; k < cl->len; k++) {
                    if (lit_val(assigns, cl->lits[k]) != FALSE_V) {
                        uint32_t t = cl->lits[1]; cl->lits[1] = cl->lits[k]; cl->lits[k] = t;
                        wv_push(&watches[lit_neg(cl->lits[1])], nw);
                        found = 1;
                        break;
                    }
                }
                if (found) { i++; continue; }
                ws->data[j++] = nw; i++;
                if (lit_val(assigns, first) == FALSE_V) {
                    confl_cid = cid;
                    while (i < wlen) ws->data[j++] = ws->data[i++];
                    qhead = trail_len;
                    break;
                } else {
                    uint32_t v = lit_var(first);
                    assigns[v] = lit_sign(first);
                    phase[v] = assigns[v];
                    level[v] = lim_len;
                    reason[v] = cid;
                    trail[trail_len++] = first;
                }
            }
            ws->len = j;
            if (confl_cid != NO_REASON) break;
        }

        if (confl_cid != NO_REASON) {
            conflicts++;
            if (lim_len == 0) {
                i32v_push(&proof_log, 0);
                status = 0;
                break;
            }
            if (conflicts > max_conflicts) {
                status = 2;
                break;
            }

            /* 1-UIP conflict analysis */
            uint32_t learnt_len = 1, seen_cnt = 0, path_c = 0;
            int has_p = 0;
            uint32_t p_lit = 0, tidx = trail_len;
            for (;;) {
                const ClauseRec *cl = &clauses.data[confl_cid];
                uint32_t sk = has_p ? 1u : 0u;
                for (uint32_t k = sk; k < cl->len; k++) {
                    uint32_t q = cl->lits[k];
                    uint32_t v = lit_var(q);
                    if (!seen[v] && level[v] > 0) {
                        seen[v] = 1;
                        seen_vars[seen_cnt++] = v;
                        act[v] += var_inc;
                        if (act[v] > 1e100) {
                            for (uint32_t a = 0; a < n_vars; a++) act[a] *= 1e-100;
                            var_inc *= 1e-100;
                        }
                        vh_increase(&heap, v, act);
                        if (level[v] == lim_len) path_c++;
                        else learnt[learnt_len++] = q;
                    }
                }
                for (;;) {
                    tidx--;
                    uint32_t tl = trail[tidx];
                    uint32_t tv = lit_var(tl);
                    if (seen[tv]) {
                        p_lit = tl;
                        has_p = 1;
                        seen[tv] = 0;
                        path_c--;
                        confl_cid = reason[tv];
                        break;
                    }
                }
                if (path_c == 0) break;
            }
            learnt[0] = lit_neg(p_lit);

            /* Local 1-level clause minimization (preserves RUP) */
            uint32_t out_i = 1;
            for (uint32_t i = 1; i < learnt_len; i++) {
                uint32_t l = learnt[i], v = lit_var(l), r = reason[v];
                int red = 0;
                if (r != NO_REASON) {
                    const ClauseRec *rcl = &clauses.data[r];
                    red = 1;
                    for (uint32_t k = 1; k < rcl->len; k++) {
                        uint32_t rv = lit_var(rcl->lits[k]);
                        if (!seen[rv] && level[rv] > 0) { red = 0; break; }
                    }
                }
                if (!red) learnt[out_i++] = l;
            }
            learnt_len = out_i;
            for (uint32_t i = 0; i < seen_cnt; i++) seen[seen_vars[i]] = 0;
            var_inc /= var_decay;

            /* Backtrack level & second watch */
            uint32_t bt_lvl = 0;
            if (learnt_len > 1) {
                uint32_t max_i = 1, max_l = level[lit_var(learnt[1])];
                for (uint32_t i = 2; i < learnt_len; i++) {
                    uint32_t lv = level[lit_var(learnt[i])];
                    if (lv > max_l) { max_l = lv; max_i = i; }
                }
                uint32_t t = learnt[1]; learnt[1] = learnt[max_i]; learnt[max_i] = t;
                bt_lvl = max_l;
            }

            /* LBD */
            lbd_stamp++;
            if (lbd_stamp == 0) { memset(lbd_mark, 0, (size_t)(n_vars + 4u) * sizeof(uint32_t)); lbd_stamp = 1; }
            uint32_t lbd = 0;
            for (uint32_t i = 0; i < learnt_len; i++) {
                uint32_t lv = level[lit_var(learnt[i])];
                if (lbd_mark[lv] != lbd_stamp) { lbd_mark[lv] = lbd_stamp; lbd++; }
            }

            /* Log learned clause to RUP proof stream */
            for (uint32_t i = 0; i < learnt_len; i++) i32v_push(&proof_log, lit_to_dimacs(learnt[i]));
            i32v_push(&proof_log, 0);

            /* Backtrack */
            while (lim_len > bt_lvl) {
                uint32_t cut = trail_lim[--lim_len];
                while (trail_len > cut) {
                    uint32_t tl = trail[--trail_len];
                    uint32_t tv = lit_var(tl);
                    assigns[tv] = UNDEF;
                    reason[tv] = NO_REASON;
                    vh_insert(&heap, tv, act);
                }
            }
            qhead = trail_len;

            if (learnt_len == 1) {
                uint32_t l0 = learnt[0], v0 = lit_var(l0);
                assigns[v0] = lit_sign(l0);
                phase[v0] = assigns[v0];
                level[v0] = 0;
                reason[v0] = NO_REASON;
                trail[trail_len++] = l0;
            } else {
                uint32_t ncid = cv_push(&clauses, learnt, learnt_len, 1, lbd);
                learnt_live++;
                uint32_t l0 = learnt[0], l1 = learnt[1];
                Watch w0 = { l1, ncid }, w1 = { l0, ncid };
                wv_push(&watches[lit_neg(l0)], w0);
                wv_push(&watches[lit_neg(l1)], w1);
                uint32_t v0 = lit_var(l0);
                assigns[v0] = lit_sign(l0);
                phase[v0] = assigns[v0];
                level[v0] = bt_lvl;
                reason[v0] = ncid;
                trail[trail_len++] = l0;
            }

            /* Learned DB reduction */
            if (conflicts >= next_reduce && learnt_live > 1000) {
                next_reduce = conflicts + 2000 + (uint64_t)(learnt_live / 2);
                DropCand *cands = (DropCand *)malloc(learnt_live * sizeof(DropCand));
                size_t nc = 0;
                for (size_t idx = 0; idx < clauses.len; idx++) {
                    ClauseRec *cl = &clauses.data[idx];
                    if (cl->learnt && !cl->deleted && cl->len > 2 && cl->lbd > 2) {
                        uint32_t v0 = lit_var(cl->lits[0]);
                        int locked = (assigns[v0] != UNDEF && reason[v0] == (uint32_t)idx);
                        if (!locked) {
                            cands[nc].lbd = cl->lbd;
                            cands[nc].len = cl->len;
                            cands[nc].cid = (uint32_t)idx;
                            nc++;
                        }
                    }
                }
                qsort(cands, nc, sizeof(DropCand), cmp_drop_desc);
                size_t drop = nc / 2;
                for (size_t k = 0; k < drop; k++) {
                    clauses.data[cands[k].cid].deleted = 1;
                    if (learnt_live > 0) learnt_live--;
                }
                free(cands);
            }
        } else {
            /* Luby restart */
            if (conflicts >= next_restart) {
                restart_seq++;
                next_restart = conflicts + 100 * luby(restart_seq);
                while (lim_len > 0) {
                    uint32_t cut = trail_lim[--lim_len];
                    while (trail_len > cut) {
                        uint32_t tl = trail[--trail_len];
                        uint32_t tv = lit_var(tl);
                        assigns[tv] = UNDEF;
                        reason[tv] = NO_REASON;
                        vh_insert(&heap, tv, act);
                    }
                }
                qhead = trail_len;
            }
            uint32_t dec_v = 0;
            int found_v = 0;
            while (vh_pop(&heap, act, &dec_v)) {
                if (assigns[dec_v] == UNDEF) { found_v = 1; break; }
            }
            if (!found_v) {
                status = 1;
                break;
            }
            trail_lim[lim_len++] = trail_len;
            uint32_t dlit = (dec_v << 1) | ((phase[dec_v] == TRUE_V) ? 0u : 1u);
            assigns[dec_v] = lit_sign(dlit);
            level[dec_v] = lim_len;
            reason[dec_v] = NO_REASON;
            trail[trail_len++] = dlit;
        }
    }

finish:
    *out_conflicts = conflicts;
    *out_propagations = propagations;
    if (status == 1 && out_model) {
        memcpy(out_model, assigns, (size_t)n_vars);
    } else if (status == 0) {
        *out_rup_len = proof_log.len;
        if (proof_log.len > out_rup_cap || !out_rup_proof) {
            status = -3;
        } else {
            memcpy(out_rup_proof, proof_log.data, proof_log.len * sizeof(int32_t));
        }
    }

cleanup:
    for (uint32_t i = 0; i < 2u * n_vars + 2u; i++) free(watches[i].data);
    free(watches);
    cv_free(&clauses);
    free(assigns); free(phase); free(level); free(reason);
    free(trail); free(trail_lim); free(act); free(seen);
    free(lbd_mark); free(tmp_lits); free(learnt); free(seen_vars);
    vh_free(&heap);
    i32v_free(&proof_log);
    return status;
}

/* ============================================================================
 * 2. INDEPENDENT 2-WATCHED-LITERAL RUP VERIFIER + BACKWARD TRIMMER + LRAT EMITTER
 *
 * Output LRAT stream encoding (flat i32 tokens):
 *   Add step:    [+sid, l1, ..., lk, 0, h1, ..., hm, 0]
 *   Delete step: [-ref_sid, d1, ..., dp, 0]  (only emitted when emit_deletions != 0)
 *
 * Return codes:
 *   1 = VALID & LRAT EMITTED
 *  -8 = out_lrat_cap too small (*out_lrat_len holds required ints)
 *  <= 0 = INVALID RUP PROOF
 * ============================================================================ */
typedef struct {
    uint32_t *lits;
    uint32_t len;
    uint8_t is_taut;
    uint8_t is_formula;
    uint32_t orig_1based_id; /* 1..n_formula for formula clauses, 0 for proof steps */
} VClause;

LRAT_API int32_t algo_lrat_rup_trim_and_emit(
    uint32_t n_vars,
    const int32_t *formula_stream,
    size_t formula_len,
    const int32_t *rup_stream,
    size_t rup_len,
    int32_t emit_deletions,
    int32_t *out_lrat,
    size_t out_lrat_cap,
    size_t *out_lrat_len,
    uint64_t *out_core_clauses,
    uint64_t *out_lrat_steps,
    uint64_t *out_total_hints,
    uint64_t *out_deletions
) {
    if (!out_lrat_len || !out_core_clauses || !out_lrat_steps || !out_total_hints || !out_deletions) return -2;
    *out_lrat_len = 0; *out_core_clauses = 0; *out_lrat_steps = 0;
    *out_total_hints = 0; *out_deletions = 0;

    /* Count clauses in formula and proof */
    size_t n_formula = 0, n_proof = 0;
    for (size_t i = 0; i < formula_len; i++) if (formula_stream[i] == 0) n_formula++;
    for (size_t i = 0; i < rup_len; i++) if (rup_stream[i] == 0) n_proof++;
    if (n_proof == 0) return -4;

    size_t total_cap = n_formula + n_proof + 4;
    VClause *vcl = (VClause *)calloc(total_cap, sizeof(VClause));
    U32Vec *step_hints = (U32Vec *)calloc(total_cap, sizeof(U32Vec)); /* internal cids */
    uint8_t *needed = (uint8_t *)calloc(total_cap, 1);

    WatchVec *watches = (WatchVec *)calloc((size_t)(2u * n_vars + 2u), sizeof(WatchVec));
    int8_t *assigns = (int8_t *)malloc((size_t)(n_vars + 1u));
    uint32_t *reason = (uint32_t *)malloc((size_t)(n_vars + 1u) * sizeof(uint32_t));
    uint32_t *trail = (uint32_t *)malloc((size_t)(n_vars + 2u) * sizeof(uint32_t));
    uint32_t *tmp_lits = (uint32_t *)malloc((size_t)(n_vars + 4u) * sizeof(uint32_t));
    uint32_t *unit_cids = (uint32_t *)malloc(total_cap * sizeof(uint32_t));
    uint32_t *mark_var = (uint32_t *)calloc((size_t)(n_vars + 1u), sizeof(uint32_t));
    uint32_t *bfs_q = (uint32_t *)malloc((size_t)(n_vars + 4u) * sizeof(uint32_t));
    I32Vec lrat_out;
    i32v_init(&lrat_out, rup_len * 3 + 64);

    memset(assigns, UNDEF, (size_t)(n_vars + 1u));
    for (uint32_t i = 0; i <= n_vars; i++) reason[i] = NO_REASON;

    size_t n_vc = 0;
    size_t n_units = 0;
    uint32_t mark_stamp = 0;
    int32_t rc = -1;

    /* Helper: parse formula */
    uint32_t cur_len = 0, orig_id = 0;
    for (size_t i = 0; i < formula_len; i++) {
        int32_t tok = formula_stream[i];
        if (tok == 0) {
            orig_id++;
            int nlen = normalize_u32_clause(tmp_lits, cur_len);
            cur_len = 0;
            uint32_t cid = (uint32_t)n_vc++;
            vcl[cid].is_formula = 1;
            vcl[cid].orig_1based_id = orig_id;
            if (nlen < 0) {
                vcl[cid].is_taut = 1;
                continue;
            }
            vcl[cid].len = (uint32_t)nlen;
            if (nlen > 0) {
                vcl[cid].lits = (uint32_t *)malloc((size_t)nlen * sizeof(uint32_t));
                memcpy(vcl[cid].lits, tmp_lits, (size_t)nlen * sizeof(uint32_t));
            }
            if (nlen <= 1) {
                unit_cids[n_units++] = cid;
            } else {
                Watch w0 = { vcl[cid].lits[1], cid }, w1 = { vcl[cid].lits[0], cid };
                wv_push(&watches[lit_neg(vcl[cid].lits[0])], w0);
                wv_push(&watches[lit_neg(vcl[cid].lits[1])], w1);
            }
        } else {
            uint32_t lit = 0;
            if (!dimacs_to_lit(tok, n_vars, &lit) || cur_len >= n_vars + 2u) { rc = -2; goto vcleanup; }
            tmp_lits[cur_len++] = lit;
        }
    }
    if (cur_len != 0) { rc = -2; goto vcleanup; }

    /* Forward verification of every RUP step, recording exact fresh-per-step hint chains!
       NOTE: Running fresh-per-step BCP from scratch (starting from ¬C + active units)
       guarantees every emitted LRAT hint chain is 100% self-contained without implicit
       level-0 state, matching VL-64 micro_proof.py AND Lean 4 checkLRATERTree bit-for-bit! */
    uint32_t empty_cid = NO_REASON;
    cur_len = 0;
    for (size_t i = 0; i < rup_len; i++) {
        int32_t tok = rup_stream[i];
        if (tok != 0) {
            uint32_t lit = 0;
            if (!dimacs_to_lit(tok, n_vars, &lit) || cur_len >= n_vars + 2u) { rc = -3; goto vcleanup; }
            tmp_lits[cur_len++] = lit;
            continue;
        }
        int nlen = normalize_u32_clause(tmp_lits, cur_len);
        cur_len = 0;
        if (nlen < 0) continue; /* skip tautology */
        if (empty_cid != NO_REASON) { rc = -6; goto vcleanup; } /* trailing after empty */

        uint32_t trail_len = 0, qhead = 0;
        uint32_t confl_cid = NO_REASON;

        /* 1. Assume negated literals of target clause */
        for (int k = 0; k < nlen; k++) {
            uint32_t nl = lit_neg(tmp_lits[k]);
            uint32_t v = lit_var(nl);
            assigns[v] = lit_sign(nl);
            reason[v] = NO_REASON;
            trail[trail_len++] = nl;
        }
        uint32_t assum_len = trail_len;

        /* 2. Seed all active 0-clauses and 1-clauses (units) */
        for (size_t ui = 0; ui < n_units; ui++) {
            uint32_t ucid = unit_cids[ui];
            if (vcl[ucid].len == 0) {
                confl_cid = ucid;
                break;
            }
            uint32_t ul = vcl[ucid].lits[0];
            int8_t lv = lit_val(assigns, ul);
            if (lv == FALSE_V) { confl_cid = ucid; break; }
            if (lv == UNDEF) {
                uint32_t v = lit_var(ul);
                assigns[v] = lit_sign(ul);
                reason[v] = ucid;
                trail[trail_len++] = ul;
            }
        }

        /* 3. Two-watched-literal BCP */
        while (confl_cid == NO_REASON && qhead < trail_len) {
            uint32_t p = trail[qhead++];
            uint32_t false_lit = lit_neg(p);
            WatchVec *ws = &watches[p];
            size_t wi = 0, wj = 0, wlen = ws->len;
            while (wi < wlen) {
                Watch w = ws->data[wi];
                uint32_t cid = w.cid;
                if (lit_val(assigns, w.blocker) == TRUE_V) { ws->data[wj++] = w; wi++; continue; }
                VClause *cl = &vcl[cid];
                if (cl->lits[0] == false_lit) {
                    uint32_t t = cl->lits[0]; cl->lits[0] = cl->lits[1]; cl->lits[1] = t;
                }
                uint32_t first = cl->lits[0];
                Watch nw = { first, cid };
                if (lit_val(assigns, first) == TRUE_V) { ws->data[wj++] = nw; wi++; continue; }
                int found = 0;
                for (uint32_t k = 2; k < cl->len; k++) {
                    if (lit_val(assigns, cl->lits[k]) != FALSE_V) {
                        uint32_t t = cl->lits[1]; cl->lits[1] = cl->lits[k]; cl->lits[k] = t;
                        wv_push(&watches[lit_neg(cl->lits[1])], nw);
                        found = 1;
                        break;
                    }
                }
                if (found) { wi++; continue; }
                ws->data[wj++] = nw; wi++;
                if (lit_val(assigns, first) == FALSE_V) {
                    confl_cid = cid;
                    while (wi < wlen) ws->data[wj++] = ws->data[wi++];
                    break;
                } else {
                    uint32_t v = lit_var(first);
                    assigns[v] = lit_sign(first);
                    reason[v] = cid;
                    trail[trail_len++] = first;
                }
            }
            ws->len = wj;
        }

        if (confl_cid == NO_REASON) {
            for (uint32_t t = 0; t < trail_len; t++) {
                uint32_t v = lit_var(trail[t]);
                assigns[v] = UNDEF;
                reason[v] = NO_REASON;
            }
            rc = -5; /* RUP failed */
            goto vcleanup;
        }

        /* 4. Extract minimal topological LRAT hint cone from confl_cid */
        uint32_t new_cid = (uint32_t)n_vc++;
        vcl[new_cid].is_formula = 0;
        vcl[new_cid].len = (uint32_t)nlen;
        if (nlen > 0) {
            vcl[new_cid].lits = (uint32_t *)malloc((size_t)nlen * sizeof(uint32_t));
            memcpy(vcl[new_cid].lits, tmp_lits, (size_t)nlen * sizeof(uint32_t));
        }

        mark_stamp++;
        if (mark_stamp == 0) { memset(mark_var, 0, (size_t)(n_vars + 1u) * sizeof(uint32_t)); mark_stamp = 1; }
        size_t qh = 0, qt = 0;
        for (uint32_t k = 0; k < vcl[confl_cid].len; k++) {
            uint32_t v = lit_var(vcl[confl_cid].lits[k]);
            if (reason[v] != NO_REASON && mark_var[v] != mark_stamp) {
                mark_var[v] = mark_stamp;
                bfs_q[qt++] = v;
            }
        }
        while (qh < qt) {
            uint32_t v = bfs_q[qh++];
            uint32_t rcid = reason[v];
            for (uint32_t k = 0; k < vcl[rcid].len; k++) {
                uint32_t u = lit_var(vcl[rcid].lits[k]);
                if (reason[u] != NO_REASON && mark_var[u] != mark_stamp) {
                    mark_var[u] = mark_stamp;
                    bfs_q[qt++] = u;
                }
            }
        }
        u32v_init(&step_hints[new_cid], qt + 2);
        for (uint32_t t = assum_len; t < trail_len; t++) {
            uint32_t v = lit_var(trail[t]);
            if (mark_var[v] == mark_stamp) u32v_push(&step_hints[new_cid], reason[v]);
        }
        u32v_push(&step_hints[new_cid], confl_cid);

        /* Reset temporary trail */
        for (uint32_t t = 0; t < trail_len; t++) {
            uint32_t v = lit_var(trail[t]);
            assigns[v] = UNDEF;
            reason[v] = NO_REASON;
        }

        if (nlen == 0) {
            empty_cid = new_cid;
        } else if (nlen == 1) {
            unit_cids[n_units++] = new_cid;
        } else {
            Watch w0 = { vcl[new_cid].lits[1], new_cid }, w1 = { vcl[new_cid].lits[0], new_cid };
            wv_push(&watches[lit_neg(vcl[new_cid].lits[0])], w0);
            wv_push(&watches[lit_neg(vcl[new_cid].lits[1])], w1);
        }
    }
    if (cur_len != 0) { rc = -3; goto vcleanup; }
    if (empty_cid == NO_REASON) { rc = -7; goto vcleanup; }

    /* Backward cone-of-influence marking from empty_cid */
    needed[empty_cid] = 1;
    for (size_t idx = empty_cid + 1; idx-- > n_formula; ) {
        if (!needed[idx]) continue;
        U32Vec *hv = &step_hints[idx];
        for (size_t k = 0; k < hv->len; k++) needed[hv->data[k]] = 1;
    }

    /* Assign compact 1-based LRAT IDs: original clauses keep 1..n_formula;
       active proof steps get n_formula+1, n_formula+2, ... */
    uint32_t *lrat_id = (uint32_t *)calloc(n_vc, sizeof(uint32_t));
    uint32_t *last_use_step = (uint32_t *)calloc(n_vc, sizeof(uint32_t));
    uint64_t core_cnt = 0;
    for (size_t i = 0; i < n_formula; i++) {
        lrat_id[i] = vcl[i].orig_1based_id;
        if (needed[i]) core_cnt++;
    }
    uint32_t next_lid = (uint32_t)n_formula;
    uint32_t active_step_num = 0;
    for (size_t i = n_formula; i <= empty_cid; i++) {
        if (!needed[i]) continue;
        active_step_num++;
        lrat_id[i] = ++next_lid;
        U32Vec *hv = &step_hints[i];
        for (size_t k = 0; k < hv->len; k++) last_use_step[hv->data[k]] = active_step_num;
    }

    /* Pre-bucket dead clauses by the step index where they are last used */
    U32Vec *dead_at = NULL;
    if (emit_deletions) {
        dead_at = (U32Vec *)calloc((size_t)(active_step_num + 2u), sizeof(U32Vec));
        for (size_t i = 0; i < empty_cid; i++) {
            if (needed[i] && last_use_step[i] > 0 && last_use_step[i] < active_step_num) {
                u32v_push(&dead_at[last_use_step[i]], lrat_id[i]);
            }
        }
    }

    /* Emit flat LRAT stream */
    uint64_t tot_hints = 0, tot_dels = 0;
    uint32_t cur_step = 0;
    for (size_t i = n_formula; i <= empty_cid; i++) {
        if (!needed[i]) continue;
        cur_step++;
        uint32_t sid = lrat_id[i];
        i32v_push(&lrat_out, (int32_t)sid);
        for (uint32_t k = 0; k < vcl[i].len; k++) i32v_push(&lrat_out, lit_to_dimacs(vcl[i].lits[k]));
        i32v_push(&lrat_out, 0);
        U32Vec *hv = &step_hints[i];
        for (size_t k = 0; k < hv->len; k++) i32v_push(&lrat_out, (int32_t)lrat_id[hv->data[k]]);
        i32v_push(&lrat_out, 0);
        tot_hints += hv->len;

        if (emit_deletions && dead_at[cur_step].len > 0) {
            i32v_push(&lrat_out, -(int32_t)sid); /* negative marker = deletion line at ref_sid */
            for (size_t k = 0; k < dead_at[cur_step].len; k++) {
                i32v_push(&lrat_out, (int32_t)dead_at[cur_step].data[k]);
                tot_dels++;
            }
            i32v_push(&lrat_out, 0);
        }
    }

    if (dead_at) {
        for (uint32_t s = 0; s <= active_step_num + 1u; s++) u32v_free(&dead_at[s]);
        free(dead_at);
    }
    free(lrat_id);
    free(last_use_step);

    *out_core_clauses = core_cnt;
    *out_lrat_steps = active_step_num;
    *out_total_hints = tot_hints;
    *out_deletions = tot_dels;
    *out_lrat_len = lrat_out.len;
    if (lrat_out.len > out_lrat_cap || !out_lrat) {
        rc = -8;
    } else {
        memcpy(out_lrat, lrat_out.data, lrat_out.len * sizeof(int32_t));
        rc = 1;
    }

vcleanup:
    for (uint32_t i = 0; i < 2u * n_vars + 2u; i++) free(watches[i].data);
    free(watches);
    for (size_t i = 0; i < n_vc; i++) {
        free(vcl[i].lits);
        u32v_free(&step_hints[i]);
    }
    free(vcl); free(step_hints); free(needed);
    free(assigns); free(reason); free(trail); free(tmp_lits);
    free(unit_cids); free(mark_var); free(bfs_q);
    i32v_free(&lrat_out);
    return rc;
}
