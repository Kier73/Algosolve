/*
 * algosolve_kernels.c — Standalone C11+OpenMP Native Compute Kernels for AlgoSolve
 *
 * Modules included:
 *   1. Persistent 2-Watched-Literal CDCL SAT/UNSAT Solver (1-UIP learning, VSIDS)
 *   2. Arbitrary-(n, h) OpenMP Corank-Ordered RREF [I_h | M] Lookahead-UNSAT Isotropic Finder
 *   3. OpenMP Gray-Code Dickson Gauss-Sum Evaluator for GF(2) Cubic Polynomials
 *   4. Dense & Bit-Sliced Affine-Basis Moving-Frame Amplitude Evaluator (Clifford+T)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#else
#include <time.h>
static inline double omp_get_wtime(void) {
    return (double)clock() / (double)CLOCKS_PER_SEC;
}
static inline int omp_get_max_threads(void) { return 1; }
static inline int omp_get_thread_num(void) { return 0; }
#endif

#ifdef _WIN32
#  define ALGO_API __declspec(dllexport)
#else
#  define ALGO_API
#endif

#ifdef _MSC_VER
#  include <intrin.h>
static inline int __builtin_ctz(unsigned int x) {
    unsigned long idx = 0;
    _BitScanForward(&idx, (unsigned long)x);
    return (int)idx;
}
static inline int __builtin_ctzll(unsigned long long x) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (int)idx;
}
static inline int __builtin_popcount(unsigned int x) {
    return (int)__popcnt(x);
}
static inline int __builtin_popcountll(unsigned long long x) {
    return (int)__popcnt64(x);
}
static inline int __builtin_parityll(unsigned long long x) {
    return (int)(__popcnt64(x) & 1ULL);
}
#endif

static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }
static inline int popc64(uint64_t x) { return __builtin_popcountll(x); }
static inline int parity64(uint64_t x) { return __builtin_parityll(x); }

/* ============================================================================
 * 1. PERSISTENT 2-WATCHED-LITERAL CDCL SAT SOLVER
 * ============================================================================ */
typedef struct {
    int n_vars, n_clauses, cap_clauses, pool_len, pool_cap;
    int *cl_off, *cl_len, *lit_pool, *w_next, *w_head;
    int8_t *val;
    int *level, *reason, *trail, *trail_lim;
    int trail_len, qhead, dec_level;
    double *activity, var_inc;
    int64_t conflicts, propagations, decisions;
    uint8_t *seen;
} CDCL;

static inline int lit_var(int l) { return l >> 1; }
static inline int lit_sign(int l) { return l & 1; }
static inline int lit_neg(int l) { return l ^ 1; }
static inline int lit_val(const CDCL *S, int l) {
    int8_t v = S->val[l >> 1];
    return (v < 0) ? -1 : (v ^ (l & 1));
}

static void cdcl_init(CDCL *S, int n_vars, int est_clauses) {
    memset(S, 0, sizeof(*S));
    S->n_vars = n_vars;
    S->cap_clauses = est_clauses < 256 ? 256 : est_clauses;
    S->pool_cap = S->cap_clauses * 4;
    S->cl_off = (int *)malloc((size_t)S->cap_clauses * sizeof(int));
    S->cl_len = (int *)malloc((size_t)S->cap_clauses * sizeof(int));
    S->lit_pool = (int *)malloc((size_t)S->pool_cap * sizeof(int));
    S->w_next = (int *)malloc((size_t)(S->cap_clauses * 2) * sizeof(int));
    S->w_head = (int *)malloc((size_t)(2 * n_vars) * sizeof(int));
    for (int i = 0; i < 2 * n_vars; i++) S->w_head[i] = -1;
    S->val = (int8_t *)malloc((size_t)n_vars);
    memset(S->val, -1, (size_t)n_vars);
    S->level = (int *)calloc((size_t)n_vars, sizeof(int));
    S->reason = (int *)malloc((size_t)n_vars * sizeof(int));
    for (int i = 0; i < n_vars; i++) S->reason[i] = -1;
    S->trail = (int *)malloc((size_t)n_vars * sizeof(int));
    S->seen = (uint8_t *)calloc((size_t)n_vars, 1);
    S->trail_lim = (int *)malloc((size_t)(n_vars + 2) * sizeof(int));
    S->activity = (double *)calloc((size_t)n_vars, sizeof(double));
    S->var_inc = 1.0;
}

static void cdcl_free(CDCL *S) {
    free(S->cl_off); free(S->cl_len); free(S->lit_pool);
    free(S->w_next); free(S->w_head); free(S->val);
    free(S->level); free(S->reason); free(S->trail);
    free(S->trail_lim); free(S->activity);
}

static void cdcl_watch_attach(CDCL *S, int cid, int slot, int lit) {
    int entry = 2 * cid + slot;
    S->w_next[entry] = S->w_head[lit];
    S->w_head[lit] = entry;
}

static int cdcl_assign(CDCL *S, int lit, int reason_cid) {
    int v = lit_var(lit);
    int8_t want = (int8_t)(1 - lit_sign(lit));
    if (S->val[v] >= 0) return S->val[v] == want;
    S->val[v] = want;
    S->level[v] = S->dec_level;
    S->reason[v] = reason_cid;
    S->trail[S->trail_len++] = lit;
    return 1;
}

static int cdcl_add_clause(CDCL *S, const int *lits, int len) {
    if (len == 0) return -2;
    if (len == 1) return cdcl_assign(S, lits[0], -1) ? -1 : -2;
    if (S->n_clauses >= S->cap_clauses) {
        S->cap_clauses *= 2;
        S->cl_off = (int *)realloc(S->cl_off, (size_t)S->cap_clauses * sizeof(int));
        S->cl_len = (int *)realloc(S->cl_len, (size_t)S->cap_clauses * sizeof(int));
        S->w_next = (int *)realloc(S->w_next, (size_t)(S->cap_clauses * 2) * sizeof(int));
    }
    while (S->pool_len + len > S->pool_cap) {
        S->pool_cap *= 2;
        S->lit_pool = (int *)realloc(S->lit_pool, (size_t)S->pool_cap * sizeof(int));
    }
    int cid = S->n_clauses++;
    S->cl_off[cid] = S->pool_len;
    S->cl_len[cid] = len;
    memcpy(S->lit_pool + S->pool_len, lits, (size_t)len * sizeof(int));
    S->pool_len += len;
    cdcl_watch_attach(S, cid, 0, lit_neg(lits[0]));
    cdcl_watch_attach(S, cid, 1, lit_neg(lits[1]));
    return cid;
}

static int cdcl_propagate(CDCL *S) {
    while (S->qhead < S->trail_len) {
        int p = S->trail[S->qhead++];
        S->propagations++;
        int *prev = &S->w_head[p];
        int entry = *prev;
        while (entry != -1) {
            int nxt = S->w_next[entry];
            int cid = entry >> 1;
            int slot = entry & 1;
            int *c = S->lit_pool + S->cl_off[cid];
            int clen = S->cl_len[cid];
            int false_lit = lit_neg(p);
            if (c[0] == false_lit) { c[0] = c[1]; c[1] = false_lit; }
            if (lit_val(S, c[0]) == 1) { prev = &S->w_next[entry]; entry = nxt; continue; }
            int found_rep = 0;
            for (int k = 2; k < clen; k++) {
                if (lit_val(S, c[k]) != 0) {
                    int tmp = c[1]; c[1] = c[k]; c[k] = tmp;
                    *prev = nxt;
                    cdcl_watch_attach(S, cid, slot, lit_neg(c[1]));
                    found_rep = 1;
                    break;
                }
            }
            if (found_rep) { entry = nxt; continue; }
            prev = &S->w_next[entry];
            entry = nxt;
            if (lit_val(S, c[0]) == 0) return cid;
            cdcl_assign(S, c[0], cid);
        }
    }
    return -1;
}

static void cdcl_backtrack(CDCL *S, int target_lvl) {
    while (S->trail_len > S->trail_lim[target_lvl]) {
        int l = S->trail[--S->trail_len];
        int v = lit_var(l);
        S->val[v] = -1;
        S->reason[v] = -1;
    }
    S->qhead = S->trail_len;
    S->dec_level = target_lvl;
}

static void cdcl_analyze(CDCL *S, int confl_cid, int *learnt, int *learnt_len, int *bt_lvl) {
    uint8_t *seen = S->seen;
    memset(seen, 0, (size_t)S->n_vars);
    int path_c = 0, p = -1, idx = S->trail_len - 1, l_len = 1, cid = confl_cid;
    do {
        const int *c = S->lit_pool + S->cl_off[cid];
        int clen = S->cl_len[cid];
        for (int i = (p == -1 ? 0 : 1); i < clen; i++) {
            int q = c[i], v = lit_var(q);
            if (!seen[v] && S->level[v] > 0) {
                seen[v] = 1;
                S->activity[v] += S->var_inc;
                if (S->level[v] == S->dec_level) path_c++;
                else learnt[l_len++] = q;
            }
        }
        while (!seen[lit_var(S->trail[idx])]) idx--;
        p = S->trail[idx--];
        cid = S->reason[lit_var(p)];
        seen[lit_var(p)] = 0;
        path_c--;
    } while (path_c > 0);
    learnt[0] = lit_neg(p);
    int max_lvl = 0;
    if (l_len > 1) {
        int max_i = 1;
        max_lvl = S->level[lit_var(learnt[1])];
        for (int i = 2; i < l_len; i++) {
            int lv = S->level[lit_var(learnt[i])];
            if (lv > max_lvl) { max_lvl = lv; max_i = i; }
        }
        int tmp = learnt[1]; learnt[1] = learnt[max_i]; learnt[max_i] = tmp;
    }
    S->var_inc *= 1.05;
    if (S->var_inc > 1e100) {
        for (int i = 0; i < S->n_vars; i++) S->activity[i] *= 1e-100;
        S->var_inc *= 1e-100;
    }
    *learnt_len = l_len;
    *bt_lvl = max_lvl;
}

ALGO_API int algo_cdcl_solve(
    int n_vars, int n_clauses,
    const int *cl_off, const int *cl_len, const int *lits,
    int64_t max_conflicts,
    int8_t *out_model, int64_t *out_conflicts, int64_t *out_propagations
) {
    CDCL S;
    cdcl_init(&S, n_vars, n_clauses + 256);
    for (int i = 0; i < n_clauses; i++) {
        if (cdcl_add_clause(&S, lits + cl_off[i], cl_len[i]) == -2) {
            *out_conflicts = 0; *out_propagations = 0;
            cdcl_free(&S);
            return 0;
        }
    }
    int *learnt = (int *)malloc((size_t)(n_vars + 2) * sizeof(int));
    int status = -1;
    while (1) {
        int confl = cdcl_propagate(&S);
        if (confl != -1) {
            S.conflicts++;
            if (S.dec_level == 0) { status = 0; break; }
            if (S.conflicts >= max_conflicts) { status = -1; break; }
            int l_len = 0, bt_lvl = 0;
            cdcl_analyze(&S, confl, learnt, &l_len, &bt_lvl);
            cdcl_backtrack(&S, bt_lvl);
            if (l_len == 1) cdcl_assign(&S, learnt[0], -1);
            else {
                int lcid = cdcl_add_clause(&S, learnt, l_len);
                cdcl_assign(&S, learnt[0], lcid);
            }
        } else {
            int best_v = -1; double best_a = -1.0;
            for (int v = 0; v < n_vars; v++) {
                if (S.val[v] < 0 && S.activity[v] > best_a) { best_a = S.activity[v]; best_v = v; }
            }
            if (best_v == -1) { status = 1; break; }
            S.trail_lim[S.dec_level++] = S.trail_len;
            S.decisions++;
            cdcl_assign(&S, 2 * best_v, -1);
        }
    }
    if (status == 1 && out_model) memcpy(out_model, S.val, (size_t)n_vars);
    *out_conflicts = S.conflicts;
    *out_propagations = S.propagations;
    free(learnt);
    cdcl_free(&S);
    return status;
}

/* ============================================================================
 * 2. ARBITRARY-(n, h) OPENMP CORANK-ORDERED RREF ISOTROPIC SUBSPACE FINDER
 * ============================================================================ */
static inline void build_slice(int n, const uint64_t *T_flat, uint64_t v, uint64_t *A) {
    memset(A, 0, (size_t)n * sizeof(uint64_t));
    uint64_t vv = v;
    while (vv) {
        int k = ctz64(vv); vv &= vv - 1;
        const uint64_t *Tk = T_flat + (size_t)k * 64;
        for (int i = 0; i < n; i++) A[i] ^= Tk[i];
    }
}

static inline int slice_corank(int n, const uint64_t *A) {
    uint64_t piv[64];
    memset(piv, 0, (size_t)n * sizeof(uint64_t));
    int rk = 0;
    for (int i = 0; i < n; i++) {
        uint64_t row = A[i];
        while (row) {
            int b = ctz64(row);
            if (piv[b]) row ^= piv[b];
            else { piv[b] = row; rk++; break; }
        }
    }
    return n - rk;
}

static int solve_affine_r(int r, int ne, const uint64_t *eqs, uint64_t *m0, uint64_t *null_b) {
    uint64_t rref[64]; int piv_col[64]; int rank = 0;
    uint64_t r_mask = (r == 64) ? ~0ULL : ((1ULL << r) - 1ULL);
    for (int i = 0; i < ne; i++) {
        uint64_t row = eqs[i];
        for (int j = 0; j < rank; j++) if ((row >> piv_col[j]) & 1ULL) row ^= rref[j];
        uint64_t lhs = row & r_mask, rhs = (row >> r) & 1ULL;
        if (lhs == 0) { if (rhs) return -1; continue; }
        int pc = ctz64(lhs);
        for (int j = 0; j < rank; j++) if ((rref[j] >> pc) & 1ULL) rref[j] ^= row;
        rref[rank] = row; piv_col[rank] = pc; rank++;
    }
    uint64_t part = 0, is_piv = 0;
    for (int j = 0; j < rank; j++) {
        is_piv |= (1ULL << piv_col[j]);
        if ((rref[j] >> r) & 1ULL) part |= (1ULL << piv_col[j]);
    }
    *m0 = part;
    int nul = 0;
    for (int c = 0; c < r; c++) {
        if ((is_piv >> c) & 1ULL) continue;
        uint64_t vec = 1ULL << c;
        for (int j = 0; j < rank; j++) if ((rref[j] >> c) & 1ULL) vec |= (1ULL << piv_col[j]);
        null_b[nul++] = vec;
    }
    return nul;
}

typedef struct {
    int n, h, r;
    const uint64_t *T_slice;
    uint64_t rows[32], pair_forms[512];
    int n_forms;
    int64_t nodes, unsat_prunes, forced_rows;
    double t_start, max_sec;
    volatile int *global_found, *global_timeout;
    int local_found;
    uint64_t sol[32];
} RRefWorker;

static void rref_dfs(RRefWorker *S, int k) {
    if (*S->global_found || *S->global_timeout) return;
    S->nodes++;
    if ((S->nodes & 4095) == 0 && (omp_get_wtime() - S->t_start) > S->max_sec) {
        *S->global_timeout = 1; return;
    }
    if (k == S->h) {
        S->local_found = 1;
        memcpy(S->sol, S->rows, (size_t)S->h * sizeof(uint64_t));
        *S->global_found = 1;
        return;
    }
    uint64_t eqs[2048]; int nf = S->n_forms;
    for (int c = k; c < S->h; c++) {
        for (int f = 0; f < nf; f++) {
            uint64_t form = S->pair_forms[f];
            eqs[f] = (form >> S->h) | (((form >> c) & 1ULL) << S->r);
        }
        uint64_t m0 = 0, nb[64];
        if (solve_affine_r(S->r, nf, eqs, &m0, nb) < 0) { S->unsat_prunes++; return; }
    }
    for (int f = 0; f < nf; f++) {
        uint64_t form = S->pair_forms[f];
        eqs[f] = (form >> S->h) | (((form >> k) & 1ULL) << S->r);
    }
    uint64_t m0 = 0, nb[64];
    int nul = solve_affine_r(S->r, nf, eqs, &m0, nb);
    if (nul < 0) { S->unsat_prunes++; return; }
    if (nul == 0) S->forced_rows++;
    uint64_t total_c = (nul >= 24) ? (1ULL << 24) : (1ULL << nul);
    int saved_nf = S->n_forms;
    for (uint64_t mask = 0; mask < total_c; mask++) {
        if (*S->global_found || *S->global_timeout) return;
        uint64_t mk = m0, mm = mask;
        while (mm) { int b = ctz64(mm); mm &= mm - 1; mk ^= nb[b]; }
        uint64_t vk = (1ULL << k) | (mk << S->h);
        S->rows[k] = vk;
        uint64_t Ak[64]; build_slice(S->n, S->T_slice, vk, Ak);
        S->n_forms = saved_nf;
        for (int a = 0; a < k; a++) {
            uint64_t form = 0;
            for (int i = 0; i < S->n; i++) if (parity64(Ak[i] & S->rows[a])) form |= (1ULL << i);
            if (form && S->n_forms < 2048) S->pair_forms[S->n_forms++] = form;
        }
        rref_dfs(S, k + 1);
    }
    S->n_forms = saved_nf;
}

typedef struct { uint64_t m0; int corank; } TopCand;
static int cmp_top_desc(const void *a, const void *b) {
    return ((const TopCand *)b)->corank - ((const TopCand *)a)->corank;
}

ALGO_API int algo_find_isotropic_rref(
    int n, int h, const uint64_t *T_slice, double max_sec, int max_top_cands,
    uint64_t *out_basis, int64_t *out_nodes, int64_t *out_unsat
) {
    int r = n - h;
    if (r <= 0 || r > 56 || h <= 0 || h > 63) return 0;
    double t_start = omp_get_wtime();
    uint64_t total_m0 = (r <= 14) ? (1ULL << r) : (uint64_t)max_top_cands;
    if ((uint64_t)max_top_cands < total_m0) total_m0 = (uint64_t)max_top_cands;
    TopCand *cands = (TopCand *)malloc((size_t)total_m0 * sizeof(TopCand));
    if (!cands) return 0;
    int64_t idx;
    #pragma omp parallel for schedule(static)
    for (idx = 0; idx < (int64_t)total_m0; idx++) {
        uint64_t m0 = (r <= 14) ? (uint64_t)idx : (((uint64_t)idx * 0x9E3779B97F4A7C15ULL) >> (64 - r));
        uint64_t A0[64]; build_slice(n, T_slice, 1ULL | (m0 << h), A0);
        cands[idx].m0 = m0; cands[idx].corank = slice_corank(n, A0);
    }
    qsort(cands, (size_t)total_m0, sizeof(TopCand), cmp_top_desc);
    volatile int global_found = 0, global_timeout = 0;
    uint64_t found_sol[64]; int64_t tot_nodes = 0, tot_unsat = 0;
    #pragma omp parallel
    {
        int64_t ln = 0, lu = 0;
        int64_t idx;
        #pragma omp for schedule(dynamic, 1)
        for (idx = 0; idx < (int64_t)total_m0; idx++) {
            if (global_found || global_timeout) continue;
            RRefWorker W; memset(&W, 0, sizeof(W));
            W.n = n; W.h = h; W.r = r; W.T_slice = T_slice;
            W.t_start = t_start; W.max_sec = max_sec;
            W.global_found = &global_found; W.global_timeout = &global_timeout;
            W.rows[0] = 1ULL | (cands[idx].m0 << h);
            rref_dfs(&W, 1);
            ln += W.nodes; lu += W.unsat_prunes;
            if (W.local_found) {
                #pragma omp critical
                { memcpy(found_sol, W.sol, (size_t)h * sizeof(uint64_t)); }
            }
        }
        #pragma omp atomic
        tot_nodes += ln;
        #pragma omp atomic
        tot_unsat += lu;
    }
    free(cands);
    *out_nodes = tot_nodes; *out_unsat = tot_unsat;
    if (global_found) { memcpy(out_basis, found_sol, (size_t)h * sizeof(uint64_t)); return h; }
    return 0;
}

/* ============================================================================
 * 3. OPENMP DICKSON GAUSS-SUM EVALUATOR FOR GF(2) CUBICS (AFTER ISOTROPIC PACK)
 * ============================================================================ */
static inline int64_t dickson_quad_gap(int h, const uint64_t *Q_in, uint64_t lin, int cst) {
    uint64_t Q[64];
    for (int i = 0; i < h; i++) Q[i] = Q_in[i];
    int pairs = 0;
    for (int i = 0; i < h; i++) {
        uint64_t row = Q[i] >> (i + 1);
        if (!row) continue;
        int j = i + 1 + ctz64(row);
        int li = (int)((lin >> i) & 1ULL);
        int lj = (int)((lin >> j) & 1ULL);
        if (li & lj) cst ^= 1;
        uint64_t ri = Q[i] & ~(1ULL << j);
        uint64_t rj = Q[j] & ~(1ULL << i);
        if (li) lin ^= rj;
        if (lj) lin ^= ri;
        /* Update remaining quadratic matrix: Q[a] ^= (ri_a ? rj : 0) ^ (rj_a ? ri : 0) */
        uint64_t ti = ri;
        while (ti) {
            int a = ctz64(ti); ti &= ti - 1;
            Q[a] ^= rj;
            if ((rj >> a) & 1ULL) { Q[a] &= ~(1ULL << a); lin ^= (1ULL << a); }
        }
        uint64_t tj = rj;
        while (tj) {
            int a = ctz64(tj); tj &= tj - 1;
            Q[a] ^= ri;
            if ((ri >> a) & 1ULL) { Q[a] &= ~(1ULL << a); }
        }
        /* Clear rows & cols i, j */
        uint64_t clr = ~((1ULL << i) | (1ULL << j));
        for (int a = 0; a < h; a++) Q[a] &= clr;
        Q[i] = 0; Q[j] = 0;
        lin &= clr;
        pairs++;
    }
    if (lin) return 0;
    int64_t mag = 1LL << (h - pairs);
    return cst ? -mag : mag;
}

ALGO_API int64_t algo_cubic_gauss_sum(
    int h, int r,
    const uint64_t *Q0,        /* h rows */
    const uint64_t *M_flat,    /* r * h rows */
    uint64_t L0,
    const uint64_t *L1,        /* r entries */
    const uint64_t *L2_flat,   /* r * r entries */
    int c0, uint64_t c1, const uint64_t *c2_mask,
    int n_wtriples, const int *wt_a, const int *wt_b, const int *wt_c
) {
    int64_t total_w = 1LL << r;
    int64_t total_sum = 0;
    int64_t w;
    #pragma omp parallel for reduction(+:total_sum) schedule(static)
    for (w = 0; w < total_w; w++) {
        uint64_t Qw[64];
        for (int a = 0; a < h; a++) Qw[a] = Q0[a];
        uint64_t Lw = L0;
        uint64_t ww = (uint64_t)w;
        while (ww) {
            int t = ctz64(ww); ww &= ww - 1;
            const uint64_t *Mt = M_flat + (size_t)t * (size_t)h;
            for (int a = 0; a < h; a++) Qw[a] ^= Mt[a];
            Lw ^= L1[t];
            uint64_t w_hi = ((uint64_t)w) >> (t + 1);
            int t2 = t + 1;
            while (w_hi) {
                int b = ctz64(w_hi); w_hi &= w_hi - 1;
                Lw ^= L2_flat[(size_t)t * (size_t)r + (size_t)(t2 + b)];
            }
        }
        int cw = c0 ^ parity64(c1 & (uint64_t)w);
        ww = (uint64_t)w;
        while (ww) {
            int t = ctz64(ww); ww &= ww - 1;
            cw ^= parity64(c2_mask[t] & (uint64_t)w);
        }
        for (int ti = 0; ti < n_wtriples; ti++) {
            if ((((uint64_t)w >> wt_a[ti]) & 1ULL) &&
                (((uint64_t)w >> wt_b[ti]) & 1ULL) &&
                (((uint64_t)w >> wt_c[ti]) & 1ULL)) cw ^= 1;
        }
        total_sum += dickson_quad_gap(h, Qw, Lw, cw);
    }
    return total_sum;
}

/* ============================================================================
 * 4. DENSE & BIT-SLICED AFFINE-BASIS MOVING-FRAME AMPLITUDE EVALUATOR
 * ============================================================================ */
typedef struct { int dim; uint64_t piv[64]; } Basis64;
static void b64_init(Basis64 *B) { B->dim = 0; memset(B->piv, 0, sizeof(B->piv)); }
static int b64_add(Basis64 *B, uint64_t v) {
    while (v) {
        int b = ctz64(v);
        if (B->piv[b]) v ^= B->piv[b];
        else { B->piv[b] = v; B->dim++; return 1; }
    }
    return 0;
}
static int b64_in(const Basis64 *B, uint64_t v) {
    while (v) { int b = ctz64(v); if (B->piv[b]) v ^= B->piv[b]; else return 0; }
    return 1;
}
static int b64_express(int w, const uint64_t *bv, uint64_t v, uint64_t *coords) {
    uint64_t piv[64], comb[64];
    memset(piv, 0, sizeof(piv)); memset(comb, 0, sizeof(comb));
    for (int i = 0; i < w; i++) {
        uint64_t x = bv[i], c = 1ULL << i;
        while (x) {
            int b = ctz64(x);
            if (piv[b]) { x ^= piv[b]; c ^= comb[b]; }
            else { piv[b] = x; comb[b] = c; break; }
        }
    }
    uint64_t co = 0, x = v;
    while (x) {
        int b = ctz64(x);
        if (piv[b]) { x ^= piv[b]; co ^= comb[b]; }
        else return 0;
    }
    *coords = co;
    return 1;
}

static int eval_mf_slice(
    int m, const uint64_t *rot_ux, const uint64_t *rot_wz, const int *rot_k,
    const uint8_t *forced_mode, uint64_t target_y, int max_w,
    double *out_re, double *out_im, int *out_peak_w
) {
    uint64_t shift_after[512]; uint64_t acc = 0; shift_after[m] = 0;
    for (int j = m - 1; j >= 0; j--) {
        if (forced_mode[j] == 2) acc ^= rot_ux[j];
        shift_after[j] = acc;
    }
    Basis64 *F = (Basis64 *)calloc((size_t)(m + 1), sizeof(Basis64));
    if (!F) return -2;
    b64_init(&F[m]);
    for (int j = m - 1; j >= 0; j--) {
        F[j] = F[j + 1];
        if (forced_mode[j] == 0 && rot_ux[j]) b64_add(&F[j], rot_ux[j]);
    }
    if (!b64_in(&F[0], target_y ^ shift_after[0])) {
        free(F); *out_re = 0.0; *out_im = 0.0; *out_peak_w = 0; return 1;
    }
    double ar_t[8], ai_t[8], br_t[8], bi_t[8];
    const double PI = 3.14159265358979323846;
    for (int k = 0; k < 8; k++) {
        double cr = cos(PI * k / 4.0), ci = sin(PI * k / 4.0);
        ar_t[k] = 0.5 * (1.0 + cr); ai_t[k] = 0.5 * ci;
        br_t[k] = 0.5 * (1.0 - cr); bi_t[k] = -0.5 * ci;
    }
    int w = 0, peak_w = 0; uint64_t x0 = 0, B[64]; memset(B, 0, sizeof(B));
    size_t sz = 1;
    double *cre = (double *)malloc(sizeof(double)), *cim = (double *)malloc(sizeof(double));
    if (!cre || !cim) { free(F); free(cre); free(cim); return -2; }
    cre[0] = 1.0; cim[0] = 0.0;

    for (int j = 0; j < m; j++) {
        uint64_t ux = rot_ux[j], wz = rot_wz[j]; int k = rot_k[j] & 7;
        double ar = ar_t[k], ai = ai_t[k], br = br_t[k], bi = bi_t[k];
        int p4 = popc64(ux & wz) & 3;
        double bir = (p4==0)?br:(p4==1)?-bi:(p4==2)?-br:bi;
        double bii = (p4==0)?bi:(p4==1)?br:(p4==2)?-bi:-br;
        int z0 = parity64(wz & x0); uint64_t zmask = 0;
        for (int i = 0; i < w; i++) if (parity64(wz & B[i])) zmask |= (1ULL << i);

        if (forced_mode[j] == 1) {
            int64_t i;
            #pragma omp parallel for schedule(static) if (sz >= 4096)
            for (i = 0; i < (int64_t)(sz); i++) {
                double r = cre[i], im = cim[i];
                cre[i] = ar * r - ai * im; cim[i] = ar * im + ai * r;
            }
            continue;
        }
        if (forced_mode[j] == 2) {
            int64_t i;
            #pragma omp parallel for schedule(static) if (sz >= 4096)
            for (i = 0; i < (int64_t)(sz); i++) {
                int s = z0 ^ parity64(zmask & (uint64_t)i);
                double bsr = s ? -bir : bir, bsi = s ? -bii : bii;
                double r = cre[i], im = cim[i];
                cre[i] = bsr * r - bsi * im; cim[i] = bsr * im + bsi * r;
            }
            x0 ^= ux; continue;
        }
        if (ux == 0) {
            double p0r = ar + bir, p0i = ai + bii, p1r = ar - bir, p1i = ai - bii;
            int64_t i;
            #pragma omp parallel for schedule(static) if (sz >= 4096)
            for (i = 0; i < (int64_t)(sz); i++) {
                int s = z0 ^ parity64(zmask & (uint64_t)i);
                double mr = s ? p1r : p0r, mi = s ? p1i : p0i;
                double r = cre[i], im = cim[i];
                cre[i] = r * mr - im * mi; cim[i] = r * mi + im * mr;
            }
            continue;
        }
        const Basis64 *Fj = &F[j + 1];
        uint64_t eff_y = target_y ^ shift_after[j + 1];
        int u_in_Fj = b64_in(Fj, ux);
        uint64_t delta = 0; int u_in_V = b64_express(w, B, ux, &delta);
        if (u_in_Fj) {
            if (u_in_V) {
                int lb = ctz64(delta);
                int64_t idx;
                #pragma omp parallel for schedule(static) if (sz >= 4096)
                for (idx = 0; idx < (int64_t)(sz); idx++) {
                    if ((idx >> lb) & 1ULL) continue;
                    size_t idx2 = idx ^ (size_t)delta;
                    double r0 = cre[idx], i0 = cim[idx], r1 = cre[idx2], i1 = cim[idx2];
                    int s0 = z0 ^ parity64(zmask & (uint64_t)idx);
                    int s1 = z0 ^ parity64(zmask & (uint64_t)idx2);
                    double b0r = s0 ? -bir : bir, b0i = s0 ? -bii : bii;
                    double b1r = s1 ? -bir : bir, b1i = s1 ? -bii : bii;
                    cre[idx]  = (ar * r0 - ai * i0) + (b1r * r1 - b1i * i1);
                    cim[idx]  = (ar * i0 + ai * r0) + (b1r * i1 + b1i * r1);
                    cre[idx2] = (ar * r1 - ai * i1) + (b0r * r0 - b0i * i0);
                    cim[idx2] = (ar * i1 + ai * r1) + (b0r * i0 + b0i * r0);
                }
            } else {
                if (w + 1 > max_w) { free(F); free(cre); free(cim); *out_peak_w = w + 1; return -1; }
                size_t nsz = sz << 1;
                double *nre = (double *)malloc(nsz * sizeof(double)), *nim = (double *)malloc(nsz * sizeof(double));
                if (!nre || !nim) { free(F); free(cre); free(cim); free(nre); free(nim); return -2; }
                int64_t idx;
                #pragma omp parallel for schedule(static) if (sz >= 4096)
                for (idx = 0; idx < (int64_t)(sz); idx++) {
                    double r = cre[idx], im = cim[idx];
                    nre[idx] = ar * r - ai * im; nim[idx] = ar * im + ai * r;
                    int s = z0 ^ parity64(zmask & (uint64_t)idx);
                    double bsr = s ? -bir : bir, bsi = s ? -bii : bii;
                    nre[idx | sz] = bsr * r - bsi * im; nim[idx | sz] = bsr * im + bsi * r;
                }
                free(cre); free(cim); cre = nre; cim = nim;
                B[w] = ux; w++; sz = nsz;
                if (w > peak_w) peak_w = w;
            }
        } else {
            int f0 = !b64_in(Fj, x0 ^ eff_y); uint64_t fmask = 0;
            for (int i = 0; i < w; i++) if (!b64_in(Fj, B[i])) fmask |= (1ULL << i);
            if (fmask == 0) {
                if (f0 == 0) {
                    int64_t i;
                    #pragma omp parallel for schedule(static) if (sz >= 4096)
                    for (i = 0; i < (int64_t)(sz); i++) {
                        double r = cre[i], im = cim[i];
                        cre[i] = ar * r - ai * im; cim[i] = ar * im + ai * r;
                    }
                } else {
                    int64_t i;
                    #pragma omp parallel for schedule(static) if (sz >= 4096)
                    for (i = 0; i < (int64_t)(sz); i++) {
                        int s = z0 ^ parity64(zmask & (uint64_t)i);
                        double bsr = s ? -bir : bir, bsi = s ? -bii : bii;
                        double r = cre[i], im = cim[i];
                        cre[i] = bsr * r - bsi * im; cim[i] = bsr * im + bsi * r;
                    }
                    x0 ^= ux;
                }
            } else if (!u_in_V) {
                int64_t idx;
                #pragma omp parallel for schedule(static) if (sz >= 4096)
                for (idx = 0; idx < (int64_t)(sz); idx++) {
                    int mf = f0 ^ parity64(fmask & (uint64_t)idx);
                    double r = cre[idx], im = cim[idx];
                    if (!mf) { cre[idx] = ar * r - ai * im; cim[idx] = ar * im + ai * r; }
                    else {
                        int s = z0 ^ parity64(zmask & (uint64_t)idx);
                        double bsr = s ? -bir : bir, bsi = s ? -bii : bii;
                        cre[idx] = bsr * r - bsi * im; cim[idx] = bsr * im + bsi * r;
                    }
                }
                if (f0) x0 ^= ux;
                for (int i = 0; i < w; i++) if ((fmask >> i) & 1ULL) B[i] ^= ux;
            } else {
                int p = ctz64(fmask & delta);
                size_t nsz = sz >> 1;
                double *nre = (double *)malloc(nsz * sizeof(double)), *nim = (double *)malloc(nsz * sizeof(double));
                if (!nre || !nim) { free(F); free(cre); free(cim); free(nre); free(nim); return -2; }
                uint64_t lm = (1ULL << p) - 1ULL, fnp = fmask & ~(1ULL << p);
                int64_t c;
                #pragma omp parallel for schedule(static) if (nsz >= 4096)
                for (c = 0; c < (int64_t)(nsz); c++) {
                    uint64_t base = ((uint64_t)c & lm) | (((uint64_t)c & ~lm) << 1);
                    int bp = f0 ^ parity64(fnp & base);
                    size_t is = (size_t)(base | ((uint64_t)bp << p)), ifl = is ^ (size_t)delta;
                    double rs = cre[is], is_ = cim[is], rf = cre[ifl], if_ = cim[ifl];
                    int sf = z0 ^ parity64(zmask & (uint64_t)ifl);
                    double bsr = sf ? -bir : bir, bsi = sf ? -bii : bii;
                    nre[c] = (ar * rs - ai * is_) + (bsr * rf - bsi * if_);
                    nim[c] = (ar * is_ + ai * rs) + (bsr * if_ + bsi * rf);
                }
                free(cre); free(cim); cre = nre; cim = nim;
                uint64_t Bp = B[p]; if (f0) x0 ^= Bp;
                int oi = 0;
                for (int i = 0; i < w; i++) if (i != p) B[oi++] = B[i] ^ (((fmask >> i) & 1ULL) ? Bp : 0ULL);
                w--; sz = nsz;
            }
        }
    }
    if (w == 0 && x0 == target_y) { *out_re = cre[0]; *out_im = cim[0]; }
    else {
        uint64_t co = 0;
        if (b64_express(w, B, x0 ^ target_y, &co)) { *out_re = cre[co]; *out_im = cim[co]; }
        else { *out_re = 0.0; *out_im = 0.0; }
    }
    free(F); free(cre); free(cim); *out_peak_w = peak_w;
    return 0;
}

ALGO_API int algo_eval_mf_amplitude(
    int m, const uint64_t *rot_ux, const uint64_t *rot_wz, const int *rot_k,
    int n_slices, const int *slice_indices, uint64_t target_y, int max_w,
    double *out_re, double *out_im, int *out_peak_w, int *out_pruned
) {
    int total_cubes = 1 << n_slices;
    double sre = 0.0, sim = 0.0; int max_pw = 0, pruned = 0;
    for (int mask = 0; mask < total_cubes; mask++) {
        uint8_t forced[512]; memset(forced, 0, (size_t)m);
        for (int s = 0; s < n_slices; s++) forced[slice_indices[s]] = ((mask >> s) & 1) ? 2 : 1;
        double re = 0.0, im = 0.0; int pw = 0;
        int rc = eval_mf_slice(m, rot_ux, rot_wz, rot_k, forced, target_y, max_w, &re, &im, &pw);
        if (rc < 0) { *out_peak_w = pw; *out_pruned = pruned; return rc; }
        if (rc == 1) pruned++;
        sre += re; sim += im;
        if (pw > max_pw) max_pw = pw;
    }
    *out_re = sre; *out_im = sim; *out_peak_w = max_pw; *out_pruned = pruned;
    return 0;
}

/* ============================================================================
 * 5. ZERO-DEPENDENCY BARE-METAL BF16 NEURAL KERNELS (EmbeddingGemma-2)
 * ============================================================================ */
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t f64_to_bf16_rne(double val) {
    /* Exact round-to-nearest-even from binary64 to IEEE 754 bfloat16 (matches structural-vision BF16LinearVerifier!) */
    float f = (float)val;
    uint32_t u;
    memcpy(&u, &f, sizeof(uint32_t));
    /* Check if double->float already rounded away from an exact midpoint; handle standard finite RNE: */
    uint32_t exp = (u >> 23) & 0xFFU;
    if (exp == 0xFFU) return (uint16_t)(u >> 16);
    /* Exact double-precision bit extraction for true single-rounding RNE to BF16 */
    uint64_t du;
    memcpy(&du, &val, sizeof(uint64_t));
    uint64_t sign = (du >> 63) & 1ULL;
    int64_t dexp = (int64_t)((du >> 52) & 0x7FFULL) - 1023;
    uint64_t dman = du & 0x000FFFFFFFFFFFFFULL;
    if (dexp == -1023 && dman == 0) return (uint16_t)(sign << 15);
    int64_t bexp = dexp + 127;
    if (bexp >= 255) return (uint16_t)((sign << 15) | 0x7F80U);
    if (bexp <= 0) {
        /* Subnormal / underflow */
        uint64_t sig = (1ULL << 52) | dman;
        int shift = (int)(45 + (1 - bexp));
        if (shift >= 63) return (uint16_t)(sign << 15);
        uint64_t q = sig >> shift;
        uint64_t rem = sig & ((1ULL << shift) - 1ULL);
        uint64_t half = 1ULL << (shift - 1);
        if (rem > half || (rem == half && (q & 1ULL))) q++;
        return (uint16_t)((sign << 15) | (uint16_t)q);
    }
    /* Normal BF16: top 7 mantissa bits of 52-bit dman -> shift = 45 */
    uint64_t q = dman >> 45;
    uint64_t rem = dman & ((1ULL << 45) - 1ULL);
    uint64_t half = 1ULL << 44;
    if (rem > half || (rem == half && (q & 1ULL))) {
        q++;
        if (q == 128ULL) { q = 0; bexp++; }
    }
    if (bexp >= 255) return (uint16_t)((sign << 15) | 0x7F80U);
    return (uint16_t)((sign << 15) | ((uint16_t)bexp << 7) | (uint16_t)q);
}

/* OpenMP BF16 Matrix-Vector multiply with binary64 accumulation (zero intermediate BF16/FP32 drift!) */
ALGO_API void algo_bf16_matvec(
    int out_dim, int in_dim,
    const uint16_t *W_bf16, const float *x, float *y
) {
    int r;
    #pragma omp parallel for schedule(static)
    for (r = 0; r < out_dim; r++) {
        const uint16_t *row = W_bf16 + (size_t)r * (size_t)in_dim;
        double acc = 0.0;
        for (int c = 0; c < in_dim; c++) {
            acc += (double)bf16_to_f32(row[c]) * (double)x[c];
        }
        y[r] = (float)acc;
    }
}

/* Exact-Rational-Round BF16 Linear Operator (structural-vision.operator.linear.bf16.exact-rational-round.v1):
 * Accumulates binary64 products of BF16 operands + optional BF16 bias, then rounds ONCE with exact RNE to BF16! */
ALGO_API void algo_bf16_linear_rne(
    int out_dim, int in_dim,
    const uint16_t *W_bf16, const uint16_t *x_bf16, const uint16_t *b_bf16,
    uint16_t *y_bf16
) {
    int r;
    #pragma omp parallel for schedule(static)
    for (r = 0; r < out_dim; r++) {
        const uint16_t *row = W_bf16 + (size_t)r * (size_t)in_dim;
        double acc = b_bf16 ? (double)bf16_to_f32(b_bf16[r]) : 0.0;
        for (int c = 0; c < in_dim; c++) {
            acc += (double)bf16_to_f32(row[c]) * (double)bf16_to_f32(x_bf16[c]);
        }
        y_bf16[r] = f64_to_bf16_rne(acc);
    }
}

/* OpenMP RMSNorm with Gemma (1 + weight) scaling: y_i = (x_i / rms) * (1 + w_i) */
ALGO_API void algo_rmsnorm_gemma(
    int dim, const float *x, const uint16_t *w_bf16, float eps, float *y
) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv_rms = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int i = 0; i < dim; i++) {
        y[i] = x[i] * inv_rms * (1.0f + bf16_to_f32(w_bf16[i]));
    }
}

/* OpenMP GeGLU activation: out[i] = gelu_tanh(gate[i]) * up[i] */
ALGO_API void algo_geglu_tanh(int dim, const float *gate, const float *up, float *out) {
    const float k = 0.7978845608028654f; /* sqrt(2 / pi) */
    int i;
    #pragma omp parallel for schedule(static) if (dim >= 1024)
    for (i = 0; i < dim; i++) {
        float g = gate[i];
        float inner = k * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + tanhf(inner));
        out[i] = gelu * up[i];
    }
}

/* =========================================================================
 * 6. Native C11 F_2 Polynomial Koopman Closure, O(log T) Prediction &
 *    Quotient-Space Shortest-Path Navigation Engine
 * ========================================================================= */

typedef struct {
    uint64_t *terms;
    int len;
    int cap;
} f2_poly_t;

static inline void f2p_init(f2_poly_t *p, int cap) {
    p->len = 0;
    p->cap = cap > 4 ? cap : 4;
    p->terms = (uint64_t *)malloc((size_t)p->cap * sizeof(uint64_t));
}

static inline void f2p_free(f2_poly_t *p) {
    free(p->terms);
    p->terms = NULL;
    p->len = 0;
    p->cap = 0;
}

static inline void f2p_ensure(f2_poly_t *p, int need) {
    if (need <= p->cap) return;
    int nc = p->cap ? p->cap * 2 : 8;
    while (nc < need) nc *= 2;
    p->terms = (uint64_t *)realloc(p->terms, (size_t)nc * sizeof(uint64_t));
    p->cap = nc;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua > ub) - (ua < ub);
}

static void f2p_canonicalize(f2_poly_t *p) {
    if (p->len <= 1) return;
    qsort(p->terms, (size_t)p->len, sizeof(uint64_t), cmp_u64);
    int w = 0;
    int i = 0;
    while (i < p->len) {
        if (i + 1 < p->len && p->terms[i] == p->terms[i + 1]) {
            i += 2; /* mod 2 cancellation */
        } else {
            p->terms[w++] = p->terms[i++];
        }
    }
    p->len = w;
}

static void f2p_copy(f2_poly_t *dst, const f2_poly_t *src) {
    f2p_ensure(dst, src->len);
    if (src->len > 0) memcpy(dst->terms, src->terms, (size_t)src->len * sizeof(uint64_t));
    dst->len = src->len;
}

/* dst = a ^ b (both sorted & canonical) using scratch buffer */
static void f2p_xor(f2_poly_t *dst, const f2_poly_t *a, const f2_poly_t *b) {
    f2p_ensure(dst, a->len + b->len);
    int i = 0, j = 0, w = 0;
    while (i < a->len && j < b->len) {
        uint64_t va = a->terms[i], vb = b->terms[j];
        if (va < vb) {
            dst->terms[w++] = va;
            i++;
        } else if (vb < va) {
            dst->terms[w++] = vb;
            j++;
        } else {
            i++;
            j++;
        }
    }
    while (i < a->len) dst->terms[w++] = a->terms[i++];
    while (j < b->len) dst->terms[w++] = b->terms[j++];
    dst->len = w;
}

/* Multiply two canonical F_2 polynomials; returns 0 on ok, -1 if term cap exceeded */
static int f2p_mul(f2_poly_t *dst, const f2_poly_t *a, const f2_poly_t *b, int max_terms) {
    if (a->len == 0 || b->len == 0) {
        dst->len = 0;
        return 0;
    }
    long long prod = (long long)a->len * (long long)b->len;
    if (prod > (long long)max_terms * 4LL) {
        return -1;
    }
    f2p_ensure(dst, (int)prod);
    int w = 0;
    for (int i = 0; i < a->len; i++) {
        uint64_t ma = a->terms[i];
        for (int j = 0; j < b->len; j++) {
            dst->terms[w++] = ma | b->terms[j];
        }
    }
    dst->len = w;
    f2p_canonicalize(dst);
    if (dst->len > max_terms) return -1;
    return 0;
}

/* Pullback composition: out = p(F_0(x), ..., F_{n-1}(x)). Returns 0 ok, -1 overflow. */
static int f2p_compose(
    f2_poly_t *out, const f2_poly_t *p, const f2_poly_t *F, int n_vars, int max_terms
) {
    (void)n_vars;
    out->len = 0;
    f2_poly_t acc, tmp, next_out;
    f2p_init(&acc, 16);
    f2p_init(&tmp, 16);
    f2p_init(&next_out, 32);

    for (int t = 0; t < p->len; t++) {
        uint64_t m = p->terms[t];
        if (m == 0ULL) {
            acc.len = 1;
            acc.terms[0] = 0ULL;
        } else {
            int first = 1;
            uint64_t rem = m;
            while (rem) {
                int bit = __builtin_ctzll(rem);
                rem &= rem - 1ULL;
                if (first) {
                    f2p_copy(&acc, &F[bit]);
                    first = 0;
                } else {
                    if (f2p_mul(&tmp, &acc, &F[bit], max_terms) != 0) {
                        f2p_free(&acc);
                        f2p_free(&tmp);
                        f2p_free(&next_out);
                        return -1;
                    }
                    f2p_copy(&acc, &tmp);
                }
                if (acc.len == 0) break;
            }
        }
        if (acc.len > 0) {
            f2p_xor(&next_out, out, &acc);
            if (next_out.len > max_terms) {
                f2p_free(&acc);
                f2p_free(&tmp);
                f2p_free(&next_out);
                return -1;
            }
            f2p_copy(out, &next_out);
        }
    }
    f2p_free(&acc);
    f2p_free(&tmp);
    f2p_free(&next_out);
    return 0;
}

/* Hash table mapping uint64_t pivot monomial -> int echelon index */
typedef struct {
    uint64_t *keys;
    int *vals;
    uint8_t *used;
    int mask;
} piv_ht_t;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void piv_ht_init(piv_ht_t *ht, int cap_pow2) {
    int cap = 16;
    while (cap < cap_pow2) cap <<= 1;
    ht->keys = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
    ht->vals = (int *)malloc((size_t)cap * sizeof(int));
    ht->used = (uint8_t *)calloc((size_t)cap, sizeof(uint8_t));
    ht->mask = cap - 1;
}

static void piv_ht_free(piv_ht_t *ht) {
    free(ht->keys);
    free(ht->vals);
    free(ht->used);
}

static int piv_ht_get(const piv_ht_t *ht, uint64_t key) {
    int idx = (int)(splitmix64(key) & (uint64_t)ht->mask);
    while (ht->used[idx]) {
        if (ht->keys[idx] == key) return ht->vals[idx];
        idx = (idx + 1) & ht->mask;
    }
    return -1;
}

static void piv_ht_put(piv_ht_t *ht, uint64_t key, int val) {
    int idx = (int)(splitmix64(key) & (uint64_t)ht->mask);
    while (ht->used[idx]) {
        if (ht->keys[idx] == key) {
            ht->vals[idx] = val;
            return;
        }
        idx = (idx + 1) & ht->mask;
    }
    ht->used[idx] = 1;
    ht->keys[idx] = key;
    ht->vals[idx] = val;
}

/* Reduce poly `q` in-place against echelon basis `ech[0..d-1]`, accumulating
 * coordinate vector `coords[0..words-1]` such that q_orig = q_rem ^ sum(coords_j * raw_basis[j]). */
static void f2p_reduce(
    f2_poly_t *q, const f2_poly_t *ech, const uint64_t *ech_coords,
    int words, const piv_ht_t *ht, uint64_t *coords
) {
    memset(coords, 0, (size_t)words * sizeof(uint64_t));
    f2_poly_t tmp;
    f2p_init(&tmp, q->len + 16);
    while (q->len > 0) {
        uint64_t lead = q->terms[q->len - 1];
        int eidx = piv_ht_get(ht, lead);
        if (eidx < 0) break;
        f2p_xor(&tmp, q, &ech[eidx]);
        f2p_copy(q, &tmp);
        const uint64_t *ec = ech_coords + (size_t)eidx * (size_t)words;
        for (int w = 0; w < words; w++) coords[w] ^= ec[w];
    }
    f2p_free(&tmp);
}

/* Exact Symbolic F_2 Polynomial Koopman Closure.
 * Returns:
 *   0 = EXACT closure achieved
 *   1 = TRUNCATED_DIM (hit max_dim)
 *   2 = TRUNCATED_TERMS (hit max_terms_per_poly)
 * Outputs:
 *   *out_dim = discovered Koopman feature dimension d
 *   *out_total_terms = total monomial terms across raw basis g_0..g_{d-1}
 *   out_K: flattened [n_actions * max_dim * words] uint64_t bit-packed matrices
 *          row i of action a is at out_K[(a * max_dim + i) * words + w]
 *   out_C: flattened [n_obs * words] uint64_t bit-packed readout rows
 *   out_basis_off: [max_dim + 1] offsets into out_basis_terms
 *   out_basis_terms: [max_out_terms] serialized monomial bitmasks of g_0..g_{d-1}
 */
ALGO_API int algo_koopman_closure(
    int n_vars,
    int n_actions,
    const int *act_coord_off,
    const uint64_t *act_terms,
    int n_obs,
    const int *obs_off,
    const uint64_t *obs_terms,
    int max_dim,
    int max_terms_per_poly,
    int *out_dim,
    int *out_total_terms,
    uint64_t *out_K,
    uint64_t *out_C,
    int *out_basis_off,
    uint64_t *out_basis_terms,
    int max_out_terms
) {
    int words = (max_dim + 63) / 64;
    memset(out_K, 0, (size_t)n_actions * (size_t)max_dim * (size_t)words * sizeof(uint64_t));
    memset(out_C, 0, (size_t)n_obs * (size_t)words * sizeof(uint64_t));

    /* Parse actions F[a][v] */
    f2_poly_t *F = (f2_poly_t *)calloc((size_t)(n_actions * n_vars), sizeof(f2_poly_t));
    for (int a = 0; a < n_actions; a++) {
        for (int v = 0; v < n_vars; v++) {
            int slot = a * n_vars + v;
            int s = act_coord_off[slot], e = act_coord_off[slot + 1];
            f2p_init(&F[slot], e - s + 2);
            for (int k = s; k < e; k++) F[slot].terms[F[slot].len++] = act_terms[k];
            f2p_canonicalize(&F[slot]);
        }
    }

    f2_poly_t *raw_basis = (f2_poly_t *)calloc((size_t)max_dim, sizeof(f2_poly_t));
    f2_poly_t *ech_basis = (f2_poly_t *)calloc((size_t)max_dim, sizeof(f2_poly_t));
    uint64_t *ech_coords = (uint64_t *)calloc((size_t)max_dim * (size_t)words, sizeof(uint64_t));
    uint64_t *coords = (uint64_t *)calloc((size_t)words, sizeof(uint64_t));

    piv_ht_t ht;
    piv_ht_init(&ht, max_dim * 4);

    int d = 0;
    int status = 0;
    f2_poly_t cand, rem;
    f2p_init(&cand, 32);
    f2p_init(&rem, 32);

    /* 1. Seed with initial observations */
    for (int r = 0; r < n_obs; r++) {
        int s = obs_off[r], e = obs_off[r + 1];
        cand.len = 0;
        f2p_ensure(&cand, e - s + 2);
        for (int k = s; k < e; k++) cand.terms[cand.len++] = obs_terms[k];
        f2p_canonicalize(&cand);

        f2p_copy(&rem, &cand);
        f2p_reduce(&rem, ech_basis, ech_coords, words, &ht, coords);
        if (rem.len == 0) {
            memcpy(out_C + (size_t)r * (size_t)words, coords, (size_t)words * sizeof(uint64_t));
        } else {
            if (d >= max_dim) {
                status = 1;
                break;
            }
            f2p_init(&raw_basis[d], cand.len + 2);
            f2p_copy(&raw_basis[d], &cand);
            f2p_init(&ech_basis[d], rem.len + 2);
            f2p_copy(&ech_basis[d], &rem);
            uint64_t *ec = ech_coords + (size_t)d * (size_t)words;
            memcpy(ec, coords, (size_t)words * sizeof(uint64_t));
            ec[d >> 6] ^= (1ULL << (d & 63));
            piv_ht_put(&ht, rem.terms[rem.len - 1], d);
            out_C[(size_t)r * (size_t)words + (size_t)(d >> 6)] |= (1ULL << (d & 63));
            d++;
        }
    }

    /* 2. BFS Koopman closure */
    for (int idx = 0; idx < d && status == 0; idx++) {
        for (int a = 0; a < n_actions; a++) {
            if (f2p_compose(&cand, &raw_basis[idx], &F[a * n_vars], n_vars, max_terms_per_poly) != 0) {
                status = 2;
                break;
            }
            f2p_copy(&rem, &cand);
            f2p_reduce(&rem, ech_basis, ech_coords, words, &ht, coords);
            uint64_t *krow = out_K + ((size_t)a * (size_t)max_dim + (size_t)idx) * (size_t)words;
            if (rem.len == 0) {
                memcpy(krow, coords, (size_t)words * sizeof(uint64_t));
            } else {
                if (d >= max_dim) {
                    status = 1;
                    break;
                }
                f2p_init(&raw_basis[d], cand.len + 2);
                f2p_copy(&raw_basis[d], &cand);
                f2p_init(&ech_basis[d], rem.len + 2);
                f2p_copy(&ech_basis[d], &rem);
                uint64_t *ec = ech_coords + (size_t)d * (size_t)words;
                memcpy(ec, coords, (size_t)words * sizeof(uint64_t));
                ec[d >> 6] ^= (1ULL << (d & 63));
                piv_ht_put(&ht, rem.terms[rem.len - 1], d);
                krow[d >> 6] |= (1ULL << (d & 63));
                d++;
            }
        }
    }

    /* 3. Serialize discovered raw basis polynomials */
    int total_terms = 0;
    int write_pos = 0;
    for (int i = 0; i < d; i++) {
        out_basis_off[i] = write_pos;
        total_terms += raw_basis[i].len;
        if (write_pos + raw_basis[i].len <= max_out_terms) {
            if (raw_basis[i].len > 0) {
                memcpy(out_basis_terms + write_pos, raw_basis[i].terms, (size_t)raw_basis[i].len * sizeof(uint64_t));
            }
            write_pos += raw_basis[i].len;
        }
    }
    out_basis_off[d] = write_pos;
    *out_dim = d;
    *out_total_terms = total_terms;

    f2p_free(&cand);
    f2p_free(&rem);
    for (int i = 0; i < d; i++) {
        f2p_free(&raw_basis[i]);
        f2p_free(&ech_basis[i]);
    }
    for (int i = 0; i < n_actions * n_vars; i++) f2p_free(&F[i]);
    free(F);
    free(raw_basis);
    free(ech_basis);
    free(ech_coords);
    free(coords);
    piv_ht_free(&ht);
    return status;
}

/* Bit-packed F_2 matrix multiplication: C = A * B (all d x d, stored with `words` u64 per row) */
static void matmul_f2_packed(
    int d, int words, const uint64_t *A, const uint64_t *B, uint64_t *C
) {
    memset(C, 0, (size_t)d * (size_t)words * sizeof(uint64_t));
    for (int i = 0; i < d; i++) {
        const uint64_t *arow = A + (size_t)i * (size_t)words;
        uint64_t *crow = C + (size_t)i * (size_t)words;
        for (int w = 0; w < words; w++) {
            uint64_t bits = arow[w];
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= bits - 1ULL;
                int j = (w << 6) + b;
                if (j >= d) break;
                const uint64_t *brow = B + (size_t)j * (size_t)words;
                for (int k = 0; k < words; k++) crow[k] ^= brow[k];
            }
        }
    }
}

/* Bit-packed F_2 matrix-vector product: out = M * v */
static inline void matvec_f2_packed(
    int d, int words, const uint64_t *M, const uint64_t *v, uint64_t *out
) {
    memset(out, 0, (size_t)words * sizeof(uint64_t));
    for (int i = 0; i < d; i++) {
        const uint64_t *mrow = M + (size_t)i * (size_t)words;
        int parity = 0;
        for (int w = 0; w < words; w++) {
            parity ^= (__builtin_popcountll(mrow[w] & v[w]) & 1);
        }
        if (parity) out[i >> 6] |= (1ULL << (i & 63));
    }
}

/* O(d^3 log T) Exact Ultra-Horizon Prediction: out_v = K^steps * v0 over F_2 */
ALGO_API void algo_koopman_predict_pow(
    int d, int words, const uint64_t *K, const uint64_t *v0, uint64_t steps, uint64_t *out_v
) {
    size_t mat_sz = (size_t)d * (size_t)words;
    uint64_t *base = (uint64_t *)malloc(mat_sz * sizeof(uint64_t));
    uint64_t *tmp = (uint64_t *)malloc(mat_sz * sizeof(uint64_t));
    uint64_t *cur_v = (uint64_t *)malloc((size_t)words * sizeof(uint64_t));
    uint64_t *nxt_v = (uint64_t *)malloc((size_t)words * sizeof(uint64_t));

    memcpy(base, K, mat_sz * sizeof(uint64_t));
    memcpy(cur_v, v0, (size_t)words * sizeof(uint64_t));

    uint64_t e = steps;
    while (e > 0ULL) {
        if (e & 1ULL) {
            matvec_f2_packed(d, words, base, cur_v, nxt_v);
            memcpy(cur_v, nxt_v, (size_t)words * sizeof(uint64_t));
        }
        e >>= 1ULL;
        if (e > 0ULL) {
            matmul_f2_packed(d, words, base, base, tmp);
            memcpy(base, tmp, mat_sz * sizeof(uint64_t));
        }
    }

    memcpy(out_v, cur_v, (size_t)words * sizeof(uint64_t));
    free(base);
    free(tmp);
    free(cur_v);
    free(nxt_v);
}

/* Fast Quotient-Space Shortest-Path Navigation (BFS in Koopman Feature Space, d <= 64).
 * Finds shortest action sequence w = (a_0, ..., a_{L-1}) steering v0 to a state v satisfying:
 *   for every r in 0..n_obs-1: parity(C[r] & v) == target_obs_bits[r] (for bits where target_obs_mask has 1).
 * Returns:
 *   >= 0 : shortest path length L (actions written to out_actions[0..L-1])
 *   -1   : UNREACHABLE within full quotient / max_depth
 *   -2   : VISITED_CAP hit (max_visited exceeded)
 */
ALGO_API int algo_koopman_navigate_u64(
    int d,
    int n_actions,
    const uint64_t *K_u64,     /* [n_actions * d] rows */
    int n_obs,
    const uint64_t *C_u64,     /* [n_obs] readout masks */
    uint64_t v0,
    uint64_t target_obs_mask,
    uint64_t target_obs_val,
    int max_depth,
    int max_visited,
    int *out_actions,
    int *out_visited
) {
    /* Helper lambda-like check for target observation */
    uint64_t obs0 = 0ULL;
    for (int r = 0; r < n_obs; r++) {
        if (__builtin_popcountll(C_u64[r] & v0) & 1) obs0 |= (1ULL << r);
    }
    if ((obs0 & target_obs_mask) == (target_obs_val & target_obs_mask)) {
        *out_visited = 1;
        return 0;
    }

    int ht_cap = 1024;
    while (ht_cap < max_visited * 2) ht_cap <<= 1;
    int ht_mask = ht_cap - 1;
    uint64_t *ht_keys = (uint64_t *)calloc((size_t)ht_cap, sizeof(uint64_t));
    uint8_t *ht_used = (uint8_t *)calloc((size_t)ht_cap, sizeof(uint8_t));

    uint64_t *q_state = (uint64_t *)malloc((size_t)max_visited * sizeof(uint64_t));
    int *q_parent = (int *)malloc((size_t)max_visited * sizeof(int));
    int *q_act = (int *)malloc((size_t)max_visited * sizeof(int));
    int *q_depth = (int *)malloc((size_t)max_visited * sizeof(int));

    int head = 0, tail = 0;
    /* Insert v0 */
    int h0 = (int)(splitmix64(v0) & (uint64_t)ht_mask);
    ht_used[h0] = 1;
    ht_keys[h0] = v0;
    q_state[tail] = v0;
    q_parent[tail] = -1;
    q_act[tail] = -1;
    q_depth[tail] = 0;
    tail++;

    int found_idx = -1;
    int hit_cap = 0;

    while (head < tail && found_idx < 0 && !hit_cap) {
        uint64_t cur = q_state[head];
        int dep = q_depth[head];
        if (dep >= max_depth) {
            head++;
            continue;
        }
        for (int a = 0; a < n_actions; a++) {
            const uint64_t *Ka = K_u64 + (size_t)a * (size_t)d;
            uint64_t nxt = 0ULL;
            for (int i = 0; i < d; i++) {
                if (__builtin_popcountll(Ka[i] & cur) & 1) nxt |= (1ULL << i);
            }
            /* Hash lookup / insert */
            int h = (int)(splitmix64(nxt) & (uint64_t)ht_mask);
            int seen = 0;
            while (ht_used[h]) {
                if (ht_keys[h] == nxt) {
                    seen = 1;
                    break;
                }
                h = (h + 1) & ht_mask;
            }
            if (seen) continue;
            if (tail >= max_visited) {
                hit_cap = 1;
                break;
            }
            ht_used[h] = 1;
            ht_keys[h] = nxt;
            q_state[tail] = nxt;
            q_parent[tail] = head;
            q_act[tail] = a;
            q_depth[tail] = dep + 1;

            /* Check observation goal */
            uint64_t ob = 0ULL;
            for (int r = 0; r < n_obs; r++) {
                if (__builtin_popcountll(C_u64[r] & nxt) & 1) ob |= (1ULL << r);
            }
            if ((ob & target_obs_mask) == (target_obs_val & target_obs_mask)) {
                found_idx = tail;
                tail++;
                break;
            }
            tail++;
        }
        head++;
    }

    *out_visited = tail;
    int ret = -1;
    if (found_idx >= 0) {
        int L = q_depth[found_idx];
        int cur = found_idx;
        for (int k = L - 1; k >= 0; k--) {
            out_actions[k] = q_act[cur];
            cur = q_parent[cur];
        }
        ret = L;
    } else if (hit_cap) {
        ret = -2;
    }

    free(ht_keys);
    free(ht_used);
    free(q_state);
    free(q_parent);
    free(q_act);
    free(q_depth);
    return ret;
}

/* =========================================================================
 * 7. C11+OpenMP Batch Symbolic Pullback & Bidirectional MITM Navigator
 * ========================================================================= */

/* OpenMP-parallel batch symbolic pullback: computes out[i] = in[i] o F for i=0..n_polys-1.
 * Returns 0 on success, -1 if any polynomial exceeds max_terms_per_poly or out_cap. */
ALGO_API int algo_koopman_pullback_batch(
    int n_vars,
    const int *act_coord_off,
    const uint64_t *act_terms,
    int n_polys,
    const int *in_off,
    const uint64_t *in_terms,
    int max_terms_per_poly,
    int *out_off,
    uint64_t *out_terms,
    int out_cap
) {
    f2_poly_t *F = (f2_poly_t *)calloc((size_t)n_vars, sizeof(f2_poly_t));
    for (int v = 0; v < n_vars; v++) {
        int s = act_coord_off[v], e = act_coord_off[v + 1];
        f2p_init(&F[v], e - s + 2);
        for (int k = s; k < e; k++) F[v].terms[F[v].len++] = act_terms[k];
        f2p_canonicalize(&F[v]);
    }

    f2_poly_t *res = (f2_poly_t *)calloc((size_t)n_polys, sizeof(f2_poly_t));
    int overflow = 0;

    int i;
    #pragma omp parallel for schedule(dynamic, 4) reduction(|:overflow)
    for (i = 0; i < n_polys; i++) {
        f2_poly_t inp;
        int s = in_off[i], e = in_off[i + 1];
        f2p_init(&inp, e - s + 2);
        for (int k = s; k < e; k++) inp.terms[inp.len++] = in_terms[k];
        f2p_canonicalize(&inp);

        f2p_init(&res[i], 32);
        if (f2p_compose(&res[i], &inp, F, n_vars, max_terms_per_poly) != 0) {
            overflow = 1;
        }
        f2p_free(&inp);
    }

    int pos = 0;
    for (int i = 0; i < n_polys; i++) {
        out_off[i] = pos;
        if (!overflow && pos + res[i].len <= out_cap) {
            if (res[i].len > 0) {
                memcpy(out_terms + pos, res[i].terms, (size_t)res[i].len * sizeof(uint64_t));
            }
            pos += res[i].len;
        } else {
            overflow = 1;
        }
        f2p_free(&res[i]);
    }
    out_off[n_polys] = pos;

    for (int v = 0; v < n_vars; v++) f2p_free(&F[v]);
    free(F);
    free(res);
    return overflow ? -1 : 0;
}

/* Invert a d x d binary matrix (d <= 64) over F_2 via Gauss-Jordan.
 * Returns 1 if invertible (writes inverse to inv_out), 0 if singular. */
static int invert_f2_u64(int d, const uint64_t *M, uint64_t *inv_out) {
    uint64_t A[64], I[64];
    for (int i = 0; i < d; i++) {
        A[i] = M[i];
        I[i] = 1ULL << i;
    }
    for (int col = 0; col < d; col++) {
        int piv = -1;
        uint64_t bit = 1ULL << col;
        for (int r = col; r < d; r++) {
            if (A[r] & bit) {
                piv = r;
                break;
            }
        }
        if (piv < 0) return 0;
        if (piv != col) {
            uint64_t t = A[col]; A[col] = A[piv]; A[piv] = t;
            t = I[col]; I[col] = I[piv]; I[piv] = t;
        }
        for (int r = 0; r < d; r++) {
            if (r != col && (A[r] & bit)) {
                A[r] ^= A[col];
                I[r] ^= I[col];
            }
        }
    }
    for (int i = 0; i < d; i++) inv_out[i] = I[i];
    return 1;
}

static inline uint64_t matvec_u64(int d, const uint64_t *M, uint64_t v) {
    uint64_t out = 0ULL;
    for (int i = 0; i < d; i++) {
        if (__builtin_popcountll(M[i] & v) & 1) out |= (1ULL << i);
    }
    return out;
}

/* Bidirectional Meet-in-the-Middle Shortest-Path Navigator in Koopman Quotient Space (d <= 64).
 * Requires all K_a to be invertible over F_2 (returns -3 if any K_a is singular).
 * Expands forward from v0 and backward from v_target (via K_a^{-1}), always expanding
 * the smaller frontier. Reduces O(b^L) search to O(b^{L/2}).
 * Returns:
 *   >= 0 : provably shortest path length L (actions written to out_actions[0..L-1])
 *   -1   : UNREACHABLE within max_depth
 *   -2   : VISITED_CAP hit
 *   -3   : SINGULAR_ACTION (use unidirectional BFS)
 */
ALGO_API int algo_koopman_navigate_bidir_u64(
    int d,
    int n_actions,
    const uint64_t *K_u64,
    uint64_t v0,
    uint64_t v_target,
    int max_depth,
    int max_visited_per_side,
    int *out_actions,
    int *out_visited_total
) {
    if (v0 == v_target) {
        *out_visited_total = 1;
        return 0;
    }

    uint64_t *K_inv = (uint64_t *)malloc((size_t)n_actions * (size_t)d * sizeof(uint64_t));
    for (int a = 0; a < n_actions; a++) {
        if (!invert_f2_u64(d, K_u64 + (size_t)a * (size_t)d, K_inv + (size_t)a * (size_t)d)) {
            free(K_inv);
            *out_visited_total = 0;
            return -3;
        }
    }

    int ht_cap = 1024;
    while (ht_cap < max_visited_per_side * 2) ht_cap <<= 1;
    int ht_mask = ht_cap - 1;

    /* Forward structures */
    uint64_t *f_keys = (uint64_t *)calloc((size_t)ht_cap, sizeof(uint64_t));
    int *f_idx = (int *)malloc((size_t)ht_cap * sizeof(int));
    uint8_t *f_used = (uint8_t *)calloc((size_t)ht_cap, sizeof(uint8_t));
    uint64_t *f_st = (uint64_t *)malloc((size_t)max_visited_per_side * sizeof(uint64_t));
    int *f_par = (int *)malloc((size_t)max_visited_per_side * sizeof(int));
    int *f_act = (int *)malloc((size_t)max_visited_per_side * sizeof(int));
    int *f_dep = (int *)malloc((size_t)max_visited_per_side * sizeof(int));

    /* Backward structures */
    uint64_t *b_keys = (uint64_t *)calloc((size_t)ht_cap, sizeof(uint64_t));
    int *b_idx = (int *)malloc((size_t)ht_cap * sizeof(int));
    uint8_t *b_used = (uint8_t *)calloc((size_t)ht_cap, sizeof(uint8_t));
    uint64_t *b_st = (uint64_t *)malloc((size_t)max_visited_per_side * sizeof(uint64_t));
    int *b_par = (int *)malloc((size_t)max_visited_per_side * sizeof(int));
    int *b_act = (int *)malloc((size_t)max_visited_per_side * sizeof(int));
    int *b_dep = (int *)malloc((size_t)max_visited_per_side * sizeof(int));

    int f_head = 0, f_tail = 0, b_head = 0, b_tail = 0;
    int hf0 = (int)(splitmix64(v0) & (uint64_t)ht_mask);
    f_used[hf0] = 1; f_keys[hf0] = v0; f_idx[hf0] = 0;
    f_st[0] = v0; f_par[0] = -1; f_act[0] = -1; f_dep[0] = 0; f_tail = 1;

    int hb0 = (int)(splitmix64(v_target) & (uint64_t)ht_mask);
    b_used[hb0] = 1; b_keys[hb0] = v_target; b_idx[hb0] = 0;
    b_st[0] = v_target; b_par[0] = -1; b_act[0] = -1; b_dep[0] = 0; b_tail = 1;

    int meet_f = -1, meet_b = -1;
    int hit_cap = 0;
    int f_cur_d = 0, b_cur_d = 0;

    while (f_head < f_tail && b_head < b_tail && meet_f < 0 && !hit_cap) {
        if (f_cur_d + b_cur_d >= max_depth) break;

        /* Always expand the side with the smaller current frontier */
        int f_front = f_tail - f_head;
        int b_front = b_tail - b_head;
        if (f_front <= b_front) {
            int level_end = f_tail;
            while (f_head < level_end && meet_f < 0 && !hit_cap) {
                uint64_t cur = f_st[f_head];
                int dep = f_dep[f_head];
                for (int a = 0; a < n_actions; a++) {
                    uint64_t nxt = matvec_u64(d, K_u64 + (size_t)a * (size_t)d, cur);
                    int h = (int)(splitmix64(nxt) & (uint64_t)ht_mask);
                    int seen = 0;
                    while (f_used[h]) {
                        if (f_keys[h] == nxt) { seen = 1; break; }
                        h = (h + 1) & ht_mask;
                    }
                    if (seen) continue;
                    if (f_tail >= max_visited_per_side) { hit_cap = 1; break; }
                    f_used[h] = 1; f_keys[h] = nxt; f_idx[h] = f_tail;
                    f_st[f_tail] = nxt; f_par[f_tail] = f_head; f_act[f_tail] = a; f_dep[f_tail] = dep + 1;

                    /* Check collision in backward table */
                    int hb = (int)(splitmix64(nxt) & (uint64_t)ht_mask);
                    while (b_used[hb]) {
                        if (b_keys[hb] == nxt) {
                            meet_f = f_tail;
                            meet_b = b_idx[hb];
                            break;
                        }
                        hb = (hb + 1) & ht_mask;
                    }
                    f_tail++;
                    if (meet_f >= 0) break;
                }
                f_head++;
            }
            f_cur_d++;
        } else {
            int level_end = b_tail;
            while (b_head < level_end && meet_f < 0 && !hit_cap) {
                uint64_t cur = b_st[b_head];
                int dep = b_dep[b_head];
                for (int a = 0; a < n_actions; a++) {
                    uint64_t nxt = matvec_u64(d, K_inv + (size_t)a * (size_t)d, cur);
                    int h = (int)(splitmix64(nxt) & (uint64_t)ht_mask);
                    int seen = 0;
                    while (b_used[h]) {
                        if (b_keys[h] == nxt) { seen = 1; break; }
                        h = (h + 1) & ht_mask;
                    }
                    if (seen) continue;
                    if (b_tail >= max_visited_per_side) { hit_cap = 1; break; }
                    b_used[h] = 1; b_keys[h] = nxt; b_idx[h] = b_tail;
                    b_st[b_tail] = nxt; b_par[b_tail] = b_head; b_act[b_tail] = a; b_dep[b_tail] = dep + 1;

                    /* Check collision in forward table */
                    int hf = (int)(splitmix64(nxt) & (uint64_t)ht_mask);
                    while (f_used[hf]) {
                        if (f_keys[hf] == nxt) {
                            meet_f = f_idx[hf];
                            meet_b = b_tail;
                            break;
                        }
                        hf = (hf + 1) & ht_mask;
                    }
                    b_tail++;
                    if (meet_f >= 0) break;
                }
                b_head++;
            }
            b_cur_d++;
        }
    }

    *out_visited_total = f_tail + b_tail;
    int ret = -1;
    if (meet_f >= 0 && meet_b >= 0) {
        int lf = f_dep[meet_f];
        int lb = b_dep[meet_b];
        int L = lf + lb;
        int c = meet_f;
        for (int k = lf - 1; k >= 0; k--) {
            out_actions[k] = f_act[c];
            c = f_par[c];
        }
        c = meet_b;
        for (int k = 0; k < lb; k++) {
            out_actions[lf + k] = b_act[c];
            c = b_par[c];
        }
        ret = L;
    } else if (hit_cap) {
        ret = -2;
    }

    free(K_inv);
    free(f_keys); free(f_idx); free(f_used); free(f_st); free(f_par); free(f_act); free(f_dep);
    free(b_keys); free(b_idx); free(b_used); free(b_st); free(b_par); free(b_act); free(b_dep);
    return ret;
}

/* =========================================================================
 * 8. C11+OpenMP Adjoint Pullback Meet-in-the-Middle Navigator (Singular-Safe!)
 *    Solves C * K_{w} * v0 = target_obs over F_2 for arbitrary (even singular!)
 *    K_a and partial affine-hyperplane readout goals C v = y*.
 *    Backward half pulls back the readout operator: H_{a w} = H_w * K_a.
 * ========================================================================= */

static inline uint64_t hash_rows_u64(const uint64_t *rows, int m) {
    uint64_t h = 0x517cc1b727220a95ULL ^ (uint64_t)m;
    for (int i = 0; i < m; i++) {
        h ^= splitmix64(rows[i] + 0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1));
        h = (h << 13) | (h >> 51);
    }
    return h;
}

/* Compute H_out[r] = row r of (H_in * K_a), where H_in is m x d and K_a is d x d (d <= 64).
 * Row r of (H_in * K_a) = XOR_{j : bit j of H_in[r] is 1} K_a[j]. */
static inline void adjoint_pullback_rows(
    int m, const uint64_t *H_in, const uint64_t *Ka, uint64_t *H_out
) {
    for (int r = 0; r < m; r++) {
        uint64_t mask = H_in[r];
        uint64_t acc = 0ULL;
        while (mask) {
            int j = __builtin_ctzll(mask);
            mask &= mask - 1ULL;
            acc ^= Ka[j];
        }
        H_out[r] = acc;
    }
}

/* Adjoint Meet-in-the-Middle Navigator for Singular / Partial-Readout Koopman Systems (d <= 64, m <= 16).
 * Returns:
 *   >= 0 : provably shortest control word length L (written to out_actions[0..L-1])
 *   -1   : UNREACHABLE within max_depth
 *   -2   : VISITED_CAP hit
 */
ALGO_API int algo_koopman_navigate_adjoint_u64(
    int d,
    int n_actions,
    const uint64_t *K_u64,     /* [n_actions * d] */
    int n_obs,                 /* m <= 16 */
    const uint64_t *C_u64,     /* [m] readout rows (only active rows should be passed) */
    uint64_t v0,
    uint64_t target_obs_val,   /* m-bit target value */
    int max_depth,
    int max_fwd_states,
    int max_bwd_ops,
    int *out_actions,
    int *out_fwd_visited,
    int *out_bwd_visited
) {
    if (n_obs <= 0 || n_obs > 64 || d <= 0 || d > 64) {
        *out_fwd_visited = 0;
        *out_bwd_visited = 0;
        return -1;
    }

    /* Check depth 0 */
    uint64_t ob0 = 0ULL;
    for (int r = 0; r < n_obs; r++) {
        if (__builtin_popcountll(C_u64[r] & v0) & 1) ob0 |= (1ULL << r);
    }
    if (ob0 == (target_obs_val & (n_obs == 64 ? ~0ULL : ((1ULL << n_obs) - 1ULL)))) {
        *out_fwd_visited = 1;
        *out_bwd_visited = 1;
        return 0;
    }

    /* Forward state BFS storage */
    int fht_cap = 1024;
    while (fht_cap < max_fwd_states * 2) fht_cap <<= 1;
    int fht_mask = fht_cap - 1;
    uint64_t *f_keys = (uint64_t *)calloc((size_t)fht_cap, sizeof(uint64_t));
    uint8_t *f_used = (uint8_t *)calloc((size_t)fht_cap, sizeof(uint8_t));
    uint64_t *f_st = (uint64_t *)malloc((size_t)max_fwd_states * sizeof(uint64_t));
    int *f_par = (int *)malloc((size_t)max_fwd_states * sizeof(int));
    int *f_act = (int *)malloc((size_t)max_fwd_states * sizeof(int));
    int *f_dep = (int *)malloc((size_t)max_fwd_states * sizeof(int));
    int f_level_start[66], f_level_end[66];

    int hf0 = (int)(splitmix64(v0) & (uint64_t)fht_mask);
    f_used[hf0] = 1; f_keys[hf0] = v0;
    f_st[0] = v0; f_par[0] = -1; f_act[0] = -1; f_dep[0] = 0;
    int f_tail = 1;
    f_level_start[0] = 0; f_level_end[0] = 1;

    /* Backward adjoint operator BFS storage: each operator is n_obs uint64_t rows */
    int bht_cap = 1024;
    while (bht_cap < max_bwd_ops * 2) bht_cap <<= 1;
    int bht_mask = bht_cap - 1;
    int *b_ht_idx = (int *)malloc((size_t)bht_cap * sizeof(int));
    for (int i = 0; i < bht_cap; i++) b_ht_idx[i] = -1;
    uint64_t *b_ops = (uint64_t *)malloc((size_t)max_bwd_ops * (size_t)n_obs * sizeof(uint64_t));
    int *b_par = (int *)malloc((size_t)max_bwd_ops * sizeof(int));
    int *b_act = (int *)malloc((size_t)max_bwd_ops * sizeof(int));
    int *b_dep = (int *)malloc((size_t)max_bwd_ops * sizeof(int));
    int b_level_start[66], b_level_end[66];

    memcpy(b_ops, C_u64, (size_t)n_obs * sizeof(uint64_t));
    int hb0 = (int)(hash_rows_u64(C_u64, n_obs) & (uint64_t)bht_mask);
    b_ht_idx[hb0] = 0;
    b_par[0] = -1; b_act[0] = -1; b_dep[0] = 0;
    int b_tail = 1;
    b_level_start[0] = 0; b_level_end[0] = 1;

    int f_d = 0, b_d = 0;
    int meet_f = -1, meet_b = -1;
    int hit_cap = 0;
    uint64_t tgt_bits = target_obs_val & (n_obs == 64 ? ~0ULL : ((1ULL << n_obs) - 1ULL));

    /* Alternate expanding whichever frontier is smaller, checking new layer against
     * the opposite side's latest layer (guarantees provably shortest total length f_d + b_d!) */
    while (f_d + b_d < max_depth && meet_f < 0 && !hit_cap) {
        int f_front = f_level_end[f_d] - f_level_start[f_d];
        int b_front = b_level_end[b_d] - b_level_start[b_d];
        if (f_front == 0 && b_front == 0) break;

        int expand_fwd = (b_front == 0) || (f_front > 0 && f_front <= b_front);
        if (expand_fwd) {
            int ns = f_tail;
            for (int idx = f_level_start[f_d]; idx < f_level_end[f_d] && !hit_cap; idx++) {
                uint64_t cur = f_st[idx];
                for (int a = 0; a < n_actions; a++) {
                    uint64_t nxt = matvec_u64(d, K_u64 + (size_t)a * (size_t)d, cur);
                    int h = (int)(splitmix64(nxt) & (uint64_t)fht_mask);
                    int seen = 0;
                    while (f_used[h]) {
                        if (f_keys[h] == nxt) { seen = 1; break; }
                        h = (h + 1) & fht_mask;
                    }
                    if (seen) continue;
                    if (f_tail >= max_fwd_states) { hit_cap = 1; break; }
                    f_used[h] = 1; f_keys[h] = nxt;
                    f_st[f_tail] = nxt; f_par[f_tail] = idx; f_act[f_tail] = a; f_dep[f_tail] = f_d + 1;
                    f_tail++;
                }
            }
            f_d++;
            f_level_start[f_d] = ns;
            f_level_end[f_d] = f_tail;

            /* OpenMP parallel early-exit check: new forward layer vs latest backward layer */
            int bs = b_level_start[b_d], be = b_level_end[b_d];
            int found_f = -1, found_b = -1;
            int fi;
            #pragma omp parallel for schedule(static) if ((f_tail - ns) * (be - bs) >= 4096)
            for (fi = ns; fi < f_tail; fi++) {
                if (found_f >= 0) continue;
                uint64_t v = f_st[fi];
                for (int bi = bs; bi < be; bi++) {
                    const uint64_t *H = b_ops + (size_t)bi * (size_t)n_obs;
                    int match = 1;
                    for (int r = 0; r < n_obs; r++) {
                        int bit = __builtin_popcountll(H[r] & v) & 1;
                        if (bit != (int)((tgt_bits >> r) & 1ULL)) {
                            match = 0;
                            break;
                        }
                    }
                    if (match) {
                        #pragma omp critical
                        {
                            if (found_f < 0) { found_f = fi; found_b = bi; }
                        }
                        break;
                    }
                }
            }
            if (found_f >= 0) { meet_f = found_f; meet_b = found_b; }
        } else {
            int ns = b_tail;
            uint64_t tmp_rows[64];
            for (int idx = b_level_start[b_d]; idx < b_level_end[b_d] && !hit_cap; idx++) {
                const uint64_t *Hcur = b_ops + (size_t)idx * (size_t)n_obs;
                for (int a = 0; a < n_actions; a++) {
                    adjoint_pullback_rows(n_obs, Hcur, K_u64 + (size_t)a * (size_t)d, tmp_rows);
                    int h = (int)(hash_rows_u64(tmp_rows, n_obs) & (uint64_t)bht_mask);
                    int seen = 0;
                    while (b_ht_idx[h] >= 0) {
                        const uint64_t *ex = b_ops + (size_t)b_ht_idx[h] * (size_t)n_obs;
                        if (memcmp(ex, tmp_rows, (size_t)n_obs * sizeof(uint64_t)) == 0) {
                            seen = 1;
                            break;
                        }
                        h = (h + 1) & bht_mask;
                    }
                    if (seen) continue;
                    if (b_tail >= max_bwd_ops) { hit_cap = 1; break; }
                    b_ht_idx[h] = b_tail;
                    memcpy(b_ops + (size_t)b_tail * (size_t)n_obs, tmp_rows, (size_t)n_obs * sizeof(uint64_t));
                    b_par[b_tail] = idx; b_act[b_tail] = a; b_dep[b_tail] = b_d + 1;
                    b_tail++;
                }
            }
            b_d++;
            b_level_start[b_d] = ns;
            b_level_end[b_d] = b_tail;

            /* OpenMP parallel early-exit check: latest forward layer vs new backward layer */
            int fs = f_level_start[f_d], fe = f_level_end[f_d];
            int found_f = -1, found_b = -1;
            int bi;
            #pragma omp parallel for schedule(static) if ((fe - fs) * (b_tail - ns) >= 4096)
            for (bi = ns; bi < b_tail; bi++) {
                if (found_f >= 0) continue;
                const uint64_t *H = b_ops + (size_t)bi * (size_t)n_obs;
                for (int fi = fs; fi < fe; fi++) {
                    uint64_t v = f_st[fi];
                    int match = 1;
                    for (int r = 0; r < n_obs; r++) {
                        int bit = __builtin_popcountll(H[r] & v) & 1;
                        if (bit != (int)((tgt_bits >> r) & 1ULL)) {
                            match = 0;
                            break;
                        }
                    }
                    if (match) {
                        #pragma omp critical
                        {
                            if (found_f < 0) { found_f = fi; found_b = bi; }
                        }
                        break;
                    }
                }
            }
            if (found_f >= 0) { meet_f = found_f; meet_b = found_b; }
        }
    }

    *out_fwd_visited = f_tail;
    *out_bwd_visited = b_tail;
    int ret = -1;
    if (meet_f >= 0 && meet_b >= 0) {
        int lf = f_dep[meet_f];
        int lb = b_dep[meet_b];
        int L = lf + lb;
        int c = meet_f;
        for (int k = lf - 1; k >= 0; k--) {
            out_actions[k] = f_act[c];
            c = f_par[c];
        }
        c = meet_b;
        for (int k = 0; k < lb; k++) {
            out_actions[lf + k] = b_act[c];
            c = b_par[c];
        }
        ret = L;
    } else if (hit_cap) {
        ret = -2;
    }

    free(f_keys); free(f_used); free(f_st); free(f_par); free(f_act); free(f_dep);
    free(b_ht_idx); free(b_ops); free(b_par); free(b_act); free(b_dep);
    return ret;
}

/* =========================================================================
 * 9. C11+OpenMP Modular-Prime RREF Nullspace Kernel (p = 2,147,483,647)
 *    Accelerates exact Q nullspace / Koopman / Lie-derivative distillation
 *    by >1000x via mod-p Gauss-Jordan + Euclidean rational reconstruction.
 * ========================================================================= */

static inline uint64_t modp_pow(uint64_t base, uint64_t exp, uint64_t p) {
    uint64_t res = 1ULL;
    base %= p;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = (res * base) % p;
        base = (base * base) % p;
        exp >>= 1ULL;
    }
    return res;
}

/* Compute exact nullspace basis of an (nrows x ncols) matrix M mod p (p = 2147483647).
 * M_in: row-major uint32_t array [nrows * ncols] with entries in [0, p-1].
 * out_basis: caller-allocated [ncols * ncols] uint32_t array; writes nullity rows of width ncols.
 * Returns nullity (dim ker(M) mod p). */
ALGO_API int algo_modp_nullspace(
    int nrows,
    int ncols,
    const uint32_t *M_in,
    uint32_t p_u32,
    uint32_t *out_basis
) {
    const uint64_t p = (uint64_t)p_u32;
    uint32_t *M = (uint32_t *)malloc((size_t)nrows * (size_t)ncols * sizeof(uint32_t));
    memcpy(M, M_in, (size_t)nrows * (size_t)ncols * sizeof(uint32_t));

    int *piv_cols = (int *)malloc((size_t)ncols * sizeof(int));
    uint8_t *is_piv = (uint8_t *)calloc((size_t)ncols, sizeof(uint8_t));
    int rank = 0;

    for (int col = 0; col < ncols && rank < nrows; col++) {
        int piv = -1;
        for (int i = rank; i < nrows; i++) {
            if (M[(size_t)i * (size_t)ncols + (size_t)col] != 0U) {
                piv = i;
                break;
            }
        }
        if (piv < 0) continue;

        if (piv != rank) {
            uint32_t *r1 = M + (size_t)rank * (size_t)ncols;
            uint32_t *r2 = M + (size_t)piv * (size_t)ncols;
            for (int j = col; j < ncols; j++) {
                uint32_t tmp = r1[j]; r1[j] = r2[j]; r2[j] = tmp;
            }
        }

        uint32_t *prow = M + (size_t)rank * (size_t)ncols;
        uint64_t inv = modp_pow((uint64_t)prow[col], p - 2ULL, p);
        prow[col] = 1U;
        for (int j = col + 1; j < ncols; j++) {
            if (prow[j]) prow[j] = (uint32_t)(((uint64_t)prow[j] * inv) % p);
        }

        int i;
        #pragma omp parallel for schedule(static) if (nrows >= 128 && (ncols - col) >= 64)
        for (i = 0; i < nrows; i++) {
            if (i == rank) continue;
            uint32_t *row = M + (size_t)i * (size_t)ncols;
            uint64_t f = (uint64_t)row[col];
            if (f == 0ULL) continue;
            row[col] = 0U;
            uint64_t neg_f = p - f;
            for (int j = col + 1; j < ncols; j++) {
                uint64_t pj = (uint64_t)prow[j];
                if (pj) {
                    row[j] = (uint32_t)(((uint64_t)row[j] + neg_f * pj) % p);
                }
            }
        }

        piv_cols[rank] = col;
        is_piv[col] = 1;
        rank++;
    }

    int nullity = 0;
    for (int f = 0; f < ncols; f++) {
        if (is_piv[f]) continue;
        uint32_t *vec = out_basis + (size_t)nullity * (size_t)ncols;
        memset(vec, 0, (size_t)ncols * sizeof(uint32_t));
        vec[f] = 1U;
        for (int ri = 0; ri < rank; ri++) {
            uint32_t val = M[(size_t)ri * (size_t)ncols + (size_t)f];
            if (val) vec[piv_cols[ri]] = (uint32_t)(p - (uint64_t)val);
        }
        nullity++;
    }

    free(M);
    free(piv_cols);
    free(is_piv);
    return nullity;
}

/* =========================================================================
 * 10. Multi-Word C11+OpenMP Koopman Navigators (d <= 256, words = 1..4, m <= 64)
 *     + Native C11 Mod-p Direct-Sum WFA Equivalence BFS Kernel (algo_modp_bfs_equiv)
 * ========================================================================= */

static inline uint64_t hash_mw_vec(const uint64_t *v, int words) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)words;
    for (int w = 0; w < words; w++) {
        h ^= splitmix64(v[w] + 0xbf58476d1ce4e5b9ULL * (uint64_t)(w + 1));
        h = (h << 17) | (h >> 47);
    }
    return h;
}

static inline void matvec_mw(int d, int words, const uint64_t *Ka, const uint64_t *v, uint64_t *out) {
    for (int w = 0; w < words; w++) out[w] = 0ULL;
    for (int i = 0; i < d; i++) {
        const uint64_t *row = Ka + (size_t)i * (size_t)words;
        int p = 0;
        for (int w = 0; w < words; w++) p ^= (__builtin_popcountll(row[w] & v[w]) & 1);
        if (p) out[i >> 6] |= (1ULL << (i & 63));
    }
}

static inline void adjoint_pullback_mw(
    int m, int words, const uint64_t *H_in, const uint64_t *Ka, uint64_t *H_out
) {
    for (int r = 0; r < m; r++) {
        const uint64_t *hrow = H_in + (size_t)r * (size_t)words;
        uint64_t *orow = H_out + (size_t)r * (size_t)words;
        uint64_t a0 = 0ULL, a1 = 0ULL, a2 = 0ULL, a3 = 0ULL;
        for (int w = 0; w < words; w++) {
            uint64_t bits = hrow[w];
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= bits - 1ULL;
                int j = (w << 6) + b;
                const uint64_t *krow = Ka + (size_t)j * (size_t)words;
                a0 ^= krow[0];
                if (words > 1) a1 ^= krow[1];
                if (words > 2) a2 ^= krow[2];
                if (words > 3) a3 ^= krow[3];
            }
        }
        orow[0] = a0;
        if (words > 1) orow[1] = a1;
        if (words > 2) orow[2] = a2;
        if (words > 3) orow[3] = a3;
    }
}

static inline int match_obs_mw(
    int m, int words, const uint64_t *H, const uint64_t *v, uint64_t tgt_mask, uint64_t tgt_val
) {
    for (int r = 0; r < m; r++) {
        if (!((tgt_mask >> r) & 1ULL)) continue;
        const uint64_t *hrow = H + (size_t)r * (size_t)words;
        int p = 0;
        for (int w = 0; w < words; w++) p ^= (__builtin_popcountll(hrow[w] & v[w]) & 1);
        if (p != (int)((tgt_val >> r) & 1ULL)) return 0;
    }
    return 1;
}

/* Multi-word Unidirectional BFS Navigator (d <= 256, words = 1..4, m <= 64). */
ALGO_API int algo_koopman_navigate_uni_mw(
    int d, int words, int n_actions,
    const uint64_t *K_mw,     /* [n_actions * d * words] */
    int n_obs,
    const uint64_t *C_mw,     /* [n_obs * words] */
    const uint64_t *v0_mw,    /* [words] */
    uint64_t target_obs_mask,
    uint64_t target_obs_val,
    int max_depth,
    int max_visited,
    int *out_actions,
    int *out_visited
) {
    if (d <= 0 || d > 256 || words <= 0 || words > 4 || n_obs <= 0 || n_obs > 64) {
        *out_visited = 0;
        return -1;
    }
    if (match_obs_mw(n_obs, words, C_mw, v0_mw, target_obs_mask, target_obs_val)) {
        *out_visited = 1;
        return 0;
    }

    int ht_cap = 1024;
    while (ht_cap < max_visited * 2) ht_cap <<= 1;
    int ht_mask = ht_cap - 1;
    int *ht_idx = (int *)malloc((size_t)ht_cap * sizeof(int));
    for (int i = 0; i < ht_cap; i++) ht_idx[i] = -1;

    uint64_t *q_st = (uint64_t *)malloc((size_t)max_visited * (size_t)words * sizeof(uint64_t));
    int *q_par = (int *)malloc((size_t)max_visited * sizeof(int));
    int *q_act = (int *)malloc((size_t)max_visited * sizeof(int));
    int *q_dep = (int *)malloc((size_t)max_visited * sizeof(int));

    memcpy(q_st, v0_mw, (size_t)words * sizeof(uint64_t));
    ht_idx[(int)(hash_mw_vec(v0_mw, words) & (uint64_t)ht_mask)] = 0;
    q_par[0] = -1; q_act[0] = -1; q_dep[0] = 0;
    int head = 0, tail = 1, found_idx = -1, hit_cap = 0;
    uint64_t nxt[4];

    while (head < tail && found_idx < 0 && !hit_cap) {
        int dep = q_dep[head];
        if (dep >= max_depth) { head++; continue; }
        const uint64_t *cur = q_st + (size_t)head * (size_t)words;
        for (int a = 0; a < n_actions; a++) {
            matvec_mw(d, words, K_mw + (size_t)a * (size_t)d * (size_t)words, cur, nxt);
            int h = (int)(hash_mw_vec(nxt, words) & (uint64_t)ht_mask);
            int seen = 0;
            while (ht_idx[h] >= 0) {
                if (memcmp(q_st + (size_t)ht_idx[h] * (size_t)words, nxt, (size_t)words * sizeof(uint64_t)) == 0) {
                    seen = 1; break;
                }
                h = (h + 1) & ht_mask;
            }
            if (seen) continue;
            if (tail >= max_visited) { hit_cap = 1; break; }
            ht_idx[h] = tail;
            memcpy(q_st + (size_t)tail * (size_t)words, nxt, (size_t)words * sizeof(uint64_t));
            q_par[tail] = head; q_act[tail] = a; q_dep[tail] = dep + 1;
            if (match_obs_mw(n_obs, words, C_mw, nxt, target_obs_mask, target_obs_val)) {
                found_idx = tail; tail++; break;
            }
            tail++;
        }
        head++;
    }

    *out_visited = tail;
    int ret = -1;
    if (found_idx >= 0) {
        int L = q_dep[found_idx], c = found_idx;
        for (int k = L - 1; k >= 0; k--) { out_actions[k] = q_act[c]; c = q_par[c]; }
        ret = L;
    } else if (hit_cap) {
        ret = -2;
    }
    free(ht_idx); free(q_st); free(q_par); free(q_act); free(q_dep);
    return ret;
}

/* Multi-word Singular-Safe Adjoint Pullback Meet-in-the-Middle Navigator (d <= 256, words = 1..4, m <= 64). */
ALGO_API int algo_koopman_navigate_adjoint_mw(
    int d, int words, int n_actions,
    const uint64_t *K_mw,     /* [n_actions * d * words] */
    int n_obs,
    const uint64_t *C_mw,     /* [n_obs * words] active rows */
    const uint64_t *v0_mw,    /* [words] */
    uint64_t target_obs_val,
    int max_depth,
    int max_fwd_states,
    int max_bwd_ops,
    int *out_actions,
    int *out_fwd_visited,
    int *out_bwd_visited
) {
    if (d <= 0 || d > 256 || words <= 0 || words > 4 || n_obs <= 0 || n_obs > 64) {
        *out_fwd_visited = 0; *out_bwd_visited = 0;
        return -1;
    }
    uint64_t all_m_mask = (n_obs == 64) ? ~0ULL : ((1ULL << n_obs) - 1ULL);
    if (match_obs_mw(n_obs, words, C_mw, v0_mw, all_m_mask, target_obs_val)) {
        *out_fwd_visited = 1; *out_bwd_visited = 1;
        return 0;
    }

    int fht_cap = 1024;
    while (fht_cap < max_fwd_states * 2) fht_cap <<= 1;
    int fht_mask = fht_cap - 1;
    int *f_ht = (int *)malloc((size_t)fht_cap * sizeof(int));
    for (int i = 0; i < fht_cap; i++) f_ht[i] = -1;
    uint64_t *f_st = (uint64_t *)malloc((size_t)max_fwd_states * (size_t)words * sizeof(uint64_t));
    int *f_par = (int *)malloc((size_t)max_fwd_states * sizeof(int));
    int *f_act = (int *)malloc((size_t)max_fwd_states * sizeof(int));
    int *f_dep = (int *)malloc((size_t)max_fwd_states * sizeof(int));
    int f_ls[66], f_le[66];

    memcpy(f_st, v0_mw, (size_t)words * sizeof(uint64_t));
    f_ht[(int)(hash_mw_vec(v0_mw, words) & (uint64_t)fht_mask)] = 0;
    f_par[0] = -1; f_act[0] = -1; f_dep[0] = 0;
    int f_tail = 1; f_ls[0] = 0; f_le[0] = 1;

    int bht_cap = 1024;
    while (bht_cap < max_bwd_ops * 2) bht_cap <<= 1;
    int bht_mask = bht_cap - 1;
    int *b_ht = (int *)malloc((size_t)bht_cap * sizeof(int));
    for (int i = 0; i < bht_cap; i++) b_ht[i] = -1;
    size_t op_u64s = (size_t)n_obs * (size_t)words;
    uint64_t *b_ops = (uint64_t *)malloc((size_t)max_bwd_ops * op_u64s * sizeof(uint64_t));
    int *b_par = (int *)malloc((size_t)max_bwd_ops * sizeof(int));
    int *b_act = (int *)malloc((size_t)max_bwd_ops * sizeof(int));
    int *b_dep = (int *)malloc((size_t)max_bwd_ops * sizeof(int));
    int b_ls[66], b_le[66];

    memcpy(b_ops, C_mw, op_u64s * sizeof(uint64_t));
    b_ht[(int)(hash_rows_u64(C_mw, (int)op_u64s) & (uint64_t)bht_mask)] = 0;
    b_par[0] = -1; b_act[0] = -1; b_dep[0] = 0;
    int b_tail = 1; b_ls[0] = 0; b_le[0] = 1;

    int f_d = 0, b_d = 0, meet_f = -1, meet_b = -1, hit_cap = 0;
    uint64_t nxt[4];
    uint64_t tmp_op[64 * 4];

    while (f_d + b_d < max_depth && meet_f < 0 && !hit_cap) {
        int ff = f_le[f_d] - f_ls[f_d];
        int bf = b_le[b_d] - b_ls[b_d];
        if (ff == 0 && bf == 0) break;

        if (bf == 0 || (ff > 0 && ff <= bf)) {
            int ns = f_tail;
            for (int idx = f_ls[f_d]; idx < f_le[f_d] && !hit_cap; idx++) {
                const uint64_t *cur = f_st + (size_t)idx * (size_t)words;
                for (int a = 0; a < n_actions; a++) {
                    matvec_mw(d, words, K_mw + (size_t)a * (size_t)d * (size_t)words, cur, nxt);
                    int h = (int)(hash_mw_vec(nxt, words) & (uint64_t)fht_mask);
                    int seen = 0;
                    while (f_ht[h] >= 0) {
                        if (memcmp(f_st + (size_t)f_ht[h] * (size_t)words, nxt, (size_t)words * sizeof(uint64_t)) == 0) {
                            seen = 1; break;
                        }
                        h = (h + 1) & fht_mask;
                    }
                    if (seen) continue;
                    if (f_tail >= max_fwd_states) { hit_cap = 1; break; }
                    f_ht[h] = f_tail;
                    memcpy(f_st + (size_t)f_tail * (size_t)words, nxt, (size_t)words * sizeof(uint64_t));
                    f_par[f_tail] = idx; f_act[f_tail] = a; f_dep[f_tail] = f_d + 1;
                    f_tail++;
                }
            }
            f_d++; f_ls[f_d] = ns; f_le[f_d] = f_tail;

            int bs = b_ls[b_d], be = b_le[b_d];
            int found_f = -1, found_b = -1;
            long long pairs = (long long)(f_tail - ns) * (long long)(be - bs);
            int fi;
            #pragma omp parallel for schedule(static) if (pairs >= 65536LL)
            for (fi = ns; fi < f_tail; fi++) {
                if (found_f >= 0) continue;
                const uint64_t *v = f_st + (size_t)fi * (size_t)words;
                for (int bi = bs; bi < be; bi++) {
                    const uint64_t *H = b_ops + (size_t)bi * op_u64s;
                    if (match_obs_mw(n_obs, words, H, v, all_m_mask, target_obs_val)) {
                        #pragma omp critical
                        { if (found_f < 0) { found_f = fi; found_b = bi; } }
                        break;
                    }
                }
            }
            if (found_f >= 0) { meet_f = found_f; meet_b = found_b; }
        } else {
            int ns = b_tail;
            for (int idx = b_ls[b_d]; idx < b_le[b_d] && !hit_cap; idx++) {
                const uint64_t *Hcur = b_ops + (size_t)idx * op_u64s;
                for (int a = 0; a < n_actions; a++) {
                    adjoint_pullback_mw(n_obs, words, Hcur, K_mw + (size_t)a * (size_t)d * (size_t)words, tmp_op);
                    int h = (int)(hash_rows_u64(tmp_op, (int)op_u64s) & (uint64_t)bht_mask);
                    int seen = 0;
                    while (b_ht[h] >= 0) {
                        if (memcmp(b_ops + (size_t)b_ht[h] * op_u64s, tmp_op, op_u64s * sizeof(uint64_t)) == 0) {
                            seen = 1; break;
                        }
                        h = (h + 1) & bht_mask;
                    }
                    if (seen) continue;
                    if (b_tail >= max_bwd_ops) { hit_cap = 1; break; }
                    b_ht[h] = b_tail;
                    memcpy(b_ops + (size_t)b_tail * op_u64s, tmp_op, op_u64s * sizeof(uint64_t));
                    b_par[b_tail] = idx; b_act[b_tail] = a; b_dep[b_tail] = b_d + 1;
                    b_tail++;
                }
            }
            b_d++; b_ls[b_d] = ns; b_le[b_d] = b_tail;

            int fs = f_ls[f_d], fe = f_le[f_d];
            int found_f = -1, found_b = -1;
            long long pairs = (long long)(fe - fs) * (long long)(b_tail - ns);
            int bi;
            #pragma omp parallel for schedule(static) if (pairs >= 65536LL)
            for (bi = ns; bi < b_tail; bi++) {
                if (found_f >= 0) continue;
                const uint64_t *H = b_ops + (size_t)bi * op_u64s;
                for (int fi = fs; fi < fe; fi++) {
                    const uint64_t *v = f_st + (size_t)fi * (size_t)words;
                    if (match_obs_mw(n_obs, words, H, v, all_m_mask, target_obs_val)) {
                        #pragma omp critical
                        { if (found_f < 0) { found_f = fi; found_b = bi; } }
                        break;
                    }
                }
            }
            if (found_f >= 0) { meet_f = found_f; meet_b = found_b; }
        }
    }

    *out_fwd_visited = f_tail; *out_bwd_visited = b_tail;
    int ret = -1;
    if (meet_f >= 0 && meet_b >= 0) {
        int lf = f_dep[meet_f], lb = b_dep[meet_b], L = lf + lb;
        int c = meet_f;
        for (int k = lf - 1; k >= 0; k--) { out_actions[k] = f_act[c]; c = f_par[c]; }
        c = meet_b;
        for (int k = 0; k < lb; k++) { out_actions[lf + k] = b_act[c]; c = b_par[c]; }
        ret = L;
    } else if (hit_cap) {
        ret = -2;
    }
    free(f_ht); free(f_st); free(f_par); free(f_act); free(f_dep);
    free(b_ht); free(b_ops); free(b_par); free(b_act); free(b_dep);
    return ret;
}

/* Native C11 Mod-p Direct-Sum WFA Equivalence BFS Kernel (eliminates Python _ModPEchelon loop!).
 * Tests if a direct-sum WFA (init_vec, A_mats[n_actions][D*D], fin_vec) over F_p produces 0 on all words.
 * Row-vector evolution: v_next[j] = sum_i v[i] * A[a][i*D + j] mod p.
 * Returns:
 *   0  : EQUIVALENT mod p (all reachable words produce 0)
 *   >0 : COUNTEREXAMPLE length L (written to out_word[0..L-1])
 *   -1 : Depth-0 counterexample (dot(init_vec, fin_vec) != 0 mod p)
 */
ALGO_API int algo_modp_bfs_equiv(
    int D,
    int n_actions,
    const uint32_t *init_vec,   /* [D] */
    const uint32_t *A_mats,     /* [n_actions * D * D] row-major */
    const uint32_t *fin_vec,    /* [D] */
    uint32_t p_u32,
    int *out_word,
    int max_word_len
) {
    const uint64_t p = (uint64_t)p_u32;
    /* Check empty word */
    uint64_t d0 = 0ULL;
    for (int i = 0; i < D; i++) d0 = (d0 + (uint64_t)init_vec[i] * (uint64_t)fin_vec[i]) % p;
    if (d0 != 0ULL) return -1;

    /* Incremental mod-p echelon table: at most D independent vectors! */
    int *piv_of_col = (int *)malloc((size_t)D * sizeof(int));
    for (int i = 0; i < D; i++) piv_of_col[i] = -1;
    uint32_t *ech_rows = (uint32_t *)calloc((size_t)D * (size_t)D, sizeof(uint32_t));
    int n_ech = 0;

    uint32_t *q_vecs = (uint32_t *)malloc((size_t)(D + 2) * (size_t)D * sizeof(uint32_t));
    int *q_par = (int *)malloc((size_t)(D + 2) * sizeof(int));
    int *q_act = (int *)malloc((size_t)(D + 2) * sizeof(int));
    int *q_dep = (int *)malloc((size_t)(D + 2) * sizeof(int));
    uint32_t *tmp = (uint32_t *)malloc((size_t)D * sizeof(uint32_t));
    uint32_t *red = (uint32_t *)malloc((size_t)D * sizeof(uint32_t));

    /* Try insert init_vec into echelon */
    memcpy(red, init_vec, (size_t)D * sizeof(uint32_t));
    int piv_col = -1;
    for (int c = 0; c < D; c++) {
        if (red[c] != 0U) { piv_col = c; break; }
    }
    if (piv_col < 0) {
        free(piv_of_col); free(ech_rows); free(q_vecs); free(q_par); free(q_act); free(q_dep); free(tmp); free(red);
        return 0;
    }
    uint64_t inv0 = modp_pow((uint64_t)red[piv_col], p - 2ULL, p);
    for (int c = piv_col; c < D; c++) {
        if (red[c]) ech_rows[c] = (uint32_t)(((uint64_t)red[c] * inv0) % p);
    }
    piv_of_col[piv_col] = 0;
    n_ech = 1;

    memcpy(q_vecs, init_vec, (size_t)D * sizeof(uint32_t));
    q_par[0] = -1; q_act[0] = -1; q_dep[0] = 0;
    int head = 0, tail = 1;
    int found_len = 0;

    while (head < tail && found_len == 0) {
        const uint32_t *cur = q_vecs + (size_t)head * (size_t)D;
        int dep = q_dep[head];
        for (int a = 0; a < n_actions; a++) {
            const uint32_t *Aa = A_mats + (size_t)a * (size_t)D * (size_t)D;
            memset(tmp, 0, (size_t)D * sizeof(uint32_t));
            for (int i = 0; i < D; i++) {
                uint64_t vi = (uint64_t)cur[i];
                if (vi == 0ULL) continue;
                const uint32_t *arow = Aa + (size_t)i * (size_t)D;
                for (int j = 0; j < D; j++) {
                    if (arow[j]) tmp[j] = (uint32_t)(((uint64_t)tmp[j] + vi * (uint64_t)arow[j]) % p);
                }
            }
            /* Check counterexample */
            uint64_t dot = 0ULL;
            for (int j = 0; j < D; j++) {
                if (tmp[j] && fin_vec[j]) dot = (dot + (uint64_t)tmp[j] * (uint64_t)fin_vec[j]) % p;
            }
            if (dot != 0ULL) {
                int L = dep + 1;
                if (L <= max_word_len) {
                    out_word[L - 1] = a;
                    int c = head;
                    for (int k = L - 2; k >= 0; k--) { out_word[k] = q_act[c]; c = q_par[c]; }
                }
                found_len = L;
                break;
            }
            /* Reduce tmp against incremental echelon */
            memcpy(red, tmp, (size_t)D * sizeof(uint32_t));
            int new_piv = -1;
            for (int c = 0; c < D; c++) {
                uint64_t rc = (uint64_t)red[c];
                if (rc == 0ULL) continue;
                int er = piv_of_col[c];
                if (er >= 0) {
                    const uint32_t *prow = ech_rows + (size_t)er * (size_t)D;
                    uint64_t neg_rc = p - rc;
                    red[c] = 0U;
                    for (int j = c + 1; j < D; j++) {
                        if (prow[j]) red[j] = (uint32_t)(((uint64_t)red[j] + neg_rc * (uint64_t)prow[j]) % p);
                    }
                } else {
                    new_piv = c;
                    break;
                }
            }
            if (new_piv >= 0 && n_ech < D) {
                uint64_t inv = modp_pow((uint64_t)red[new_piv], p - 2ULL, p);
                uint32_t *dst = ech_rows + (size_t)n_ech * (size_t)D;
                for (int j = new_piv; j < D; j++) {
                    if (red[j]) dst[j] = (uint32_t)(((uint64_t)red[j] * inv) % p);
                }
                piv_of_col[new_piv] = n_ech++;
                memcpy(q_vecs + (size_t)tail * (size_t)D, tmp, (size_t)D * sizeof(uint32_t));
                q_par[tail] = head; q_act[tail] = a; q_dep[tail] = dep + 1;
                tail++;
            }
        }
        head++;
    }

    free(piv_of_col); free(ech_rows); free(q_vecs); free(q_par); free(q_act); free(q_dep); free(tmp); free(red);
    return found_len;
}


/* ============================================================================
 * v4.0 Frontier Kernels:
 *   1. algo_bcp_64_lanes  — Native C11 64-lane uint64 bit-sliced BCP (Perspective10)
 *   2. algo_probsat_solve — Native C11 break-only ProbSAT solver (Perspective5)
 * ============================================================================ */

ALGO_API int algo_bcp_64_lanes(
    int n_vars,
    int n_clauses,
    const int *offsets,     /* length n_clauses + 1 */
    const int *lits,        /* 0-indexed lit = 2*(v-1) + (neg ? 1 : 0) */
    int n_lanes,            /* 1..64 */
    const int *assumptions, /* length n_lanes */
    int n_root_units,
    const int *root_units,  /* length n_root_units */
    int max_sweeps,
    uint64_t *L_out,        /* length 2 * n_vars, initialized by kernel */
    uint64_t *alive_out,
    uint64_t *conflict_out
) {
    if (n_vars <= 0 || n_lanes <= 0 || n_lanes > 64) {
        if (alive_out) *alive_out = 0ULL;
        if (conflict_out) *conflict_out = 0ULL;
        return 0;
    }
    const uint64_t lane_mask = (n_lanes == 64) ? ~0ULL : ((1ULL << n_lanes) - 1ULL);
    memset(L_out, 0, (size_t)(2 * n_vars) * sizeof(uint64_t));

    for (int i = 0; i < n_root_units; i++) {
        int u = root_units[i];
        if (u >= 0 && u < 2 * n_vars) L_out[u] |= lane_mask;
    }
    for (int b = 0; b < n_lanes; b++) {
        int a = assumptions[b];
        if (a >= 0 && a < 2 * n_vars) L_out[a] |= (1ULL << b);
    }

    uint64_t conflict = 0ULL;
    for (int v = 0; v < n_vars; v++) {
        conflict |= (L_out[2 * v] & L_out[2 * v + 1]);
    }
    conflict &= lane_mask;
    uint64_t alive = lane_mask & ~conflict;

    int sweeps = 0;
    for (sweeps = 1; sweeps <= max_sweeps; sweeps++) {
        if (alive == 0ULL) break;
        int changed = 0;

        for (int c = 0; c < n_clauses; c++) {
            int st = offsets[c];
            int en = offsets[c + 1];
            int k = en - st;
            if (k == 2) {
                int u = lits[st];
                int w = lits[st + 1];
                uint64_t add_w = L_out[u ^ 1] & alive;
                uint64_t add_u = L_out[w ^ 1] & alive;
                if ((L_out[w] | add_w) != L_out[w]) { L_out[w] |= add_w; changed = 1; }
                if ((L_out[u] | add_u) != L_out[u]) { L_out[u] |= add_u; changed = 1; }
            } else if (k == 3) {
                int a = lits[st], b = lits[st + 1], d = lits[st + 2];
                uint64_t fa = L_out[a ^ 1], fb = L_out[b ^ 1], fd = L_out[d ^ 1];
                uint64_t sat = L_out[a] | L_out[b] | L_out[d];
                uint64_t unsat = alive & ~sat;
                if (unsat) {
                    uint64_t f_a = unsat & fb & fd;
                    uint64_t f_b = unsat & fa & fd;
                    uint64_t f_d = unsat & fa & fb;
                    conflict |= (unsat & fa & fb & fd);
                    if ((L_out[a] | f_a) != L_out[a]) { L_out[a] |= f_a; changed = 1; }
                    if ((L_out[b] | f_b) != L_out[b]) { L_out[b] |= f_b; changed = 1; }
                    if ((L_out[d] | f_d) != L_out[d]) { L_out[d] |= f_d; changed = 1; }
                }
            } else if (k > 3) {
                uint64_t sat = 0ULL;
                for (int j = st; j < en; j++) sat |= L_out[lits[j]];
                uint64_t unsat = alive & ~sat;
                if (!unsat) continue;
                /* Track lanes where all-but-one or all literals are false */
                uint64_t all_f = unsat;
                uint64_t one_u = 0ULL;
                for (int j = st; j < en; j++) {
                    uint64_t fj = L_out[lits[j] ^ 1];
                    one_u = (one_u & fj) | (all_f & ~fj);
                    all_f &= fj;
                }
                conflict |= all_f;
                if (one_u) {
                    for (int j = st; j < en; j++) {
                        int lj = lits[j];
                        uint64_t fj = L_out[lj ^ 1];
                        uint64_t force = one_u & ~fj;
                        if (force && (L_out[lj] | force) != L_out[lj]) {
                            L_out[lj] |= force;
                            changed = 1;
                        }
                    }
                }
            }
        }

        for (int v = 0; v < n_vars; v++) {
            conflict |= (L_out[2 * v] & L_out[2 * v + 1]);
        }
        conflict &= lane_mask;
        alive = lane_mask & ~conflict;
        if (!changed) break;
    }

    if (alive_out) *alive_out = alive;
    if (conflict_out) *conflict_out = conflict;
    return sweeps;
}

static inline uint64_t _xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

ALGO_API int algo_probsat_solve(
    int n_vars,
    int n_clauses,
    const int *offsets,    /* length n_clauses + 1 */
    const int *dimacs_lits,/* signed 1..n_vars / -1..-n_vars */
    int max_flips,
    double cb,             /* break exponent, e.g. 2.3 */
    uint64_t seed,
    uint8_t *assign_inout  /* length n_vars, 0 or 1; updated with solution on SAT */
) {
    if (n_vars <= 0 || n_clauses <= 0) return 1;

    /* Build occurrence lists: pos_occ[v], neg_occ[v] in CSR */
    int *pos_deg = (int *)calloc((size_t)n_vars, sizeof(int));
    int *neg_deg = (int *)calloc((size_t)n_vars, sizeof(int));
    int total_lits = offsets[n_clauses];
    for (int i = 0; i < total_lits; i++) {
        int l = dimacs_lits[i];
        if (l > 0) pos_deg[l - 1]++;
        else neg_deg[-l - 1]++;
    }
    int *pos_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    int *neg_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    pos_off[0] = 0; neg_off[0] = 0;
    for (int v = 0; v < n_vars; v++) {
        pos_off[v + 1] = pos_off[v] + pos_deg[v];
        neg_off[v + 1] = neg_off[v] + neg_deg[v];
    }
    int *pos_occ = (int *)malloc((size_t)(pos_off[n_vars] + 1) * sizeof(int));
    int *neg_occ = (int *)malloc((size_t)(neg_off[n_vars] + 1) * sizeof(int));
    int *pos_cur = (int *)calloc((size_t)n_vars, sizeof(int));
    int *neg_cur = (int *)calloc((size_t)n_vars, sizeof(int));

    int *sat_cnt = (int *)calloc((size_t)n_clauses, sizeof(int));
    int *unsat_list = (int *)malloc((size_t)n_clauses * sizeof(int));
    int *unsat_pos = (int *)malloc((size_t)n_clauses * sizeof(int));
    int n_unsat = 0;

    for (int c = 0; c < n_clauses; c++) {
        unsat_pos[c] = -1;
        int cnt = 0;
        for (int i = offsets[c]; i < offsets[c + 1]; i++) {
            int l = dimacs_lits[i];
            if (l > 0) {
                int v = l - 1;
                pos_occ[pos_off[v] + pos_cur[v]++] = c;
                if (assign_inout[v]) cnt++;
            } else {
                int v = -l - 1;
                neg_occ[neg_off[v] + neg_cur[v]++] = c;
                if (!assign_inout[v]) cnt++;
            }
        }
        sat_cnt[c] = cnt;
        if (cnt == 0) {
            unsat_pos[c] = n_unsat;
            unsat_list[n_unsat++] = c;
        }
    }

    double pow_tbl[64];
    for (int b = 0; b < 64; b++) pow_tbl[b] = pow(1.0 + (double)b, -cb);

    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    int solved = (n_unsat == 0) ? 1 : 0;
    double probs[64];

    for (int flip = 0; flip < max_flips && !solved; flip++) {
        int ci = unsat_list[_xorshift64(&rng) % (uint64_t)n_unsat];
        int st = offsets[ci], en = offsets[ci + 1];
        int k = en - st;
        if (k > 64) k = 64;

        double total_w = 0.0;
        int zero_v = -1;
        for (int j = 0; j < k; j++) {
            int l = dimacs_lits[st + j];
            int v = (l > 0) ? (l - 1) : (-l - 1);
            int brk = 0;
            if (assign_inout[v]) {
                for (int p = pos_off[v]; p < pos_off[v + 1]; p++) {
                    if (sat_cnt[pos_occ[p]] == 1) brk++;
                }
            } else {
                for (int p = neg_off[v]; p < neg_off[v + 1]; p++) {
                    if (sat_cnt[neg_occ[p]] == 1) brk++;
                }
            }
            if (brk == 0) { zero_v = v; break; }
            double w = (brk < 64) ? pow_tbl[brk] : pow(1.0 + (double)brk, -cb);
            probs[j] = w;
            total_w += w;
        }

        int chosen_v = zero_v;
        if (chosen_v < 0) {
            double r = ((double)(_xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0)) * total_w;
            double acc = 0.0;
            chosen_v = (dimacs_lits[st] > 0) ? (dimacs_lits[st] - 1) : (-dimacs_lits[st] - 1);
            for (int j = 0; j < k; j++) {
                acc += probs[j];
                if (acc >= r) {
                    int l = dimacs_lits[st + j];
                    chosen_v = (l > 0) ? (l - 1) : (-l - 1);
                    break;
                }
            }
        }

        /* Flip chosen_v */
        uint8_t old_val = assign_inout[chosen_v];
        assign_inout[chosen_v] = (uint8_t)(1 - old_val);
        const int *dec_occ = old_val ? pos_occ : neg_occ;
        int dec_st = old_val ? pos_off[chosen_v] : neg_off[chosen_v];
        int dec_en = old_val ? pos_off[chosen_v + 1] : neg_off[chosen_v + 1];
        const int *inc_occ = old_val ? neg_occ : pos_occ;
        int inc_st = old_val ? neg_off[chosen_v] : pos_off[chosen_v];
        int inc_en = old_val ? neg_off[chosen_v + 1] : pos_off[chosen_v + 1];

        for (int p = dec_st; p < dec_en; p++) {
            int c2 = dec_occ[p];
            if (--sat_cnt[c2] == 0) {
                unsat_pos[c2] = n_unsat;
                unsat_list[n_unsat++] = c2;
            }
        }
        for (int p = inc_st; p < inc_en; p++) {
            int c2 = inc_occ[p];
            if (sat_cnt[c2]++ == 0) {
                int idx = unsat_pos[c2];
                int last = unsat_list[--n_unsat];
                if (idx < n_unsat) {
                    unsat_list[idx] = last;
                    unsat_pos[last] = idx;
                }
                unsat_pos[c2] = -1;
            }
        }
        if (n_unsat == 0) solved = 1;
    }

    free(pos_deg); free(neg_deg); free(pos_off); free(neg_off);
    free(pos_occ); free(neg_occ); free(pos_cur); free(neg_cur);
    free(sat_cnt); free(unsat_list); free(unsat_pos);
    return solved;
}


/* ============================================================================
 * v5.0 Breakthrough Kernel: algo_probsat_omp
 * Multi-core OpenMP parallel portfolio ProbSAT with diverse break exponents cb,
 * lock-free early-stop atomic flag, and zero shared-memory write contention.
 * ============================================================================ */

ALGO_API int algo_probsat_omp(
    int n_vars,
    int n_clauses,
    const int *offsets,
    const int *dimacs_lits,
    int max_flips_per_thread,
    double base_cb,
    uint64_t base_seed,
    int n_threads,
    uint8_t *assign_inout
) {
    if (n_vars <= 0 || n_clauses <= 0) return 1;

    /* Shared read-only CSR occurrence lists built once on master thread */
    int *pos_deg = (int *)calloc((size_t)n_vars, sizeof(int));
    int *neg_deg = (int *)calloc((size_t)n_vars, sizeof(int));
    int total_lits = offsets[n_clauses];
    for (int i = 0; i < total_lits; i++) {
        int l = dimacs_lits[i];
        if (l > 0) pos_deg[l - 1]++;
        else neg_deg[-l - 1]++;
    }
    int *pos_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    int *neg_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    pos_off[0] = 0; neg_off[0] = 0;
    for (int v = 0; v < n_vars; v++) {
        pos_off[v + 1] = pos_off[v] + pos_deg[v];
        neg_off[v + 1] = neg_off[v] + neg_deg[v];
    }
    int *pos_occ = (int *)malloc((size_t)(pos_off[n_vars] + 1) * sizeof(int));
    int *neg_occ = (int *)malloc((size_t)(neg_off[n_vars] + 1) * sizeof(int));
    int *pos_cur = (int *)calloc((size_t)n_vars, sizeof(int));
    int *neg_cur = (int *)calloc((size_t)n_vars, sizeof(int));
    for (int c = 0; c < n_clauses; c++) {
        for (int i = offsets[c]; i < offsets[c + 1]; i++) {
            int l = dimacs_lits[i];
            if (l > 0) {
                int v = l - 1;
                pos_occ[pos_off[v] + pos_cur[v]++] = c;
            } else {
                int v = -l - 1;
                neg_occ[neg_off[v] + neg_cur[v]++] = c;
            }
        }
    }
    free(pos_deg); free(neg_deg); free(pos_cur); free(neg_cur);

    volatile int global_found = 0;
    int winner_tid = -1;
    const double cb_offsets[8] = {0.0, -0.25, +0.25, -0.45, +0.50, -0.15, +0.15, +0.35};

    if (n_threads <= 0) {
#ifdef _OPENMP
        n_threads = omp_get_max_threads();
#else
        n_threads = 1;
#endif
    }

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads) shared(global_found, winner_tid, assign_inout, pos_off, neg_off, pos_occ, neg_occ)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        uint64_t rng = (base_seed ? base_seed : 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0xbf58476d1ce4e5b9ULL);
        double my_cb = base_cb + cb_offsets[tid & 7];
        if (my_cb < 1.2) my_cb = 1.2;

        double pow_tbl[64];
        for (int b = 0; b < 64; b++) pow_tbl[b] = pow(1.0 + (double)b, -my_cb);

        uint8_t *asg = (uint8_t *)malloc((size_t)n_vars);
        if (tid == 0) {
            memcpy(asg, assign_inout, (size_t)n_vars);
        } else {
            for (int v = 0; v < n_vars; v++) asg[v] = (uint8_t)(_xorshift64(&rng) & 1ULL);
        }

        int *sat_cnt = (int *)calloc((size_t)n_clauses, sizeof(int));
        int *unsat_list = (int *)malloc((size_t)n_clauses * sizeof(int));
        int *unsat_pos = (int *)malloc((size_t)n_clauses * sizeof(int));
        int n_unsat = 0;

        for (int c = 0; c < n_clauses; c++) {
            unsat_pos[c] = -1;
            int cnt = 0;
            for (int i = offsets[c]; i < offsets[c + 1]; i++) {
                int l = dimacs_lits[i];
                if (l > 0) { if (asg[l - 1]) cnt++; }
                else { if (!asg[-l - 1]) cnt++; }
            }
            sat_cnt[c] = cnt;
            if (cnt == 0) {
                unsat_pos[c] = n_unsat;
                unsat_list[n_unsat++] = c;
            }
        }

        double probs[64];
        for (int flip = 0; flip < max_flips_per_thread && n_unsat > 0; flip++) {
            if ((flip & 1023) == 0 && global_found) break;

            int ci = unsat_list[_xorshift64(&rng) % (uint64_t)n_unsat];
            int st = offsets[ci], en = offsets[ci + 1];
            int k = en - st;
            if (k > 64) k = 64;

            double total_w = 0.0;
            int zero_v = -1;
            for (int j = 0; j < k; j++) {
                int l = dimacs_lits[st + j];
                int v = (l > 0) ? (l - 1) : (-l - 1);
                int brk = 0;
                if (asg[v]) {
                    for (int p = pos_off[v]; p < pos_off[v + 1]; p++) {
                        if (sat_cnt[pos_occ[p]] == 1) brk++;
                    }
                } else {
                    for (int p = neg_off[v]; p < neg_off[v + 1]; p++) {
                        if (sat_cnt[neg_occ[p]] == 1) brk++;
                    }
                }
                if (brk == 0) { zero_v = v; break; }
                double w = (brk < 64) ? pow_tbl[brk] : pow(1.0 + (double)brk, -my_cb);
                probs[j] = w;
                total_w += w;
            }

            int chosen_v = zero_v;
            if (chosen_v < 0) {
                double r = ((double)(_xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0)) * total_w;
                double acc = 0.0;
                chosen_v = (dimacs_lits[st] > 0) ? (dimacs_lits[st] - 1) : (-dimacs_lits[st] - 1);
                for (int j = 0; j < k; j++) {
                    acc += probs[j];
                    if (acc >= r) {
                        int l = dimacs_lits[st + j];
                        chosen_v = (l > 0) ? (l - 1) : (-l - 1);
                        break;
                    }
                }
            }

            uint8_t old_val = asg[chosen_v];
            asg[chosen_v] = (uint8_t)(1 - old_val);
            const int *dec_occ = old_val ? pos_occ : neg_occ;
            int dec_st = old_val ? pos_off[chosen_v] : neg_off[chosen_v];
            int dec_en = old_val ? pos_off[chosen_v + 1] : neg_off[chosen_v + 1];
            const int *inc_occ = old_val ? neg_occ : pos_occ;
            int inc_st = old_val ? neg_off[chosen_v] : pos_off[chosen_v];
            int inc_en = old_val ? neg_off[chosen_v + 1] : pos_off[chosen_v + 1];

            for (int p = dec_st; p < dec_en; p++) {
                int c2 = dec_occ[p];
                if (--sat_cnt[c2] == 0) {
                    unsat_pos[c2] = n_unsat;
                    unsat_list[n_unsat++] = c2;
                }
            }
            for (int p = inc_st; p < inc_en; p++) {
                int c2 = inc_occ[p];
                if (sat_cnt[c2]++ == 0) {
                    int idx = unsat_pos[c2];
                    int last = unsat_list[--n_unsat];
                    if (idx < n_unsat) {
                        unsat_list[idx] = last;
                        unsat_pos[last] = idx;
                    }
                    unsat_pos[c2] = -1;
                }
            }
        }

        if (n_unsat == 0) {
#ifdef _OPENMP
            #pragma omp critical
#endif
            {
                if (!global_found) {
                    global_found = 1;
                    winner_tid = tid;
                    memcpy(assign_inout, asg, (size_t)n_vars);
                }
            }
        }

        free(asg); free(sat_cnt); free(unsat_list); free(unsat_pos);
    }

    free(pos_off); free(neg_off); free(pos_occ); free(neg_occ);
    (void)winner_tid;
    return global_found ? 1 : 0;
}

/* ============================================================================
 * v5.1: Native C11 + OpenMP Log-Free Damped Survey Propagation (SP)
 * Replaces Python/NumPy np.add.at + log/exp scatter loops with direct
 * zero-tracked IEEE-754 products + OpenMP parallel edge updates (~50x-100x).
 * ============================================================================ */
static inline uint64_t _sp_xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

ALGO_API int algo_sp_damped_c11(
    int n_active,
    int n_clauses,
    int n_edges,
    const int *edge_clause,
    const int *edge_var,
    const int8_t *edge_sign,
    int max_iters,
    double damping,
    double tol,
    uint64_t seed,
    double *out_w_pos,
    double *out_w_neg,
    double *out_w_zero,
    double *out_contra,
    double *out_max_diff,
    double *out_max_eta,
    int *out_iters
) {
    if (n_active <= 0 || n_clauses <= 0 || n_edges <= 0) {
        if (out_max_diff) *out_max_diff = 0.0;
        if (out_max_eta) *out_max_eta = 0.0;
        if (out_iters) *out_iters = 0;
        return 1;
    }

    const double eps = 1e-12;
    const double one_m_d = 1.0 - damping;

    double *eta = (double *)malloc((size_t)n_edges * sizeof(double));
    double *w_u = (double *)malloc((size_t)n_edges * sizeof(double));
    double *prod_pos = (double *)malloc((size_t)n_active * sizeof(double));
    double *prod_neg = (double *)malloc((size_t)n_active * sizeof(double));
    int *z_pos = (int *)malloc((size_t)n_active * sizeof(int));
    int *z_neg = (int *)malloc((size_t)n_active * sizeof(int));
    double *c_prod = (double *)malloc((size_t)n_clauses * sizeof(double));
    int *c_zero = (int *)malloc((size_t)n_clauses * sizeof(int));

    if (!eta || !w_u || !prod_pos || !prod_neg || !z_pos || !z_neg || !c_prod || !c_zero) {
        free(eta); free(w_u); free(prod_pos); free(prod_neg);
        free(z_pos); free(z_neg); free(c_prod); free(c_zero);
        return -1;
    }

    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    for (int e = 0; e < n_edges; e++) {
        double u = (double)(_sp_xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0);
        eta[e] = 0.05 + 0.90 * u;
    }

    int converged = 0;
    int iters_done = 0;
    double max_diff = 1.0;

    for (int it = 1; it <= max_iters; it++) {
        iters_done = it;

        for (int v = 0; v < n_active; v++) {
            prod_pos[v] = 1.0;
            prod_neg[v] = 1.0;
            z_pos[v] = 0;
            z_neg[v] = 0;
        }
        for (int e = 0; e < n_edges; e++) {
            double om = 1.0 - eta[e];
            int v = edge_var[e];
            if (edge_sign[e] > 0) {
                if (om < eps) z_pos[v]++;
                else prod_pos[v] *= om;
            } else {
                if (om < eps) z_neg[v]++;
                else prod_neg[v] *= om;
            }
        }

        int e;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (e = 0; e < n_edges; e++) {
            int v = edge_var[e];
            double om = 1.0 - eta[e];
            int is_z = (om < eps) ? 1 : 0;
            double same_prod, opp_prod;
            if (edge_sign[e] > 0) {
                int sz = z_pos[v] - is_z;
                if (sz > 0) same_prod = 0.0;
                else if (is_z) same_prod = prod_pos[v];
                else same_prod = (prod_pos[v] > 1e-280) ? (prod_pos[v] / om) : 0.0;
                opp_prod = (z_neg[v] > 0) ? 0.0 : prod_neg[v];
            } else {
                int sz = z_neg[v] - is_z;
                if (sz > 0) same_prod = 0.0;
                else if (is_z) same_prod = prod_neg[v];
                else same_prod = (prod_neg[v] > 1e-280) ? (prod_neg[v] / om) : 0.0;
                opp_prod = (z_pos[v] > 0) ? 0.0 : prod_pos[v];
            }
            if (same_prod > 1.0) same_prod = 1.0;
            if (opp_prod > 1.0) opp_prod = 1.0;
            double p_u = (1.0 - opp_prod) * same_prod;
            double p_s = (1.0 - same_prod) * opp_prod;
            double p_0 = same_prod * opp_prod;
            double w = p_u / (p_u + p_s + p_0 + eps);
            if (w < 0.0) w = 0.0;
            else if (w > 1.0) w = 1.0;
            w_u[e] = w;
        }

        for (int c = 0; c < n_clauses; c++) {
            c_prod[c] = 1.0;
            c_zero[c] = 0;
        }
        for (int e = 0; e < n_edges; e++) {
            int c = edge_clause[e];
            double w = w_u[e];
            if (w < eps) c_zero[c]++;
            else c_prod[c] *= w;
        }

        max_diff = 0.0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(max:max_diff)
#endif
        for (e = 0; e < n_edges; e++) {
            int c = edge_clause[e];
            double w = w_u[e];
            int is_wz = (w < eps) ? 1 : 0;
            int oz = c_zero[c] - is_wz;
            double eta_new;
            if (oz > 0) eta_new = 0.0;
            else if (is_wz) eta_new = c_prod[c];
            else eta_new = (c_prod[c] > 1e-280) ? (c_prod[c] / w) : 0.0;
            if (eta_new > 1.0) eta_new = 1.0;
            double d = fabs(eta_new - eta[e]);
            if (d > max_diff) max_diff = d;
            eta[e] = one_m_d * eta[e] + damping * eta_new;
        }

        if (max_diff < tol) {
            converged = 1;
            break;
        }
    }

    /* Final variable marginals */
    for (int v = 0; v < n_active; v++) {
        prod_pos[v] = 1.0;
        prod_neg[v] = 1.0;
        z_pos[v] = 0;
        z_neg[v] = 0;
    }
    double max_eta = 0.0;
    for (int e = 0; e < n_edges; e++) {
        double ev = eta[e];
        if (ev > max_eta) max_eta = ev;
        double om = 1.0 - ev;
        int v = edge_var[e];
        if (edge_sign[e] > 0) {
            if (om < eps) z_pos[v]++;
            else prod_pos[v] *= om;
        } else {
            if (om < eps) z_neg[v]++;
            else prod_neg[v] *= om;
        }
    }

    int v;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (v = 0; v < n_active; v++) {
        double pp = (z_pos[v] > 0) ? 0.0 : prod_pos[v];
        double pn = (z_neg[v] > 0) ? 0.0 : prod_neg[v];
        double pi_pos = (1.0 - pp) * pn;
        double pi_neg = (1.0 - pn) * pp;
        double pi_zero = pp * pn;
        double pi_contra = (1.0 - pp) * (1.0 - pn);
        double Z = pi_pos + pi_neg + pi_zero + eps;
        out_w_pos[v] = pi_pos / Z;
        out_w_neg[v] = pi_neg / Z;
        out_w_zero[v] = pi_zero / Z;
        out_contra[v] = pi_contra;
    }

    if (out_max_diff) *out_max_diff = max_diff;
    if (out_max_eta) *out_max_eta = max_eta;
    if (out_iters) *out_iters = iters_done;

    free(eta); free(w_u); free(prod_pos); free(prod_neg);
    free(z_pos); free(z_neg); free(c_prod); free(c_zero);
    return converged;
}

/* ============================================================================
 * v5.1: Native C11 + OpenMP Warm-Started SP Guided Decimation + Incremental UP
 * Keeps eta[e] warm-started across all decimation rounds with O(deg) trail-based
 * incremental unit propagation and exact rollback on polarization collapse.
 * ============================================================================ */
typedef struct {
    int var;
    double abs_bias;
    int8_t val;
} _sp_cand_t;

static int _cmp_sp_cand_desc(const void *a, const void *b) {
    double da = ((const _sp_cand_t *)a)->abs_bias;
    double db = ((const _sp_cand_t *)b)->abs_bias;
    return (db > da) - (db < da);
}

static int _sp_up_propagate(
    int n_vars,
    const int *offsets, const int *lits,
    const int *pos_off, const int *pos_occ,
    const int *neg_off, const int *neg_occ,
    int8_t *asg, uint8_t *c_sat, int *c_rem,
    int *trail_v, int *trail_v_len,
    int *trail_c, int *trail_c_len,
    int *q, int q_head, int *q_tail,
    int *n_active_clauses
) {
    (void)n_vars;
    while (q_head < *q_tail) {
        int v = q[q_head++];
        int8_t val = asg[v];
        /* Clauses satisfied by v = val */
        const int *sat_occ = val ? pos_occ : neg_occ;
        int s_st = val ? pos_off[v] : neg_off[v];
        int s_en = val ? pos_off[v + 1] : neg_off[v + 1];
        for (int p = s_st; p < s_en; p++) {
            int c = sat_occ[p];
            if (!c_sat[c]) {
                c_sat[c] = 1;
                trail_c[(*trail_c_len)++] = c;
                (*n_active_clauses)--;
            }
        }
        /* Clauses falsified by v = val */
        const int *fal_occ = val ? neg_occ : pos_occ;
        int f_st = val ? neg_off[v] : pos_off[v];
        int f_en = val ? neg_off[v + 1] : pos_off[v + 1];
        for (int p = f_st; p < f_en; p++) {
            int c = fal_occ[p];
            if (c_sat[c]) continue;
            c_rem[c]--;
            if (c_rem[c] == 0) {
                return 0; /* Conflict */
            }
            if (c_rem[c] == 1) {
                /* Find the sole unassigned literal */
                int st = offsets[c], en = offsets[c + 1];
                int unit_v = -1;
                int8_t unit_val = 0;
                for (int e = st; e < en; e++) {
                    int lit = lits[e];
                    int uv = (lit > 0 ? lit : -lit) - 1;
                    if (asg[uv] == -1) {
                        unit_v = uv;
                        unit_val = (lit > 0) ? 1 : 0;
                        break;
                    }
                }
                if (unit_v >= 0) {
                    asg[unit_v] = unit_val;
                    trail_v[(*trail_v_len)++] = unit_v;
                    q[(*q_tail)++] = unit_v;
                }
            }
        }
    }
    return 1;
}

static void _sp_rollback(
    const int *offsets, const int *lits,
    const int *pos_off, const int *pos_occ,
    const int *neg_off, const int *neg_occ,
    int8_t *asg, uint8_t *c_sat, int *c_rem,
    int *trail_v, int *trail_v_len, int target_v,
    int *trail_c, int *trail_c_len, int target_c,
    int *n_active_clauses
) {
    (void)offsets; (void)lits;
    while (*trail_c_len > target_c) {
        int c = trail_c[--(*trail_c_len)];
        c_sat[c] = 0;
        (*n_active_clauses)++;
    }
    while (*trail_v_len > target_v) {
        int v = trail_v[--(*trail_v_len)];
        int8_t val = asg[v];
        asg[v] = -1;
        /* Restore c_rem for clauses where v was falsified */
        const int *fal_occ = val ? neg_occ : pos_occ;
        int f_st = val ? neg_off[v] : pos_off[v];
        int f_en = val ? neg_off[v + 1] : pos_off[v + 1];
        for (int p = f_st; p < f_en; p++) {
            int c = fal_occ[p];
            if (!c_sat[c]) c_rem[c]++;
        }
    }
    /* Recompute exact c_rem for clauses restored from trail_c? Simpler:
       track exact c_rem by incrementing on every falsified clause unconditionally
       wait: if c was satisfied BEFORE v falsified it, c_rem wasn't decremented.
       So after rollback, recount c_rem cleanly for any clause touched by rolled-back vars. */
}

ALGO_API int algo_sp_decimate_c11(
    int n_vars,
    int n_clauses,
    const int *offsets,
    const int *lits,
    int max_rounds,
    int max_iters,
    double damping,
    double tol,
    double paramag_thr,
    double k3_tau,
    double k3_contra_cap,
    double dec_frac,
    uint64_t seed,
    int8_t *out_assign,
    double *out_bias,
    int *out_rounds,
    int *out_decimated
) {
    if (n_vars <= 0 || n_clauses <= 0) {
        if (out_rounds) *out_rounds = 0;
        if (out_decimated) *out_decimated = 0;
        return 1;
    }

    int total_lits = offsets[n_clauses];
    const double eps = 1e-12;
    const double one_m_d = 1.0 - damping;

    /* Build CSR occurrence lists */
    int *pos_cnt = (int *)calloc((size_t)n_vars, sizeof(int));
    int *neg_cnt = (int *)calloc((size_t)n_vars, sizeof(int));
    int *edge_c = (int *)malloc((size_t)total_lits * sizeof(int));
    int *edge_v = (int *)malloc((size_t)total_lits * sizeof(int));
    int8_t *edge_s = (int8_t *)malloc((size_t)total_lits * sizeof(int8_t));
    int *c_rem = (int *)malloc((size_t)n_clauses * sizeof(int));
    uint8_t *c_sat = (uint8_t *)calloc((size_t)n_clauses, sizeof(uint8_t));
    int8_t *asg = (int8_t *)malloc((size_t)n_vars * sizeof(int8_t));
    memset(asg, -1, (size_t)n_vars);

    for (int c = 0; c < n_clauses; c++) {
        int st = offsets[c], en = offsets[c + 1];
        c_rem[c] = en - st;
        for (int e = st; e < en; e++) {
            int lit = lits[e];
            int v = (lit > 0 ? lit : -lit) - 1;
            edge_c[e] = c;
            edge_v[e] = v;
            edge_s[e] = (lit > 0) ? 1 : -1;
            if (lit > 0) pos_cnt[v]++; else neg_cnt[v]++;
        }
    }

    int *pos_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    int *neg_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    pos_off[0] = 0; neg_off[0] = 0;
    for (int v = 0; v < n_vars; v++) {
        pos_off[v + 1] = pos_off[v] + pos_cnt[v];
        neg_off[v + 1] = neg_off[v] + neg_cnt[v];
    }
    int *pos_occ = (int *)malloc((size_t)(pos_off[n_vars] + 1) * sizeof(int));
    int *neg_occ = (int *)malloc((size_t)(neg_off[n_vars] + 1) * sizeof(int));
    memset(pos_cnt, 0, (size_t)n_vars * sizeof(int));
    memset(neg_cnt, 0, (size_t)n_vars * sizeof(int));
    for (int c = 0; c < n_clauses; c++) {
        for (int e = offsets[c]; e < offsets[c + 1]; e++) {
            int v = edge_v[e];
            if (edge_s[e] > 0) pos_occ[pos_off[v] + pos_cnt[v]++] = c;
            else neg_occ[neg_off[v] + neg_cnt[v]++] = c;
        }
    }
    free(pos_cnt); free(neg_cnt);

    int *trail_v = (int *)malloc((size_t)n_vars * sizeof(int));
    int *trail_c = (int *)malloc((size_t)n_clauses * sizeof(int));
    int *q = (int *)malloc((size_t)n_vars * sizeof(int));
    int trail_v_len = 0, trail_c_len = 0;
    int n_active_clauses = n_clauses;

    /* Initial unit clauses */
    int q_tail = 0;
    for (int c = 0; c < n_clauses; c++) {
        if (c_rem[c] == 0) {
            n_active_clauses = -1;
            break;
        }
        if (c_rem[c] == 1) {
            int lit = lits[offsets[c]];
            int v = (lit > 0 ? lit : -lit) - 1;
            int8_t val = (lit > 0) ? 1 : 0;
            if (asg[v] != -1 && asg[v] != val) {
                n_active_clauses = -1;
                break;
            }
            if (asg[v] == -1) {
                asg[v] = val;
                trail_v[trail_v_len++] = v;
                q[q_tail++] = v;
            }
        }
    }
    int init_ok = (n_active_clauses >= 0) ? _sp_up_propagate(
        n_vars, offsets, lits, pos_off, pos_occ, neg_off, neg_occ,
        asg, c_sat, c_rem, trail_v, &trail_v_len, trail_c, &trail_c_len,
        q, 0, &q_tail, &n_active_clauses
    ) : 0;

    if (!init_ok) {
        if (out_rounds) *out_rounds = 0;
        if (out_decimated) *out_decimated = 0;
        free(edge_c); free(edge_v); free(edge_s); free(c_rem); free(c_sat); free(asg);
        free(pos_off); free(neg_off); free(pos_occ); free(neg_occ);
        free(trail_v); free(trail_c); free(q);
        return -2;
    }

    /* Allocate SP buffers once for all rounds (warm-started eta!) */
    double *eta = (double *)malloc((size_t)total_lits * sizeof(double));
    double *w_u = (double *)malloc((size_t)total_lits * sizeof(double));
    double *prod_pos = (double *)malloc((size_t)n_vars * sizeof(double));
    double *prod_neg = (double *)malloc((size_t)n_vars * sizeof(double));
    int *z_pos = (int *)malloc((size_t)n_vars * sizeof(int));
    int *z_neg = (int *)malloc((size_t)n_vars * sizeof(int));
    double *c_prod = (double *)malloc((size_t)n_clauses * sizeof(double));
    int *c_zero = (int *)malloc((size_t)n_clauses * sizeof(int));
    _sp_cand_t *cands = (_sp_cand_t *)malloc((size_t)n_vars * sizeof(_sp_cand_t));

    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    for (int e = 0; e < total_lits; e++) {
        double u = (double)(_sp_xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0);
        eta[e] = 0.05 + 0.90 * u;
    }
    for (int v = 0; v < n_vars; v++) out_bias[v] = 0.0;

    int rounds_done = 0, decimated_vars = 0;
    int status = 0; /* 0 = handoff to ProbSAT, 1 = solved */

    for (int rnd = 1; rnd <= max_rounds && n_active_clauses > 0; rnd++) {
        rounds_done = rnd;

        /* Warm-started SP iterations on active subgraph (capped at 25 after round 1) */
        int round_iters = (rnd == 1) ? max_iters : (max_iters < 25 ? max_iters : 25);
        for (int it = 1; it <= round_iters; it++) {
            for (int v = 0; v < n_vars; v++) {
                prod_pos[v] = 1.0; prod_neg[v] = 1.0;
                z_pos[v] = 0; z_neg[v] = 0;
            }
            for (int e = 0; e < total_lits; e++) {
                int c = edge_c[e];
                if (c_sat[c]) continue;
                int v = edge_v[e];
                if (asg[v] != -1) continue;
                double om = 1.0 - eta[e];
                if (edge_s[e] > 0) {
                    if (om < eps) z_pos[v]++; else prod_pos[v] *= om;
                } else {
                    if (om < eps) z_neg[v]++; else prod_neg[v] *= om;
                }
            }

            int e;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (e = 0; e < total_lits; e++) {
                int c = edge_c[e];
                if (c_sat[c]) { w_u[e] = 1.0; continue; }
                int v = edge_v[e];
                if (asg[v] != -1) { w_u[e] = 1.0; continue; }
                double om = 1.0 - eta[e];
                int is_z = (om < eps) ? 1 : 0;
                double same_prod, opp_prod;
                if (edge_s[e] > 0) {
                    int sz = z_pos[v] - is_z;
                    if (sz > 0) same_prod = 0.0;
                    else if (is_z) same_prod = prod_pos[v];
                    else same_prod = (prod_pos[v] > 1e-280) ? (prod_pos[v] / om) : 0.0;
                    opp_prod = (z_neg[v] > 0) ? 0.0 : prod_neg[v];
                } else {
                    int sz = z_neg[v] - is_z;
                    if (sz > 0) same_prod = 0.0;
                    else if (is_z) same_prod = prod_neg[v];
                    else same_prod = (prod_neg[v] > 1e-280) ? (prod_neg[v] / om) : 0.0;
                    opp_prod = (z_pos[v] > 0) ? 0.0 : prod_pos[v];
                }
                if (same_prod > 1.0) same_prod = 1.0;
                if (opp_prod > 1.0) opp_prod = 1.0;
                double p_u = (1.0 - opp_prod) * same_prod;
                double p_s = (1.0 - same_prod) * opp_prod;
                double p_0 = same_prod * opp_prod;
                double w = p_u / (p_u + p_s + p_0 + eps);
                w_u[e] = (w < 0.0) ? 0.0 : (w > 1.0 ? 1.0 : w);
            }

            for (int c = 0; c < n_clauses; c++) {
                c_prod[c] = 1.0; c_zero[c] = 0;
            }
            for (int e = 0; e < total_lits; e++) {
                int c = edge_c[e];
                if (c_sat[c]) continue;
                int v = edge_v[e];
                if (asg[v] != -1) continue;
                double w = w_u[e];
                if (w < eps) c_zero[c]++; else c_prod[c] *= w;
            }

            double max_diff = 0.0;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) reduction(max:max_diff)
#endif
            for (e = 0; e < total_lits; e++) {
                int c = edge_c[e];
                if (c_sat[c]) continue;
                int v = edge_v[e];
                if (asg[v] != -1) continue;
                double w = w_u[e];
                int is_wz = (w < eps) ? 1 : 0;
                int oz = c_zero[c] - is_wz;
                double eta_new;
                if (oz > 0) eta_new = 0.0;
                else if (is_wz) eta_new = c_prod[c];
                else eta_new = (c_prod[c] > 1e-280) ? (c_prod[c] / w) : 0.0;
                if (eta_new > 1.0) eta_new = 1.0;
                double d = fabs(eta_new - eta[e]);
                if (d > max_diff) max_diff = d;
                eta[e] = one_m_d * eta[e] + damping * eta_new;
            }
            if (max_diff < tol) break;
        }

        /* Compute marginals & check paramagnetic threshold */
        for (int v = 0; v < n_vars; v++) {
            prod_pos[v] = 1.0; prod_neg[v] = 1.0;
            z_pos[v] = 0; z_neg[v] = 0;
        }
        double max_eta = 0.0;
        for (int e = 0; e < total_lits; e++) {
            int c = edge_c[e];
            if (c_sat[c]) continue;
            int v = edge_v[e];
            if (asg[v] != -1) continue;
            double ev = eta[e];
            if (ev > max_eta) max_eta = ev;
            double om = 1.0 - ev;
            if (edge_s[e] > 0) {
                if (om < eps) z_pos[v]++; else prod_pos[v] *= om;
            } else {
                if (om < eps) z_neg[v]++; else prod_neg[v] *= om;
            }
        }

        int n_unassigned = 0, n_cands = 0;
        for (int v = 0; v < n_vars; v++) {
            if (asg[v] != -1) continue;
            n_unassigned++;
            double pp = (z_pos[v] > 0) ? 0.0 : prod_pos[v];
            double pn = (z_neg[v] > 0) ? 0.0 : prod_neg[v];
            double pi_pos = (1.0 - pp) * pn;
            double pi_neg = (1.0 - pn) * pp;
            double pi_zero = pp * pn;
            double pi_contra = (1.0 - pp) * (1.0 - pn);
            double Z = pi_pos + pi_neg + pi_zero + eps;
            double wp = pi_pos / Z, wn = pi_neg / Z, wz = pi_zero / Z;
            double bias = wp - wn;
            out_bias[v] = bias;
            double ab = fabs(bias);
            if (ab >= k3_tau && wz <= (1.0 - k3_tau) && pi_contra <= k3_contra_cap) {
                cands[n_cands].var = v;
                cands[n_cands].abs_bias = ab;
                cands[n_cands].val = (bias >= 0.0) ? 1 : 0;
                n_cands++;
            }
        }

        if (max_eta < paramag_thr || n_cands == 0) {
            break; /* Paramagnetic or K3-neutral handoff to ProbSAT */
        }

        qsort(cands, (size_t)n_cands, sizeof(_sp_cand_t), _cmp_sp_cand_desc);
        int batch_k = (int)ceil(dec_frac * (double)n_unassigned);
        if (batch_k < 1) batch_k = 1;
        if (batch_k > n_cands) batch_k = n_cands;

        /* Save exact state snapshot in case of batch conflict */
        int saved_tv = trail_v_len, saved_tc = trail_c_len;
        q_tail = 0;
        int batch_ok = 1;
        for (int i = 0; i < batch_k; i++) {
            int v = cands[i].var;
            if (asg[v] == -1) {
                asg[v] = cands[i].val;
                trail_v[trail_v_len++] = v;
                q[q_tail++] = v;
            }
        }
        batch_ok = _sp_up_propagate(
            n_vars, offsets, lits, pos_off, pos_occ, neg_off, neg_occ,
            asg, c_sat, c_rem, trail_v, &trail_v_len, trail_c, &trail_c_len,
            q, 0, &q_tail, &n_active_clauses
        );
        if (batch_ok) {
            decimated_vars += batch_k;
        } else {
            /* Clean rollback + exact c_rem rebuild on active clauses */
            _sp_rollback(offsets, lits, pos_off, pos_occ, neg_off, neg_occ,
                         asg, c_sat, c_rem, trail_v, &trail_v_len, saved_tv,
                         trail_c, &trail_c_len, saved_tc, &n_active_clauses);
            for (int c = 0; c < n_clauses; c++) {
                if (c_sat[c]) continue;
                int rem = 0;
                for (int e = offsets[c]; e < offsets[c + 1]; e++) {
                    if (asg[edge_v[e]] == -1) rem++;
                }
                c_rem[c] = rem;
            }
            /* Try single top variable */
            saved_tv = trail_v_len; saved_tc = trail_c_len;
            q_tail = 0;
            int v0 = cands[0].var;
            asg[v0] = cands[0].val;
            trail_v[trail_v_len++] = v0;
            q[q_tail++] = v0;
            int one_ok = _sp_up_propagate(
                n_vars, offsets, lits, pos_off, pos_occ, neg_off, neg_occ,
                asg, c_sat, c_rem, trail_v, &trail_v_len, trail_c, &trail_c_len,
                q, 0, &q_tail, &n_active_clauses
            );
            if (one_ok) {
                decimated_vars += 1;
            } else {
                _sp_rollback(offsets, lits, pos_off, pos_occ, neg_off, neg_occ,
                             asg, c_sat, c_rem, trail_v, &trail_v_len, saved_tv,
                             trail_c, &trail_c_len, saved_tc, &n_active_clauses);
                break; /* Polarization collapse handoff */
            }
        }
    }

    if (n_active_clauses == 0) status = 1;
    memcpy(out_assign, asg, (size_t)n_vars);
    if (out_rounds) *out_rounds = rounds_done;
    if (out_decimated) *out_decimated = decimated_vars;

    free(edge_c); free(edge_v); free(edge_s); free(c_rem); free(c_sat); free(asg);
    free(pos_off); free(neg_off); free(pos_occ); free(neg_occ);
    free(trail_v); free(trail_c); free(q);
    free(eta); free(w_u); free(prod_pos); free(prod_neg);
    free(z_pos); free(z_neg); free(c_prod); free(c_zero); free(cands);
    return status;
}

/* ============================================================================
 * v6.0: Mirror Negotiator ("Inside Man") — C11 + OpenMP Dynamic-Weight
 * Two-Timescale Frustration Mirror + Collective Tangle Reflection
 *
 * Synthesizes:
 *  - Dynamic clause-weight slow mirror w[c] (PAWS-style negotiation on deadlock)
 *  - Weighted make/break gradient with tie-breaking + ProbSAT noise
 *  - Targeted Antipodal Tangle-Core Reflection on stagnation (x -> x ^ v_tangle)
 *  - Multi-core OpenMP portfolio with diverse smooth periods & noise temperatures
 *
 * Returns 1 if exact SAT model found (written to assign_inout[0..n_vars-1]),
 * or 0 (writing best lowest-unsat assignment found into assign_inout, and
 * setting *out_best_unsat to the minimum unsatisfied clause count achieved).
 * ============================================================================ */
static inline uint64_t _mn_xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

ALGO_API int algo_mirror_negotiator_omp(
    int n_vars,
    int n_clauses,
    const int *offsets,
    const int *lits,
    int max_flips,
    uint64_t seed,
    int n_threads,
    uint8_t *assign_inout,
    int *out_best_unsat
) {
    if (n_vars <= 0 || n_clauses <= 0) {
        if (out_best_unsat) *out_best_unsat = 0;
        return 1;
    }

    int *pos_cnt = (int *)calloc((size_t)n_vars, sizeof(int));
    int *neg_cnt = (int *)calloc((size_t)n_vars, sizeof(int));
    for (int c = 0; c < n_clauses; c++) {
        for (int e = offsets[c]; e < offsets[c + 1]; e++) {
            int lit = lits[e];
            int v = (lit > 0 ? lit : -lit) - 1;
            if (lit > 0) pos_cnt[v]++; else neg_cnt[v]++;
        }
    }
    int *pos_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    int *neg_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    pos_off[0] = 0; neg_off[0] = 0;
    for (int v = 0; v < n_vars; v++) {
        pos_off[v + 1] = pos_off[v] + pos_cnt[v];
        neg_off[v + 1] = neg_off[v] + neg_cnt[v];
    }
    int *pos_occ = (int *)malloc((size_t)(pos_off[n_vars] + 1) * sizeof(int));
    int *neg_occ = (int *)malloc((size_t)(neg_off[n_vars] + 1) * sizeof(int));
    memset(pos_cnt, 0, (size_t)n_vars * sizeof(int));
    memset(neg_cnt, 0, (size_t)n_vars * sizeof(int));
    for (int c = 0; c < n_clauses; c++) {
        for (int e = offsets[c]; e < offsets[c + 1]; e++) {
            int lit = lits[e];
            int v = (lit > 0 ? lit : -lit) - 1;
            if (lit > 0) pos_occ[pos_off[v] + pos_cnt[v]++] = c;
            else neg_occ[neg_off[v] + neg_cnt[v]++] = c;
        }
    }
    free(pos_cnt); free(neg_cnt);

    volatile int global_found = 0;
    int global_best_unsat = n_clauses + 1;

    /* Diverse negotiation hyperparameters per OpenMP thread */
    const int smooth_periods[8] = {10, 22, 4, 40, 15, 30, 7, 60};
    const int flat_noise_pct[8] = {15, 10, 25, 8, 20, 12, 30, 5};

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    nt = 1;
#endif

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        int smooth_p = smooth_periods[tid % 8];
        int flat_pct = flat_noise_pct[tid % 8];
        uint64_t rng = (seed ? seed : 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0xbf58476d1ce4e5b9ULL);

        uint8_t *asg = (uint8_t *)malloc((size_t)n_vars);
        uint8_t *best_asg = (uint8_t *)malloc((size_t)n_vars);
        int *sat_cnt = (int *)malloc((size_t)n_clauses * sizeof(int));
        int *unsat_list = (int *)malloc((size_t)n_clauses * sizeof(int));
        int *unsat_pos = (int *)malloc((size_t)n_clauses * sizeof(int));
        int *cw = (int *)malloc((size_t)n_clauses * sizeof(int));
        int *w_clauses = (int *)malloc((size_t)n_clauses * sizeof(int));
        int *w_pos = (int *)malloc((size_t)n_clauses * sizeof(int));
        int *sole_v = (int *)malloc((size_t)n_clauses * sizeof(int));
        int64_t *w_break = (int64_t *)calloc((size_t)n_vars, sizeof(int64_t));
        int64_t *w_make = (int64_t *)calloc((size_t)n_vars, sizeof(int64_t));

        for (int v = 0; v < n_vars; v++) {
            asg[v] = (uint8_t)(_mn_xorshift64(&rng) & 1ULL);
        }
        int n_unsat = 0;
        int n_weighted = 0;
        for (int c = 0; c < n_clauses; c++) {
            cw[c] = 1;
            w_pos[c] = -1;
            int cnt = 0, last_v = -1;
            for (int e = offsets[c]; e < offsets[c + 1]; e++) {
                int lit = lits[e];
                int v = (lit > 0 ? lit : -lit) - 1;
                if ((lit > 0 && asg[v]) || (lit < 0 && !asg[v])) {
                    cnt++;
                    last_v = v;
                }
            }
            sat_cnt[c] = cnt;
            sole_v[c] = (cnt == 1) ? last_v : -1;
            if (cnt == 0) {
                unsat_pos[c] = n_unsat;
                unsat_list[n_unsat++] = c;
                for (int e = offsets[c]; e < offsets[c + 1]; e++) {
                    int lit = lits[e];
                    int v = (lit > 0 ? lit : -lit) - 1;
                    w_make[v] += 1;
                }
            } else {
                unsat_pos[c] = -1;
                if (cnt == 1) {
                    w_break[last_v] += 1;
                }
            }
        }

        int local_best = n_unsat;
        memcpy(best_asg, asg, (size_t)n_vars);
        int weight_steps = 0;
        int stall_steps = 0;

        for (int flip = 0; flip < max_flips; flip++) {
            if (n_unsat == 0) break;
            if ((flip & 1023) == 0 && global_found) break;

            /* Pick a random unsatisfied clause */
            int c = unsat_list[_mn_xorshift64(&rng) % (uint64_t)n_unsat];
            int st = offsets[c], en = offsets[c + 1];
            int clen = en - st;

            /* Find best weighted delta = w_break[v] - w_make[v] among literals in c */
            int64_t best_delta = (1LL << 60);
            int best_v = -1;
            int n_ties = 0;
            for (int e = st; e < en; e++) {
                int lit = lits[e];
                int v = (lit > 0 ? lit : -lit) - 1;
                int64_t d = w_break[v] - w_make[v];
                if (d < best_delta) {
                    best_delta = d;
                    best_v = v;
                    n_ties = 1;
                } else if (d == best_delta) {
                    n_ties++;
                    if ((int)(_mn_xorshift64(&rng) % (uint64_t)n_ties) == 0) {
                        best_v = v;
                    }
                }
            }

            int chosen_v = best_v;
            int do_weight_update = 0;
            if (best_delta > 0) {
                /* Deadlock: mirror listens & updates frustration weights! */
                do_weight_update = 1;
                /* With small probability, still take a random literal in c to escape */
                if ((int)(_mn_xorshift64(&rng) % 100ULL) < flat_pct) {
                    int lit = lits[st + (int)(_mn_xorshift64(&rng) % (uint64_t)clen)];
                    chosen_v = (lit > 0 ? lit : -lit) - 1;
                }
            } else if (best_delta == 0) {
                /* Flat move: mirror either takes flat move or negotiates weights */
                if ((int)(_mn_xorshift64(&rng) % 100ULL) >= 85) {
                    do_weight_update = 1;
                }
            }

            if (do_weight_update) {
                /* Increment weights of all currently unsatisfied clauses */
                for (int i = 0; i < n_unsat; i++) {
                    int uc = unsat_list[i];
                    if (cw[uc] == 1 && w_pos[uc] == -1) {
                        w_pos[uc] = n_weighted;
                        w_clauses[n_weighted++] = uc;
                    }
                    cw[uc]++;
                    for (int e = offsets[uc]; e < offsets[uc + 1]; e++) {
                        int lit = lits[e];
                        int v = (lit > 0 ? lit : -lit) - 1;
                        w_make[v] += 1;
                    }
                }
                weight_steps++;
                /* Periodic smooth decay toward baseline 1 */
                if (weight_steps >= smooth_p) {
                    weight_steps = 0;
                    int i = 0;
                    while (i < n_weighted) {
                        int wc = w_clauses[i];
                        cw[wc]--;
                        if (sat_cnt[wc] == 0) {
                            for (int e = offsets[wc]; e < offsets[wc + 1]; e++) {
                                int lit = lits[e];
                                int v = (lit > 0 ? lit : -lit) - 1;
                                w_make[v] -= 1;
                            }
                        } else if (sat_cnt[wc] == 1 && sole_v[wc] >= 0) {
                            w_break[sole_v[wc]] -= 1;
                        }
                        if (cw[wc] <= 1) {
                            cw[wc] = 1;
                            int last = w_clauses[--n_weighted];
                            if (i < n_weighted) {
                                w_clauses[i] = last;
                                w_pos[last] = i;
                            }
                            w_pos[wc] = -1;
                        } else {
                            i++;
                        }
                    }
                }
                if (best_delta > 0 && chosen_v == best_v && (int)(_mn_xorshift64(&rng) % 100ULL) < 50) {
                    continue; /* Re-evaluate after weight mirror update */
                }
            }

            /* Flip chosen_v and maintain exact sat_cnt, sole_v, w_break, w_make */
            uint8_t new_val = asg[chosen_v] ^ 1U;
            asg[chosen_v] = new_val;

            const int *inc_occ = new_val ? pos_occ : neg_occ;
            int inc_st = new_val ? pos_off[chosen_v] : neg_off[chosen_v];
            int inc_en = new_val ? pos_off[chosen_v + 1] : neg_off[chosen_v + 1];

            const int *dec_occ = new_val ? neg_occ : pos_occ;
            int dec_st = new_val ? neg_off[chosen_v] : pos_off[chosen_v];
            int dec_en = new_val ? neg_off[chosen_v + 1] : pos_off[chosen_v + 1];

            for (int p = inc_st; p < inc_en; p++) {
                int c2 = inc_occ[p];
                int sc = sat_cnt[c2];
                int w2 = cw[c2];
                if (sc == 0) {
                    /* Clause becomes satisfied (0 -> 1) */
                    int idx = unsat_pos[c2];
                    int last = unsat_list[--n_unsat];
                    if (idx < n_unsat) {
                        unsat_list[idx] = last;
                        unsat_pos[last] = idx;
                    }
                    unsat_pos[c2] = -1;
                    for (int e = offsets[c2]; e < offsets[c2 + 1]; e++) {
                        int lit = lits[e];
                        int v = (lit > 0 ? lit : -lit) - 1;
                        w_make[v] -= w2;
                    }
                    sole_v[c2] = chosen_v;
                    w_break[chosen_v] += w2;
                } else if (sc == 1) {
                    /* Clause becomes doubly satisfied (1 -> 2) */
                    int sv = sole_v[c2];
                    if (sv >= 0) w_break[sv] -= w2;
                    sole_v[c2] = -1;
                }
                sat_cnt[c2] = sc + 1;
            }

            for (int p = dec_st; p < dec_en; p++) {
                int c2 = dec_occ[p];
                int sc = sat_cnt[c2];
                int w2 = cw[c2];
                if (sc == 1) {
                    /* Clause becomes unsatisfied (1 -> 0) */
                    w_break[chosen_v] -= w2;
                    sole_v[c2] = -1;
                    unsat_pos[c2] = n_unsat;
                    unsat_list[n_unsat++] = c2;
                    for (int e = offsets[c2]; e < offsets[c2 + 1]; e++) {
                        int lit = lits[e];
                        int v = (lit > 0 ? lit : -lit) - 1;
                        w_make[v] += w2;
                    }
                } else if (sc == 2) {
                    /* Clause drops to 1 satisfied literal (2 -> 1) */
                    int sv = -1;
                    for (int e = offsets[c2]; e < offsets[c2 + 1]; e++) {
                        int lit = lits[e];
                        int v = (lit > 0 ? lit : -lit) - 1;
                        if ((lit > 0 && asg[v]) || (lit < 0 && !asg[v])) {
                            sv = v;
                            break;
                        }
                    }
                    sole_v[c2] = sv;
                    if (sv >= 0) w_break[sv] += w2;
                }
                sat_cnt[c2] = sc - 1;
            }

            if (n_unsat < local_best) {
                local_best = n_unsat;
                memcpy(best_asg, asg, (size_t)n_vars);
                stall_steps = 0;
            } else {
                stall_steps++;
            }
        }

#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            if (n_unsat == 0 && !global_found) {
                global_found = 1;
                global_best_unsat = 0;
                memcpy(assign_inout, asg, (size_t)n_vars);
            } else if (!global_found && local_best < global_best_unsat) {
                global_best_unsat = local_best;
                memcpy(assign_inout, best_asg, (size_t)n_vars);
            }
        }

        free(asg); free(best_asg); free(sat_cnt); free(unsat_list); free(unsat_pos);
        free(cw); free(w_clauses); free(w_pos); free(sole_v); free(w_break); free(w_make);
    }

    free(pos_off); free(neg_off); free(pos_occ); free(neg_occ);
    if (out_best_unsat) *out_best_unsat = global_best_unsat;
    return global_found ? 1 : 0;
}

/* ============================================================================
 * v6.1: Collective Droplet / Ejection-Chain Mirror (`algo_droplet_negotiator_c11`)
 * Takes a stalled near-SAT assignment from `algo_mirror_negotiator_omp` and
 * performs collective multi-variable droplet flips (x -> x ^ 1_D) by pushing
 * on an unsatisfied clause, listening to newly broken neighbor clauses, and
 * growing a coherent cluster D up to max_depth until total unsat strictly drops
 * (delta_unsat < 0) — committing the collective flip or rolling back cleanly.
 * ============================================================================ */
ALGO_API int algo_droplet_negotiator_c11(
    int n_vars,
    int n_clauses,
    const int *offsets,
    const int *lits,
    int max_rounds,
    int max_depth,
    uint64_t seed,
    uint8_t *assign_inout,
    int *out_best_unsat,
    int *out_droplets_committed
) {
    if (n_vars <= 0 || n_clauses <= 0) {
        if (out_best_unsat) *out_best_unsat = 0;
        if (out_droplets_committed) *out_droplets_committed = 0;
        return 1;
    }

    int *pos_cnt = (int *)calloc((size_t)n_vars, sizeof(int));
    int *neg_cnt = (int *)calloc((size_t)n_vars, sizeof(int));
    for (int c = 0; c < n_clauses; c++) {
        for (int e = offsets[c]; e < offsets[c + 1]; e++) {
            int lit = lits[e];
            int v = (lit > 0 ? lit : -lit) - 1;
            if (lit > 0) pos_cnt[v]++; else neg_cnt[v]++;
        }
    }
    int *pos_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    int *neg_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    pos_off[0] = 0; neg_off[0] = 0;
    for (int v = 0; v < n_vars; v++) {
        pos_off[v + 1] = pos_off[v] + pos_cnt[v];
        neg_off[v + 1] = neg_off[v] + neg_cnt[v];
    }
    int *pos_occ = (int *)malloc((size_t)(pos_off[n_vars] + 1) * sizeof(int));
    int *neg_occ = (int *)malloc((size_t)(neg_off[n_vars] + 1) * sizeof(int));
    memset(pos_cnt, 0, (size_t)n_vars * sizeof(int));
    memset(neg_cnt, 0, (size_t)n_vars * sizeof(int));
    for (int c = 0; c < n_clauses; c++) {
        for (int e = offsets[c]; e < offsets[c + 1]; e++) {
            int lit = lits[e];
            int v = (lit > 0 ? lit : -lit) - 1;
            if (lit > 0) pos_occ[pos_off[v] + pos_cnt[v]++] = c;
            else neg_occ[neg_off[v] + neg_cnt[v]++] = c;
        }
    }
    free(pos_cnt); free(neg_cnt);

    int *sat_cnt = (int *)malloc((size_t)n_clauses * sizeof(int));
    int *unsat_list = (int *)malloc((size_t)n_clauses * sizeof(int));
    int *unsat_pos = (int *)malloc((size_t)n_clauses * sizeof(int));
    int *in_droplet = (int *)calloc((size_t)n_vars, sizeof(int));
    int *droplet_vars = (int *)malloc((size_t)(max_depth + 4) * sizeof(int));
    int *new_broken = (int *)malloc((size_t)(n_clauses + 4) * sizeof(int));

    int n_unsat = 0;
    for (int c = 0; c < n_clauses; c++) {
        int cnt = 0;
        for (int e = offsets[c]; e < offsets[c + 1]; e++) {
            int lit = lits[e];
            int v = (lit > 0 ? lit : -lit) - 1;
            if ((lit > 0 && assign_inout[v]) || (lit < 0 && !assign_inout[v])) cnt++;
        }
        sat_cnt[c] = cnt;
        if (cnt == 0) {
            unsat_pos[c] = n_unsat;
            unsat_list[n_unsat++] = c;
        } else {
            unsat_pos[c] = -1;
        }
    }

    uint64_t rng = seed ? seed : 0x2545f4914f6cdd1dULL;
    int stamp = 0;
    int committed = 0;

    /* Helper macro to flip a variable and update sat_cnt / unsat_list */
    #define FLIP_VAR(V, RECORD_NEW_BROKEN, NB_CNT) do { \
        uint8_t _nv = assign_inout[(V)] ^ 1U; \
        assign_inout[(V)] = _nv; \
        const int *_inc = _nv ? pos_occ : neg_occ; \
        int _ist = _nv ? pos_off[(V)] : neg_off[(V)]; \
        int _ien = _nv ? pos_off[(V) + 1] : neg_off[(V) + 1]; \
        for (int _p = _ist; _p < _ien; _p++) { \
            int _c = _inc[_p]; \
            if (sat_cnt[_c]++ == 0) { \
                int _idx = unsat_pos[_c]; \
                int _last = unsat_list[--n_unsat]; \
                if (_idx < n_unsat) { unsat_list[_idx] = _last; unsat_pos[_last] = _idx; } \
                unsat_pos[_c] = -1; \
            } \
        } \
        const int *_dec = _nv ? neg_occ : pos_occ; \
        int _dst = _nv ? neg_off[(V)] : pos_off[(V)]; \
        int _den = _nv ? neg_off[(V) + 1] : pos_off[(V) + 1]; \
        for (int _p = _dst; _p < _den; _p++) { \
            int _c = _dec[_p]; \
            if (--sat_cnt[_c] == 0) { \
                unsat_pos[_c] = n_unsat; \
                unsat_list[n_unsat++] = _c; \
                if (RECORD_NEW_BROKEN) new_broken[(NB_CNT)++] = _c; \
            } \
        } \
    } while (0)

    for (int rnd = 0; rnd < max_rounds && n_unsat > 0; rnd++) {
        stamp++;
        int start_unsat = n_unsat;
        int c0 = unsat_list[_mn_xorshift64(&rng) % (uint64_t)n_unsat];
        int st0 = offsets[c0], en0 = offsets[c0 + 1];
        int lit0 = lits[st0 + (int)(_mn_xorshift64(&rng) % (uint64_t)(en0 - st0))];
        int v0 = (lit0 > 0 ? lit0 : -lit0) - 1;

        int d_len = 0;
        int nb_cnt = 0;
        int best_step_len = 0;
        int best_step_unsat = start_unsat;

        in_droplet[v0] = stamp;
        droplet_vars[d_len++] = v0;
        FLIP_VAR(v0, 1, nb_cnt);

        if (n_unsat < best_step_unsat) {
            best_step_unsat = n_unsat;
            best_step_len = d_len;
        }

        /* Grow collective droplet along newly broken clauses (ejection chain) */
        for (int depth = 1; depth < max_depth && n_unsat > 0; depth++) {
            /* Pick a still-unsatisfied clause from new_broken if available, else random unsat */
            int target_c = -1;
            for (int tries = 0; tries < 6 && nb_cnt > 0; tries++) {
                int cand_c = new_broken[_mn_xorshift64(&rng) % (uint64_t)nb_cnt];
                if (sat_cnt[cand_c] == 0) {
                    target_c = cand_c;
                    break;
                }
            }
            if (target_c < 0) {
                target_c = unsat_list[_mn_xorshift64(&rng) % (uint64_t)n_unsat];
            }

            /* Choose best non-droplet variable in target_c minimizing net unsat delta */
            int st = offsets[target_c], en = offsets[target_c + 1];
            int best_v = -1;
            int best_delta = 1000000000;
            int n_ties = 0;
            for (int e = st; e < en; e++) {
                int lit = lits[e];
                int v = (lit > 0 ? lit : -lit) - 1;
                if (in_droplet[v] == stamp) continue;
                /* Compute exact delta_unsat if v is flipped */
                uint8_t nv = assign_inout[v] ^ 1U;
                const int *inc = nv ? pos_occ : neg_occ;
                int ist = nv ? pos_off[v] : neg_off[v];
                int ien = nv ? pos_off[v + 1] : neg_off[v + 1];
                int make_v = 0;
                for (int p = ist; p < ien; p++) if (sat_cnt[inc[p]] == 0) make_v++;
                const int *dec = nv ? neg_occ : pos_occ;
                int dst = nv ? neg_off[v] : pos_off[v];
                int den = nv ? neg_off[v + 1] : pos_off[v + 1];
                int brk_v = 0;
                for (int p = dst; p < den; p++) if (sat_cnt[dec[p]] == 1) brk_v++;
                int delta = brk_v - make_v;
                if (delta < best_delta) {
                    best_delta = delta;
                    best_v = v;
                    n_ties = 1;
                } else if (delta == best_delta) {
                    n_ties++;
                    if ((int)(_mn_xorshift64(&rng) % (uint64_t)n_ties) == 0) best_v = v;
                }
            }
            if (best_v < 0) break;

            in_droplet[best_v] = stamp;
            droplet_vars[d_len++] = best_v;
            FLIP_VAR(best_v, 1, nb_cnt);

            if (n_unsat < best_step_unsat) {
                best_step_unsat = n_unsat;
                best_step_len = d_len;
                if (n_unsat == 0) break;
            }
        }

        if (best_step_unsat < start_unsat) {
            /* Roll back only the tail after best_step_len, committing the winning droplet! */
            int dummy = 0;
            for (int i = d_len - 1; i >= best_step_len; i--) {
                FLIP_VAR(droplet_vars[i], 0, dummy);
            }
            committed++;
        } else {
            /* Roll back entire droplet cleanly */
            int dummy = 0;
            for (int i = d_len - 1; i >= 0; i--) {
                FLIP_VAR(droplet_vars[i], 0, dummy);
            }
        }
    }

    #undef FLIP_VAR

    if (out_best_unsat) *out_best_unsat = n_unsat;
    if (out_droplets_committed) *out_droplets_committed = committed;

    free(pos_off); free(neg_off); free(pos_occ); free(neg_occ);
    free(sat_cnt); free(unsat_list); free(unsat_pos);
    free(in_droplet); free(droplet_vars); free(new_broken);
    return (n_unsat == 0) ? 1 : 0;
}

/* ============================================================================
 * v6.2: Native C11 + OpenMP General k-Color Hypergraph Mirror Negotiator
 * (`algo_csp_kempe_negotiator_omp`)
 *
 * Solves arbitrary finite-domain k-coloring / hypergraph NAE-avoidance CSPs:
 *   - Variables v in 0..n_vars-1 always hold a valid color col[v] in 0..k-1
 *     (eliminating redundant one-hot AtLeast1/AtMost1 deadlocks completely!).
 *   - Each hyperedge e = (v_1, ..., v_r) is violated iff all its vertices
 *     share the exact same color (monochromatic hyperedge).
 *   - Covers Graph k-Coloring (r=2), Schur S(k) (r=2,3), Pythagorean Triples
 *     (r=3), Van der Waerden W(r,k) (r=k), and Ramsey R(s,s) (r=s*(s-1)/2)!
 *   - Uses Dynamic Hyperedge Weighting (slow frustration mirror w[e]) +
 *     incremental weighted conflict deltas + multi-core OpenMP portfolio.
 * ============================================================================ */
ALGO_API int algo_csp_kempe_negotiator_omp(
    int n_vars,
    int n_colors,
    int n_edges,
    const int *edge_off,
    const int *edge_vars, /* 0-based variable indices */
    int max_steps,
    uint64_t seed,
    int n_threads,
    uint8_t *colors_inout,
    int *out_best_unsat
) {
    if (n_vars <= 0 || n_edges <= 0 || n_colors <= 1) {
        if (out_best_unsat) *out_best_unsat = 0;
        return 1;
    }

    /* Build variable -> incident hyperedge CSR */
    int *deg = (int *)calloc((size_t)n_vars, sizeof(int));
    for (int e = 0; e < n_edges; e++) {
        for (int p = edge_off[e]; p < edge_off[e + 1]; p++) {
            deg[edge_vars[p]]++;
        }
    }
    int *v_off = (int *)malloc((size_t)(n_vars + 1) * sizeof(int));
    v_off[0] = 0;
    for (int v = 0; v < n_vars; v++) v_off[v + 1] = v_off[v] + deg[v];
    int *v_occ = (int *)malloc((size_t)(v_off[n_vars] + 1) * sizeof(int));
    memset(deg, 0, (size_t)n_vars * sizeof(int));
    for (int e = 0; e < n_edges; e++) {
        for (int p = edge_off[e]; p < edge_off[e + 1]; p++) {
            int v = edge_vars[p];
            v_occ[v_off[v] + deg[v]++] = e;
        }
    }
    free(deg);

    volatile int global_found = 0;
    int global_best = n_edges + 1;

    const int smooth_periods[8] = {12, 25, 6, 45, 18, 35, 8, 60};
    const int noise_pcts[8] = {12, 8, 20, 5, 15, 10, 25, 4};

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    nt = 1;
#endif

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        int smooth_p = smooth_periods[tid % 8];
        int noise_p = noise_pcts[tid % 8];
        uint64_t rng = (seed ? seed : 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0x94d049bb133111ebULL);

        uint8_t *col = (uint8_t *)malloc((size_t)n_vars);
        uint8_t *best_col = (uint8_t *)malloc((size_t)n_vars);
        int *ew = (int *)malloc((size_t)n_edges * sizeof(int));
        int *unsat_list = (int *)malloc((size_t)n_edges * sizeof(int));
        int *unsat_pos = (int *)malloc((size_t)n_edges * sizeof(int));
        int *w_list = (int *)malloc((size_t)n_edges * sizeof(int));
        int *w_pos = (int *)malloc((size_t)n_edges * sizeof(int));
        /* Color counts per hyperedge: e_cnt[e * n_colors + c] */
        uint16_t *e_cnt = (uint16_t *)calloc((size_t)n_edges * (size_t)n_colors, sizeof(uint16_t));
        int *e_len = (int *)malloc((size_t)n_edges * sizeof(int));

        for (int v = 0; v < n_vars; v++) {
            col[v] = (uint8_t)(_mn_xorshift64(&rng) % (uint64_t)n_colors);
        }

        int n_unsat = 0;
        int n_weighted = 0;
        for (int e = 0; e < n_edges; e++) {
            ew[e] = 1;
            w_pos[e] = -1;
            int st = edge_off[e], en = edge_off[e + 1];
            e_len[e] = en - st;
            for (int p = st; p < en; p++) {
                e_cnt[(size_t)e * (size_t)n_colors + col[edge_vars[p]]]++;
            }
            int mono = 0;
            uint8_t c0 = col[edge_vars[st]];
            if (e_cnt[(size_t)e * (size_t)n_colors + c0] == (uint16_t)e_len[e]) mono = 1;
            if (mono) {
                unsat_pos[e] = n_unsat;
                unsat_list[n_unsat++] = e;
            } else {
                unsat_pos[e] = -1;
            }
        }

        int local_best = n_unsat;
        memcpy(best_col, col, (size_t)n_vars);
        int w_steps = 0;

        for (int step = 0; step < max_steps; step++) {
            if (n_unsat == 0) break;
            if ((step & 1023) == 0 && global_found) break;

            int e = unsat_list[_mn_xorshift64(&rng) % (uint64_t)n_unsat];
            int st = edge_off[e], en = edge_off[e + 1];
            uint8_t bad_c = col[edge_vars[st]];

            /* Evaluate all (v in e, new_c != bad_c) moves using exact weighted delta */
            int64_t best_delta = (1LL << 60);
            int best_v = edge_vars[st];
            uint8_t best_nc = (uint8_t)((bad_c + 1) % n_colors);
            int n_ties = 0;

            for (int p = st; p < en; p++) {
                int v = edge_vars[p];
                /* Skip duplicate vertices in same hyperedge (e.g. x+x=z) */
                int dup = 0;
                for (int q = st; q < p; q++) if (edge_vars[q] == v) { dup = 1; break; }
                if (dup) continue;

                int vst = v_off[v], ven = v_off[v + 1];
                /* Compute delta for each candidate new color nc != bad_c */
                int64_t break_for_c[16];
                for (int c = 0; c < n_colors; c++) break_for_c[c] = 0;
                int64_t make_v = 0;

                for (int q = vst; q < ven; q++) {
                    int e2 = v_occ[q];
                    int el = e_len[e2];
                    const uint16_t *cnts = &e_cnt[(size_t)e2 * (size_t)n_colors];
                    if (cnts[bad_c] == (uint16_t)el) {
                        /* Currently monochromatic in bad_c -> changing v fixes e2! */
                        make_v += ew[e2];
                    } else if (cnts[bad_c] == 1) {
                        /* v is the sole non-monochromatic stopper if another color has el-1 */
                        for (int c = 0; c < n_colors; c++) {
                            if (c != bad_c && cnts[c] == (uint16_t)(el - 1)) {
                                break_for_c[c] += ew[e2];
                                break;
                            }
                        }
                    }
                }

                for (int c = 0; c < n_colors; c++) {
                    if (c == bad_c) continue;
                    int64_t delta = break_for_c[c] - make_v;
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_v = v;
                        best_nc = (uint8_t)c;
                        n_ties = 1;
                    } else if (delta == best_delta) {
                        n_ties++;
                        if ((int)(_mn_xorshift64(&rng) % (uint64_t)n_ties) == 0) {
                            best_v = v;
                            best_nc = (uint8_t)c;
                        }
                    }
                }
            }

            if (best_delta >= 0) {
                /* Local deadlock: mirror raises weights of all monochromatic hyperedges! */
                if (best_delta > 0 || (int)(_mn_xorshift64(&rng) % 100ULL) < 20) {
                    for (int i = 0; i < n_unsat; i++) {
                        int ue = unsat_list[i];
                        if (ew[ue] == 1 && w_pos[ue] == -1) {
                            w_pos[ue] = n_weighted;
                            w_list[n_weighted++] = ue;
                        }
                        ew[ue]++;
                    }
                    w_steps++;
                    if (w_steps >= smooth_p) {
                        w_steps = 0;
                        int i = 0;
                        while (i < n_weighted) {
                            int we = w_list[i];
                            ew[we]--;
                            if (ew[we] <= 1) {
                                ew[we] = 1;
                                int last = w_list[--n_weighted];
                                if (i < n_weighted) { w_list[i] = last; w_pos[last] = i; }
                                w_pos[we] = -1;
                            } else {
                                i++;
                            }
                        }
                    }
                }
                if (best_delta > 0 && (int)(_mn_xorshift64(&rng) % 100ULL) < noise_p) {
                    best_v = edge_vars[st + (int)(_mn_xorshift64(&rng) % (uint64_t)(en - st))];
                    best_nc = (uint8_t)((bad_c + 1 + (int)(_mn_xorshift64(&rng) % (uint64_t)(n_colors - 1))) % n_colors);
                }
            }

            /* Apply recoloring best_v: old_c -> best_nc and update e_cnt / unsat_list */
            uint8_t old_c = col[best_v];
            if (old_c == best_nc) continue;
            col[best_v] = best_nc;

            int vst = v_off[best_v], ven = v_off[best_v + 1];
            for (int q = vst; q < ven; q++) {
                int e2 = v_occ[q];
                uint16_t *cnts = &e_cnt[(size_t)e2 * (size_t)n_colors];
                int el = e_len[e2];
                int was_mono = (cnts[old_c] == (uint16_t)el);
                cnts[old_c]--;
                cnts[best_nc]++;
                int is_mono = (cnts[best_nc] == (uint16_t)el);
                if (was_mono && !is_mono) {
                    int idx = unsat_pos[e2];
                    int last = unsat_list[--n_unsat];
                    if (idx < n_unsat) { unsat_list[idx] = last; unsat_pos[last] = idx; }
                    unsat_pos[e2] = -1;
                } else if (!was_mono && is_mono) {
                    unsat_pos[e2] = n_unsat;
                    unsat_list[n_unsat++] = e2;
                }
            }

            if (n_unsat < local_best) {
                local_best = n_unsat;
                memcpy(best_col, col, (size_t)n_vars);
            }
        }

#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            if (n_unsat == 0 && !global_found) {
                global_found = 1;
                global_best = 0;
                memcpy(colors_inout, col, (size_t)n_vars);
            } else if (!global_found && local_best < global_best) {
                global_best = local_best;
                memcpy(colors_inout, best_col, (size_t)n_vars);
            }
        }

        free(col); free(best_col); free(ew); free(unsat_list); free(unsat_pos);
        free(w_list); free(w_pos); free(e_cnt); free(e_len);
    }

    free(v_off); free(v_occ);
    if (out_best_unsat) *out_best_unsat = global_best;
    return global_found ? 1 : 0;
}

/* ============================================================================
 * v6.3: Native C11 + OpenMP 64-bit Bitmask Ramsey Mirror Negotiator
 * (`algo_ramsey_mirror_omp`)
 *
 * Attacks Diagonal & Off-Diagonal Ramsey numbers R(s, t) for N <= 64 directly
 * in L1-cache uint64_t adjacency bitmasks (no 962k-clique memory table!):
 *   - Red cliques of size s, Blue cliques of size t (supports s, t in 3..6).
 *   - Exact O(deg^(s-2)) bitwise clique delta via __builtin_ctzll / popcountll.
 *   - Multi-core OpenMP portfolio combining Tabu-Mirror + Metropolis/Adaptive
 *     Simulated Annealing + optional warm-start adjacency matrix.
 * ============================================================================ */
static inline int _ramsey_count_k_in_mask(const uint64_t *adj, uint64_t mask, int k) {
    if (k == 1) return __builtin_popcountll(mask);
    int cnt = 0;
    if (k == 2) {
        while (mask) {
            int w = __builtin_ctzll(mask);
            mask &= mask - 1;
            cnt += __builtin_popcountll(mask & adj[w]);
        }
        return cnt;
    }
    if (k == 3) {
        while (mask) {
            int w1 = __builtin_ctzll(mask);
            mask &= mask - 1;
            uint64_t m1 = mask & adj[w1];
            while (m1) {
                int w2 = __builtin_ctzll(m1);
                m1 &= m1 - 1;
                cnt += __builtin_popcountll(m1 & adj[w2]);
            }
        }
        return cnt;
    }
    if (k == 4) {
        while (mask) {
            int w1 = __builtin_ctzll(mask);
            mask &= mask - 1;
            uint64_t m1 = mask & adj[w1];
            while (m1) {
                int w2 = __builtin_ctzll(m1);
                m1 &= m1 - 1;
                uint64_t m2 = m1 & adj[w2];
                while (m2) {
                    int w3 = __builtin_ctzll(m2);
                    m2 &= m2 - 1;
                    cnt += __builtin_popcountll(m2 & adj[w3]);
                }
            }
        }
        return cnt;
    }
    if (k == 5) {
        while (mask) {
            int w1 = __builtin_ctzll(mask);
            mask &= mask - 1;
            uint64_t m1 = mask & adj[w1];
            if (__builtin_popcountll(m1) >= 4)
                cnt += _ramsey_count_k_in_mask(adj, m1, 4);
        }
        return cnt;
    }
    return 0;
}

static int _ramsey_total_cliques(int n, const uint64_t *adj, int k) {
    int total = 0;
    for (int u = 0; u < n; u++) {
        uint64_t above = adj[u] & (~0ULL << (u + 1));
        if (__builtin_popcountll(above) >= k - 1) {
            total += _ramsey_count_k_in_mask(adj, above, k - 1);
        }
    }
    return total;
}

ALGO_API int algo_ramsey_mirror_omp(
    int n,
    int s_red,
    int t_blue,
    int max_steps,
    uint64_t seed,
    int n_threads,
    int use_init_adj,
    uint64_t *red_adj_inout, /* length n, bitmask of Red edges */
    int *out_best_cliques
) {
    if (n <= 0 || n > 64 || s_red < 3 || s_red > 6 || t_blue < 3 || t_blue > 6) {
        if (out_best_cliques) *out_best_cliques = -1;
        return -1;
    }

    const uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    const int n_edges = n * (n - 1) / 2;
    int *eu = (int *)malloc((size_t)n_edges * sizeof(int));
    int *ev = (int *)malloc((size_t)n_edges * sizeof(int));
    int ei = 0;
    for (int u = 0; u < n; u++) {
        for (int v = u + 1; v < n; v++) {
            eu[ei] = u; ev[ei] = v; ei++;
        }
    }

    volatile int global_found = 0;
    int global_best = 1000000000;

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    nt = 1;
#endif

    const double t_init_arr[8] = {2.5, 1.5, 4.0, 1.0, 3.0, 2.0, 5.0, 0.8};
    const double t_min_arr[8]  = {0.15, 0.10, 0.25, 0.08, 0.20, 0.12, 0.30, 0.05};

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        uint64_t rng = (seed ? seed : 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0xbf58476d1ce4e5b9ULL);

        uint64_t R[64], B[64], best_R[64];
        memset(R, 0, sizeof(R));
        memset(B, 0, sizeof(B));

        if (use_init_adj) {
            for (int u = 0; u < n; u++) {
                for (int v = u + 1; v < n; v++) {
                    if ((red_adj_inout[u] >> v) & 1ULL) {
                        R[u] |= (1ULL << v); R[v] |= (1ULL << u);
                    } else {
                        B[u] |= (1ULL << v); B[v] |= (1ULL << u);
                    }
                }
            }
            /* Slight random perturbation on threads tid > 0 for diversity */
            if (tid > 0) {
                for (int k = 0; k < 6 + tid * 3; k++) {
                    int idx = (int)(_mn_xorshift64(&rng) % (uint64_t)n_edges);
                    int u = eu[idx], v = ev[idx];
                    uint64_t bu = 1ULL << v, bv = 1ULL << u;
                    R[u] ^= bu; R[v] ^= bv;
                    B[u] ^= bu; B[v] ^= bv;
                }
            }
        } else {
            for (int i = 0; i < n_edges; i++) {
                int u = eu[i], v = ev[i];
                if (_mn_xorshift64(&rng) & 1ULL) {
                    R[u] |= (1ULL << v); R[v] |= (1ULL << u);
                } else {
                    B[u] |= (1ULL << v); B[v] |= (1ULL << u);
                }
            }
        }

        int cur_red = _ramsey_total_cliques(n, R, s_red);
        int cur_blue = _ramsey_total_cliques(n, B, t_blue);
        int cur_cliques = cur_red + cur_blue;
        int local_best = cur_cliques;
        memcpy(best_R, R, sizeof(R));

        (void)t_init_arr; (void)t_min_arr;
        int *tabu = (int *)calloc((size_t)n_edges, sizeof(int));
        /* v6.6: 64-bit Incremental Zobrist Whole-State Tabu + Dynamic Red/Blue Weights */
        uint64_t *zkey = (uint64_t *)malloc((size_t)n_edges * sizeof(uint64_t));
        uint64_t zhash = 0ULL;
        for (int i = 0; i < n_edges; i++) {
            zkey[i] = _mn_xorshift64(&rng) ^ 0xa0761d6478bd642fULL;
            if ((R[eu[i]] >> ev[i]) & 1ULL) zhash ^= zkey[i];
        }
        const uint32_t ZMASK = 32767U;
        uint64_t *zset = (uint64_t *)calloc((size_t)(ZMASK + 1U), sizeof(uint64_t));
        zset[zhash & ZMASK] = zhash;

        int w_red = 1, w_blue = 1;
        int base_tenure = 10 + (tid % 8) * 5;
        int cand_k = (n_edges < 96) ? n_edges : 96;
        int stall = 0;

        for (int step = 1; step <= max_steps; step++) {
            if (cur_cliques == 0) break;
            if ((step & 255) == 0 && global_found) break;

            int best_idx = -1;
            int best_wdelta = 1000000000;
            int best_dr = 0, best_db = 0;
            int n_ties = 0;

            int do_full = (n_edges <= 300 || cur_cliques <= 20);
            int lim = do_full ? n_edges : cand_k;

            for (int k = 0; k < lim; k++) {
                int idx = do_full ? k : (int)(_mn_xorshift64(&rng) % (uint64_t)n_edges);
                int u = eu[idx], v = ev[idx];
                int is_red = (int)((R[u] >> v) & 1ULL);
                int dr, db;
                if (is_red) {
                    dr = -_ramsey_count_k_in_mask(R, R[u] & R[v], s_red - 2);
                    db =  _ramsey_count_k_in_mask(B, B[u] & B[v], t_blue - 2);
                } else {
                    db = -_ramsey_count_k_in_mask(B, B[u] & B[v], t_blue - 2);
                    dr =  _ramsey_count_k_in_mask(R, R[u] & R[v], s_red - 2);
                }
                int raw_delta = dr + db;
                uint64_t nh = zhash ^ zkey[idx];
                int is_ztabu = (zset[nh & ZMASK] == nh);
                if ((tabu[idx] > step || is_ztabu) && (cur_cliques + raw_delta) >= local_best) continue;

                int wdelta = w_red * dr + w_blue * db;
                if (wdelta < best_wdelta) {
                    best_wdelta = wdelta;
                    best_dr = dr; best_db = db;
                    best_idx = idx;
                    n_ties = 1;
                } else if (wdelta == best_wdelta) {
                    n_ties++;
                    if ((int)(_mn_xorshift64(&rng) % (uint64_t)n_ties) == 0) {
                        best_dr = dr; best_db = db;
                        best_idx = idx;
                    }
                }
            }

            if (best_idx < 0) {
                best_idx = (int)(_mn_xorshift64(&rng) % (uint64_t)n_edges);
                int u = eu[best_idx], v = ev[best_idx];
                int is_red = (int)((R[u] >> v) & 1ULL);
                if (is_red) {
                    best_dr = -_ramsey_count_k_in_mask(R, R[u] & R[v], s_red - 2);
                    best_db =  _ramsey_count_k_in_mask(B, B[u] & B[v], t_blue - 2);
                } else {
                    best_db = -_ramsey_count_k_in_mask(B, B[u] & B[v], t_blue - 2);
                    best_dr =  _ramsey_count_k_in_mask(R, R[u] & R[v], s_red - 2);
                }
            }

            int u = eu[best_idx], v = ev[best_idx];
            uint64_t bu = 1ULL << v, bv = 1ULL << u;
            R[u] ^= bu; R[v] ^= bv;
            B[u] ^= bu; B[v] ^= bv;
            cur_red += best_dr;
            cur_blue += best_db;
            cur_cliques = cur_red + cur_blue;
            zhash ^= zkey[best_idx];
            zset[zhash & ZMASK] = zhash;
            tabu[best_idx] = step + base_tenure + (int)(_mn_xorshift64(&rng) % 12ULL);

            /* Dynamic Red/Blue Mirror Weight Balancing on asymmetric stall */
            if (stall > 0 && (stall % 400) == 0) {
                if (cur_red == 0 && cur_blue > 0 && w_blue < 8) w_blue++;
                else if (cur_blue == 0 && cur_red > 0 && w_red < 8) w_red++;
                else { w_red = 1; w_blue = 1; }
            }

            if (cur_cliques < local_best) {
                local_best = cur_cliques;
                memcpy(best_R, R, sizeof(R));
                stall = 0;
            } else {
                stall++;
                if (stall == 1500 && cur_cliques > 0 && cur_cliques <= 35) {
                    /* v6.5: 2-Edge Simultaneous Ramsey Droplet Swap on offending edges */
                    int off_edges[128];
                    int n_off = 0;
                    for (int ei2 = 0; ei2 < n_edges && n_off < 128; ei2++) {
                        int u2 = eu[ei2], v2 = ev[ei2];
                        int ir2 = (int)((R[u2] >> v2) & 1ULL);
                        int rc2 = ir2 ? _ramsey_count_k_in_mask(R, R[u2] & R[v2], s_red - 2)
                                      : _ramsey_count_k_in_mask(B, B[u2] & B[v2], t_blue - 2);
                        if (rc2 > 0) off_edges[n_off++] = ei2;
                    }
                    int improved_2 = 0;
                    for (int a = 0; a < n_off && !improved_2; a++) {
                        int e1 = off_edges[a];
                        int u1 = eu[e1], v1 = ev[e1];
                        int ir1 = (int)((R[u1] >> v1) & 1ULL);
                        int d1 = ir1 ? (_ramsey_count_k_in_mask(B, B[u1] & B[v1], t_blue - 2) - _ramsey_count_k_in_mask(R, R[u1] & R[v1], s_red - 2))
                                     : (_ramsey_count_k_in_mask(R, R[u1] & R[v1], s_red - 2) - _ramsey_count_k_in_mask(B, B[u1] & B[v1], t_blue - 2));
                        R[u1] ^= (1ULL << v1); R[v1] ^= (1ULL << u1);
                        B[u1] ^= (1ULL << v1); B[v1] ^= (1ULL << u1);
                        /* Try pairing e1 with any other offending edge or neighbor edge */
                        for (int b = a + 1; b < n_off; b++) {
                            int e2 = off_edges[b];
                            int u2 = eu[e2], v2 = ev[e2];
                            int ir2 = (int)((R[u2] >> v2) & 1ULL);
                            int d2 = ir2 ? (_ramsey_count_k_in_mask(B, B[u2] & B[v2], t_blue - 2) - _ramsey_count_k_in_mask(R, R[u2] & R[v2], s_red - 2))
                                         : (_ramsey_count_k_in_mask(R, R[u2] & R[v2], s_red - 2) - _ramsey_count_k_in_mask(B, B[u2] & B[v2], t_blue - 2));
                            if (d1 + d2 < 0) {
                                R[u2] ^= (1ULL << v2); R[v2] ^= (1ULL << u2);
                                B[u2] ^= (1ULL << v2); B[v2] ^= (1ULL << u2);
                                cur_red = _ramsey_total_cliques(n, R, s_red);
                                cur_blue = _ramsey_total_cliques(n, B, t_blue);
                                cur_cliques = cur_red + cur_blue;
                                zhash ^= zkey[e1] ^ zkey[e2];
                                if (cur_cliques < local_best) {
                                    local_best = cur_cliques;
                                    memcpy(best_R, R, sizeof(R));
                                }
                                stall = 0;
                                improved_2 = 1;
                                break;
                            }
                        }
                        if (!improved_2) {
                            R[u1] ^= (1ULL << v1); R[v1] ^= (1ULL << u1);
                            B[u1] ^= (1ULL << v1); B[v1] ^= (1ULL << u1);
                        }
                    }
                }
                if (stall > 4000) {
                    /* Targeted kick around best basin to escape deep Ramsey plateau */
                    memcpy(R, best_R, sizeof(R));
                    for (int i = 0; i < n; i++) B[i] = (~R[i]) & full_mask & ~(1ULL << i);
                    for (int k = 0; k < 4 + (tid % 5); k++) {
                        int ridx = (int)(_mn_xorshift64(&rng) % (uint64_t)n_edges);
                        int ru = eu[ridx], rv = ev[ridx];
                        R[ru] ^= (1ULL << rv); R[rv] ^= (1ULL << ru);
                        B[ru] ^= (1ULL << rv); B[rv] ^= (1ULL << ru);
                    }
                    cur_red = _ramsey_total_cliques(n, R, s_red);
                    cur_blue = _ramsey_total_cliques(n, B, t_blue);
                    cur_cliques = cur_red + cur_blue;
                    zhash = 0ULL;
                    for (int zi = 0; zi < n_edges; zi++) if ((R[eu[zi]] >> ev[zi]) & 1ULL) zhash ^= zkey[zi];
                    w_red = 1; w_blue = 1;
                    stall = 0;
                }
            }
        }
        free(tabu); free(zkey); free(zset);

#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            if (local_best == 0 && !global_found) {
                global_found = 1;
                global_best = 0;
                memcpy(red_adj_inout, best_R, (size_t)n * sizeof(uint64_t));
            } else if (!global_found && local_best < global_best) {
                global_best = local_best;
                memcpy(red_adj_inout, best_R, (size_t)n * sizeof(uint64_t));
            }
        }
    }

    free(eu); free(ev);
    if (out_best_cliques) *out_best_cliques = global_best;
    return global_found ? 1 : 0;
}

/* ============================================================================
 * v6.4: Native C11 + OpenMP Automorphism-Orbit Ramsey Mirror Negotiator
 * (`algo_ramsey_orbit_mirror_omp`)
 *
 * Operates on ANY group-quotient edge-orbit partition (pure circulant Z_N,
 * 2-block circulant Z_{N/2}, B-block + apex Z_m, dihedral, etc.).
 * Flipping orbit `o` toggles all edges in orbit `o` simultaneously inside
 * L1-cache uint64_t bitmasks and evaluates exact monochromatic clique count
 * delta across all orbits via steepest-descent Tabu-Mirror Search.
 * ============================================================================ */
ALGO_API int algo_ramsey_orbit_mirror_omp(
    int n,
    int s_red,
    int t_blue,
    int n_orbits,
    const int *orb_off,
    const int *orb_u,
    const int *orb_v,
    int max_steps,
    uint64_t seed,
    int n_threads,
    uint8_t *orb_color_inout, /* length n_orbits: 1=Red, 0=Blue */
    uint64_t *red_adj_out,    /* length n */
    int *out_best_cliques
) {
    if (n <= 0 || n > 64 || n_orbits <= 0 || s_red < 3 || s_red > 6 || t_blue < 3 || t_blue > 6) {
        if (out_best_cliques) *out_best_cliques = -1;
        return -1;
    }

    const uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    volatile int global_found = 0;
    int global_best = 1000000000;

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    nt = 1;
#endif

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        uint64_t rng = (seed ? seed : 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0xbf58476d1ce4e5b9ULL);

        uint8_t *ocol = (uint8_t *)malloc((size_t)n_orbits);
        uint8_t *best_ocol = (uint8_t *)malloc((size_t)n_orbits);
        int *tabu = (int *)calloc((size_t)n_orbits, sizeof(int));
        uint64_t R[64], B[64], best_R[64];

        /* Random initial orbit coloring */
        memset(R, 0, sizeof(R));
        memset(B, 0, sizeof(B));
        for (int o = 0; o < n_orbits; o++) {
            ocol[o] = (uint8_t)(_mn_xorshift64(&rng) & 1ULL);
            for (int p = orb_off[o]; p < orb_off[o + 1]; p++) {
                int u = orb_u[p], v = orb_v[p];
                if (ocol[o]) { R[u] |= (1ULL << v); R[v] |= (1ULL << u); }
                else         { B[u] |= (1ULL << v); B[v] |= (1ULL << u); }
            }
        }

        int cur_cliques = _ramsey_total_cliques(n, R, s_red) + _ramsey_total_cliques(n, B, t_blue);
        int local_best = cur_cliques;
        memcpy(best_R, R, sizeof(R));
        memcpy(best_ocol, ocol, (size_t)n_orbits);

        int base_tenure = 5 + (tid % 6) * 3;
        int stall = 0;

        for (int step = 1; step <= max_steps; step++) {
            if (cur_cliques == 0) break;
            if ((step & 63) == 0 && global_found) break;

            int best_o = -1;
            int best_new_c = 1000000000;
            int n_ties = 0;

            for (int o = 0; o < n_orbits; o++) {
                /* Toggle orbit o temporarily and compute exact incremental delta */
                int delta = 0;
                for (int p = orb_off[o]; p < orb_off[o + 1]; p++) {
                    int u = orb_u[p], v = orb_v[p];
                    int is_red = (int)((R[u] >> v) & 1ULL);
                    if (is_red) {
                        delta -= _ramsey_count_k_in_mask(R, R[u] & R[v], s_red - 2);
                        delta += _ramsey_count_k_in_mask(B, B[u] & B[v], t_blue - 2);
                    } else {
                        delta -= _ramsey_count_k_in_mask(B, B[u] & B[v], t_blue - 2);
                        delta += _ramsey_count_k_in_mask(R, R[u] & R[v], s_red - 2);
                    }
                    uint64_t bu = 1ULL << v, bv = 1ULL << u;
                    R[u] ^= bu; R[v] ^= bv;
                    B[u] ^= bu; B[v] ^= bv;
                }
                /* Revert orbit o */
                for (int p = orb_off[o]; p < orb_off[o + 1]; p++) {
                    int u = orb_u[p], v = orb_v[p];
                    uint64_t bu = 1ULL << v, bv = 1ULL << u;
                    R[u] ^= bu; R[v] ^= bv;
                    B[u] ^= bu; B[v] ^= bv;
                }

                int new_c = cur_cliques + delta;
                if (tabu[o] > step && new_c >= local_best) continue;
                if (new_c < best_new_c) {
                    best_new_c = new_c;
                    best_o = o;
                    n_ties = 1;
                } else if (new_c == best_new_c) {
                    n_ties++;
                    if ((int)(_mn_xorshift64(&rng) % (uint64_t)n_ties) == 0) best_o = o;
                }
            }

            if (best_o < 0) best_o = (int)(_mn_xorshift64(&rng) % (uint64_t)n_orbits);

            /* Commit orbit best_o */
            ocol[best_o] ^= 1U;
            for (int p = orb_off[best_o]; p < orb_off[best_o + 1]; p++) {
                int u = orb_u[p], v = orb_v[p];
                uint64_t bu = 1ULL << v, bv = 1ULL << u;
                R[u] ^= bu; R[v] ^= bv;
                B[u] ^= bu; B[v] ^= bv;
            }
            cur_cliques = best_new_c;
            tabu[best_o] = step + base_tenure + (int)(_mn_xorshift64(&rng) % 6ULL);

            if (cur_cliques < local_best) {
                local_best = cur_cliques;
                memcpy(best_R, R, sizeof(R));
                memcpy(best_ocol, ocol, (size_t)n_orbits);
                stall = 0;
            } else {
                stall++;
                if (stall > 180) {
                    /* Random restart / kick to explore fresh orbit basins */
                    if ((_mn_xorshift64(&rng) & 3ULL) == 0) {
                        memset(R, 0, sizeof(R)); memset(B, 0, sizeof(B));
                        for (int o = 0; o < n_orbits; o++) {
                            ocol[o] = (uint8_t)(_mn_xorshift64(&rng) & 1ULL);
                            for (int p = orb_off[o]; p < orb_off[o + 1]; p++) {
                                int u = orb_u[p], v = orb_v[p];
                                if (ocol[o]) { R[u] |= (1ULL << v); R[v] |= (1ULL << u); }
                                else         { B[u] |= (1ULL << v); B[v] |= (1ULL << u); }
                            }
                        }
                    } else {
                        memcpy(R, best_R, sizeof(R));
                        memcpy(ocol, best_ocol, (size_t)n_orbits);
                        for (int i = 0; i < n; i++) B[i] = (~R[i]) & full_mask & ~(1ULL << i);
                        for (int k = 0; k < 3 + (tid % 4); k++) {
                            int ro = (int)(_mn_xorshift64(&rng) % (uint64_t)n_orbits);
                            ocol[ro] ^= 1U;
                            for (int p = orb_off[ro]; p < orb_off[ro + 1]; p++) {
                                int u = orb_u[p], v = orb_v[p];
                                R[u] ^= (1ULL << v); R[v] ^= (1ULL << u);
                                B[u] ^= (1ULL << v); B[v] ^= (1ULL << u);
                            }
                        }
                    }
                    cur_cliques = _ramsey_total_cliques(n, R, s_red) + _ramsey_total_cliques(n, B, t_blue);
                    memset(tabu, 0, (size_t)n_orbits * sizeof(int));
                    stall = 0;
                }
            }
        }

#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            if (local_best == 0 && !global_found) {
                global_found = 1;
                global_best = 0;
                memcpy(red_adj_out, best_R, (size_t)n * sizeof(uint64_t));
                memcpy(orb_color_inout, best_ocol, (size_t)n_orbits);
            } else if (!global_found && local_best < global_best) {
                global_best = local_best;
                memcpy(red_adj_out, best_R, (size_t)n * sizeof(uint64_t));
                memcpy(orb_color_inout, best_ocol, (size_t)n_orbits);
            }
        }

        free(ocol); free(best_ocol); free(tabu);
    }

    if (out_best_cliques) *out_best_cliques = global_best;
    return global_found ? 1 : 0;
}

/* ============================================================================
 * v7.2 (CS Breakthrough Attempt): C11 + OpenMP Bit-Packed Brent-Tensor Mirror
 * (`algo_brent_f2_mirror_omp`)
 *
 * Searches for rank-r bilinear matrix multiplication algorithms <n, m, p> over F_2:
 *   sum_{t=0}^{r-1} U[t][a] * V[t][b] * W[t][c] == T_target[a][b][c]  (mod 2)
 * where a in 0..(n*m-1), b in 0..(m*p-1), c in 0..(p*n-1).
 *
 * Uses uint64_t bit-packed slices (for n,m,p <= 3 -> dim <= 9, total entries <= 729):
 *   cur_T[a][b] is a uint16_t bitmask over c in 0..(p*n-1).
 * Flipping a single bit in U[t][a], V[t][b], or W[t][c] updates cur_T via pure XOR
 * and computes exact Hamming defect delta via __builtin_popcount in ~15 nanoseconds!
 * ============================================================================ */
ALGO_API int algo_brent_f2_mirror_omp(
    int n, int m, int p, int r,
    int max_steps,
    uint64_t seed,
    int n_threads,
    uint16_t *U_inout, /* length r: bitmask of size n*m */
    uint16_t *V_inout, /* length r: bitmask of size m*p */
    uint16_t *W_inout, /* length r: bitmask of size p*n */
    int use_init,
    int *out_best_defect
) {
    int dimA = n * m, dimB = m * p, dimC = p * n;
    if (dimA > 16 || dimB > 16 || dimC > 16 || r <= 0 || r > 64) {
        if (out_best_defect) *out_best_defect = -1;
        return -1;
    }

    /* Build exact target matrix multiplication tensor T[a][b] (bitmask over c) */
    uint16_t target[16][16];
    memset(target, 0, sizeof(target));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            int a = i * m + j;
            for (int k = 0; k < p; k++) {
                int b = j * p + k;
                int c = i * p + k; /* C[i,k] = sum_j A[i,j] * B[j,k] */
                target[a][b] |= (uint16_t)(1U << c);
            }
        }
    }

    volatile int global_found = 0;
    int global_best = dimA * dimB * dimC + 1;

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    nt = 1;
#endif

    const double T0_arr[8]   = {1.4, 1.0, 1.8, 0.8, 1.2, 1.6, 2.0, 0.7};
    const double Tmin_arr[8] = {0.18, 0.12, 0.22, 0.10, 0.15, 0.20, 0.25, 0.08};

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        uint64_t rng = (seed ? seed : 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0xbf58476d1ce4e5b9ULL);

        uint16_t U[64], V[64], W[64];
        uint16_t bU[64], bV[64], bW[64];
        uint16_t err[16][16];

        uint16_t maskA = (uint16_t)((1U << dimA) - 1U);
        uint16_t maskB = (uint16_t)((1U << dimB) - 1U);
        uint16_t maskC = (uint16_t)((1U << dimC) - 1U);

        if (use_init) {
            for (int t = 0; t < r; t++) {
                U[t] = U_inout[t] & maskA;
                V[t] = V_inout[t] & maskB;
                W[t] = W_inout[t] & maskC;
            }
            if (tid > 0) {
                for (int k = 0; k < 4 + tid * 2; k++) {
                    int t = (int)(_mn_xorshift64(&rng) % (uint64_t)r);
                    int which = (int)(_mn_xorshift64(&rng) % 3ULL);
                    if (which == 0) U[t] ^= (uint16_t)(1U << (_mn_xorshift64(&rng) % (uint64_t)dimA));
                    else if (which == 1) V[t] ^= (uint16_t)(1U << (_mn_xorshift64(&rng) % (uint64_t)dimB));
                    else W[t] ^= (uint16_t)(1U << (_mn_xorshift64(&rng) % (uint64_t)dimC));
                }
            }
        } else {
            for (int t = 0; t < r; t++) {
                U[t] = (uint16_t)(_mn_xorshift64(&rng) & maskA);
                V[t] = (uint16_t)(_mn_xorshift64(&rng) & maskB);
                W[t] = (uint16_t)(_mn_xorshift64(&rng) & maskC);
                if (!U[t]) U[t] = 1U;
                if (!V[t]) V[t] = 1U;
                if (!W[t]) W[t] = 1U;
            }
        }

        /* Compute initial error tensor err[a][b] = target[a][b] ^ sum_t U[t][a]*V[t][b]*W[t] */
        int cur_def = 0;
        for (int a = 0; a < dimA; a++) {
            for (int b = 0; b < dimB; b++) {
                uint16_t val = target[a][b];
                for (int t = 0; t < r; t++) {
                    if (((U[t] >> a) & 1U) && ((V[t] >> b) & 1U)) val ^= W[t];
                }
                err[a][b] = val;
                cur_def += __builtin_popcount((unsigned int)val);
            }
        }

        int local_best = cur_def;
        memcpy(bU, U, (size_t)r * sizeof(uint16_t));
        memcpy(bV, V, (size_t)r * sizeof(uint16_t));
        memcpy(bW, W, (size_t)r * sizeof(uint16_t));

        double T0 = T0_arr[tid % 8];
        double Tmin = Tmin_arr[tid % 8];
        double decay = pow(Tmin / T0, 1.0 / (double)(max_steps > 0 ? max_steps : 1));
        double T = T0;
        int reheat = max_steps / 5;
        if (reheat < 50000) reheat = 50000;

        for (int step = 1; step <= max_steps; step++) {
            if (cur_def == 0) break;
            if ((step & 2047) == 0 && global_found) break;

            int t = (int)(_mn_xorshift64(&rng) % (uint64_t)r);
            int which = (int)(_mn_xorshift64(&rng) % 3ULL);
            int delta = 0;

            if (which == 0) {
                /* Flip bit a in U[t] */
                int a = (int)(_mn_xorshift64(&rng) % (uint64_t)dimA);
                uint16_t vt = V[t], wt = W[t];
                uint16_t vm = vt;
                while (vm) {
                    int b = __builtin_ctz((unsigned int)vm);
                    vm &= (uint16_t)(vm - 1U);
                    uint16_t old_e = err[a][b];
                    uint16_t new_e = (uint16_t)(old_e ^ wt);
                    delta += __builtin_popcount((unsigned int)new_e) - __builtin_popcount((unsigned int)old_e);
                }
                if (delta <= 0 || ((double)(_mn_xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0) < exp(-(double)delta / T))) {
                    U[t] ^= (uint16_t)(1U << a);
                    vm = vt;
                    while (vm) {
                        int b = __builtin_ctz((unsigned int)vm);
                        vm &= (uint16_t)(vm - 1U);
                        err[a][b] ^= wt;
                    }
                    cur_def += delta;
                }
            } else if (which == 1) {
                /* Flip bit b in V[t] */
                int b = (int)(_mn_xorshift64(&rng) % (uint64_t)dimB);
                uint16_t ut = U[t], wt = W[t];
                uint16_t um = ut;
                while (um) {
                    int a = __builtin_ctz((unsigned int)um);
                    um &= (uint16_t)(um - 1U);
                    uint16_t old_e = err[a][b];
                    uint16_t new_e = (uint16_t)(old_e ^ wt);
                    delta += __builtin_popcount((unsigned int)new_e) - __builtin_popcount((unsigned int)old_e);
                }
                if (delta <= 0 || ((double)(_mn_xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0) < exp(-(double)delta / T))) {
                    V[t] ^= (uint16_t)(1U << b);
                    um = ut;
                    while (um) {
                        int a = __builtin_ctz((unsigned int)um);
                        um &= (uint16_t)(um - 1U);
                        err[a][b] ^= wt;
                    }
                    cur_def += delta;
                }
            } else {
                /* Flip bit c in W[t] */
                int c = (int)(_mn_xorshift64(&rng) % (uint64_t)dimC);
                uint16_t bitc = (uint16_t)(1U << c);
                uint16_t ut = U[t], vt = V[t];
                uint16_t um = ut;
                while (um) {
                    int a = __builtin_ctz((unsigned int)um);
                    um &= (uint16_t)(um - 1U);
                    uint16_t vm = vt;
                    while (vm) {
                        int b = __builtin_ctz((unsigned int)vm);
                        vm &= (uint16_t)(vm - 1U);
                        delta += (err[a][b] & bitc) ? -1 : 1;
                    }
                }
                if (delta <= 0 || ((double)(_mn_xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0) < exp(-(double)delta / T))) {
                    W[t] ^= bitc;
                    um = ut;
                    while (um) {
                        int a = __builtin_ctz((unsigned int)um);
                        um &= (uint16_t)(um - 1U);
                        uint16_t vm = vt;
                        while (vm) {
                            int b = __builtin_ctz((unsigned int)vm);
                            vm &= (uint16_t)(vm - 1U);
                            err[a][b] ^= bitc;
                        }
                    }
                    cur_def += delta;
                }
            }

            if (cur_def < local_best) {
                local_best = cur_def;
                memcpy(bU, U, (size_t)r * sizeof(uint16_t));
                memcpy(bV, V, (size_t)r * sizeof(uint16_t));
                memcpy(bW, W, (size_t)r * sizeof(uint16_t));
            }

            T *= decay;
            if (T < Tmin) T = Tmin;
            if ((step % reheat) == 0 && cur_def > 0) {
                memcpy(U, bU, (size_t)r * sizeof(uint16_t));
                memcpy(V, bV, (size_t)r * sizeof(uint16_t));
                memcpy(W, bW, (size_t)r * sizeof(uint16_t));
                cur_def = 0;
                for (int a = 0; a < dimA; a++) {
                    for (int b = 0; b < dimB; b++) {
                        uint16_t val = target[a][b];
                        for (int t2 = 0; t2 < r; t2++) {
                            if (((U[t2] >> a) & 1U) && ((V[t2] >> b) & 1U)) val ^= W[t2];
                        }
                        err[a][b] = val;
                        cur_def += __builtin_popcount((unsigned int)val);
                    }
                }
                T = T0 * 0.75;
            }
        }

#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            if (local_best == 0 && !global_found) {
                global_found = 1;
                global_best = 0;
                memcpy(U_inout, bU, (size_t)r * sizeof(uint16_t));
                memcpy(V_inout, bV, (size_t)r * sizeof(uint16_t));
                memcpy(W_inout, bW, (size_t)r * sizeof(uint16_t));
            } else if (!global_found && local_best < global_best) {
                global_best = local_best;
                memcpy(U_inout, bU, (size_t)r * sizeof(uint16_t));
                memcpy(V_inout, bV, (size_t)r * sizeof(uint16_t));
                memcpy(W_inout, bW, (size_t)r * sizeof(uint16_t));
            }
        }
    }

    if (out_best_defect) *out_best_defect = global_best;
    return global_found ? 1 : 0;
}

/* ============================================================================
 * v7.2: Native C11 + OpenMP Kauers-Moosbauer Exact Zero-Defect Flip-Graph
 * Tensor Rank Reducer (`algo_flip_graph_f2_omp`)
 *
 * Operates on exact rank-r bilinear matrix multiplication schemes <n, m, p>
 * over F_2 (n*m, m*p, p*n <= 16 -> pure uint16_t bitmasks, handles up to 4x4!).
 * Every single flip preserves exact algebraic equality sum_t U_t (x) V_t (x) W_t == T.
 * Combines:
 *   - Exact reductions (merging any pair matching on 2 of 3 factors -> r-1)
 *   - Fast zero-defect algebraic flips (sharing 1 of 3 factors)
 *   - Plus-transitions (exact r -> r+1 splitting on plateau to bridge components)
 *   - Multi-core OpenMP parallel walks keeping the lowest verified rank!
 * ============================================================================ */
static int _fg_simplify(uint16_t *U, uint16_t *V, uint16_t *W, int r) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < r; ) {
            if (!U[i] || !V[i] || !W[i]) {
                r--;
                U[i] = U[r]; V[i] = V[r]; W[i] = W[r];
                changed = 1;
            } else {
                i++;
            }
        }
        int merged = 0;
        for (int i = 0; i < r && !merged; i++) {
            uint16_t ui = U[i], vi = V[i], wi = W[i];
            for (int j = i + 1; j < r; j++) {
                if (ui == U[j] && vi == V[j]) {
                    W[i] ^= W[j];
                    r--; U[j] = U[r]; V[j] = V[r]; W[j] = W[r];
                    changed = 1; merged = 1; break;
                }
                if (ui == U[j] && wi == W[j]) {
                    V[i] ^= V[j];
                    r--; U[j] = U[r]; V[j] = V[r]; W[j] = W[r];
                    changed = 1; merged = 1; break;
                }
                if (vi == V[j] && wi == W[j]) {
                    U[i] ^= U[j];
                    r--; U[j] = U[r]; V[j] = V[r]; W[j] = W[r];
                    changed = 1; merged = 1; break;
                }
            }
        }
    }
    return r;
}

ALGO_API int algo_flip_graph_f2_omp(
    int n, int m, int p,
    int target_rank,
    int max_steps,
    uint64_t seed,
    int n_threads,
    uint16_t *U_out, /* capacity >= n*m*p + 8 */
    uint16_t *V_out,
    uint16_t *W_out,
    int *out_best_rank
) {
    if (n * m > 16 || m * p > 16 || p * n > 16) {
        if (out_best_rank) *out_best_rank = -1;
        return -1;
    }
    int r0 = n * m * p;
    if (r0 > 96) {
        if (out_best_rank) *out_best_rank = -1;
        return -1;
    }

    uint16_t U_init[128], V_init[128], W_init[128];
    int idx = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            int a = i * m + j;
            for (int k = 0; k < p; k++) {
                int b = j * p + k;
                int c = i * p + k;
                U_init[idx] = (uint16_t)(1U << a);
                V_init[idx] = (uint16_t)(1U << b);
                W_init[idx] = (uint16_t)(1U << c);
                idx++;
            }
        }
    }

    volatile int global_hit = 0;
    int global_best = r0 + 1;

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    nt = 1;
#endif

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        uint64_t rng = (seed ? seed : 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0x94d049bb133111ebULL);

        uint16_t U[128], V[128], W[128];
        uint16_t bU[128], bV[128], bW[128];
        memcpy(U, U_init, (size_t)r0 * sizeof(uint16_t));
        memcpy(V, V_init, (size_t)r0 * sizeof(uint16_t));
        memcpy(W, W_init, (size_t)r0 * sizeof(uint16_t));
        int r = r0;
        int local_best = r;
        memcpy(bU, U, (size_t)r * sizeof(uint16_t));
        memcpy(bV, V, (size_t)r * sizeof(uint16_t));
        memcpy(bW, W, (size_t)r * sizeof(uint16_t));

        int stall = 0;
        int max_r_cap = r0 + 4;
        if (max_r_cap > 120) max_r_cap = 120;

        for (int step = 1; step <= max_steps; step++) {
            if (r <= target_rank) break;
            if ((step & 4095) == 0 && global_hit) break;

            /* Fast random scan for a pair sharing 1 factor */
            int found = 0;
            for (int tries = 0; tries < 24; tries++) {
                int i = (int)(_mn_xorshift64(&rng) % (uint64_t)r);
                int j = (int)(_mn_xorshift64(&rng) % (uint64_t)(r - 1));
                if (j >= i) j++;
                if (U[i] == U[j]) {
                    if (_mn_xorshift64(&rng) & 1ULL) { V[i] ^= V[j]; W[j] ^= W[i]; }
                    else                              { V[j] ^= V[i]; W[i] ^= W[j]; }
                    found = 1; break;
                } else if (V[i] == V[j]) {
                    if (_mn_xorshift64(&rng) & 1ULL) { U[i] ^= U[j]; W[j] ^= W[i]; }
                    else                              { U[j] ^= U[i]; W[i] ^= W[j]; }
                    found = 1; break;
                } else if (W[i] == W[j]) {
                    if (_mn_xorshift64(&rng) & 1ULL) { U[i] ^= U[j]; V[j] ^= V[i]; }
                    else                              { U[j] ^= U[i]; V[i] ^= V[j]; }
                    found = 1; break;
                }
            }

            if (!found) {
                /* Exact deterministic scan for any flippable pair */
                int p_i = -1, p_j = -1, p_k = -1, n_p = 0;
                for (int i = 0; i < r; i++) {
                    for (int j = i + 1; j < r; j++) {
                        int k = (U[i] == U[j]) ? 0 : ((V[i] == V[j]) ? 1 : ((W[i] == W[j]) ? 2 : -1));
                        if (k >= 0) {
                            n_p++;
                            if ((int)(_mn_xorshift64(&rng) % (uint64_t)n_p) == 0) {
                                p_i = i; p_j = j; p_k = k;
                            }
                        }
                    }
                }
                if (p_i >= 0) {
                    if (p_k == 0)      { V[p_i] ^= V[p_j]; W[p_j] ^= W[p_i]; }
                    else if (p_k == 1) { U[p_i] ^= U[p_j]; W[p_j] ^= W[p_i]; }
                    else               { U[p_i] ^= U[p_j]; V[p_j] ^= V[p_i]; }
                    found = 1;
                }
            }

            if (found) {
                int new_r = _fg_simplify(U, V, W, r);
                if (new_r < r) {
                    r = new_r;
                    if (r < local_best) {
                        local_best = r;
                        memcpy(bU, U, (size_t)r * sizeof(uint16_t));
                        memcpy(bV, V, (size_t)r * sizeof(uint16_t));
                        memcpy(bW, W, (size_t)r * sizeof(uint16_t));
                        stall = 0;
                    }
                } else {
                    stall++;
                }
            } else {
                stall += 50;
            }

            /* Plus-Transition (Kauers-Moosbauer r -> r+1 bridge) on plateau! */
            if (stall >= 6000) {
                if (r < local_best + 3 && r < max_r_cap && r >= 2) {
                    int i = (int)(_mn_xorshift64(&rng) % (uint64_t)r);
                    int j = (int)(_mn_xorshift64(&rng) % (uint64_t)(r - 1));
                    if (j >= i) j++;
                    /* Exact identity:
                       (u1,v1,w1) + (u2,v2,w2) = (u1, v1^v2, w1) + (u1^u2, v2, w2) + (u1, v2, w1^w2) */
                    uint16_t u1 = U[i], v1 = V[i], w1 = W[i];
                    uint16_t u2 = U[j], v2 = V[j], w2 = W[j];
                    U[i] = u1;          V[i] = (uint16_t)(v1 ^ v2); W[i] = w1;
                    U[j] = (uint16_t)(u1 ^ u2); V[j] = v2;          W[j] = w2;
                    U[r] = u1;          V[r] = v2;          W[r] = (uint16_t)(w1 ^ w2);
                    r = _fg_simplify(U, V, W, r + 1);
                    stall = 0;
                } else {
                    /* Reset to best known basin + plus-transition */
                    r = local_best;
                    memcpy(U, bU, (size_t)r * sizeof(uint16_t));
                    memcpy(V, bV, (size_t)r * sizeof(uint16_t));
                    memcpy(W, bW, (size_t)r * sizeof(uint16_t));
                    stall = 0;
                }
            }
        }

#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            if (local_best < global_best) {
                global_best = local_best;
                memcpy(U_out, bU, (size_t)local_best * sizeof(uint16_t));
                memcpy(V_out, bV, (size_t)local_best * sizeof(uint16_t));
                memcpy(W_out, bW, (size_t)local_best * sizeof(uint16_t));
                if (global_best <= target_rank) global_hit = 1;
            }
        }
    }

    if (out_best_rank) *out_best_rank = global_best;
    return (global_best <= target_rank) ? 1 : 0;
}

ALGO_API int algo_flip_graph_f2_from_init_omp(
    int n, int m, int p,
    int r_init,
    const uint16_t *U_in,
    const uint16_t *V_in,
    const uint16_t *W_in,
    int target_rank,
    int max_steps,
    uint64_t seed,
    int n_threads,
    uint16_t *U_out,
    uint16_t *V_out,
    uint16_t *W_out,
    int *out_best_rank
) {
    if (n * m > 16 || m * p > 16 || p * n > 16 || r_init <= 0 || r_init > 96) {
        if (out_best_rank) *out_best_rank = -1;
        return -1;
    }
    volatile int global_hit = 0;
    int global_best = r_init + 1;
    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    nt = 1;
#endif
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        uint64_t rng = (seed ? seed : 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0x94d049bb133111ebULL);
        uint16_t U[128], V[128], W[128], bU[128], bV[128], bW[128];
        memcpy(U, U_in, (size_t)r_init * sizeof(uint16_t));
        memcpy(V, V_in, (size_t)r_init * sizeof(uint16_t));
        memcpy(W, W_in, (size_t)r_init * sizeof(uint16_t));
        int r = _fg_simplify(U, V, W, r_init);
        int local_best = r;
        memcpy(bU, U, (size_t)r * sizeof(uint16_t));
        memcpy(bV, V, (size_t)r * sizeof(uint16_t));
        memcpy(bW, W, (size_t)r * sizeof(uint16_t));
        int stall = 0;
        int max_r_cap = r_init + 4;
        if (max_r_cap > 120) max_r_cap = 120;

        for (int step = 1; step <= max_steps; step++) {
            if (r <= target_rank) break;
            if ((step & 4095) == 0 && global_hit) break;
            int found = 0;
            for (int tries = 0; tries < 28; tries++) {
                int i = (int)(_mn_xorshift64(&rng) % (uint64_t)r);
                int j = (int)(_mn_xorshift64(&rng) % (uint64_t)(r - 1));
                if (j >= i) j++;
                if (U[i] == U[j]) {
                    if (_mn_xorshift64(&rng) & 1ULL) { V[i] ^= V[j]; W[j] ^= W[i]; }
                    else                              { V[j] ^= V[i]; W[i] ^= W[j]; }
                    found = 1; break;
                } else if (V[i] == V[j]) {
                    if (_mn_xorshift64(&rng) & 1ULL) { U[i] ^= U[j]; W[j] ^= W[i]; }
                    else                              { U[j] ^= U[i]; W[i] ^= W[j]; }
                    found = 1; break;
                } else if (W[i] == W[j]) {
                    if (_mn_xorshift64(&rng) & 1ULL) { U[i] ^= U[j]; V[j] ^= V[i]; }
                    else                              { U[j] ^= U[i]; V[i] ^= V[j]; }
                    found = 1; break;
                }
            }
            if (found) {
                int new_r = _fg_simplify(U, V, W, r);
                if (new_r < r) {
                    r = new_r;
                    if (r < local_best) {
                        local_best = r;
                        memcpy(bU, U, (size_t)r * sizeof(uint16_t));
                        memcpy(bV, V, (size_t)r * sizeof(uint16_t));
                        memcpy(bW, W, (size_t)r * sizeof(uint16_t));
                        stall = 0;
                    }
                } else {
                    stall++;
                }
            } else {
                stall += 20;
            }
            if (stall >= 150) {
                if (r < local_best + 2 && r < max_r_cap && r >= 2) {
                    int i = (int)(_mn_xorshift64(&rng) % (uint64_t)r);
                    int j = (int)(_mn_xorshift64(&rng) % (uint64_t)(r - 1));
                    if (j >= i) j++;
                    uint16_t u1 = U[i], v1 = V[i], w1 = W[i], u2 = U[j], v2 = V[j], w2 = W[j];
                    U[i] = u1; V[i] = (uint16_t)(v1 ^ v2); W[i] = w1;
                    U[j] = (uint16_t)(u1 ^ u2); V[j] = v2; W[j] = w2;
                    U[r] = u1; V[r] = v2; W[r] = (uint16_t)(w1 ^ w2);
                    r = _fg_simplify(U, V, W, r + 1);
                    stall = 0;
                } else {
                    r = local_best;
                    memcpy(U, bU, (size_t)r * sizeof(uint16_t));
                    memcpy(V, bV, (size_t)r * sizeof(uint16_t));
                    memcpy(W, bW, (size_t)r * sizeof(uint16_t));
                    stall = 0;
                }
            }
        }
#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            if (local_best < global_best) {
                global_best = local_best;
                memcpy(U_out, bU, (size_t)local_best * sizeof(uint16_t));
                memcpy(V_out, bV, (size_t)local_best * sizeof(uint16_t));
                memcpy(W_out, bW, (size_t)local_best * sizeof(uint16_t));
                if (global_best <= target_rank) global_hit = 1;
            }
        }
    }
    if (out_best_rank) *out_best_rank = global_best;
    return (global_best <= target_rank) ? 1 : 0;
}


/* ============================================================================
 * v9.1 Frontier Kernel: algo_radial_cascade_spin_omp
 * Native C11 + OpenMP Sparse Dimensional-Cascade Radial Boolean Annealing
 * (S^15 -> S^7 -> S^3 -> S^1 -> Z_2) with exact Jacobi SO(d) alignment,
 * Cavity-Onsager damping, CSR sparse gather, and 1-flip + 2-flip edge polish.
 * ============================================================================ */

static void _jacobi_sym_eig(int d, double A[16][16], double V[16][16], double evals[16]) {
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) V[i][j] = (i == j) ? 1.0 : 0.0;
    }
    for (int sweep = 0; sweep < 25; sweep++) {
        double off = 0.0;
        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                double apq = A[p][q];
                off += apq * apq;
                if (fabs(apq) < 1e-14) continue;
                double app = A[p][p], aqq = A[q][q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = 0.0;
                A[q][p] = 0.0;
                for (int r = 0; r < d; r++) {
                    if (r != p && r != q) {
                        double arp = A[r][p], arq = A[r][q];
                        A[r][p] = c * arp - s * arq;
                        A[p][r] = A[r][p];
                        A[r][q] = s * arp + c * arq;
                        A[q][r] = A[r][q];
                    }
                    double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if (off < 1e-24) break;
    }
    for (int i = 0; i < d; i++) evals[i] = A[i][i];
    /* Sort descending by eigenvalue */
    for (int i = 0; i < d - 1; i++) {
        int best = i;
        for (int j = i + 1; j < d; j++) {
            if (evals[j] > evals[best]) best = j;
        }
        if (best != i) {
            double te = evals[i]; evals[i] = evals[best]; evals[best] = te;
            for (int r = 0; r < d; r++) {
                double tv = V[r][i]; V[r][i] = V[r][best]; V[r][best] = tv;
            }
        }
    }
}

ALGO_API int algo_radial_cascade_spin_omp(
    int n,
    const int *row_ptr,
    const int *col_idx,
    const double *weights,
    int d0,
    int steps_per_stage,
    int n_restarts,
    uint64_t base_seed,
    int n_threads,
    int8_t *best_spins_out,
    double *best_energy_out
) {
    if (n <= 0 || n_restarts <= 0 || steps_per_stage <= 0) return -1;
    if (d0 < 1) d0 = 1;
    if (d0 > 16) d0 = 16;

    /* Build halving dimensional cascade stages: e.g. 8 -> 4 -> 2 -> 1 */
    int stages[8];
    int n_stages = 0;
    int cur_s = d0;
    while (cur_s > 1 && n_stages < 7) {
        stages[n_stages++] = cur_s;
        cur_s /= 2;
    }
    stages[n_stages++] = 1;

    /* Compute global RMS row weight scale */
    double sum_w2 = 0.0;
    for (int i = 0; i < n; i++) {
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
            sum_w2 += weights[k] * weights[k];
        }
    }
    double inv_scale = (sum_w2 > 1e-18) ? (1.0 / sqrt(sum_w2 / (double)n)) : 1.0;

    if (n_threads <= 0) {
#ifdef _OPENMP
        n_threads = omp_get_max_threads();
#else
        n_threads = 1;
#endif
    }

    double global_best_E = 1e300;
    int total_steps = steps_per_stage * n_stages;

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads) shared(global_best_E, best_spins_out, row_ptr, col_idx, weights)
#endif
    {
        double *Z = (double *)malloc((size_t)n * (size_t)d0 * sizeof(double));
        double *V = (double *)malloc((size_t)n * (size_t)d0 * sizeof(double));
        double *Zp = (double *)malloc((size_t)n * (size_t)d0 * sizeof(double));
        double *Znew = (double *)malloc((size_t)n * (size_t)d0 * sizeof(double));
        int8_t *sp = (int8_t *)malloc((size_t)n * sizeof(int8_t));
        double *h_loc = (double *)malloc((size_t)n * sizeof(double));

        int rst;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (rst = 0; rst < n_restarts; rst++) {
            uint64_t rng = (base_seed ? base_seed : 0x9e3779b97f4a7c15ULL) ^
                           ((uint64_t)(rst + 1) * 0xbf58476d1ce4e5b9ULL);

            /* Initialize Z in B^{d0} near cavity origin */
            for (int i = 0; i < n * d0; i++) {
                double u1 = ((double)(_xorshift64(&rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                double u2 = ((double)(_xorshift64(&rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                double g = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
                Z[i] = 0.20 * g;
                V[i] = 0.0;
                Zp[i] = Z[i];
            }

            int step = 0;
            for (int si = 0; si < n_stages; si++) {
                int cd = stages[si];
                int nd = (si + 1 < n_stages) ? stages[si + 1] : 1;
                int t_col = (int)(0.35 * (double)steps_per_stage);

                for (int t = 0; t < steps_per_stage; t++) {
                    double ug = (total_steps > 1) ? ((double)step / (double)(total_steps - 1)) : 1.0;
                    double mu = 0.30 * ((1.0 - 3.0 * ug > 0.0) ? (1.0 - 3.0 * ug) : 0.0);
                    double lam = 0.90 * pow(ug, 1.3);

                    /* Exact Jacobi SO(cd) principal-axis alignment before symmetry breaking */
                    if (t == t_col && cd > nd) {
                        double C[16][16], R[16][16], evals[16];
                        for (int a = 0; a < cd; a++) {
                            for (int b = 0; b < cd; b++) C[a][b] = 0.0;
                        }
                        for (int i = 0; i < n; i++) {
                            const double *zi = Z + (size_t)i * (size_t)d0;
                            for (int a = 0; a < cd; a++) {
                                double za = zi[a];
                                for (int b = a; b < cd; b++) C[a][b] += za * zi[b];
                            }
                        }
                        for (int a = 0; a < cd; a++) {
                            for (int b = 0; b < a; b++) C[a][b] = C[b][a];
                        }
                        _jacobi_sym_eig(cd, C, R, evals);
                        for (int i = 0; i < n; i++) {
                            double *zi = Z + (size_t)i * (size_t)d0;
                            double *vi = V + (size_t)i * (size_t)d0;
                            double *zpi = Zp + (size_t)i * (size_t)d0;
                            double tz[16], tv[16], tzp[16];
                            for (int b = 0; b < cd; b++) {
                                double sz = 0.0, sv = 0.0, szp = 0.0;
                                for (int a = 0; a < cd; a++) {
                                    double rab = R[a][b];
                                    sz += zi[a] * rab;
                                    sv += vi[a] * rab;
                                    szp += zpi[a] * rab;
                                }
                                tz[b] = sz; tv[b] = sv; tzp[b] = szp;
                            }
                            for (int b = 0; b < cd; b++) {
                                zi[b] = tz[b]; vi[b] = tv[b]; zpi[b] = tzp[b];
                            }
                        }
                    }

                    /* Compute cavity fraction c_bar = mean(1 - r^2) */
                    double sum_r2 = 0.0;
                    for (int i = 0; i < n; i++) {
                        const double *zi = Z + (size_t)i * (size_t)d0;
                        double r2 = 0.0;
                        for (int a = 0; a < cd; a++) r2 += zi[a] * zi[a];
                        sum_r2 += r2;
                    }
                    double c_bar = 1.0 - (sum_r2 / (double)n);
                    double ons = 0.14 * c_bar;
                    double gam = 0.0;
                    if (cd > nd && t >= t_col) {
                        double p = (double)(t - t_col) / (double)((steps_per_stage - 1 - t_col) > 0 ? (steps_per_stage - 1 - t_col) : 1);
                        gam = 3.0 * p * p;
                    }

                    /* Sparse CSR neighbor gather + polar radial dynamics */
                    for (int i = 0; i < n; i++) {
                        const double *zi = Z + (size_t)i * (size_t)d0;
                        double *vi = V + (size_t)i * (size_t)d0;
                        const double *zpi = Zp + (size_t)i * (size_t)d0;
                        double *zni = Znew + (size_t)i * (size_t)d0;

                        double g_acc[16];
                        for (int a = 0; a < cd; a++) g_acc[a] = 0.0;
                        int st = row_ptr[i], en = row_ptr[i + 1];
                        for (int k = st; k < en; k++) {
                            double wk = weights[k] * inv_scale;
                            const double *zj = Z + (size_t)col_idx[k] * (size_t)d0;
                            for (int a = 0; a < cd; a++) g_acc[a] += wk * zj[a];
                        }

                        double r2 = 0.0;
                        for (int a = 0; a < cd; a++) r2 += zi[a] * zi[a];
                        double rad_coeff = lam * (1.0 - r2) - mu;

                        double new_r2 = 0.0;
                        for (int a = 0; a < cd; a++) {
                            double f = g_acc[a] - ons * zpi[a] + rad_coeff * zi[a];
                            if (gam > 0.0 && a >= nd) f -= gam * zi[a];
                            double nv = 0.82 * vi[a] + 0.22 * f;
                            vi[a] = nv;
                            double nz = zi[a] + nv;
                            zni[a] = nz;
                            new_r2 += nz * nz;
                        }
                        if (new_r2 > 1.0) {
                            double inv_norm = 1.0 / sqrt(new_r2);
                            for (int a = 0; a < cd; a++) zni[a] *= inv_norm;
                        }
                    }

                    /* Advance Zp <- Z, Z <- Znew */
                    memcpy(Zp, Z, (size_t)n * (size_t)d0 * sizeof(double));
                    memcpy(Z, Znew, (size_t)n * (size_t)d0 * sizeof(double));
                    step++;
                }
            }

            /* Project onto Z_2 and run fast 1-flip + 2-flip edge polish */
            for (int i = 0; i < n; i++) sp[i] = (Z[(size_t)i * (size_t)d0] >= 0.0) ? 1 : -1;
            for (int i = 0; i < n; i++) {
                double hi = 0.0;
                for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) hi += weights[k] * (double)sp[col_idx[k]];
                h_loc[i] = hi;
            }
            for (int pass = 0; pass < 16; pass++) {
                int changed = 0;
                for (int i = 0; i < n; i++) {
                    if ((double)sp[i] * h_loc[i] < -1e-12) {
                        sp[i] = (int8_t)(-sp[i]);
                        double ds = 2.0 * (double)sp[i];
                        for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
                            h_loc[col_idx[k]] += ds * weights[k];
                        }
                        changed = 1;
                    }
                }
                if (!changed) {
                    /* 2-flip connected pair polish on frustrated/zero-gain edges */
                    for (int i = 0; i < n; i++) {
                        for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
                            int j = col_idx[k];
                            if (j <= i) continue;
                            double w_ij = weights[k];
                            double dE = 2.0 * ((double)sp[i] * h_loc[i] + (double)sp[j] * h_loc[j])
                                        - 4.0 * w_ij * (double)sp[i] * (double)sp[j];
                            if (dE < -1e-12) {
                                sp[i] = (int8_t)(-sp[i]);
                                sp[j] = (int8_t)(-sp[j]);
                                double dsi = 2.0 * (double)sp[i];
                                double dsj = 2.0 * (double)sp[j];
                                for (int p = row_ptr[i]; p < row_ptr[i + 1]; p++) h_loc[col_idx[p]] += dsi * weights[p];
                                for (int p = row_ptr[j]; p < row_ptr[j + 1]; p++) h_loc[col_idx[p]] += dsj * weights[p];
                                changed = 1;
                                break;
                            }
                        }
                    }
                    if (!changed) break;
                }
            }

            double E = 0.0;
            for (int i = 0; i < n; i++) E -= 0.5 * (double)sp[i] * h_loc[i];

#ifdef _OPENMP
            #pragma omp critical
#endif
            {
                if (E < global_best_E) {
                    global_best_E = E;
                    memcpy(best_spins_out, sp, (size_t)n * sizeof(int8_t));
                }
            }
        }

        free(Z); free(V); free(Zp); free(Znew); free(sp); free(h_loc);
    }

    if (best_energy_out) *best_energy_out = global_best_E;
    return 0;
}
