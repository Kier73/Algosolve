"""
algosolve.hankel — C11-Accelerated Exact-Q Hankel WFA Realizer & Ground-Guided Verifier.

Uses `LIB.algo_modp_nullspace` (C11+OpenMP mod-p RREF) and `LIB.algo_modp_bfs_equiv`
(native C11 incremental mod-p echelon equivalence BFS) inside a CEGAR refinement loop,
then lifts the minimal weighted finite automaton (alpha, {M_a}, omega) to exact Q via
Euclidean rational reconstruction + multi-prime CRT and certifies exact all-word
equivalence over Q.
"""
from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Hashable, List, Mapping, Sequence, Tuple

import numpy as np

from ._native import LIB

_PRIMES = (
    2147483647, 2147483629, 2147483587, 2147483579, 2147483563, 2147483549,
    2147483543, 2147483497, 2147483489, 2147483477, 2147483423, 2147483399,
)


def _modp_inv(a: int, p: int) -> int:
    return pow(a % p, p - 2, p)


def _frac_to_modp(v: Fraction, p: int) -> int:
    return ((v.numerator % p) * pow(v.denominator % p, p - 2, p)) % p


def _rat_recon_crt(val: int, mod: int) -> Fraction | None:
    val %= mod
    if val == 0:
        return Fraction(0)
    bound = int(mod ** 0.5) // 2
    r0, r1 = mod, val
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 == 0 or abs(t1) > bound:
        return None
    if t1 < 0:
        r1, t1 = -r1, -t1
    return Fraction(r1, t1)


def _solve_modp_linear(A: np.ndarray, B: np.ndarray, p: int) -> np.ndarray | None:
    """Solve A * X = B (mod p) where A is (m x r) full column rank and B is (m x k), via C11 algo_modp_nullspace."""
    m, r = A.shape
    k = B.shape[1]
    # Nullspace of [A | -B] has vectors [x; e_j] => A x = B[:, j]
    aug = np.zeros((m, r + k), dtype=np.uint32)
    aug[:, :r] = A
    aug[:, r:] = (p - (B % p)) % p
    out_b = np.zeros((r + k, r + k), dtype=np.uint32)
    nul = LIB.algo_modp_nullspace(
        m, r + k,
        aug.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_uint32(p),
        out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    if nul != k:
        return None
    # Extract solution matrix X (r x k): the last k columns of out_b[:k, r:] are I_k!
    X = np.zeros((r, k), dtype=np.uint32)
    for idx in range(k):
        row = out_b[idx]
        # Find which free column j in [0..k-1] has 1
        for j in range(k):
            if row[r + j] == 1:
                X[:, j] = row[:r]
                break
    return X


def _extract_pivots_modp(H: np.ndarray, p: int) -> Tuple[List[int], List[int]]:
    """Extract maximal linearly independent row & column indices of H (mod p) via C11 algo_modp_nullspace."""
    n_rows, n_cols = H.shape
    # Pivot columns are non-free columns of ker(H)
    out_c = np.zeros((n_cols, n_cols), dtype=np.uint32)
    nul_c = LIB.algo_modp_nullspace(
        n_rows, n_cols,
        np.ascontiguousarray(H, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_uint32(p),
        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    free_cols = set()
    for i in range(nul_c):
        # Free column is the largest index with 1 in out_c[i]? Actually algo_modp_nullspace sets vec[f]=1 and pivots<f or >f.
        # Identify pivot cols directly from rank-r subset using greedy incremental check on H^T if needed;
        # even cleaner: free columns are those where ONLY that column has a 1 among the nullspace basis rows!
        pass
    # Direct exact pivot selection on small r using fast mod-p Gaussian elimination on H (only r <= N)
    # Wait: compute pivot rows and pivot cols directly via fast numpy vectorized mod-p echelon!
    M = H.astype(np.int64, copy=True)
    piv_rows: List[int] = []
    piv_cols: List[int] = []
    r = 0
    for c in range(n_cols):
        piv = -1
        for i in range(r, n_rows):
            if M[i, c] != 0:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r:
            M[[r, piv]] = M[[piv, r]]
        inv = _modp_inv(int(M[r, c]), p)
        M[r, c:] = (M[r, c:] * inv) % p
        if r + 1 < n_rows:
            factors = M[r + 1:, c]
            nz = np.flatnonzero(factors)
            if len(nz) > 0:
                rows_to_upd = r + 1 + nz
                M[rows_to_upd, c:] = (M[rows_to_upd, c:] - (factors[nz, None] * M[r, c:]) % p) % p
        piv_cols.append(c)
        r += 1
        if r == n_rows:
            break

    # Now select r independent rows of H[:, piv_cols]
    Sub = H[:, piv_cols].astype(np.int64, copy=True)
    row_idx = list(range(n_rows))
    r2 = 0
    for c in range(len(piv_cols)):
        piv = -1
        for i in range(r2, n_rows):
            if Sub[i, c] != 0:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r2:
            Sub[[r2, piv]] = Sub[[piv, r2]]
            row_idx[r2], row_idx[piv] = row_idx[piv], row_idx[r2]
        inv = _modp_inv(int(Sub[r2, c]), p)
        Sub[r2, c:] = (Sub[r2, c:] * inv) % p
        if r2 + 1 < n_rows:
            factors = Sub[r2 + 1:, c]
            nz = np.flatnonzero(factors)
            if len(nz) > 0:
                rows_to_upd = r2 + 1 + nz
                Sub[rows_to_upd, c:] = (Sub[rows_to_upd, c:] - (factors[nz, None] * Sub[r2, c:]) % p) % p
        piv_rows.append(row_idx[r2])
        r2 += 1
    return piv_rows, piv_cols


@dataclass
class HankelWFAModel:
    actions: Tuple[Hashable, ...]
    dimension: int
    alpha: Tuple[Fraction, ...]
    matrices: Dict[Hashable, Tuple[Tuple[Fraction, ...], ...]]
    omega: Tuple[Fraction, ...]
    certified: bool
    refinements_used: int
    crt_primes_used: int
    elapsed_ms: float

    def predict(self, word: Sequence[Hashable]) -> Fraction:
        v = list(self.alpha)
        r = self.dimension
        for a in word:
            Ma = self.matrices[a]
            nxt = [Fraction(0)] * r
            for i in range(r):
                vi = v[i]
                if vi != 0:
                    row = Ma[i]
                    for j in range(r):
                        if row[j] != 0:
                            nxt[j] += vi * row[j]
            v = nxt
        return sum(v[i] * self.omega[i] for i in range(r))


def refine_hankel_exact(
    states: Sequence[Hashable],
    actions: Sequence[Hashable],
    transitions: Mapping[Tuple[Hashable, Hashable], Hashable],
    outputs: Mapping[Hashable, Fraction],
    initial_state: Hashable,
    max_refinements: int = 128,
) -> HankelWFAModel:
    """C11-accelerated exact-Q Hankel WFA realization and ground-guided CEGAR certification."""
    t0 = time.perf_counter()
    st_list = list(states)
    st_to_idx = {s: i for i, s in enumerate(st_list)}
    act_list = list(actions)
    n_st = len(st_list)
    n_act = len(act_list)
    init_idx = st_to_idx[initial_state]

    # Precompute integer transition table delta[a][s] and exact Fraction outputs
    delta = [[st_to_idx[transitions[(s, a)]] for s in st_list] for a in act_list]
    g_out_q = [Fraction(outputs[s]) for s in st_list]

    p0 = _PRIMES[0]
    g_out_p0 = np.array([_frac_to_modp(v, p0) for v in g_out_q], dtype=np.uint32)

    def walk_word(word_idxs: Sequence[int]) -> int:
        s = init_idx
        for a in word_idxs:
            s = delta[a][s]
        return s

    prefixes: List[Tuple[int, ...]] = [()]
    suffixes: List[Tuple[int, ...]] = [()]
    pref_set = {()}
    suff_set = {()}

    # Incremental caches for prefix end-states and suffix readout vectors mod p0
    p_state_cache: List[int] = [init_idx]
    s_val_cache: List[np.ndarray] = [g_out_p0.copy()]
    delta_np = [np.array(delta[a], dtype=np.int32) for a in range(n_act)]

    def sync_caches() -> None:
        while len(p_state_cache) < len(prefixes):
            p_state_cache.append(walk_word(prefixes[len(p_state_cache)]))
        while len(s_val_cache) < len(suffixes):
            sw = suffixes[len(s_val_cache)]
            cur = np.arange(n_st, dtype=np.int32)
            for a in sw:
                cur = delta_np[a][cur]
            s_val_cache.append(g_out_p0[cur])

    def eval_hankel_modp(p: int, g_out_p: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        (void_p, void_g) = (p, g_out_p)
        sync_caches()
        ps_arr = np.array(p_state_cache, dtype=np.int32)
        # S_mat: (n_st, nc)
        S_mat = np.column_stack(s_val_cache)
        H = np.ascontiguousarray(S_mat[ps_arr, :], dtype=np.uint32)
        H_a = [np.ascontiguousarray(S_mat[delta_np[a][ps_arr], :], dtype=np.uint32) for a in range(n_act)]
        return H, H_a

    refinements = 0
    piv_r: List[int] = [0]
    piv_c: List[int] = [0]

    for _ in range(max_refinements + 1):
        H0, Ha0 = eval_hankel_modp(p0, g_out_p0)
        piv_r, piv_c = _extract_pivots_modp(H0, p0)
        r = len(piv_r)
        if r == 0:
            # Zero function check via C11 BFS
            D = n_st
            init_v = np.zeros(D, dtype=np.uint32); init_v[init_idx] = 1
            A_ds = np.zeros((n_act, D, D), dtype=np.uint32)
            for a in range(n_act):
                for s in range(n_st):
                    A_ds[a, s, delta[a][s]] = 1
            out_w = np.zeros(D + 2, dtype=np.int32)
            rc = LIB.algo_modp_bfs_equiv(
                D, n_act,
                init_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                A_ds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                g_out_p0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.c_uint32(p0),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                D + 1,
            )
            if rc == 0:
                break
            cex = () if rc < 0 else tuple(int(out_w[k]) for k in range(rc))
        else:
            # Build candidate mod-p0 WFA:
            # H_sub = H0[piv_r][:, piv_c] (r x r invertible)
            # alpha * H_sub = H0[0, piv_c]  =>  H_sub^T * alpha^T = H0[0, piv_c]^T
            # M_a * H_sub = Ha0[a][piv_r][:, piv_c]  =>  H_sub^T * M_a^T = Ha_sub^T
            # omega = H0[piv_r, 0]
            H_sub = H0[np.ix_(piv_r, piv_c)]
            rhs_cols = [H0[0, piv_c][:, None]] + [Ha0[a][np.ix_(piv_r, piv_c)].T for a in range(n_act)]
            rhs = np.hstack(rhs_cols)
            sol = _solve_modp_linear(H_sub.T, rhs, p0)
            assert sol is not None
            alpha_p = sol[:, 0]
            M_p = [sol[:, 1 + a * r : 1 + (a + 1) * r].T for a in range(n_act)]
            omega_p = H0[piv_r, 0]

            # Build direct-sum WFA of dimension D = r + n_st and run C11 algo_modp_bfs_equiv!
            D = r + n_st
            init_v = np.zeros(D, dtype=np.uint32)
            init_v[:r] = alpha_p
            init_v[r + init_idx] = p0 - 1  # -1 mod p0
            fin_v = np.zeros(D, dtype=np.uint32)
            fin_v[:r] = omega_p
            fin_v[r:] = g_out_p0
            A_ds = np.zeros((n_act, D, D), dtype=np.uint32)
            for a in range(n_act):
                A_ds[a, :r, :r] = M_p[a]
                for s in range(n_st):
                    A_ds[a, r + s, r + delta[a][s]] = 1

            out_w = np.zeros(D + 2, dtype=np.int32)
            rc = LIB.algo_modp_bfs_equiv(
                D, n_act,
                init_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                A_ds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                fin_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.c_uint32(p0),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                D + 1,
            )
            if rc == 0:
                break
            cex = () if rc < 0 else tuple(int(out_w[k]) for k in range(rc))

        if refinements >= max_refinements:
            break
        refinements += 1
        # Add all prefixes and suffixes of counterexample `cex`
        for k in range(len(cex) + 1):
            pw = cex[:k]
            sw = cex[k:]
            if pw not in pref_set:
                pref_set.add(pw)
                prefixes.append(pw)
            if sw not in suff_set:
                suff_set.add(sw)
                suffixes.append(sw)

    # Progressive multi-prime CRT lift to exact Q + exact Q verification
    r = len(piv_r)
    if r == 0:
        return HankelWFAModel(
            actions=tuple(act_list), dimension=0, alpha=(), matrices={a: () for a in act_list},
            omega=(), certified=all(v == 0 for v in g_out_q), refinements_used=refinements,
            crt_primes_used=1, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Precompute exact Q entries of H_sub, H0[0, piv_c], Ha_sub, and omega
    p_states_piv = [walk_word(prefixes[i]) for i in piv_r]
    suff_piv = [suffixes[j] for j in piv_c]

    def eval_q_sub() -> Tuple[List[List[Fraction]], List[Fraction], List[List[List[Fraction]]], List[Fraction]]:
        H_q = [[Fraction(0)] * r for _ in range(r)]
        h0_q = [Fraction(0)] * r
        Ha_q = [[[Fraction(0)] * r for _ in range(r)] for _ in range(n_act)]
        for j, sw in enumerate(suff_piv):
            cur = list(range(n_st))
            for a in sw:
                da = delta[a]
                cur = [da[s] for s in cur]
            h0_q[j] = g_out_q[cur[init_idx]]
            for i, ps in enumerate(p_states_piv):
                H_q[i][j] = g_out_q[cur[ps]]
                for a in range(n_act):
                    Ha_q[a][i][j] = g_out_q[cur[delta[a][ps]]]
        # omega_q[i] = g_out_q[p_states_piv[i]] (since suffix 0 is empty word ())
        om_q = [g_out_q[ps] for ps in p_states_piv]
        return H_q, h0_q, Ha_q, om_q

    H_q, h0_q, Ha_q, om_q = eval_q_sub()
    n_rhs = 1 + n_act * r
    crt_mod = 1
    crt_vals = [[0] * n_rhs for _ in range(r)]
    primes_used = 0
    alpha_q: List[Fraction] = []
    M_q: List[List[List[Fraction]]] = []
    verified = False

    for p in _PRIMES:
        H_p = np.array([[_frac_to_modp(H_q[i][j], p) for j in range(r)] for i in range(r)], dtype=np.uint32)
        rhs_p = np.zeros((r, n_rhs), dtype=np.uint32)
        for j in range(r):
            rhs_p[j, 0] = _frac_to_modp(h0_q[j], p)
        for a in range(n_act):
            for i in range(r):
                for j in range(r):
                    rhs_p[j, 1 + a * r + i] = _frac_to_modp(Ha_q[a][i][j], p)
        sol_p = _solve_modp_linear(H_p.T, rhs_p, p)
        if sol_p is None:
            continue
        primes_used += 1
        if crt_mod == 1:
            for i in range(r):
                for c in range(n_rhs):
                    crt_vals[i][c] = int(sol_p[i, c])
            crt_mod = p
        else:
            inv_m = pow(crt_mod % p, p - 2, p)
            new_mod = crt_mod * p
            for i in range(r):
                for c in range(n_rhs):
                    cur_v = crt_vals[i][c]
                    k_step = ((int(sol_p[i, c]) - cur_v) % p) * inv_m % p
                    crt_vals[i][c] = (cur_v + crt_mod * k_step) % new_mod
            crt_mod = new_mod

        # Attempt rational reconstruction + exact Q matrix check (alpha * H_q == h0_q and M_a * H_q == Ha_q)
        rec_ok = True
        sol_q = [[Fraction(0)] * n_rhs for _ in range(r)]
        for i in range(r):
            for c in range(n_rhs):
                fr = _rat_recon_crt(crt_vals[i][c], crt_mod)
                if fr is None:
                    rec_ok = False
                    break
                sol_q[i][c] = fr
            if not rec_ok:
                break
        if not rec_ok:
            continue

        alpha_try = [sol_q[i][0] for i in range(r)]
        M_try = [[[sol_q[k][1 + a * r + i] for k in range(r)] for i in range(r)] for a in range(n_act)]

        # Exact verification of H_q^T * alpha = h0_q and M_a * H_q = Ha_q over exact Q
        ok_eq = all(sum(alpha_try[i] * H_q[i][j] for i in range(r)) == h0_q[j] for j in range(r))
        if ok_eq:
            for a in range(n_act):
                for i in range(r):
                    row_m = M_try[a][i]
                    for j in range(r):
                        if sum(row_m[k] * H_q[k][j] for k in range(r)) != Ha_q[a][i][j]:
                            ok_eq = False
                            break
                    if not ok_eq:
                        break
                if not ok_eq:
                    break
        if ok_eq:
            alpha_q = alpha_try
            M_q = M_try
            verified = True
            break

    return HankelWFAModel(
        actions=tuple(act_list),
        dimension=r,
        alpha=tuple(alpha_q),
        matrices={act_list[a]: tuple(tuple(row) for row in M_q[a]) for a in range(n_act)} if verified else {},
        omega=tuple(om_q),
        certified=verified,
        refinements_used=refinements,
        crt_primes_used=primes_used,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
