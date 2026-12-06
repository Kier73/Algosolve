"""
algosolve.rational_koopman — Exact Rational (Q) Polynomial Koopman Distillation &
Conservation Law Discovery.

Extends backward fixed-point invariant-subspace distillation from F_2 to exact
arbitrary-precision rational (Fraction) polynomial dynamical systems x_{t+1} = F_a(x_t)
over Q^n (and R^n), with zero floating-point drift:
  1. Computes exact symbolic pullbacks U_{F_a}(m_j) on all monomials M_D of degree <= D.
  2. Contracts S_{k+1} = intersection_a { g in S_k : U_{F_a}(g) in S_k } via exact Q-RREF.
  3. Extracts exact finite-dimensional Koopman matrices K_a in Q^{d x d}, all exact
     nonlinear polynomial conservation laws E(F_a(x)) = E(x), and O(d^3 log T) exact
     rational trajectory prediction.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement
from typing import Dict, List, Mapping, Sequence, Tuple

Monomial = Tuple[int, ...]  # exponent tuple (e_0, ..., e_{n-1})
QPoly = Dict[Monomial, Fraction]


def qpoly_add(a: QPoly, b: QPoly) -> QPoly:
    out = dict(a)
    for m, c in b.items():
        nv = out.get(m, Fraction(0)) + c
        if nv == 0:
            out.pop(m, None)
        else:
            out[m] = nv
    return out


def qpoly_mul(a: QPoly, b: QPoly) -> QPoly:
    if not a or not b:
        return {}
    out: QPoly = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            m = tuple(ea + eb for ea, eb in zip(ma, mb))
            nv = out.get(m, Fraction(0)) + ca * cb
            if nv == 0:
                out.pop(m, None)
            else:
                out[m] = nv
    return out


def qpoly_compose_monomial(mon: Monomial, F: Sequence[QPoly]) -> QPoly:
    n = len(mon)
    zero_mon = (0,) * n
    acc: QPoly = {zero_mon: Fraction(1)}
    for i, exp in enumerate(mon):
        if exp == 0:
            continue
        base = F[i]
        # Binary exponentiation of polynomial base^exp
        e = exp
        p: QPoly = {zero_mon: Fraction(1)}
        cur = base
        while e > 0:
            if e & 1:
                p = qpoly_mul(p, cur)
            e >>= 1
            if e > 0:
                cur = qpoly_mul(cur, cur)
        acc = qpoly_mul(acc, p)
        if not acc:
            break
    return acc


def qpoly_eval(p: QPoly, x: Sequence[Fraction]) -> Fraction:
    total = Fraction(0)
    for mon, coeff in p.items():
        term = coeff
        for xi, ei in zip(x, mon):
            if ei:
                term *= xi ** ei
        total += term
    return total


_MODP_PRIME = 2147483647  # 2^31 - 1 (Mersenne prime)


def _rat_reconstruct(r: int, p: int = _MODP_PRIME) -> Fraction | None:
    """Euclidean rational reconstruction: find unique n/d = r (mod p) with |n|, d < sqrt(p/2)."""
    r %= p
    if r == 0:
        return Fraction(0)
    bound = 32767  # < sqrt((2^31 - 1)/2)
    r0, r1 = p, r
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


def _q_rref_nullspace_exact_py(rows: List[List[Fraction]], ncols: int) -> List[List[Fraction]]:
    """Pure-Python exact Fraction RREF fallback."""
    M = [list(r) for r in rows if any(v != 0 for v in r)]
    nrows = len(M)
    piv_cols: List[int] = []
    r = 0
    for c in range(ncols):
        piv = -1
        for i in range(r, nrows):
            if M[i][c] != 0:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r:
            M[r], M[piv] = M[piv], M[r]
        scale = M[r][c]
        M[r] = [v / scale for v in M[r]]
        for i in range(nrows):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [M[i][j] - f * M[r][j] for j in range(ncols)]
        piv_cols.append(c)
        r += 1
        if r == nrows:
            break

    piv_set = set(piv_cols)
    piv_row_map = {c: idx for idx, c in enumerate(piv_cols)}
    basis: List[List[Fraction]] = []
    for f in range(ncols):
        if f in piv_set:
            continue
        vec = [Fraction(0)] * ncols
        vec[f] = Fraction(1)
        for pc, ri in piv_row_map.items():
            vec[pc] = -M[ri][f]
        basis.append(vec)
    return basis


def q_rref_nullspace(rows: List[List[Fraction]], ncols: int) -> List[List[Fraction]]:
    """Exact rational nullspace basis of M (rows x ncols): uses C11+OpenMP mod-p RREF +
    Euclidean rational reconstruction + exact Fraction verification (with exact fallback)."""
    nz_rows = [r for r in rows if any(v != 0 for v in r)]
    nrows = len(nz_rows)
    if nrows == 0:
        return [[Fraction(1 if i == j else 0) for j in range(ncols)] for i in range(ncols)]
    if nrows * ncols < 600:
        return _q_rref_nullspace_exact_py(nz_rows, ncols)

    import ctypes
    import numpy as np
    from ._native import LIB

    p = _MODP_PRIME
    mat = np.zeros((nrows, ncols), dtype=np.uint32)
    try:
        for i, r in enumerate(nz_rows):
            for j, v in enumerate(r):
                if v != 0:
                    den = v.denominator % p
                    if den == 0:
                        return _q_rref_nullspace_exact_py(nz_rows, ncols)
                    val = (v.numerator % p) * pow(den, p - 2, p) % p
                    mat[i, j] = val
    except Exception:
        return _q_rref_nullspace_exact_py(nz_rows, ncols)

    out_basis = np.zeros((ncols, ncols), dtype=np.uint32)
    nullity = LIB.algo_modp_nullspace(
        nrows, ncols,
        mat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_uint32(p),
        out_basis.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    if nullity == 0:
        return []

    sparse_rows = [[(j, v) for j, v in enumerate(r) if v != 0] for r in nz_rows]
    basis: List[List[Fraction]] = []
    for b in range(nullity):
        vec: List[Fraction] = [Fraction(0)] * ncols
        row_u32 = out_basis[b]
        nz_cols = np.flatnonzero(row_u32)
        for j_np in nz_cols:
            j = int(j_np)
            val = int(row_u32[j])
            if val == 1:
                vec[j] = Fraction(1)
            elif val == p - 1:
                vec[j] = Fraction(-1)
            else:
                rec = _rat_reconstruct(val, p)
                if rec is None:
                    return _q_rref_nullspace_exact_py(nz_rows, ncols)
                vec[j] = rec
        # Sparse exact Fraction verification: M * vec == 0 identically!
        for sr in sparse_rows:
            s = Fraction(0)
            for j, v in sr:
                vj = vec[j]
                if vj != 0:
                    s += v * vj
            if s != 0:
                return _q_rref_nullspace_exact_py(nz_rows, ncols)
        basis.append(vec)
    return basis


def _q_rref_nullspace_unused(rows: List[List[Fraction]], ncols: int) -> List[List[Fraction]]:
    M = [list(r) for r in rows if any(v != 0 for v in r)]
    nrows = len(M)
    piv_cols: List[int] = []
    r = 0
    for c in range(ncols):
        piv = -1
        for i in range(r, nrows):
            if M[i][c] != 0:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r:
            M[r], M[piv] = M[piv], M[r]
        scale = M[r][c]
        M[r] = [v / scale for v in M[r]]
        for i in range(nrows):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [M[i][j] - f * M[r][j] for j in range(ncols)]
        piv_cols.append(c)
        r += 1
        if r == nrows:
            break

    piv_set = set(piv_cols)
    piv_row_map = {c: idx for idx, c in enumerate(piv_cols)}
    basis: List[List[Fraction]] = []
    for f in range(ncols):
        if f in piv_set:
            continue
        vec = [Fraction(0)] * ncols
        vec[f] = Fraction(1)
        for pc, ri in piv_row_map.items():
            vec[pc] = -M[ri][f]
        basis.append(vec)
    return basis


def q_solve_coords(basis_cols: List[List[Fraction]], target: List[Fraction]) -> List[Fraction]:
    """Solve B * c = target for c using exact rational Gauss-Jordan elimination."""
    nrows = len(target)
    ncols = len(basis_cols)
    aug = [[basis_cols[j][i] for j in range(ncols)] + [target[i]] for i in range(nrows)]
    piv_cols: List[int] = []
    r = 0
    for c in range(ncols):
        piv = -1
        for i in range(r, nrows):
            if aug[i][c] != 0:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r:
            aug[r], aug[piv] = aug[piv], aug[r]
        scale = aug[r][c]
        aug[r] = [v / scale for v in aug[r]]
        for i in range(nrows):
            if i != r and aug[i][c] != 0:
                f = aug[i][c]
                aug[i] = [aug[i][j] - f * aug[r][j] for j in range(ncols + 1)]
        piv_cols.append(c)
        r += 1
        if r == nrows:
            break
    sol = [Fraction(0)] * ncols
    for ri, pc in enumerate(piv_cols):
        sol[pc] = aug[ri][ncols]
    return sol


def q_matmul(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
    n = len(A)
    out = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = A[i][k]
            if aik == 0:
                continue
            for j in range(n):
                if B[k][j] != 0:
                    out[i][j] += aik * B[k][j]
    return out


def q_matvec(M: List[List[Fraction]], v: List[Fraction]) -> List[Fraction]:
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


@dataclass
class RationalKoopmanResult:
    n_vars: int
    action_names: Tuple[str, ...]
    basis_polys: Tuple[QPoly, ...]
    K: Tuple[List[List[Fraction]], ...]
    conservation_laws: Tuple[QPoly, ...]
    iterations: int
    initial_monomials: int
    distilled_dim: int
    elapsed_ms: float

    def lift(self, x: Sequence[Fraction]) -> List[Fraction]:
        return [qpoly_eval(p, x) for p in self.basis_polys]

    def predict_pow(self, x0: Sequence[Fraction], steps: int, action: str | int = 0) -> List[Fraction]:
        """Exact O(d^3 log T) rational matrix-exponentiation prediction of all distilled features."""
        a_idx = self.action_names.index(action) if isinstance(action, str) else int(action)
        base = [list(row) for row in self.K[a_idx]]
        v = self.lift(x0)
        e = int(steps)
        while e > 0:
            if e & 1:
                v = q_matvec(base, v)
            e >>= 1
            if e > 0:
                base = q_matmul(base, base)
        return v


def distill_rational_koopman(
    n_vars: int,
    actions: Mapping[str, Sequence[QPoly]],
    max_degree: int = 2,
    include_constant: bool = True,
) -> RationalKoopmanResult:
    """Exact Q backward fixed-point Koopman distillation S_{k+1} = intersection_a U_{F_a}^{-1}(S_k)."""
    t0 = time.perf_counter()
    action_names = tuple(actions.keys())

    # 1. Enumerate monomials of degree <= max_degree in Q[x_0, ..., x_{n-1}]
    monomials: List[Monomial] = []
    if include_constant:
        monomials.append((0,) * n_vars)
    for deg in range(1, max_degree + 1):
        for comb in combinations_with_replacement(range(n_vars), deg):
            exps = [0] * n_vars
            for idx in comb:
                exps[idx] += 1
            monomials.append(tuple(exps))
    P = len(monomials)
    mon_to_idx = {m: i for i, m in enumerate(monomials)}

    # 2. Compute exact symbolic pullbacks ONCE per action
    pullbacks: List[List[QPoly]] = []
    extra_mon_to_idx: Dict[Monomial, int] = {}
    for name in action_names:
        F = actions[name]
        act_pb: List[QPoly] = []
        for mon in monomials:
            pb = qpoly_compose_monomial(mon, F)
            act_pb.append(pb)
            for m in pb.keys():
                if m not in mon_to_idx and m not in extra_mon_to_idx:
                    extra_mon_to_idx[m] = len(extra_mon_to_idx)
        pullbacks.append(act_pb)

    n_extra = len(extra_mon_to_idx)
    P_head: List[List[List[Fraction]]] = []
    P_tail: List[List[List[Fraction]]] = []
    for act_pb in pullbacks:
        hc = [[Fraction(0)] * P for _ in range(P)]
        tc = [[Fraction(0)] * n_extra for _ in range(P)]
        for j, pb in enumerate(act_pb):
            for m, coeff in pb.items():
                if m in mon_to_idx:
                    hc[j][mon_to_idx[m]] = coeff
                else:
                    tc[j][extra_mon_to_idx[m]] = coeff
        P_head.append(hc)
        P_tail.append(tc)

    # 3. Fixed-point subspace contraction over Q
    B_cols: List[List[Fraction]] = [[Fraction(1 if i == j else 0) for i in range(P)] for j in range(P)]
    iterations = 0

    while len(B_cols) > 0:
        iterations += 1
        r = len(B_cols)
        # Left nullspace N_k of B_cols (vectors u in Q^P with u^T B_cols = 0)
        N_rows = q_rref_nullspace(B_cols, P)

        constraint_rows: List[List[Fraction]] = []
        for a_idx in range(len(action_names)):
            hc = P_head[a_idx]
            tc = P_tail[a_idx]
            img_head = [[Fraction(0)] * P for _ in range(r)]
            img_tail = [[Fraction(0)] * n_extra for _ in range(r)]
            for j, bcol in enumerate(B_cols):
                for idx, coeff in enumerate(bcol):
                    if coeff == 0:
                        continue
                    for p_i in range(P):
                        if hc[idx][p_i] != 0:
                            img_head[j][p_i] += coeff * hc[idx][p_i]
                    for e_i in range(n_extra):
                        if tc[idx][e_i] != 0:
                            img_tail[j][e_i] += coeff * tc[idx][e_i]

            for e_i in range(n_extra):
                row = [img_tail[j][e_i] for j in range(r)]
                if any(v != 0 for v in row):
                    constraint_rows.append(row)

            for nrow in N_rows:
                row = [sum(nrow[p_i] * img_head[j][p_i] for p_i in range(P)) for j in range(r)]
                if any(v != 0 for v in row):
                    constraint_rows.append(row)

        ker = q_rref_nullspace(constraint_rows, r)
        if len(ker) == r:
            break
        next_B: List[List[Fraction]] = []
        for cvec in ker:
            new_col = [Fraction(0)] * P
            for j, cj in enumerate(cvec):
                if cj == 0:
                    continue
                for p_i in range(P):
                    new_col[p_i] += cj * B_cols[j][p_i]
            next_B.append(new_col)
        B_cols = next_B

    # 4. Extract exact Koopman matrices K_a and conservation laws on S_inf
    d = len(B_cols)
    basis_polys: List[QPoly] = []
    for bcol in B_cols:
        poly: QPoly = {}
        for idx, coeff in enumerate(bcol):
            if coeff != 0:
                poly[monomials[idx]] = coeff
        basis_polys.append(poly)

    K_list: List[List[List[Fraction]]] = []
    cons_rows: List[List[Fraction]] = []
    for a_idx in range(len(action_names)):
        hc = P_head[a_idx]
        Ka = [[Fraction(0)] * d for _ in range(d)]
        for i, bcol in enumerate(B_cols):
            ih = [Fraction(0)] * P
            for idx, coeff in enumerate(bcol):
                if coeff == 0:
                    continue
                for p_i in range(P):
                    if hc[idx][p_i] != 0:
                        ih[p_i] += coeff * hc[idx][p_i]
            coords = q_solve_coords(B_cols, ih)
            Ka[i] = coords
        K_list.append(Ka)
        # Conservation law: sum_i c_i (U_a(g_i) - g_i) = 0  <=>  (Ka^T - I) c = 0
        for j in range(d):
            row = [Ka[i][j] - (Fraction(1) if i == j else Fraction(0)) for i in range(d)]
            if any(v != 0 for v in row):
                cons_rows.append(row)

    cons_ker = q_rref_nullspace(cons_rows, d) if d > 0 else []
    zero_mon = (0,) * n_vars
    conservation_laws: List[QPoly] = []
    for cvec in cons_ker:
        poly: QPoly = {}
        for i, ci in enumerate(cvec):
            if ci == 0:
                continue
            for m, coeff in basis_polys[i].items():
                nv = poly.get(m, Fraction(0)) + ci * coeff
                if nv == 0:
                    poly.pop(m, None)
                else:
                    poly[m] = nv
        # Skip trivial constant polynomials
        non_const = {m: c for m, c in poly.items() if m != zero_mon}
        if not non_const:
            continue
        conservation_laws.append(poly)

    dt = (time.perf_counter() - t0) * 1000.0
    return RationalKoopmanResult(
        n_vars=n_vars,
        action_names=action_names,
        basis_polys=tuple(basis_polys),
        K=tuple(K_list),
        conservation_laws=tuple(conservation_laws),
        iterations=iterations,
        initial_monomials=P,
        distilled_dim=d,
        elapsed_ms=dt,
    )


def simulate_rational(F: Sequence[QPoly], x0: Sequence[Fraction], steps: int) -> List[Fraction]:
    x = list(x0)
    for _ in range(steps):
        x = [qpoly_eval(fi, x) for fi in F]
    return x


def qpoly_partial(p: QPoly, var_idx: int) -> QPoly:
    """Exact symbolic partial derivative d(p)/d(x_{var_idx}) over Q."""
    out: QPoly = {}
    for mon, coeff in p.items():
        e = mon[var_idx]
        if e == 0:
            continue
        new_mon = mon[:var_idx] + (e - 1,) + mon[var_idx + 1:]
        nv = out.get(new_mon, Fraction(0)) + coeff * Fraction(e)
        if nv == 0:
            out.pop(new_mon, None)
        else:
            out[new_mon] = nv
    return out


def qpoly_lie_derivative(p: QPoly, vector_field: Sequence[QPoly]) -> QPoly:
    """Exact symbolic Lie derivative L_f(p) = sum_i (dp/dx_i) * f_i(x) over Q."""
    acc: QPoly = {}
    for i, fi in enumerate(vector_field):
        if not fi:
            continue
        dp = qpoly_partial(p, i)
        if not dp:
            continue
        acc = qpoly_add(acc, qpoly_mul(dp, fi))
    return acc


@dataclass
class ODEInvariantResult:
    n_vars: int
    basis_polys: Tuple[QPoly, ...]
    L: List[List[Fraction]]  # exact continuous-time Koopman generator: d/dt g(x) = L * g(x)
    first_integrals: Tuple[QPoly, ...]  # exact conservation laws L_f(E) = 0
    iterations: int
    initial_monomials: int
    distilled_dim: int
    elapsed_ms: float


def distill_ode_invariants(
    n_vars: int,
    vector_field: Sequence[QPoly],
    max_degree: int = 2,
    include_constant: bool = True,
) -> ODEInvariantResult:
    """Exact Q backward fixed-point Lie-derivative distillation for continuous-time polynomial ODEs
    dx/dt = f(x). Contracts S_{k+1} = { g in S_k : L_f(g) in S_k } via exact Q-RREF to discover:
      1. The provably maximal degree-<=D finite-dimensional Carleman-Koopman linear subspace S_inf
         with exact generator matrix L (d/dt g = L g), and
      2. All exact degree-<=D first integrals (conservation laws) satisfying L_f(E) = 0 identically.
    """
    t0 = time.perf_counter()

    monomials: List[Monomial] = []
    if include_constant:
        monomials.append((0,) * n_vars)
    for deg in range(1, max_degree + 1):
        for comb in combinations_with_replacement(range(n_vars), deg):
            exps = [0] * n_vars
            for idx in comb:
                exps[idx] += 1
            monomials.append(tuple(exps))
    P = len(monomials)
    mon_to_idx = {m: i for i, m in enumerate(monomials)}

    # Compute exact symbolic Lie derivatives L_f(m_j) ONCE
    lie_imgs: List[QPoly] = []
    extra_mon_to_idx: Dict[Monomial, int] = {}
    for mon in monomials:
        lp = qpoly_lie_derivative({mon: Fraction(1)}, vector_field)
        lie_imgs.append(lp)
        for m in lp.keys():
            if m not in mon_to_idx and m not in extra_mon_to_idx:
                extra_mon_to_idx[m] = len(extra_mon_to_idx)

    n_extra = len(extra_mon_to_idx)
    # Sparse column representations for P_head and P_tail: list of [(row_idx, coeff)]
    P_head_sp: List[List[Tuple[int, Fraction]]] = [[] for _ in range(P)]
    P_tail_sp: List[List[Tuple[int, Fraction]]] = [[] for _ in range(P)]
    P_head = [[Fraction(0)] * P for _ in range(P)]
    for j, lp in enumerate(lie_imgs):
        for m, coeff in lp.items():
            if m in mon_to_idx:
                mi = mon_to_idx[m]
                P_head[j][mi] = coeff
                P_head_sp[j].append((mi, coeff))
            else:
                P_tail_sp[j].append((extra_mon_to_idx[m], coeff))

    B_cols: List[List[Fraction]] = [[Fraction(1 if i == j else 0) for i in range(P)] for j in range(P)]
    iterations = 0
    while len(B_cols) > 0:
        iterations += 1
        r = len(B_cols)
        N_rows = q_rref_nullspace(B_cols, P) if r < P else []
        N_rows_sp = [[(pi, v) for pi, v in enumerate(nr) if v != 0] for nr in N_rows]

        # Sparse computation of img_head[j] (dict pi -> val) and tail_rows (dict ei -> dict j -> val)
        img_head_sp: List[Dict[int, Fraction]] = []
        tail_rows: Dict[int, Dict[int, Fraction]] = {}
        for j, bcol in enumerate(B_cols):
            hd: Dict[int, Fraction] = {}
            for idx, coeff in enumerate(bcol):
                if coeff == 0:
                    continue
                for pi, pv in P_head_sp[idx]:
                    nv = hd.get(pi, Fraction(0)) + coeff * pv
                    if nv == 0: hd.pop(pi, None)
                    else: hd[pi] = nv
                for ei, ev in P_tail_sp[idx]:
                    tr = tail_rows.setdefault(ei, {})
                    nv = tr.get(j, Fraction(0)) + coeff * ev
                    if nv == 0: tr.pop(j, None)
                    else: tr[j] = nv
            img_head_sp.append(hd)

        constraint_rows: List[List[Fraction]] = []
        for tr in tail_rows.values():
            if tr:
                row = [Fraction(0)] * r
                for j, v in tr.items():
                    row[j] = v
                constraint_rows.append(row)
        for nr_sp in N_rows_sp:
            row = [Fraction(0)] * r
            any_nz = False
            for j, hd in enumerate(img_head_sp):
                if not hd:
                    continue
                s = Fraction(0)
                if len(nr_sp) <= len(hd):
                    for pi, nv in nr_sp:
                        hv = hd.get(pi)
                        if hv is not None:
                            s += nv * hv
                else:
                    # fallback dict lookup
                    nr_d = dict(nr_sp)
                    for pi, hv in hd.items():
                        nv = nr_d.get(pi)
                        if nv is not None:
                            s += nv * hv
                if s != 0:
                    row[j] = s
                    any_nz = True
            if any_nz:
                constraint_rows.append(row)

        ker = q_rref_nullspace(constraint_rows, r)
        if len(ker) == r:
            break
        B_cols_sp = [[(pi, v) for pi, v in enumerate(bc) if v != 0] for bc in B_cols]
        next_B: List[List[Fraction]] = []
        for cvec in ker:
            new_col = [Fraction(0)] * P
            for j, cj in enumerate(cvec):
                if cj == 0:
                    continue
                for pi, bv in B_cols_sp[j]:
                    new_col[pi] += cj * bv
            next_B.append(new_col)
        B_cols = next_B

    d = len(B_cols)
    basis_polys: List[QPoly] = []
    for bcol in B_cols:
        poly: QPoly = {}
        for idx, coeff in enumerate(bcol):
            if coeff != 0:
                poly[monomials[idx]] = coeff
        basis_polys.append(poly)

    L_mat = [[Fraction(0)] * d for _ in range(d)]
    for i, bcol in enumerate(B_cols):
        ih = [Fraction(0)] * P
        for idx, coeff in enumerate(bcol):
            if coeff == 0:
                continue
            for p_i in range(P):
                if P_head[idx][p_i] != 0:
                    ih[p_i] += coeff * P_head[idx][p_i]
        L_mat[i] = q_solve_coords(B_cols, ih)

    # First integrals: L_f(sum_i c_i g_i) = 0  <=>  L_mat^T c = 0
    ker_rows = [[L_mat[i][j] for i in range(d)] for j in range(d)]
    int_ker = q_rref_nullspace(ker_rows, d) if d > 0 else []
    zero_mon = (0,) * n_vars
    first_integrals: List[QPoly] = []
    for cvec in int_ker:
        poly: QPoly = {}
        for i, ci in enumerate(cvec):
            if ci == 0:
                continue
            for m, coeff in basis_polys[i].items():
                nv = poly.get(m, Fraction(0)) + ci * coeff
                if nv == 0:
                    poly.pop(m, None)
                else:
                    poly[m] = nv
        non_const = {m: c for m, c in poly.items() if m != zero_mon}
        if not non_const:
            continue
        first_integrals.append(poly)

    dt = (time.perf_counter() - t0) * 1000.0
    return ODEInvariantResult(
        n_vars=n_vars,
        basis_polys=tuple(basis_polys),
        L=L_mat,
        first_integrals=tuple(first_integrals),
        iterations=iterations,
        initial_monomials=P,
        distilled_dim=d,
        elapsed_ms=dt,
    )


@dataclass
class MultiODEControlResult:
    n_vars: int
    field_names: Tuple[str, ...]
    basis_polys: Tuple[QPoly, ...]
    L: Tuple[List[List[Fraction]], ...]  # per-field exact bilinear generators d/dt g = (sum u_a L_a) g
    shared_invariants: Tuple[QPoly, ...]  # exact control-invariant laws L_{f_a}(E) = 0 for ALL a
    iterations: int
    initial_monomials: int
    distilled_dim: int
    elapsed_ms: float


def distill_multi_ode_control(
    n_vars: int,
    vector_fields: Mapping[str, Sequence[QPoly]],
    max_degree: int = 2,
    include_constant: bool = True,
) -> MultiODEControlResult:
    """Simultaneous exact Q Lie-derivative distillation across multiple competing polynomial
    vector fields {f_a}: contracts S_{k+1} = intersection_a { g in S_k : L_{f_a}(g) in S_k }
    to extract exact bilinear Carleman-Koopman controllable subspaces and shared invariants
    (reachability obstructions)."""
    t0 = time.perf_counter()
    field_names = tuple(vector_fields.keys())

    monomials: List[Monomial] = []
    if include_constant:
        monomials.append((0,) * n_vars)
    for deg in range(1, max_degree + 1):
        for comb in combinations_with_replacement(range(n_vars), deg):
            exps = [0] * n_vars
            for idx in comb:
                exps[idx] += 1
            monomials.append(tuple(exps))
    P = len(monomials)
    mon_to_idx = {m: i for i, m in enumerate(monomials)}

    lie_imgs: List[List[QPoly]] = []
    extra_mon_to_idx: Dict[Monomial, int] = {}
    for name in field_names:
        vf = vector_fields[name]
        f_imgs: List[QPoly] = []
        for mon in monomials:
            lp = qpoly_lie_derivative({mon: Fraction(1)}, vf)
            f_imgs.append(lp)
            for m in lp.keys():
                if m not in mon_to_idx and m not in extra_mon_to_idx:
                    extra_mon_to_idx[m] = len(extra_mon_to_idx)
        lie_imgs.append(f_imgs)

    n_extra = len(extra_mon_to_idx)
    P_head: List[List[List[Fraction]]] = []
    P_tail: List[List[List[Fraction]]] = []
    for f_imgs in lie_imgs:
        hc = [[Fraction(0)] * P for _ in range(P)]
        tc = [[Fraction(0)] * n_extra for _ in range(P)]
        for j, lp in enumerate(f_imgs):
            for m, coeff in lp.items():
                if m in mon_to_idx:
                    hc[j][mon_to_idx[m]] = coeff
                else:
                    tc[j][extra_mon_to_idx[m]] = coeff
        P_head.append(hc)
        P_tail.append(tc)

    B_cols: List[List[Fraction]] = [[Fraction(1 if i == j else 0) for i in range(P)] for j in range(P)]
    iterations = 0
    while len(B_cols) > 0:
        iterations += 1
        r = len(B_cols)
        N_rows = q_rref_nullspace(B_cols, P)
        constraint_rows: List[List[Fraction]] = []

        for a_idx in range(len(field_names)):
            hc = P_head[a_idx]
            tc = P_tail[a_idx]
            img_head = [[Fraction(0)] * P for _ in range(r)]
            img_tail = [[Fraction(0)] * n_extra for _ in range(r)]
            for j, bcol in enumerate(B_cols):
                for idx, coeff in enumerate(bcol):
                    if coeff == 0:
                        continue
                    for p_i in range(P):
                        if hc[idx][p_i] != 0:
                            img_head[j][p_i] += coeff * hc[idx][p_i]
                    for e_i in range(n_extra):
                        if tc[idx][e_i] != 0:
                            img_tail[j][e_i] += coeff * tc[idx][e_i]
            for e_i in range(n_extra):
                row = [img_tail[j][e_i] for j in range(r)]
                if any(v != 0 for v in row):
                    constraint_rows.append(row)
            for nrow in N_rows:
                row = [sum(nrow[p_i] * img_head[j][p_i] for p_i in range(P)) for j in range(r)]
                if any(v != 0 for v in row):
                    constraint_rows.append(row)

        ker = q_rref_nullspace(constraint_rows, r)
        if len(ker) == r:
            break
        next_B: List[List[Fraction]] = []
        for cvec in ker:
            new_col = [Fraction(0)] * P
            for j, cj in enumerate(cvec):
                if cj == 0:
                    continue
                for p_i in range(P):
                    new_col[p_i] += cj * B_cols[j][p_i]
            next_B.append(new_col)
        B_cols = next_B

    d = len(B_cols)
    basis_polys: List[QPoly] = []
    for bcol in B_cols:
        poly: QPoly = {}
        for idx, coeff in enumerate(bcol):
            if coeff != 0:
                poly[monomials[idx]] = coeff
        basis_polys.append(poly)

    L_list: List[List[List[Fraction]]] = []
    inv_rows: List[List[Fraction]] = []
    for a_idx in range(len(field_names)):
        hc = P_head[a_idx]
        La = [[Fraction(0)] * d for _ in range(d)]
        for i, bcol in enumerate(B_cols):
            ih = [Fraction(0)] * P
            for idx, coeff in enumerate(bcol):
                if coeff == 0:
                    continue
                for p_i in range(P):
                    if hc[idx][p_i] != 0:
                        ih[p_i] += coeff * hc[idx][p_i]
            La[i] = q_solve_coords(B_cols, ih)
        L_list.append(La)
        for j in range(d):
            row = [La[i][j] for i in range(d)]
            if any(v != 0 for v in row):
                inv_rows.append(row)

    inv_ker = q_rref_nullspace(inv_rows, d) if d > 0 else []
    zero_mon = (0,) * n_vars
    shared_invariants: List[QPoly] = []
    for cvec in inv_ker:
        poly: QPoly = {}
        for i, ci in enumerate(cvec):
            if ci == 0:
                continue
            for m, coeff in basis_polys[i].items():
                nv = poly.get(m, Fraction(0)) + ci * coeff
                if nv == 0:
                    poly.pop(m, None)
                else:
                    poly[m] = nv
        non_const = {m: c for m, c in poly.items() if m != zero_mon}
        if not non_const:
            continue
        shared_invariants.append(poly)

    dt = (time.perf_counter() - t0) * 1000.0
    return MultiODEControlResult(
        n_vars=n_vars,
        field_names=field_names,
        basis_polys=tuple(basis_polys),
        L=tuple(L_list),
        shared_invariants=tuple(shared_invariants),
        iterations=iterations,
        initial_monomials=P,
        distilled_dim=d,
        elapsed_ms=dt,
    )


@dataclass
class DarbouxIntegralResult:
    darboux_factors: Tuple[Tuple[QPoly, QPoly], ...]  # (g(x), cofactor lambda(x)) with L_f(g) = lambda*g
    polynomial_integrals: Tuple[QPoly, ...]
    transcendental_integrals: Tuple[Dict[str, object], ...]  # {"h_poly": h, "log_terms": [(alpha, g), ...]}
    elapsed_ms: float


def discover_darboux_integrals(
    n_vars: int,
    vector_field: Sequence[QPoly],
    max_poly_degree: int = 2,
) -> DarbouxIntegralResult:
    """Discover exact degree-1 Darboux polynomials L_f(g) = lambda(x)*g (for coordinate/linear factors)
    and synthesize exact transcendental (h(x) + sum alpha_j ln|g_j(x)|) and rational first integrals
    solving sum_j alpha_j lambda_j(x) + L_f(h) = 0 over exact Q."""
    t0 = time.perf_counter()
    ode_res = distill_ode_invariants(n_vars, vector_field, max_degree=max_poly_degree)

    # 1. Check every coordinate variable x_i for exact divisibility of f_i by x_i (g = x_i => L_f(x_i) = f_i = lambda_i * x_i)
    factors: List[Tuple[QPoly, QPoly]] = []
    for i in range(n_vars):
        fi = vector_field[i]
        if not fi:
            continue
        if all(mon[i] >= 1 for mon in fi.keys()):
            lam: QPoly = {}
            for mon, coeff in fi.items():
                new_m = mon[:i] + (mon[i] - 1,) + mon[i + 1:]
                lam[new_m] = coeff
            g_poly: QPoly = {tuple(1 if k == i else 0 for k in range(n_vars)): Fraction(1)}
            factors.append((g_poly, lam))

    # 1B. Exact degree-2 binomial Darboux factor discovery: g = 1 + c * x_i * x_j
    # (captures Ablowitz-Ladik 1 + q_i*r_i and bilinear Darboux surfaces in O(n^2)!)
    zero_mon = (0,) * n_vars
    coord_factor_indices = {
        next(idx for idx, e in enumerate(next(iter(g.keys()))) if e == 1)
        for g, _ in factors
        if len(g) == 1 and sum(next(iter(g.keys()))) == 1
    }
    for i in range(n_vars):
        for j in range(i, n_vars):
            pair_mon = tuple((2 if i == j and k == i else (1 if k in (i, j) else 0)) for k in range(n_vars))
            q = qpoly_lie_derivative({pair_mon: Fraction(1)}, vector_field)
            if not q:
                continue
            # Group terms of q by base monomial after stripping powers of pair_mon
            groups: Dict[Monomial, Dict[int, Fraction]] = {}
            for m, coeff in q.items():
                if i == j:
                    k_pow = m[i] // 2
                    base = m[:i] + (m[i] - 2 * k_pow,) + m[i + 1:]
                else:
                    k_pow = min(m[i], m[j])
                    base = tuple(m[t] - (k_pow if t in (i, j) else 0) for t in range(n_vars))
                groups.setdefault(base, {})[k_pow] = coeff
            # Determine unique candidate c from any group with degree >= 1 in t = x_i*x_j
            c_cand: Fraction | None = None
            for poly_t in groups.values():
                if 0 in poly_t and 1 in poly_t and len(poly_t) == 2:
                    c_cand = poly_t[1] / poly_t[0]
                    break
            if c_cand is None or c_cand == 0:
                continue
            # Verify exact divisibility of every group by (1 + c_cand * t) and extract quotient lambda(x)
            lam_poly: QPoly = {}
            divisible = True
            for base, poly_t in groups.items():
                max_k = max(poly_t.keys())
                rem_k = [poly_t.get(k, Fraction(0)) for k in range(max_k + 1)]
                # Polynomial division of rem_k by (1 + c_cand * t) from low to high
                quot_k: List[Fraction] = []
                for k in range(max_k):
                    qk = rem_k[k]
                    quot_k.append(qk)
                    rem_k[k] = Fraction(0)
                    rem_k[k + 1] -= qk * c_cand
                if rem_k[max_k] != 0:
                    divisible = False
                    break
                for k, qk in enumerate(quot_k):
                    if qk != 0:
                        if i == j:
                            m_out = base[:i] + (base[i] + 2 * k,) + base[i + 1:]
                        else:
                            m_out = tuple(base[t] + (k if t in (i, j) else 0) for t in range(n_vars))
                        lam_poly[m_out] = lam_poly.get(m_out, Fraction(0)) + c_cand * qk
            if divisible and lam_poly:
                g_poly = {zero_mon: Fraction(1), pair_mon: c_cand}
                factors.append((g_poly, lam_poly))

    # 2. Harvest exact constant-cofactor eigenfunctions L_f(g) = c * g from distilled generator L^T
    # (skipping single-monomial products of already-discovered coordinate Darboux factors to avoid trivial log identities!)
    d = ode_res.distilled_dim
    for i in range(d):
        row = ode_res.L[i]
        nz = [j for j, v in enumerate(row) if v != 0]
        if len(nz) == 1 and nz[0] == i:
            c_val = row[i]
            g_poly = ode_res.basis_polys[i]
            if not any(m != zero_mon for m in g_poly.keys()):
                continue
            # Multiplicative deduplication: skip monomial products of existing coordinate factors
            if len(g_poly) == 1:
                only_m = next(iter(g_poly.keys()))
                supp = {idx for idx, e in enumerate(only_m) if e > 0}
                if supp and supp.issubset(coord_factor_indices):
                    continue
            lam = {zero_mon: c_val} if c_val != 0 else {}
            factors.append((g_poly, lam))

    # 3. Synthesize transcendental / rational first integrals: sum_j alpha_j * lambda_j(x) + L_f(h) = 0
    # where h is any linear combination of non-constant degree-1 monomials x_0..x_{n-1}.
    transcendental: List[Dict[str, object]] = []
    if factors:
        h_mons = [tuple(1 if k == i else 0 for k in range(n_vars)) for i in range(n_vars)]
        h_lies = [qpoly_lie_derivative({m: Fraction(1)}, vector_field) for m in h_mons]
        all_terms = [lam for _, lam in factors] + h_lies
        mon_index: Dict[Monomial, int] = {}
        for poly in all_terms:
            for m in poly.keys():
                if m not in mon_index:
                    mon_index[m] = len(mon_index)
        ncols = len(all_terms)
        nrows = len(mon_index)
        M_rows = [[Fraction(0)] * ncols for _ in range(nrows)]
        for col_i, poly in enumerate(all_terms):
            for m, c in poly.items():
                M_rows[mon_index[m]][col_i] = c
        ker = q_rref_nullspace(M_rows, ncols)
        nf = len(factors)
        for cvec in ker:
            log_terms = [(cvec[j], factors[j][0]) for j in range(nf) if cvec[j] != 0 and len(factors[j][1]) > 0]
            h_poly: QPoly = {}
            for i in range(n_vars):
                if cvec[nf + i] != 0:
                    h_poly[h_mons[i]] = cvec[nf + i]
            if log_terms:
                transcendental.append({"h_poly": h_poly, "log_terms": log_terms})

    return DarbouxIntegralResult(
        darboux_factors=tuple(factors),
        polynomial_integrals=ode_res.first_integrals,
        transcendental_integrals=tuple(transcendental),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
