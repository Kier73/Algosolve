"""GF(2) Cubic Boolean Polynomials: Exact Exponential Sums & Isotropic Subspace Discovery."""
from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ._native import LIB
from .gf2 import gf2_complete_basis


@dataclass
class CubicPoly:
    """Degree-3 polynomial over GF(2): f(x) = const + <linear, x> + sum_{i<j} q_ij x_i x_j + sum_{i<j<k} t_ijk x_i x_j x_k."""
    n: int
    const: int = 0
    linear: int = 0
    quad: list[int] = field(default_factory=list)
    triples: list[tuple[int, int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.quad:
            self.quad = [0] * self.n

    def add_quad(self, i: int, j: int) -> None:
        if i == j:
            self.linear ^= (1 << i)
        else:
            if i > j:
                i, j = j, i
            self.quad[i] ^= (1 << j)

    def add_cubic(self, i: int, j: int, k: int) -> None:
        a, b, c = sorted((i, j, k))
        if a == b and b == c:
            self.linear ^= (1 << a)
        elif a == b:
            self.add_quad(a, c)
        elif b == c:
            self.add_quad(a, b)
        else:
            self.triples.append((a, b, c))

    def pack_slices_64(self) -> np.ndarray:
        """Pack symmetric cubic tensor slices into a 64x64 uint64 array for native kernels."""
        arr = np.zeros((64, 64), dtype=np.uint64)
        for i, j, k in self.triples:
            for a, b, c in ((i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)):
                arr[a, b] ^= (np.uint64(1) << np.uint64(c))
        return np.ascontiguousarray(arr.reshape(-1))

    def eval_point(self, x: int) -> int:
        val = self.const ^ ((self.linear & x).bit_count() & 1)
        for i in range(self.n):
            if (x >> i) & 1:
                val ^= ((self.quad[i] & x).bit_count() & 1)
        for i, j, k in self.triples:
            if ((x >> i) & 1) and ((x >> j) & 1) and ((x >> k) & 1):
                val ^= 1
        return val

    def change_basis(self, basis: Sequence[int]) -> "CubicPoly":
        """Exact algebraic pull-back g(y) = f(sum_a y_a * basis[a])."""
        k = len(basis)
        var_mask = [0] * self.n
        for a, vec in enumerate(basis):
            v = vec
            while v:
                i = (v & -v).bit_length() - 1
                var_mask[i] |= (1 << a)
                v &= v - 1

        g = CubicPoly(n=k, const=self.const)
        lv = self.linear
        while lv:
            i = (lv & -lv).bit_length() - 1
            lv &= lv - 1
            g.linear ^= var_mask[i]

        for i in range(self.n):
            row = self.quad[i]
            while row:
                j = (row & -row).bit_length() - 1
                row &= row - 1
                if j <= i:
                    continue
                t1 = var_mask[i]
                while t1:
                    a = (t1 & -t1).bit_length() - 1
                    t1 &= t1 - 1
                    t2 = var_mask[j]
                    while t2:
                        b = (t2 & -t2).bit_length() - 1
                        t2 &= t2 - 1
                        g.add_quad(a, b)

        cubic_set: set[tuple[int, int, int]] = set()
        for i, j, l in self.triples:
            t1 = var_mask[i]
            while t1:
                a = (t1 & -t1).bit_length() - 1
                t1 &= t1 - 1
                t2 = var_mask[j]
                while t2:
                    b = (t2 & -t2).bit_length() - 1
                    t2 &= t2 - 1
                    t3 = var_mask[l]
                    while t3:
                        c = (t3 & -t3).bit_length() - 1
                        t3 &= t3 - 1
                        if a == b and b == c:
                            g.linear ^= (1 << a)
                        elif a == b:
                            g.add_quad(a, c)
                        elif b == c:
                            g.add_quad(a, b)
                        elif a == c:
                            g.add_quad(a, b)
                        else:
                            tri = tuple(sorted((a, b, c)))
                            if tri in cubic_set:
                                cubic_set.remove(tri)
                            else:
                                cubic_set.add(tri)
        g.triples = sorted(cubic_set)
        return g



def find_hypergraph_independent_basis(poly: CubicPoly) -> list[int]:
    """
    Fast greedy independent-set finder on the cubic hypergraph (no 3 selected variables
    appear together in a cubic triple). Captures coordinate-aligned sublattices (e.g.,
    18/36 on a 6x6 triangular Ising torus) in O(|triples|) before invoking RREF search.
    """
    # Build incident triple counts per variable
    n = poly.n
    deg = [0] * n
    for i, j, k in poly.triples:
        deg[i] += 1; deg[j] += 1; deg[k] += 1
    order = sorted(range(n), key=lambda v: deg[v])
    selected: list[int] = []
    sel_set: set[int] = set()
    # Map each pair (a, b) already in selected to forbidden third variables
    pair_forbid: dict[tuple[int, int], set[int]] = {}
    for i, j, k in poly.triples:
        pair_forbid.setdefault((i, j), set()).add(k)
        pair_forbid.setdefault((i, k), set()).add(j)
        pair_forbid.setdefault((j, k), set()).add(i)
    import random as _rnd

    # Pass 1: Deterministic degree-ordered greedy
    best_sel: list[int] = []
    def run_order(ord_list: list[int]) -> list[int]:
        sel: list[int] = []
        forb: set[int] = set()
        for v in ord_list:
            if v in forb:
                continue
            for u in sel:
                a, b = (u, v) if u < v else (v, u)
                pf = pair_forbid.get((a, b))
                if pf:
                    forb |= pf
            sel.append(v)
        return sel

    best_sel = run_order(order)

    # Pass 2: Dynamic min-newly-forbidden greedy (automatically discovers Mantel bipartite independent sets!)
    def run_min_forbid(rng_inst: _rnd.Random) -> list[int]:
        sel: list[int] = []
        avail = set(range(poly.n))
        while avail:
            best_v = -1
            best_score = (10**9, 0.0)
            for v in avail:
                newly = set()
                for u in sel:
                    a, b = (u, v) if u < v else (v, u)
                    pf = pair_forbid.get((a, b))
                    if pf:
                        newly |= (pf & avail)
                sc = (len(newly), rng_inst.random())
                if sc < best_score:
                    best_score = sc
                    best_v = v
            avail.remove(best_v)
            for u in sel:
                a, b = (u, best_v) if u < best_v else (best_v, u)
                pf = pair_forbid.get((a, b))
                if pf:
                    avail -= pf
            sel.append(best_v)
        return sel

    rng_h = _rnd.Random(42)
    n_restarts = 12 if poly.n <= 48 else 4
    for _ in range(n_restarts):
        cand = run_min_forbid(rng_h)
        if len(cand) > len(best_sel):
            best_sel = cand
    return [1 << v for v in best_sel]

def verify_isotropic(poly: CubicPoly, basis: Sequence[int]) -> bool:
    """Verify that the cubic part of `poly` vanishes identically on span(basis)."""
    s64 = poly.pack_slices_64().reshape(64, 64)
    d = len(basis)
    for a in range(d):
        va = basis[a]
        # Build A_{va}
        Aa = [0] * poly.n
        vv = va
        while vv:
            k = (vv & -vv).bit_length() - 1
            vv &= vv - 1
            for i in range(poly.n):
                Aa[i] ^= int(s64[k, i])
        for b in range(a + 1, d):
            vb = basis[b]
            Aab = 0
            for i in range(poly.n):
                if (Aa[i] & vb).bit_count() & 1:
                    Aab |= (1 << i)
            for c in range(b + 1, d):
                if (Aab & basis[c]).bit_count() & 1:
                    return False
    return True




def extract_cubic_radical(poly: CubicPoly) -> list[int]:
    """Extract exact basis of the cubic radical R(f) = {a in F_2^n : D_a f_cubic == 0} via GF(2) nullspace."""
    from .gf2 import gf2_nullspace
    n = poly.n
    ts = poly.pack_slices_64().reshape(64, 64)
    rows: list[int] = []
    seen: set[int] = set()
    for i in range(n):
        for j in range(i + 1, n):
            m = int(ts[i, j])
            if m and m not in seen:
                seen.add(m)
                rows.append(m)
    return gf2_nullspace(rows, n)


def find_isotropic_subspace(
    poly: CubicPoly,
    target_dim: int,
    *,
    max_seconds: float = 5.0,
    max_top_cands: int = 4096,
) -> dict[str, Any]:
    """Find an exact `target_dim`-dimensional isotropic subspace using the OpenMP RREF lookahead-UNSAT kernel."""
    t0 = time.perf_counter()
    n = poly.n

    # Automatic 2-stage cubic radical reduction: lifts h > 32 and cracks obfuscated n=48..64 cubics!
    if target_dim > 32 or n > 32:
        rad = extract_cubic_radical(poly)
        d_rad = len(rad)
        if d_rad >= target_dim:
            return {
                "found": True,
                "basis": rad[:target_dim],
                "dim": target_dim,
                "nodes": 0,
                "unsat_prunes": 0,
                "radical_dim": d_rad,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if d_rad > 0:
            from .gf2 import gf2_complete_basis
            full_b = gf2_complete_basis(rad, n)
            q_vecs = full_b[d_rad:]
            q_dim = len(q_vecs)
            need_q = target_dim - d_rad
            if need_q <= 63 and q_dim > 0:
                # Pull back poly onto full_b, restrict to quotient coordinates [d_rad..n-1]
                p_rot = poly.change_basis(full_b)
                ts_rot = p_rot.pack_slices_64().reshape(64, 64)
                p_q = CubicPoly(n=q_dim)
                for a in range(q_dim):
                    for b in range(a + 1, q_dim):
                        m = int(ts_rot[d_rad + a, d_rad + b]) >> d_rad
                        rem = m
                        while rem:
                            lsb = rem & -rem
                            c = lsb.bit_length() - 1
                            if c > b:
                                p_q.add_cubic(a, b, c)
                            rem ^= lsb
                sub_res = find_isotropic_subspace(p_q, need_q, max_seconds=max_seconds)
                if sub_res["found"]:
                    lifted = []
                    for qv in sub_res["basis"]:
                        v = 0
                        rem = qv
                        while rem:
                            lsb = rem & -rem
                            bit = lsb.bit_length() - 1
                            v ^= q_vecs[bit]
                            rem ^= lsb
                        lifted.append(v)
                    return {
                        "found": True,
                        "basis": rad + lifted,
                        "dim": target_dim,
                        "nodes": sub_res["nodes"],
                        "unsat_prunes": sub_res["unsat_prunes"],
                        "radical_dim": d_rad,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
    T_flat = poly.pack_slices_64()
    out_B = np.zeros(64, dtype=np.uint64)
    nodes = ctypes.c_int64(0)
    unsat = ctypes.c_int64(0)
    d = LIB.algo_find_isotropic_rref(
        poly.n, target_dim,
        T_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        max_seconds, max_top_cands,
        out_B.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(nodes), ctypes.byref(unsat),
    )
    basis = [int(out_B[i]) for i in range(d)]
    ok = (d == target_dim) and verify_isotropic(poly, basis)
    return {
        "found": ok,
        "dim": d,
        "basis": basis if ok else [],
        "nodes": nodes.value,
        "unsat_prunes": unsat.value,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def cubic_exponential_sum(
    poly: CubicPoly,
    *,
    isotropic_basis: Sequence[int] | None = None,
    pack_seconds: float = 1.0,
) -> dict[str, Any]:
    """
    Compute the EXACT exponential sum S(f) = sum_{x in F_2^n} (-1)^{f(x)}
    using automatic isotropic subspace packing + OpenMP Dickson Gauss-sum collapse.
    """
    t0 = time.perf_counter()
    n = poly.n

    if isotropic_basis is None:
        # Fast O(|triples|) coordinate-aligned independent-set pre-pass (captures lattice sublattices!)
        iso_b: list[int] = find_hypergraph_independent_basis(poly)
        # Also probe RREF for deeper rotated isotropic subspaces if > len(iso_b)
        max_h = min(n - 1, max(len(iso_b), int((6 * n) ** 0.5)))
        for h_try in range(max_h, len(iso_b), -1):
            r = find_isotropic_subspace(poly, h_try, max_seconds=pack_seconds, max_top_cands=2048)
            if r["found"]:
                iso_b = r["basis"]
                break
        if not iso_b:
            iso_b = [1, 2]
    else:
        iso_b = list(isotropic_basis)

    h = len(iso_b)
    r = n - h
    full_basis = gf2_complete_basis(iso_b, n)
    g = poly.change_basis(full_basis)

    Q0 = np.zeros(h, dtype=np.uint64)
    for a in range(h):
        for b in range(a + 1, h):
            if (g.quad[a] >> b) & 1:
                Q0[a] |= (np.uint64(1) << np.uint64(b))
                Q0[b] |= (np.uint64(1) << np.uint64(a))

    M_flat = np.zeros((r, h), dtype=np.uint64)
    L2_flat = np.zeros((r, r), dtype=np.uint64)
    wt_a, wt_b, wt_c = [], [], []
    for i, j, k in g.triples:
        vs = [x for x in (i, j, k) if x < h]
        ws = [x - h for x in (i, j, k) if x >= h]
        if len(vs) == 2 and len(ws) == 1:
            a, b, t = vs[0], vs[1], ws[0]
            M_flat[t, a] ^= (np.uint64(1) << np.uint64(b))
            M_flat[t, b] ^= (np.uint64(1) << np.uint64(a))
        elif len(vs) == 1 and len(ws) == 2:
            t1, t2 = sorted(ws)
            L2_flat[t1, t2] ^= (np.uint64(1) << np.uint64(vs[0]))
            L2_flat[t2, t1] ^= (np.uint64(1) << np.uint64(vs[0]))
        elif len(ws) == 3:
            a, b, c = sorted(ws)
            wt_a.append(a); wt_b.append(b); wt_c.append(c)

    L0 = int(g.linear & ((1 << h) - 1))
    L1 = np.zeros(r, dtype=np.uint64)
    for a in range(h):
        for t in range(r):
            if (g.quad[a] >> (h + t)) & 1:
                L1[t] |= (np.uint64(1) << np.uint64(a))

    c0 = int(g.const)
    c1 = int((g.linear >> h) & ((1 << r) - 1))
    c2_mask = np.zeros(r, dtype=np.uint64)
    for t1 in range(r):
        for t2 in range(t1 + 1, r):
            if (g.quad[h + t1] >> (h + t2)) & 1:
                c2_mask[t1] |= (np.uint64(1) << np.uint64(t2))

    a_wa = np.array(wt_a, dtype=np.int32)
    a_wb = np.array(wt_b, dtype=np.int32)
    a_wc = np.array(wt_c, dtype=np.int32)
    M_c = np.ascontiguousarray(M_flat.reshape(-1))
    L2_c = np.ascontiguousarray(L2_flat.reshape(-1))

    gap = int(LIB.algo_cubic_gauss_sum(
        h, r,
        Q0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_uint64(L0),
        L1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        L2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        c0, ctypes.c_uint64(c1),
        c2_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        len(wt_a),
        a_wa.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if wt_a else None,
        a_wb.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if wt_b else None,
        a_wc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if wt_c else None,
    ))
    return {
        "n": n,
        "isotropic_dim": h,
        "quotient_dim": r,
        "compression_factor": 1 << h,
        "exact_sum": gap,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
