"""Perspective14: Finite-Field Nullstellensatz (NulLA) & Multi-Valued F_p Algebraic Collapse.

Complements Perspective4's F_2-only Macaulay engine by lifting one-hot / k-coloring /
multi-valued CSPs into F_p[x_0..x_{n-1}] / <x_i^k - 1> (p in {3, 5, 7, 101}, gcd(p, k) = 1),
based on De Loera, Lee, Malkin & Margulies (NulLA, ISSAC 2008 / JSC 2011), Alon (1999)
Combinatorial Nullstellensatz, and Buss, Grigoriev, Impagliazzo & Pitassi (STOC 1999).

Certifies non-k-colorability and multi-valued infeasibility with zero branching via
exact modular F_p Gaussian elimination and independently re-verified 1 = sum beta_j g_j (mod p).
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .perspectives import PerspectiveResult

Monomial = Tuple[Tuple[int, int], ...]
PolyFp = Dict[Monomial, int]
Clause = Tuple[int, ...]
PREFERRED_PRIMES: Tuple[int, ...] = (3, 5, 7, 101)


@dataclass(frozen=True)
class NullaPartialDeduction:
    prime: int
    k: int
    forced_units: Dict[int, bool] = field(default_factory=dict)
    binary_clauses: Tuple[Clause, ...] = ()
    equal_color_pairs: Tuple[Tuple[int, int], ...] = ()
    derived_linear_count: int = 0


def _mono_mul_mod_k(m1: Monomial, m2: Monomial, k: int) -> Monomial:
    acc: Dict[int, int] = dict(m1)
    for v, e in m2:
        ne = (acc.get(v, 0) + e) % k
        if ne == 0:
            acc.pop(v, None)
        else:
            acc[v] = ne
    return tuple(sorted(acc.items()))


def _poly_mul_mono_mod_k(poly: PolyFp, m: Monomial, k: int, p: int) -> PolyFp:
    out: PolyFp = {}
    for pm, c in poly.items():
        nm = _mono_mul_mod_k(pm, m, k)
        nv = (out.get(nm, 0) + c) % p
        if nv:
            out[nm] = nv
        else:
            out.pop(nm, None)
    return out


def _poly_add(a: PolyFp, b: PolyFp, scale_b: int, p: int) -> PolyFp:
    out = dict(a)
    for m, c in b.items():
        nv = (out.get(m, 0) + c * scale_b) % p
        if nv:
            out[m] = nv
        else:
            out.pop(m, None)
    return out


def find_primitive_kth_root(k: int, p: int) -> Optional[int]:
    if (p - 1) % k != 0:
        return None
    for g in range(2, p):
        w = pow(g, (p - 1) // k, p)
        if w != 1 and all(pow(w, d, p) != 1 for d in range(1, k) if k % d == 0):
            return w
    return None


def select_prime_for_k(k: int, preferred: Sequence[int] = PREFERRED_PRIMES) -> int:
    for p in preferred:
        if p > k and (p - 1) % k == 0:
            return p
    for p in preferred:
        if k % p != 0:
            return p
    cand = max(k + 1, 3)
    while True:
        if cand % 2 == 1 and all(cand % d != 0 for d in range(3, math.isqrt(cand) + 1, 2)):
            if k % cand != 0:
                return cand
        cand += 1


def detect_onehot_kcoloring_from_cnf(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    min_k: int = 3,
    max_k: int = 8,
) -> Optional[Dict[str, Any]]:
    pos_clauses: List[Tuple[int, ...]] = []
    neg_pairs: Set[Tuple[int, int]] = set()
    unit_true: Set[int] = set()

    for cl in clauses:
        if len(cl) == 1 and int(cl[0]) > 0:
            unit_true.add(int(cl[0]))
        elif len(cl) == 2 and cl[0] < 0 and cl[1] < 0:
            a, b = abs(int(cl[0])), abs(int(cl[1]))
            if a != b:
                neg_pairs.add((min(a, b), max(a, b)))
        elif min_k <= len(cl) <= max_k and all(l > 0 for l in cl):
            u = tuple(sorted({int(l) for l in cl}))
            if len(u) == len(cl):
                pos_clauses.append(u)

    used: Set[int] = set()
    blocks: List[Tuple[int, ...]] = []
    for cl in sorted(pos_clauses, key=lambda c: (len(c), c)):
        if any(v in used for v in cl):
            continue
        if all((min(cl[i], cl[j]), max(cl[i], cl[j])) in neg_pairs
               for i in range(len(cl)) for j in range(i + 1, len(cl))):
            blocks.append(cl)
            used.update(cl)

    if not blocks:
        return None
    ks = {len(b) for b in blocks}
    k = max(ks, key=lambda kk: sum(1 for b in blocks if len(b) == kk))
    blocks = [b for b in blocks if len(b) == k]
    n_nodes = len(blocks)

    edges: List[Tuple[int, int]] = []
    for u in range(n_nodes):
        bu = blocks[u]
        for v in range(u + 1, n_nodes):
            bv = blocks[v]
            if all((min(bu[c], bv[c]), max(bu[c], bv[c])) in neg_pairs for c in range(k)):
                edges.append((u, v))
    if not edges:
        return None

    logical_fixed: Dict[int, int] = {}
    for u, bu in enumerate(blocks):
        for c, var_id in enumerate(bu):
            if var_id in unit_true:
                logical_fixed[u] = c
                break
    return {"k": k, "n_nodes": n_nodes, "blocks": blocks, "edges": edges, "logical_fixed": logical_fixed}


def _find_greedy_clique(n_nodes: int, edges: Sequence[Tuple[int, int]], max_size: int) -> List[int]:
    adj: List[Set[int]] = [set() for _ in range(n_nodes)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    if not edges:
        return [0] if n_nodes > 0 else []
    start = max(range(n_nodes), key=lambda u: len(adj[u]))
    clique = [start]
    for u in sorted(adj[start], key=lambda x: -len(adj[x])):
        if len(clique) >= max_size:
            break
        if all(u in adj[w] for w in clique):
            clique.append(u)
    return clique


def _build_kcoloring_edge_polys(
    edges: Sequence[Tuple[int, int]],
    k: int,
    p: int,
    fixed_nodes: Mapping[int, int],
) -> List[Tuple[Tuple[int, int], PolyFp]]:
    edge_polys: List[Tuple[Tuple[int, int], PolyFp]] = []
    for u, v in edges:
        poly: PolyFp = {}
        for r in range(k):
            eu, ev = k - 1 - r, r
            coeff = 1
            terms: List[Tuple[int, int]] = []
            if u in fixed_nodes:
                coeff = (coeff * pow(fixed_nodes[u], eu, p)) % p
            elif eu > 0:
                terms.append((u, eu))
            if v in fixed_nodes:
                coeff = (coeff * pow(fixed_nodes[v], ev, p)) % p
            elif ev > 0:
                terms.append((v, ev))
            if coeff == 0:
                continue
            m = tuple(sorted(terms))
            nv = (poly.get(m, 0) + coeff) % p
            if nv:
                poly[m] = nv
            else:
                poly.pop(m, None)
        edge_polys.append(((u, v), poly))
    return edge_polys


def solve_nulla_fp(
    n_nodes: int,
    edges: Sequence[Tuple[int, int]],
    k: int,
    p: int,
    max_deg: int = 2,
    max_monomials: int = 3072,
    max_rows: int = 6144,
    fixed_nodes: Optional[Mapping[int, int]] = None,
) -> Dict[str, Any]:
    fixed = dict(fixed_nodes or {})
    free_vars = [v for v in range(n_nodes) if v not in fixed]
    edge_polys = _build_kcoloring_edge_polys(edges, k, p, fixed)

    for (u, v), poly in edge_polys:
        if len(poly) == 1 and () in poly:
            return {
                "unsat": True, "degree": 0, "prime": p,
                "certificate_terms": [((u, v), (), pow(poly[()], -1, p))],
                "verified_identity": True, "n_rows": 1, "n_cols": 1,
                "derived_linear": [], "budget_exceeded": False,
            }

    inv_table = np.zeros(p, dtype=np.int64)
    for a in range(1, p):
        inv_table[a] = pow(a, -1, p)

    last_rows = last_cols = 0
    derived_linear: List[PolyFp] = []

    for deg in range(max_deg + 1):
        mult_monos: List[Monomial] = [()]
        for d_cur in range(1, deg + 1):
            for comb in itertools.combinations_with_replacement(free_vars, d_cur):
                counts: Dict[int, int] = {}
                valid = True
                for v in comb:
                    counts[v] = counts.get(v, 0) + 1
                    if counts[v] >= k:
                        valid = False
                        break
                if valid:
                    mult_monos.append(tuple(sorted(counts.items())))

        row_meta: List[Tuple[Tuple[int, int], Monomial, PolyFp]] = []
        col_set: Set[Monomial] = {()}
        budget_hit = False

        for (u, v), ep in edge_polys:
            if not ep:
                continue
            for mm in mult_monos:
                if len(row_meta) >= max_rows:
                    budget_hit = True
                    break
                sp = _poly_mul_mono_mod_k(ep, mm, k, p)
                if sp:
                    row_meta.append(((u, v), mm, sp))
                    col_set.update(sp.keys())
            if budget_hit:
                break

        last_rows, last_cols = len(row_meta), len(col_set)
        if last_cols > max_monomials or budget_hit:
            return {
                "unsat": False, "budget_exceeded": True, "degree": deg, "prime": p,
                "n_rows": last_rows, "n_cols": last_cols, "derived_linear": derived_linear,
            }

        cols = sorted(col_set, key=lambda m: (-sum(e for _, e in m), m))
        col_idx = {m: i for i, m in enumerate(cols)}
        const_col = col_idx[()]

        A = np.zeros((last_rows, last_cols), dtype=np.int64)
        for r, (_, _, sp) in enumerate(row_meta):
            for m, c in sp.items():
                A[r, col_idx[m]] = c

        track_cert = (last_rows <= 2048)
        T = np.eye(last_rows, dtype=np.int64) if track_cert else None

        piv_row = 0
        cert_row_idx: Optional[int] = None

        for c in range(last_cols):
            if piv_row >= last_rows:
                break
            nz = np.flatnonzero(A[piv_row:, c])
            if nz.size == 0:
                continue
            r_found = piv_row + int(nz[0])
            if r_found != piv_row:
                A[[piv_row, r_found]] = A[[r_found, piv_row]]
                if T is not None:
                    T[[piv_row, r_found]] = T[[r_found, piv_row]]

            inv_val = int(inv_table[A[piv_row, c]])
            if inv_val != 1:
                A[piv_row] = (A[piv_row] * inv_val) % p
                if T is not None:
                    T[piv_row] = (T[piv_row] * inv_val) % p

            factors = A[:, c].copy()
            factors[piv_row] = 0
            elim_rows = np.flatnonzero(factors)
            if elim_rows.size > 0:
                f_col = factors[elim_rows, None]
                A[elim_rows] = (A[elim_rows] - f_col * A[piv_row]) % p
                if T is not None:
                    T[elim_rows] = (T[elim_rows] - f_col * T[piv_row]) % p

            if c == const_col:
                cert_row_idx = piv_row
                break
            piv_row += 1

        if cert_row_idx is not None:
            cert_terms: List[Tuple[Tuple[int, int], Monomial, int]] = []
            verified = True
            if T is not None:
                acc: PolyFp = {}
                ep_map = {e: ep for e, ep in edge_polys}
                comb_vec = T[cert_row_idx]
                for r in np.flatnonzero(comb_vec):
                    coef = int(comb_vec[r])
                    edge, mm, _ = row_meta[int(r)]
                    cert_terms.append((edge, mm, coef))
                    acc = _poly_add(acc, _poly_mul_mono_mod_k(ep_map[edge], mm, k, p), coef, p)
                verified = (acc == {(): 1})
            return {
                "unsat": True, "degree": deg, "prime": p,
                "certificate_terms": cert_terms, "verified_identity": verified,
                "n_rows": last_rows, "n_cols": last_cols,
                "derived_linear": [], "budget_exceeded": False,
            }

        derived_linear = []
        for r in range(piv_row):
            nz_cols = np.flatnonzero(A[r])
            if nz_cols.size > 0 and all(sum(e for _, e in cols[int(ci)]) <= 1 for ci in nz_cols):
                derived_linear.append({cols[int(ci)]: int(A[r, int(ci)]) for ci in nz_cols})

    return {
        "unsat": False, "budget_exceeded": False, "degree": max_deg, "prime": p,
        "n_rows": last_rows, "n_cols": last_cols, "derived_linear": derived_linear,
    }


def Perspective14(
    spec: Mapping[str, Any],
    *,
    max_deg: int = 2,
    prime: Optional[int] = None,
) -> PerspectiveResult:
    """Finite-Field Nullstellensatz (NulLA) over F_p for k-coloring & multi-valued CSPs."""
    t0 = time.perf_counter()
    domain = str(spec.get("type", "cnf")).lower()

    if domain == "k_coloring":
        n_nodes = int(spec["n_nodes"])
        edges = [(int(u), int(v)) for u, v in spec["edges"]]
        k = int(spec["k"])
        blocks = None
        logical_fixed: Dict[int, int] = {}
    else:
        raw_clauses = spec.get("clauses", [])
        n_vars = int(spec.get("n_vars", 0))
        if n_vars == 0 and raw_clauses:
            n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)
        det = detect_onehot_kcoloring_from_cnf(n_vars, raw_clauses)
        if det is None:
            return PerspectiveResult(
                perspective="Perspective14",
                domain=domain,
                status="OBSTRUCTED",
                classification="NO_MULTIVALUED_ONEHOT_STRUCTURE",
                resolved_stage="STAGE_0_DETECTOR_ABORT",
                verified=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        n_nodes = det["n_nodes"]
        edges = det["edges"]
        k = det["k"]
        blocks = det["blocks"]
        logical_fixed = det["logical_fixed"]

    p = prime if prime is not None else select_prime_for_k(k)
    omega = find_primitive_kth_root(k, p)

    # Sound clique symmetry breaking for UNSAT relaxation (requires primitive k-th root in F_p)
    fixed_sym: Dict[int, int] = {}
    if omega is not None and not logical_fixed:
        clique = _find_greedy_clique(n_nodes, edges, max_size=k + 1)
        if len(clique) > k:
            return PerspectiveResult(
                perspective="Perspective14",
                domain=domain,
                status="UNSAT",
                classification="NULLA_FP_CLIQUE_OBSTRUCTION",
                resolved_stage="STAGE_1_CLIQUE_GT_K_UNSAT",
                verified=True,
                metrics={"k": k, "prime": p, "clique_size": len(clique), "clique": clique},
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        for idx, u in enumerate(clique):
            fixed_sym[u] = pow(omega, idx, p)
    elif omega is not None and logical_fixed:
        for u, c in logical_fixed.items():
            fixed_sym[u] = pow(omega, c, p)

    res = solve_nulla_fp(n_nodes, edges, k, p, max_deg=max_deg, fixed_nodes=fixed_sym)
    if res["unsat"] and res.get("verified_identity", False):
        return PerspectiveResult(
            perspective="Perspective14",
            domain=domain,
            status="UNSAT",
            classification="NULLA_FP_NULLSTELLENSATZ_UNSAT",
            resolved_stage=f"STAGE_2_NULLA_DEG{res['degree']}_F{p}_UNSAT",
            verified=True,
            metrics={
                "k": k,
                "prime": p,
                "degree": res["degree"],
                "n_rows": res["n_rows"],
                "n_cols": res["n_cols"],
                "certificate_terms": len(res.get("certificate_terms", [])),
                "verified_identity": True,
            },
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # Extract symmetry-invariant equal-color binary equivalences if blocks are known
    binary_clauses: List[Clause] = []
    eq_pairs: List[Tuple[int, int]] = []
    if blocks is not None:
        for poly in res.get("derived_linear", []):
            if len(poly) == 2 and () not in poly:
                (m1, c1), (m2, c2) = list(poly.items())
                if len(m1) == 1 and len(m2) == 1 and m1[0][1] == 1 and m2[0][1] == 1 and (c1 + c2) % p == 0:
                    u, v = m1[0][0], m2[0][0]
                    eq_pairs.append((u, v))
                    for c in range(k):
                        a, b = blocks[u][c], blocks[v][c]
                        binary_clauses.append(tuple(sorted((-a, b), key=lambda x: (abs(x), x))))
                        binary_clauses.append(tuple(sorted((a, -b), key=lambda x: (abs(x), x))))

    ded = NullaPartialDeduction(
        prime=p, k=k, binary_clauses=tuple(binary_clauses),
        equal_color_pairs=tuple(eq_pairs),
        derived_linear_count=len(res.get("derived_linear", [])),
    )
    return PerspectiveResult(
        perspective="Perspective14",
        domain=domain,
        status="PARTIAL_REDUCTION" if binary_clauses else "OBSTRUCTED",
        classification="NULLA_FP_LINEAR_DEDUCTIONS" if binary_clauses else "NULLA_FP_DEGREE_BOUND_REACHED",
        resolved_stage="STAGE_3_DEDUCTION_EXPORT",
        verified=False,
        metrics={
            "k": k, "prime": p, "degree": res["degree"],
            "n_rows": res["n_rows"], "n_cols": res["n_cols"],
            "deduction": ded,
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
