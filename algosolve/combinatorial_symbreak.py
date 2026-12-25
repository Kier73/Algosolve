"""Provably sound group-orbit symmetry-breaking CNF encoders for combinatorial frontiers.

Mathematical Guarantees (formally mirrored in VLMath.Core.Stage29FrontierSoundness):
1. **Ramsey R(s, t) on K_n — Iterated Vertex-Stabilizer Chain Stab(0, ..., k-1) x Z_2:**
   Any graph coloring avoiding red K_s and blue K_t remains clique-free under any vertex
   permutation pi in S_n (and under Red <-> Blue swap when s == t). By induction on k:
   - Step 0: Permute {1..n-1} so row 0 is sorted descending (x_{0,1} >= ... >= x_{0,n-1}).
     If s == t and n = 2m is even, Z_2 color-swap ensures deg_R(0) >= m, hence x_{0,m} = True.
   - Step k >= 1: Fixing {0..k}, every equivalence class of {k+1..n-1} with equal prefix
     (x_{0,j}, ..., x_{k-1,j}) is a contiguous interval; permuting within each class sorts
     row k descending while leaving rows 0..k-1 invariant.
   Hence raw CNF is satisfiable <=> symmetry-broken CNF is satisfiable.

2. **Schur S(k) on {1..n} — S_k First-Occurrence Color Relabeling:**
   Relabeling colors by order of first appearance in 1..n is a bijection sigma in S_k,
   preserving monochromatic sum-free triples a + b = c:
   - c(1) = 0; for c >= 1 and x <= c, x cannot receive color c;
   - for c >= 1 and x > c, v(x, c) => OR_{y=c..x-1} v(y, c-1).
   Hence raw CNF is satisfiable <=> symmetry-broken CNF is satisfiable.
"""
from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import Any

from .sat import solve_cnf


def verify_cnf_model(clauses: Sequence[Sequence[int]], model: Sequence[int]) -> bool:
    """Independently verify a 0/1 variable assignment list against raw CNF clauses."""
    n_vars = len(model)
    for cl in clauses:
        ok = False
        for lit in cl:
            idx = abs(lit)
            if idx < 1 or idx > n_vars:
                return False
            var_val = model[idx - 1]
            if (lit > 0 and var_val == 1) or (lit < 0 and var_val == 0):
                ok = True
                break
        if not ok:
            return False
    return True


MAX_STAB_LEVELS = 12


def encode_ramsey_cnf(
    n_verts: int,
    s_red: int,
    t_blue: int,
    *,
    stab_levels: int = 3,
    color_swap: bool = True,
) -> tuple[int, list[list[int]], dict[str, Any]]:
    """Build exact CNF for Ramsey R(s_red, t_blue) on K_{n_verts} with sound orbit SBP."""
    if any(type(v) is not int for v in (n_verts, s_red, t_blue, stab_levels)):
        raise ValueError("n_verts, s_red, t_blue, and stab_levels must be integers")
    if n_verts < 2 or s_red < 2 or t_blue < 2:
        raise ValueError("n_verts, s_red, and t_blue must be >= 2")
    if stab_levels < 0 or stab_levels > MAX_STAB_LEVELS:
        raise ValueError(f"stab_levels must be in [0, {MAX_STAB_LEVELS}]")

    edge_var: dict[tuple[int, int], int] = {}
    vid = 1
    for i in range(n_verts):
        for j in range(i + 1, n_verts):
            edge_var[(i, j)] = vid
            vid += 1
    n_vars = vid - 1

    raw_clauses: list[list[int]] = []
    for comb in combinations(range(n_verts), s_red):
        raw_clauses.append([
            -edge_var[(comb[a], comb[b])]
            for a in range(s_red)
            for b in range(a + 1, s_red)
        ])
    for comb in combinations(range(n_verts), t_blue):
        raw_clauses.append([
            edge_var[(comb[a], comb[b])]
            for a in range(t_blue)
            for b in range(a + 1, t_blue)
        ])

    sbp_clauses: list[list[int]] = []
    if stab_levels >= 1 and n_verts >= 3:
        for j in range(1, n_verts - 1):
            sbp_clauses.append([-edge_var[(0, j + 1)], edge_var[(0, j)]])
        # Z_2 majority-color pivot when s_red == t_blue:
        # deg_R(0) + deg_B(0) = n_verts - 1 => max(deg_R(0), deg_B(0)) >= ceil((n_verts - 1)/2) = n_verts // 2
        # holds for ALL n_verts >= 3 (both even and odd), hence WLOG x_{0, n_verts // 2} = True.
        if color_swap and s_red == t_blue:
            sbp_clauses.append([edge_var[(0, n_verts // 2)]])
        for k in range(1, min(stab_levels, n_verts - 2)):
            for j in range(k + 1, n_verts - 1):
                for bits in range(1 << k):
                    prefix: list[int] = []
                    for r in range(k):
                        b = (bits >> r) & 1
                        prefix.append(-edge_var[(r, j)] if b else edge_var[(r, j)])
                        prefix.append(-edge_var[(r, j + 1)] if b else edge_var[(r, j + 1)])
                    sbp_clauses.append(prefix + [-edge_var[(k, j + 1)], edge_var[(k, j)]])

    meta = {
        "problem": "ramsey",
        "n_verts": n_verts,
        "s_red": s_red,
        "t_blue": t_blue,
        "n_vars": n_vars,
        "raw_clause_count": len(raw_clauses),
        "sbp_clause_count": len(sbp_clauses),
        "stab_levels": stab_levels,
        "color_swap_applied": bool(stab_levels >= 1 and n_verts >= 3 and color_swap and s_red == t_blue),
    }
    return n_vars, raw_clauses + sbp_clauses, meta


def encode_schur_cnf(
    n: int,
    k_colors: int,
    *,
    sym_break: bool = True,
) -> tuple[int, list[list[int]], dict[str, Any]]:
    """Build exact CNF for Schur coloring of {1..n} with k_colors and S_k first-occurrence SBP."""
    if type(n) is not int or type(k_colors) is not int or n < 1 or k_colors < 1:
        raise ValueError("n and k_colors must be integers >= 1")

    def var(x: int, c: int) -> int:
        return (x - 1) * k_colors + c + 1

    raw_clauses: list[list[int]] = []
    for x in range(1, n + 1):
        raw_clauses.append([var(x, c) for c in range(k_colors)])
        for c1 in range(k_colors):
            for c2 in range(c1 + 1, k_colors):
                raw_clauses.append([-var(x, c1), -var(x, c2)])
    for a in range(1, n + 1):
        for b in range(a, n + 1):
            s = a + b
            if s > n:
                break
            for c in range(k_colors):
                if a == b:
                    raw_clauses.append([-var(a, c), -var(s, c)])
                else:
                    raw_clauses.append([-var(a, c), -var(b, c), -var(s, c)])

    sbp_clauses: list[list[int]] = []
    if sym_break:
        sbp_clauses.append([var(1, 0)])
        for c in range(1, k_colors):
            for x in range(1, min(c + 1, n + 1)):
                sbp_clauses.append([-var(x, c)])
            for x in range(c + 1, n + 1):
                sbp_clauses.append([-var(x, c)] + [var(y, c - 1) for y in range(c, x)])

    meta = {
        "problem": "schur",
        "n": n,
        "k_colors": k_colors,
        "n_vars": n * k_colors,
        "raw_clause_count": len(raw_clauses),
        "sbp_clause_count": len(sbp_clauses),
        "sym_break": sym_break,
    }
    return n * k_colors, raw_clauses + sbp_clauses, meta


def solve_ramsey(
    n_verts: int,
    s_red: int,
    t_blue: int,
    *,
    stab_levels: int = 3,
    color_swap: bool = True,
    max_conflicts: int = 500_000,
) -> dict[str, Any]:
    """Solve R(s_red, t_blue) on K_{n_verts} with sound SBP and independent raw-clause check."""
    n_vars, clauses, meta = encode_ramsey_cnf(
        n_verts, s_red, t_blue, stab_levels=stab_levels, color_swap=color_swap,
    )
    res = solve_cnf(n_vars, clauses, max_conflicts=max_conflicts, verify=True)
    raw_verified = False
    if res["status"] == "SAT" and res["model"] is not None:
        raw_clauses = clauses[: meta["raw_clause_count"]]
        raw_verified = verify_cnf_model(raw_clauses, res["model"])
        if not raw_verified:
            raise RuntimeError("Ramsey SAT witness failed independent raw-clause verification")
    return {**meta, **res, "raw_verified": raw_verified}


def solve_schur(
    n: int,
    k_colors: int,
    *,
    sym_break: bool = True,
    max_conflicts: int = 500_000,
) -> dict[str, Any]:
    """Solve Schur(n, k_colors) with S_k color-order SBP and independent raw-clause check."""
    n_vars, clauses, meta = encode_schur_cnf(n, k_colors, sym_break=sym_break)
    res = solve_cnf(n_vars, clauses, max_conflicts=max_conflicts, verify=True)
    raw_verified = False
    if res["status"] == "SAT" and res["model"] is not None:
        raw_clauses = clauses[: meta["raw_clause_count"]]
        raw_verified = verify_cnf_model(raw_clauses, res["model"])
        if not raw_verified:
            raise RuntimeError("Schur SAT witness failed independent raw-clause verification")
    return {**meta, **res, "raw_verified": raw_verified}


def encode_vdw_cnf(
    n: int,
    k1: int,
    k2: int,
    *,
    sym_break: bool = True,
) -> tuple[int, list[list[int]], dict[str, Any]]:
    """Build exact CNF for 2-color Van der Waerden W(2; k1, k2) on {1..n} with sound Z_2/Z_2xZ_2 SBP.

    Group action on 2-colorings c : {1..n} -> {0, 1}:
    - Reversal rho(c)(i) = c(n + 1 - i) preserves every arithmetic progression of every length.
    - Color flip tau(c)(i) = 1 - c(i) preserves monochromatic APs whenever k1 == k2.
    Sound orbit representative constraints:
    - When k1 == k2: fix c(1) = 1 (breaks tau on every orbit), and when c(1) == c(n) == 1
      enforce c(2) >= c(n - 1) (breaks rho inside the fixed-endpoint stabilizer!).
    - When k1 != k2: enforce c(1) >= c(n), and when c(1) == c(n) enforce c(2) >= c(n - 1)
      (lexicographic rho-orbit leader).
    """
    if any(type(v) is not int for v in (n, k1, k2)) or n < 1 or k1 < 2 or k2 < 2:
        raise ValueError("n >= 1 and k1, k2 >= 2 must be integers")

    raw_clauses: list[list[int]] = []
    # Forbid monochromatic color-1 (True) AP of length k1
    for a in range(1, n + 1):
        max_d = (n - a) // (k1 - 1)
        for d in range(1, max_d + 1):
            raw_clauses.append([-(a + j * d) for j in range(k1)])
    # Forbid monochromatic color-0 (False) AP of length k2
    for a in range(1, n + 1):
        max_d = (n - a) // (k2 - 1)
        for d in range(1, max_d + 1):
            raw_clauses.append([a + j * d for j in range(k2)])

    sbp_clauses: list[list[int]] = []
    if sym_break and n >= 1:
        if k1 == k2:
            sbp_clauses.append([1])
            if n >= 4:
                # If c(1)=1 and c(n)=1, then c(2) >= c(n-1)
                sbp_clauses.append([-1, -n, -(n - 1), 2])
        elif n >= 2:
            # c(1) >= c(n)
            sbp_clauses.append([-n, 1])
            if n >= 4:
                # If c(1)==c(n)==1, c(2) >= c(n-1); if c(1)==c(n)==0, c(2) >= c(n-1)
                sbp_clauses.append([-1, -n, -(n - 1), 2])
                sbp_clauses.append([1, n, -(n - 1), 2])

    meta = {
        "problem": "van_der_waerden",
        "n": n,
        "k1": k1,
        "k2": k2,
        "n_vars": n,
        "raw_clause_count": len(raw_clauses),
        "sbp_clause_count": len(sbp_clauses),
        "sym_break": sym_break,
    }
    return n, raw_clauses + sbp_clauses, meta


def solve_vdw(
    n: int,
    k1: int,
    k2: int,
    *,
    sym_break: bool = True,
    max_conflicts: int = 500_000,
) -> dict[str, Any]:
    """Solve 2-color Van der Waerden W(2; k1, k2) on {1..n} with sound SBP & raw-clause check."""
    n_vars, clauses, meta = encode_vdw_cnf(n, k1, k2, sym_break=sym_break)
    res = solve_cnf(n_vars, clauses, max_conflicts=max_conflicts, verify=True)
    raw_verified = False
    if res["status"] == "SAT" and res["model"] is not None:
        raw_clauses = clauses[: meta["raw_clause_count"]]
        raw_verified = verify_cnf_model(raw_clauses, res["model"])
        if not raw_verified:
            raise RuntimeError("VdW SAT witness failed independent raw-clause verification")
    return {**meta, **res, "raw_verified": raw_verified}


__all__ = [
    "encode_ramsey_cnf",
    "encode_schur_cnf",
    "encode_vdw_cnf",
    "solve_ramsey",
    "solve_schur",
    "solve_vdw",
    "verify_cnf_model",
]
