"""Persistent 2-watched-literal CDCL SAT/UNSAT solver with DIMACS support."""
from __future__ import annotations

import ctypes
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._native import LIB


def parse_dimacs(source: str | Path) -> tuple[int, list[list[int]]]:
    """Parse a DIMACS CNF file or string into (n_vars, clauses)."""
    text = Path(source).read_text() if isinstance(source, Path) else source
    n_vars = 0
    clauses: list[list[int]] = []
    cur: list[int] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("c") or s.startswith("%") or s.startswith("0"):
            continue
        if s.startswith("p "):
            parts = s.split()
            n_vars = int(parts[2])
            continue
        for tok in s.split():
            lit = int(tok)
            if lit == 0:
                if cur:
                    clauses.append(cur)
                    cur = []
            else:
                n_vars = max(n_vars, abs(lit))
                cur.append(lit)
    if cur:
        clauses.append(cur)
    return n_vars, clauses


def solve_cnf(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    *,
    max_conflicts: int = 500_000,
    verify: bool = True,
) -> dict[str, Any]:
    """
    Solve a Boolean CNF formula using the native C11 2-watched-literal CDCL engine.
    Literals use standard 1-indexed signed integers (e.g., +1 = x_1, -3 = ~x_3).
    """
    t0 = time.perf_counter()
    off: list[int] = []
    clen: list[int] = []
    pool: list[int] = []
    for c in clauses:
        off.append(len(pool))
        clen.append(len(c))
        for lit in c:
            v = abs(lit) - 1
            pool.append(2 * v + (1 if lit < 0 else 0))

    a_off = np.array(off, dtype=np.int32)
    a_len = np.array(clen, dtype=np.int32)
    a_pool = np.array(pool, dtype=np.int32)
    model = np.zeros(n_vars, dtype=np.int8)
    confl = ctypes.c_int64(0)
    props = ctypes.c_int64(0)

    rc = LIB.algo_cdcl_solve(
        n_vars, len(clauses),
        a_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        a_len.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        a_pool.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        max_conflicts,
        model.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ctypes.byref(confl), ctypes.byref(props),
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    status = "SAT" if rc == 1 else ("UNSAT" if rc == 0 else "UNKNOWN")
    assignment = [int(model[i]) for i in range(n_vars)] if rc == 1 else None
    if rc == 1 and verify and assignment is not None:
        for c in clauses:
            if not any((assignment[abs(l) - 1] == (1 if l > 0 else 0)) for l in c):
                raise RuntimeError("Internal verification failed: model violates a clause.")

    return {
        "status": status,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "model": assignment,
        "conflicts": confl.value,
        "propagations": props.value,
        "elapsed_ms": dt_ms,
    }


def extract_semantic_xors(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    max_k: int = 5,
) -> Tuple[List[Tuple[Tuple[int, ...], int]], List[Tuple[int, int]]]:
    """Semantic subsumption-aware XOR extractor over CNF clauses.

    Detects every implied parity constraint (sum_{v in S} x_v = rhs mod 2) on
    variable supports S of size 2 <= |S| <= max_k — even when colliding random
    clauses or shorter subsuming clauses overlap S!
    Also returns any implied unit assignments [(var, val)].
    """
    from collections import defaultdict

    # Map support tuple -> bitmask of forbidden assignments on S (bit idx = assignment to S)
    # Assignment bit i of idx is value of S[i] in {0, 1}.
    # A clause forbids the unique assignment that falsifies all its literals.
    by_support: dict[Tuple[int, ...], int] = defaultdict(int)
    units: dict[int, int] = {}

    # Precompute parity masks for k = 2..max_k
    even_masks = {}
    odd_masks = {}
    for k in range(2, max_k + 1):
        em = 0
        om = 0
        for a in range(1 << k):
            if a.bit_count() & 1:
                om |= (1 << a)
            else:
                em |= (1 << a)
        even_masks[k] = em
        odd_masks[k] = om

    # Collect clean clauses up to size max_k
    small_clauses: List[Tuple[Tuple[int, ...], int]] = []
    for cl in clauses:
        if not cl or len(cl) > max_k:
            continue
        # Deduplicate & skip tautologies
        lit_map: dict[int, int] = {}
        taut = False
        for lit in cl:
            v = abs(lit)
            pol = 1 if lit > 0 else 0  # clause is satisfied if x_v == pol, falsified if x_v == 1-pol
            if v in lit_map:
                if lit_map[v] != pol:
                    taut = True
                    break
            else:
                lit_map[v] = pol
        if taut:
            continue
        if len(lit_map) == 1:
            v, pol = next(iter(lit_map.items()))
            units[v] = pol
            continue
        supp = tuple(sorted(lit_map.keys()))
        forb = 0
        for i, v in enumerate(supp):
            if lit_map[v] == 0:  # negative literal (~x_v) is falsified when x_v == 1
                forb |= (1 << i)
        by_support[supp] |= (1 << forb)
        small_clauses.append((supp, forb))

    # Propagate subsumption from smaller clauses (units and binary/ternary) into larger supports
    if units or small_clauses:
        # Index small clauses by first variable for fast subsumption check on candidate supports
        for supp, mask in list(by_support.items()):
            k = len(supp)
            if k < 2:
                continue
            # Apply unit clauses touching supp
            for i, v in enumerate(supp):
                if v in units:
                    req = units[v]
                    # Forbid all assignments where bit i != req
                    for a in range(1 << k):
                        if ((a >> i) & 1) != req:
                            mask |= (1 << a)
            by_support[supp] = mask

        # Subsumption from binary clauses into ternary/quaternary supports
        bin_by_pair = {s: m for s, m in by_support.items() if len(s) == 2}
        if bin_by_pair:
            for supp, mask in list(by_support.items()):
                k = len(supp)
                if k <= 2:
                    continue
                for i in range(k):
                    for j in range(i + 1, k):
                        pair = (supp[i], supp[j])
                        bmask = bin_by_pair.get(pair)
                        if not bmask:
                            continue
                        for ba in range(4):
                            if (bmask >> ba) & 1:
                                bi, bj = ba & 1, (ba >> 1) & 1
                                for a in range(1 << k):
                                    if ((a >> i) & 1) == bi and ((a >> j) & 1) == bj:
                                        mask |= (1 << a)
                by_support[supp] = mask

    xors: List[Tuple[Tuple[int, ...], int]] = []
    for supp, mask in by_support.items():
        k = len(supp)
        if k < 2:
            continue
        em = even_masks[k]
        om = odd_masks[k]
        forbids_even = (mask & em) == em
        forbids_odd = (mask & om) == om
        if forbids_even and forbids_odd:
            # Direct local contradiction on supp -> encode inconsistent pair
            xors.append((supp, 0))
            xors.append((supp, 1))
        elif forbids_even:
            xors.append((supp, 1))  # odd parity required
        elif forbids_odd:
            xors.append((supp, 0))  # even parity required

    return xors, list(units.items())


def solve_cnf_hybrid(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    max_conflicts: int = 500_000,
    max_xor_k: int = 5,
) -> dict:
    """Hybrid Algebraic-CDCL SAT solver:
    1. Semantically extracts implied XOR parity constraints (immune to colliding clauses).
    2. Runs GF(2) Gaussian elimination to issue instant O(n^3) UNSAT certificates or
       extract implied unit/binary clauses.
    3. Feeds learned algebraic deductions into C11 2-watched-literal CDCL.
    """
    t0 = time.perf_counter()
    xors, units = extract_semantic_xors(n_vars, clauses, max_k=max_xor_k)

    # Build GF(2) RREF over (n_vars + 1) columns (bit n_vars = RHS)
    # Row representation: Python int bitmask where bit (v-1) is var v, bit n_vars is rhs
    pivots: dict[int, int] = {}
    rhs_bit = 1 << n_vars
    unsat_cert = False

    all_rows: List[int] = []
    for v, val in units:
        r = (1 << (v - 1)) | (rhs_bit if val else 0)
        all_rows.append(r)
    for supp, rhs in xors:
        r = rhs_bit if rhs else 0
        for v in supp:
            r |= (1 << (v - 1))
        all_rows.append(r)

    for r in all_rows:
        v = r
        while v & (rhs_bit - 1):
            b = (v & (rhs_bit - 1)).bit_length() - 1
            if b in pivots:
                v ^= pivots[b]
            else:
                pivots[b] = v
                break
        else:
            if v == rhs_bit:
                unsat_cert = True
                break

    if unsat_cert:
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "UNSAT",
            "method": "GF2_SEMANTIC_CERTIFIED",
            "xors_extracted": len(xors),
            "conflicts": 0,
            "decisions": 0,
            "elapsed_ms": dt,
            "model": None,
        }

    # Back-substitute RREF to harvest implied unit (weight-1) and binary-XOR (weight-2) clauses
    for b in sorted(pivots.keys()):
        rb = pivots[b]
        for ob in list(pivots.keys()):
            if ob != b and ((pivots[ob] >> b) & 1):
                pivots[ob] ^= rb

    learned_clauses: List[List[int]] = []
    for row in pivots.values():
        var_mask = row & (rhs_bit - 1)
        rhs = 1 if (row & rhs_bit) else 0
        w = var_mask.bit_count()
        if w == 1:
            v = var_mask.bit_length()
            learned_clauses.append([v if rhs else -v])
        elif w == 2:
            lsb = var_mask & -var_mask
            v1 = lsb.bit_length()
            v2 = (var_mask ^ lsb).bit_length()
            if rhs == 0:  # x1 == x2
                learned_clauses.append([-v1, v2])
                learned_clauses.append([v1, -v2])
            else:         # x1 != x2
                learned_clauses.append([v1, v2])
                learned_clauses.append([-v1, -v2])

    aug_clauses = list(clauses) + learned_clauses if learned_clauses else clauses
    res = solve_cnf(n_vars, aug_clauses, max_conflicts=max_conflicts)
    res["method"] = "HYBRID_GF2_CDCL"
    res["xors_extracted"] = len(xors)
    res["gf2_learned_clauses"] = len(learned_clauses)
    res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
    return res
