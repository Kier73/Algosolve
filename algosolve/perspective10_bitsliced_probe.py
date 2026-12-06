"""Perspective10: 64-Lane uint64 Bit-Sliced Failed-Literal Probing, HBR & ELS.

Synthesizes E-CPU-main (dual-rail (pos, neg) bit-vector polarity invariant,
64-lane lockstep SIMT execution) and VL-64-main (Kleene K3 / congruence quotient)
with Heule & van Maaren (2008), Bacchus & Winter (2003), and Heule, Jarvisalo &
Biere (2010/2011) bit-parallel failed-literal probing, SWAR double-lookahead
backbone detection, Hyper-Binary Resolution (HBR), and Tarjan SCC Equivalent-
Literal Substitution (ELS). All extracted deductions are 100% sound Tier-1 facts.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .perspectives import PerspectiveResult, _verify_cnf_model

Clause = Tuple[int, ...]
MASK_EVEN = np.uint64(0x5555555555555555)
ALL_ONES = np.uint64(0xFFFFFFFFFFFFFFFF)


def _dimacs_to_lit(d: int) -> int:
    return (abs(d) - 1) * 2 + (1 if d < 0 else 0)


def _lit_to_dimacs(lit: int) -> int:
    v = (lit >> 1) + 1
    return -v if (lit & 1) else v


@dataclass
class Perspective10Deduction:
    forced_units: Dict[int, bool] = field(default_factory=dict)
    hyper_binary_clauses: List[Clause] = field(default_factory=list)
    equivalences: Dict[int, int] = field(default_factory=dict)  # dimacs var -> canon dimacs lit
    reduced_clauses: List[Clause] = field(default_factory=list)
    probes_executed: int = 0
    sweeps_used: int = 0


def _bcp_scalar(clauses: Sequence[Sequence[int]]) -> Tuple[Optional[List[Clause]], Dict[int, bool]]:
    units: Dict[int, bool] = {}
    seen: Set[Clause] = set()
    cur: List[Clause] = []
    for cl in clauses:
        s = set(int(l) for l in cl)
        if any(-l in s for l in s):
            continue
        if not s:
            return None, units
        nc = tuple(sorted(s, key=lambda x: (abs(x), x)))
        if nc not in seen:
            seen.add(nc)
            cur.append(nc)

    changed = True
    while changed:
        changed = False
        for cl in cur:
            if len(cl) == 1:
                lit = cl[0]
                v, val = abs(lit), lit > 0
                if v in units:
                    if units[v] != val:
                        return None, units
                else:
                    units[v] = val
                    changed = True
        if not changed:
            break
        nxt_seen: Set[Clause] = set()
        nxt: List[Clause] = []
        for cl in cur:
            sat = False
            rem: List[int] = []
            for lit in cl:
                v, pos = abs(lit), lit > 0
                if v in units:
                    if units[v] == pos:
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return None, units
            nc = tuple(rem)
            if nc not in nxt_seen:
                nxt_seen.add(nc)
                nxt.append(nc)
        cur = nxt
    return cur, units


def _pack_clauses_for_64lane(
    clauses: Sequence[Clause],
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]:
    c2_list: List[List[int]] = []
    c3_list: List[List[int]] = []
    ck_map: Dict[int, List[List[int]]] = {}
    for cl in clauses:
        k = len(cl)
        lits = [_dimacs_to_lit(l) for l in cl]
        if k == 2:
            c2_list.append(lits)
        elif k == 3:
            c3_list.append(lits)
        elif k >= 4:
            ck_map.setdefault(k, []).append(lits)
    c2 = np.asarray(c2_list, dtype=np.int32) if c2_list else np.empty((0, 2), dtype=np.int32)
    c3 = np.asarray(c3_list, dtype=np.int32) if c3_list else np.empty((0, 3), dtype=np.int32)
    ck = {k: np.asarray(v, dtype=np.int32) for k, v in ck_map.items()}
    return c2, c3, ck


def bcp_64_lanes(
    n_vars: int,
    c2: np.ndarray,
    c3: np.ndarray,
    ck_buckets: Mapping[int, np.ndarray],
    assumptions: Sequence[int],
    root_unit_lits: Set[int],
    max_sweeps: int = 48,
) -> Tuple[np.ndarray, np.uint64, np.uint64, int]:
    """Lockstep 64-lane uint64 bit-sliced unit propagation to fixpoint."""
    b = len(assumptions)
    assert 1 <= b <= 64
    lane_mask = ALL_ONES if b == 64 else np.uint64((1 << b) - 1)
    L = np.zeros(2 * n_vars, dtype=np.uint64)

    for u in root_unit_lits:
        L[u] |= lane_mask
    for lane, lit in enumerate(assumptions):
        L[lit] |= np.uint64(1) << np.uint64(lane)

    conflict = np.bitwise_or.reduce(L[0::2] & L[1::2]) & lane_mask
    alive = lane_mask & ~conflict
    sweeps = 0

    for sweeps in range(1, max_sweeps + 1):
        if alive == np.uint64(0):
            break
        prev = L.copy()

        if c2.size:
            u, w = c2[:, 0], c2[:, 1]
            np.bitwise_or.at(L, w, L[u ^ 1] & alive)
            np.bitwise_or.at(L, u, L[w ^ 1] & alive)

        if c3.size:
            a, b_l, c = c3[:, 0], c3[:, 1], c3[:, 2]
            fa, fb, fc = L[a ^ 1], L[b_l ^ 1], L[c ^ 1]
            unsat = alive & ~(L[a] | L[b_l] | L[c])
            np.bitwise_or.at(L, a, unsat & fb & fc)
            np.bitwise_or.at(L, b_l, unsat & fa & fc)
            np.bitwise_or.at(L, c, unsat & fa & fb)
            conflict |= np.bitwise_or.reduce(alive & fa & fb & fc)

        for k, Ck in ck_buckets.items():
            if not Ck.size:
                continue
            lt = L[Ck]
            lf = L[Ck ^ 1]
            sat = np.bitwise_or.reduce(lt, axis=1)
            unsat = alive & ~sat

            prefix = np.empty_like(lf)
            suffix = np.empty_like(lf)
            prefix[:, 0] = ALL_ONES
            for j in range(1, k):
                prefix[:, j] = prefix[:, j - 1] & lf[:, j - 1]
            suffix[:, k - 1] = ALL_ONES
            for j in range(k - 2, -1, -1):
                suffix[:, j] = suffix[:, j + 1] & lf[:, j + 1]

            all_false = prefix[:, k - 1] & lf[:, k - 1]
            conflict |= np.bitwise_or.reduce(alive & all_false)
            force = unsat[:, None] & prefix & suffix
            np.bitwise_or.at(L, Ck, force)

        conflict |= np.bitwise_or.reduce(L[0::2] & L[1::2]) & lane_mask
        alive = lane_mask & ~conflict
        if np.array_equal(L, prev):
            break

    return L, alive, conflict, sweeps



def bcp_64_lanes_native(
    n_vars: int,
    clauses: Sequence[Clause],
    assumptions: Sequence[int],
    root_unit_lits: Set[int],
    max_sweeps: int = 48,
) -> Optional[Tuple[np.ndarray, np.uint64, np.uint64, int]]:
    """Native C11 64-lane uint64 bit-sliced BCP fast path."""
    try:
        import ctypes as _ct
        from ._native import LIB as _LIB
        m = len(clauses)
        offsets = np.empty(m + 1, dtype=np.int32)
        offsets[0] = 0
        flat: List[int] = []
        for ci, cl in enumerate(clauses):
            for l in cl:
                flat.append(_dimacs_to_lit(l))
            offsets[ci + 1] = len(flat)
        lits_arr = np.asarray(flat, dtype=np.int32) if flat else np.zeros(1, dtype=np.int32)
        assump_arr = np.asarray(assumptions, dtype=np.int32)
        roots_list = sorted(root_unit_lits)
        roots_arr = np.asarray(roots_list, dtype=np.int32) if roots_list else np.zeros(1, dtype=np.int32)
        L_out = np.zeros(2 * n_vars, dtype=np.uint64)
        alive_c = _ct.c_uint64(0)
        conf_c = _ct.c_uint64(0)
        sw = _LIB.algo_bcp_64_lanes(
            n_vars, m,
            offsets.ctypes.data_as(_ct.POINTER(_ct.c_int)),
            lits_arr.ctypes.data_as(_ct.POINTER(_ct.c_int)),
            len(assumptions),
            assump_arr.ctypes.data_as(_ct.POINTER(_ct.c_int)),
            len(roots_list),
            roots_arr.ctypes.data_as(_ct.POINTER(_ct.c_int)),
            max_sweeps,
            L_out.ctypes.data_as(_ct.POINTER(_ct.c_uint64)),
            _ct.byref(alive_c),
            _ct.byref(conf_c),
        )
        return L_out, np.uint64(alive_c.value), np.uint64(conf_c.value), int(sw)
    except Exception:
        return None


def _tarjan_scc_els(n_vars: int, binary_clauses: Sequence[Clause]) -> Tuple[bool, Dict[int, int]]:
    """Iterative Tarjan SCC on BIG(F); returns (is_sat, {dimacs_var: canon_dimacs_lit})."""
    n_lits = 2 * n_vars
    adj: List[List[int]] = [[] for _ in range(n_lits)]
    for cl in binary_clauses:
        if len(cl) != 2:
            continue
        u = _dimacs_to_lit(cl[0])
        w = _dimacs_to_lit(cl[1])
        adj[u ^ 1].append(w)
        adj[w ^ 1].append(u)

    index = [-1] * n_lits
    low = [0] * n_lits
    on_stack = [False] * n_lits
    tarjan_stack: List[int] = []
    scc_id = [-1] * n_lits
    sccs: List[List[int]] = []
    timer = 0

    for start in range(n_lits):
        if index[start] != -1 or not adj[start]:
            continue
        call_stack = [(start, 0)]
        index[start] = low[start] = timer
        timer += 1
        tarjan_stack.append(start)
        on_stack[start] = True

        while call_stack:
            u, ei = call_stack[-1]
            nbrs = adj[u]
            if ei < len(nbrs):
                call_stack[-1] = (u, ei + 1)
                w = nbrs[ei]
                if index[w] == -1:
                    index[w] = low[w] = timer
                    timer += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if index[w] < low[u]:
                        low[u] = index[w]
            else:
                call_stack.pop()
                if call_stack:
                    p = call_stack[-1][0]
                    if low[u] < low[p]:
                        low[p] = low[u]
                if low[u] == index[u]:
                    comp: List[int] = []
                    cid = len(sccs)
                    while True:
                        x = tarjan_stack.pop()
                        on_stack[x] = False
                        scc_id[x] = cid
                        comp.append(x)
                        if x == u:
                            break
                    sccs.append(comp)

    for v in range(n_vars):
        if scc_id[2 * v] != -1 and scc_id[2 * v] == scc_id[2 * v + 1]:
            return False, {}

    equiv_map: Dict[int, int] = {}
    for comp in sccs:
        if len(comp) < 2:
            continue
        canon = min(comp)
        canon_d = _lit_to_dimacs(canon)
        for lit in comp:
            if lit == canon:
                continue
            v = (lit >> 1) + 1
            if v not in equiv_map:
                # lit <-> canon_d  =>  +v <-> canon_d if lit even else -canon_d
                equiv_map[v] = -canon_d if (lit & 1) else canon_d

    return True, equiv_map


def _apply_equivalences(clauses: Sequence[Clause], equivs: Mapping[int, int]) -> List[Clause]:
    if not equivs:
        return list(clauses)
    out: List[Clause] = []
    seen: Set[Clause] = set()
    for cl in clauses:
        s: Set[int] = set()
        taut = False
        for lit in cl:
            v = abs(lit)
            if v in equivs:
                rep = equivs[v]
                nl = rep if lit > 0 else -rep
            else:
                nl = lit
            if -nl in s:
                taut = True
                break
            s.add(nl)
        if taut:
            continue
        nc = tuple(sorted(s, key=lambda x: (abs(x), x)))
        if nc not in seen:
            seen.add(nc)
            out.append(nc)
    return out


def Perspective10(
    spec: Mapping[str, Any],
    *,
    max_rounds: int = 4,
    probe_budget_batches: int = 8,
    max_sweeps_per_batch: int = 40,
    max_hbr_clauses: Optional[int] = None,
) -> PerspectiveResult:
    """64-Lane uint64 Bit-Sliced Failed-Literal Probing, HBR & Equivalent-Literal Collapse."""
    t0 = time.perf_counter()
    raw_clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)

    cur_clauses, forced_units = _bcp_scalar(raw_clauses)
    if cur_clauses is None:
        return PerspectiveResult(
            perspective="Perspective10",
            domain="cnf",
            status="UNSAT",
            classification="BITSLICE_UNIT_UNSAT",
            resolved_stage="STAGE_0_UNIT_UNSAT",
            verified=True,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    if not cur_clauses:
        model = {v: forced_units.get(v, False) for v in range(1, n_vars + 1)}
        return PerspectiveResult(
            perspective="Perspective10",
            domain="cnf",
            status="SAT",
            classification="BITSLICE_UNIT_SAT",
            resolved_stage="STAGE_0_UNIT_SAT",
            verified=_verify_cnf_model(raw_clauses, model),
            solution=model,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    hbr_cap = max_hbr_clauses if max_hbr_clauses is not None else max(256, 4 * n_vars)
    all_hbr: Set[Clause] = set()
    all_equivs: Dict[int, int] = {}
    total_probes = 0
    total_sweeps = 0

    for _round in range(max_rounds):
        active_vars = sorted({abs(l) for cl in cur_clauses for l in cl})
        if not active_vars:
            break

        # Rank variables by binary + 0.25*ternary occurrence degree
        deg_score: Dict[int, float] = {v: 0.0 for v in active_vars}
        for cl in cur_clauses:
            w = 1.0 if len(cl) == 2 else (0.25 if len(cl) == 3 else 0.05)
            for l in cl:
                deg_score[abs(l)] += w
        ranked_vars = sorted(active_vars, key=lambda v: (-deg_score[v], v))

        c2, c3, ck = _pack_clauses_for_64lane(cur_clauses)
        root_lits = {_dimacs_to_lit(v if val else -v) for v, val in forced_units.items()}

        new_units: Dict[int, bool] = {}
        round_hbr: Set[Clause] = set()
        n_batches = min(probe_budget_batches, (len(ranked_vars) + 31) // 32)

        for bi in range(n_batches):
            batch_vars = ranked_vars[bi * 32 : (bi + 1) * 32]
            if not batch_vars:
                break
            assumptions: List[int] = []
            for v in batch_vars:
                assumptions.append(_dimacs_to_lit(v))
                assumptions.append(_dimacs_to_lit(-v))
            total_probes += len(assumptions)

            nat = bcp_64_lanes_native(n_vars, cur_clauses, assumptions, root_lits, max_sweeps=max_sweeps_per_batch)
            if nat is not None:
                L, alive, conflict, sw = nat
            else:
                L, alive, conflict, sw = bcp_64_lanes(
                    n_vars, c2, c3, ck, assumptions, root_lits, max_sweeps=max_sweeps_per_batch
                )
            total_sweeps += sw

            # 1) Failed literals & double-conflict UNSAT
            c_int = int(conflict)
            for j, v in enumerate(batch_vars):
                pos_c = (c_int >> (2 * j)) & 1
                neg_c = (c_int >> (2 * j + 1)) & 1
                if pos_c and neg_c:
                    return PerspectiveResult(
                        perspective="Perspective10",
                        domain="cnf",
                        status="UNSAT",
                        classification="BITSLICE_FAILED_LITERAL_UNSAT",
                        resolved_stage="STAGE_1_64LANE_FAILED_LIT_UNSAT",
                        verified=True,
                        metrics={
                            "probes_executed": total_probes,
                            "sweeps_used": total_sweeps,
                            "forced_units": len(forced_units),
                        },
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
                if pos_c:
                    new_units[v] = False
                elif neg_c:
                    new_units[v] = True

            # 2) SWAR double-lookahead backbone units: (x_j -> u) & (-x_j -> u) => u
            pair_alive = alive & (alive >> np.uint64(1)) & MASK_EVEN
            if pair_alive != np.uint64(0):
                both = L & (L >> np.uint64(1)) & pair_alive
                bb_lits = np.nonzero(both)[0]
                for ul in bb_lits.tolist():
                    if ul not in root_lits:
                        d = _lit_to_dimacs(ul)
                        v_d, val_d = abs(d), d > 0
                        if v_d in new_units and new_units[v_d] != val_d:
                            return PerspectiveResult(
                                perspective="Perspective10",
                                domain="cnf",
                                status="UNSAT",
                                classification="BITSLICE_BACKBONE_CONFLICT_UNSAT",
                                resolved_stage="STAGE_1_SWAR_BACKBONE_UNSAT",
                                verified=True,
                                metrics={"probes_executed": total_probes, "sweeps_used": total_sweeps},
                                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                            )
                        new_units[v_d] = val_d

            # 3) Hyper-Binary Resolution (HBR) from alive lanes
            if len(all_hbr) < hbr_cap and alive != np.uint64(0):
                L_clean = L & alive
                # Clear root units
                for ru in root_lits:
                    L_clean[ru] = np.uint64(0)
                nz_lits = np.nonzero(L_clean)[0]
                for ul in nz_lits.tolist():
                    mask_val = int(L_clean[ul])
                    u_d = _lit_to_dimacs(ul)
                    while mask_val and len(all_hbr) + len(round_hbr) < hbr_cap:
                        lsb = mask_val & -mask_val
                        lane = lsb.bit_length() - 1
                        mask_val ^= lsb
                        a_lit = assumptions[lane]
                        if a_lit == ul:
                            continue
                        a_neg_d = _lit_to_dimacs(a_lit ^ 1)
                        if abs(a_neg_d) == abs(u_d):
                            continue
                        bc = tuple(sorted((a_neg_d, u_d), key=lambda x: (abs(x), x)))
                        if bc not in all_hbr:
                            round_hbr.add(bc)

        all_hbr.update(round_hbr)

        # 4) Tarjan SCC Equivalent-Literal Substitution (ELS) on all binary clauses
        all_bins = [cl for cl in cur_clauses if len(cl) == 2] + list(all_hbr)
        sat_scc, round_equivs = _tarjan_scc_els(n_vars, all_bins)
        if not sat_scc:
            return PerspectiveResult(
                perspective="Perspective10",
                domain="cnf",
                status="UNSAT",
                classification="BITSLICE_HBR_SCC_UNSAT",
                resolved_stage="STAGE_2_HBR_TARJAN_SCC_UNSAT",
                verified=True,
                metrics={
                    "probes_executed": total_probes,
                    "sweeps_used": total_sweeps,
                    "hbr_clauses": len(all_hbr),
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        progress = bool(new_units or round_equivs)
        if new_units:
            for v, val in new_units.items():
                if v in forced_units and forced_units[v] != val:
                    return PerspectiveResult(
                        perspective="Perspective10",
                        domain="cnf",
                        status="UNSAT",
                        classification="BITSLICE_UNIT_CONFLICT_UNSAT",
                        resolved_stage="STAGE_1_UNIT_CONFLICT_UNSAT",
                        verified=True,
                        metrics={"probes_executed": total_probes, "sweeps_used": total_sweeps},
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
                forced_units[v] = val

        if round_equivs:
            all_equivs.update(round_equivs)
            cur_clauses = _apply_equivalences(cur_clauses, round_equivs)

        # Inject newly discovered units + HBR clauses and re-propagate
        augmented = list(cur_clauses) + list(round_hbr) + [(v if val else -v,) for v, val in new_units.items()]
        cur_clauses, bcp_u = _bcp_scalar(augmented)
        if cur_clauses is None:
            return PerspectiveResult(
                perspective="Perspective10",
                domain="cnf",
                status="UNSAT",
                classification="BITSLICE_CLOSURE_UNSAT",
                resolved_stage="STAGE_2_CLOSURE_UNSAT",
                verified=True,
                metrics={
                    "probes_executed": total_probes,
                    "sweeps_used": total_sweeps,
                    "hbr_clauses": len(all_hbr),
                    "equivalences": len(all_equivs),
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        forced_units.update(bcp_u)

        if not cur_clauses:
            # Reconstruct model via equivalences + forced_units
            model = {v: forced_units.get(v, False) for v in range(1, n_vars + 1)}
            for v, rep_lit in all_equivs.items():
                rv = abs(rep_lit)
                val = model.get(rv, False)
                model[v] = val if rep_lit > 0 else (not val)
            if _verify_cnf_model(raw_clauses, model):
                return PerspectiveResult(
                    perspective="Perspective10",
                    domain="cnf",
                    status="SAT",
                    classification="BITSLICE_PROBE_COLLAPSE_SAT",
                    resolved_stage="STAGE_2_ELS_COLLAPSE_SAT",
                    verified=True,
                    solution=model,
                    metrics={
                        "probes_executed": total_probes,
                        "sweeps_used": total_sweeps,
                        "forced_units": len(forced_units),
                        "equivalences": len(all_equivs),
                    },
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )

        if not progress:
            break

    ded = Perspective10Deduction(
        forced_units=dict(forced_units),
        hyper_binary_clauses=sorted(all_hbr),
        equivalences=dict(all_equivs),
        reduced_clauses=list(cur_clauses),
        probes_executed=total_probes,
        sweeps_used=total_sweeps,
    )
    made_progress = bool(forced_units or all_hbr or all_equivs)
    return PerspectiveResult(
        perspective="Perspective10",
        domain="cnf",
        status="PARTIAL_REDUCTION" if made_progress else "FIXED_POINT",
        classification="BITSLICE_DEDUCTIONS_EXPORTED" if made_progress else "BITSLICE_FIXED_POINT",
        resolved_stage="STAGE_3_DEDUCTION_EXPORT",
        verified=False,
        metrics={
            "probes_executed": total_probes,
            "sweeps_used": total_sweeps,
            "forced_units": len(forced_units),
            "hbr_clauses": len(all_hbr),
            "equivalences": len(all_equivs),
            "deduction": ded,
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
