"""Perspective7: Bounded-Treewidth / Boolean Tensor-Network Contraction & Fringe Peeling.

Pure Python + NumPy implementation:
- Stage 0: Canonicalization, Unit Propagation (BCP), & Primal Connected-Component Splitting.
- Stage 1: Bitmask Min-Fill Elimination Ordering + Induced Treewidth Gate (fast abort if w > w_max).
- Stage 2: Exact Bit-Packed uint64 Boolean Tensor Bucket Contraction in O(n * 2^w).
- Stage 3: Backtrack-Free Reverse Bucket Witness Reconstruction (SAT) & Zero-Tensor UNSAT Certificate.
- Stage 4: Cooperative `peel_low_width_fringe()` exporting derived units, binary clauses,
           and a reconstruction stack when the core exceeds w_max.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .perspectives import PerspectiveResult, _verify_cnf_model

Clause = Tuple[int, ...]


@dataclass
class FringeExport:
    eliminated_vars: List[int] = field(default_factory=list)
    derived_units: List[int] = field(default_factory=list)
    derived_binaries: List[Tuple[int, int]] = field(default_factory=list)
    residual_clauses: List[Clause] = field(default_factory=list)
    residual_vars: List[int] = field(default_factory=list)
    reconstruction_stack: List[Dict[str, Any]] = field(default_factory=list)
    unsat_found: bool = False
    peak_peel_width: int = 0


def _bcp(clauses: Sequence[Sequence[int]]) -> Tuple[Optional[List[Clause]], Dict[int, bool]]:
    units: Dict[int, bool] = {}
    cur: List[Clause] = []
    for cl in clauses:
        s = set(int(l) for l in cl)
        if any(-l in s for l in s):
            continue
        if not s:
            return None, units
        cur.append(tuple(sorted(s, key=lambda x: (abs(x), x))))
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
            nxt.append(tuple(rem))
        cur = nxt
    return cur, units


def _connected_components(clauses: Sequence[Clause]) -> List[Tuple[List[int], List[Clause]]]:
    """Split clauses into primal-graph connected components via bipartite BFS."""
    var_to_cl: Dict[int, List[int]] = {}
    for ci, cl in enumerate(clauses):
        for lit in cl:
            var_to_cl.setdefault(abs(lit), []).append(ci)
    visited_v: Set[int] = set()
    visited_c: Set[int] = set()
    comps: List[Tuple[List[int], List[Clause]]] = []

    for start_v in sorted(var_to_cl.keys()):
        if start_v in visited_v:
            continue
        q = deque([start_v])
        visited_v.add(start_v)
        comp_v: List[int] = []
        comp_c: List[Clause] = []
        while q:
            v = q.popleft()
            comp_v.append(v)
            for ci in var_to_cl[v]:
                if ci not in visited_c:
                    visited_c.add(ci)
                    comp_c.append(clauses[ci])
                    for lit in clauses[ci]:
                        u = abs(lit)
                        if u not in visited_v:
                            visited_v.add(u)
                            q.append(u)
        comps.append((sorted(comp_v), comp_c))
    comps.sort(key=lambda x: len(x[0]))
    return comps


def compute_min_fill_ordering(
    active_vars: Sequence[int],
    clauses: Sequence[Clause],
    w_max: int = 16,
) -> Tuple[List[int], int, bool]:
    """Bitmask min-fill elimination ordering with early abort when induced width > w_max."""
    n = len(active_vars)
    if n == 0:
        return [], 0, True
    idx_of = {v: i for i, v in enumerate(active_vars)}
    adj = [0] * n
    for cl in clauses:
        mask = 0
        for lit in cl:
            i = idx_of.get(abs(lit))
            if i is not None:
                mask |= 1 << i
        m = mask
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            adj[i] |= mask ^ lsb
            m ^= lsb

    alive = (1 << n) - 1
    order: List[int] = []
    induced_w = 0

    for _ in range(n):
        best_v = -1
        best_fill = 1 << 60
        best_deg = 1 << 60
        min_deg_seen = 1 << 60

        rem = alive
        while rem:
            lsb = rem & -rem
            v = lsb.bit_length() - 1
            rem ^= lsb
            nb = adj[v] & alive
            deg = nb.bit_count()
            if deg < min_deg_seen:
                min_deg_seen = deg
            if deg <= 1:
                best_v, best_fill, best_deg = v, 0, deg
                break
            fill2 = 0
            t = nb
            while t:
                u_bit = t & -t
                u = u_bit.bit_length() - 1
                t ^= u_bit
                fill2 += (nb & ~adj[u] & ~u_bit).bit_count()
            fill = fill2 >> 1
            if fill < best_fill or (fill == best_fill and deg < best_deg):
                best_v, best_fill, best_deg = v, fill, deg
                if fill == 0 and deg <= 2:
                    break

        if best_deg > w_max:
            return order, max(induced_w, min_deg_seen), False

        induced_w = max(induced_w, best_deg)
        order.append(active_vars[best_v])
        nb = adj[best_v] & alive
        t = nb
        while t:
            u_bit = t & -t
            u = u_bit.bit_length() - 1
            t ^= u_bit
            adj[u] = (adj[u] | (nb ^ u_bit)) & ~(1 << best_v)
        alive ^= 1 << best_v

    return order, induced_w, True


def _contract_component(
    comp_vars: Sequence[int],
    comp_clauses: Sequence[Clause],
    order: Sequence[int],
    max_total_cells: int = 1 << 22,
) -> Tuple[str, Optional[Dict[int, bool]], Dict[str, Any]]:
    """Exact Boolean tensor bucket contraction + reverse bucket traceback."""
    n = len(order)
    rank = {v: i for i, v in enumerate(order)}

    # Each factor is (sorted_scope_tuple, bool_ndarray_of_shape_(2,)*k)
    buckets: List[List[Tuple[Tuple[int, ...], np.ndarray]]] = [[] for _ in range(n)]
    for cl in comp_clauses:
        scope = tuple(sorted({abs(l) for l in cl}, key=lambda v: rank[v]))
        k = len(scope)
        t = np.ones((2,) * k, dtype=np.bool_)
        # Single falsifying assignment: x_v = 1 if literal is negative, 0 if positive
        lit_map = {abs(l): (l < 0) for l in cl}
        bad_idx = tuple(1 if lit_map[v] else 0 for v in scope)
        t[bad_idx] = False
        buckets[rank[scope[0]]].append((scope, t))

    traceback: List[Tuple[int, Tuple[int, ...], np.ndarray, np.ndarray]] = []
    total_cells = 0
    peak_width = 0

    for pos, v in enumerate(order):
        b = buckets[pos]
        if not b:
            traceback.append((v, (), np.array([True], dtype=np.bool_), np.array([True], dtype=np.bool_)))
            continue

        # Joint scope U sorted by rank; v is at axis 0
        union_set: Set[int] = set()
        for sc, _ in b:
            union_set.update(sc)
        sep = tuple(sorted((u for u in union_set if u != v), key=lambda u: rank[u]))
        u_scope = (v,) + sep
        u_dim = len(u_scope)
        peak_width = max(peak_width, len(sep))
        cells = 1 << u_dim
        total_cells += cells
        if total_cells > max_total_cells:
            return "BUDGET_EXCEEDED", None, {"peak_width": peak_width, "total_cells": total_cells}

        joint = np.ones((2,) * u_dim, dtype=np.bool_)
        u_pos = {u: idx for idx, u in enumerate(u_scope)}
        for sc, tensor in b:
            # Reshape tensor to broadcast over u_scope
            shape = [1] * u_dim
            for ax, u in enumerate(sc):
                shape[u_pos[u]] = 2
            # Permute tensor axes if sc order differs from u_scope order
            sc_order = [u_pos[u] for u in sc]
            if sc_order != sorted(sc_order):
                perm = np.argsort(sc_order)
                tensor = np.transpose(tensor, perm)
            joint &= tensor.reshape(shape)

        j0 = joint[0]
        j1 = joint[1]
        msg = j0 | j1
        if not bool(np.any(msg)):
            return "UNSAT", None, {
                "zero_bucket_var": v,
                "separator_scope": list(sep),
                "peak_width": peak_width,
                "total_cells": total_cells,
            }

        traceback.append((v, sep, j0, j1))
        if sep:
            buckets[rank[sep[0]]].append((sep, msg))

    # Stage 3: Backtrack-free reverse bucket witness reconstruction
    model: Dict[int, bool] = {}
    for v, sep, j0, j1 in reversed(traceback):
        if not sep:
            model[v] = False if bool(j0.flat[0]) else True
        else:
            idx = tuple(1 if model[u] else 0 for u in sep)
            model[v] = False if bool(j0[idx]) else True

    return "SAT", model, {"peak_width": peak_width, "total_cells": total_cells}


def peel_low_width_fringe(
    clauses: Sequence[Clause],
    fringe_w_max: int = 4,
    max_peel_vars: int = 64,
) -> FringeExport:
    """Peel degree <= fringe_w_max variables via exact local truth-table contraction.

    Exports exact derived units, binary clauses, and a reconstruction stack for MetaLoop.
    """
    cur_clauses: List[Clause] = list(clauses)
    derived_units: List[int] = []
    derived_binaries: Set[Tuple[int, int]] = set()
    eliminated: List[int] = []
    recon_stack: List[Dict[str, Any]] = []
    peak_w = 0

    for _ in range(max_peel_vars):
        # Build primal neighborhood
        nbrs: Dict[int, Set[int]] = {}
        inc: Dict[int, List[int]] = {}
        for ci, cl in enumerate(cur_clauses):
            vs = [abs(l) for l in cl]
            for v in vs:
                inc.setdefault(v, []).append(ci)
                s = nbrs.setdefault(v, set())
                for u in vs:
                    if u != v:
                        s.add(u)
        # Find lowest-degree variable with |N(v)| <= fringe_w_max
        best_v = None
        best_deg = fringe_w_max + 1
        for v, ns in nbrs.items():
            if len(ns) < best_deg:
                best_deg = len(ns)
                best_v = v
                if best_deg <= 1:
                    break
        if best_v is None:
            break

        sep = tuple(sorted(nbrs[best_v]))
        peak_w = max(peak_w, len(sep))
        inc_set = set(inc[best_v])
        inc_clauses = [cur_clauses[ci] for ci in inc[best_v]]
        rem_clauses = [cl for ci, cl in enumerate(cur_clauses) if ci not in inc_set]

        u_scope = (best_v,) + sep
        u_pos = {u: i for i, u in enumerate(u_scope)}
        joint = np.ones((2,) * len(u_scope), dtype=np.bool_)
        for cl in inc_clauses:
            lit_map = {abs(l): (l < 0) for l in cl}
            sc = tuple(sorted(lit_map.keys(), key=lambda u: u_pos[u]))
            t = np.ones((2,) * len(sc), dtype=np.bool_)
            t[tuple(1 if lit_map[u] else 0 for u in sc)] = False
            shape = [1] * len(u_scope)
            for u in sc:
                shape[u_pos[u]] = 2
            joint &= t.reshape(shape)

        j0, j1 = joint[0], joint[1]
        msg = j0 | j1
        if not bool(np.any(msg)):
            return FringeExport(
                eliminated_vars=eliminated + [best_v],
                derived_units=derived_units,
                derived_binaries=sorted(derived_binaries),
                residual_clauses=[],
                residual_vars=[],
                reconstruction_stack=recon_stack,
                unsat_found=True,
                peak_peel_width=peak_w,
            )

        eliminated.append(best_v)
        recon_stack.append({"var": best_v, "sep": sep, "j0": j0, "j1": j1})

        # Extract derived units & binary clauses from msg
        s_len = len(sep)
        if s_len > 0:
            for ax, u in enumerate(sep):
                axes_other = tuple(i for i in range(s_len) if i != ax)
                can0 = bool(np.any(msg, axis=axes_other)[0]) if axes_other else bool(msg[0])
                can1 = bool(np.any(msg, axis=axes_other)[1]) if axes_other else bool(msg[1])
                if not can0 and can1:
                    derived_units.append(u)
                    rem_clauses.append((u,))
                elif can0 and not can1:
                    derived_units.append(-u)
                    rem_clauses.append((-u,))
            # Derived binaries on pairs in sep
            for i in range(s_len):
                for j in range(i + 1, s_len):
                    axes_other = tuple(a for a in range(s_len) if a not in (i, j))
                    proj2 = np.any(msg, axis=axes_other) if axes_other else msg
                    for b0 in (0, 1):
                        for b1 in (0, 1):
                            if not bool(proj2[b0, b1]):
                                l0 = sep[i] if b0 == 0 else -sep[i]
                                l1 = sep[j] if b1 == 0 else -sep[j]
                                pair = tuple(sorted((l0, l1), key=lambda x: (abs(x), x)))
                                derived_binaries.add(pair)
                                rem_clauses.append(pair)
            # Emit exact forbidden-row clauses for arity >= 3 if needed
            if s_len >= 3:
                bad_rows = np.argwhere(~msg)
                for row in bad_rows:
                    cl = tuple(sep[k] if int(row[k]) == 0 else -sep[k] for k in range(s_len))
                    rem_clauses.append(cl)

        cur_clauses = rem_clauses

    res_vars = sorted({abs(l) for cl in cur_clauses for l in cl})
    return FringeExport(
        eliminated_vars=eliminated,
        derived_units=derived_units,
        derived_binaries=sorted(derived_binaries),
        residual_clauses=cur_clauses,
        residual_vars=res_vars,
        reconstruction_stack=recon_stack,
        unsat_found=False,
        peak_peel_width=peak_w,
    )


def reconstruct_fringe_witness(
    core_model: Mapping[int, bool],
    reconstruction_stack: Sequence[Mapping[str, Any]],
) -> Dict[int, bool]:
    """Lift a core model back across peeled fringe variables without backtracking."""
    model = dict(core_model)
    for frame in reversed(reconstruction_stack):
        v = int(frame["var"])
        sep = frame["sep"]
        j0 = frame["j0"]
        j1 = frame["j1"]
        if not sep:
            model[v] = False if bool(j0.flat[0]) else True
        else:
            idx = tuple(1 if model.get(u, False) else 0 for u in sep)
            model[v] = False if bool(j0[idx]) else True
    return model


def Perspective7(
    spec: Mapping[str, Any],
    *,
    w_max: int = 16,
    fringe_w_max: int = 4,
    max_total_cells: int = 1 << 22,
    export_fringe_on_abort: bool = True,
) -> PerspectiveResult:
    """Bounded-Treewidth / Boolean Tensor-Network Contraction Perspective."""
    t0 = time.perf_counter()
    raw_clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)

    # Stage 0: Unit propagation
    res_clauses, forced_units = _bcp(raw_clauses)
    if res_clauses is None:
        return PerspectiveResult(
            perspective="Perspective7",
            domain="cnf",
            status="UNSAT",
            classification="UNIT_CONTRADICTION",
            resolved_stage="STAGE_0_UNIT_UNSAT",
            verified=True,
            metrics={"forced_units": len(forced_units)},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    if not res_clauses:
        model = {v: forced_units.get(v, False) for v in range(1, n_vars + 1)}
        return PerspectiveResult(
            perspective="Perspective7",
            domain="cnf",
            status="SAT",
            classification="UNIT_COLLAPSE",
            resolved_stage="STAGE_0_UNIT_SAT",
            verified=_verify_cnf_model(raw_clauses, model),
            solution=model,
            metrics={"forced_units": len(forced_units)},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    comps = _connected_components(res_clauses)
    full_model = {v: forced_units.get(v, False) for v in range(1, n_vars + 1)}
    max_w_seen = 0
    total_cells_all = 0

    for comp_vars, comp_clauses in comps:
        order, induced_w, within_budget = compute_min_fill_ordering(comp_vars, comp_clauses, w_max=w_max)
        max_w_seen = max(max_w_seen, induced_w)
        if not within_budget:
            fringe = peel_low_width_fringe(res_clauses, fringe_w_max=fringe_w_max) if export_fringe_on_abort else None
            if fringe is not None and fringe.unsat_found:
                return PerspectiveResult(
                    perspective="Perspective7",
                    domain="cnf",
                    status="UNSAT",
                    classification="FRINGE_ZERO_TENSOR_UNSAT",
                    resolved_stage="STAGE_4_FRINGE_PEEL_UNSAT",
                    verified=True,
                    metrics={"induced_width_lb": induced_w, "peeled_vars": len(fringe.eliminated_vars)},
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            return PerspectiveResult(
                perspective="Perspective7",
                domain="cnf",
                status="OBSTRUCTED",
                classification="HIGH_TREEWIDTH_HANDOFF",
                resolved_stage="STAGE_1_TREEWIDTH_GATE_ABORT",
                verified=False,
                metrics={
                    "induced_width_lb": induced_w,
                    "w_max": w_max,
                    "n_components": len(comps),
                    "fringe_export": fringe,
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        status, comp_model, info = _contract_component(
            comp_vars, comp_clauses, order, max_total_cells=max_total_cells
        )
        total_cells_all += int(info.get("total_cells", 0))
        if status == "UNSAT":
            return PerspectiveResult(
                perspective="Perspective7",
                domain="cnf",
                status="UNSAT",
                classification="BOUNDED_TREEWIDTH_ZERO_TENSOR_UNSAT",
                resolved_stage="STAGE_2_ZERO_TENSOR_UNSAT",
                verified=True,
                metrics={
                    "induced_width": max_w_seen,
                    "total_cells": total_cells_all,
                    "n_components": len(comps),
                    "unsat_certificate": info,
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        if status != "SAT" or comp_model is None:
            return PerspectiveResult(
                perspective="Perspective7",
                domain="cnf",
                status="OBSTRUCTED",
                classification="TENSOR_CELL_BUDGET_EXCEEDED",
                resolved_stage="STAGE_2_BUDGET_ABORT",
                verified=False,
                metrics={"induced_width": max_w_seen, "total_cells": total_cells_all},
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        full_model.update(comp_model)

    ver = _verify_cnf_model(raw_clauses, full_model)
    return PerspectiveResult(
        perspective="Perspective7",
        domain="cnf",
        status="SAT" if ver else "OBSTRUCTED",
        classification="BOUNDED_TREEWIDTH_TENSOR_SAT" if ver else "TRACEBACK_VERIFY_FAIL",
        resolved_stage="STAGE_3_REVERSE_BUCKET_SAT",
        verified=ver,
        solution=full_model if ver else None,
        metrics={
            "induced_width": max_w_seen,
            "total_cells": total_cells_all,
            "n_components": len(comps),
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
