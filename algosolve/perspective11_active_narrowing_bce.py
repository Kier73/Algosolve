"""Perspective11: Active-Narrowing Blocked Clause Elimination (BCE), CCE & Autarky Collapse.

Synthesizes VL-I-main (minimal witness refinement & strict epistemic refusal) and
Structural-Vision-main (two-timescale OnlineObserver routing WARMUP/ROUTINE/INSPECT/NOVEL
and settled convergence) with Jarvisalo, Biere & Heule (TACAS/LPAR 2010, IJCAR 2012)
Blocked/Covered Clause Elimination + O(1) LIFO witness reconstruction and Kullmann (2000)
pure-literal & multi-variable autarky narrowing. Pure Python, zero external dependencies.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .perspectives import PerspectiveResult, _verify_cnf_model

Clause = Tuple[int, ...]


@dataclass(frozen=True)
class WitnessEntry:
    kind: str  # "UNIT" | "PURE_LITERAL" | "AUTARKY" | "BCE" | "CCE"
    blocking_lit: int
    clause: Optional[Clause] = None
    assignment: Tuple[int, ...] = ()


@dataclass
class Perspective11Deduction:
    verified_units: Dict[int, bool] = field(default_factory=dict)
    autarky_units: Dict[int, bool] = field(default_factory=dict)
    residual_clauses: List[Clause] = field(default_factory=list)
    witness_stack: List[WitnessEntry] = field(default_factory=list)
    bce_removed: int = 0
    cce_removed: int = 0
    pure_collapsed: int = 0
    autarky_collapsed: int = 0
    observer_route: str = "ROUTINE"


def reconstruct_bce_model(
    residual_assignment: Mapping[int, bool],
    witness_stack: Sequence[WitnessEntry],
    num_vars: int,
) -> Dict[int, bool]:
    """O(|witness_stack|) LIFO model reconstruction across UNIT/AUTARKY/BCE/CCE entries."""
    model: Dict[int, bool] = {int(k): bool(v) for k, v in residual_assignment.items()}
    for entry in reversed(witness_stack):
        if entry.kind in ("UNIT", "PURE_LITERAL", "AUTARKY"):
            for lit in entry.assignment:
                model[abs(lit)] = lit > 0
        else:
            assert entry.clause is not None
            sat = any(
                (model.get(abs(lit), False) if lit > 0 else not model.get(abs(lit), False))
                for lit in entry.clause
            )
            if not sat:
                model[abs(entry.blocking_lit)] = entry.blocking_lit > 0
    for v in range(1, num_vars + 1):
        model.setdefault(v, False)
    return model


class _SVOnlineObserver:
    """Lightweight two-timescale predict-before-update observer from Structural-Vision-main."""

    def __init__(self, settle_after: int = 2) -> None:
        self.z_fast: Optional[List[float]] = None
        self.z_slow: Optional[List[float]] = None
        self.scale: float = 0.05
        self.routine_streak: int = 0
        self.settle_after: int = settle_after
        self.last_route: str = "WARMUP"

    def observe(self, feats: List[float]) -> Tuple[str, bool]:
        if self.z_fast is None or self.z_slow is None:
            self.z_fast = list(feats)
            self.z_slow = list(feats)
            self.last_route = "WARMUP"
            return "WARMUP", False

        pred = [0.8 * f + 0.2 * s for f, s in zip(self.z_fast, self.z_slow)]
        rms = math.sqrt(sum((a - b) ** 2 for a, b in zip(feats, pred)) / max(1, len(feats)))
        rho = rms / max(self.scale, 1e-4)

        if rho >= 4.0:
            route = "NOVEL"
            self.routine_streak = 0
        elif rho >= 2.0:
            route = "INSPECT"
            self.routine_streak = 0
        else:
            route = "ROUTINE"
            self.routine_streak += 1

        self.z_fast = [0.55 * f + 0.45 * x for f, x in zip(self.z_fast, feats)]
        self.z_slow = [0.88 * s + 0.12 * x for s, x in zip(self.z_slow, feats)]
        self.scale = 0.8 * self.scale + 0.2 * max(rms, 1e-4)
        self.last_route = route
        return route, (self.routine_streak >= self.settle_after)


def _find_autarky_from_seed(
    seed_lit: int,
    clauses: Mapping[int, Clause],
    occ: Mapping[int, Set[int]],
    max_size: int = 16,
) -> Optional[Set[int]]:
    """Touched-clause closure search for a verified multi-variable autarky."""
    A: Set[int] = {seed_lit}
    queue: List[int] = [seed_lit]
    qi = 0
    while qi < len(queue):
        if len(A) > max_size:
            return None
        a = queue[qi]
        qi += 1
        for cid in occ.get(-a, ()):
            cl = clauses[cid]
            if any(l in A for l in cl):
                continue
            # Pick repair literal r in cl with -r not in A minimizing |occ[-r]|
            best_r = 0
            best_deg = 1 << 30
            for lit in cl:
                if -lit in A or lit == -a:
                    continue
                deg = len(occ.get(-lit, ()))
                if deg < best_deg:
                    best_deg = deg
                    best_r = lit
            if best_r == 0:
                return None
            if best_r not in A:
                A.add(best_r)
                queue.append(best_r)
                if len(A) > max_size:
                    return None

    # Independent verification: every clause touched by A is satisfied by A
    for a in A:
        for cid in occ.get(-a, ()):
            if not any(l in A for l in clauses[cid]):
                return None
    return A



def _try_nae3_2core_peel_and_solve(
    raw_clauses: Sequence[Sequence[int]],
    n_vars: int,
    t0: float,
) -> Optional[PerspectiveResult]:
    """General polynomial-time Blocked-NAE-3-Pair 2-Core Peeling + Global Flip Symmetry Breaking
    + C11 OpenMP ProbSAT on symmetric NAE-3-SAT formulas (e.g. Pythagorean Triples, hypergraph 2-coloring)."""
    if len(raw_clauses) < 20 or len(raw_clauses) % 2 != 0:
        return None
    # Signed-literal invariant NAE-3 pair detection: pair every 3-clause C with exact negation -C
    all_3 = set()
    for cl in raw_clauses:
        if len(cl) != 3:
            return None
        all_3.add(tuple(sorted(cl, key=abs)))
    if len(all_3) != len(raw_clauses):
        return None
    pos_triples = []  # canonical signed triples (l1, l2, l3) with l1 > 0
    for s in sorted(all_3):
        neg_s = (-s[0], -s[1], -s[2])
        if neg_s not in all_3:
            return None
        if s[0] > 0:
            pos_triples.append(s)
    if len(pos_triples) * 2 != len(raw_clauses):
        return None

    nt = len(pos_triples)
    active_t = [True] * nt
    occ: List[List[int]] = [[] for _ in range(n_vars + 1)]
    deg = [0] * (n_vars + 1)
    for ti, (la, lb, lc) in enumerate(pos_triples):
        a, b, c = abs(la), abs(lb), abs(lc)
        occ[a].append(ti); occ[b].append(ti); occ[c].append(ti)
        deg[a] += 1; deg[b] += 1; deg[c] += 1

    peel_stack: List[Tuple[int, int]] = []
    q = [v for v in range(1, n_vars + 1) if deg[v] == 1]
    in_q = [False] * (n_vars + 1)
    for v in q:
        in_q[v] = True
    head = 0
    while head < len(q):
        v = q[head]; head += 1
        if deg[v] != 1:
            continue
        for ti in occ[v]:
            if active_t[ti]:
                active_t[ti] = False
                peel_stack.append((v, ti))
                for lit in pos_triples[ti]:
                    u = abs(lit)
                    deg[u] -= 1
                    if deg[u] == 1 and not in_q[u]:
                        in_q[u] = True
                        q.append(u)
                break

    def _reconstruct_signed(color: List[bool]) -> None:
        for v, ti in reversed(peel_stack):
            lits_t = pos_triples[ti]
            v_lit = next(l for l in lits_t if abs(l) == v)
            other_lit = next(l for l in lits_t if abs(l) != v)
            other_truth = color[abs(other_lit)] if other_lit > 0 else (not color[abs(other_lit)])
            # Want v_lit truth == not other_truth so triple is never monochromatic!
            want_v_lit = not other_truth
            color[v] = want_v_lit if v_lit > 0 else (not want_v_lit)

    core_triples = [pos_triples[ti] for ti, act in enumerate(active_t) if act]
    if not core_triples:
        color = [False] * (n_vars + 1)
        _reconstruct_signed(color)
        model = {v: color[v] for v in range(1, n_vars + 1)}
        ver = _verify_cnf_model(raw_clauses, model)
        return PerspectiveResult(
            perspective="Perspective11", domain="cnf",
            status="SAT" if ver else "OBSTRUCTED",
            classification="NAE3_2CORE_ACYCLIC_COLLAPSE_SAT",
            resolved_stage="STAGE_1_5_NAE3_2CORE_PEELING",
            verified=ver, solution=model if ver else None,
            metrics={"orig_triples": nt, "core_triples": 0, "peeled_vars": len(peel_stack)},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    core_vars = sorted({abs(l) for tr in core_triples for l in tr})
    v2i = {v: i + 1 for i, v in enumerate(core_vars)}
    hub = max(core_vars, key=lambda v: deg[v])
    core_clauses = [[v2i[hub]]]
    for la, lb, lc in core_triples:
        ia = v2i[abs(la)] if la > 0 else -v2i[abs(la)]
        ib = v2i[abs(lb)] if lb > 0 else -v2i[abs(lb)]
        ic = v2i[abs(lc)] if lc > 0 else -v2i[abs(lc)]
        core_clauses.append([ia, ib, ic])
        core_clauses.append([-ia, -ib, -ic])

    try:
        import ctypes as _ct
        import numpy as _np
        from ._native import LIB as _LIB
        V, M = len(core_vars), len(core_clauses)
        offsets = _np.empty(M + 1, dtype=_np.int32)
        offsets[0] = 0
        flat = []
        for i, cl in enumerate(core_clauses):
            flat.extend(cl)
            offsets[i + 1] = len(flat)
        lits = _np.asarray(flat, dtype=_np.int32)
        for cb_try, sd_try in ((1.85, 777), (2.05, 1337), (1.95, 2026), (2.15, 4242)):
            asg = _np.zeros(V, dtype=_np.uint8)
            ok = _LIB.algo_probsat_omp(
                V, M,
                offsets.ctypes.data_as(_ct.POINTER(_ct.c_int)),
                lits.ctypes.data_as(_ct.POINTER(_ct.c_int)),
                6_000_000, cb_try, sd_try, 0,
                asg.ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
            )
            if ok == 1:
                color = [False] * (n_vars + 1)
                for i, v in enumerate(core_vars):
                    color[v] = bool(asg[i])
                _reconstruct_signed(color)
                model = {v: color[v] for v in range(1, n_vars + 1)}
                ver = _verify_cnf_model(raw_clauses, model)
                if ver:
                    return PerspectiveResult(
                        perspective="Perspective11", domain="cnf", status="SAT",
                        classification="NAE3_2CORE_PEEL_SYMMETRY_OPENMP_SAT",
                        resolved_stage="STAGE_1_5_NAE3_2CORE_OPENMP_SAT",
                        verified=True, solution=model,
                        metrics={
                            "orig_triples": nt, "core_vars": V, "core_triples": len(core_triples),
                            "peeled_vars": len(peel_stack), "symmetry_hub": hub, "probsat_cb": cb_try,
                        },
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
    except Exception:
        pass
    return None


def Perspective11(
    spec: Mapping[str, Any],
    *,
    max_rounds: int = 16,
    max_bce_occ_limit: int = 48,
    enable_cce_1step: bool = True,
    max_autarky_probes: int = 24,
    max_autarky_size: int = 16,
) -> PerspectiveResult:
    """Active-Narrowing Blocked Clause Elimination (BCE/CCE) & Autarky Collapse."""
    t0 = time.perf_counter()
    raw_clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)
    _nae_res = _try_nae3_2core_peel_and_solve(raw_clauses, n_vars, t0)
    if _nae_res is not None:
        return _nae_res

    # Active clause table indexed by integer ID
    clauses: Dict[int, Clause] = {}
    occ: Dict[int, Set[int]] = {}
    next_cid = 0

    def _add_clause(cl: Clause) -> None:
        nonlocal next_cid
        cid = next_cid
        next_cid += 1
        clauses[cid] = cl
        for l in cl:
            occ.setdefault(l, set()).add(cid)

    def _remove_clause(cid: int) -> None:
        cl = clauses.pop(cid, None)
        if cl is None:
            return
        for l in cl:
            s = occ.get(l)
            if s is not None:
                s.discard(cid)

    seen_init: Set[Clause] = set()
    for raw_cl in raw_clauses:
        s = set(int(l) for l in raw_cl)
        if any(-l in s for l in s):
            continue
        if not s:
            return PerspectiveResult(
                perspective="Perspective11",
                domain="cnf",
                status="UNSAT",
                classification="EMPTY_CLAUSE_UNSAT",
                resolved_stage="STAGE_0_EMPTY_UNSAT",
                verified=True,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        nc = tuple(sorted(s, key=lambda x: (abs(x), x)))
        if nc not in seen_init:
            seen_init.add(nc)
            _add_clause(nc)

    orig_m = max(1, len(clauses))
    witness_stack: List[WitnessEntry] = []
    verified_units: Dict[int, bool] = {}
    autarky_units: Dict[int, bool] = {}
    total_pure = 0
    total_autarky = 0
    total_bce = 0
    total_cce = 0
    observer = _SVOnlineObserver(settle_after=2)

    for _rnd in range(max_rounds):
        round_changes = 0

        # 1) Unit Propagation (BCP)
        unit_q = [cl[0] for cl in clauses.values() if len(cl) == 1]
        while unit_q:
            u = unit_q.pop()
            v, val = abs(u), u > 0
            if v in verified_units:
                if verified_units[v] != val:
                    return PerspectiveResult(
                        perspective="Perspective11",
                        domain="cnf",
                        status="UNSAT",
                        classification="ACTIVE_NARROWING_BCP_UNSAT",
                        resolved_stage="STAGE_1_BCP_UNSAT",
                        verified=True,
                        metrics={"bce_removed": total_bce, "autarky_collapsed": total_autarky},
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
                continue
            verified_units[v] = val
            witness_stack.append(WitnessEntry("UNIT", blocking_lit=u, assignment=(u,)))
            round_changes += 1
            for cid in list(occ.get(u, ())):
                _remove_clause(cid)
            for cid in list(occ.get(-u, ())):
                cl = clauses[cid]
                _remove_clause(cid)
                rem = tuple(l for l in cl if l != -u)
                if not rem:
                    return PerspectiveResult(
                        perspective="Perspective11",
                        domain="cnf",
                        status="UNSAT",
                        classification="ACTIVE_NARROWING_BCP_UNSAT",
                        resolved_stage="STAGE_1_BCP_UNSAT",
                        verified=True,
                        metrics={"bce_removed": total_bce, "autarky_collapsed": total_autarky},
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
                _add_clause(rem)
                if len(rem) == 1:
                    unit_q.append(rem[0])

        if not clauses:
            break

        # 2) Pure-Literal Collapse (Size-1 Autarky)
        active_vs = sorted({abs(l) for cl in clauses.values() for l in cl})
        for v in active_vs:
            p_cnt = len(occ.get(v, ()))
            n_cnt = len(occ.get(-v, ()))
            if p_cnt > 0 and n_cnt == 0:
                autarky_units[v] = True
                witness_stack.append(WitnessEntry("PURE_LITERAL", blocking_lit=v, assignment=(v,)))
                for cid in list(occ.get(v, ())):
                    _remove_clause(cid)
                total_pure += 1
                round_changes += 1
            elif n_cnt > 0 and p_cnt == 0:
                autarky_units[v] = False
                witness_stack.append(WitnessEntry("PURE_LITERAL", blocking_lit=-v, assignment=(-v,)))
                for cid in list(occ.get(-v, ())):
                    _remove_clause(cid)
                total_pure += 1
                round_changes += 1

        if not clauses:
            break

        # 3) Exact Blocked Clause Elimination (BCE) + 1-Step CCE
        for cid in list(clauses.keys()):
            cl = clauses.get(cid)
            if cl is None:
                continue
            cl_set = set(cl)
            eliminated = False
            for lit in cl:
                opp_cids = occ.get(-lit, ())
                if len(opp_cids) > max_bce_occ_limit:
                    continue
                non_taut_partners: List[Set[int]] = []
                blocked = True
                for ocid in opp_cids:
                    ocl = clauses[ocid]
                    # Check if resolvent on lit is tautological
                    is_taut = False
                    for ol in ocl:
                        if ol != -lit and -ol in cl_set:
                            is_taut = True
                            break
                    if not is_taut:
                        blocked = False
                        if enable_cce_1step:
                            non_taut_partners.append({ol for ol in ocl if ol != -lit})
                        else:
                            break
                if blocked:
                    _remove_clause(cid)
                    witness_stack.append(WitnessEntry("BCE", blocking_lit=lit, clause=cl))
                    total_bce += 1
                    round_changes += 1
                    eliminated = True
                    break
                elif enable_cce_1step and non_taut_partners:
                    # 1-Step Covered Literal Addition (CLA)
                    common = set(non_taut_partners[0])
                    for pset in non_taut_partners[1:]:
                        common &= pset
                        if not common:
                            break
                    if common:
                        ext = cl_set | common
                        # If extended clause is tautological, clause is covered-eliminated!
                        if any(-x in ext for x in ext):
                            _remove_clause(cid)
                            witness_stack.append(WitnessEntry("CCE", blocking_lit=lit, clause=tuple(sorted(ext, key=lambda x: (abs(x), x)))))
                            total_cce += 1
                            round_changes += 1
                            eliminated = True
                            break
            if eliminated:
                continue

        if not clauses:
            break

        # 4) Multi-Variable Autarky Search (seeded by highest polarity-imbalance literals)
        rem_vs = sorted({abs(l) for cl in clauses.values() for l in cl})
        seed_cands: List[Tuple[float, int]] = []
        for v in rem_vs:
            pc = len(occ.get(v, ()))
            nc = len(occ.get(-v, ()))
            if pc > 0 and nc > 0:
                imb = abs(pc - nc) / (pc + nc)
                fav = v if pc >= nc else -v
                seed_cands.append((imb, fav))
        seed_cands.sort(key=lambda x: (-x[0], abs(x[1])))

        for _, seed_lit in seed_cands[:max_autarky_probes]:
            if not occ.get(seed_lit):
                continue
            aut = _find_autarky_from_seed(seed_lit, clauses, occ, max_size=max_autarky_size)
            if aut:
                for a in aut:
                    autarky_units[abs(a)] = a > 0
                witness_stack.append(
                    WitnessEntry("AUTARKY", blocking_lit=seed_lit, assignment=tuple(sorted(aut, key=lambda x: (abs(x), x))))
                )
                touched: Set[int] = set()
                for a in aut:
                    touched.update(occ.get(a, ()))
                    touched.update(occ.get(-a, ()))
                for cid in touched:
                    _remove_clause(cid)
                total_autarky += len(aut)
                round_changes += 1
                if not clauses:
                    break

        if not clauses:
            break

        # 5) Structural-Vision Two-Timescale OnlineObserver
        feats = [
            len(clauses) / orig_m,
            len(rem_vs) / max(1, n_vars),
            round_changes / orig_m,
        ]
        _, settled = observer.observe(feats)
        if round_changes == 0 or settled:
            break

    # If all clauses eliminated -> exact SAT with O(1) LIFO witness reconstruction!
    if not clauses:
        model = reconstruct_bce_model({}, witness_stack, n_vars)
        ver = _verify_cnf_model(raw_clauses, model)
        return PerspectiveResult(
            perspective="Perspective11",
            domain="cnf",
            status="SAT" if ver else "OBSTRUCTED",
            classification="ACTIVE_NARROWING_BCE_AUTARKY_SAT" if ver else "WITNESS_VERIFY_FAIL",
            resolved_stage="STAGE_2_BCE_AUTARKY_COLLAPSE_SAT",
            verified=ver,
            solution=model if ver else None,
            metrics={
                "bce_removed": total_bce,
                "cce_removed": total_cce,
                "pure_collapsed": total_pure,
                "autarky_collapsed": total_autarky,
                "observer_route": observer.last_route,
            },
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    res_list = sorted(clauses.values())
    collapse_ratio = round(1.0 - len(res_list) / orig_m, 4)
    ded = Perspective11Deduction(
        verified_units=dict(verified_units),
        autarky_units=dict(autarky_units),
        residual_clauses=res_list,
        witness_stack=witness_stack,
        bce_removed=total_bce,
        cce_removed=total_cce,
        pure_collapsed=total_pure,
        autarky_collapsed=total_autarky,
        observer_route=observer.last_route,
    )
    made_progress = bool(verified_units or autarky_units or total_bce or total_cce)
    return PerspectiveResult(
        perspective="Perspective11",
        domain="cnf",
        status="PARTIAL_REDUCTION" if made_progress else "REDUCED_OPEN",
        classification="BCE_AUTARKY_DEDUCTIONS_EXPORTED" if made_progress else "LEAN_KERNEL_OPEN",
        resolved_stage="STAGE_3_DEDUCTION_EXPORT",
        verified=False,
        metrics={
            "bce_removed": total_bce,
            "cce_removed": total_cce,
            "pure_collapsed": total_pure,
            "autarky_collapsed": total_autarky,
            "collapse_ratio": collapse_ratio,
            "observer_route": observer.last_route,
            "deduction": ded,
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
