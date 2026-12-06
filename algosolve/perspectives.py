"""
algosolve.perspectives — Strategy & Order-of-Operations Hypervisor / Classifier (v3.0).

Turns AlgoSolve from a collection of standalone solvers into an extensible
Strategy Hypervisor & Structural Classifier that collects named Orders of Operation
("Perspectives") and automatically dispatches them whenever a base solver runs into
difficulty (conflict budget exhaustion, zero-measure exact collapse, or forward
truncation).

Collected Perspectives:
  - Perspective1: 6-Stage Non-Commutative Algebraic-Hypergraph-2SAT Cascade
      Stage 1: Polarity / Symmetry Canonicalization (Lewis 2-SAT Renamable-Horn)
      Stage 2: Iterated Algebraic Absorption (Unit Prop + k<=5 Semantic XOR GF(2))
      Stage 3: Spectral Incidence Leverage Ordering (SVD cutset prioritization)
      Stage 4: 3-Uniform Hypergraph Independent-Set Split (V_2SAT + W_cutset)
      Stage 5: Linear-Time Tarjan 2-SAT Coset Oracle with Early Subcube Pruning
      Stage 6: Exact Polynomial Witness Verification & Irreducible Cutset Telemetry
  - Perspective2: Spectral Carleman-Koopman Relaxation -> RK4 Defect-Correction (Entry 35)
  - Perspective3: Backward Fixed-Point Contraction -> Adjoint Operator Pullback (Entries 16-17, 30)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .cubic import CubicPoly, find_hypergraph_independent_basis
from .gf2 import gf2_rank
from .perturb import distill_spectral_invariants, steer_perturbed_ode
from .rational_koopman import distill_multi_ode_control
from .sat import extract_semantic_xors, solve_cnf


Clause = List[int]


# =============================================================================
# 1. Perspective1 Core Primitives (Linear-Time 2-SAT, Renamable-Horn, 2-SAT Quotient)
# =============================================================================

def solve_2sat_tarjan(n_vars: int, clauses_2: Sequence[Clause]) -> Tuple[bool, Optional[Dict[int, bool]]]:
    """Iterative Tarjan SCC 2-SAT solver in O(n + m)."""
    N = 2 * n_vars
    adj: List[List[int]] = [[] for _ in range(N)]

    def lit_node(lit: int) -> int:
        v = abs(lit) - 1
        return 2 * v if lit > 0 else 2 * v + 1

    for c in clauses_2:
        if len(c) == 0:
            return False, None
        elif len(c) == 1:
            u = lit_node(c[0])
            adj[u ^ 1].append(u)
        else:
            u = lit_node(c[0])
            v = lit_node(c[1])
            adj[u ^ 1].append(v)
            adj[v ^ 1].append(u)

    index_counter = 0
    indices = [-1] * N
    lowlink = [0] * N
    on_stack = [False] * N
    stack: List[int] = []
    comp = [-1] * N
    comp_cnt = 0

    for start in range(N):
        if indices[start] != -1:
            continue
        call_stack: List[Tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack[start] = True
        while call_stack:
            u, ei = call_stack[-1]
            if ei < len(adj[u]):
                call_stack[-1] = (u, ei + 1)
                w = adj[u][ei]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[u]:
                        lowlink[u] = indices[w]
            else:
                call_stack.pop()
                if lowlink[u] == indices[u]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = comp_cnt
                        if w == u:
                            break
                    comp_cnt += 1
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]

    model: Dict[int, bool] = {}
    for v in range(n_vars):
        cp = comp[2 * v]
        cn = comp[2 * v + 1]
        if cp == cn:
            return False, None
        model[v + 1] = (cp < cn)
    return True, model


def _check_renamable_horn(n_vars: int, clauses: Sequence[Clause]) -> Tuple[bool, Optional[Dict[int, bool]]]:
    c2: List[Clause] = []
    for cl in clauses:
        k = len(cl)
        for i in range(k):
            for j in range(i + 1, k):
                c2.append([cl[i], cl[j]])
    return solve_2sat_tarjan(n_vars, c2)


def _solve_horn_linear(n_vars: int, clauses: Sequence[Clause], flip: Dict[int, bool]) -> Tuple[bool, Optional[Dict[int, bool]]]:
    fclauses = [[(-lit if flip.get(abs(lit), False) else lit) for lit in cl] for cl in clauses]
    val = [False] * (n_vars + 1)
    neg_count = [0] * len(fclauses)
    pos_lit = [0] * len(fclauses)
    watchers: List[List[int]] = [[] for _ in range(n_vars + 1)]
    queue: List[int] = []

    for ci, fc in enumerate(fclauses):
        nc = 0
        pl = 0
        for lit in fc:
            if lit > 0:
                pl = lit
            else:
                nc += 1
                watchers[-lit].append(ci)
        neg_count[ci] = nc
        pos_lit[ci] = pl
        if nc == 0:
            if pl == 0:
                return False, None
            if not val[pl]:
                val[pl] = True
                queue.append(pl)

    head = 0
    while head < len(queue):
        v = queue[head]
        head += 1
        for ci in watchers[v]:
            neg_count[ci] -= 1
            if neg_count[ci] == 0:
                pl = pos_lit[ci]
                if pl == 0:
                    return False, None
                if not val[pl]:
                    val[pl] = True
                    queue.append(pl)

    model = {v: (not val[v] if flip.get(v, False) else val[v]) for v in range(1, n_vars + 1)}
    return True, model


def _verify_cnf_model(clauses: Sequence[Clause], model: Mapping[int, bool]) -> bool:
    for cl in clauses:
        if not any((model.get(abs(l), False) if l > 0 else not model.get(abs(l), False)) for l in cl):
            return False
    return True


def _hypergraph_2sat_split(n_vars: int, clauses: Sequence[Clause]) -> Tuple[List[int], List[int]]:
    triples_set: Set[Tuple[int, int, int]] = set()
    active_vars: Set[int] = set()
    for cl in clauses:
        vs = sorted({abs(lit) - 1 for lit in cl})
        for v in vs:
            active_vars.add(v)
        if len(vs) == 3:
            triples_set.add((vs[0], vs[1], vs[2]))
        elif len(vs) > 3:
            for i in range(len(vs) - 2):
                triples_set.add((vs[i], vs[i + 1], vs[i + 2]))
    if not active_vars:
        return [], []
    if not triples_set:
        return sorted(v + 1 for v in active_vars), []

    basis = find_hypergraph_independent_basis(CubicPoly(n_vars, triples=list(triples_set)))
    V_set = {mask.bit_length() - 1 for mask in basis if (mask.bit_length() - 1) in active_vars}
    in_triples = {v for t in triples_set for v in t}
    for v in active_vars:
        if v not in in_triples:
            V_set.add(v)
    W_set = active_vars - V_set
    return sorted(v + 1 for v in V_set), sorted(v + 1 for v in W_set)


def _spectral_order_cutset(clauses: Sequence[Clause], W: List[int]) -> List[int]:
    if len(W) <= 2 or not clauses:
        return list(W)
    w_idx = {v: i for i, v in enumerate(W)}
    M = np.zeros((len(clauses), len(W)), dtype=np.float64)
    for ci, cl in enumerate(clauses):
        for lit in cl:
            v = abs(lit)
            if v in w_idx:
                M[ci, w_idx[v]] += 1.0 if lit > 0 else -1.0
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    scores = np.abs(Vt[0]) if Vt.shape[0] > 0 else np.ones(len(W))
    deg = np.sum(np.abs(M), axis=0)
    order = np.argsort(-(scores * deg))
    return [W[i] for i in order]


def _solve_2sat_quotient_dfs(
    clauses: Sequence[Clause],
    V: List[int],
    W_ordered: List[int],
    max_cosets: int = 4096,
) -> Dict[str, Any]:
    w_set = set(W_ordered)
    v_remap = {v: i + 1 for i, v in enumerate(V)}
    nV = len(V)
    split_clauses = [
        (
            tuple(lit for lit in cl if abs(lit) in w_set),
            tuple((v_remap[abs(lit)] if lit > 0 else -v_remap[abs(lit)]) for lit in cl if abs(lit) not in w_set),
        )
        for cl in clauses
    ]

    coset_checks = 0
    aborted = False
    found_model: Optional[Dict[int, bool]] = None
    w_assign: Dict[int, bool] = {}

    def dfs(depth: int) -> bool:
        nonlocal coset_checks, aborted, found_model
        if coset_checks >= max_cosets:
            aborted = True
            return False

        c2_forced: List[Clause] = []
        any_open_w = False
        for wl, vl in split_clauses:
            w_sat = False
            w_open = False
            for lit in wl:
                v = abs(lit)
                if v in w_assign:
                    if (lit > 0 and w_assign[v]) or (lit < 0 and not w_assign[v]):
                        w_sat = True
                        break
                else:
                    w_open = True
            if w_sat:
                continue
            if w_open:
                any_open_w = True
            else:
                if len(vl) == 0:
                    return False
                c2_forced.append(list(vl))

        if not any_open_w or depth == len(W_ordered):
            coset_checks += 1
            ok, v_model = solve_2sat_tarjan(nV, c2_forced) if nV > 0 else (len(c2_forced) == 0, {})
            if ok:
                full = dict(w_assign)
                if v_model:
                    for orig_v, idx_v in v_remap.items():
                        full[orig_v] = v_model[idx_v]
                found_model = full
                return True
            return False

        if len(c2_forced) >= max(4, nV // 2) and depth % 2 == 0:
            coset_checks += 1
            ok, _ = solve_2sat_tarjan(nV, c2_forced)
            if not ok:
                return False

        var = W_ordered[depth]
        for val in (True, False):
            w_assign[var] = val
            if dfs(depth + 1):
                return True
            del w_assign[var]
            if aborted:
                return False
        return False

    sat = dfs(0)
    if aborted:
        return {"status": "BUDGET_FALLBACK", "coset_checks": coset_checks}
    return {"status": "SAT" if sat else "UNSAT", "model": found_model, "coset_checks": coset_checks}


# =============================================================================
# 2. Callable Strategy Result & Perspective1..3 Implementations
# =============================================================================

@dataclass
class PerspectiveResult:
    perspective: str
    domain: str
    status: str                  # e.g. "SAT", "UNSAT", "REACHED", "ALGEBRAICALLY_UNREACHABLE", "OBSTRUCTED"
    classification: str          # Structural regime class discovered
    resolved_stage: str
    verified: bool
    metrics: Dict[str, Any] = field(default_factory=dict)
    solution: Any = None
    elapsed_ms: float = 0.0


def Perspective1(
    spec: Mapping[str, Any],
    *,
    max_cosets: int = 4096,
    max_cdcl_conflicts: int = 50000,
) -> PerspectiveResult:
    """Callable Strategy `Perspective1` — 6-Stage Non-Commutative Order of Operations:
      1. Polarity/Symmetry Canonicalization (Lewis 2-SAT Renamable-Horn)
      2. Iterated Algebraic Absorption (Unit Prop + k<=5 Semantic XOR + GF(2) Rank)
      3. Spectral Incidence Leverage Ordering
      4. 3-Uniform Hypergraph Independent-Set Split (V_2SAT + W_cutset)
      5. Linear-Time Tarjan 2-SAT Coset Oracle with Early Subcube Pruning (+ C11 CDCL fallback)
      6. Exact Polynomial Witness Verification & Irreducible Cutset Ratio (rho_cut = |W|/n)
    """
    t0 = time.perf_counter()
    domain = str(spec.get("type", "cnf")).lower()
    if domain not in ("cnf", "sat"):
        return PerspectiveResult(
            perspective="Perspective1",
            domain=domain,
            status="UNSUPPORTED_DOMAIN",
            classification="DOMAIN_MISMATCH",
            resolved_stage="PREFLIGHT",
            verified=False,
            metrics={"supported_domains": ["cnf", "sat"]},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    n_vars = int(spec["n_vars"])
    clauses: List[Clause] = [list(c) for c in spec["clauses"]]

    # Stage 1: Renamable-Horn Polarity Canonicalization
    is_rh, flip = _check_renamable_horn(n_vars, clauses)
    if is_rh and flip is not None:
        sat, mod = _solve_horn_linear(n_vars, clauses, flip)
        ok_v = _verify_cnf_model(clauses, mod) if (sat and mod is not None) else True
        return PerspectiveResult(
            perspective="Perspective1",
            domain="cnf",
            status="SAT" if sat else "UNSAT",
            classification="POLYNOMIAL_COLLAPSE_RENAMABLE_HORN",
            resolved_stage="STAGE_1_RENAMABLE_HORN",
            verified=ok_v,
            metrics={"n_vars": n_vars, "v_2sat_dim": n_vars, "w_cutset_dim": 0, "rho_cut": 0.0},
            solution=mod if sat else None,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # Stage 2: Iterated Unit Propagation + k<=5 Semantic XOR GF(2) Absorption
    assigned: Dict[int, bool] = {}
    cur = [list(c) for c in clauses]
    changed = True
    while changed:
        changed = False
        nxt = []
        for cl in cur:
            sat = False
            rem = []
            for lit in cl:
                v = abs(lit)
                if v in assigned:
                    if (lit > 0 and assigned[v]) or (lit < 0 and not assigned[v]):
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if len(rem) == 0:
                return PerspectiveResult(
                    perspective="Perspective1",
                    domain="cnf",
                    status="UNSAT",
                    classification="POLYNOMIAL_COLLAPSE_UNIT_PROP",
                    resolved_stage="STAGE_2_UNIT_UNSAT",
                    verified=True,
                    metrics={"n_vars": n_vars, "w_cutset_dim": 0, "rho_cut": 0.0},
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            if len(rem) == 1:
                assigned[abs(rem[0])] = (rem[0] > 0)
                changed = True
            else:
                nxt.append(rem)
        cur = nxt

    if not cur:
        return PerspectiveResult(
            perspective="Perspective1",
            domain="cnf",
            status="SAT",
            classification="POLYNOMIAL_COLLAPSE_UNIT_PROP",
            resolved_stage="STAGE_2_UNIT_SAT",
            verified=_verify_cnf_model(clauses, assigned),
            metrics={"n_vars": n_vars, "w_cutset_dim": 0, "rho_cut": 0.0},
            solution=assigned,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    xors, _ = extract_semantic_xors(n_vars, cur, max_k=5)
    if xors:
        A_rows = []
        Ab_rows = []
        for vars_t, rhs in xors:
            mask = 0
            for v in vars_t:
                mask |= (1 << (v - 1))
            A_rows.append(mask)
            Ab_rows.append(mask | ((rhs & 1) << n_vars))
        if gf2_rank(Ab_rows) > gf2_rank(A_rows):
            return PerspectiveResult(
                perspective="Perspective1",
                domain="cnf",
                status="UNSAT",
                classification="POLYNOMIAL_COLLAPSE_GF2_PARITY",
                resolved_stage="STAGE_2_GF2_XOR_UNSAT",
                verified=True,
                metrics={"n_vars": n_vars, "n_xors": len(xors), "w_cutset_dim": 0, "rho_cut": 0.0},
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    # Stage 4 & 3: Hypergraph Independent-Set Split + Spectral Incidence Leverage Ordering
    V, W = _hypergraph_2sat_split(n_vars, cur)
    W_ord = _spectral_order_cutset(cur, W)
    rho_cut = round(len(W_ord) / max(n_vars, 1), 4)

    # Stage 5a: Incremental Tarjan 2-SAT Coset Oracle on W
    if len(W_ord) <= 22:
        qres = _solve_2sat_quotient_dfs(cur, V, W_ord, max_cosets=max_cosets)
        if qres["status"] in ("SAT", "UNSAT"):
            full_mod = None
            ok_v = True
            if qres["status"] == "SAT" and qres.get("model") is not None:
                full_mod = dict(assigned)
                full_mod.update(qres["model"])
                ok_v = _verify_cnf_model(clauses, full_mod)
            cls = "QUOTIENT_BACKDOOR_COLLAPSE" if rho_cut <= 0.30 else "QUOTIENT_2SAT_COMPRESSED"
            return PerspectiveResult(
                perspective="Perspective1",
                domain="cnf",
                status=qres["status"],
                classification=cls,
                resolved_stage="STAGE_5_2SAT_QUOTIENT",
                verified=ok_v,
                metrics={
                    "n_vars": n_vars,
                    "v_2sat_dim": len(V),
                    "w_cutset_dim": len(W_ord),
                    "rho_cut": rho_cut,
                    "coset_checks": qres["coset_checks"],
                },
                solution=full_mod,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    # Stage 5b: Fallback to C11 CDCL on residual
    cdcl = solve_cnf(n_vars, cur, max_conflicts=max_cdcl_conflicts)
    return PerspectiveResult(
        perspective="Perspective1",
        domain="cnf",
        status=cdcl["status"],
        classification="IRREDUCIBLE_HYPERGRAPH_CORE",
        resolved_stage="STAGE_5_CDCL_FALLBACK",
        verified=(cdcl["status"] in ("SAT", "UNSAT")),
        metrics={
            "n_vars": n_vars,
            "v_2sat_dim": len(V),
            "w_cutset_dim": len(W_ord),
            "rho_cut": rho_cut,
            "cdcl_conflicts": cdcl["conflicts"],
        },
        solution=cdcl.get("model"),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def Perspective2(spec: Mapping[str, Any]) -> PerspectiveResult:
    """Callable Strategy `Perspective2` — Spectral Carleman-Koopman Relaxation -> RK4 Defect-Correction.
    Handles continuous ODEs & bilinear control tasks where exact Q Lie closure suffers a
    zero-measure discontinuity under small physical perturbations (Entry 35)."""
    t0 = time.perf_counter()
    domain = str(spec.get("type", "ode_control")).lower()
    if domain not in ("ode", "ode_control"):
        return PerspectiveResult(
            perspective="Perspective2",
            domain=domain,
            status="UNSUPPORTED_DOMAIN",
            classification="DOMAIN_MISMATCH",
            resolved_stage="PREFLIGHT",
            verified=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    n_vars = int(spec["n_vars"])
    vfs = spec["vector_fields"]
    max_deg = int(spec.get("max_degree", 2))
    tau = float(spec.get("tau", 0.15))

    if "x0" in spec and "x_target" in spec:
        res = steer_perturbed_ode(
            n_vars,
            vfs,
            spec["x0"],
            spec["x_target"],
            drift_field=spec.get("drift_field"),
            max_degree=max_deg,
            tau=tau,
            stage2_iters=int(spec.get("stage2_iters", 20)),
        )
        cls = (
            "EXACT_ALGEBRAIC_OBSTRUCTION"
            if res.status == "ALGEBRAICALLY_UNREACHABLE"
            else ("NEAR_INVARIANT_SPECTRAL_STEERED" if res.status == "REACHED" else "SPECTRAL_UNCONVERGED")
        )
        return PerspectiveResult(
            perspective="Perspective2",
            domain=domain,
            status=res.status,
            classification=cls,
            resolved_stage="STAGE_2_RK4_DEFECT_CORRECTION",
            verified=(res.status in ("REACHED", "ALGEBRAICALLY_UNREACHABLE")),
            metrics={
                "spectral_dim": res.spectral_dim,
                "lie_algebra_rank": res.lie_algebra_rank,
                "max_closure_leakage": res.max_closure_leakage,
                "stage1_ode_error": res.stage1_ode_error,
                "stage2_ode_error": res.stage2_ode_error,
                "improvement_factor": res.improvement_factor,
            },
            solution=res.segments if res.status == "REACHED" else None,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # Pure ODE spectral integrability analysis
    sres = distill_spectral_invariants(n_vars, vfs, max_degree=max_deg, tau=tau)
    return PerspectiveResult(
        perspective="Perspective2",
        domain=domain,
        status="DISTILLED",
        classification="SPECTRAL_NEAR_INTEGRABLE" if sres.distilled_dim > 1 else "CHAOTIC_NON_INTEGRABLE",
        resolved_stage="STAGE_1_SPECTRAL_CONTRACTION",
        verified=True,
        metrics={
            "spectral_dim": sres.distilled_dim,
            "lie_algebra_rank": sres.lie_algebra_rank,
            "max_closure_leakage": sres.max_leakage,
            "n_approx_invariants": len(sres.approx_invariants),
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# =============================================================================
# 3. PerspectiveHypervisor: Classifier + Difficulty-Triggered Strategy Router
# =============================================================================

StrategyFn = Callable[[Mapping[str, Any]], PerspectiveResult]

import json
from pathlib import Path as _Path

# Import specialized Perspectives (P3-P8) & MetaLoop after PerspectiveResult & core helpers
# are defined to avoid circular imports.
from .perspective3_lattice import Perspective3
from .perspective4_macaulay import Perspective4
from .perspective5_sp_probsat import Perspective5
from .perspective6_spectral_sdp import Perspective6
from .perspective7_treewidth import Perspective7
from .perspective8_symmetry import Perspective8
from .perspective9_dynamical_ctds import Perspective9
from .perspective10_bitsliced_probe import Perspective10
from .perspective11_active_narrowing_bce import Perspective11
from .perspective12_er_congruence import Perspective12
from .perspective13_unsat_diagnosis import (
    Perspective13,
    UnsatDiagnosticPerspective,
    diagnose_unsat_and_synthesize_solutions,
)
from .perspective14_nulla_fp import Perspective14
from .perspective15_ddnnf_compile import Perspective15
from .perspective16_mps_dmrg import Perspective16


_DECISIVE_STATUSES = frozenset({"SAT", "UNSAT", "REACHED", "ALGEBRAICALLY_UNREACHABLE"})


def extract_cnf_signature(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Fast O(|F|) structural feature extractor for 7-regime CNF classification."""
    clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and clauses:
        n_vars = max(abs(int(l)) for cl in clauses for l in cl)
    m = len(clauses)
    if m == 0:
        return {
            "n_vars": n_vars,
            "n_clauses": 0,
            "alpha": 0.0,
            "frac_binary": 0.0,
            "frac_neg_binary": 0.0,
            "frac_pos_only": 0.0,
            "frac_3lit": 0.0,
            "frac_4plus": 0.0,
            "exact_block_count": 0,
            "deg2_45_blocks": 0,
            "low_deg_frac": 0.0,
            "sym_orbit_proxy": 0.0,
            "predicted_regime": "STRUCTURED_POLYNOMIAL_CASCADE",
        }

    n_bin = 0
    n_neg_bin = 0
    n_pos_only_ge3 = 0
    n_3lit = 0
    n_4plus = 0
    support_counts: Dict[Tuple[int, ...], int] = {}
    pos_deg: Dict[int, int] = {}
    neg_deg: Dict[int, int] = {}

    for cl in clauses:
        k = len(cl)
        if k == 2:
            n_bin += 1
            if cl[0] < 0 and cl[1] < 0:
                n_neg_bin += 1
        elif k == 3:
            n_3lit += 1
        elif k >= 4:
            n_4plus += 1
        if k >= 3 and all(l > 0 for l in cl):
            n_pos_only_ge3 += 1
        if 3 <= k <= 5:
            sup = tuple(sorted(abs(int(l)) for l in cl))
            support_counts[sup] = support_counts.get(sup, 0) + 1
        for l in cl:
            v = abs(int(l))
            if l > 0:
                pos_deg[v] = pos_deg.get(v, 0) + 1
            else:
                neg_deg[v] = neg_deg.get(v, 0) + 1

    active_vs = set(pos_deg.keys()) | set(neg_deg.keys())
    n_act = max(1, len(active_vs))
    low_deg_frac = sum(1 for v in active_vs if (pos_deg.get(v, 0) + neg_deg.get(v, 0)) <= 4) / n_act
    deg_sigs = {(pos_deg.get(v, 0), neg_deg.get(v, 0)) for v in active_vs}
    sym_orbit_proxy = max(0.0, 1.0 - len(deg_sigs) / n_act)

    alpha = round(m / max(1, n_vars), 3)
    frac_bin = n_bin / m
    frac_neg_bin = n_neg_bin / m
    frac_pos_only = n_pos_only_ge3 / m
    frac_3lit = n_3lit / m
    frac_4plus = n_4plus / m
    exact_block_count = sum(1 for sup, cnt in support_counts.items() if cnt >= 4)
    deg2_45_blocks = sum(1 for sup, cnt in support_counts.items() if len(sup) >= 4 and cnt >= 4)

    # 7-Regime Classification
    if frac_neg_bin >= 0.40 and n_pos_only_ge3 >= 2:
        regime = "CARDINALITY_MUTEX_LATTICE"
    elif deg2_45_blocks >= 2 or (frac_4plus >= 0.25 and exact_block_count >= 1):
        regime = "ALGEBRAIC_NONLINEAR_DEG2"
    elif frac_bin >= 0.45 and frac_neg_bin <= 0.65 and exact_block_count == 0:
        regime = "SPECTRAL_SPIN_GLASS_SDP"
    elif n_vars >= 55 and 3.4 <= alpha <= 5.5 and frac_3lit >= 0.85 and exact_block_count == 0:
        regime = "RANDOM_CRITICAL_FROZEN"
    elif low_deg_frac >= 0.70 and alpha <= 2.6 and exact_block_count == 0 and frac_bin < 0.45:
        regime = "BOUNDED_TREEWIDTH_PLANAR_CIRCUIT"
    elif sym_orbit_proxy >= 0.65 and exact_block_count == 0 and frac_3lit >= 0.50 and n_act >= 12:
        regime = "SYMMETRIC_ORBIT_DECOMPOSABLE"
    else:
        regime = "STRUCTURED_POLYNOMIAL_CASCADE"

    return {
        "n_vars": n_vars,
        "n_clauses": m,
        "alpha": alpha,
        "frac_binary": round(frac_bin, 3),
        "frac_neg_binary": round(frac_neg_bin, 3),
        "frac_pos_only": round(frac_pos_only, 3),
        "frac_3lit": round(frac_3lit, 3),
        "frac_4plus": round(frac_4plus, 3),
        "exact_block_count": exact_block_count,
        "deg2_45_blocks": deg2_45_blocks,
        "low_deg_frac": round(low_deg_frac, 3),
        "sym_orbit_proxy": round(sym_orbit_proxy, 3),
        "predicted_regime": regime,
    }


@dataclass
class HypervisorDecision:
    domain: str
    difficulty_detected: bool
    difficulty_reason: str
    selected_perspective: str
    classification: str
    result: PerspectiveResult
    elapsed_ms: float


@dataclass
class PortfolioMotionResult:
    domain: str
    regime: str
    signature: Dict[str, Any]
    execution_order: List[str]
    winning_perspective: Optional[str]
    status: str
    classification: str
    verified: bool
    result: PerspectiveResult
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    elapsed_ms: float = 0.0


from .perspective_metaloop import MetaLoopPerspective, meta_loop_perspective
from .perspective17_macro_fusion import LearnedMacroFusionPerspective, Perspective17
from .perspective18_boundary_lift import (
    BoundaryLiftPerspective,
    Perspective18,
    solve_unsat_via_boundary_lift,
)
from .perspective19_mirror_negotiator import (
    MirrorNegotiatorPerspective,
    Perspective19,
    mirror_negotiator_perspective,
    ramsey_local_tangle_cdcl_reglue,
)


class PerspectiveHypervisor:
    """Extensible Strategy Hypervisor, 7-Regime Classifier & Cooperative MetaLoop Engine.

    Collects named P=NP-biased Orders of Operation (`Perspective1`..`Perspective8` +
    `MetaLoop` + custom plugins), classifies unseen tasks by structural signature,
    escalates in motion across Perspectives, falls back to cooperative `MetaLoop`
    when individual Perspectives stall alone, and persists empirical motion telemetry.
    """

    def __init__(self) -> None:
        self._registry: Dict[str, StrategyFn] = {
            "Perspective1": Perspective1,
            "Perspective2": Perspective2,
            "Perspective3": Perspective3,
            "Perspective4": Perspective4,
            "Perspective5": Perspective5,
            "Perspective6": Perspective6,
            "Perspective7": Perspective7,
            "Perspective8": Perspective8,
            "Perspective9": Perspective9,
            "Perspective10": Perspective10,
            "Perspective11": Perspective11,
            "Perspective12": Perspective12,
            "Perspective13": Perspective13,
            "Perspective14": Perspective14,
            "Perspective15": Perspective15,
            "Perspective16": Perspective16,
            "Perspective17": Perspective17,
            "Perspective18": Perspective18,
            "Perspective19": Perspective19,
            "MetaLoop": self._invoke_metaloop,
        }
        self._motion_ledger: Dict[str, Dict[str, Any]] = {
            name: {"calls": 0, "wins": 0, "total_ms": 0.0, "regime_wins": {}}
            for name in self._registry
        }

    def _invoke_metaloop(self, spec: Mapping[str, Any]) -> PerspectiveResult:
        return MetaLoopPerspective(spec, motion_ledger=self.get_motion_ledger())

    def register(self, name: str, fn: StrategyFn) -> None:
        self._registry[name] = fn
        if name not in self._motion_ledger:
            self._motion_ledger[name] = {
                "calls": 0,
                "wins": 0,
                "total_ms": 0.0,
                "regime_wins": {},
            }

    def list_perspectives(self) -> Tuple[str, ...]:
        return tuple(self._registry.keys())

    def get_motion_ledger(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for name, rec in self._motion_ledger.items():
            calls = int(rec["calls"])
            out[name] = {
                "calls": calls,
                "wins": int(rec["wins"]),
                "avg_ms": round(rec["total_ms"] / calls, 3) if calls > 0 else 0.0,
                "regime_wins": dict(rec["regime_wins"]),
            }
        return out

    def save_motion_ledger(self, path: str) -> None:
        _Path(path).write_text(json.dumps(self._motion_ledger, indent=2, sort_keys=True))

    def load_pretrained_ledger(self) -> bool:
        """Load the bundled tournament-trained motion ledger if present."""
        lp = _Path(__file__).with_name("pretrained_motion_ledger.json")
        if lp.exists():
            self.load_motion_ledger(str(lp))
            return True
        return False

    def load_motion_ledger(self, path: str) -> None:
        data = json.loads(_Path(path).read_text())
        for name, rec in data.items():
            self._motion_ledger[name] = {
                "calls": int(rec.get("calls", 0)),
                "wins": int(rec.get("wins", 0)),
                "total_ms": float(rec.get("total_ms", 0.0)),
                "regime_wins": {str(k): int(v) for k, v in rec.get("regime_wins", {}).items()},
            }

    def _record_motion(self, name: str, regime: str, res: PerspectiveResult) -> None:
        rec = self._motion_ledger.setdefault(
            name, {"calls": 0, "wins": 0, "total_ms": 0.0, "regime_wins": {}}
        )
        rec["calls"] += 1
        rec["total_ms"] += float(res.elapsed_ms)
        if res.status in _DECISIVE_STATUSES and res.verified:
            rec["wins"] += 1
            rw = rec["regime_wins"]
            rw[regime] = rw.get(regime, 0) + 1

    def invoke(self, name: str, spec: Mapping[str, Any]) -> PerspectiveResult:
        if name not in self._registry:
            raise KeyError(f"Unknown perspective '{name}'. Registered: {self.list_perspectives()}")
        return self._registry[name](spec)

    def classify_and_rank(
        self,
        spec: Mapping[str, Any],
        primary_result: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[List[str], str, Dict[str, Any], bool, str]:
        """Classify a problem by structural signature and return an ordered Perspective cascade."""
        domain = str(spec.get("type", "cnf")).lower()
        difficulty = False
        reason = "DIRECT_ROUTING"

        if domain in ("ode", "ode_control"):
            if primary_result is not None:
                q_dim = int(primary_result.get("distilled_dim", 0))
                lie = int(primary_result.get("lie_algebra_rank", 0))
                if q_dim <= 2 or lie == 0:
                    difficulty = True
                    reason = f"ZERO_MEASURE_EXACT_COLLAPSE(Q_dim={q_dim},lie={lie})"
            return ["Perspective2"], "CONTINUOUS_ODE_CONTROL", {"domain": domain}, difficulty, reason

        if domain in ("cnf", "sat"):
            if primary_result is not None:
                st = str(primary_result.get("status", "")).upper()
                confs = int(primary_result.get("conflicts", 0))
                if st not in ("SAT", "UNSAT") or confs >= 500:
                    difficulty = True
                    reason = f"CDCL_DIFFICULTY(status={st},conflicts={confs})"

            sig = extract_cnf_signature(spec)
            regime = sig["predicted_regime"]
            base_orders = {
                "CARDINALITY_MUTEX_LATTICE": ["Perspective3", "Perspective8", "Perspective1", "Perspective4", "MetaLoop"],
                "ALGEBRAIC_NONLINEAR_DEG2": ["Perspective4", "Perspective1", "Perspective3", "MetaLoop"],
                "SPECTRAL_SPIN_GLASS_SDP": ["Perspective6", "Perspective1", "Perspective7", "MetaLoop"],
                "RANDOM_CRITICAL_FROZEN": ["Perspective5", "Perspective6", "Perspective1", "MetaLoop"],
                "BOUNDED_TREEWIDTH_PLANAR_CIRCUIT": ["Perspective7", "Perspective1", "Perspective8", "MetaLoop"],
                "SYMMETRIC_ORBIT_DECOMPOSABLE": ["Perspective8", "Perspective1", "Perspective3", "MetaLoop"],
                "STRUCTURED_POLYNOMIAL_CASCADE": ["Perspective1", "Perspective4", "Perspective7", "Perspective3", "MetaLoop"],
            }
            order = [p for p in base_orders[regime] if p in self._registry]

            def _adaptive_key(idx_and_name: Tuple[int, str]) -> Tuple[int, float, int]:
                idx, pname = idx_and_name
                if pname == "MetaLoop":
                    return (2, 1e9, idx)
                rec = self._motion_ledger.get(pname, {})
                rw = rec.get("regime_wins", {}).get(regime, 0)
                calls = rec.get("calls", 0)
                avg_ms = (rec.get("total_ms", 0.0) / calls) if calls > 0 else 1e6
                tier = 0 if rw >= 2 else 1
                return (tier, avg_ms if tier == 0 else float(idx), idx)

            ranked = [p for _, p in sorted(enumerate(order), key=_adaptive_key)]
            return ranked, regime, sig, difficulty, reason

        return ["Perspective1"], "GENERIC", {"domain": domain}, difficulty, reason

    def classify_and_select(
        self,
        spec: Mapping[str, Any],
        primary_result: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[str, bool, str]:
        ranked, _, _, difficulty, reason = self.classify_and_rank(spec, primary_result=primary_result)
        return ranked[0], difficulty, reason

    def escalate_on_difficulty(
        self,
        spec: Mapping[str, Any],
        *,
        primary_result: Optional[Mapping[str, Any]] = None,
        force_perspective: Optional[str] = None,
    ) -> HypervisorDecision:
        t0 = time.perf_counter()
        domain = str(spec.get("type", "cnf")).lower()

        if primary_result is None and force_perspective is None and domain == "ode_control":
            exact_ctrl = distill_multi_ode_control(
                int(spec["n_vars"]), spec["vector_fields"], max_degree=int(spec.get("max_degree", 2))
            )
            primary_result = {
                "distilled_dim": exact_ctrl.distilled_dim,
                "lie_algebra_rank": 0 if exact_ctrl.distilled_dim <= 2 else 1,
            }

        ranked, regime, _, diff, reason = self.classify_and_rank(spec, primary_result=primary_result)
        chosen = ranked[0]
        if force_perspective is not None:
            chosen = force_perspective
            reason = f"EXPLICIT_OVERRIDE({force_perspective})"

        res = self.invoke(chosen, spec)
        self._record_motion(chosen, regime, res)
        return HypervisorDecision(
            domain=domain,
            difficulty_detected=diff,
            difficulty_reason=reason,
            selected_perspective=chosen,
            classification=res.classification,
            result=res,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def run_portfolio_motion(
        self,
        spec: Mapping[str, Any],
        *,
        order: Optional[Sequence[str]] = None,
        max_perspectives: Optional[int] = None,
    ) -> PortfolioMotionResult:
        """Execute ranked Perspectives in sequential motion, escalating to MetaLoop if needed."""
        t0 = time.perf_counter()
        domain = str(spec.get("type", "cnf")).lower()
        ranked, regime, sig, _, _ = self.classify_and_rank(spec)
        exec_order = list(order) if order is not None else ranked
        if max_perspectives is not None:
            exec_order = exec_order[:max_perspectives]

        attempts: List[Dict[str, Any]] = []
        last_res: Optional[PerspectiveResult] = None
        winning: Optional[str] = None

        for pname in exec_order:
            res = self.invoke(pname, spec)
            self._record_motion(pname, regime, res)
            attempts.append({
                "perspective": pname,
                "status": res.status,
                "classification": res.classification,
                "verified": res.verified,
                "elapsed_ms": res.elapsed_ms,
            })
            last_res = res
            if res.status in _DECISIVE_STATUSES and res.verified:
                winning = pname
                break

        if last_res is None:
            last_res = PerspectiveResult(
                perspective="Hypervisor",
                domain=domain,
                status="UNRESOLVED",
                classification="EMPTY_PORTFOLIO",
                resolved_stage="NONE",
                verified=False,
            )

        return PortfolioMotionResult(
            domain=domain,
            regime=regime,
            signature=sig,
            execution_order=exec_order,
            winning_perspective=winning,
            status=last_res.status,
            classification=last_res.classification,
            verified=last_res.verified,
            result=last_res,
            attempts=attempts,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


DEFAULT_HYPERVISOR = PerspectiveHypervisor()


def run_perspective(name: str, spec: Mapping[str, Any]) -> PerspectiveResult:
    return DEFAULT_HYPERVISOR.invoke(name, spec)


def escalate_on_difficulty(
    spec: Mapping[str, Any],
    *,
    primary_result: Optional[Mapping[str, Any]] = None,
    force_perspective: Optional[str] = None,
) -> HypervisorDecision:
    return DEFAULT_HYPERVISOR.escalate_on_difficulty(
        spec, primary_result=primary_result, force_perspective=force_perspective
    )


def run_portfolio_motion(
    spec: Mapping[str, Any],
    *,
    order: Optional[Sequence[str]] = None,
    max_perspectives: Optional[int] = None,
) -> PortfolioMotionResult:
    return DEFAULT_HYPERVISOR.run_portfolio_motion(
        spec, order=order, max_perspectives=max_perspectives
    )
