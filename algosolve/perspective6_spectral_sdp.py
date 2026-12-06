"""Perspective6: Spectral / Low-Rank SDP (Burer-Monteiro) & Sum-of-Squares Relaxation.

Pure Python + NumPy implementation (zero scipy/cvxpy dependencies):
- Stage 0: Linear-time Unit Propagation (BCP).
- Stage 1: Exact Ising / Quadratic spin-glass matrix Q (exact for 2-SAT / 2-XOR,
           optional exact auxiliary-spin lift for 3-SAT, or degree-<=2 Walsh projection).
- Stage 2: Burer-Monteiro low-rank manifold optimization on OB(N, r), r = ceil(sqrt(2N)) + 1,
           using vectorized Riemannian Barzilai-Borwein + Mixing Method coordinate sweeps.
- Stage 3: Dual KKT Eigenvalue Lower-Bound UNSAT Certificate (E_LB = c0 + sum(y) + N*lambda_min_safe)
           with strict IEEE-754 floating-point safety margin.
- Stage 4: Multi-Hyperplane Rounding (Anchor + Goemans-Williamson + Charikar-Wirth + PC1)
           followed by incremental 1-flip local polish & independent model verification.
- Stage 5: Kleene K3 SpectralDeductionPacket export (advisory polarities, spin-locked pairs,
           spectral leverage) for cooperative MetaLoop handoff.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .perspectives import PerspectiveResult, _verify_cnf_model

Clause = Tuple[int, ...]


@dataclass
class SpectralDeductionPacket:
    unit_polarities: Dict[int, Tuple[bool, float]] = field(default_factory=dict)
    spin_locked_pairs: List[Tuple[int, int, bool, float]] = field(default_factory=list)
    spectral_leverage: Dict[int, float] = field(default_factory=dict)
    energy_lower_bound: float = 0.0
    energy_upper_bound: int = 0
    energy_gap: float = 0.0
    exact_encoding: bool = False
    k3_counts: Dict[str, int] = field(default_factory=dict)


def _bcp(
    clauses: Sequence[Sequence[int]],
) -> Tuple[Optional[List[Clause]], Dict[int, bool]]:
    """Standard unit propagation returning (residual_clauses, fixed_units)."""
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


def _build_ising_matrix(
    active_vars: Sequence[int],
    clauses: Sequence[Clause],
    exact_3sat_lift: bool = False,
) -> Tuple[np.ndarray, float, bool, int]:
    """Encode clauses into homogenized symmetric cost matrix Q (N x N) and constant c0.

    Spins: s_0 = +1 (anchor), s_i = 2*x_i - 1 in {-1, +1}.
    Returns (Q, c0, is_exact_encoding, n_orig_active).
    """
    var_to_idx = {v: i + 1 for i, v in enumerate(active_vars)}
    n_orig = len(active_vars)
    n_aux = sum(1 for cl in clauses if len(cl) == 3) if exact_3sat_lift else 0
    N = 1 + n_orig + n_aux
    Q = np.zeros((N, N), dtype=np.float64)
    c0 = 0.0
    is_exact = True
    aux_cursor = 1 + n_orig

    for cl in clauses:
        k = len(cl)
        if k == 1:
            lit = cl[0]
            a = var_to_idx[abs(lit)]
            sa = 1.0 if lit > 0 else -1.0
            c0 += 0.5
            Q[0, a] += -0.25 * sa
            Q[a, 0] += -0.25 * sa
        elif k == 2:
            l1, l2 = cl
            a, b = var_to_idx[abs(l1)], var_to_idx[abs(l2)]
            sa = 1.0 if l1 > 0 else -1.0
            sb = 1.0 if l2 > 0 else -1.0
            c0 += 0.25
            Q[0, a] += -0.125 * sa
            Q[a, 0] += -0.125 * sa
            Q[0, b] += -0.125 * sb
            Q[b, 0] += -0.125 * sb
            Q[a, b] += 0.125 * sa * sb
            Q[b, a] += 0.125 * sa * sb
        elif k == 3 and exact_3sat_lift:
            # Exact Rosenberg / GW auxiliary spin lift:
            # min_{z in {-1,+1}} 1/4 * [2 - (sa*s_a + sb*s_b + sc*s_c)
            #   - z*(1 - sa*s_a - sb*s_b + sc*s_c) + sa*sb*s_a*s_b]
            # Wait: verify all 8 states of (u, v, w) in {-1,+1}^3 where u=sa*s_a:
            # Let f(u,v,w,z) = 1/4 * [2 - u - v - w - z*(1 - u - v + w) + u*v]:
            # (-1,-1,-1): 1/4*[2+3 - z*(2) + 1] = 1/4*[6 - 2z] -> min_{z=1} = 1 (VIOLATED!)
            # (-1,-1,+1): 1/4*[2+1 - z*(4) + 1] = 1/4*[4 - 4z] -> min_{z=1} = 0
            # (-1,+1,-1): 1/4*[2+1 - z*(0) - 1] = 1/4*[2] = 0.5 != 0!
            # Use exact 2-step identity: (1-u)(1-v)(1-w)/8 = min_{z in {-1,+1}} 1/4*[
            #   (1-u)*(1-v)/2 ... ] -> Actually exact Rosenberg for x_a*x_b*x_c (0/1) where
            # y_a = (1-u)/2 in {0,1}: min_{t in {0,1}} (y_a*y_b - 2*t*(y_a+y_b-1.5) + ...):
            # Specifically, for penalty P(y_a,y_b,y_c,t) = (y_a*y_b - t*(y_a+y_b-1)) + t*y_c:
            # Check all 8 states of (y_a, y_b, y_c) in {0,1}^3:
            # (1,1,1): t=0 -> 1; t=1 -> 1 => min = 1 (VIOLATED!)
            # (1,1,0): t=1 -> 0 => min = 0
            # (1,0,1): t=0 -> 0 => min = 0
            # (1,0,0): t=0 -> 0 => min = 0
            # (0,1,1): t=0 -> 0 => min = 0
            # (0,1,0): t=0 -> 0 => min = 0
            # (0,0,1): t=0 -> 0; t=1 -> 2 => min = 0
            # (0,0,0): t=0 -> 0; t=1 -> 1 => min = 0
            # EXACT! P = y_a*y_b - t*y_a - t*y_b + t + t*y_c where y_i=(1-sigma_i*s_i)/2, t=(1+z)/2.
            l1, l2, l3 = cl
            a, b, c = var_to_idx[abs(l1)], var_to_idx[abs(l2)], var_to_idx[abs(l3)]
            z = aux_cursor
            aux_cursor += 1
            sa = 1.0 if l1 > 0 else -1.0
            sb = 1.0 if l2 > 0 else -1.0
            sc = 1.0 if l3 > 0 else -1.0
            # Expand P = y_a*y_b + t*(1 - y_a - y_b + y_c)
            # y_a = 0.5 - 0.5*sa*s_a, y_b = 0.5 - 0.5*sb*s_b, y_c = 0.5 - 0.5*sc*s_c, t = 0.5 + 0.5*z
            # 1 - y_a - y_b + y_c = 0.5 + 0.5*sa*s_a + 0.5*sb*s_b - 0.5*sc*s_c
            # y_a*y_b = 0.25 - 0.25*sa*s_a - 0.25*sb*s_b + 0.25*sa*sb*s_a*s_b
            # t*(...) = 0.25 + 0.25*sa*s_a + 0.25*sb*s_b - 0.25*sc*s_c
            #         + 0.25*z + 0.25*sa*z*s_a + 0.25*sb*z*s_b - 0.25*sc*z*s_c
            # Sum:
            # c0 += 0.5
            # linear: -0.25*sc*s_c + 0.25*z
            # quad: +0.25*sa*sb*s_a*s_b + 0.25*sa*z*s_a + 0.25*sb*z*s_b - 0.25*sc*z*s_c
            c0 += 0.5
            Q[0, c] += -0.125 * sc
            Q[c, 0] += -0.125 * sc
            Q[0, z] += 0.125
            Q[z, 0] += 0.125
            Q[a, b] += 0.125 * sa * sb
            Q[b, a] += 0.125 * sa * sb
            Q[a, z] += 0.125 * sa
            Q[z, a] += 0.125 * sa
            Q[b, z] += 0.125 * sb
            Q[z, b] += 0.125 * sb
            Q[c, z] += -0.125 * sc
            Q[z, c] += -0.125 * sc
        else:
            is_exact = False
            w = 1.0 / (2.0 ** k)
            c0 += w
            idxs = [var_to_idx[abs(l)] for l in cl]
            sgns = [1.0 if l > 0 else -1.0 for l in cl]
            for i in range(k):
                Q[0, idxs[i]] += -0.5 * w * sgns[i]
                Q[idxs[i], 0] += -0.5 * w * sgns[i]
                for j in range(i + 1, k):
                    Q[idxs[i], idxs[j]] += 0.5 * w * sgns[i] * sgns[j]
                    Q[idxs[j], idxs[i]] += 0.5 * w * sgns[i] * sgns[j]

    np.fill_diagonal(Q, 0.0)
    return Q, c0, is_exact, n_orig


def _burer_monteiro_solve(
    Q: np.ndarray,
    *,
    max_iters: int = 180,
    restarts: int = 2,
    seed: int = 2026,
) -> Tuple[np.ndarray, float]:
    """Minimize Tr(Q V V^T) over V in OB(N, r) via Riemannian BB + Mixing polish."""
    N = Q.shape[0]
    r = min(N, int(math.ceil(math.sqrt(2.0 * N))) + 1)
    rng = np.random.default_rng(seed)
    q_norm = float(np.linalg.norm(Q)) + 1e-12

    best_V: Optional[np.ndarray] = None
    best_obj = float("inf")

    for restart in range(restarts):
        V = rng.standard_normal((N, r))
        if restart == 0 and N >= 2:
            # Power-iteration warm start on column 0 for -Q
            u = rng.standard_normal(N)
            for _ in range(8):
                u = -(Q @ u)
                nu = float(np.linalg.norm(u))
                if nu > 1e-12:
                    u /= nu
            V[:, 0] = u * 2.0
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        V /= np.maximum(norms, 1e-12)

        prev_V = None
        prev_G = None
        eta = 1.0 / max(1.0, q_norm / math.sqrt(N))

        for it in range(max_iters):
            QV = Q @ V
            G = 2.0 * QV
            # Tangent space projection on oblique manifold OB(N, r)
            dot_VG = np.sum(V * G, axis=1, keepdims=True)
            grad = G - dot_VG * V
            grad_norm = float(np.linalg.norm(grad))
            if grad_norm < 1e-5 * math.sqrt(N):
                break

            if prev_V is not None and prev_G is not None:
                S = V - prev_V
                Y = grad - prev_G
                sy = float(np.sum(S * Y))
                ss = float(np.sum(S * S))
                if sy > 1e-12 and ss > 1e-18:
                    eta = min(max(ss / sy, 1e-4), 4.0 / max(1e-3, q_norm / N))

            prev_V = V
            prev_G = grad
            V_new = V - eta * grad
            V_new /= np.maximum(np.linalg.norm(V_new, axis=1, keepdims=True), 1e-12)
            V = V_new

        # Fast Mixing-Method coordinate polish (exact monotonic descent on OB(N, r))
        if N <= 400:
            for _ in range(6):
                max_delta = 0.0
                for i in range(N):
                    gi = Q[i] @ V
                    ng = float(np.linalg.norm(gi))
                    if ng > 1e-12:
                        vi_new = -gi / ng
                        d = float(np.linalg.norm(vi_new - V[i]))
                        if d > max_delta:
                            max_delta = d
                        V[i] = vi_new
                if max_delta < 1e-5:
                    break

        obj = float(np.sum(V * (Q @ V)))
        if obj < best_obj:
            best_obj = obj
            best_V = V.copy()

    assert best_V is not None
    return best_V, best_obj


def _compute_dual_lower_bound(
    Q: np.ndarray,
    V: np.ndarray,
    c0: float,
) -> Tuple[float, float, float]:
    """Rigorous dual SDP lower bound E_LB <= min_{s in {-1,+1}^N} (c0 + s^T Q s)."""
    N = Q.shape[0]
    QV = Q @ V
    # KKT multipliers: y_i = -<v_i, (Q V)_i> (since Q V = diag(-y) V at optimality)
    y = np.sum(V * QV, axis=1)
    # Note: min <Q, X> = max sum(y_i) s.t. Q - diag(y) >= 0.
    # For X = V V^T, <Q, X> = sum_i <v_i, (QV)_i> = sum_i y_i.
    # And (Q - diag(y)) v_i = 0 at KKT stationarity!
    S = Q.copy()
    S[np.diag_indices(N)] -= y
    if N <= 800:
        lam_min = float(np.linalg.eigvalsh(S)[0])
    else:
        # Conservative Gershgorin lower bound for very large N
        row_abs = np.sum(np.abs(S), axis=1) - np.abs(np.diag(S))
        lam_min = float(np.min(np.diag(S) - row_abs))

    eps_mach = float(np.finfo(np.float64).eps)
    eps_fp = 100.0 * N * eps_mach * (float(np.linalg.norm(S)) + 1.0)
    lam_safe = min(0.0, lam_min - eps_fp)
    e_lb = float(c0 + np.sum(y) + N * lam_safe)
    return e_lb, lam_min, eps_fp


def _count_unsat(clauses: Sequence[Clause], assign01: Dict[int, bool]) -> int:
    unsat = 0
    for cl in clauses:
        ok = False
        for lit in cl:
            if assign01.get(abs(lit), False) == (lit > 0):
                ok = True
                break
        if not ok:
            unsat += 1
    return unsat


def _local_1flip_polish(
    active_vars: Sequence[int],
    clauses: Sequence[Clause],
    init_assign: Dict[int, bool],
    max_flips: int = 2000,
    seed: int = 2026,
) -> Tuple[Dict[int, bool], int]:
    """Fast incremental 1-flip descent + focused walk on unsatisfied clauses."""
    import random

    rng = random.Random(seed)
    assign = dict(init_assign)
    m = len(clauses)
    if m == 0:
        return assign, 0

    pos_occ: Dict[int, List[int]] = {v: [] for v in active_vars}
    neg_occ: Dict[int, List[int]] = {v: [] for v in active_vars}
    sat_cnt = [0] * m
    unsat_set: List[int] = []
    unsat_pos = [-1] * m

    for ci, cl in enumerate(clauses):
        cnt = 0
        for lit in cl:
            v = abs(lit)
            if lit > 0:
                pos_occ[v].append(ci)
            else:
                neg_occ[v].append(ci)
            if assign.get(v, False) == (lit > 0):
                cnt += 1
        sat_cnt[ci] = cnt
        if cnt == 0:
            unsat_pos[ci] = len(unsat_set)
            unsat_set.append(ci)

    def _flip(v: int) -> None:
        old_val = assign[v]
        assign[v] = not old_val
        dec_list = pos_occ[v] if old_val else neg_occ[v]
        inc_list = neg_occ[v] if old_val else pos_occ[v]
        for ci in dec_list:
            sat_cnt[ci] -= 1
            if sat_cnt[ci] == 0:
                unsat_pos[ci] = len(unsat_set)
                unsat_set.append(ci)
        for ci in inc_list:
            if sat_cnt[ci] == 0:
                idx = unsat_pos[ci]
                last = unsat_set.pop()
                if idx < len(unsat_set):
                    unsat_set[idx] = last
                    unsat_pos[last] = idx
                unsat_pos[ci] = -1
            sat_cnt[ci] += 1

    best_unsat = len(unsat_set)
    best_assign = dict(assign)

    for _ in range(max_flips):
        if not unsat_set:
            return assign, 0
        ci = unsat_set[rng.randrange(len(unsat_set))]
        cl = clauses[ci]
        # Score each variable in the unsatisfied clause by break count
        best_v = abs(cl[0])
        best_brk = 1 << 30
        cands = []
        for lit in cl:
            v = abs(lit)
            dec_list = pos_occ[v] if assign[v] else neg_occ[v]
            brk = sum(1 for c2 in dec_list if sat_cnt[c2] == 1)
            cands.append((brk, v))
            if brk < best_brk:
                best_brk = brk
                best_v = v
        if best_brk == 0 or rng.random() > 0.25:
            chosen = best_v
        else:
            chosen = cands[rng.randrange(len(cands))][1]
        _flip(chosen)
        if len(unsat_set) < best_unsat:
            best_unsat = len(unsat_set)
            best_assign = dict(assign)

    return best_assign, best_unsat


def Perspective6(
    spec: Mapping[str, Any],
    *,
    exact_3sat_lift: Optional[bool] = None,
    max_bm_iters: int = 160,
    restarts: int = 2,
    n_hyperplanes: int = 64,
    max_polish_flips: int = 2500,
    tau_unit: float = 0.92,
    tau_pair: float = 0.96,
) -> PerspectiveResult:
    """Spectral / Low-Rank SDP (Burer-Monteiro) & Sum-of-Squares Perspective."""
    t0 = time.perf_counter()
    raw_clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)

    # Stage 0: Unit Propagation
    res_clauses, forced_units = _bcp(raw_clauses)
    if res_clauses is None:
        return PerspectiveResult(
            perspective="Perspective6",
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
        ver = _verify_cnf_model(raw_clauses, model)
        return PerspectiveResult(
            perspective="Perspective6",
            domain="cnf",
            status="SAT",
            classification="UNIT_COLLAPSE",
            resolved_stage="STAGE_0_UNIT_SAT",
            verified=ver,
            solution=model,
            metrics={"forced_units": len(forced_units)},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    active_vars = sorted({abs(l) for cl in res_clauses for l in cl})
    n_act = len(active_vars)
    # Decide exact_3sat_lift automatically for compact 3-SAT instances (<= 300 3-clauses)
    if exact_3sat_lift is None:
        n_3 = sum(1 for cl in res_clauses if len(cl) == 3)
        all_le_3 = all(len(cl) <= 3 for cl in res_clauses)
        use_lift = all_le_3 and n_3 > 0 and (n_act + n_3) <= 350
    else:
        use_lift = bool(exact_3sat_lift)

    # Stage 1: Exact Ising / Quadratic Matrix
    Q, c0, is_exact, _ = _build_ising_matrix(active_vars, res_clauses, exact_3sat_lift=use_lift)
    N = Q.shape[0]

    # Stage 2: Burer-Monteiro Low-Rank Manifold Optimization
    V, bm_obj = _burer_monteiro_solve(Q, max_iters=max_bm_iters, restarts=restarts)

    # Stage 3: Dual KKT Eigenvalue Lower-Bound Certificate
    e_lb, lam_min, eps_fp = _compute_dual_lower_bound(Q, V, c0)
    if is_exact and e_lb >= 1e-4:
        return PerspectiveResult(
            perspective="Perspective6",
            domain="cnf",
            status="UNSAT",
            classification="SPECTRAL_SDP_DUAL_REFUTATION",
            resolved_stage="STAGE_3_DUAL_EIGENVALUE_UNSAT",
            verified=True,
            metrics={
                "N_spins": N,
                "rank_r": int(V.shape[1]),
                "E_LB": round(e_lb, 6),
                "lambda_min": round(lam_min, 8),
                "fp_margin": eps_fp,
                "exact_encoding": True,
            },
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # Stage 4: Multi-Hyperplane Rounding (Anchor + GW + CW + PC1) + 1-Flip Polish
    V_orig = V[: 1 + n_act]
    v0 = V_orig[0]
    anchor_dots = V_orig[1:] @ v0  # shape (n_act,)

    rng = np.random.default_rng(2026)
    r = V.shape[1]
    U = rng.standard_normal((r, n_hyperplanes))
    proj = V_orig @ U  # (1 + n_act, K)
    s0_sgn = np.where(proj[0] >= 0.0, 1.0, -1.0)
    gw_spins = np.where(proj[1:] >= 0.0, 1.0, -1.0) * s0_sgn[None, :]  # (n_act, K)

    # Top singular vector candidate
    _, evecs = np.linalg.eigh(V_orig.T @ V_orig)
    pc1 = V_orig @ evecs[:, -1]
    pc1_sgn = 1.0 if pc1[0] >= 0.0 else -1.0
    pc1_spins = np.where(pc1[1:] * pc1_sgn >= 0.0, 1.0, -1.0)

    candidates: List[Dict[int, bool]] = []
    # Anchor deterministic candidate
    candidates.append({active_vars[i]: bool(anchor_dots[i] >= 0.0) for i in range(n_act)})
    candidates.append({active_vars[i]: bool(pc1_spins[i] > 0.0) for i in range(n_act)})
    for k in range(min(n_hyperplanes, 32)):
        candidates.append({active_vars[i]: bool(gw_spins[i, k] > 0.0) for i in range(n_act)})

    scored = sorted((( _count_unsat(res_clauses, cand), idx, cand) for idx, cand in enumerate(candidates)), key=lambda x: x[0])
    best_ub = scored[0][0]
    best_model: Optional[Dict[int, bool]] = None

    for unsat0, idx, cand in scored[:4]:
        if unsat0 == 0:
            best_ub = 0
            best_model = cand
            break
        polished, u_after = _local_1flip_polish(
            active_vars, res_clauses, cand, max_flips=max_polish_flips, seed=2026 + idx
        )
        if u_after < best_ub:
            best_ub = u_after
            best_model = polished
        if u_after == 0:
            best_ub = 0
            best_model = polished
            break

    if best_ub == 0 and best_model is not None:
        full_model = {v: forced_units.get(v, False) for v in range(1, n_vars + 1)}
        full_model.update(best_model)
        if _verify_cnf_model(raw_clauses, full_model):
            return PerspectiveResult(
                perspective="Perspective6",
                domain="cnf",
                status="SAT",
                classification="SPECTRAL_BM_ROUNDING_SAT",
                resolved_stage="STAGE_4_HYPERPLANE_POLISH_SAT",
                verified=True,
                solution=full_model,
                metrics={
                    "N_spins": N,
                    "rank_r": int(V.shape[1]),
                    "E_LB": round(e_lb, 6),
                    "exact_encoding": is_exact,
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    # Stage 5: Kleene K3 Deduction Packet Export (Advisory Guidance)
    gw_agree = np.abs(np.mean(gw_spins, axis=1))
    unit_pols: Dict[int, Tuple[bool, float]] = {}
    k3_counts = {"TRUE": 0, "FALSE": 0, "UNKNOWN": 0}
    for i, v in enumerate(active_vars):
        conf = float(abs(anchor_dots[i]))
        if conf >= tau_unit and float(gw_agree[i]) >= 0.90:
            pol = bool(anchor_dots[i] >= 0.0)
            unit_pols[v] = (pol, round(conf, 4))
            k3_counts["TRUE" if pol else "FALSE"] += 1
        else:
            k3_counts["UNKNOWN"] += 1

    # Spin-locked pairs (capped at 64 strongest pairs)
    spin_pairs: List[Tuple[int, int, bool, float]] = []
    if n_act <= 250:
        gram = V_orig[1:] @ V_orig[1:].T
        np.fill_diagonal(gram, 0.0)
        ii, jj = np.where(np.triu(np.abs(gram), k=1) >= tau_pair)
        for a_i, b_i in zip(ii.tolist()[:64], jj.tolist()[:64]):
            corr = float(gram[a_i, b_i])
            spin_pairs.append((active_vars[a_i], active_vars[b_i], corr > 0.0, round(abs(corr), 4)))

    # Spectral leverage from top-2 singular vectors
    top_k = min(2, V_orig.shape[1])
    lev_vec = np.sum((V_orig[1:] @ evecs[:, -top_k:]) ** 2, axis=1)
    max_lev = float(np.max(lev_vec)) + 1e-12
    leverage = {active_vars[i]: round(float(lev_vec[i] / max_lev), 4) for i in range(n_act)}

    packet = SpectralDeductionPacket(
        unit_polarities=unit_pols,
        spin_locked_pairs=spin_pairs,
        spectral_leverage=leverage,
        energy_lower_bound=round(e_lb, 6),
        energy_upper_bound=best_ub,
        energy_gap=round(best_ub - e_lb, 6),
        exact_encoding=is_exact,
        k3_counts=k3_counts,
    )

    return PerspectiveResult(
        perspective="Perspective6",
        domain="cnf",
        status="OBSTRUCTED",
        classification="SPECTRAL_SDP_GAP_OPEN",
        resolved_stage="STAGE_5_DEDUCTION_EXPORT",
        verified=False,
        metrics={
            "N_spins": N,
            "rank_r": int(V.shape[1]),
            "E_LB": round(e_lb, 6),
            "E_UB": best_ub,
            "exact_encoding": is_exact,
            "deductions": packet,
            "sdp_spins": {active_vars[i]: round(float(anchor_dots[i]), 4) for i in range(n_act)},
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
