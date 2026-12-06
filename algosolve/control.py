"""
algosolve.control — Closed-Loop Bilinear Continuous-Time Nonlinear Control Synthesis.

Closes the loop on `distill_multi_ode_control`:
  1. Computes exact Q Lie-algebra controllability rank dim Lie({L_a}) via iterated commutators.
  2. Certifies algebraic reachability / unreachability via shared exact conservation laws.
  3. Synthesizes piecewise-constant control schedules u(t) steering g(x0) -> g(x_target)
     on the distilled Carleman-Koopman manifold via matrix-exponential optimization, and
     independently verifies trajectories by RK4 integration of the true nonlinear ODE.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .rational_koopman import (
    MultiODEControlResult,
    QPoly,
    distill_multi_ode_control,
    q_matmul,
    q_rref_nullspace,
    qpoly_eval,
)


def _expm_pade(A: np.ndarray) -> np.ndarray:
    """Scaling-and-squaring [6/6] Padé matrix exponential in pure NumPy (zero SciPy dependency)."""
    norm = float(np.linalg.norm(A, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 1) if norm > 0.5 else 0
    As = A / (2.0 ** s)
    n = A.shape[0]
    I = np.eye(n, dtype=np.float64)
    A2 = As @ As
    A4 = A2 @ A2
    A6 = A4 @ A2
    c = (1.0, 0.5, 5.0 / 44.0, 1.0 / 66.0, 1.0 / 792.0, 1.0 / 15840.0, 1.0 / 665280.0)
    U = As @ (c[1] * I + c[3] * A2 + c[5] * A4)
    V = c[0] * I + c[2] * A2 + c[4] * A4 + c[6] * A6
    X = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        X = X @ X
    return X


def compute_lie_algebra_rank(
    L_list: Sequence[List[List[Fraction]]],
    max_depth: int = 4,
) -> int:
    """Compute the exact Q-dimension of Lie({L_a}) via iterated commutators [A, B] = AB - BA."""
    if not L_list:
        return 0
    d = len(L_list[0])
    if d == 0:
        return 0

    def flatten(M: List[List[Fraction]]) -> List[Fraction]:
        return [M[i][j] for i in range(d) for j in range(d)]

    def commutator(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
        AB = q_matmul(A, B)
        BA = q_matmul(B, A)
        return [[AB[i][j] - BA[i][j] for j in range(d)] for i in range(d)]

    def rank_of(vecs: List[List[Fraction]]) -> int:
        if not vecs:
            return 0
        # Transpose so columns are vecs; rank = ncols - nullity
        ncols = len(vecs)
        nrows = len(vecs[0])
        rows = [[vecs[c][r] for c in range(ncols)] for r in range(nrows)]
        nul = len(q_rref_nullspace(rows, ncols))
        return ncols - nul

    basis_mats: List[List[List[Fraction]]] = []
    basis_flat: List[List[Fraction]] = []
    for M in L_list:
        f = flatten(M)
        if any(v != 0 for v in f):
            if rank_of(basis_flat + [f]) > len(basis_flat):
                basis_mats.append(M)
                basis_flat.append(f)

    frontier = list(basis_mats)
    for _ in range(max_depth):
        new_frontier: List[List[List[Fraction]]] = []
        for A in frontier:
            for B in basis_mats:
                C = commutator(A, B)
                fc = flatten(C)
                if any(v != 0 for v in fc):
                    if rank_of(basis_flat + [fc]) > len(basis_flat):
                        basis_mats.append(C)
                        basis_flat.append(fc)
                        new_frontier.append(C)
        if not new_frontier:
            break
        frontier = new_frontier
    return len(basis_mats)


def check_algebraic_reachability(
    ctrl: MultiODEControlResult,
    x0: Sequence[Fraction],
    x_target: Sequence[Fraction],
) -> Tuple[bool, List[Tuple[QPoly, Fraction, Fraction]]]:
    """Check whether x0 and x_target lie on the same level set of all discovered shared invariants."""
    violations: List[Tuple[QPoly, Fraction, Fraction]] = []
    for inv in ctrl.shared_invariants:
        v0 = qpoly_eval(inv, x0)
        vt = qpoly_eval(inv, x_target)
        if v0 != vt:
            violations.append((inv, v0, vt))
    return len(violations) == 0, violations


@dataclass
class BilinearSteeringResult:
    status: str  # "REACHED" | "ALGEBRAICALLY_UNREACHABLE" | "NOT_CONVERGED"
    reachable_algebraically: bool
    lie_algebra_rank: int
    segments: Tuple[Tuple[float, Tuple[float, ...]], ...]  # (dt, (u_0, u_1, ...))
    koopman_error: float
    ode_verified_error: float | None
    elapsed_ms: float


def _eval_vf_float(vf: Sequence[QPoly], x: np.ndarray) -> np.ndarray:
    out = np.zeros(len(vf), dtype=np.float64)
    for i, poly in enumerate(vf):
        s = 0.0
        for mon, coeff in poly.items():
            term = float(coeff)
            for xi, ei in zip(x, mon):
                if ei:
                    term *= xi ** ei
            s += term
        out[i] = s
    return out


def _rk4_simulate_piecewise(
    vfs: Sequence[Sequence[QPoly]],
    x0: np.ndarray,
    segments: Sequence[Tuple[float, Sequence[float]]],
    substeps: int = 200,
) -> np.ndarray:
    x = x0.astype(np.float64).copy()
    for dt_total, u_vec in segments:
        h = dt_total / substeps

        def rhs(st: np.ndarray) -> np.ndarray:
            acc = np.zeros_like(st)
            for uk, vf in zip(u_vec, vfs):
                if uk != 0.0:
                    acc += uk * _eval_vf_float(vf, st)
            return acc

        for _ in range(substeps):
            k1 = rhs(x)
            k2 = rhs(x + 0.5 * h * k1)
            k3 = rhs(x + 0.5 * h * k2)
            k4 = rhs(x + h * k3)
            x += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


def steer_bilinear_ode(
    n_vars: int,
    vector_fields: Mapping[str, Sequence[QPoly]],
    x0: Sequence[Fraction],
    x_target: Sequence[Fraction],
    *,
    drift_field: str | None = None,
    max_degree: int = 2,
    n_segments: int = 4,
    dt_per_segment: float = 0.5,
    max_iters: int = 250,
    tol: float = 1e-9,
) -> BilinearSteeringResult:
    """Distill the exact bilinear Carleman-Koopman manifold, certify algebraic reachability,
    synthesize piecewise-constant controls u(t) steering g(x0) -> g(x_target), and verify on
    the true nonlinear ODE via RK4."""
    t0 = time.perf_counter()
    ctrl = distill_multi_ode_control(n_vars, vector_fields, max_degree=max_degree)
    ok_alg, _ = check_algebraic_reachability(ctrl, x0, x_target)
    lie_rank = compute_lie_algebra_rank(ctrl.L)

    if not ok_alg:
        return BilinearSteeringResult(
            status="ALGEBRAICALLY_UNREACHABLE",
            reachable_algebraically=False,
            lie_algebra_rank=lie_rank,
            segments=(),
            koopman_error=float("inf"),
            ode_verified_error=None,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    names = ctrl.field_names
    n_fields = len(names)
    drift_idx = names.index(drift_field) if drift_field is not None else -1
    ctrl_indices = [i for i in range(n_fields) if i != drift_idx]
    n_ctrl = len(ctrl_indices)

    L_np = [np.array([[float(v) for v in row] for row in La], dtype=np.float64) for La in ctrl.L]
    g0 = np.array([float(qpoly_eval(p, x0)) for p in ctrl.basis_polys], dtype=np.float64)
    gt = np.array([float(qpoly_eval(p, x_target)) for p in ctrl.basis_polys], dtype=np.float64)

    def forward_g(u_flat: np.ndarray) -> np.ndarray:
        U = u_flat.reshape(n_segments, n_ctrl)
        g = g0.copy()
        for s in range(n_segments):
            A = np.zeros_like(L_np[0])
            if drift_idx >= 0:
                A += L_np[drift_idx]
            for ci, fi in enumerate(ctrl_indices):
                A += U[s, ci] * L_np[fi]
            g = _expm_pade(dt_per_segment * A) @ g
        return g

    # Multi-start damped Gauss-Newton / Levenberg-Marquardt (escapes antipodal SO(3) traps!)
    rng = np.random.default_rng(7)
    eps = 1e-6
    best_u = np.zeros(n_segments * n_ctrl, dtype=np.float64)
    best_err = float("inf")

    for restart in range(4):
        if restart == 0:
            u = rng.uniform(-0.5, 0.5, size=n_segments * n_ctrl)
        elif restart == 1:
            # Antipodal hemisphere escape seed: constant pi-rotation pulse
            pulse = math.pi / max(n_segments * dt_per_segment, 1e-3)
            u = np.full(n_segments * n_ctrl, pulse, dtype=np.float64) + rng.uniform(-0.2, 0.2, size=n_segments * n_ctrl)
        else:
            scale = (0.5, 1.2, 1.8, 2.4)[restart]
            u = rng.uniform(-scale, scale, size=n_segments * n_ctrl)
        lam_lm = 1e-3
        cur_best_err = float(np.linalg.norm(forward_g(u) - gt))
        if cur_best_err < best_err:
            best_err = cur_best_err
            best_u = u.copy()
        for _ in range(max_iters):
            if best_err < tol:
                break
            res = forward_g(u) - gt
            err = float(np.linalg.norm(res))
            n_p = len(u)
            J = np.zeros((len(g0), n_p), dtype=np.float64)
            for p in range(n_p):
                du = np.zeros(n_p, dtype=np.float64)
                du[p] = eps
                J[:, p] = (forward_g(u + du) - res - gt) / eps
            JTJ = J.T @ J + lam_lm * np.eye(n_p)
            step = -np.linalg.solve(JTJ, J.T @ res)
            u_try = u + step
            err_try = float(np.linalg.norm(forward_g(u_try) - gt))
            if err_try < err:
                u = u_try
                lam_lm = max(lam_lm * 0.5, 1e-9)
                if err_try < best_err:
                    best_err = err_try
                    best_u = u_try.copy()
            else:
                lam_lm = min(lam_lm * 5.0, 1e4)
        if best_err < 1e-6:
            break

    # Assemble full per-field control schedule and verify on the TRUE nonlinear ODE via RK4!
    U_best = best_u.reshape(n_segments, n_ctrl)
    segs: List[Tuple[float, Tuple[float, ...]]] = []
    for s in range(n_segments):
        full_u = [0.0] * n_fields
        if drift_idx >= 0:
            full_u[drift_idx] = 1.0
        for ci, fi in enumerate(ctrl_indices):
            full_u[fi] = float(U_best[s, ci])
        segs.append((dt_per_segment, tuple(full_u)))

    vfs_ordered = [vector_fields[name] for name in names]
    x_end = _rk4_simulate_piecewise(vfs_ordered, np.array([float(v) for v in x0]), segs, substeps=500)
    g_end_ode = np.array([
        sum(float(c) * math.prod(x_end[i] ** e for i, e in enumerate(m) if e) for m, c in poly.items())
        for poly in ctrl.basis_polys
    ])
    ode_err = float(np.linalg.norm(g_end_ode - gt))

    return BilinearSteeringResult(
        status="REACHED" if best_err < 1e-6 else "NOT_CONVERGED",
        reachable_algebraically=True,
        lie_algebra_rank=lie_rank,
        segments=tuple(segs),
        koopman_error=best_err,
        ode_verified_error=ode_err,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
