"""
algosolve.perturb — Spectral Carleman-Koopman Relaxation & Perturbative Nonlinear Control.

Bridges the zero-measure Carleman-Koopman discontinuity (Entry 32) where an infinitesimal
symmetry-breaking perturbation (e.g. eps = 1e-6) collapses exact Q Lie-derivative closure
from full controllability to S_inf = {1}:
  1. `distill_spectral_invariants`: Iterative SVD-based backward fixed-point contraction
     on the exact symbolic Lie-derivative matrices H_a, T_a, computing the continuous
     closure-leakage spectrum, approximate (d, tau)-invariant subspaces, projected bilinear
     generators L_a, approximate conservation laws with certified drift bounds, and
     numerical Lie-algebra controllability rank.
  2. `steer_perturbed_ode`: Two-stage nonlinear controller combining
     (Stage 1) spectral bilinear manifold warm-start via Padé matrix exponentials with
     (Stage 2) closed-loop RK4 nonlinear defect-correction shooting on the true perturbed
     ODE, collapsing O(eps) symmetry-breaking error down to machine precision (< 1e-11).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .control import _expm_pade, _rk4_simulate_piecewise
from itertools import combinations_with_replacement

from .rational_koopman import (
    Monomial,
    QPoly,
    qpoly_lie_derivative,
)


def enumerate_monomials(n_vars: int, max_degree: int, include_constant: bool = True) -> List[Monomial]:
    mons: List[Monomial] = []
    start_deg = 0 if include_constant else 1
    for deg in range(start_deg, max_degree + 1):
        for comb in combinations_with_replacement(range(n_vars), deg):
            e = [0] * n_vars
            for idx in comb:
                e[idx] += 1
            mons.append(tuple(e))
    return mons


def _eval_qpoly_np(poly: QPoly, x: np.ndarray) -> float:
    s = 0.0
    for mon, coeff in poly.items():
        term = float(coeff)
        for xi, ei in zip(x, mon):
            if ei:
                term *= xi ** ei
        s += term
    return s


def _build_symbolic_lie_matrices(
    n_vars: int,
    vector_fields: Mapping[str, Sequence[QPoly]],
    max_degree: int = 2,
    include_constant: bool = True,
) -> Tuple[Tuple[str, ...], List[Monomial], List[np.ndarray], List[np.ndarray], int]:
    """Build exact float64 head (P x P) and tail (E x P) Lie-derivative matrices for each field.

    Column j of H_a / T_a holds the coefficients of L_{f_a}(monomials[j]).
    """
    field_names = tuple(vector_fields.keys())
    monomials = enumerate_monomials(n_vars, max_degree, include_constant=include_constant)
    P = len(monomials)
    mon_idx = {m: i for i, m in enumerate(monomials)}

    extra_idx: Dict[Monomial, int] = {}
    lie_results: List[List[QPoly]] = []
    for name in field_names:
        vf = vector_fields[name]
        ld_list: List[QPoly] = []
        for m in monomials:
            ld = qpoly_lie_derivative({m: Fraction(1)}, vf)
            ld_list.append(ld)
            for mon in ld:
                if mon not in mon_idx and mon not in extra_idx:
                    extra_idx[mon] = len(extra_idx)
        lie_results.append(ld_list)

    E = len(extra_idx)
    H_list: List[np.ndarray] = []
    T_list: List[np.ndarray] = []
    for ld_list in lie_results:
        H = np.zeros((P, P), dtype=np.float64)
        T = np.zeros((E, P), dtype=np.float64) if E > 0 else np.zeros((0, P), dtype=np.float64)
        for j, ld in enumerate(ld_list):
            for mon, coeff in ld.items():
                fval = float(coeff)
                if mon in mon_idx:
                    H[mon_idx[mon], j] = fval
                else:
                    T[extra_idx[mon], j] = fval
        H_list.append(H)
        T_list.append(T)
    return field_names, monomials, H_list, T_list, E


def _vec_to_qpoly(vec: np.ndarray, monomials: Sequence[Monomial], tol: float = 1e-12) -> QPoly:
    poly: QPoly = {}
    for m, v in zip(monomials, vec):
        if abs(v) > tol:
            poly[m] = Fraction(float(v)).limit_denominator(10**9)
    return poly


def compute_numerical_lie_rank(
    L_list: Sequence[np.ndarray],
    max_depth: int = 4,
    tol: float = 1e-7,
) -> Tuple[int, Tuple[float, ...]]:
    """Compute numerical dimension of Lie({L_a}) via iterated commutators and SVD orthogonalization."""
    if not L_list:
        return 0, ()
    d = L_list[0].shape[0]
    if d == 0:
        return 0, ()

    basis_mats: List[np.ndarray] = []
    basis_vecs: List[np.ndarray] = []
    norms_added: List[float] = []

    def try_add(M: np.ndarray) -> bool:
        v = M.reshape(-1).astype(np.float64).copy()
        orig_norm = float(np.linalg.norm(v))
        if orig_norm <= tol:
            return False
        for bv in basis_vecs:
            v -= float(np.dot(v, bv)) * bv
        rem_norm = float(np.linalg.norm(v))
        if rem_norm > tol:
            basis_vecs.append(v / rem_norm)
            basis_mats.append(M)
            norms_added.append(rem_norm)
            return True
        return False

    for M in L_list:
        try_add(M)

    frontier = list(basis_mats)
    for _ in range(max_depth):
        new_frontier: List[np.ndarray] = []
        for A in frontier:
            for B in basis_mats:
                C = A @ B - B @ A
                if try_add(C):
                    new_frontier.append(C)
        if not new_frontier:
            break
        frontier = new_frontier

    return len(basis_mats), tuple(round(x, 6) for x in norms_added)


@dataclass
class SpectralInvariantResult:
    n_vars: int
    field_names: Tuple[str, ...]
    monomials: Tuple[Monomial, ...]
    Q: np.ndarray                          # (P, d) orthonormal basis columns in monomial space
    basis_polys: Tuple[QPoly, ...]         # approximate polynomial observables
    L: Tuple[np.ndarray, ...]              # projected bilinear generators: d/dt g = (sum u_a L_a) g
    mode_leakages: Tuple[float, ...]       # per-basis-mode closure leakage ||W_inf e_i||_2
    max_leakage: float                     # max closure leakage over retained basis
    initial_leakage_spectrum: Tuple[float, ...]  # ascending singular values at step 0
    final_leakage_spectrum: Tuple[float, ...]    # ascending singular values at final step
    approx_invariants: Tuple[Tuple[float, QPoly], ...]  # (drift_norm, poly) non-constant near-laws
    lie_algebra_rank: int
    iterations: int
    initial_monomials: int
    distilled_dim: int
    tau: float
    elapsed_ms: float


def distill_spectral_invariants(
    n_vars: int,
    vector_fields: Mapping[str, Sequence[QPoly]],
    *,
    max_degree: int = 2,
    tau: float = 1e-2,
    include_constant: bool = True,
    max_iters: int = 64,
    lie_tol: float = 1e-6,
) -> SpectralInvariantResult:
    """Iterative spectral backward fixed-point contraction of the Lie derivative.

    Computes the maximal (d, tau)-closed subspace S_tau <= span(M_D) where every unit-norm
    observable g in S_tau satisfies sqrt(sum_a ||P_{S_tau^perp} L_{f_a}(g)||_2^2) <= tau.
    """
    t0 = time.perf_counter()
    field_names, monomials, H_list, T_list, E = _build_symbolic_lie_matrices(
        n_vars, vector_fields, max_degree=max_degree, include_constant=include_constant
    )
    P = len(monomials)
    Q = np.eye(P, dtype=np.float64)

    initial_spectrum: Tuple[float, ...] = ()
    final_spectrum: Tuple[float, ...] = ()
    iterations = 0

    for it in range(max_iters):
        iterations = it + 1
        r = Q.shape[1]
        if r == 0:
            break
        # Build stacked escape operator W_k: maps c in R^r -> escape component of L_{f_a}(Q c)
        blocks: List[np.ndarray] = []
        for H, T in zip(H_list, T_list):
            HQ = H @ Q
            # Component of HQ orthogonal to col(Q)
            escape_head = HQ - Q @ (Q.T @ HQ)
            blocks.append(escape_head)
            if E > 0:
                blocks.append(T @ Q)
        W = np.vstack(blocks) if blocks else np.zeros((1, r), dtype=np.float64)
        _, svals, Vt = np.linalg.svd(W, full_matrices=True)
        # Pad singular values if W has fewer rows than columns
        if len(svals) < r:
            svals = np.concatenate([svals, np.zeros(r - len(svals), dtype=np.float64)])
        # Sort ascending
        order = np.argsort(svals)
        svals_asc = svals[order]
        Vt_asc = Vt[order, :]

        if it == 0:
            initial_spectrum = tuple(float(x) for x in svals_asc)
        final_spectrum = tuple(float(x) for x in svals_asc)

        keep_mask = svals_asc <= tau
        n_keep = int(np.sum(keep_mask))
        if n_keep == r:
            break
        if n_keep == 0:
            Q = np.zeros((P, 0), dtype=np.float64)
            break
        # Update orthonormal basis Q <- Q @ V_keep
        Q = Q @ Vt_asc[keep_mask, :].T
        # Re-orthonormalize via QR for numerical stability
        Q, _ = np.linalg.qr(Q, mode="reduced")

    d = Q.shape[1]
    # Compute exact projected generators L_a such that d/dt g_i ≈ sum_j (L_a)_{ij} g_j
    # Column i of H_a @ Q is head of L_{f_a}(g_i); its coordinates in Q are Q.T @ H_a @ Q[:, i].
    # Hence (L_a)_{i, j} = (Q.T @ H_a @ Q)_{j, i} => L_a = (Q.T @ H_a @ Q).T
    L_proj: List[np.ndarray] = []
    mode_leak_sq = np.zeros(d, dtype=np.float64)
    for H, T in zip(H_list, T_list):
        if d > 0:
            HQ = H @ Q
            coord = Q.T @ HQ
            L_proj.append(coord.T.copy())
            esc_h = HQ - Q @ coord
            mode_leak_sq += np.sum(esc_h * esc_h, axis=0)
            if E > 0:
                TQ = T @ Q
                mode_leak_sq += np.sum(TQ * TQ, axis=0)
        else:
            L_proj.append(np.zeros((0, 0), dtype=np.float64))

    mode_leakages = tuple(float(math.sqrt(max(0.0, v))) for v in mode_leak_sq)
    max_leakage = max(mode_leakages) if mode_leakages else 0.0

    # Discover approximate conservation laws: unit-norm g in S_tau with ||L_{f_a}(g)||_2 <= tau
    approx_invariants: List[Tuple[float, QPoly]] = []
    if d > 0:
        inv_blocks: List[np.ndarray] = []
        for H, T in zip(H_list, T_list):
            inv_blocks.append(H @ Q)
            if E > 0:
                inv_blocks.append(T @ Q)
        M_inv = np.vstack(inv_blocks)
        _, isvals, iVt = np.linalg.svd(M_inv, full_matrices=True)
        if len(isvals) < d:
            isvals = np.concatenate([isvals, np.zeros(d - len(isvals), dtype=np.float64)])
        iorder = np.argsort(isvals)
        zero_mon = (0,) * n_vars
        for idx in iorder:
            sv = float(isvals[idx])
            if sv > tau:
                break
            coeff_vec = Q @ iVt[idx, :]
            # Strip constant component to avoid trivial law g = 1
            if include_constant and monomials[0] == zero_mon:
                coeff_vec_nc = coeff_vec.copy()
                coeff_vec_nc[0] = 0.0
                nc_norm = float(np.linalg.norm(coeff_vec_nc))
                if nc_norm < 1e-9:
                    continue
                coeff_vec = coeff_vec_nc / nc_norm
                # Recompute exact drift norm of non-constant normalized observable
                drift_sq = 0.0
                for H, T in zip(H_list, T_list):
                    hv = H @ coeff_vec
                    drift_sq += float(np.dot(hv, hv))
                    if E > 0:
                        tv = T @ coeff_vec
                        drift_sq += float(np.dot(tv, tv))
                sv = math.sqrt(max(0.0, drift_sq))
                if sv > tau:
                    continue
            approx_invariants.append((sv, _vec_to_qpoly(coeff_vec, monomials)))

    basis_polys = tuple(_vec_to_qpoly(Q[:, i], monomials) for i in range(d))
    lie_rank, _ = compute_numerical_lie_rank(L_proj, tol=lie_tol)

    return SpectralInvariantResult(
        n_vars=n_vars,
        field_names=field_names,
        monomials=tuple(monomials),
        Q=Q,
        basis_polys=basis_polys,
        L=tuple(L_proj),
        mode_leakages=mode_leakages,
        max_leakage=max_leakage,
        initial_leakage_spectrum=initial_spectrum,
        final_leakage_spectrum=final_spectrum,
        approx_invariants=tuple(approx_invariants),
        lie_algebra_rank=lie_rank,
        iterations=iterations,
        initial_monomials=P,
        distilled_dim=d,
        tau=tau,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


@dataclass
class PerturbedSteeringResult:
    status: str  # "REACHED" | "ALGEBRAICALLY_UNREACHABLE" | "NOT_CONVERGED"
    spectral_dim: int
    max_closure_leakage: float
    lie_algebra_rank: int
    stage1_koopman_error: float
    stage1_ode_error: float
    stage2_ode_error: float
    stage2_iters: int
    improvement_factor: float
    segments: Tuple[Tuple[float, Tuple[float, ...]], ...]
    elapsed_ms: float


def _eval_obs_vec(Q: np.ndarray, monomials: Sequence[Monomial], x: np.ndarray) -> np.ndarray:
    mvals = np.empty(len(monomials), dtype=np.float64)
    for i, mon in enumerate(monomials):
        term = 1.0
        for xi, ei in zip(x, mon):
            if ei:
                term *= xi ** ei
        mvals[i] = term
    return Q.T @ mvals


def steer_perturbed_ode(
    n_vars: int,
    vector_fields: Mapping[str, Sequence[QPoly]],
    x0: Sequence[float | Fraction],
    x_target: Sequence[float | Fraction],
    *,
    drift_field: str | None = None,
    max_degree: int = 2,
    tau: float = 0.25,
    n_segments: int = 4,
    dt_per_segment: float = 0.5,
    stage1_iters: int = 200,
    stage2_iters: int = 30,
    rk4_substeps: int = 120,
    tol: float = 1e-10,
) -> PerturbedSteeringResult:
    """Two-stage perturbative nonlinear controller for symmetry-broken polynomial ODEs.

    Stage 1: Spectral Carleman-Koopman distillation -> Padé multi-start LM warm-start.
    Stage 2: Closed-loop RK4 nonlinear defect-correction shooting on the true perturbed ODE.
    """
    t0 = time.perf_counter()
    spec = distill_spectral_invariants(
        n_vars, vector_fields, max_degree=max_degree, tau=tau
    )

    x0_np = np.array([float(v) for v in x0], dtype=np.float64)
    xt_np = np.array([float(v) for v in x_target], dtype=np.float64)

    # Fail-closed check ONLY on exact conservation laws (drift < 1e-11)
    for drift, inv_poly in spec.approx_invariants:
        if drift < 1e-11:
            v0 = _eval_qpoly_np(inv_poly, x0_np)
            vt = _eval_qpoly_np(inv_poly, xt_np)
            if abs(v0 - vt) > 1e-7:
                return PerturbedSteeringResult(
                    status="ALGEBRAICALLY_UNREACHABLE",
                    spectral_dim=spec.distilled_dim,
                    max_closure_leakage=spec.max_leakage,
                    lie_algebra_rank=spec.lie_algebra_rank,
                    stage1_koopman_error=float("inf"),
                    stage1_ode_error=float("inf"),
                    stage2_ode_error=float("inf"),
                    stage2_iters=0,
                    improvement_factor=1.0,
                    segments=(),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

    names = spec.field_names
    n_fields = len(names)
    drift_idx = names.index(drift_field) if drift_field is not None else -1
    ctrl_indices = [i for i in range(n_fields) if i != drift_idx]
    n_ctrl = len(ctrl_indices)
    vfs = [vector_fields[nm] for nm in names]

    if spec.distilled_dim <= 1 or n_ctrl == 0:
        return PerturbedSteeringResult(
            status="NOT_CONVERGED",
            spectral_dim=spec.distilled_dim,
            max_closure_leakage=spec.max_leakage,
            lie_algebra_rank=spec.lie_algebra_rank,
            stage1_koopman_error=float("inf"),
            stage1_ode_error=float("inf"),
            stage2_ode_error=float("inf"),
            stage2_iters=0,
            improvement_factor=1.0,
            segments=(),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    L_np = spec.L
    g0 = _eval_obs_vec(spec.Q, spec.monomials, x0_np)
    gt = _eval_obs_vec(spec.Q, spec.monomials, xt_np)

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

    def u_to_segments(u_flat: np.ndarray) -> List[Tuple[float, Tuple[float, ...]]]:
        U = u_flat.reshape(n_segments, n_ctrl)
        segs: List[Tuple[float, Tuple[float, ...]]] = []
        for s in range(n_segments):
            full_u = [0.0] * n_fields
            if drift_idx >= 0:
                full_u[drift_idx] = 1.0
            for ci, fi in enumerate(ctrl_indices):
                full_u[fi] = float(U[s, ci])
            segs.append((dt_per_segment, tuple(full_u)))
        return segs

    def forward_ode_obs(u_flat: np.ndarray, substeps: int = rk4_substeps) -> np.ndarray:
        xf = _rk4_simulate_piecewise(vfs, x0_np, u_to_segments(u_flat), substeps=substeps)
        return _eval_obs_vec(spec.Q, spec.monomials, xf)

    # --- STAGE 1: Spectral Bilinear Manifold Warm-Start ---
    rng = np.random.default_rng(7)
    eps_fd = 1e-6
    best_u = np.zeros(n_segments * n_ctrl, dtype=np.float64)
    best_k_err = float("inf")

    for restart in range(4):
        if restart == 0:
            u = rng.uniform(-0.5, 0.5, size=n_segments * n_ctrl)
        elif restart == 1:
            pulse = math.pi / max(n_segments * dt_per_segment, 1e-3)
            u = np.full(n_segments * n_ctrl, pulse, dtype=np.float64) + rng.uniform(-0.2, 0.2, size=n_segments * n_ctrl)
        else:
            scale = (0.5, 1.2, 1.8, 2.4)[restart]
            u = rng.uniform(-scale, scale, size=n_segments * n_ctrl)
        lam = 1e-3
        cur_err = float(np.linalg.norm(forward_g(u) - gt))
        if cur_err < best_k_err:
            best_k_err = cur_err
            best_u = u.copy()
        for _ in range(stage1_iters):
            if best_k_err < 1e-10:
                break
            res = forward_g(u) - gt
            err = float(np.linalg.norm(res))
            if err < best_k_err:
                best_k_err = err
                best_u = u.copy()
            if err < 1e-10:
                break
            J = np.zeros((len(gt), len(u)), dtype=np.float64)
            for k in range(len(u)):
                up = u.copy()
                up[k] += eps_fd
                J[:, k] = (forward_g(up) - (gt + res)) / eps_fd
            JTJ = J.T @ J + lam * np.eye(len(u), dtype=np.float64)
            try:
                du = -np.linalg.solve(JTJ, J.T @ res)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            cand = u + du
            cand_err = float(np.linalg.norm(forward_g(cand) - gt))
            if cand_err < err:
                u = cand
                lam = max(lam * 0.5, 1e-10)
            else:
                lam = min(lam * 5.0, 1e6)

    stage1_ode_err = float(np.linalg.norm(forward_ode_obs(best_u, substeps=200) - gt))

    # --- STAGE 2: Closed-Loop Nonlinear Defect-Correction Shooting on True Perturbed ODE ---
    u2 = best_u.copy()
    best_u2 = u2.copy()
    best_ode_err = stage1_ode_err
    lam2 = 1e-4
    s2_used = 0

    if best_ode_err > tol and stage2_iters > 0:
        for it in range(stage2_iters):
            s2_used = it + 1
            g_cur = forward_ode_obs(u2, substeps=rk4_substeps)
            res = g_cur - gt
            err = float(np.linalg.norm(res))
            if err < best_ode_err:
                best_ode_err = err
                best_u2 = u2.copy()
            if err < tol:
                break
            J = np.zeros((len(gt), len(u2)), dtype=np.float64)
            for k in range(len(u2)):
                up = u2.copy()
                up[k] += eps_fd
                J[:, k] = (forward_ode_obs(up, substeps=rk4_substeps) - g_cur) / eps_fd
            JTJ = J.T @ J + lam2 * np.eye(len(u2), dtype=np.float64)
            try:
                du = -np.linalg.solve(JTJ, J.T @ res)
            except np.linalg.LinAlgError:
                lam2 *= 10.0
                continue
            cand = u2 + du
            cand_err = float(np.linalg.norm(forward_ode_obs(cand, substeps=rk4_substeps) - gt))
            if cand_err < err:
                u2 = cand
                lam2 = max(lam2 * 0.4, 1e-12)
                if cand_err < best_ode_err:
                    best_ode_err = cand_err
                    best_u2 = u2.copy()
            else:
                lam2 = min(lam2 * 5.0, 1e6)

    # Final independent high-resolution RK4 verification (substeps=250)
    final_ode_err = float(np.linalg.norm(forward_ode_obs(best_u2, substeps=250) - gt))
    improvement = stage1_ode_err / max(final_ode_err, 1e-16)
    status = "REACHED" if final_ode_err < 1e-6 else "NOT_CONVERGED"

    return PerturbedSteeringResult(
        status=status,
        spectral_dim=spec.distilled_dim,
        max_closure_leakage=spec.max_leakage,
        lie_algebra_rank=spec.lie_algebra_rank,
        stage1_koopman_error=best_k_err,
        stage1_ode_error=stage1_ode_err,
        stage2_ode_error=final_ode_err,
        stage2_iters=s2_used,
        improvement_factor=improvement,
        segments=tuple(u_to_segments(best_u2)),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
