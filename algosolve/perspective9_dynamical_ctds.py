"""Perspective9: Virtual-Layer Continuous-Time Dynamical SAT Solver (VL-CTDS).

Synthesizes Virtual-Layer-Dynamics-main & VL-K-main (Kleene K3 interval guards,
shift-invariant sub-stochastic normalization, stiff-core localization, independent
exact admission) with Ercsey-Ravasz & Toroczkai (Nature Physics 2011) CTDS,
Molnar et al. (Nature Comm 2018) origin-repelling hat regularization, and
Di Ventra & Traversa (2018) bounded MemComputing short-term rigidity.

Pure Python + NumPy adaptive Heun RK2(1) vectorized integrator.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .perspectives import PerspectiveResult, _verify_cnf_model

Clause = Tuple[int, ...]


def _compile_cnf_arrays(
    n_vars: int, clauses: Sequence[Sequence[int]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = len(clauses)
    k_max = max((len(c) for c in clauses), default=1)
    var_idx = np.zeros((m, k_max), dtype=np.int32)
    lit_sgn = np.zeros((m, k_max), dtype=np.int8)
    widths = np.zeros(m, dtype=np.int32)
    for row, cl in enumerate(clauses):
        widths[row] = len(cl)
        for col, lit in enumerate(cl):
            var_idx[row, col] = abs(int(lit)) - 1
            lit_sgn[row, col] = 1 if int(lit) > 0 else -1
    mask = lit_sgn != 0
    inv_2k = np.power(2.0, -widths)
    flat_v = var_idx[mask]
    return var_idx, lit_sgn, mask, inv_2k, widths, flat_v


def _ctds_rhs(
    s: np.ndarray,
    ell: np.ndarray,
    r: np.ndarray,
    n_vars: int,
    var_idx: np.ndarray,
    lit_sgn: np.ndarray,
    mask: np.ndarray,
    inv_2k: np.ndarray,
    flat_v: np.ndarray,
    b_hat: float,
    alpha: float,
    gamma_r: float,
    tau_r: float,
    lambda_decay: float,
    eps_sat: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u = np.where(mask, 1.0 - lit_sgn * s[var_idx], 1.0)
    k_max = u.shape[1]
    if k_max == 3:
        k_mi = inv_2k[:, None] * np.stack(
            (u[:, 1] * u[:, 2], u[:, 0] * u[:, 2], u[:, 0] * u[:, 1]), axis=1
        )
        k_m = inv_2k * u[:, 0] * u[:, 1] * u[:, 2]
    elif k_max == 2:
        k_mi = inv_2k[:, None] * np.stack((u[:, 1], u[:, 0]), axis=1)
        k_m = inv_2k * u[:, 0] * u[:, 1]
    else:
        ones = np.ones((u.shape[0], 1), dtype=np.float64)
        pref = np.cumprod(np.concatenate((ones, u[:, :-1]), axis=1), axis=1)
        suff = np.cumprod(np.concatenate((ones, u[:, :0:-1]), axis=1), axis=1)[:, ::-1]
        k_mi = inv_2k[:, None] * pref * suff
        k_m = inv_2k * pref[:, -1] * u[:, -1]

    ell_max = float(np.max(ell)) if ell.size else 0.0
    w = np.exp(ell - ell_max)
    w_eff = w + gamma_r * r
    coeff = (2.0 * w_eff * k_m)[:, None] * lit_sgn * k_mi
    ds = np.bincount(flat_v, weights=coeff[mask], minlength=n_vars)
    if b_hat > 0.0:
        ds += (0.5 * math.pi * b_hat * alpha * float(np.mean(w))) * np.sin(math.pi * s)

    ell_mean = float(np.mean(ell)) if ell.size else 0.0
    sat_mask = k_m < eps_sat
    dell = k_m - lambda_decay * np.where(sat_mask, np.maximum(0.0, ell - ell_mean), 0.0)
    dr = ((k_m > inv_2k).astype(np.float64) - r) / tau_r
    return ds, dell, dr, k_m


def Perspective9(
    spec: Mapping[str, Any],
    *,
    n_restarts: int = 4,
    t_max: float = 25.0,
    max_steps_per_restart: int = 1200,
    tol: float = 8e-3,
    h_init: float = 0.06,
    h_min: float = 2e-4,
    h_max: float = 0.25,
    gamma_r: float = 0.15,
    tau_r: float = 1.0,
    lambda_decay: float = 0.02,
    k3_tau: float = 0.35,
    seed: int = 42,
) -> PerspectiveResult:
    """Virtual-Layer Continuous-Time Dynamical SAT Solver (VL-CTDS)."""
    t0 = time.perf_counter()
    raw_clauses = [list(c) for c in spec.get("clauses", []) if c]
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)

    if not raw_clauses:
        model = {v: False for v in range(1, n_vars + 1)}
        return PerspectiveResult(
            perspective="Perspective9",
            domain="cnf",
            status="SAT",
            classification="TRIVIAL_EMPTY_SAT",
            resolved_stage="STAGE_0_EMPTY_SAT",
            verified=True,
            solution=model,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    m_clauses = len(raw_clauses)
    var_idx, lit_sgn, mask, inv_2k, widths, flat_v = _compile_cnf_arrays(n_vars, raw_clauses)
    alpha = m_clauses / max(n_vars, 1)
    k_mean = float(np.mean(widths))
    rng = np.random.default_rng(seed)

    # Optional warm bias from meta-loop hints
    warm_bias = np.zeros(n_vars, dtype=np.float64)
    hints_in = spec.get("heuristic_hints")
    if hints_in is not None and hasattr(hints_in, "sdp_spins"):
        for v, sp in hints_in.sdp_spins.items():
            if 1 <= v <= n_vars:
                warm_bias[v - 1] = float(sp)

    best_unsat = m_clauses + 1
    total_time = 0.0
    total_steps = 0
    s_time_sum = np.zeros(n_vars, dtype=np.float64)
    s2_time_sum = np.zeros(n_vars, dtype=np.float64)
    ell_accum = np.zeros(m_clauses, dtype=np.float64)
    min_e_per_restart: List[int] = []
    origin_traps = 0

    for restart in range(n_restarts):
        s = rng.uniform(-0.85, 0.85, size=n_vars)
        if np.any(warm_bias != 0.0) and restart % 2 == 0:
            s = np.clip(0.5 * s + 0.5 * warm_bias, -0.95, 0.95)
        ell = np.zeros(m_clauses, dtype=np.float64)
        r = np.zeros(m_clauses, dtype=np.float64)
        t = 0.0
        h = h_init
        b_hat = 0.0
        restart_best_e = m_clauses + 1

        for _ in range(max_steps_per_restart):
            if t >= t_max:
                break
            ds1, dl1, dr1, km1 = _ctds_rhs(
                s, ell, r, n_vars, var_idx, lit_sgn, mask, inv_2k, flat_v,
                b_hat, alpha, gamma_r, tau_r, lambda_decay, 1e-3,
            )
            s_hat = np.clip(s + h * ds1, -1.0, 1.0)
            l_hat = np.maximum(ell + h * dl1, 0.0)
            r_hat = np.clip(r + h * dr1, 0.0, 1.0)

            ds2, dl2, dr2, _ = _ctds_rhs(
                s_hat, l_hat, r_hat, n_vars, var_idx, lit_sgn, mask, inv_2k, flat_v,
                b_hat, alpha, gamma_r, tau_r, lambda_decay, 1e-3,
            )
            s_new = np.clip(s + 0.5 * h * (ds1 + ds2), -1.0, 1.0)
            l_new = np.maximum(ell + 0.5 * h * (dl1 + dl2), 0.0)
            r_new = np.clip(r + 0.5 * h * (dr1 + dr2), 0.0, 1.0)

            err = max(
                float(np.max(np.abs(s_new - s_hat))),
                0.25 * float(np.max(np.abs(l_new - l_hat))),
            )
            if err <= tol or h <= h_min:
                s, ell, r = s_new, l_new, r_new
                t += h
                total_steps += 1
                total_time += h
                s_time_sum += h * s
                s2_time_sum += h * (s * s)

                x_bool = s >= 0.0
                clause_sat = np.any((x_bool[var_idx] == (lit_sgn > 0)) & mask, axis=1)
                unsat = int(m_clauses - np.count_nonzero(clause_sat))
                if unsat < restart_best_e:
                    restart_best_e = unsat
                if unsat < best_unsat:
                    best_unsat = unsat
                if unsat == 0:
                    model = {i + 1: bool(x_bool[i]) for i in range(n_vars)}
                    if _verify_cnf_model(raw_clauses, model):
                        return PerspectiveResult(
                            perspective="Perspective9",
                            domain="cnf",
                            status="SAT",
                            classification="VL_CTDS_ATTRACTOR_SAT",
                            resolved_stage="STAGE_1_CTDS_FLOW_SAT",
                            verified=True,
                            solution=model,
                            metrics={
                                "restarts": restart + 1,
                                "total_steps": total_steps,
                                "analog_time": round(total_time, 3),
                            },
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        )

                if b_hat == 0.0 and float(np.mean(s * s)) < 0.08:
                    origin_traps += 1
                    b_hat = max(0.01, (restart_best_e / m_clauses) - 2.0 ** (-2.0 * k_mean))

                scale = 0.9 * math.sqrt(tol / max(err, 1e-12))
                h = float(np.clip(h * scale, h_min, h_max))
            else:
                h = max(h_min, 0.5 * h)

        ell_accum += ell
        min_e_per_restart.append(restart_best_e)

    inv_T = 1.0 / max(total_time, 1e-12)
    spin_bias = s_time_sum * inv_T
    spin_var = np.maximum(0.0, s2_time_sum * inv_T - spin_bias * spin_bias)
    spin_conf = np.abs(spin_bias) / (1.0 + np.sqrt(spin_var))
    stiff_score = ell_accum / max(n_restarts, 1)
    top_k = min(32, m_clauses)
    stiff_ids = np.argsort(-stiff_score)[:top_k].tolist()

    e_arr = np.asarray(min_e_per_restart, dtype=np.int32)
    p_fail = float(np.mean(e_arr > best_unsat))
    p_fail = min(max(p_fail, 1.0 / (n_restarts + 1)), 1.0 - 1.0 / (n_restarts + 1))
    kappa_est = -math.log(p_fail) / max(t_max, 1e-6)
    eta_hardness = -math.log(max(kappa_est, 1e-12)) / max(math.log(max(n_vars, 2)), 1.0)
    stiffness_ratio = float(np.max(stiff_score) - np.mean(stiff_score))

    regime = (
        "ORIGIN_TRAP" if origin_traps > n_restarts // 2 else
        "STIFF_OBSTRUCTION" if stiffness_ratio > 6.0 else
        "TRANSIENT_CHAOS" if eta_hardness > 1.0 else
        "LAMINAR_CONTRACTING"
    )

    return PerspectiveResult(
        perspective="Perspective9",
        domain="cnf",
        status="OBSTRUCTED",
        classification=f"VL_CTDS_{regime}",
        resolved_stage="STAGE_2_CHAOS_TELEMETRY_EXPORT",
        verified=False,
        metrics={
            "best_unsat": best_unsat,
            "regime": regime,
            "total_steps": total_steps,
            "analog_time": round(total_time, 3),
            "stiffness_ratio": round(stiffness_ratio, 3),
            "kappa_escape_rate": round(kappa_est, 5),
            "eta_hardness": round(eta_hardness, 4),
            "stiff_clause_ids": stiff_ids,
            "spin_bias": {i + 1: round(float(spin_bias[i]), 4) for i in range(n_vars) if spin_conf[i] >= k3_tau},
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
