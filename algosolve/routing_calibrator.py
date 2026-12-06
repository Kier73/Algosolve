"""
algosolve.routing_calibrator — Closed-Loop Invariant Routing & Runtime Predictor T_hat_k(P)

Turns `RadialShellTelemetry` + `InvariantTaxonomy` telemetry into an online,
self-calibrating Bayesian ridge runtime & success-probability model across
perspectives so `RadialCascade` dispatch becomes quantitatively adaptive.

Mathematical model:
  For an instance P with structural feature vector phi(P) in R^d:
    - Log-runtime sufficient statistics per perspective k:
        A_k = lambda * I_d + sum_i phi_i phi_i^T
        b_k = sum_i y_i phi_i,   where y_i = log(T_i + tau_0)
        theta_k = A_k^{-1} b_k
    - Predictive log-runtime & epistemic uncertainty:
        mu_k(P)    = theta_k^T phi(P)
        sigma_k(P) = sqrt(phi(P)^T A_k^{-1} phi(P))
        T_hat_k(P) = max(0.1, exp(mu_k(P)) - tau_0)   [ms]
    - Regime-conditioned success probability with Beta(alpha_0, beta_0) prior:
        p_k(P) = (alpha_0 + s_{k, r(P)}) / (alpha_0 + beta_0 + n_{k, r(P)})
    - Optimistic LCB risk-adjusted routing objective with InvariantTaxonomy obstruction penalty:
        J_k(P) = (exp(mu_k(P) - beta_explore * sigma_k(P)) / max(p_k(P), 0.05))
                 * (1 + gamma_obs * obs_{k, r(P)} / (n_{k, r(P)} + 1))

All updates are exact O(d^2) sufficient-statistic updates with JSON persistence
and safe cold-start fallback to RadialCascade's geometric prior.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


FEATURE_NAMES: Tuple[str, ...] = (
    "bias",
    "log1p_n_nodes",
    "log1p_n_constraints",
    "log1p_alpha",
    "avg_clause_len",
    "max_expansion_ratio",
    "kappa_r1",
    "kappa_r2",
    "kappa_r3",
    "is_sym_nae3",
    "is_2xor",
    "is_cardinality",
    "is_hyperbolic",
    "is_non_cnf",
)
FEATURE_DIM: int = len(FEATURE_NAMES)


def _finite(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def extract_routing_features(
    shell: Any,
    spec: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Map RadialShellTelemetry + optional spec to a normalized feature vector phi(P) in R^d."""
    n_nodes = max(0, int(_finite(getattr(shell, "n_nodes", 0), 0.0)))
    n_cons = max(0, int(_finite(getattr(shell, "n_constraints", 0), 0.0)))
    alpha = max(0.0, _finite(getattr(shell, "clause_var_ratio", 0.0), 0.0))
    avg_len = max(0.0, _finite(getattr(shell, "avg_clause_len", 0.0), 0.0))
    max_exp = max(0.0, min(10.0, _finite(getattr(shell, "max_expansion_ratio", 0.0), 0.0)))
    ratios = list(getattr(shell, "area_to_volume_ratios", []) or [])
    k1 = max(0.0, min(10.0, _finite(ratios[1], 0.0))) if len(ratios) > 1 else 0.0
    k2 = max(0.0, min(10.0, _finite(ratios[2], 0.0))) if len(ratios) > 2 else 0.0
    k3 = max(0.0, min(10.0, _finite(ratios[3], 0.0))) if len(ratios) > 3 else 0.0

    regime = str(getattr(shell, "curvature_regime", "UNKNOWN"))
    is_nae3 = 1.0 if bool(getattr(shell, "is_symmetric_nae3", False)) else 0.0
    is_2xor = 1.0 if bool(getattr(shell, "is_2xor_spin_glass", False)) else 0.0
    is_card = 1.0 if regime == "CARDINALITY_BOTTLENECK_SHELL" else 0.0
    is_hyp = 1.0 if "HYPERBOLIC" in regime else 0.0

    domain = str((spec or {}).get("type", "cnf")).lower()
    is_non_cnf = 0.0 if domain == "cnf" else 1.0

    return np.array(
        [
            1.0,
            math.log1p(n_nodes),
            math.log1p(n_cons),
            math.log1p(max(0.0, alpha)),
            min(avg_len, 20.0) / 10.0,
            max_exp,
            k1,
            k2,
            k3,
            is_nae3,
            is_2xor,
            is_card,
            is_hyp,
            is_non_cnf,
        ],
        dtype=np.float64,
    )


@dataclass
class PerspectivePrediction:
    """Quantitative runtime & reliability prediction for one candidate perspective."""

    perspective: str
    predicted_ms: float
    log_mean: float
    log_std: float
    success_prob: float
    score: float
    n_obs: int
    calibrated: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "perspective": self.perspective,
            "predicted_ms": round(self.predicted_ms, 3),
            "log_mean": round(self.log_mean, 4),
            "log_std": round(self.log_std, 4),
            "success_prob": round(self.success_prob, 4),
            "score": round(self.score, 4),
            "n_obs": self.n_obs,
            "calibrated": self.calibrated,
        }


@dataclass
class _PerspectiveStats:
    """Sufficient statistics for Bayesian ridge log-runtime + regime success counts."""

    A: np.ndarray = field(default_factory=lambda: np.eye(FEATURE_DIM, dtype=np.float64))
    b: np.ndarray = field(default_factory=lambda: np.zeros(FEATURE_DIM, dtype=np.float64))
    n_obs: int = 0
    n_solved: int = 0
    regime_counts: Dict[str, List[int]] = field(default_factory=dict)  # regime -> [solved, total]
    obstruction_counts: Dict[str, int] = field(default_factory=dict)   # invariant_id -> fail_count
    regime_obstructions: Dict[str, int] = field(default_factory=dict)  # regime -> obstruction_fail_count


class InvariantRuntimeCalibrator:
    """Online self-calibrating runtime predictor T_hat_k(P) for closed-loop routing.

    Maintains per-perspective Bayesian ridge models over shell-curvature features
    phi(P), plus regime-conditioned success rates and invariant obstruction counts.
    """

    def __init__(
        self,
        *,
        ridge_lambda: float = 1.0,
        tau0_ms: float = 1.0,
        beta_explore: float = 0.25,
        min_obs_for_calibration: int = 2,
        prior_alpha: float = 2.0,
        prior_beta: float = 1.0,
        prior_log_ms: float = 3.5,
        obstruction_gamma: float = 0.5,
    ) -> None:
        self.ridge_lambda = max(1e-9, _finite(ridge_lambda, 1.0))
        self.tau0_ms = max(0.0, _finite(tau0_ms, 1.0))
        self.beta_explore = max(0.0, _finite(beta_explore, 0.25))
        self.min_obs_for_calibration = max(1, int(min_obs_for_calibration))
        self.prior_alpha = max(1e-6, _finite(prior_alpha, 2.0))
        self.prior_beta = max(1e-6, _finite(prior_beta, 1.0))
        self.prior_log_ms = float(np.clip(_finite(prior_log_ms, 3.5), -2.0, 14.0))
        self.obstruction_gamma = max(0.0, _finite(obstruction_gamma, 0.5))
        self._stats: Dict[str, _PerspectiveStats] = {}
        self._total_updates: int = 0

    def _get_or_create(self, perspective: str) -> _PerspectiveStats:
        st = self._stats.get(perspective)
        if st is None:
            st = _PerspectiveStats(
                A=self.ridge_lambda * np.eye(FEATURE_DIM, dtype=np.float64),
                b=np.zeros(FEATURE_DIM, dtype=np.float64),
            )
            # Soft intercept prior toward prior_log_ms
            st.b[0] = self.ridge_lambda * self.prior_log_ms
            self._stats[perspective] = st
        return st

    def observe(
        self,
        perspective: str,
        shell: Any,
        elapsed_ms: float,
        *,
        solved: bool,
        spec: Optional[Mapping[str, Any]] = None,
        invariant_ids: Optional[Sequence[str]] = None,
    ) -> None:
        """Update sufficient statistics from a real perspective execution."""
        try:
            dt_val = float(elapsed_ms)
        except (TypeError, ValueError):
            return
        if not math.isfinite(dt_val):
            return
        dt_val = max(0.0, dt_val)

        phi = extract_routing_features(shell, spec)
        if not np.all(np.isfinite(phi)):
            return
        st = self._get_or_create(perspective)
        regime = str(getattr(shell, "curvature_regime", "UNKNOWN"))

        st.n_obs += 1
        self._total_updates += 1
        rec = st.regime_counts.setdefault(regime, [0, 0])
        rec[1] += 1

        if solved:
            st.n_solved += 1
            rec[0] += 1
            y = math.log(dt_val + self.tau0_ms)
            st.A += np.outer(phi, phi)
            st.b += y * phi
        else:
            # Penalize unsolved / timed-out executions with inflated effective time
            # so failed perspectives are predicted slower as well as less reliable.
            y_pen = math.log(max(10.0, dt_val * 2.5) + self.tau0_ms)
            st.A += 0.5 * np.outer(phi, phi)
            st.b += 0.5 * y_pen * phi
            obs_list = [str(inv_id) for inv_id in (invariant_ids or ()) if inv_id]
            for key in obs_list:
                st.obstruction_counts[key] = st.obstruction_counts.get(key, 0) + 1
            if obs_list:
                st.regime_obstructions[regime] = st.regime_obstructions.get(regime, 0) + 1

    def predict(
        self,
        perspective: str,
        shell: Any,
        spec: Optional[Mapping[str, Any]] = None,
        *,
        explore: bool = True,
    ) -> PerspectivePrediction:
        """Predict expected runtime T_hat_k(P), uncertainty, and routing score J_k(P)."""
        phi = extract_routing_features(shell, spec)
        regime = str(getattr(shell, "curvature_regime", "UNKNOWN"))
        st = self._stats.get(perspective)

        if st is None or st.n_obs == 0:
            p_succ = self.prior_alpha / (self.prior_alpha + self.prior_beta)
            pred_ms = max(0.1, math.exp(self.prior_log_ms) - self.tau0_ms)
            score = math.exp(self.prior_log_ms) / max(p_succ, 0.05)
            return PerspectivePrediction(
                perspective=perspective,
                predicted_ms=pred_ms,
                log_mean=self.prior_log_ms,
                log_std=1.0,
                success_prob=p_succ,
                score=score,
                n_obs=0,
                calibrated=False,
            )

        # Solve A theta = b and A v = phi stably
        try:
            theta = np.linalg.solve(st.A, st.b)
            v = np.linalg.solve(st.A, phi)
        except np.linalg.LinAlgError:
            A_reg = st.A + 1e-6 * np.eye(FEATURE_DIM, dtype=np.float64)
            theta = np.linalg.solve(A_reg, st.b)
            v = np.linalg.solve(A_reg, phi)

        mu = float(np.clip(np.dot(theta, phi), -2.0, 14.0))
        var = max(1e-6, float(np.dot(phi, v)))
        sigma = math.sqrt(var)
        pred_ms = max(0.1, math.exp(mu) - self.tau0_ms)

        # Regime-conditioned Beta-Bernoulli success probability + InvariantTaxonomy obstruction penalty
        reg_s, reg_n = st.regime_counts.get(regime, [0, 0])
        if reg_n > 0:
            p_succ = (self.prior_alpha + reg_s) / (self.prior_alpha + self.prior_beta + reg_n)
            obs_rate = st.regime_obstructions.get(regime, 0) / (reg_n + 1.0)
        else:
            p_succ = (self.prior_alpha + st.n_solved) / (self.prior_alpha + self.prior_beta + st.n_obs)
            total_obs = sum(st.regime_obstructions.values()) or sum(st.obstruction_counts.values())
            obs_rate = total_obs / (st.n_obs + 1.0)

        beta = self.beta_explore if explore else 0.0
        eff_log = mu - beta * sigma
        obs_penalty = 1.0 + self.obstruction_gamma * obs_rate
        score = (math.exp(eff_log) / max(p_succ, 0.05)) * obs_penalty
        calibrated = st.n_obs >= self.min_obs_for_calibration

        return PerspectivePrediction(
            perspective=perspective,
            predicted_ms=pred_ms,
            log_mean=mu,
            log_std=sigma,
            success_prob=p_succ,
            score=score,
            n_obs=st.n_obs,
            calibrated=calibrated,
        )

    def rank_candidates(
        self,
        candidates: Sequence[str],
        shell: Any,
        spec: Optional[Mapping[str, Any]] = None,
        *,
        explore: bool = True,
    ) -> List[PerspectivePrediction]:
        """Rank candidate perspectives by J_k(P) when calibrated or failing; preserve prior order on cold-start."""
        preds = [self.predict(c, shell, spec, explore=explore) for c in candidates]
        n_cal = sum(1 for p in preds if p.calibrated)
        has_failing_cal = any(p.calibrated and p.success_prob < 0.5 for p in preds)
        if n_cal >= 2 or has_failing_cal:
            preds.sort(key=lambda p: p.score)
        return preds

    def summary(self) -> Dict[str, Any]:
        return {
            "total_updates": self._total_updates,
            "perspectives": {
                k: {
                    "n_obs": st.n_obs,
                    "n_solved": st.n_solved,
                    "solve_rate": round(st.n_solved / max(1, st.n_obs), 4),
                    "regime_counts": dict(st.regime_counts),
                    "obstruction_counts": dict(st.obstruction_counts),
                }
                for k, st in sorted(self._stats.items())
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "9.3.0",
            "feature_names": list(FEATURE_NAMES),
            "ridge_lambda": self.ridge_lambda,
            "tau0_ms": self.tau0_ms,
            "beta_explore": self.beta_explore,
            "min_obs_for_calibration": self.min_obs_for_calibration,
            "prior_alpha": self.prior_alpha,
            "prior_beta": self.prior_beta,
            "prior_log_ms": self.prior_log_ms,
            "obstruction_gamma": self.obstruction_gamma,
            "total_updates": self._total_updates,
            "stats": {
                k: {
                    "A": st.A.tolist(),
                    "b": st.b.tolist(),
                    "n_obs": st.n_obs,
                    "n_solved": st.n_solved,
                    "regime_counts": st.regime_counts,
                    "obstruction_counts": st.obstruction_counts,
                    "regime_obstructions": st.regime_obstructions,
                }
                for k, st in self._stats.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InvariantRuntimeCalibrator":
        cal = cls(
            ridge_lambda=float(data.get("ridge_lambda", 1.0)),
            tau0_ms=float(data.get("tau0_ms", 1.0)),
            beta_explore=float(data.get("beta_explore", 0.25)),
            min_obs_for_calibration=int(data.get("min_obs_for_calibration", 2)),
            prior_alpha=float(data.get("prior_alpha", 2.0)),
            prior_beta=float(data.get("prior_beta", 1.0)),
            prior_log_ms=float(data.get("prior_log_ms", 3.5)),
            obstruction_gamma=float(data.get("obstruction_gamma", 0.5)),
        )
        cal._total_updates = max(0, int(data.get("total_updates", 0)))
        for k, raw in (data.get("stats") or {}).items():
            A = np.array(raw["A"], dtype=np.float64)
            b = np.array(raw["b"], dtype=np.float64)
            if A.shape != (FEATURE_DIM, FEATURE_DIM) or b.shape != (FEATURE_DIM,):
                continue
            if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
                continue
            cal._stats[str(k)] = _PerspectiveStats(
                A=A,
                b=b,
                n_obs=max(0, int(raw.get("n_obs", 0))),
                n_solved=max(0, int(raw.get("n_solved", 0))),
                regime_counts={str(rk): [int(rv[0]), int(rv[1])] for rk, rv in (raw.get("regime_counts") or {}).items()},
                obstruction_counts={str(ok): int(ov) for ok, ov in (raw.get("obstruction_counts") or {}).items()},
                regime_obstructions={str(rk): int(rv) for rk, rv in (raw.get("regime_obstructions") or {}).items()},
            )
        return cal

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "InvariantRuntimeCalibrator":
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


DEFAULT_RUNTIME_CALIBRATOR = InvariantRuntimeCalibrator()
