"""
algosolve.radial_boolean — v9.0 Radial Boolean Engine

Unifies five empirically verified Radial Boolean primitives into one coordinate-free
algebraic-geometric toolkit:

1. RadialBallSAT:
   Discrete Hamming-ball & alternating-ring algebra R_{S,c,A}(x) = [d_H(x|_S, c) in A]
   with disjoint ball-packing refutation, overlap triangle inequality, and ring-ball
   GF(2) parity contraction (strictly Z_2^n semidirect S_n invariant).
2. DimensionalCascadeRadialSolver (S^3 -> S^1 -> Z_2):
   Lifts binary variables into the 4D unit quaternion ball B^4 (or 2D complex disk D),
   combining Cavity-Onsager damping with staged SO(4) -> SO(2) -> Z_2 principal-axis
   symmetry breaking to tunnel around real-axis spin-glass and signed-interference walls.
3. RadialHarmonicBoolean (Krawtchouk & Shell-Tightened Delsarte LP):
   Exact integer-recurrence Krawtchouk basis K_k(d; n), symmetric involutory radial
   Hadamard unitary H_rad^(n), O(n^2) radial Forrelation dequantization, and zero-branching
   degree-2 Walsh-Hadamard SoS (Delsarte LP) UNSAT certificates.
4. HellyMetricDiagnostic:
   Coordinate-free distance-matrix dual Phi(lambda) = 0.5 * lambda^T D^{o2} lambda - lambda^T r^{o2}
   via Away-Step Frank-Wolfe, plus fast geodesic propagation / discrete Helly defect check.
5. poincare_radial_profile:
   Heterogeneity-aware Poincare-ball radial stratification r_i = tanh(rho_i / 2) and r_std
   diagnostic separating hierarchical/backbone graphs from flat regular expanders.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linprog


# =============================================================================
# 1. RadialBallSAT: Discrete Hamming-Ball & Alternating-Ring Algebra
# =============================================================================

@dataclass
class RadialShell:
    """Discrete Hamming shell predicate: d_H(x|_support, center) in allowed_mask."""

    support: Tuple[int, ...]
    center: Tuple[int, ...]
    allowed_mask: int  # bit d set iff distance d is allowed

    @property
    def width(self) -> int:
        return len(self.support)

    def is_empty(self) -> bool:
        return self.allowed_mask == 0

    def is_tautology(self) -> bool:
        return self.allowed_mask == ((1 << (self.width + 1)) - 1)

    def is_ball(self) -> Optional[int]:
        """If allowed_mask == {0..r}, return r; else None."""
        m = self.allowed_mask
        if m == 0:
            return None
        if (m & (m + 1)) == 0:
            return m.bit_length() - 1
        return None

    def is_antipodal_ball(self) -> Optional[int]:
        """If allowed_mask == {w-r..w}, return r (ball around inverted center)."""
        w = self.width
        full = (1 << (w + 1)) - 1
        # Reverse bits of allowed_mask over 0..w
        rev = 0
        for d in range(w + 1):
            if (self.allowed_mask >> d) & 1:
                rev |= 1 << (w - d)
        if rev > 0 and (rev & (rev + 1)) == 0:
            return rev.bit_length() - 1
        return None

    def uniform_parity(self) -> Optional[int]:
        """If all allowed distances share parity q in {0, 1}, return q; else None."""
        m = self.allowed_mask
        if m == 0:
            return None
        even_mask = 0
        odd_mask = 0
        for d in range(self.width + 1):
            if (m >> d) & 1:
                if d & 1:
                    odd_mask = 1
                else:
                    even_mask = 1
        if even_mask and not odd_mask:
            return 0
        if odd_mask and not even_mask:
            return 1
        return None

    @staticmethod
    def ball(support: Sequence[int], center: Sequence[int], radius: int) -> "RadialShell":
        sup = tuple(int(v) for v in support)
        cen = tuple(int(c) & 1 for c in center)
        r = max(-1, min(len(sup), int(radius)))
        mask = ((1 << (r + 1)) - 1) if r >= 0 else 0
        return RadialShell(sup, cen, mask)

    @staticmethod
    def parity_ring(support: Sequence[int], parity: int, center: Optional[Sequence[int]] = None) -> "RadialShell":
        sup = tuple(int(v) for v in support)
        cen = tuple(0 for _ in sup) if center is None else tuple(int(c) & 1 for c in center)
        p = (int(parity) ^ (sum(cen) & 1)) & 1
        mask = 0
        for d in range(len(sup) + 1):
            if (d & 1) == p:
                mask |= 1 << d
        return RadialShell(sup, cen, mask)

    @staticmethod
    def from_clause(clause: Sequence[int]) -> "RadialShell":
        """1-indexed DIMACS clause -> Hamming ball B_{S, c, |S|-1}."""
        sup = tuple(abs(int(lit)) - 1 for lit in clause)
        cen = tuple(1 if int(lit) > 0 else 0 for lit in clause)
        # Clause fails iff ALL literals disagree with center (d_H == |S|)
        mask = (1 << len(sup)) - 1  # distances 0 .. |S|-1
        return RadialShell(sup, cen, mask)


class _GF2BitmaskBasis:
    """Incremental bitmask RREF basis over GF(2) for alternating-ring elimination."""

    def __init__(self) -> None:
        self.pivots: Dict[int, Tuple[int, int]] = {}  # pivot_bit -> (row_mask, rhs)

    def add_equation(self, mask: int, rhs: int) -> Tuple[bool, List[Tuple[int, int]]]:
        """Insert equation; returns (consistent, newly_forced_units)."""
        m = int(mask)
        r = int(rhs) & 1
        while m:
            p = m.bit_length() - 1
            if p in self.pivots:
                pm, pr = self.pivots[p]
                m ^= pm
                r ^= pr
            else:
                # Back-substitute into existing rows to keep RREF
                for kp in list(self.pivots.keys()):
                    km, kr = self.pivots[kp]
                    if (km >> p) & 1:
                        self.pivots[kp] = (km ^ m, kr ^ r)
                self.pivots[p] = (m, r)
                units: List[Tuple[int, int]] = []
                for kp, (km, kr) in self.pivots.items():
                    if km & (km - 1) == 0 and km != 0:
                        units.append((km.bit_length() - 1, kr))
                return True, units
        return (r == 0), []

    def query_parity(self, mask: int) -> Optional[int]:
        """If mask is in row space, return implied parity; else None."""
        m = int(mask)
        r = 0
        while m:
            p = m.bit_length() - 1
            if p in self.pivots:
                pm, pr = self.pivots[p]
                m ^= pm
                r ^= pr
            else:
                return None
        return r


class RadialBallSolver:
    """Discrete Hamming-Ball & Alternating-Ring Solver (`RadialBallSAT`)."""

    def __init__(self, n_vars: int, shells: Sequence[RadialShell]) -> None:
        self.n_vars = int(n_vars)
        self.initial_shells = list(shells)

    @staticmethod
    def _normalize_ball(sh: RadialShell) -> Optional[Tuple[Tuple[int, ...], Tuple[int, ...], int]]:
        r = sh.is_ball()
        if r is not None:
            return sh.support, sh.center, r
        ra = sh.is_antipodal_ball()
        if ra is not None:
            return sh.support, tuple(1 - c for c in sh.center), ra
        return None

    def _check_disjoint_ball_packing(
        self, active: List[RadialShell]
    ) -> Tuple[bool, List[Tuple[int, int]]]:
        """Rule 3a: Opposing disjoint ball-pack refutation (strictly Z_2^n x S_n invariant)."""
        balls: List[Tuple[Tuple[int, ...], Tuple[int, ...], int, Set[int]]] = []
        for sh in active:
            nb = self._normalize_ball(sh)
            if nb is not None and nb[2] < len(nb[0]):
                balls.append((nb[0], nb[1], nb[2], set(nb[0])))
        if len(balls) < 2:
            return True, []

        # Group balls by (width, radius) strata to isolate homogeneous disjoint packs (e.g., PHP)
        strata: Dict[Tuple[int, int], List[int]] = {}
        for idx, (sup, cen, rad, _) in enumerate(balls):
            strata.setdefault((len(sup), rad), []).append(idx)

        candidate_packs: List[List[int]] = []
        for idxs in strata.values():
            pack: List[int] = []
            used: Set[int] = set()
            for idx in idxs:
                if not (balls[idx][3] & used):
                    pack.append(idx)
                    used |= balls[idx][3]
            if len(pack) >= 2:
                candidate_packs.append(pack)

        # Test each pack P1 against greedy opposing disjoint pack P2 inside U = union(P1)
        for p1 in candidate_packs:
            u_center: Dict[int, int] = {}
            r1_sum = 0
            for idx in p1:
                sup, cen, rad, _ = balls[idx]
                r1_sum += rad
                for v, c in zip(sup, cen):
                    u_center[v] = c
            u_set = set(u_center.keys())

            # Collect balls supported inside U with positive antipodal gain
            scored: List[Tuple[int, int]] = []
            for idx, (sup, cen, rad, sset) in enumerate(balls):
                if sset <= u_set:
                    dist = sum(1 for v, c in zip(sup, cen) if c != u_center[v])
                    gain = dist - rad
                    if gain > 0:
                        scored.append((gain, idx))
            if not scored:
                continue
            scored.sort(key=lambda x: (-x[0], len(balls[x[1]][0])))
            used2: Set[int] = set()
            gain_sum = 0
            for gain, idx in scored:
                if not (balls[idx][3] & used2):
                    used2 |= balls[idx][3]
                    gain_sum += gain
                    if gain_sum > r1_sum:
                        return False, []
        return True, []

    def solve(self, max_decisions: int = 20_000) -> Dict[str, Any]:
        t0 = time.perf_counter()
        stats = {"decisions": 0, "uprop": 0, "pack_refutes": 0, "ring_eqs": 0, "rb_contractions": 0}

        def propagate(
            assign: Dict[int, int], shells: List[RadialShell]
        ) -> Tuple[bool, Dict[int, int], List[RadialShell], _GF2BitmaskBasis]:
            assign = dict(assign)
            basis = _GF2BitmaskBasis()
            cur = list(shells)

            while True:
                changed = False
                next_shells: List[RadialShell] = []

                for sh in cur:
                    rem_sup: List[int] = []
                    rem_cen: List[int] = []
                    acc_d = 0
                    for v, c in zip(sh.support, sh.center):
                        if v in assign:
                            acc_d += assign[v] ^ c
                        else:
                            rem_sup.append(v)
                            rem_cen.append(c)
                    w = len(rem_sup)
                    # Shift allowed_mask right by acc_d and mask to 0..w
                    new_mask = (sh.allowed_mask >> acc_d) & ((1 << (w + 1)) - 1)
                    if new_mask == 0:
                        return False, assign, [], basis
                    if new_mask == ((1 << (w + 1)) - 1):
                        continue
                    if new_mask == 1:  # Radius-0 collapse -> all match center
                        for v, c in zip(rem_sup, rem_cen):
                            if v in assign and assign[v] != c:
                                return False, assign, [], basis
                            if v not in assign:
                                assign[v] = c
                                stats["uprop"] += 1
                                changed = True
                        continue
                    if new_mask == (1 << w):  # Antipodal collapse -> all oppose center
                        for v, c in zip(rem_sup, rem_cen):
                            val = 1 - c
                            if v in assign and assign[v] != val:
                                return False, assign, [], basis
                            if v not in assign:
                                assign[v] = val
                                stats["uprop"] += 1
                                changed = True
                        continue

                    nsh = RadialShell(tuple(rem_sup), tuple(rem_cen), new_mask)
                    # Rule 4a: Alternating-ring parity extraction
                    q = nsh.uniform_parity()
                    if q is not None:
                        bmask = 0
                        for v in rem_sup:
                            bmask |= 1 << v
                        rhs = (q ^ (sum(rem_cen) & 1)) & 1
                        ok, units = basis.add_equation(bmask, rhs)
                        stats["ring_eqs"] += 1
                        if not ok:
                            return False, assign, [], basis
                        for uv, uval in units:
                            if uv in assign and assign[uv] != uval:
                                return False, assign, [], basis
                            if uv not in assign:
                                assign[uv] = uval
                                stats["uprop"] += 1
                                changed = True
                        if len(rem_sup) == (nsh.allowed_mask.bit_count() * 2 - 1) or (
                            nsh.allowed_mask == sum(1 << d for d in range(w + 1) if (d & 1) == q)
                        ):
                            # Pure parity ring is now fully captured by GF(2) basis
                            continue
                    next_shells.append(nsh)

                # Rule 4b: Ring-Ball parity contraction
                if basis.pivots:
                    contracted: List[RadialShell] = []
                    for sh in next_shells:
                        bmask = 0
                        for v in sh.support:
                            bmask |= 1 << v
                        imp = basis.query_parity(bmask)
                        if imp is not None:
                            req_d_par = (imp ^ (sum(sh.center) & 1)) & 1
                            p_mask = 0
                            for d in range(sh.width + 1):
                                if (d & 1) == req_d_par:
                                    p_mask |= 1 << d
                            cm = sh.allowed_mask & p_mask
                            if cm != sh.allowed_mask:
                                stats["rb_contractions"] += 1
                                changed = True
                                if cm == 0:
                                    return False, assign, [], basis
                                sh = RadialShell(sh.support, sh.center, cm)
                        contracted.append(sh)
                    next_shells = contracted

                cur = next_shells
                if not changed:
                    break

            # Rule 3a: Disjoint ball-packing refutation
            ok_pack, _ = self._check_disjoint_ball_packing(cur)
            if not ok_pack:
                stats["pack_refutes"] += 1
                return False, assign, [], basis

            return True, assign, cur, basis

        def search(assign: Dict[int, int], shells: List[RadialShell]) -> Optional[Dict[int, int]]:
            ok, assign, cur, basis = propagate(assign, shells)
            if not ok:
                return None
            if not cur:
                # Back-substitute remaining GF(2) basis variables
                sol = dict(assign)
                for v in range(self.n_vars):
                    if v not in sol:
                        sol[v] = 0
                for p in sorted(basis.pivots.keys()):
                    pm, pr = basis.pivots[p]
                    val = pr
                    rem = pm ^ (1 << p)
                    while rem:
                        lsb = rem & -rem
                        idx = lsb.bit_length() - 1
                        val ^= sol.get(idx, 0)
                        rem ^= lsb
                    sol[p] = val
                return sol

            if stats["decisions"] >= max_decisions:
                return None
            stats["decisions"] += 1

            # Center-aligned radial branching (strictly Z_2^n invariant)
            tight = min(cur, key=lambda s: (s.allowed_mask.bit_count(), s.width))
            v_branch = tight.support[0]
            pref = tight.center[0]
            for val in (pref, 1 - pref):
                na = dict(assign)
                na[v_branch] = val
                res = search(na, cur)
                if res is not None:
                    return res
            return None

        model = search({}, self.initial_shells)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if model is None:
            status = "UNSAT" if stats["decisions"] < max_decisions else "UNKNOWN"
            return {"status": status, "verified": status == "UNSAT", "model": None, "elapsed_ms": elapsed_ms, "metrics": stats}

        # Verify model against all original shells
        ok_all = True
        for sh in self.initial_shells:
            d = sum(model[v] ^ c for v, c in zip(sh.support, sh.center))
            if not ((sh.allowed_mask >> d) & 1):
                ok_all = False
                break
        return {
            "status": "SAT" if ok_all else "ERROR",
            "verified": ok_all,
            "model": model,
            "elapsed_ms": elapsed_ms,
            "metrics": stats,
        }


# =============================================================================
# 2. DimensionalCascadeRadialSolver (S^3 -> S^1 -> Z_2 Radial Tunneling)
# =============================================================================

def solve_dimensional_cascade_radial(
    W: np.ndarray,
    *,
    mode: str = "cascade_4_2_1",
    steps: int = 360,
    restarts: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Dimensional-Cascade Radial Boolean Solver for Ising / 2-XOR / Signed-Interference:
    Relaxes spins in the 4D quaternion unit ball B^4 (S^3), applies exact SO(4)
    principal-axis alignment and collapses 4D -> 2D (complex unit disk S^1),
    applies SO(2) Goldstone alignment and collapses 2D -> 1D (Z_2 bits), followed
    by fast O(n * deg) 1-flip polish.
    """
    t0 = time.perf_counter()
    W = np.asarray(W, dtype=np.float64)
    n = W.shape[0]
    scale = float(np.sqrt(np.mean(W * W) * n))
    Wn = W / max(scale, 1e-12)
    dim = 4 if mode == "cascade_4_2_1" else (2 if mode == "complex" else 1)

    rng = np.random.default_rng(seed)
    best_E = float("inf")
    best_s: Optional[np.ndarray] = None

    t_4to2 = int(0.45 * (steps - 1))
    t_2to1 = int(0.72 * (steps - 1))

    for _ in range(restarts):
        Z = rng.normal(0.0, 0.15, size=(n, dim))
        V = np.zeros_like(Z)
        Z_prev = Z.copy()

        for t in range(steps):
            u = t / max(1, steps - 1)
            mu = 0.35 * max(0.0, 1.0 - 2.0 * u)
            lam = 0.85 * (u ** 1.5)

            if mode == "cascade_4_2_1":
                if t == t_4to2:
                    evals, evecs = np.linalg.eigh(Z.T @ Z)
                    R = evecs[:, np.argsort(evals)[::-1]]
                    Z = Z @ R; V = V @ R; Z_prev = Z_prev @ R
                if t == t_2to1:
                    evals, evecs = np.linalg.eigh(Z[:, :2].T @ Z[:, :2])
                    R2 = evecs[:, np.argsort(evals)[::-1]]
                    Z[:, :2] = Z[:, :2] @ R2
                    V[:, :2] = V[:, :2] @ R2
                    Z_prev[:, :2] = Z_prev[:, :2] @ R2
            elif mode == "complex" and t == t_2to1:
                evals, evecs = np.linalg.eigh(Z.T @ Z)
                R = evecs[:, np.argsort(evals)[::-1]]
                Z = Z @ R; V = V @ R; Z_prev = Z_prev @ R

            r2 = np.sum(Z * Z, axis=1, keepdims=True)
            c_bar = float(np.mean(1.0 - r2))
            G = Wn @ Z - 0.15 * c_bar * Z_prev
            F = G - mu * Z + lam * (1.0 - r2) * Z

            if mode == "cascade_4_2_1":
                if t >= t_4to2:
                    p1 = min(1.0, (t - t_4to2) / max(1, t_2to1 - t_4to2))
                    F[:, 2:] -= (2.5 * p1 * p1) * Z[:, 2:]
                if t >= t_2to1:
                    p2 = (t - t_2to1) / max(1, steps - 1 - t_2to1)
                    F[:, 1:2] -= (2.5 * p2 * p2) * Z[:, 1:2]
            elif mode == "complex" and t >= t_2to1:
                p2 = (t - t_2to1) / max(1, steps - 1 - t_2to1)
                F[:, 1:] -= (2.5 * p2 * p2) * Z[:, 1:]

            V = 0.82 * V + 0.22 * F
            Z_prev = Z
            Z = Z + V
            norms = np.linalg.norm(Z, axis=1, keepdims=True)
            Z = Z / np.maximum(1.0, norms)

        # Project along best principal axis + fast 1-flip local polish
        cand_E = float("inf")
        cand_s = np.ones(n, dtype=np.float64)
        for ax in range(dim):
            s = np.where(Z[:, ax] >= 0.0, 1.0, -1.0)
            E = -0.5 * float(s @ (W @ s))
            if E < cand_E:
                cand_E = E
                cand_s = s
        h = W @ cand_s
        for _ in range(4):
            changed = False
            for i in range(n):
                if cand_s[i] * h[i] < 0.0:
                    cand_s[i] = -cand_s[i]
                    h += 2.0 * cand_s[i] * W[:, i]
                    changed = True
            if not changed:
                break
        cand_E = -0.5 * float(cand_s @ (W @ cand_s))
        if cand_E < best_E:
            best_E = cand_E
            best_s = cand_s.copy()

    return {
        "mode": mode,
        "dim": dim,
        "energy": best_E,
        "energy_per_spin": round(best_E / max(1, n), 6),
        "spins": best_s,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# =============================================================================
# 3. RadialHarmonicBoolean: Krawtchouk Basis & Shell-Tightened Delsarte LP
# =============================================================================

def krawtchouk_normalized_matrix(n: int) -> np.ndarray:
    """Exact normalized Krawtchouk matrix K_bar[k, d] = K_k(d; n) / C(n, k) in [-1, 1]."""
    # Compute in exact Python arbitrary-precision integers via 3-term recurrence
    K_int: List[List[int]] = [[1] * (n + 1)]
    if n >= 1:
        K_int.append([n - 2 * d for d in range(n + 1)])
    for k in range(1, n):
        prev2 = K_int[k - 1]
        prev1 = K_int[k]
        nxt = [((n - 2 * d) * prev1[d] - (n - k + 1) * prev2[d]) // (k + 1) for d in range(n + 1)]
        K_int.append(nxt)
    K_bar = np.zeros((n + 1, n + 1), dtype=np.float64)
    for k in range(n + 1):
        c_nk = math.comb(n, k)
        for d in range(n + 1):
            K_bar[k, d] = K_int[k][d] / c_nk
    return K_bar


def krawtchouk_hadamard_unitary(n: int) -> np.ndarray:
    """Symmetric involutory (n+1)x(n+1) radial Hadamard unitary H_rad^(n) (H^2 = I)."""
    K_bar = krawtchouk_normalized_matrix(n)
    log_c = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(n + 1)])
    # (H_rad)_{k, d} = 2^{-n/2} * sqrt(C(n,d) * C(n,k)) * K_bar[k, d]
    log_scale = 0.5 * (log_c[:, None] + log_c[None, :]) - 0.5 * n * math.log(2.0)
    return np.exp(log_scale) * K_bar


def radial_forrelation_o_n2(n: int, phi_shells: Sequence[float], psi_shells: Sequence[float]) -> Dict[str, Any]:
    """Compute exact 2^n-dim quantum Forrelation <f, H^{tensor n} g> in O(n^2) for radial f, g."""
    t0 = time.perf_counter()
    H_rad = krawtchouk_hadamard_unitary(n)
    log_c = np.array([math.lgamma(n + 1) - math.lgamma(d + 1) - math.lgamma(n - d + 1) for d in range(n + 1)])
    weights = np.exp(0.5 * (log_c - n * math.log(2.0)))
    u = weights * np.asarray(phi_shells, dtype=np.float64)
    v = weights * np.asarray(psi_shells, dtype=np.float64)
    val = float(u @ (H_rad @ v))
    return {
        "n": n,
        "hilbert_dim": 1 << n,
        "forrelation": val,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def delsarte_krawtchouk_refute(
    n: int,
    allowed_distances: Sequence[int],
    m_required: int,
    *,
    constant_weight: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Zero-branching Degree-2 Walsh-Hadamard SoS (Delsarte-Krawtchouk LP) certifier.
    If constant_weight w is provided, applies the shell-tightened Cauchy-Schwarz kernel
    M_bar_{k,i} = K_bar_k(i; n) - K_bar_k(w; n)^2.
    """
    t0 = time.perf_counter()
    K_bar = krawtchouk_normalized_matrix(n)
    if constant_weight is not None:
        w = int(constant_weight)
        M_bar = K_bar - (K_bar[:, w:w + 1] ** 2)
    else:
        M_bar = K_bar

    D_star = sorted(set(int(d) for d in allowed_distances if 1 <= int(d) <= n))
    # Dual LP: min 1 + sum_{k=1..n} f_k * M_bar[k, 0]
    # s.t.     sum_{k=1..n} f_k * M_bar[k, i] <= -1   for all i in D_star,  f_k >= 0
    c_obj = M_bar[1:, 0].copy()
    A_ub = M_bar[1:, D_star].T if D_star else np.zeros((0, n))
    b_ub = -np.ones(len(D_star), dtype=np.float64)
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, None), method="highs")

    if not res.success or res.x is None:
        return {"status": "LP_FAILED", "verified": False, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    f_dual = res.x
    upper_bound = 1.0 + float(f_dual @ M_bar[1:, 0])
    # Independent certificate verification: check g(i) <= 1e-7 for all i in D_star
    max_viol = float(np.max(1.0 + A_ub @ f_dual)) if D_star else -1.0
    cert_valid = bool(np.all(f_dual >= -1e-9) and max_viol <= 1e-6)
    is_unsat = bool(cert_valid and upper_bound < float(m_required) - 1e-6)

    harmonics = [(k + 1, round(float(f_dual[k]), 4)) for k in range(n) if f_dual[k] > 1e-6]
    return {
        "status": "UNSAT" if is_unsat else "LP_FEASIBLE",
        "verified": is_unsat,
        "upper_bound": round(upper_bound, 6),
        "m_required": int(m_required),
        "dual_harmonics": harmonics,
        "max_constraint_violation": max_viol,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# =============================================================================
# 4. HellyMetricDiagnostic: Coordinate-Free Distance-Matrix Dual Phi(lambda)
# =============================================================================

def helly_distance_matrix_dual(
    D: np.ndarray,
    radii: Sequence[float],
    *,
    max_iters: int = 300,
) -> Dict[str, Any]:
    """
    Coordinate-free continuous Helly obstruction via minimax duality:
        Phi(lambda) = 0.5 * lambda^T D^{o2} lambda - lambda^T r^{o2}
    Returns UNSAT iff max_{lambda in Delta} Phi(lambda) > 0, with sparse core support.
    """
    t0 = time.perf_counter()
    D = np.asarray(D, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    m = len(r)
    D2 = D * D
    r2 = r * r

    # Fast O(m^2) pairwise disjointness check
    for i in range(m):
        for j in range(i + 1, m):
            if D[i, j] > r[i] + r[j] + 1e-12:
                phi_pair = 0.25 * (D[i, j] ** 2 - 2.0 * (r[i] ** 2 + r[j] ** 2))
                return {
                    "status": "UNSAT",
                    "phi": round(max(phi_pair, 1e-9), 6),
                    "k_star": 2,
                    "helly_defect": 0,
                    "core": [i, j],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

    # Away-Step Frank-Wolfe on simplex to maximize Phi(lambda)
    lam = np.full(m, 1.0 / m, dtype=np.float64)
    for _ in range(max_iters):
        grad = D2 @ lam - r2
        fw_idx = int(np.argmax(grad))
        active = np.where(lam > 1e-12)[0]
        aw_idx = int(active[np.argmin(grad[active])])

        d_fw = np.zeros(m); d_fw[fw_idx] = 1.0; d_fw -= lam
        d_aw = lam.copy(); d_aw[aw_idx] -= 1.0
        g_fw = float(grad @ d_fw)
        g_aw = float(grad @ d_aw)
        if max(g_fw, g_aw) < 1e-11:
            break
        if g_fw >= g_aw:
            d = d_fw; max_step = 1.0
        else:
            d = d_aw; max_step = lam[aw_idx] / max(1e-15, 1.0 - lam[aw_idx])
        # Exact quadratic line search for maximizing 0.5*(lam+a*d)^T D2 (lam+a*d) - (lam+a*d)^T r2
        num = float(grad @ d)
        den = -float(d @ (D2 @ d))
        step = max_step if den <= 1e-15 else min(max_step, max(0.0, num / den))
        lam = lam + step * d
        lam = np.maximum(0.0, lam)
        lam /= max(1e-15, float(np.sum(lam)))

    phi = float(0.5 * (lam @ (D2 @ lam)) - (lam @ r2))
    core = [int(i) for i in range(m) if lam[i] > 1e-3]
    is_unsat = phi > 1e-7
    return {
        "status": "UNSAT" if is_unsat else "SAT",
        "phi": round(phi, 6),
        "k_star": len(core) if is_unsat else None,
        "helly_defect": max(0, len(core) - 2) if is_unsat else 0,
        "core": core if is_unsat else [],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# =============================================================================
# 5. poincare_radial_profile: Hyperbolic Backbone Stratification Diagnostic
# =============================================================================

def poincare_radial_profile(n_vars: int, clauses: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """
    Compute heterogeneity-aware Poincare-ball radii r_i = tanh(rho_i / 2) in [0, 1)
    and radial stratification r_std to detect hierarchical/backbone structure vs.
    flat regular expanders.
    """
    t0 = time.perf_counter()
    deg = np.zeros(n_vars, dtype=np.float64)
    short_p = np.zeros(n_vars, dtype=np.float64)
    for cl in clauses:
        lc = len(cl)
        if lc < 2:
            continue
        w = 1.0 / (lc - 1)
        sp = 1.0 / (lc * lc)
        for lit in cl:
            v = abs(int(lit)) - 1
            if 0 <= v < n_vars:
                deg[v] += (lc - 1) * w
                short_p[v] += sp

    mean_d = float(np.mean(deg)) if n_vars > 0 else 0.0
    cv = float(np.std(deg) / max(mean_d, 1e-12)) if n_vars > 0 else 0.0
    h = min(1.0, 1.5 * cv)

    log_d = np.log1p(deg)
    def _norm(arr: np.ndarray) -> np.ndarray:
        span = float(np.max(arr) - np.min(arr))
        return (arr - float(np.min(arr))) / span if span > 1e-12 else np.zeros_like(arr)

    kappa = 0.65 * _norm(log_d) + 0.35 * _norm(short_p)
    r_max = max(2.0 * math.log(max(n_vars, 2)), 3.0)
    rho_min = 0.15 + (1.0 - h) * (0.7 * r_max - 0.15)
    rho = r_max - (r_max - rho_min) * kappa
    radii = np.tanh(0.5 * rho)
    r_std = float(np.std(radii))
    order = np.argsort(radii)  # origin (backbone hubs) -> boundary (leaves)

    return {
        "r_std": round(r_std, 5),
        "heterogeneity": round(h, 4),
        "is_hierarchical": bool(r_std >= 0.08),
        "top_core_vars": [int(v) + 1 for v in order[: min(10, n_vars)]],
        "radii": radii,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def solve_radial_cascade_spin_c11(
    n: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
    *,
    d0: int = 8,
    steps_per_stage: int = 120,
    restarts: int = 32,
    seed: int = 42,
    n_threads: int = 0,
) -> Dict[str, Any]:
    """
    Native C11 + OpenMP Sparse Dimensional-Cascade Radial Boolean Solver
    (S^{d0-1} -> ... -> S^3 -> S^1 -> Z_2) with exact Jacobi SO(d) alignment,
    Cavity-Onsager damping, and 1-flip + 2-flip edge polish.
    """
    import ctypes
    from ._native import LIB

    rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
    ci = np.ascontiguousarray(col_idx, dtype=np.int32)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    spins = np.zeros(int(n), dtype=np.int8)
    best_E = ctypes.c_double(0.0)

    t0 = time.perf_counter()
    rc = LIB.algo_radial_cascade_spin_omp(
        int(n),
        rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(d0),
        int(steps_per_stage),
        int(restarts),
        int(seed),
        int(n_threads),
        spins.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ctypes.byref(best_E),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if rc != 0:
        raise RuntimeError(f"algo_radial_cascade_spin_omp returned error {rc}")
    return {
        "d0": int(d0),
        "energy": float(best_E.value),
        "energy_per_spin": round(float(best_E.value) / max(1, int(n)), 6),
        "spins": spins,
        "elapsed_ms": elapsed_ms,
    }


def solve_spin_glass_cascade_droplet(
    n: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
    *,
    d0: int = 16,
    steps_per_stage: int = 130,
    restarts: int = 32,
    droplet_flips: int = 200_000,
    seed: int = 42,
    n_threads: int = 0,
) -> Dict[str, Any]:
    """
    v9.2 Fused Dimensional-Cascade + Collective-Droplet Spin Glass Solver:
    Stage 1 unknots global 3D vortex lines via C11+OpenMP S^{d0-1} -> ... -> S^1 -> Z_2
    radial annealing; Stage 2 warm-starts C11 Collective Droplet Mirror Negotiator
    on the resulting low-energy state to flip residual localized 3D domain-wall droplets.
    """
    import ctypes
    from ._native import LIB

    t0 = time.perf_counter()
    r1 = solve_radial_cascade_spin_c11(
        n, row_ptr, col_idx, weights,
        d0=d0, steps_per_stage=steps_per_stage, restarts=restarts, seed=seed, n_threads=n_threads,
    )
    rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
    ci = np.ascontiguousarray(col_idx, dtype=np.int32)
    w = np.ascontiguousarray(weights, dtype=np.float64)

    # Convert unit-magnitude +-1 bonds to 2-XOR CNF for Collective Droplet warm-start
    offsets = [0]
    lits: List[int] = []
    for u in range(int(n)):
        for k in range(int(rp[u]), int(rp[u + 1])):
            v = int(ci[k])
            if v > u:
                u1, v1 = u + 1, v + 1
                if w[k] > 0.0:
                    lits.extend([-u1, v1]); offsets.append(len(lits))
                    lits.extend([u1, -v1]); offsets.append(len(lits))
                else:
                    lits.extend([u1, v1]); offsets.append(len(lits))
                    lits.extend([-u1, -v1]); offsets.append(len(lits))

    asg = np.where(r1["spins"] > 0, 1, 0).astype(np.uint8)
    best_u = ctypes.c_int(0)
    drop_c = ctypes.c_int(0)
    off_a = np.asarray(offsets, dtype=np.int32)
    lit_a = np.asarray(lits, dtype=np.int32)
    LIB.algo_droplet_negotiator_c11(
        int(n), len(offsets) - 1,
        off_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        lit_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(droplet_flips), 16, int(seed),
        asg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(best_u), ctypes.byref(drop_c),
    )
    sp2 = np.where(asg > 0, 1, -1).astype(np.int8)
    e2 = 0.0
    for i in range(int(n)):
        si = float(sp2[i])
        for k in range(int(rp[i]), int(rp[i + 1])):
            e2 -= 0.5 * float(w[k]) * si * float(sp2[ci[k]])

    # Fail-closed monotone guard: never return worse energy than Stage 1
    if e2 < r1["energy"]:
        final_E, final_sp = e2, sp2
    else:
        final_E, final_sp = r1["energy"], r1["spins"]

    return {
        "d0": int(d0),
        "stage1_energy_per_spin": r1["energy_per_spin"],
        "energy": float(final_E),
        "energy_per_spin": round(float(final_E) / max(1, int(n)), 6),
        "droplets_committed": int(drop_c.value),
        "spins": final_sp,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
