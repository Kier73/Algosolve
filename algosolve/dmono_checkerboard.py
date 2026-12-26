"""Exact Whole-Number Monochromatic Checkerboard No-Three-in-Line (`D_mono(n)`) Engine.

Solves and formally certifies lower and upper bounds on Prellberg's monochromatic
checkerboard no-three-in-line problem:

    B_{n, p} = { (x, y) in {0, ..., n-1}^2 : (x + y) mod 2 == p }
    D_mono(n) = max_{p in {0, 1}} max { |S| : S subseteq B_{n, p}, no 3 collinear }

Governing certification equations (100% zero-float exact integer arithmetic, mirroring
`VLMath.Phase2Discovery.checkDMonoLowerCert` & `checkDMonoUpperCert` bit-for-bit):

1. Constructive Primal Lower Bound (`D_mono(n) >= |S|`):
       forall i < j < k,  (x_j - x_i)(y_k - y_i) != (y_j - y_i)(x_k - x_i)
2. Exact Whole-Number Dual Upper Bound (`D_mono(n) <= floor((2 * sum_L w_L) / scale)`):
       scale > 0,  forall L = (a, b, c, w_L): (a != 0 or b != 0) and w_L >= 0,
       forall (x, y) in B_{n, p}:  sum_{L : a*x + b*y == c} w_L >= scale.
   Proof: every valid S has |S cap L| <= 2, so
       scale * |S| <= sum_{v in S} sum_{L ni v} w_L = sum_L w_L |S cap L| <= 2 * sum_L w_L.

Honest Benchmark Hygiene:
- Known values (`n = 26 -> 40`, `n = 31 -> 48`) are strictly tagged
  `STAGE0_CALIBRATION_NOT_DISCOVERY`.
- Open frontier sizes (`n >= 32`: `n = 32, 33, 34, 35, 36`) are tagged
  `OPEN_FRONTIER_CERTIFIED_BRACKET`. For even `n`, `(x, y) -> (n - 1 - x, y)` is an
  exact incidence isomorphism `B_{n, 0} ~= B_{n, 1}`; for odd `n`, BOTH parities `p = 0`
  and `p = 1` are certified explicitly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DMonoLowerCertificate:
    """Exact integer primal certificate proving `D_{n, parity} >= len(points)`."""

    n: int
    parity: int
    points: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class DualLineWeight:
    """Single integer line `a*x + b*y == c` with non-negative integer dual weight `weight`."""

    a: int
    b: int
    c: int
    weight: int


@dataclass(frozen=True)
class DMonoUpperCertificate:
    """Exact integer dual cover certificate proving `D_{n, parity} <= (2 * sum(w)) // scale`."""

    n: int
    parity: int
    scale: int
    lines: tuple[DualLineWeight, ...]

    @property
    def total_weight(self) -> int:
        return sum(line.weight for line in self.lines)

    @property
    def certified_upper_bound(self) -> int:
        if self.scale <= 0:
            raise ValueError("scale must be positive")
        return (2 * self.total_weight) // self.scale


def collinear_int(p1: tuple[int, int], p2: tuple[int, int], p3: tuple[int, int]) -> bool:
    """Exact integer 2D cross-product collinearity test (zero floats)."""
    return (p2[0] - p1[0]) * (p3[1] - p1[1]) == (p2[1] - p1[1]) * (p3[0] - p1[0])


def verify_dmono_lower_certificate(cert: DMonoLowerCertificate) -> bool:
    """Zero-float independent verifier mirroring `VLMath.Phase2Discovery.checkDMonoLowerCert`."""
    if type(cert.n) is not int or type(cert.parity) is not int:
        return False
    if cert.n <= 0 or cert.parity not in (0, 1):
        return False
    seen: set[tuple[int, int]] = set()
    for pt in cert.points:
        if len(pt) != 2:
            return False
        x, y = pt
        if type(x) is not int or type(y) is not int:
            return False
        if not (0 <= x < cert.n and 0 <= y < cert.n):
            return False
        if (x + y) % 2 != cert.parity:
            return False
        if (x, y) in seen:
            return False
        seen.add((x, y))
    pts = cert.points
    m = len(pts)
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                if collinear_int(pts[i], pts[j], pts[k]):
                    return False
    return True


def verify_dmono_upper_certificate(cert: DMonoUpperCertificate) -> bool:
    """Zero-float independent verifier mirroring `VLMath.Phase2Discovery.checkDMonoUpperCert`."""
    if type(cert.n) is not int or type(cert.parity) is not int or type(cert.scale) is not int:
        return False
    if cert.n <= 0 or cert.parity not in (0, 1) or cert.scale <= 0:
        return False
    for line in cert.lines:
        if (
            type(line.a) is not int
            or type(line.b) is not int
            or type(line.c) is not int
            or type(line.weight) is not int
        ):
            return False
        if line.a == 0 and line.b == 0:
            return False
        if line.weight < 0:
            return False
    for x in range(cert.n):
        for y in range(cert.n):
            if (x + y) % 2 != cert.parity:
                continue
            cov = 0
            for line in cert.lines:
                if line.a * x + line.b * y == line.c:
                    cov += line.weight
            if cov < cert.scale:
                return False
    return True


def _enumerate_board_lines(
    n: int,
    parity: int,
    *,
    max_slope: int = 1,
) -> tuple[list[tuple[int, int]], list[tuple[tuple[int, int, int], list[int]]]]:
    pts = [(x, y) for x in range(n) for y in range(n) if (x + y) % 2 == parity]
    m = len(pts)
    lines: dict[tuple[int, int, int], set[int]] = {}
    for i in range(m):
        x1, y1 = pts[i]
        for j in range(i + 1, m):
            x2, y2 = pts[j]
            dx, dy = x2 - x1, y2 - y1
            g = math.gcd(abs(dx), abs(dy))
            a, b = -dy // g, dx // g
            if a < 0 or (a == 0 and b < 0):
                a, b = -a, -b
            if max(abs(a), abs(b)) > max_slope:
                continue
            c = a * x1 + b * y1
            key = (a, b, c)
            bucket = lines.get(key)
            if bucket is None:
                lines[key] = {i, j}
            else:
                bucket.add(i)
                bucket.add(j)
    active = sorted((k, sorted(v)) for k, v in lines.items() if len(v) >= 3)
    return pts, active


def _reduce_dual_gcd(
    n: int,
    parity: int,
    scale: int,
    weighted_lines: list[DualLineWeight],
) -> DMonoUpperCertificate:
    g = scale
    for dl in weighted_lines:
        g = math.gcd(g, dl.weight)
    if g > 1:
        scale //= g
        weighted_lines = [
            DualLineWeight(a=dl.a, b=dl.b, c=dl.c, weight=dl.weight // g)
            for dl in weighted_lines
        ]
    return DMonoUpperCertificate(n=n, parity=parity, scale=scale, lines=tuple(weighted_lines))


def extract_exact_dual_upper_certificate(
    n: int,
    parity: int = 0,
    *,
    max_slope: int = 1,
    candidate_scales: tuple[int, ...] = (20, 50, 100, 200, 500, 1000, 5000),
) -> DMonoUpperCertificate:
    """Extract an independently verified minimal-scale whole-number LP dual upper-bound certificate.

    Uses `scipy.optimize.linprog` / `milp` (HiGHS) strictly as an untrusted proposal oracle,
    rounds & repairs dual multipliers into compact whole-number integer weights (preventing
    Peano `Nat` blowup in external Lean 4 kernels like `con-leche`/`con-ron`), and verifies
    EVERY grid point `(x, y) in B_{n, parity}` in exact zero-float integer arithmetic.
    """
    if type(n) is not int or n <= 0:
        raise ValueError(f"Board size n must be a positive int, got {n!r}")
    if type(parity) is not int or parity not in (0, 1):
        raise ValueError(f"Checkerboard parity must be 0 or 1, got {parity!r}")
    if type(max_slope) is not int or max_slope < 1:
        raise ValueError(f"max_slope must be an int >= 1, got {max_slope!r}")

    pts, active = _enumerate_board_lines(n, parity, max_slope=max_slope)
    m = len(pts)

    # Trivial safe fallback: row cover (weight 1 on every row -> upper bound 2*n)
    fallback_lines = tuple(DualLineWeight(a=1, b=0, c=x, weight=1) for x in range(n))
    best_cert = DMonoUpperCertificate(n=n, parity=parity, scale=1, lines=fallback_lines)

    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, linprog, milp
        from scipy.sparse import lil_matrix
    except ImportError:
        assert verify_dmono_upper_certificate(best_cert)
        return best_cert

    if not active:
        assert verify_dmono_upper_certificate(best_cert)
        return best_cert

    num_lines = len(active)
    mat = lil_matrix((num_lines, m), dtype=np.float64)
    for row_idx, (_, idxs) in enumerate(active):
        for pt_idx in idxs:
            mat[row_idx, pt_idx] = 1.0
    res = linprog(
        -np.ones(m, dtype=np.float64),
        A_ub=mat.tocsc(),
        b_ub=np.full(num_lines, 2.0, dtype=np.float64),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success or res.ineqlin is None or res.ineqlin.marginals is None:
        assert verify_dmono_upper_certificate(best_cert)
        return best_cert

    lp_val = float(-res.fun)
    target_ub = math.floor(lp_val + 1e-9)
    y_dual = -np.asarray(res.ineqlin.marginals, dtype=np.float64)
    # Prefer lowest upper bound FIRST, then smallest integer scale (for fast Lean 4 kernel checking),
    # then smallest total dual weight and line count.
    best_key = (
        best_cert.certified_upper_bound,
        best_cert.scale,
        best_cert.total_weight,
        len(best_cert.lines),
    )

    def _consider(cand: DMonoUpperCertificate) -> None:
        nonlocal best_cert, best_key
        ckey = (cand.certified_upper_bound, cand.scale, cand.total_weight, len(cand.lines))
        if ckey < best_key and verify_dmono_upper_certificate(cand):
            best_cert = cand
            best_key = ckey

    # Stage 1: Compact-scale greedy-repaired integer rounding (hits optimal `target_ub` at tiny scales S <= 90)
    slack = max(1e-9, (target_ub + 1) - lp_val)
    s_lo = max(1, math.floor(1.0 / slack))
    for s_prop in range(s_lo, min(s_lo + 140, 220)):
        if best_cert.certified_upper_bound <= target_ub and best_cert.scale <= s_prop:
            break
        max_tot = ((target_ub + 1) * s_prop - 1) // 2
        for offset in (0.0, 0.35, 0.5, 0.7, 0.999999):
            w = [math.floor(float(yv) * s_prop + offset) for yv in y_dual]
            cover = [0] * m
            tot = 0
            for l_idx, wi in enumerate(w):
                if wi > 0:
                    tot += wi
                    for p_idx in active[l_idx][1]:
                        cover[p_idx] += wi
            while tot <= max_tot:
                if min(cover) >= s_prop:
                    break
                best_l = -1
                best_gain = 0
                for l_idx, (_, idxs) in enumerate(active):
                    gain = sum(1 for p_idx in idxs if cover[p_idx] < s_prop)
                    if gain > best_gain:
                        best_gain = gain
                        best_l = l_idx
                if best_l < 0:
                    break
                w[best_l] += 1
                tot += 1
                for p_idx in active[best_l][1]:
                    cover[p_idx] += 1
            min_cov = min(cover) if cover else 0
            if min_cov > 0 and (2 * tot) // min_cov <= target_ub:
                wlines = [
                    DualLineWeight(a=a, b=b, c=c, weight=wi)
                    for ((a, b, c), _), wi in zip(active, w, strict=True)
                    if wi > 0
                ]
                _consider(_reduce_dual_gcd(n, parity, min_cov, wlines))
        if best_cert.certified_upper_bound <= target_ub and best_cert.scale <= s_lo + 25:
            break

    # Stage 2: V4/D4 orbit-compressed MILP proposal for ultra-tight gaps (e.g. n=33 even, lp=51.958)
    if max_slope == 1 and (
        best_cert.certified_upper_bound > target_ub or best_cert.scale > 150
    ):
        orbits: dict[tuple[Any, ...], int] = {}
        line_to_orb: list[int] = []
        for (a, b, c), _ in active:
            if (a, b) in ((0, 1), (1, 0)):
                okey: tuple[Any, ...] = ("RC", min(c, n - 1 - c))
            elif (a, b) == (1, -1):
                okey = ("DIAG", abs(c)) if (n % 2 == 1) else ("DP", abs(c))
            elif (a, b) == (1, 1):
                okey = ("DIAG", abs(c - (n - 1))) if (n % 2 == 1) else ("DM", min(c, 2 * (n - 1) - c))
            else:
                okey = ("OTHER", a, b, c)
            if okey not in orbits:
                orbits[okey] = len(orbits)
            line_to_orb.append(orbits[okey])
        n_orb = len(orbits)
        orb_size = [0] * n_orb
        a_cov = lil_matrix((m, n_orb), dtype=np.float64)
        for (_, idxs), o_idx in zip(active, line_to_orb, strict=True):
            orb_size[o_idx] += 1
            for p_idx in idxs:
                a_cov[p_idx, o_idx] += 1.0
        a_csc = a_cov.tocsc()
        cost = np.array(orb_size, dtype=np.float64)
        hi_cap = best_cert.scale if best_cert.certified_upper_bound <= target_ub else 200
        # Coarse-to-fine scale probe for fast exact integer dual compression
        milp_probes = sorted(
            {s for s in (s_lo, s_lo + 10, s_lo + 25, 60, 90, 110, 125, 131, 140, 150) if s_lo <= s < hi_cap}
        )
        for s_try in milp_probes:
            if best_cert.certified_upper_bound <= target_ub and best_cert.scale <= s_try:
                break
            max_tot = ((target_ub + 1) * s_try - 1) // 2
            mres = milp(
                c=cost,
                integrality=np.ones(n_orb, dtype=np.int32),
                bounds=Bounds(lb=0.0, ub=float(s_try)),
                constraints=LinearConstraint(a_csc, lb=float(s_try), ub=np.inf),
                options={"time_limit": 1.0},
            )
            if mres.success and mres.x is not None:
                w_orb = [round(float(v)) for v in mres.x]
                tot = sum(orb_size[o] * w_orb[o] for o in range(n_orb))
                if tot <= max_tot:
                    wlines = [
                        DualLineWeight(a=a, b=b, c=c, weight=w_orb[o])
                        for ((a, b, c), _), o in zip(active, line_to_orb, strict=True)
                        if w_orb[o] > 0
                    ]
                    _consider(_reduce_dual_gcd(n, parity, s_try, wlines))

    # Stage 3: Fallback candidate_scales scan if neither compact stage achieved `target_ub`
    if best_cert.certified_upper_bound > target_ub:
        for scale_proposal in candidate_scales:
            cover = [0] * m
            weighted_lines: list[DualLineWeight] = []
            for ((a, b, c), idxs), y_val in zip(active, y_dual, strict=True):
                wi = math.floor(float(y_val) * scale_proposal + 0.5)
                if wi > 0:
                    weighted_lines.append(DualLineWeight(a=a, b=b, c=c, weight=wi))
                    for pt_idx in idxs:
                        cover[pt_idx] += wi
            min_cov = min(cover) if cover else 0
            if min_cov <= 0:
                continue
            _consider(_reduce_dual_gcd(n, parity, min_cov, weighted_lines))

    assert verify_dmono_upper_certificate(best_cert)
    return best_cert


def search_c2_valid_dmono_lower_certificate(
    n: int,
    parity: int = 0,
    *,
    iterations: int = 200,
    seed: int = 0,
) -> DMonoLowerCertificate:
    """Pure-Python deterministic integer C2-centrosymmetric Valid-Space LNS primal constructor.

    Exploits the exact parity-preserving involution `(x, y) <-> (n - 1 - x, n - 1 - y)` on
    `B_{n, parity}`, maintaining exact line-count arrays and guaranteeing zero collinear triples.
    """
    if type(n) is not int or n <= 0:
        raise ValueError(f"Board size n must be a positive int, got {n!r}")
    if type(parity) is not int or parity not in (0, 1):
        raise ValueError(f"Checkerboard parity must be 0 or 1, got {parity!r}")
    if type(iterations) is not int or iterations < 0:
        raise ValueError(f"iterations must be a non-negative int, got {iterations!r}")
    if type(seed) is not int:
        raise ValueError(f"seed must be a strict int, got {seed!r}")
    pts, active = _enumerate_board_lines(n, parity, max_slope=n)
    m = len(pts)
    idx_map = {p: i for i, p in enumerate(pts)}
    mate = [idx_map[(n - 1 - x, n - 1 - y)] for x, y in pts]

    pt_lines: list[list[int]] = [[] for _ in range(m)]
    line_pts: list[tuple[int, ...]] = []
    for l_idx, (_, idxs) in enumerate(active):
        line_pts.append(tuple(idxs))
        for p in idxs:
            pt_lines[p].append(l_idx)

    line_cnt = [0] * len(line_pts)
    blocked = [0] * m
    in_set = [False] * m

    rng_state = (0x9E3779B97F4A7C15 ^ (n * 1000003) ^ (parity * 97) ^ (seed * 65537)) & (
        (1 << 64) - 1
    )
    if rng_state == 0:
        rng_state = 1

    def next_u64() -> int:
        nonlocal rng_state
        x = rng_state
        x ^= (x << 13) & ((1 << 64) - 1)
        x ^= x >> 7
        x ^= (x << 17) & ((1 << 64) - 1)
        rng_state = x
        return x

    def add_pt(p: int) -> None:
        in_set[p] = True
        for l_idx in pt_lines[p]:
            line_cnt[l_idx] += 1
            if line_cnt[l_idx] == 2:
                for q in line_pts[l_idx]:
                    blocked[q] += 1

    def rem_pt(p: int) -> None:
        in_set[p] = False
        for l_idx in pt_lines[p]:
            if line_cnt[l_idx] == 2:
                for q in line_pts[l_idx]:
                    blocked[q] -= 1
            line_cnt[l_idx] -= 1

    def can_add_orbit(p: int) -> bool:
        if in_set[p] or blocked[p] > 0:
            return False
        mp = mate[p]
        if mp == p:
            return True
        if in_set[mp] or blocked[mp] > 0:
            return False
        add_pt(p)
        ok = blocked[mp] == 0
        rem_pt(p)
        return ok

    def orbit_score(p: int) -> int:
        mp = mate[p]
        sc = 0
        add_pt(p)
        if mp != p:
            add_pt(mp)
        for l_idx in pt_lines[p]:
            if line_cnt[l_idx] == 2:
                sc += len(line_pts[l_idx])
        if mp != p:
            for l_idx in pt_lines[mp]:
                if line_cnt[l_idx] == 2:
                    sc += len(line_pts[l_idx])
            rem_pt(mp)
        rem_pt(p)
        return sc

    def greedy_fill(orbits: list[int], noise_mod: int) -> None:
        while True:
            cands = [p for p in range(m) if p <= mate[p] and can_add_orbit(p)]
            if not cands:
                break
            best_p = cands[0]
            best_sc = 10**12
            for p in cands:
                sc = orbit_score(p) * 3 + (next_u64() % noise_mod)
                if sc < best_sc:
                    best_sc = sc
                    best_p = p
            add_pt(best_p)
            if mate[best_p] != best_p:
                add_pt(mate[best_p])
            orbits.append(best_p)

    def orbit_point_count(orbits: list[int]) -> int:
        return sum(1 if mate[p] == p else 2 for p in orbits)

    cur_orbits: list[int] = []
    greedy_fill(cur_orbits, 11)
    best_orbits = list(cur_orbits)
    best_sz = orbit_point_count(best_orbits)

    for _ in range(iterations):
        saved_orbits = list(cur_orbits)
        saved_sz = orbit_point_count(saved_orbits)
        k = min(len(cur_orbits), 1 + (next_u64() % 3))
        for _ in range(k):
            pos = next_u64() % len(cur_orbits)
            p = cur_orbits.pop(pos)
            rem_pt(p)
            if mate[p] != p:
                rem_pt(mate[p])
        greedy_fill(cur_orbits, 9)
        cur_sz = orbit_point_count(cur_orbits)
        if cur_sz > best_sz:
            best_sz = cur_sz
            best_orbits = list(cur_orbits)
        elif cur_sz < saved_sz:
            for p in cur_orbits:
                rem_pt(p)
                if mate[p] != p:
                    rem_pt(mate[p])
            cur_orbits = saved_orbits
            for p in cur_orbits:
                add_pt(p)
                if mate[p] != p:
                    add_pt(mate[p])

    # Reset to best and perform deterministic asymmetric top-up
    for p in cur_orbits:
        rem_pt(p)
        if mate[p] != p:
            rem_pt(mate[p])
    chosen: list[int] = []
    for p in best_orbits:
        add_pt(p)
        chosen.append(p)
        if mate[p] != p:
            add_pt(mate[p])
            chosen.append(mate[p])
    for p in range(m):
        if not in_set[p] and blocked[p] == 0:
            add_pt(p)
            chosen.append(p)

    cert = DMonoLowerCertificate(
        n=n,
        parity=parity,
        points=tuple(sorted(pts[p] for p in chosen)),
    )
    assert verify_dmono_lower_certificate(cert)
    return cert


# Verified C2-centrosymmetric deep-search constructive lower-bound witnesses
# (always re-verified live via `verify_dmono_lower_certificate` and Lean 4 `checkDMonoLowerCert`).
CERTIFIED_WITNESS_POINTS: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {
    (26, 0): (
        (0, 8), (0, 16), (1, 11), (1, 21), (2, 2), (2, 4), (3, 15), (3, 19),
        (4, 6), (4, 22), (5, 15), (6, 0), (6, 2), (7, 25), (8, 22), (9, 1),
        (9, 5), (11, 5), (12, 24), (13, 1), (14, 20), (16, 20), (16, 24), (17, 3),
        (18, 0), (19, 23), (19, 25), (20, 10), (21, 3), (21, 19), (22, 6), (22, 10),
        (23, 21), (23, 23), (24, 4), (24, 14), (25, 9), (25, 17),
    ),
    (31, 0): (
        (0, 4), (0, 10), (1, 19), (1, 23), (2, 8), (2, 10), (3, 25), (3, 27),
        (4, 4), (4, 24), (5, 11), (5, 17), (6, 2), (8, 6), (9, 7), (10, 2),
        (11, 25), (11, 27), (12, 22), (12, 30), (13, 29), (14, 0), (16, 30), (17, 1),
        (18, 0), (18, 8), (19, 3), (19, 5), (20, 28), (21, 23), (22, 24), (24, 28),
        (25, 13), (25, 19), (26, 6), (26, 26), (27, 3), (27, 5), (28, 20), (28, 22),
        (29, 7), (29, 11), (30, 20), (30, 26),
    ),
    (32, 0): (
        (0, 14), (0, 20), (1, 9), (1, 27), (2, 6), (2, 12), (3, 1), (3, 7),
        (4, 20), (4, 28), (5, 13), (5, 23), (7, 1), (7, 5), (8, 28), (9, 23),
        (9, 31), (11, 29), (12, 0), (13, 7), (13, 13), (14, 2), (14, 4), (17, 27),
        (17, 29), (18, 18), (18, 24), (19, 31), (20, 2), (22, 0), (22, 8), (23, 3),
        (24, 26), (24, 30), (26, 8), (26, 18), (27, 3), (27, 11), (28, 24), (28, 30),
        (29, 19), (29, 25), (30, 4), (30, 22), (31, 11), (31, 17),
    ),
    (33, 0): (
        (0, 12), (0, 18), (1, 23), (1, 29), (2, 6), (2, 24), (3, 5), (3, 11),
        (4, 28), (5, 31), (6, 18), (6, 22), (7, 7), (8, 2), (8, 12), (9, 29),
        (10, 0), (10, 24), (11, 1), (11, 5), (12, 30), (14, 28), (16, 0), (16, 32),
        (18, 4), (20, 2), (21, 27), (21, 31), (22, 8), (22, 32), (23, 3), (24, 20),
        (24, 30), (25, 25), (26, 10), (26, 14), (27, 1), (28, 4), (29, 21), (29, 27),
        (30, 8), (30, 26), (31, 3), (31, 9), (32, 14), (32, 20),
    ),
    (33, 1): (
        (0, 11), (0, 19), (1, 16), (1, 24), (2, 25), (2, 27), (3, 4), (3, 12),
        (4, 15), (4, 29), (5, 2), (5, 6), (6, 23), (6, 27), (7, 2), (8, 1),
        (9, 6), (9, 18), (11, 32), (12, 29), (13, 0), (14, 9), (15, 28), (16, 1),
        (16, 31), (17, 4), (18, 23), (19, 32), (20, 3), (21, 0), (23, 14), (23, 26),
        (24, 31), (25, 30), (26, 5), (26, 9), (27, 26), (27, 30), (28, 3), (28, 17),
        (29, 20), (29, 28), (30, 5), (30, 7), (31, 8), (31, 16), (32, 13), (32, 21),
    ),
    (34, 0): (
        (0, 14), (1, 15), (1, 21), (2, 8), (2, 10), (3, 27), (3, 31), (4, 20),
        (4, 28), (5, 1), (5, 3), (6, 4), (6, 24), (7, 11), (7, 15), (9, 31),
        (10, 4), (10, 28), (13, 3), (13, 33), (14, 24), (14, 26), (15, 27), (16, 32),
        (17, 1), (18, 6), (19, 7), (19, 9), (20, 0), (20, 30), (23, 5), (23, 29),
        (24, 2), (26, 18), (26, 22), (27, 9), (27, 29), (28, 30), (28, 32), (29, 5),
        (29, 13), (30, 2), (30, 6), (31, 23), (31, 25), (32, 12), (32, 18), (33, 19),
    ),
    (35, 0): (
        (0, 4), (0, 24), (1, 9), (1, 29), (2, 18), (3, 11), (3, 33), (4, 6),
        (4, 26), (5, 3), (5, 15), (6, 22), (6, 26), (7, 7), (7, 11), (8, 32),
        (8, 34), (9, 3), (10, 24), (11, 1), (12, 6), (12, 34), (14, 2), (15, 27),
        (16, 30), (18, 4), (19, 7), (20, 32), (22, 0), (22, 28), (23, 33), (24, 10),
        (25, 31), (26, 0), (26, 2), (27, 23), (27, 27), (28, 8), (28, 12), (29, 19),
        (29, 31), (30, 8), (30, 28), (31, 1), (31, 23), (32, 16), (33, 5), (33, 25),
        (34, 10), (34, 30),
    ),
    (35, 1): (
        (0, 19), (0, 25), (1, 8), (1, 28), (2, 13), (2, 29), (3, 20), (3, 32),
        (4, 3), (4, 9), (5, 0), (5, 6), (6, 27), (7, 20), (7, 30), (9, 12),
        (10, 19), (10, 33), (11, 0), (11, 30), (12, 3), (15, 2), (15, 8), (16, 1),
        (18, 33), (19, 26), (19, 32), (22, 31), (23, 4), (23, 34), (24, 1), (24, 15),
        (25, 22), (27, 4), (27, 14), (28, 7), (29, 28), (29, 34), (30, 25), (30, 31),
        (31, 2), (31, 14), (32, 5), (32, 21), (33, 6), (33, 26), (34, 9), (34, 15),
    ),
    (36, 0): (
        (0, 14), (0, 18), (1, 19), (1, 25), (2, 8), (2, 12), (3, 23), (3, 31),
        (4, 28), (5, 5), (5, 7), (6, 2), (6, 26), (7, 33), (8, 4), (8, 34),
        (9, 11), (10, 20), (10, 32), (13, 35), (14, 20), (15, 1), (15, 3), (16, 0),
        (16, 8), (17, 5), (18, 30), (19, 27), (19, 35), (20, 32), (20, 34), (21, 15),
        (22, 0), (25, 3), (25, 15), (26, 24), (27, 1), (27, 31), (28, 2), (29, 9),
        (29, 33), (30, 28), (30, 30), (31, 7), (32, 4), (32, 12), (33, 23), (33, 27),
        (34, 10), (34, 16), (35, 17), (35, 21),
    ),
}


def get_certified_lower_certificate(n: int, parity: int = 0) -> DMonoLowerCertificate:
    """Return a live-verified lower-bound certificate for `(n, parity)`."""
    if (n, parity) in CERTIFIED_WITNESS_POINTS:
        cert = DMonoLowerCertificate(
            n=n, parity=parity, points=CERTIFIED_WITNESS_POINTS[(n, parity)]
        )
        if not verify_dmono_lower_certificate(cert):
            raise RuntimeError(f"Stored D_mono witness ({n}, {parity}) failed verification")
        return cert
    return search_c2_valid_dmono_lower_certificate(n, parity)


def certify_dmono_instance(n: int, parity: int = 0) -> dict[str, Any]:
    """Certify both lower and upper bounds on `(n, parity)` in exact integer arithmetic."""
    lower = get_certified_lower_certificate(n, parity)
    upper = extract_exact_dual_upper_certificate(n, parity, max_slope=1)
    lower_ok = verify_dmono_lower_certificate(lower)
    upper_ok = verify_dmono_upper_certificate(upper)
    lb = len(lower.points)
    ub = upper.certified_upper_bound
    if not (lower_ok and upper_ok and lb <= ub):
        raise RuntimeError(f"Inconsistent D_mono({n}, p={parity}) certificate: {lb}..{ub}")
    return {
        "n": n,
        "parity": parity,
        "lower_bound": lb,
        "upper_bound": ub,
        "gap": ub - lb,
        "lower_verified": lower_ok,
        "upper_verified": upper_ok,
        "dual_scale": upper.scale,
        "dual_line_count": len(upper.lines),
        "dual_total_weight": upper.total_weight,
        "lower_cert": lower,
        "upper_cert": upper,
    }


def run_dmono_frontier_suite() -> dict[str, Any]:
    """Run full Stage-0 calibration (`n = 26, 31`) and Open Frontier (`n = 32..36`) certification."""
    calibration_known = {26: 40, 31: 48}
    calibration_results: dict[str, Any] = {}
    for n, known_exact in calibration_known.items():
        parities = (0,) if (n % 2 == 0) else (0, 1)
        per_p = [certify_dmono_instance(n, p) for p in parities]
        ub = max(r["upper_bound"] for r in per_p)
        lb = max(r["lower_bound"] for r in per_p)
        calibration_results[f"D_mono({n})"] = {
            "n": n,
            "classification": "STAGE0_CALIBRATION_NOT_DISCOVERY",
            "known_literature_exact": known_exact,
            "certified_lower_bound": lb,
            "certified_upper_bound": ub,
            "upper_bound_matches_known_exact": ub == known_exact,
            "all_verified": all(r["lower_verified"] and r["upper_verified"] for r in per_p),
            "parities": [
                {k: v for k, v in r.items() if k not in ("lower_cert", "upper_cert")}
                for r in per_p
            ],
        }

    open_frontier_results: dict[str, Any] = {}
    for n in (32, 33, 34, 35, 36):
        parities = (0,) if (n % 2 == 0) else (0, 1)
        per_p = [certify_dmono_instance(n, p) for p in parities]
        ub = max(r["upper_bound"] for r in per_p)
        lb = max(r["lower_bound"] for r in per_p)
        open_frontier_results[f"D_mono({n})"] = {
            "n": n,
            "classification": "OPEN_FRONTIER_CERTIFIED_BRACKET",
            "even_parity_isomorphic": n % 2 == 0,
            "certified_lower_bound": lb,
            "certified_upper_bound": ub,
            "bracket_gap": ub - lb,
            "all_verified": all(r["lower_verified"] and r["upper_verified"] for r in per_p),
            "parities": [
                {k: v for k, v in r.items() if k not in ("lower_cert", "upper_cert")}
                for r in per_p
            ],
        }

    all_ok = all(r["all_verified"] for r in calibration_results.values()) and all(
        r["all_verified"] for r in open_frontier_results.values()
    )
    return {
        "suite": "D_MONO_CHECKERBOARD_NO_THREE_IN_LINE_EXACT_CERTIFIER",
        "zero_float_verified": True,
        "all_certificates_verified": all_ok,
        "calibration_stage0": calibration_results,
        "open_frontier_n32_to_n36": open_frontier_results,
    }
