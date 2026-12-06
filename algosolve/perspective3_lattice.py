"""
algosolve.perspective3_lattice — Perspective3: Conic Lattice Cut-Contraction &
Antipodal Chvatal-Gomory (CG) Sharpening for SAT/CNF.

Exact Order of Operations:
  Stage 1: SG-036 Consensus Erasure & Unit-Propagation Fixed Point
  Stage 2: Clause-to-PB Translation & Rank-1 Binary-Clique CG Lifting (zero-branch PHP UNSAT!)
  Stage 3: Antipodal Cut-Steered Glancing & SG-035 Exact Hamming-Ball Exclusion
  Stage 4: Conic FP64-Guided BigInt LLL Cut-Contraction + PB Saturation + RoundingSat Weakening-Division
  Stage 5: Nonlocal Backbone Injection & Re-Propagation Loop
  Stage 6: Clean Fallback with Globally Proved Forced-Backbone & Slack-Floor Telemetry
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .perspectives import PerspectiveResult

Clause = Tuple[int, ...]


@dataclass(frozen=True)
class SignedCut:
    """Globally valid linear inequality sum_i coeffs[i] * x_i >= rhs over x in {0,1}^n."""
    coeffs: Tuple[int, ...]
    rhs: int
    source: str = "derived"

    @property
    def support_size(self) -> int:
        return sum(1 for c in self.coeffs if c != 0)

    @property
    def max_lhs(self) -> int:
        return sum(c for c in self.coeffs if c > 0)

    @property
    def slack(self) -> int:
        return self.max_lhs - self.rhs

    def is_contradiction(self) -> bool:
        return self.max_lhs < self.rhs

    def forced_literals(self) -> Dict[int, int]:
        sl = self.slack
        if sl < 0:
            return {}
        forced: Dict[int, int] = {}
        for i, c in enumerate(self.coeffs):
            if c > 0 and sl < c:
                forced[i] = 1
            elif c < 0 and sl < -c:
                forced[i] = 0
        return forced

    def key(self) -> Tuple[Tuple[int, ...], int]:
        return (self.coeffs, self.rhs)


def _normalize_cnf(clauses: Sequence[Sequence[int]]) -> Tuple[Clause, ...]:
    out: List[Clause] = []
    seen: Set[Clause] = set()
    for raw in clauses:
        lits = {int(l) for l in raw}
        if any(-l in lits for l in lits):
            continue
        cl = tuple(sorted(lits, key=lambda l: (abs(l), l)))
        if cl not in seen:
            seen.add(cl)
            out.append(cl)
    return tuple(out)


def _evaluate_cnf(cnf: Sequence[Clause], x01: Sequence[int]) -> List[int]:
    return [
        idx
        for idx, cl in enumerate(cnf)
        if not any((x01[abs(l) - 1] == 1) if l > 0 else (x01[abs(l) - 1] == 0) for l in cl)
    ]


def _verify_model_dict(clauses: Sequence[Clause], model: Mapping[int, bool]) -> bool:
    return all(
        any((model.get(abs(l), False) if l > 0 else not model.get(abs(l), False)) for l in cl)
        for cl in clauses
    )


def _clause_to_cut(n_vars: int, clause: Clause) -> SignedCut:
    coeffs = [0] * n_vars
    neg_count = 0
    for lit in clause:
        idx = abs(lit) - 1
        if lit > 0:
            coeffs[idx] += 1
        else:
            coeffs[idx] -= 1
            neg_count += 1
    return SignedCut(tuple(coeffs), 1 - neg_count, source="clause")


def _saturate_and_gcd_round(coeffs: Sequence[int], rhs: int, source: str = "conic_cg") -> SignedCut:
    c_list = [int(v) for v in coeffs]
    d = int(rhs)
    g = 0
    for v in c_list:
        g = math.gcd(g, abs(v))
    if g > 1:
        c_list = [v // g for v in c_list]
        d = math.ceil(Fraction(d, g))

    neg_sum = sum(-v for v in c_list if v < 0)
    B = d + neg_sum
    if B > 0:
        for i, v in enumerate(c_list):
            if v > B:
                c_list[i] = B
            elif v < -B:
                d += (-v) - B
                c_list[i] = -B
        g2 = 0
        for v in c_list:
            g2 = math.gcd(g2, abs(v))
        if g2 > 1:
            c_list = [v // g2 for v in c_list]
            d = math.ceil(Fraction(d, g2))
    return SignedCut(tuple(c_list), d, source=source)


def _weaken_and_divide(cut: SignedCut, divisor: int) -> Optional[SignedCut]:
    if divisor < 2:
        return None
    new_c: List[int] = []
    pos_rem_sum = 0
    for v in cut.coeffs:
        if v > 0:
            q, r = divmod(v, divisor)
            new_c.append(q)
            pos_rem_sum += r
        elif v < 0:
            q, _ = divmod(-v, divisor)
            new_c.append(-q)
        else:
            new_c.append(0)
    new_d = math.ceil(Fraction(cut.rhs - pos_rem_sum, divisor))
    return _saturate_and_gcd_round(new_c, new_d, source="conic_cg")


def _combine_cuts_nonneg(cuts: Sequence[SignedCut], lambdas: Sequence[int]) -> SignedCut:
    n = len(cuts[0].coeffs)
    coeffs = [0] * n
    rhs = 0
    for lam, cut in zip(lambdas, cuts):
        if lam > 0:
            for i in range(n):
                coeffs[i] += lam * cut.coeffs[i]
            rhs += lam * cut.rhs
    return _saturate_and_gcd_round(coeffs, rhs, source="conic_cg")


def _fp64_guided_lll_numpy(
    rows: Sequence[Sequence[int]],
    delta: float = 0.75,
    max_swaps: int = 3000,
) -> Tuple[List[List[int]], List[List[int]]]:
    m = len(rows)
    if m == 0:
        return [], []
    d = len(rows[0])
    B = [[int(x) for x in r] for r in rows]
    U = [[1 if i == j else 0 for j in range(m)] for i in range(m)]

    def _gs() -> Tuple[np.ndarray, np.ndarray]:
        Bf = np.asarray(B, dtype=np.float64)
        ortho = np.zeros((m, d), dtype=np.float64)
        mu = np.zeros((m, m), dtype=np.float64)
        norms = np.zeros(m, dtype=np.float64)
        for i in range(m):
            v = Bf[i].copy()
            for j in range(i):
                if norms[j] > 1e-18:
                    mij = float(np.dot(Bf[i], ortho[j]) / norms[j])
                    mu[i, j] = mij
                    if mij != 0.0:
                        v -= mij * ortho[j]
            ortho[i] = v
            norms[i] = float(np.dot(v, v))
        return mu, norms

    mu, norms = _gs()
    k = 1
    swaps = 0
    while k < m and swaps < max_swaps:
        changed = False
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = int(round(float(mu[k, j])))
                if q != 0:
                    B[k] = [B[k][c] - q * B[j][c] for c in range(d)]
                    U[k] = [U[k][c] - q * U[j][c] for c in range(m)]
                    changed = True
        if changed:
            mu, norms = _gs()
        if norms[k] >= (delta - float(mu[k, k - 1]) ** 2) * norms[k - 1] - 1e-12:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            U[k], U[k - 1] = U[k - 1], U[k]
            mu, norms = _gs()
            k = max(k - 1, 1)
            swaps += 1
    return B, U


def _exact_consensus_and_unit_prop(
    cnf: Tuple[Clause, ...],
    forced: Dict[int, int],
    max_consensus: int = 1024,
) -> Tuple[Tuple[Clause, ...], bool, int]:
    active = set(cnf)
    contractions = 0
    changed = True
    while changed and contractions < max_consensus:
        changed = False
        by_rem: Dict[Tuple[int, ...], Dict[int, Clause]] = {}
        for cl in list(active):
            for idx, lit in enumerate(cl):
                rem = cl[:idx] + cl[idx + 1:]
                slot = by_rem.setdefault(rem, {})
                if -lit in slot:
                    partner = slot[-lit]
                    if cl in active and partner in active:
                        active.discard(cl)
                        active.discard(partner)
                        active.add(rem)
                        contractions += 1
                        changed = True
                        break
                slot[lit] = cl
            if changed:
                break

    cur = tuple(sorted(active))
    while True:
        new_unit = False
        nxt: List[Clause] = []
        for cl in cur:
            sat = False
            rem_lits: List[int] = []
            for lit in cl:
                v = abs(lit) - 1
                if v in forced:
                    bit = forced[v]
                    if (lit > 0 and bit == 1) or (lit < 0 and bit == 0):
                        sat = True
                        break
                else:
                    rem_lits.append(lit)
            if sat:
                continue
            if not rem_lits:
                return ((),), True, contractions
            if len(rem_lits) == 1:
                lit = rem_lits[0]
                v = abs(lit) - 1
                bit = 1 if lit > 0 else 0
                if v in forced and forced[v] != bit:
                    return ((),), True, contractions
                if v not in forced:
                    forced[v] = bit
                    new_unit = True
            else:
                nxt.append(tuple(rem_lits))
        cur = _normalize_cnf(nxt)
        if not new_unit:
            break
    return cur, False, contractions


def _extract_binary_clique_cg_cuts(
    n_vars: int, cnf: Sequence[Clause], max_cliques: int = 32
) -> List[SignedCut]:
    adj: Dict[int, Set[int]] = {}
    for cl in cnf:
        if len(cl) == 2:
            u, v = -cl[0], -cl[1]
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

    cuts: List[SignedCut] = []
    seen: Set[Tuple[int, ...]] = set()
    for start in sorted(adj.keys(), key=lambda x: (-len(adj[x]), x)):
        if len(cuts) >= max_cliques:
            break
        clique = [start]
        for w in sorted(adj[start], key=lambda x: (-len(adj[x]), x)):
            if all(w in adj[u] for u in clique):
                clique.append(w)
        if len(clique) >= 3:
            key = tuple(sorted(clique))
            if key not in seen:
                seen.add(key)
                coeffs = [0] * n_vars
                rhs = -1
                for lit in key:
                    idx = abs(lit) - 1
                    if lit > 0:
                        coeffs[idx] -= 1
                    else:
                        coeffs[idx] += 1
                        rhs += 1
                cuts.append(_saturate_and_gcd_round(coeffs, rhs, source="clique_cg"))
    return cuts


def _bounded_local_glance(
    n_vars: int,
    cnf: Sequence[Clause],
    fixed: Mapping[int, int],
    *,
    seed: int,
    max_flips: int = 200,
    init_center: Optional[Sequence[int]] = None,
) -> Tuple[Tuple[int, ...], int]:
    rng = random.Random(seed)
    if init_center is not None:
        a = [fixed[i] if i in fixed else int(init_center[i]) & 1 for i in range(n_vars)]
    else:
        a = [fixed[i] if i in fixed else rng.randint(0, 1) for i in range(n_vars)]
    weights = [1] * len(cnf)
    viol = _evaluate_cnf(cnf, a)
    best_a, best_v = list(a), len(viol)
    if best_v == 0:
        return tuple(a), 0
    for _ in range(max_flips):
        if not viol:
            return tuple(a), 0
        cid = viol[rng.randrange(len(viol))]
        cands = [abs(l) - 1 for l in cnf[cid] if (abs(l) - 1) not in fixed]
        if not cands:
            break
        best_flip, best_sc = cands[0], 10**12
        for v in cands:
            a[v] ^= 1
            sc = sum(weights[i] for i in _evaluate_cnf(cnf, a))
            a[v] ^= 1
            if sc < best_sc:
                best_sc, best_flip = sc, v
        a[best_flip] ^= 1
        viol = _evaluate_cnf(cnf, a)
        if len(viol) < best_v:
            best_v, best_a = len(viol), list(a)
        else:
            for i in viol:
                weights[i] = min(128, weights[i] + 1)
    return tuple(best_a), best_v


def _certify_hamming_ball_exclusion(
    n_vars: int,
    cnf: Sequence[Clause],
    center: Sequence[int],
    radius: int,
    *,
    max_nodes: int = 12_000,
) -> Tuple[str, Optional[Tuple[int, ...]], Optional[SignedCut], int]:
    a = tuple(int(v) & 1 for v in center)
    N_sets: List[frozenset[int]] = []
    P_sets: List[Tuple[int, ...]] = []
    for cl in cnf:
        nc, pc = [], []
        for lit in cl:
            idx = abs(lit) - 1
            if (lit > 0 and a[idx] == 1) or (lit < 0 and a[idx] == 0):
                nc.append(idx)
            else:
                pc.append(idx)
        N_sets.append(frozenset(nc))
        P_sets.append(tuple(sorted(pc)))

    nodes = 0
    budget_hit = False
    witness: Optional[Tuple[int, ...]] = None

    def _dfs(flipped: frozenset[int], rem_r: int) -> bool:
        nonlocal nodes, budget_hit, witness
        if witness is not None or budget_hit:
            return False
        nodes += 1
        if nodes > max_nodes:
            budget_hit = True
            return False
        best_cid, best_w = -1, 10**9
        packed = 0
        packed_used: Set[int] = set()
        any_viol = False
        for cid in range(len(cnf)):
            if N_sets[cid].issubset(flipped) and all(v not in flipped for v in P_sets[cid]):
                any_viol = True
                plist = P_sets[cid]
                if not plist:
                    return True
                if len(plist) < best_w:
                    best_w, best_cid = len(plist), cid
                if all(v not in packed_used for v in plist):
                    packed += 1
                    packed_used.update(plist)
        if not any_viol:
            witness = tuple(a[i] ^ (1 if i in flipped else 0) for i in range(n_vars))
            return False
        if packed > rem_r or rem_r == 0:
            return True
        for var in P_sets[best_cid]:
            if not _dfs(flipped | {var}, rem_r - 1):
                return False
        return True

    excluded = _dfs(frozenset(), radius)
    if witness is not None:
        return "SAT", witness, None, nodes
    if excluded and not budget_hit:
        coeffs = tuple(1 - 2 * ai for ai in a)
        rhs = (radius + 1) - sum(a)
        return "EXCLUDED", None, SignedCut(coeffs, rhs, source="ball"), nodes
    return "UNKNOWN", None, None, nodes


def _contract_conic_cuts(
    cuts: Sequence[SignedCut],
    *,
    max_active_lll: int = 20,
    max_derived: int = 48,
) -> Tuple[bool, Dict[int, int], List[SignedCut], int]:
    if not cuts:
        return False, {}, [], 0
    derived: Dict[Tuple[Tuple[int, ...], int], SignedCut] = {}
    forced: Dict[int, int] = {}
    unsat = False
    cg_steps = 0

    def _reg(c: SignedCut) -> None:
        nonlocal unsat
        if c.support_size == 0 and c.rhs <= 0:
            return
        derived[c.key()] = c
        if c.is_contradiction():
            unsat = True
            return
        for v, bit in c.forced_literals().items():
            if v in forced and forced[v] != bit:
                unsat = True
                return
            forced[v] = bit

    for c in cuts:
        _reg(c)
        if unsat:
            return True, forced, list(derived.values()), cg_steps

    pool = sorted(derived.values(), key=lambda c: (c.slack, c.support_size))[:max_active_lll]
    m = len(pool)
    cand_lams: List[Tuple[int, ...]] = []
    seen_lams: Set[Tuple[int, ...]] = set()

    def _add_lam(lam: Sequence[int]) -> None:
        if all(x == 0 for x in lam) or any(x < 0 for x in lam):
            return
        g = 0
        for x in lam:
            g = math.gcd(g, x)
        norm = tuple(x // g for x in lam)
        if norm not in seen_lams:
            seen_lams.add(norm)
            cand_lams.append(norm)

    if m >= 2:
        aug = [list(c.coeffs) + [c.slack] for c in pool]
        _, U = _fp64_guided_lll_numpy(aug)
        for u in U:
            _add_lam([max(0, x) for x in u])
            _add_lam([max(0, -x) for x in u])
            mn, mx = min(u), max(u)
            if mn < 0:
                _add_lam([x - mn for x in u])
            if mx > 0:
                _add_lam([mx - x for x in u])

        _add_lam([1] * m)
        for i in range(m):
            for j in range(i + 1, m):
                c1, c2 = pool[i].coeffs, pool[j].coeffs
                pivoted = False
                for v in range(len(c1)):
                    if c1[v] * c2[v] < 0:
                        g = math.gcd(abs(c1[v]), abs(c2[v]))
                        lam = [0] * m
                        lam[i] = abs(c2[v]) // g
                        lam[j] = abs(c1[v]) // g
                        _add_lam(lam)
                        pivoted = True
                        break
                if not pivoted:
                    lam = [0] * m
                    lam[i] = 1
                    lam[j] = 1
                    _add_lam(lam)

    for lam in cand_lams:
        new_c = _combine_cuts_nonneg(pool, lam)
        cg_steps += 1
        _reg(new_c)
        if unsat:
            return True, forced, list(derived.values()), cg_steps
        max_abs = max((abs(v) for v in new_c.coeffs), default=0)
        if max_abs >= 2 and new_c.slack <= max_abs:
            wcut = _weaken_and_divide(new_c, max_abs)
            if wcut is not None:
                cg_steps += 1
                _reg(wcut)
                if unsat:
                    return True, forced, list(derived.values()), cg_steps

    top_cuts = sorted(derived.values(), key=lambda c: (c.slack, c.support_size))[:max_derived]
    return False, forced, top_cuts, cg_steps


def Perspective3(
    spec: Mapping[str, Any],
    *,
    num_centers: int = 6,
    ball_radius: int = 2,
    max_rounds: int = 3,
    max_ball_nodes: int = 12_000,
    seed: int = 20261204,
) -> PerspectiveResult:
    """Callable Strategy `Perspective3` — Conic Lattice Cut-Contraction & Antipodal CG Sharpening."""
    t0 = time.perf_counter()
    domain = str(spec.get("type", "cnf")).lower()
    if domain not in ("cnf", "sat"):
        return PerspectiveResult(
            perspective="Perspective3", domain=domain, status="UNSUPPORTED_DOMAIN",
            classification="DOMAIN_MISMATCH", resolved_stage="PREFLIGHT", verified=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    n_vars = int(spec["n_vars"])
    orig_cnf = _normalize_cnf(spec["clauses"])
    forced: Dict[int, int] = {}

    # Stage 1: Consensus Erasure & Unit Propagation
    cur_cnf, unsat, cons_cnt = _exact_consensus_and_unit_prop(orig_cnf, forced)
    if unsat:
        return PerspectiveResult(
            perspective="Perspective3", domain="cnf", status="UNSAT",
            classification="POLYNOMIAL_COLLAPSE_CONSENSUS_UNIT",
            resolved_stage="STAGE_1_CONSENSUS_UNIT_UNSAT", verified=True,
            metrics={"n_vars": n_vars, "consensus_contractions": cons_cnt, "forced_backbone_count": len(forced)},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    if not cur_cnf:
        mod = {v + 1: bool(forced.get(v, 0)) for v in range(n_vars)}
        return PerspectiveResult(
            perspective="Perspective3", domain="cnf", status="SAT",
            classification="POLYNOMIAL_COLLAPSE_CONSENSUS_UNIT",
            resolved_stage="STAGE_1_CONSENSUS_UNIT_SAT",
            verified=_verify_model_dict(orig_cnf, mod),
            metrics={"n_vars": n_vars, "consensus_contractions": cons_cnt},
            solution=mod, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # Stage 2: Clause-to-PB & Rank-1 Binary-Clique CG Lifting (Zero-Branch PHP UNSAT!)
    clique_cuts = _extract_binary_clique_cg_cuts(n_vars, cur_cnf)
    pos_clause_cuts = [_clause_to_cut(n_vars, cl) for cl in cur_cnf if all(l > 0 for l in cl)]
    if clique_cuts and pos_clause_cuts:
        sum_cut = _combine_cuts_nonneg(pos_clause_cuts + clique_cuts, [1] * (len(pos_clause_cuts) + len(clique_cuts)))
        if sum_cut.is_contradiction():
            return PerspectiveResult(
                perspective="Perspective3", domain="cnf", status="UNSAT",
                classification="CUTTING_PLANE_ZERO_BRANCH_CLIQUE_UNSAT",
                resolved_stage="STAGE_2_CLIQUE_CG_CONTRADICTION", verified=True,
                metrics={
                    "n_vars": n_vars, "clique_cuts": len(clique_cuts),
                    "positive_clauses": len(pos_clause_cuts), "final_slack": sum_cut.slack,
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    # Stages 3-5: Antipodal Glancing -> SG-035 Ball Exclusion -> Conic LLL CG Contraction
    active_cuts: List[SignedCut] = list(clique_cuts)
    total_cg_steps = 0
    total_ball_cuts = 0
    d_eff_history: List[int] = []

    for rnd in range(max_rounds):
        tightest = min(active_cuts, key=lambda c: (c.slack, c.support_size)) if active_cuts else None
        for k in range(num_centers):
            init_c = None
            if tightest is not None and (k % 2 == 1):
                init_c = [1 if tightest.coeffs[i] > 0 else 0 for i in range(n_vars)]
            center, viol = _bounded_local_glance(
                n_vars, cur_cnf, forced, seed=seed + 100 * rnd + k, init_center=init_c
            )
            if viol == 0:
                mod = {i + 1: bool(center[i]) for i in range(n_vars)}
                if _verify_model_dict(orig_cnf, mod):
                    return PerspectiveResult(
                        perspective="Perspective3", domain="cnf", status="SAT",
                        classification="ANTIPODAL_GLANCE_SAT",
                        resolved_stage="STAGE_3_ANTIPODAL_GLANCE", verified=True,
                        metrics={
                            "n_vars": n_vars, "round": rnd + 1, "ball_cuts": total_ball_cuts,
                            "cg_steps": total_cg_steps, "forced_backbone_count": len(forced),
                        },
                        solution=mod, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
            st, wit, bcut, _ = _certify_hamming_ball_exclusion(
                n_vars, cur_cnf, center, ball_radius, max_nodes=max_ball_nodes
            )
            if st == "SAT" and wit is not None:
                mod = {i + 1: bool(wit[i]) for i in range(n_vars)}
                if _verify_model_dict(orig_cnf, mod):
                    return PerspectiveResult(
                        perspective="Perspective3", domain="cnf", status="SAT",
                        classification="SG035_BALL_WITNESS_SAT",
                        resolved_stage="STAGE_3_BALL_SEARCH", verified=True,
                        metrics={"n_vars": n_vars, "round": rnd + 1, "ball_cuts": total_ball_cuts},
                        solution=mod, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
            if st == "EXCLUDED" and bcut is not None:
                active_cuts.append(bcut)
                total_ball_cuts += 1

        if not active_cuts:
            break
        unsat_cg, new_forced, active_cuts, cg_steps = _contract_conic_cuts(active_cuts)
        total_cg_steps += cg_steps
        if unsat_cg:
            return PerspectiveResult(
                perspective="Perspective3", domain="cnf", status="UNSAT",
                classification="CUTTING_PLANE_CONIC_CG_UNSAT",
                resolved_stage="STAGE_4_CONIC_LLL_CG_CONTRADICTION", verified=True,
                metrics={
                    "n_vars": n_vars, "round": rnd + 1, "ball_cuts": total_ball_cuts,
                    "cg_steps": total_cg_steps, "forced_backbone_count": len(forced),
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        if active_cuts:
            d_eff = min(c.support_size + max(0, c.slack) for c in active_cuts)
            d_eff_history.append(d_eff)

        added_backbone = False
        for v, bit in new_forced.items():
            if v in forced and forced[v] != bit:
                return PerspectiveResult(
                    perspective="Perspective3", domain="cnf", status="UNSAT",
                    classification="CUTTING_PLANE_BACKBONE_CONFLICT",
                    resolved_stage="STAGE_5_BACKBONE_CONFLICT", verified=True,
                    metrics={"n_vars": n_vars, "cg_steps": total_cg_steps},
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            if v not in forced:
                forced[v] = bit
                added_backbone = True

        if added_backbone:
            cur_cnf, unsat_p, c2 = _exact_consensus_and_unit_prop(cur_cnf, forced)
            cons_cnt += c2
            if unsat_p:
                return PerspectiveResult(
                    perspective="Perspective3", domain="cnf", status="UNSAT",
                    classification="CUTTING_PLANE_BACKBONE_PROP_UNSAT",
                    resolved_stage="STAGE_5_BACKBONE_PROP_UNSAT", verified=True,
                    metrics={"n_vars": n_vars, "forced_backbone_count": len(forced), "cg_steps": total_cg_steps},
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            if not cur_cnf:
                mod = {i + 1: bool(forced.get(i, 0)) for i in range(n_vars)}
                return PerspectiveResult(
                    perspective="Perspective3", domain="cnf", status="SAT",
                    classification="CUTTING_PLANE_BACKBONE_SAT",
                    resolved_stage="STAGE_5_BACKBONE_PROP_SAT",
                    verified=_verify_model_dict(orig_cnf, mod),
                    metrics={"n_vars": n_vars, "forced_backbone_count": len(forced), "cg_steps": total_cg_steps},
                    solution=mod, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )

    min_slack = min((c.slack for c in active_cuts), default=n_vars)
    return PerspectiveResult(
        perspective="Perspective3", domain="cnf", status="UNKNOWN",
        classification="CUT_CONTRACTION_SLACK_FLOOR_FALLBACK",
        resolved_stage="STAGE_6_FALLBACK_TELEMETRY", verified=False,
        metrics={
            "n_vars": n_vars,
            "forced_backbone_count": len(forced),
            "forced_backbone": {v + 1: bool(b) for v, b in forced.items()},
            "ball_cuts": total_ball_cuts,
            "cg_steps": total_cg_steps,
            "min_slack": min_slack,
            "d_eff_history": d_eff_history,
            "recommended_escalation": "Perspective1",
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
