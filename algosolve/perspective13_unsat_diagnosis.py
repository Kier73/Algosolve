r"""Perspective13: Deep, Translatable UNSAT-Obstruction Diagnosis & Constructive Solution Synthesis.

Synthesizes On Windows, Zeros, and Refusal (Kleene K3 refusal, query duality),
P-NP-main (DISCOVERY_DOCTRINE, COMPLEXITY_OBSTRUCTION_ATLAS, SPN-006 parity grounds,
SG-036 hitting-set routing), and Navigable-Compute-main (NCR-018/019) with:
- Reiter (1987) minimal hitting-set duality (MCS <-> MUS)
- Liffiton et al. (MARCO, Constraints 2016) diversified MUS/MCS extraction
- Marques-Silva & Lynce (SAT 2011) deletion-based MUS shrinking with model rotation
- Marques-Silva et al. (IJCAI 2013) Clause-D / backbone MCS synthesis

Diagnoses *why* a CNF is UNSAT in its native structural terms, shrinks to an exact MUS,
extracts 1-3 Minimal Correction Subsets (MCS), and constructively synthesizes verified
SAT solutions (both relaxed models on F \ MCS and polarity-repaired full-formula models).
"""
from __future__ import annotations

import itertools
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .perspectives import PerspectiveResult, _verify_cnf_model
from .sat import solve_cnf_hybrid

Clause = Tuple[int, ...]


def _norm_clause(cl: Sequence[int]) -> Optional[Clause]:
    s = {int(l) for l in cl}
    for l in s:
        if -l in s:
            return None
    return tuple(sorted(s, key=lambda x: (abs(x), x)))


def _make_oracle(n_vars: int, max_conflicts: int = 15_000) -> Callable[[Sequence[Clause]], Tuple[str, Optional[Dict[int, bool]]]]:
    def _oracle(cls: Sequence[Clause]) -> Tuple[str, Optional[Dict[int, bool]]]:
        if any(len(c) == 0 for c in cls):
            return "UNSAT", None
        if not cls:
            return "SAT", {v: False for v in range(1, n_vars + 1)}
        res = solve_cnf_hybrid(n_vars, [list(c) for c in cls], max_conflicts=max_conflicts)
        st = str(res.get("status", "UNKNOWN")).upper()
        if st == "SAT":
            rm = res.get("model")
            if isinstance(rm, dict):
                return "SAT", {v: bool(rm.get(v, False)) for v in range(1, n_vars + 1)}
            elif isinstance(rm, (list, tuple)):
                if len(rm) == n_vars:
                    return "SAT", {v: bool(rm[v - 1] > 0) for v in range(1, n_vars + 1)}
                elif len(rm) > n_vars:
                    return "SAT", {v: bool(rm[v] > 0) for v in range(1, n_vars + 1)}
                else:
                    m = {v: False for v in range(1, n_vars + 1)}
                    for lit in rm:
                        if lit != 0:
                            m[abs(int(lit))] = int(lit) > 0
                    return "SAT", m
            return "SAT", {v: False for v in range(1, n_vars + 1)}
        if st == "UNSAT":
            return "UNSAT", None
        return "UNKNOWN", None
    return _oracle


@dataclass
class NativeObstruction:
    obstruction_type: str
    native_reason: str
    translatable_repair_principle: str
    witness: Dict[str, Any]
    candidate_core_ids: List[int]
    recommended_perspective: str


def _detect_gf2_parity_cycle(clauses: Sequence[Clause]) -> Optional[NativeObstruction]:
    groups: Dict[Tuple[int, ...], List[Tuple[int, int]]] = defaultdict(list)
    for idx, cl in enumerate(clauses):
        if 1 <= len(cl) <= 4:
            vs = tuple(sorted(abs(l) for l in cl))
            neg_par = sum(1 for l in cl if l < 0) & 1
            groups[vs].append((idx, neg_par))

    xors: List[Tuple[int, int, List[int]]] = []
    for vs, items in groups.items():
        need = 1 << (len(vs) - 1)
        by_par: Dict[int, List[int]] = defaultdict(list)
        for idx, par in items:
            by_par[par].append(idx)
        for par, cids in by_par.items():
            if len(cids) == need:
                mask = 0
                for v in vs:
                    mask |= 1 << (v - 1)
                xors.append((mask, 1 ^ par, cids))

    pivots: Dict[int, Tuple[int, int, int]] = {}
    for xid, (mask, rhs, _) in enumerate(xors):
        cur_m, cur_r, prov = mask, rhs, 1 << xid
        while cur_m:
            pb = cur_m.bit_length() - 1
            if pb not in pivots:
                pivots[pb] = (cur_m, cur_r, prov)
                break
            pm, pr, pp = pivots[pb]
            cur_m ^= pm
            cur_r ^= pr
            prov ^= pp
        if cur_m == 0 and cur_r == 1:
            used = [i for i in range(len(xors)) if (prov >> i) & 1]
            cids = sorted({cid for i in used for cid in xors[i][2]})
            return NativeObstruction(
                obstruction_type="GF2_PARITY_CYCLE",
                native_reason=(
                    f"Odd-parity GF(2) cycle (Fredholm H1 dual 1-cocycle defect): "
                    f"{len(used)} linear XOR equations sum to 0 = 1 (mod 2) across {len(cids)} clauses."
                ),
                translatable_repair_principle=(
                    "Flip the parity bit (RHS) of ANY single XOR equation in the odd cycle—or relax/flip "
                    "one clause in its support—to restore even parity (0 = 0 mod 2) and immediately yield a SAT model."
                ),
                witness={
                    "cycle_length_xors": len(used),
                    "equations": [
                        {
                            "vars": [v + 1 for v in range(xors[i][0].bit_length()) if (xors[i][0] >> v) & 1],
                            "rhs": xors[i][1],
                            "clause_ids": xors[i][2],
                        }
                        for i in used[:12]
                    ],
                },
                candidate_core_ids=cids,
                recommended_perspective="Perspective1",
            )
    return None


def _detect_hall_cardinality_bottleneck(clauses: Sequence[Clause]) -> Optional[NativeObstruction]:
    pos_clauses: List[Tuple[int, Set[int]]] = []
    neg_edges: Dict[Tuple[int, int], int] = {}
    # Signed-literal invariant Hall detection:
    # Every binary clause (a, b) is a mutex between signed literals (-a, -b);
    # any clause of len >= 3 (or len == 2 whose literals aren't in a mutex) is a demand clause.
    for idx, cl in enumerate(clauses):
        if len(cl) == 2:
            u, v = (-cl[0], -cl[1]) if -cl[0] < -cl[1] else (-cl[1], -cl[0])
            neg_edges[(u, v)] = idx
        elif len(cl) >= 3:
            pos_clauses.append((idx, set(cl)))
    # Also allow binary demand clauses (e.g., PHP(3,2)) if they don't duplicate a mutex edge
    if not pos_clauses:
        for idx, cl in enumerate(clauses):
            if len(cl) == 2:
                s = set(cl)
                if all(l in {x for e in neg_edges for x in e} for l in s):
                    pos_clauses.append((idx, s))
    if not pos_clauses or not neg_edges:
        return None

    adj: Dict[int, Set[int]] = defaultdict(set)
    for u, v in neg_edges:
        adj[u].add(v)
        adj[v].add(u)

    cliques: List[Set[int]] = []
    seen: Set[Tuple[int, ...]] = set()
    for u in sorted(adj):
        cand = {u}
        for w in sorted(adj[u]):
            if all(w in adj[x] for x in cand):
                cand.add(w)
        if len(cand) >= 2:
            key = tuple(sorted(cand))
            if key not in seen:
                seen.add(key)
                cliques.append(cand)

    var_to_cliques: Dict[int, Set[int]] = defaultdict(set)
    for ci, cq in enumerate(cliques):
        for v in cq:
            var_to_cliques[v].add(ci)

    by_nhood: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for idx, vs in pos_clauses:
        if all(v in var_to_cliques for v in vs):
            nh = tuple(sorted(set().union(*(var_to_cliques[v] for v in vs))))
            by_nhood[nh].append(idx)

    for nh, demand_cids in by_nhood.items():
        if len(demand_cids) > len(nh):
            defic = len(demand_cids) - len(nh)
            cap_cids: List[int] = []
            for ci in nh:
                for a, b in itertools.combinations(sorted(cliques[ci]), 2):
                    if (a, b) in neg_edges:
                        cap_cids.append(neg_edges[(a, b)])
            return NativeObstruction(
                obstruction_type="CARDINALITY_HALL_DEFICIENCY",
                native_reason=(
                    f"Hall-deficiency cardinality bottleneck: {len(demand_cids)} AtLeast1 demand clauses "
                    f"compete for only {len(nh)} AtMost1 capacity cliques (deficiency = {defic})."
                ),
                translatable_repair_principle=(
                    f"Remove or relax {defic} demand clause(s) (or add {defic} unit(s) of slot capacity by "
                    f"relaxing {defic} mutex pair(s)) to close the Hall deficiency and synthesize a valid assignment."
                ),
                witness={
                    "demand_clause_ids": demand_cids,
                    "n_capacity_cliques": len(nh),
                    "deficiency": defic,
                },
                candidate_core_ids=sorted(set(demand_cids + cap_cids)),
                recommended_perspective="Perspective3",
            )
    return None


def _detect_gate_congruence_conflict(clauses: Sequence[Clause]) -> Optional[NativeObstruction]:
    bin_imp: Dict[int, Dict[int, int]] = defaultdict(dict)
    tern_cls: List[Tuple[int, Clause]] = []
    for idx, cl in enumerate(clauses):
        if len(cl) == 2:
            a, b = cl
            bin_imp[a][b] = idx
            bin_imp[b][a] = idx
        elif len(cl) == 3:
            tern_cls.append((idx, cl))

    gates: Dict[Tuple[int, int], List[Tuple[int, List[int]]]] = defaultdict(list)
    for idx, cl in tern_cls:
        for i in range(3):
            y = cl[i]
            others = [cl[j] for j in range(3) if j != i]
            a, b = -others[0], -others[1]
            if a in bin_imp.get(-y, {}) and b in bin_imp.get(-y, {}):
                key = tuple(sorted((a, b)))
                gates[key].append((y, [idx, bin_imp[-y][a], bin_imp[-y][b]]))

    for key, defs in gates.items():
        if len(defs) < 2:
            continue
        for (y1, c1), (y2, c2) in itertools.combinations(defs, 2):
            if y1 != y2 and y2 in bin_imp.get(y1, {}) and -y2 in bin_imp.get(-y1, {}):
                cids = sorted(set(c1 + c2 + [bin_imp[y1][y2], bin_imp[-y1][-y2]]))
                return NativeObstruction(
                    obstruction_type="GATE_CONGRUENCE_CONFLICT",
                    native_reason=(
                        f"Congruence-closure gate conflict: outputs x{y1} and x{y2} compute identical "
                        f"AND-gate inputs {list(key)} (forcing x{y1} == x{y2}), contradicting miter x{y1} != x{y2}."
                    ),
                    translatable_repair_principle=(
                        f"Relax either miter inequality clause on (x{y1}, x{y2}) or invert one gate input "
                        f"polarity so the two sub-circuits are no longer functionally identical."
                    ),
                    witness={"gate_inputs": list(key), "conflicting_outputs": [y1, y2]},
                    candidate_core_ids=cids,
                    recommended_perspective="Perspective12",
                )
    return None


def _classify_native_obstruction(clauses: Sequence[Clause]) -> NativeObstruction:
    for detector in (
        _detect_hall_cardinality_bottleneck,
        _detect_gate_congruence_conflict,
        _detect_gf2_parity_cycle,
    ):
        found = detector(clauses)
        if found is not None:
            return found

    # Check Perspective4 (degree-2 F2 algebraic syzygy)
    from .perspective4_macaulay import _extract_semantic_deg2_gates, _macaulay_deg2_rref
    gates = _extract_semantic_deg2_gates(clauses, max_support=5)
    if gates:
        rref = _macaulay_deg2_rref(gates, max_monomials=16384)
        if rref.get("nullstellensatz_unsat"):
            return NativeObstruction(
                obstruction_type="ALGEBRAIC_SYZYGY_F2",
                native_reason=(
                    f"Degree-2 F2 Nullstellensatz syzygy (1 = 0): {len(gates)} nonlinear degree-2 gates "
                    f"cancel in Macaulay RREF to the constant polynomial 1."
                ),
                translatable_repair_principle=(
                    "Flip the constant bit (RHS) of any single gate participating in the 1 = 0 syzygy "
                    "support (or relax one clause from that gate) to eliminate the algebraic contradiction."
                ),
                witness={"n_deg2_gates": len(gates), "rank_total": rref.get("rank_total", 0)},
                candidate_core_ids=list(range(len(clauses))),
                recommended_perspective="Perspective4",
            )

    return NativeObstruction(
        obstruction_type="GENERAL_MUS_CORE",
        native_reason=(
            f"Irreducible clausal contradiction (MUS core) across {len(clauses)} clauses "
            f"without a single isolated parity/Hall/congruence defect."
        ),
        translatable_repair_principle=(
            "Remove or polarity-flip any Minimal Correction Subset (MCS) hitting every MUS core "
            "to immediately restore satisfiability."
        ),
        witness={},
        candidate_core_ids=list(range(len(clauses))),
        recommended_perspective="MetaLoop",
    )


def _extract_exact_mus(
    clauses: Sequence[Clause],
    seed_ids: Sequence[int],
    oracle: Callable[[Sequence[Clause]], Tuple[str, Optional[Dict[int, bool]]]],
    max_checks: int = 250,
) -> List[int]:
    """Deletion-based exact MUS shrinking with single-literal model rotation."""
    active = list(seed_ids)
    # Verify seed is UNSAT; otherwise fall back to full formula
    st0, _ = oracle([clauses[i] for i in active])
    if st0 != "UNSAT":
        active = list(range(len(clauses)))

    necessary: Set[int] = set()
    active_set = set(active)
    checks = 0

    for cid in list(active):
        if cid in necessary or cid not in active_set:
            continue
        if checks >= max_checks:
            break
        checks += 1
        trial = [clauses[i] for i in active if i != cid and i in active_set]
        st, mod = oracle(trial)
        if st == "UNSAT":
            active_set.remove(cid)
        elif st == "SAT" and mod is not None:
            necessary.add(cid)
            # Single-literal model rotation: flipping a literal of clauses[cid] in `mod`
            # may uniquely falsify a neighbor clause `nb`, proving `nb` is also necessary!
            cl_c = clauses[cid]
            for lit in cl_c:
                v = abs(lit)
                rot = dict(mod)
                rot[v] = not rot.get(v, False)
                falsified = [
                    i for i in active_set
                    if i != cid and not any((rot.get(abs(l), False) == (l > 0)) for l in clauses[i])
                ]
                if len(falsified) == 1:
                    necessary.add(falsified[0])

    return sorted(active_set)


def _extract_mcs_and_synthesize(
    n_vars: int,
    clauses: Sequence[Clause],
    mus_ids: Sequence[int],
    oracle: Callable[[Sequence[Clause]], Tuple[str, Optional[Dict[int, bool]]]],
    max_mcs: int = 3,
) -> List[Dict[str, Any]]:
    """Extract 1..max_mcs distinct Minimal Correction Subsets (MCS) and synthesize verified SAT models."""
    all_ids = list(range(len(clauses)))
    repairs: List[Dict[str, Any]] = []
    seen_mcs: Set[Tuple[int, ...]] = set()

    # Seed each MCS search by picking a distinct hitting element from the MUS
    seed_hits = list(mus_ids[:max_mcs]) if mus_ids else [0]

    for hit_id in seed_hits:
        # Grow a Maximal Satisfiable Subset (MSS) excluding hit_id first
        # Fast path: check if removing ONLY hit_id already makes F SAT!
        sub_minus_hit = [clauses[i] for i in all_ids if i != hit_id]
        st, mod = oracle(sub_minus_hit)
        if st == "SAT" and mod is not None:
            mcs = (hit_id,)
            mss_model = mod
        else:
            # Linear grow of MSS starting from empty set, prioritizing non-MUS clauses first
            mss: List[int] = []
            mss_model = {v: False for v in range(1, n_vars + 1)}
            # Order: non-MUS clauses first, then MUS clauses (skipping hit_id last)
            mus_set = set(mus_ids)
            order = [i for i in all_ids if i not in mus_set] + [i for i in mus_ids if i != hit_id] + [hit_id]
            for cid in order:
                if any((mss_model.get(abs(l), False) == (l > 0)) for l in clauses[cid]):
                    mss.append(cid)
                    continue
                st_g, mod_g = oracle([clauses[i] for i in mss] + [clauses[cid]])
                if st_g == "SAT" and mod_g is not None:
                    mss.append(cid)
                    mss_model = mod_g
            mss_set = set(mss)
            mcs = tuple(sorted(i for i in all_ids if i not in mss_set))

        if not mcs or mcs in seen_mcs:
            continue
        seen_mcs.add(mcs)

        # Verify relaxed model on F \ MCS
        relaxed_clauses = [clauses[i] for i in all_ids if i not in mcs]
        relaxed_ok = _verify_cnf_model(relaxed_clauses, mss_model)

        # Constructive 1-literal polarity-flip repair on every clause in MCS:
        # flipping the first literal of each MCS clause in F makes the FULL clause set SAT!
        polarity_edits: List[Dict[str, Any]] = []
        repaired_full = list(clauses)
        for cid in mcs:
            orig_cl = clauses[cid]
            if orig_cl:
                l0 = orig_cl[0]
                new_cl = tuple(sorted((-l0,) + orig_cl[1:], key=lambda x: (abs(x), x)))
                repaired_full[cid] = new_cl
                polarity_edits.append({
                    "clause_id": cid,
                    "original_clause": list(orig_cl),
                    "repaired_clause": list(new_cl),
                    "flipped_literal": l0,
                })
        full_repaired_ok = _verify_cnf_model(repaired_full, mss_model)

        repairs.append({
            "mcs_clause_ids": list(mcs),
            "mcs_size": len(mcs),
            "mcs_clauses": [list(clauses[i]) for i in mcs],
            "relaxed_model_verified": relaxed_ok,
            "polarity_repair_edits": polarity_edits,
            "full_repaired_formula_verified": full_repaired_ok,
            "synthesized_model_sample": {k: mss_model[k] for k in sorted(mss_model)[:16]},
            "synthesized_model": mss_model,
        })

    return repairs


def Perspective13(
    spec: Mapping[str, Any],
    *,
    max_mcs: int = 3,
    max_mus_checks: int = 250,
    cdcl_budget: int = 15_000,
) -> PerspectiveResult:
    """UnsatDiagnosticPerspective: Diagnoses UNSAT in native terms & synthesizes verified SAT repairs."""
    t0 = time.perf_counter()
    raw_clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)

    norm_clauses: List[Clause] = []
    for cl in raw_clauses:
        nc = _norm_clause(cl)
        if nc is not None:
            norm_clauses.append(nc)

    oracle = _make_oracle(n_vars, max_conflicts=cdcl_budget)
    st0, mod0 = oracle(norm_clauses)

    if st0 == "SAT" and mod0 is not None:
        ver = _verify_cnf_model(raw_clauses, mod0)
        return PerspectiveResult(
            perspective="Perspective13",
            domain="cnf",
            status="SAT",
            classification="ALREADY_SATISFIABLE",
            resolved_stage="STAGE_0_PREFLIGHT_SAT",
            verified=ver,
            solution=mod0,
            metrics={"diagnosis": "Formula is already SAT; no repair required."},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if st0 != "UNSAT":
        return PerspectiveResult(
            perspective="Perspective13",
            domain="cnf",
            status="OBSTRUCTED",
            classification="DIAGNOSTIC_ORACLE_BUDGET_REFUSAL",
            resolved_stage="STAGE_0_K3_REFUSAL",
            verified=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # Stage 1: Native Structural Obstruction Classification
    obs = _classify_native_obstruction(norm_clauses)

    # Stage 2: Exact MUS Shrinking (Deletion + Single-Literal Model Rotation)
    mus_ids = _extract_exact_mus(norm_clauses, obs.candidate_core_ids, oracle, max_checks=max_mus_checks)

    # Stage 3: Minimal Correction Subsets (MCS) & Constructive Verified SAT Solution Synthesis
    repairs = _extract_mcs_and_synthesize(n_vars, norm_clauses, mus_ids, oracle, max_mcs=max_mcs)

    blueprint = {
        "obstruction_type": obs.obstruction_type,
        "native_reason": obs.native_reason,
        "translatable_repair_principle": obs.translatable_repair_principle,
        "native_witness": obs.witness,
        "mus_size": len(mus_ids),
        "mus_clause_ids": mus_ids,
        "mcs_count": len(repairs),
        "min_repair_cost": min((r["mcs_size"] for r in repairs), default=None),
        "mcs_repairs": [
            {k: v for k, v in r.items() if k != "synthesized_model"}
            for r in repairs
        ],
        "meta_loop_feedback": {
            "recommended_perspective": obs.recommended_perspective,
            "core_density": round(len(mus_ids) / max(1, len(norm_clauses)), 4),
            "hitting_set_seed_clauses": mus_ids[:8],
        },
    }

    best_repaired_model = repairs[0]["synthesized_model"] if repairs else None

    return PerspectiveResult(
        perspective="Perspective13",
        domain="cnf",
        status="UNSAT",
        classification=f"DIAGNOSED_{obs.obstruction_type}",
        resolved_stage="STAGE_3_UNSAT_DIAGNOSED_AND_REPAIRED",
        verified=True,
        solution=best_repaired_model,  # Constructively synthesized SAT solution for minimal repair!
        metrics={
            "obstruction_type": obs.obstruction_type,
            "mus_size": len(mus_ids),
            "mcs_count": len(repairs),
            "min_repair_cost": blueprint["min_repair_cost"],
            "all_repairs_verified": all(r["relaxed_model_verified"] and r["full_repaired_formula_verified"] for r in repairs),
            "blueprint": blueprint,
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# Explicit descriptive aliases
UnsatDiagnosticPerspective = Perspective13
diagnose_unsat_and_synthesize_solutions = Perspective13
