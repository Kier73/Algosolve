"""
algosolve.perspective4_macaulay — Perspective4: Polynomial Calculus / Macaulay-XL
Degree-2 Annihilation & F_2 Nullstellensatz Engine for SAT/CNF.

Exact Order of Operations:
  Stage 0: Iterated Unit Propagation (BCP)
  Stage 1: Exact CNF -> Degree-<=3 ANF Translation in F_2[x]/(x_i^2 - x_i) + Semantic XORs
  Stage 2: Semantic Degree-2 Gate Extraction (subsumption-closed truth-table nullspace)
  Stage 3: Cubic S-Polynomial Cancellation & Courtois-Meier Degree-2 Annihilators (x_v * f)
  Stage 4: Sparse Graded Degree-2 Macaulay / ElimLin F_2 RREF + Bosphorus Unit Rule + 1=0 Refutation
  Stage 5: Residual 2-SAT Collapse or Fail-Closed Degree-2 Rank Ceiling Telemetry
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .gf2 import gf2_nullspace
from .perspectives import PerspectiveResult, _verify_cnf_model, solve_2sat_tarjan
from .sat import extract_semantic_xors, solve_cnf

Clause = List[int]
Monomial = Tuple[int, ...]
Poly = Set[Monomial]


def _poly_mul_var(p: Poly, v: int) -> Poly:
    out: Poly = set()
    for m in p:
        nm = m if v in m else tuple(sorted(m + (v,)))
        if nm in out:
            out.remove(nm)
        else:
            out.add(nm)
    return out


def _poly_deg(p: Poly) -> int:
    return max((len(m) for m in p), default=-1)


def _clause_to_anf(clause: Sequence[int]) -> Poly:
    poly: Poly = {()}
    for lit in clause:
        v = abs(lit)
        poly = (poly ^ _poly_mul_var(poly, v)) if lit > 0 else _poly_mul_var(poly, v)
    return poly


def _unit_propagate_cnf(
    clauses: Sequence[Clause],
    init_assign: Optional[Mapping[int, bool]] = None,
) -> Tuple[bool, Dict[int, bool], List[Clause]]:
    assigned: Dict[int, bool] = dict(init_assign or {})
    cur: List[Clause] = []
    for cl in clauses:
        seen: Dict[int, int] = {}
        taut = False
        for lit in cl:
            v, s = abs(lit), (1 if lit > 0 else -1)
            if v in seen:
                if seen[v] != s:
                    taut = True
                    break
            else:
                seen[v] = s
        if not taut:
            cur.append([v * s for v, s in seen.items()])

    changed = True
    while changed:
        changed = False
        nxt: List[Clause] = []
        for cl in cur:
            sat = False
            rem: List[int] = []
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
            if not rem:
                return False, assigned, []
            if len(rem) == 1:
                v, val = abs(rem[0]), (rem[0] > 0)
                if v in assigned and assigned[v] != val:
                    return False, assigned, []
                assigned[v] = val
                changed = True
            else:
                nxt.append(rem)
        cur = nxt
    return True, assigned, cur


def _extract_semantic_deg2_gates(clauses: Sequence[Clause], max_support: int = 5) -> List[Poly]:
    small_clauses: List[Tuple[Tuple[int, ...], int]] = []
    by_supp: Dict[Tuple[int, ...], int] = defaultdict(int)

    for cl in clauses:
        k = len(cl)
        if k < 2 or k > max_support:
            continue
        supp = tuple(sorted(abs(l) for l in cl))
        lit_sign = {abs(l): (1 if l > 0 else 0) for l in cl}
        forb_idx = 0
        for i, v in enumerate(supp):
            if lit_sign[v] == 0:
                forb_idx |= (1 << i)
        by_supp[supp] |= (1 << forb_idx)
        small_clauses.append((supp, forb_idx))

    var_to_supps: Dict[int, List[Tuple[int, ...]]] = defaultdict(list)
    for s in by_supp:
        if len(s) >= 3:
            for v in s:
                var_to_supps[v].append(s)

    for sub_s, sub_forb in small_clauses:
        if len(sub_s) >= max_support:
            continue
        sub_set = set(sub_s)
        for sup_s in var_to_supps.get(sub_s[0], ()):
            if len(sup_s) <= len(sub_s) or not sub_set.issubset(sup_s):
                continue
            req_mask = req_val = 0
            for i, v in enumerate(sub_s):
                p = sup_s.index(v)
                req_mask |= (1 << p)
                if (sub_forb >> i) & 1:
                    req_val |= (1 << p)
            mask = by_supp[sup_s]
            for a in range(1 << len(sup_s)):
                if (a & req_mask) == req_val:
                    mask |= (1 << a)
            by_supp[sup_s] = mask

    extracted: List[Poly] = []
    seen_polys: Set[Tuple[Monomial, ...]] = set()
    for supp, forb_mask in by_supp.items():
        k = len(supp)
        if k < 3:
            continue
        allowed_mask = ((1 << (1 << k)) - 1) ^ forb_mask
        if allowed_mask == 0:
            return [{()}]
        if forb_mask.bit_count() < (1 << (k - 2)):
            continue

        monos: List[Monomial] = [()] + [(v,) for v in supp] + [
            (supp[i], supp[j]) for i in range(k) for j in range(i + 1, k)
        ]
        n_cols = len(monos)
        eval_rows: List[int] = []
        for a in range(1 << k):
            if not ((allowed_mask >> a) & 1):
                continue
            row = 1
            col = 1
            for i in range(k):
                if (a >> i) & 1:
                    row |= (1 << col)
                col += 1
            for i in range(k):
                bi = (a >> i) & 1
                for j in range(i + 1, k):
                    if bi and ((a >> j) & 1):
                        row |= (1 << col)
                    col += 1
            eval_rows.append(row)

        for vec in gf2_nullspace(eval_rows, n_cols):
            p = {monos[c] for c in range(n_cols) if (vec >> c) & 1}
            if p:
                key = tuple(sorted(p))
                if key not in seen_polys:
                    seen_polys.add(key)
                    extracted.append(p)
    return extracted


def _courtois_meier_deg2_annihilators(poly: Poly) -> List[Poly]:
    quad_monos = [m for m in poly if len(m) == 2]
    if not quad_monos:
        return []
    common = set(quad_monos[0])
    for m in quad_monos[1:]:
        common.intersection_update(m)
        if not common:
            return []
    out: List[Poly] = []
    for v in sorted(common):
        ann = _poly_mul_var(poly, v)
        if ann and ann != poly and _poly_deg(ann) <= 2:
            out.append(ann)
    return out


def _substitute_poly(
    poly: Poly,
    units: Mapping[int, int],
    equivs: Mapping[int, Tuple[int, int]],
) -> Poly:
    if not units and not equivs:
        return set(poly)
    out: Poly = set()
    for m in poly:
        term: Poly = {()}
        zero = False
        for v in m:
            if v in units:
                if units[v] == 0:
                    zero = True
                    break
            elif v in equivs:
                rep, par = equivs[v]
                term = _poly_mul_var(term, rep) if par == 0 else (term ^ _poly_mul_var(term, rep))
            else:
                term = _poly_mul_var(term, v)
        if not zero:
            out ^= term
    return out


def _macaulay_deg2_rref(polys: Sequence[Poly], max_monomials: int = 65536) -> Dict[str, Any]:
    deg2_list = sorted({m for p in polys for m in p if len(m) == 2})
    deg1_list = sorted({m for p in polys for m in p if len(m) == 1})
    n_cols = 1 + len(deg1_list) + len(deg2_list)
    if n_cols > max_monomials:
        return {"budget_exceeded": True, "n_cols": n_cols, "n_deg2_cols": len(deg2_list)}

    idx_to_mono: List[Monomial] = [()] + deg1_list + deg2_list
    col_of = {m: i for i, m in enumerate(idx_to_mono)}
    deg2_start = 1 + len(deg1_list)

    piv: Dict[int, int] = {}
    for p in polys:
        if not p:
            continue
        x = 0
        for m in p:
            x |= (1 << col_of[m])
        while x:
            b = x.bit_length() - 1
            if b in piv:
                x ^= piv[b]
            else:
                bit_mask = 1 << b
                for pb, prow in list(piv.items()):
                    if prow & bit_mask:
                        piv[pb] = prow ^ x
                piv[b] = x
                break

    nullstellensatz_unsat = (0 in piv and piv[0] == 1)
    linear_rows: List[Poly] = []
    units: Dict[int, int] = {}
    equivs: Dict[int, Tuple[int, int]] = {}
    unit_conflict = False

    def _add_unit(v: int, val: int) -> None:
        nonlocal unit_conflict
        if v in units and units[v] != val:
            unit_conflict = True
        else:
            units[v] = val

    for b, row in piv.items():
        if b == 0:
            continue
        p_out: Poly = set()
        tmp = row
        while tmp:
            lsb = tmp & -tmp
            p_out.add(idx_to_mono[lsb.bit_length() - 1])
            tmp ^= lsb
        if b < deg2_start:
            linear_rows.append(p_out)
            vars_in = sorted(m[0] for m in p_out if len(m) == 1)
            const_bit = 1 if () in p_out else 0
            if len(vars_in) == 1:
                _add_unit(vars_in[0], const_bit)
            elif len(vars_in) == 2:
                equivs[vars_in[1]] = (vars_in[0], const_bit)
        else:
            if len(p_out) == 2 and () in p_out:
                quad = next((m for m in p_out if len(m) == 2), None)
                if quad is not None:
                    _add_unit(quad[0], 1)
                    _add_unit(quad[1], 1)

    return {
        "budget_exceeded": False,
        "nullstellensatz_unsat": nullstellensatz_unsat or unit_conflict,
        "n_cols": n_cols,
        "n_deg2_cols": len(deg2_list),
        "rank_total": len(piv),
        "rank_deg2": sum(1 for b in piv if b >= deg2_start),
        "linear_rank": len(linear_rows),
        "linear_rows": linear_rows,
        "units": units,
        "equivs": equivs,
    }


def Perspective4(
    spec: Mapping[str, Any],
    *,
    max_xl_rounds: int = 8,
    max_monomials: int = 65536,
    enable_cm_annihilators: bool = True,
    max_gate_support: int = 5,
    max_cdcl_conflicts: int = 50000,
    use_cdcl_fallback: bool = True,
) -> PerspectiveResult:
    """Callable Strategy `Perspective4` — Polynomial Calculus / Macaulay-XL Degree-2
    Annihilation & F_2 Nullstellensatz Engine for SAT/CNF."""
    t0 = time.perf_counter()
    domain = str(spec.get("type", "cnf")).lower()
    if domain not in ("cnf", "sat"):
        return PerspectiveResult(
            perspective="Perspective4", domain=domain, status="UNSUPPORTED_DOMAIN",
            classification="DOMAIN_MISMATCH", resolved_stage="PREFLIGHT", verified=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    n_vars = int(spec["n_vars"])
    orig_clauses: List[Clause] = [list(c) for c in spec["clauses"]]

    ok, assigned, cur_clauses = _unit_propagate_cnf(orig_clauses)
    if not ok:
        return PerspectiveResult(
            perspective="Perspective4", domain="cnf", status="UNSAT",
            classification="POLYNOMIAL_COLLAPSE_UNIT_PROP",
            resolved_stage="STAGE_0_UNIT_UNSAT", verified=True,
            metrics={"n_vars": n_vars, "nullstellensatz_refuted": True},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    if not cur_clauses:
        full_mod = {v: assigned.get(v, False) for v in range(1, n_vars + 1)}
        return PerspectiveResult(
            perspective="Perspective4", domain="cnf", status="SAT",
            classification="POLYNOMIAL_COLLAPSE_UNIT_PROP",
            resolved_stage="STAGE_0_UNIT_SAT",
            verified=_verify_cnf_model(orig_clauses, full_mod),
            metrics={"n_vars": n_vars}, solution=full_mod,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    total_sem = total_cm = total_spoly = total_units = total_equivs = xl_rounds = 0
    learned_units: Dict[int, int] = {v: (1 if val else 0) for v, val in assigned.items()}
    learned_equivs: Dict[int, Tuple[int, int]] = {}
    carried_linear: List[Poly] = []
    last_rref: Dict[str, Any] = {}
    budget_obstructed = False

    def _build_metrics(null_ref: bool = False) -> Dict[str, Any]:
        lin_rank = last_rref.get("linear_rank", 0)
        return {
            "n_vars": n_vars,
            "xl_rounds": xl_rounds,
            "semantic_deg2_gates": total_sem,
            "cm_annihilators_added": total_cm,
            "cubic_s_poly_reductions": total_spoly,
            "macaulay_cols_deg2": last_rref.get("n_deg2_cols", 0),
            "macaulay_rank_total": last_rref.get("rank_total", 0),
            "linear_rank_harvested": lin_rank,
            "units_harvested": total_units,
            "equivs_harvested": total_equivs,
            "linearization_ratio": round((lin_rank + total_units) / max(n_vars, 1), 4),
            "nullstellensatz_refuted": null_ref,
        }

    for rnd in range(1, max_xl_rounds + 1):
        xl_rounds = rnd
        deg2_polys: List[Poly] = list(carried_linear)
        deg3_by_lead: Dict[Monomial, List[Poly]] = defaultdict(list)

        for cl in cur_clauses:
            if len(cl) <= 3:
                p = _clause_to_anf(cl)
                d = _poly_deg(p)
                if d == 0:
                    return PerspectiveResult(
                        perspective="Perspective4", domain="cnf", status="UNSAT",
                        classification="NULLSTELLENSATZ_DEG2_UNSAT",
                        resolved_stage="STAGE_1_ANF_CONST_UNSAT", verified=True,
                        metrics=_build_metrics(True),
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
                if d <= 2:
                    deg2_polys.append(p)
                elif d == 3:
                    deg3_by_lead[max(m for m in p if len(m) == 3)].append(p)

        xors, xor_units = extract_semantic_xors(n_vars, cur_clauses, max_k=5)
        for v, val in xor_units:
            deg2_polys.append({(v,)} | ({()} if val == 1 else set()))
        for vs, rhs in xors:
            deg2_polys.append({(v,) for v in vs} | ({()} if (rhs & 1) else set()))

        sem_gates = _extract_semantic_deg2_gates(cur_clauses, max_support=max_gate_support)
        if sem_gates == [{()}]:
            return PerspectiveResult(
                perspective="Perspective4", domain="cnf", status="UNSAT",
                classification="NULLSTELLENSATZ_DEG2_UNSAT",
                resolved_stage="STAGE_2_SEMANTIC_GATE_UNSAT", verified=True,
                metrics=_build_metrics(True),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        total_sem += len(sem_gates)
        deg2_polys.extend(sem_gates)

        for plist in deg3_by_lead.values():
            if len(plist) >= 2:
                base = plist[0]
                for other in plist[1:]:
                    diff = base ^ other
                    if diff and _poly_deg(diff) <= 2:
                        deg2_polys.append(diff)
                        total_spoly += 1

        if enable_cm_annihilators:
            cm_new = [ann for p in deg2_polys for ann in _courtois_meier_deg2_annihilators(p)]
            total_cm += len(cm_new)
            deg2_polys.extend(cm_new)

        if learned_units or learned_equivs:
            deg2_polys = [
                sp for p in deg2_polys
                if (sp := _substitute_poly(p, learned_units, learned_equivs))
            ]
        if not deg2_polys:
            break

        rref = _macaulay_deg2_rref(deg2_polys, max_monomials=max_monomials)
        last_rref = rref
        if rref.get("budget_exceeded"):
            budget_obstructed = True
            break

        if rref["nullstellensatz_unsat"]:
            return PerspectiveResult(
                perspective="Perspective4", domain="cnf", status="UNSAT",
                classification="NULLSTELLENSATZ_DEG2_UNSAT",
                resolved_stage="STAGE_4_NULLSTELLENSATZ_REFUTATION", verified=True,
                metrics=_build_metrics(True),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        carried_linear = list(rref["linear_rows"])
        progress = False

        for v, val in rref["units"].items():
            if v in learned_units:
                if learned_units[v] != val:
                    return PerspectiveResult(
                        perspective="Perspective4", domain="cnf", status="UNSAT",
                        classification="NULLSTELLENSATZ_DEG2_UNSAT",
                        resolved_stage="STAGE_4_UNIT_CONFLICT", verified=True,
                        metrics=_build_metrics(True),
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
            else:
                learned_units[v] = val
                assigned[v] = bool(val)
                total_units += 1
                progress = True

        for v, (rep, par) in rref["equivs"].items():
            if v not in learned_equivs and v not in learned_units:
                learned_equivs[v] = (rep, par)
                total_equivs += 1
                progress = True

        if not progress:
            break

        # Rewrite residual clauses with learned units & equivalences
        rewritten: List[Clause] = []
        for cl in cur_clauses:
            ncl: List[int] = []
            for lit in cl:
                v = abs(lit)
                sgn = 1 if lit > 0 else -1
                if v in learned_equivs:
                    rep, par = learned_equivs[v]
                    ncl.append(rep * (-sgn if par else sgn))
                else:
                    ncl.append(lit)
            rewritten.append(ncl)
        ok, assigned, cur_clauses = _unit_propagate_cnf(rewritten, assigned)
        if not ok:
            return PerspectiveResult(
                perspective="Perspective4", domain="cnf", status="UNSAT",
                classification="NULLSTELLENSATZ_DEG2_UNSAT",
                resolved_stage="STAGE_4_ELIMLIN_BCP_UNSAT", verified=True,
                metrics=_build_metrics(True),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        if not cur_clauses:
            # Reconstruct full model including equivalences
            full_mod = {v: assigned.get(v, False) for v in range(1, n_vars + 1)}
            for v, (rep, par) in learned_equivs.items():
                full_mod[v] = (not full_mod[rep]) if par else full_mod[rep]
            return PerspectiveResult(
                perspective="Perspective4", domain="cnf", status="SAT",
                classification="ELIMLIN_FULL_LINEARIZATION_SAT",
                resolved_stage="STAGE_4_ELIMLIN_SAT",
                verified=_verify_cnf_model(orig_clauses, full_mod),
                metrics=_build_metrics(False), solution=full_mod,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    # Stage 5: Pure 2-SAT check or augmented CDCL fallback
    if cur_clauses and all(len(c) <= 2 for c in cur_clauses):
        ok2, m2 = solve_2sat_tarjan(n_vars, cur_clauses)
        if not ok2:
            return PerspectiveResult(
                perspective="Perspective4", domain="cnf", status="UNSAT",
                classification="ELIMLIN_TO_2SAT_COLLAPSE",
                resolved_stage="STAGE_5_2SAT_UNSAT", verified=True,
                metrics=_build_metrics(False),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        full_mod = {v: (m2[v] if (m2 and v in m2) else assigned.get(v, False)) for v in range(1, n_vars + 1)}
        for v, (rep, par) in learned_equivs.items():
            full_mod[v] = (not full_mod[rep]) if par else full_mod[rep]
        return PerspectiveResult(
            perspective="Perspective4", domain="cnf", status="SAT",
            classification="ELIMLIN_TO_2SAT_COLLAPSE",
            resolved_stage="STAGE_5_2SAT_SAT",
            verified=_verify_cnf_model(orig_clauses, full_mod),
            metrics=_build_metrics(False), solution=full_mod,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if not use_cdcl_fallback:
        return PerspectiveResult(
            perspective="Perspective4", domain="cnf", status="UNKNOWN",
            classification="DEGREE2_MACAULAY_RANK_CEILING",
            resolved_stage="STAGE_5_RANK_CEILING", verified=False,
            metrics=_build_metrics(False),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    aug_clauses = list(orig_clauses)
    for v, val in learned_units.items():
        aug_clauses.append([v if val == 1 else -v])
    for v, (rep, par) in learned_equivs.items():
        if par == 0:
            aug_clauses.extend([[v, -rep], [-v, rep]])
        else:
            aug_clauses.extend([[v, rep], [-v, -rep]])
    cdcl = solve_cnf(n_vars, aug_clauses, max_conflicts=max_cdcl_conflicts)
    m = _build_metrics(False)
    m["cdcl_conflicts"] = cdcl["conflicts"]
    return PerspectiveResult(
        perspective="Perspective4", domain="cnf", status=cdcl["status"],
        classification="ELIMLIN_GUIDED_CDCL",
        resolved_stage="STAGE_5_CDCL_FALLBACK",
        verified=(cdcl["status"] in ("SAT", "UNSAT")),
        metrics=m, solution=cdcl.get("model"),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
