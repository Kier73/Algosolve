"""MetaLoopPerspective: Cooperative Interleaved Cross-Perspective Meta-Ordering Engine.

Coordinates Perspectives P1, P3, P4, P5, P6, P7, and P8 around a shared two-tier
epistemic blackboard (`BlackboardState`):
- Tier 1A (LOGICAL): model-preserving units, binary clauses, GF(2) RREF basis,
  PB/cardinality cuts, and bounded-treewidth fringe peels (safe for SAT & UNSAT).
- Tier 1B (EQUISAT): epoch-guarded verified symmetry-breaking predicates (SBPs).
- Tier 2 (HEURISTIC): P5 SP/BP marginals & P6 SDP spins (strictly isolated;
  used only for SAT search/decimation, NEVER to certify UNSAT).

When every individual Perspective stalls or fails alone on a chimeric/hybrid CNF,
MetaLoop interleaves partial deductions across rounds until verified collapse.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .perspectives import (
    Perspective1,
    PerspectiveResult,
    _verify_cnf_model,
    extract_cnf_signature,
    solve_2sat_tarjan,
)
from .perspective3_lattice import (
    Perspective3,
    SignedCut,
    _clause_to_cut,
    _extract_binary_clique_cg_cuts,
)
from .perspective4_macaulay import (
    Perspective4,
    _clause_to_anf,
    _courtois_meier_deg2_annihilators,
    _extract_semantic_deg2_gates,
    _macaulay_deg2_rref,
)
from .perspective5_sp_probsat import Perspective5
from .perspective6_spectral_sdp import Perspective6
from .perspective7_treewidth import (
    Perspective7,
    peel_low_width_fringe,
    reconstruct_fringe_witness,
)
from .perspective8_symmetry import Perspective8
from .perspective9_dynamical_ctds import Perspective9
from .perspective10_bitsliced_probe import Perspective10
from .perspective11_active_narrowing_bce import Perspective11, reconstruct_bce_model
from .perspective12_er_congruence import Perspective12
from .perspective13_unsat_diagnosis import Perspective13
from .perspective14_nulla_fp import Perspective14
from .perspective15_ddnnf_compile import Perspective15
from .perspective16_mps_dmrg import Perspective16
from .sat import extract_semantic_xors, solve_cnf_hybrid

Clause = Tuple[int, ...]


def _norm_clause(cl: Sequence[int]) -> Optional[Clause]:
    s = set(int(l) for l in cl)
    for l in s:
        if -l in s:
            return None
    return tuple(sorted(s, key=lambda x: (abs(x), x)))


@dataclass(frozen=True)
class SoundDelta:
    """Tier-1 exact deductions safe for blackboard mutation and UNSAT certification."""
    source: str
    kind: str = "LOGICAL"  # "LOGICAL" or "EQUISAT"
    units: Dict[int, bool] = field(default_factory=dict)
    binary_clauses: Tuple[Clause, ...] = ()
    clauses: Tuple[Clause, ...] = ()
    gf2_equations: Tuple[Tuple[int, int], ...] = ()  # (var_bitmask, rhs_bit)
    pb_cuts: Tuple[SignedCut, ...] = ()
    sbp_clauses: Tuple[Clause, ...] = ()
    unsat_certificate: Optional[str] = None
    sbp_base_epoch: Optional[int] = None
    replace_residual: Optional[Tuple[Clause, ...]] = None
    recon_stack: Tuple[Dict[str, Any], ...] = ()
    bce_stack: Tuple[Any, ...] = ()


@dataclass
class HeuristicHints:
    """Tier-2 non-authoritative guidance (P5 SP/BP, P6 SDP). NEVER certifies UNSAT."""
    sp_marginals: Dict[int, float] = field(default_factory=dict)
    sdp_spins: Dict[int, float] = field(default_factory=dict)
    leverage_order: List[int] = field(default_factory=list)
    source_round: int = 0


@dataclass
class PerspectiveStep:
    perspective: str
    status: str  # "SAT", "UNSAT", "PROGRESS", "STALLED", "OBSTRUCTED"
    sound_delta: Optional[SoundDelta] = None
    heuristic_hints: Optional[HeuristicHints] = None
    candidate_model: Optional[Dict[int, bool]] = None
    elapsed_ms: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)


class BlackboardState:
    """Shared Epistemic Blackboard with cross-channel Tier-1 closure & Tier-2 isolation."""

    MAX_SHARED_BINARY = 8192
    MAX_SHARED_PB_CUTS = 256

    def __init__(self, n_vars: int, clauses: Sequence[Sequence[int]]) -> None:
        self.n_vars: int = n_vars
        self.ext_n_vars: int = n_vars
        self.original_clauses: Tuple[Clause, ...] = tuple(
            c for c in (_norm_clause(cl) for cl in clauses) if c is not None
        )
        self.residual_clauses: Set[Clause] = set(self.original_clauses)
        self.fixed_units: Dict[int, bool] = {}
        self.unit_provenance: Dict[int, str] = {}
        self.binary_clauses: Set[Clause] = {c for c in self.residual_clauses if len(c) == 2}
        self.gf2_basis: Dict[int, Tuple[int, int]] = {}  # pivot_bit -> (mask, rhs)
        self.pb_cuts: Dict[Tuple[Tuple[int, ...], int], SignedCut] = {}
        self.sbp_clauses: Set[Clause] = set()
        self.recon_stacks: List[List[Dict[str, Any]]] = []
        self.bce_stacks: List[List[Any]] = []
        self.sound_epoch: int = 0
        self.has_equisat_reduction: bool = False
        self.unsat_proof: Optional[str] = None
        self.hints: HeuristicHints = HeuristicHints()

        self.propagate_closure(source="INIT")

    def active_vars(self) -> Set[int]:
        return {abs(l) for c in self.residual_clauses for l in c}

    def to_residual_spec(self, include_hints: bool = False) -> Dict[str, Any]:
        spec: Dict[str, Any] = {
            "type": "cnf",
            "n_vars": self.ext_n_vars,
            "clauses": [list(c) for c in self.residual_clauses],
        }
        if include_hints:
            spec["heuristic_hints"] = self.hints
        return spec

    def verify_candidate_model(self, model: Mapping[int, bool]) -> Optional[Dict[int, bool]]:
        """Hard soundness gate: SAT is accepted ONLY if original_clauses are 100% satisfied."""
        full = dict(self.fixed_units)
        for v, val in model.items():
            full[int(v)] = bool(val)
        # Reconstruct any peeled fringe variables in reverse order
        for stack in reversed(self.recon_stacks):
            full = reconstruct_fringe_witness(full, stack)
        for bstack in reversed(self.bce_stacks):
            full = reconstruct_bce_model(full, bstack, self.n_vars)
        proj = {v: bool(full.get(v, False)) for v in range(1, self.n_vars + 1)}
        return proj if _verify_cnf_model(self.original_clauses, proj) else None

    def _insert_gf2_row(self, mask: int, rhs: int) -> Tuple[bool, Optional[Tuple[int, bool]], Optional[Clause]]:
        for v, val in list(self.fixed_units.items()):
            bit = 1 << (v - 1)
            if mask & bit:
                mask ^= bit
                if val:
                    rhs ^= 1
        while mask:
            piv = mask.bit_length() - 1
            if piv in self.gf2_basis:
                bmask, brhs = self.gf2_basis[piv]
                mask ^= bmask
                rhs ^= brhs
            else:
                self.gf2_basis[piv] = (mask, rhs)
                for opiv, (omask, orhs) in list(self.gf2_basis.items()):
                    if opiv != piv and (omask & (1 << piv)):
                        self.gf2_basis[opiv] = (omask ^ mask, orhs ^ rhs)
                pop = mask.bit_count()
                if pop == 1:
                    return True, (piv + 1, bool(rhs)), None
                if pop == 2:
                    v1 = piv + 1
                    v2 = (mask ^ (1 << piv)).bit_length()
                    # x1 ^ x2 = 0 -> (-x1 v x2) & (x1 v -x2); x1 ^ x2 = 1 -> (x1 v x2) & (-x1 v -x2)
                    c1 = tuple(sorted((v1, v2) if rhs == 1 else (-v1, v2), key=lambda x: (abs(x), x)))
                    return True, None, c1
                return True, None, None
        if rhs == 1:
            self.unsat_proof = "GF2_CONTRADICTION(0=1)"
        return False, None, None

    def propagate_closure(self, source: str = "CLOSURE") -> None:
        """Cross-channel Nelson-Oppen / Bosphorus Tier-1 closure."""
        if self.unsat_proof is not None:
            return
        changed = True
        while changed and self.unsat_proof is None:
            changed = False
            # 1. Harvest units from residual clauses
            for cl in list(self.residual_clauses):
                if len(cl) == 0:
                    self.unsat_proof = f"EMPTY_CLAUSE({source})"
                    return
                if len(cl) == 1:
                    lit = cl[0]
                    v, val = abs(lit), lit > 0
                    if v in self.fixed_units:
                        if self.fixed_units[v] != val:
                            self.unsat_proof = f"UNIT_CONFLICT(x{v}:{source})"
                            return
                    else:
                        self.fixed_units[v] = val
                        self.unit_provenance[v] = source
                        changed = True

            # 2. Substitute fixed_units into residual_clauses
            if self.fixed_units:
                nxt: Set[Clause] = set()
                for cl in self.residual_clauses:
                    sat = False
                    rem: List[int] = []
                    for lit in cl:
                        v, pos = abs(lit), lit > 0
                        if v in self.fixed_units:
                            if self.fixed_units[v] == pos:
                                sat = True
                                break
                        else:
                            rem.append(lit)
                    if sat:
                        continue
                    if not rem:
                        self.unsat_proof = f"BCP_CONFLICT({source})"
                        return
                    nc = tuple(rem)
                    if len(nc) == 1:
                        lit = nc[0]
                        v, val = abs(lit), lit > 0
                        if v in self.fixed_units and self.fixed_units[v] != val:
                            self.unsat_proof = f"BCP_UNIT_CONFLICT(x{v}:{source})"
                            return
                        if v not in self.fixed_units:
                            self.fixed_units[v] = val
                            self.unit_provenance[v] = source
                            changed = True
                    nxt.add(nc)
                if len(nxt) != len(self.residual_clauses):
                    changed = True
                self.residual_clauses = nxt

            # 3. Refresh binary clauses & run Tarjan 2-SAT SCC on binaries if non-empty
            self.binary_clauses = {c for c in self.residual_clauses if len(c) == 2}
            if self.binary_clauses:
                bin_vars = sorted({abs(l) for c in self.binary_clauses for l in c})
                v2loc = {v: i + 1 for i, v in enumerate(bin_vars)}
                loc_bins = [[v2loc[abs(l)] if l > 0 else -v2loc[abs(l)] for l in c] for c in self.binary_clauses]
                sat2, _ = solve_2sat_tarjan(len(bin_vars), loc_bins)
                if not sat2:
                    self.unsat_proof = f"BINARY_2SAT_SCC_UNSAT({source})"
                    return

            # 4. Substitute fixed_units into GF(2) basis and harvest weight-1/2 rows
            if self.gf2_basis:
                old_rows = list(self.gf2_basis.values())
                self.gf2_basis.clear()
                for mask, rhs in old_rows:
                    _, u_forced, b_forced = self._insert_gf2_row(mask, rhs)
                    if self.unsat_proof is not None:
                        return
                    if u_forced is not None:
                        v, val = u_forced
                        if v in self.fixed_units and self.fixed_units[v] != val:
                            self.unsat_proof = f"GF2_UNIT_CONFLICT(x{v})"
                            return
                        if v not in self.fixed_units:
                            self.fixed_units[v] = val
                            self.unit_provenance[v] = f"GF2:{source}"
                            changed = True
                    if b_forced is not None and len(self.binary_clauses) < self.MAX_SHARED_BINARY:
                        if b_forced not in self.residual_clauses:
                            self.residual_clauses.add(b_forced)
                            # Also add complementary binary for XOR equivalence
                            a, b = b_forced
                            c2 = tuple(sorted((-a, -b), key=lambda x: (abs(x), x)))
                            self.residual_clauses.add(c2)
                            changed = True

            # 5. Evaluate PB cuts against fixed_units
            if self.pb_cuts:
                for key, cut in list(self.pb_cuts.items()):
                    # Check remaining slack after applying fixed_units
                    lhs_fixed = 0
                    max_rem = 0
                    rem_terms: List[Tuple[int, int]] = []
                    for idx, coef in enumerate(cut.coeffs):
                        if coef == 0:
                            continue
                        v = idx + 1
                        if v in self.fixed_units:
                            val = 1 if self.fixed_units[v] else 0
                            lhs_fixed += coef * val
                        else:
                            if coef > 0:
                                max_rem += coef
                            rem_terms.append((v, coef))
                    # Cut is sum(coef_i * x_i) >= rhs
                    need = cut.rhs - lhs_fixed
                    if max_rem < need:
                        self.unsat_proof = f"PB_CUT_CONTRADICTION({cut.source})"
                        return
                    # Forced literals when slack < |coef|
                    slack = max_rem - need
                    for v, coef in rem_terms:
                        if coef > 0 and slack < coef:
                            if v not in self.fixed_units:
                                self.fixed_units[v] = True
                                self.unit_provenance[v] = f"PB:{cut.source}"
                                changed = True
                        elif coef < 0 and slack < -coef:
                            if v not in self.fixed_units:
                                self.fixed_units[v] = False
                                self.unit_provenance[v] = f"PB:{cut.source}"
                                changed = True

    def ingest_sound(self, delta: SoundDelta) -> Dict[str, int]:
        u0, b0, g0 = len(self.fixed_units), len(self.binary_clauses), len(self.gf2_basis)
        p0, s0, m0 = len(self.pb_cuts), len(self.sbp_clauses), len(self.residual_clauses)

        if delta.kind == "EQUISAT":
            if delta.sbp_base_epoch is not None and delta.sbp_base_epoch != self.sound_epoch:
                return {"units": 0, "binaries": 0, "gf2_rank": 0, "pb_cuts": 0, "sbps": 0, "removed": 0}
            self.has_equisat_reduction = True

        if delta.unsat_certificate:
            self.unsat_proof = f"{delta.source}:{delta.unsat_certificate}"
            self.sound_epoch += 1
            return {"units": 0, "binaries": 0, "gf2_rank": 0, "pb_cuts": 0, "sbps": 0, "removed": m0}

        if delta.replace_residual is not None:
            self.residual_clauses = {c for c in (_norm_clause(cl) for cl in delta.replace_residual) if c is not None}
            if delta.recon_stack:
                self.recon_stacks.append(list(delta.recon_stack))
            if delta.bce_stack:
                self.bce_stacks.append(list(delta.bce_stack))

        for v, val in delta.units.items():
            if v in self.fixed_units and self.fixed_units[v] != bool(val):
                self.unsat_proof = f"UNIT_CONFLICT(x{v}:{delta.source})"
                break
            self.fixed_units[v] = bool(val)
            self.unit_provenance.setdefault(v, delta.source)

        for bc in delta.binary_clauses:
            nc = _norm_clause(bc)
            if nc is not None and len(self.binary_clauses) < self.MAX_SHARED_BINARY:
                self.residual_clauses.add(nc)

        for cl in delta.clauses:
            nc = _norm_clause(cl)
            if nc is not None:
                self.residual_clauses.add(nc)
                for lit in nc:
                    if abs(lit) > self.ext_n_vars:
                        self.ext_n_vars = abs(lit)

        for sc in delta.sbp_clauses:
            nc = _norm_clause(sc)
            if nc is not None:
                self.sbp_clauses.add(nc)
                self.residual_clauses.add(nc)
                for lit in nc:
                    if abs(lit) > self.ext_n_vars:
                        self.ext_n_vars = abs(lit)

        for mask, rhs in delta.gf2_equations:
            self._insert_gf2_row(mask, rhs)
            if self.unsat_proof is not None:
                break

        for cut in delta.pb_cuts:
            if len(self.pb_cuts) < self.MAX_SHARED_PB_CUTS:
                key = (tuple(cut.coeffs), int(cut.rhs))
                self.pb_cuts[key] = cut

        self.propagate_closure(source=delta.source)

        gains = {
            "units": max(0, len(self.fixed_units) - u0),
            "binaries": max(0, len(self.binary_clauses) - b0),
            "gf2_rank": max(0, len(self.gf2_basis) - g0),
            "pb_cuts": max(0, len(self.pb_cuts) - p0),
            "sbps": max(0, len(self.sbp_clauses) - s0),
            "removed": max(0, m0 - len(self.residual_clauses)),
        }
        if any(v > 0 for v in gains.values()) or self.unsat_proof is not None or delta.replace_residual is not None:
            self.sound_epoch += 1
        return gains

    def ingest_hints(self, hints: HeuristicHints, round_idx: int) -> float:
        old_pol = sum(abs(2.0 * p - 1.0) for p in self.hints.sp_marginals.values())
        self.hints.sp_marginals.update(hints.sp_marginals)
        self.hints.sdp_spins.update(hints.sdp_spins)
        if hints.leverage_order:
            self.hints.leverage_order = list(hints.leverage_order)
        self.hints.source_round = round_idx
        new_pol = sum(abs(2.0 * p - 1.0) for p in self.hints.sp_marginals.values())
        return max(0.0, new_pol - old_pol)


# =============================================================================
# Cooperative Perspective Adapters (Harvest Partial Deductions per Round)
# =============================================================================

def _step_p8_symmetry(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    spec = bb.to_residual_spec()
    res = Perspective8(spec, solve_components=False)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective8", "UNSAT", SoundDelta("Perspective8", "EQUISAT", unsat_certificate=res.resolved_stage, sbp_base_epoch=bb.sound_epoch), elapsed_ms=ms)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective8", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    ded = res.metrics.get("partial_deduction")
    if ded is not None and (ded.forced_units or ded.sbp_clauses):
        delta = SoundDelta(
            source="Perspective8",
            kind="EQUISAT",
            units=dict(ded.forced_units),
            sbp_clauses=tuple(ded.sbp_clauses[:64]),
            sbp_base_epoch=bb.sound_epoch,
        )
        return PerspectiveStep("Perspective8", "PROGRESS", sound_delta=delta, elapsed_ms=ms)
    return PerspectiveStep("Perspective8", "STALLED", elapsed_ms=ms)


def _step_p7_treewidth(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    spec = bb.to_residual_spec()
    res = Perspective7(spec, w_max=14, fringe_w_max=4, export_fringe_on_abort=True)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective7", "UNSAT", SoundDelta("Perspective7", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective7", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    fringe = res.metrics.get("fringe_export")
    if fringe is not None and (fringe.eliminated_vars or fringe.derived_units or fringe.derived_binaries):
        units = {abs(l): (l > 0) for l in fringe.derived_units}
        delta = SoundDelta(
            source="Perspective7",
            kind="LOGICAL",
            units=units,
            binary_clauses=tuple(fringe.derived_binaries),
            replace_residual=tuple(fringe.residual_clauses),
            recon_stack=tuple(fringe.reconstruction_stack),
        )
        return PerspectiveStep("Perspective7", "PROGRESS", sound_delta=delta, elapsed_ms=ms)
    return PerspectiveStep("Perspective7", "STALLED", elapsed_ms=ms)


def _step_p4_macaulay(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    res_clauses = list(bb.residual_clauses)
    # Extract semantic degree-2 gates + Courtois-Meier annihilators + Macaulay RREF
    gates = _extract_semantic_deg2_gates(res_clauses, max_support=5)
    polys = list(gates)
    for cl in res_clauses:
        if len(cl) <= 2:
            polys.append(_clause_to_anf(cl))
    polys = [p for p in polys if all(len(m) <= 2 for m in p)]
    for g in gates[:32]:
        polys.extend(_courtois_meier_deg2_annihilators(g))
    if not polys:
        return PerspectiveStep("Perspective4", "STALLED", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3))

    rref = _macaulay_deg2_rref(polys, max_monomials=16384)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if rref.get("nullstellensatz_unsat"):
        return PerspectiveStep("Perspective4", "UNSAT", SoundDelta("Perspective4", "LOGICAL", unsat_certificate="MACAULAY_NULLSTELLENSATZ_1_EQ_0"), elapsed_ms=ms)

    units: Dict[int, bool] = {int(v): bool(val) for v, val in rref.get("units", {}).items()}
    gf2_eqs: List[Tuple[int, int]] = []
    for p in rref.get("linear_rows", ()):
        const = 1 if () in p else 0
        vars_in_p = [m[0] for m in p if len(m) == 1]
        if len(vars_in_p) == 1:
            units[vars_in_p[0]] = bool(const == 1)
        elif len(vars_in_p) >= 2:
            mask = 0
            for v in vars_in_p:
                mask |= 1 << (v - 1)
            gf2_eqs.append((mask, const))

    if units or gf2_eqs:
        delta = SoundDelta("Perspective4", "LOGICAL", units=units, gf2_equations=tuple(gf2_eqs))
        return PerspectiveStep("Perspective4", "PROGRESS", sound_delta=delta, elapsed_ms=ms)
    return PerspectiveStep("Perspective4", "STALLED", elapsed_ms=ms)


def _step_p3_lattice(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    spec = bb.to_residual_spec()
    res = Perspective3(spec)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective3", "UNSAT", SoundDelta("Perspective3", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective3", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    # Harvest binary-clique CG cuts for cooperative sharing
    res_clauses = list(bb.residual_clauses)
    cg_cuts = _extract_binary_clique_cg_cuts(bb.ext_n_vars, res_clauses)
    if cg_cuts:
        delta = SoundDelta("Perspective3", "LOGICAL", pb_cuts=tuple(cg_cuts[:32]))
        return PerspectiveStep("Perspective3", "PROGRESS", sound_delta=delta, elapsed_ms=ms)
    return PerspectiveStep("Perspective3", "STALLED", elapsed_ms=ms)


def _step_p1_cascade(bb: BlackboardState, allow_cdcl: bool = False) -> PerspectiveStep:
    t0 = time.perf_counter()
    res_clauses = [list(c) for c in bb.residual_clauses]
    # Fast XOR harvest into blackboard GF(2) basis
    xors, _ = extract_semantic_xors(bb.ext_n_vars, res_clauses)
    gf2_eqs: List[Tuple[int, int]] = []
    for vs, rhs in xors:
        mask = 0
        for v in vs:
            mask |= 1 << (v - 1)
        gf2_eqs.append((mask, int(rhs) & 1))

    if gf2_eqs and not allow_cdcl:
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return PerspectiveStep("Perspective1", "PROGRESS", SoundDelta("Perspective1", "LOGICAL", gf2_equations=tuple(gf2_eqs)), elapsed_ms=ms)

    spec = bb.to_residual_spec()
    if allow_cdcl:
        res = Perspective1(spec)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if res.status == "UNSAT" and res.verified:
            return PerspectiveStep("Perspective1", "UNSAT", SoundDelta("Perspective1", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
        if res.status == "SAT" and res.verified and res.solution:
            return PerspectiveStep("Perspective1", "SAT", candidate_model=res.solution, elapsed_ms=ms)
        return PerspectiveStep("Perspective1", "STALLED", elapsed_ms=ms)

    # Non-CDCL polynomial stages of P1 (Renamable-Horn / 2-SAT / XOR / small backdoor)
    res = Perspective1(spec, max_cdcl_conflicts=0) if "max_cdcl_conflicts" in Perspective1.__code__.co_varnames else Perspective1(spec)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective1", "UNSAT", SoundDelta("Perspective1", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective1", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    return PerspectiveStep("Perspective1", "STALLED", elapsed_ms=ms)


def _step_p6_spectral(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    spec = bb.to_residual_spec()
    res = Perspective6(spec, max_bm_iters=100, restarts=1)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective6", "UNSAT", SoundDelta("Perspective6", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective6", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    spins = res.metrics.get("sdp_spins") or {}
    if spins:
        hints = HeuristicHints(sdp_spins=dict(spins))
        return PerspectiveStep("Perspective6", "PROGRESS", heuristic_hints=hints, elapsed_ms=ms)
    return PerspectiveStep("Perspective6", "STALLED", elapsed_ms=ms)


def _step_p5_sp_probsat(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    spec = bb.to_residual_spec(include_hints=True)
    res = Perspective5(spec)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective5", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective5", "UNSAT", SoundDelta("Perspective5", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    return PerspectiveStep("Perspective5", "STALLED", elapsed_ms=ms)


# =============================================================================
# MetaLoopPerspective: Dynamic Interleaved Cooperative Meta-Scheduler
# =============================================================================


def _step_p10_bitslice(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    res = Perspective10(bb.to_residual_spec(), max_rounds=2, probe_budget_batches=4)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective10", "UNSAT", SoundDelta("Perspective10", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective10", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    ded = res.metrics.get("deduction")
    if ded is not None and (ded.forced_units or ded.hyper_binary_clauses):
        delta = SoundDelta(
            source="Perspective10",
            kind="LOGICAL",
            units=dict(ded.forced_units),
            binary_clauses=tuple(ded.hyper_binary_clauses[:128]),
        )
        return PerspectiveStep("Perspective10", "PROGRESS", sound_delta=delta, elapsed_ms=ms)
    return PerspectiveStep("Perspective10", "STALLED", elapsed_ms=ms)


def _step_p11_bce_autarky(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    res = Perspective11(bb.to_residual_spec(), max_rounds=6)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective11", "UNSAT", SoundDelta("Perspective11", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective11", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    ded = res.metrics.get("deduction")
    if ded is not None and (ded.verified_units or ded.bce_removed or ded.autarky_collapsed):
        delta = SoundDelta(
            source="Perspective11",
            kind="EQUISAT",
            units=dict(ded.verified_units),
            replace_residual=tuple(ded.residual_clauses),
            bce_stack=tuple(ded.witness_stack),
            sbp_base_epoch=bb.sound_epoch,
        )
        return PerspectiveStep("Perspective11", "PROGRESS", sound_delta=delta, elapsed_ms=ms)
    return PerspectiveStep("Perspective11", "STALLED", elapsed_ms=ms)


def _step_p12_er_congruence(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    res = Perspective12(bb.to_residual_spec(), solve_residual=False, max_bva_vars=32, max_bva_checks=100_000)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective12", "UNSAT", SoundDelta("Perspective12", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    ded = res.metrics.get("deduction")
    if ded is not None and (ded.binary_clauses or ded.bva_steps):
        if ded.binary_clauses:
            delta = SoundDelta("Perspective12", "LOGICAL", binary_clauses=tuple(ded.binary_clauses[:128]))
            return PerspectiveStep("Perspective12", "PROGRESS", sound_delta=delta, elapsed_ms=ms)
        if ded.bva_steps:
            delta = SoundDelta(
                source="Perspective12",
                kind="EQUISAT",
                replace_residual=tuple(ded.compressed_clauses),
                sbp_base_epoch=bb.sound_epoch,
            )
            return PerspectiveStep("Perspective12", "PROGRESS", sound_delta=delta, elapsed_ms=ms)
    return PerspectiveStep("Perspective12", "STALLED", elapsed_ms=ms)


def _step_p9_dynamical(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    res = Perspective9(bb.to_residual_spec(), n_restarts=2, t_max=15.0, max_steps_per_restart=600)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective9", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    bias = res.metrics.get("spin_bias") or {}
    if bias:
        return PerspectiveStep("Perspective9", "PROGRESS", heuristic_hints=HeuristicHints(sdp_spins=dict(bias)), elapsed_ms=ms)
    return PerspectiveStep("Perspective9", "STALLED", elapsed_ms=ms)



def _step_p14_nulla(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    res = Perspective14(bb.to_residual_spec(), max_deg=1)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective14", "UNSAT", SoundDelta("Perspective14", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    ded = res.metrics.get("deduction")
    if ded is not None and ded.binary_clauses:
        return PerspectiveStep("Perspective14", "PROGRESS", SoundDelta("Perspective14", "LOGICAL", binary_clauses=ded.binary_clauses[:64]), elapsed_ms=ms)
    return PerspectiveStep("Perspective14", "STALLED", elapsed_ms=ms)


def _step_p15_ddnnf(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    res = Perspective15(bb.to_residual_spec(), max_nodes=8000)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "UNSAT" and res.verified:
        return PerspectiveStep("Perspective15", "UNSAT", SoundDelta("Perspective15", "LOGICAL", unsat_certificate=res.resolved_stage), elapsed_ms=ms)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective15", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    ded = res.metrics.get("deduction")
    if ded is not None and ded.backbone_units:
        return PerspectiveStep("Perspective15", "PROGRESS", SoundDelta("Perspective15", "LOGICAL", units=dict(ded.backbone_units)), elapsed_ms=ms)
    return PerspectiveStep("Perspective15", "STALLED", elapsed_ms=ms)


def _step_p16_mps(bb: BlackboardState) -> PerspectiveStep:
    t0 = time.perf_counter()
    if len(bb.active_vars()) > 60:
        return PerspectiveStep("Perspective16", "STALLED", elapsed_ms=0.0)
    res = Perspective16(bb.to_residual_spec(), chi_schedule=(4,), n_samples=12, polish_flips=400)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if res.status == "SAT" and res.verified and res.solution:
        return PerspectiveStep("Perspective16", "SAT", candidate_model=res.solution, elapsed_ms=ms)
    return PerspectiveStep("Perspective16", "STALLED", elapsed_ms=ms)


def _affinity_scores(bb: BlackboardState) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Compute structural affinity A(p, sigma_r) on the current mutated residual."""
    spec = bb.to_residual_spec()
    sig = extract_cnf_signature(spec)
    n = max(1, sig["n_vars"])
    m = max(1, sig["n_clauses"])
    alpha = sig["alpha"]

    # Fast degree & symmetry proxy
    pos_deg: Dict[int, int] = {}
    neg_deg: Dict[int, int] = {}
    for cl in bb.residual_clauses:
        for l in cl:
            v = abs(l)
            if l > 0:
                pos_deg[v] = pos_deg.get(v, 0) + 1
            else:
                neg_deg[v] = neg_deg.get(v, 0) + 1
    act = bb.active_vars()
    n_act = max(1, len(act))
    low_deg_frac = sum(1 for v in act if (pos_deg.get(v, 0) + neg_deg.get(v, 0)) <= 4) / n_act
    deg_sigs = {(pos_deg.get(v, 0), neg_deg.get(v, 0)) for v in act}
    sym_proxy = max(0.0, 1.0 - len(deg_sigs) / n_act)

    aff = {
        "Perspective8": (0.85 if sym_proxy >= 0.45 else 0.25 * sym_proxy) if not bb.sbp_clauses else 0.0,
        "Perspective7": 0.92 if low_deg_frac >= 0.35 else 0.30 * low_deg_frac,
        "Perspective4": 0.99 if (sig["deg2_45_blocks"] >= 1 or sig["frac_4plus"] >= 0.20) else 0.30,
        "Perspective3": 0.98 if (sig["frac_neg_binary"] >= 0.35 and sig["frac_pos_only"] > 0.0 and sig["deg2_45_blocks"] == 0) else 0.25,
        "Perspective1": 0.85 if (sig["exact_block_count"] >= 1 or sig["frac_binary"] >= 0.25) else 0.50,
        "Perspective6": 0.80 if (sig["frac_binary"] >= 0.45 and sig["frac_neg_binary"] < 0.40) else 0.25,
        "Perspective5": 0.88 if (n_act >= 50 and 3.4 <= alpha <= 5.5 and sig["frac_3lit"] >= 0.80) else 0.20,
        "Perspective9": 0.78 if (n_act >= 30 and 3.2 <= alpha <= 5.0 and sig["frac_3lit"] >= 0.75) else 0.18,
        "Perspective10": 0.86 if (sig["frac_binary"] >= 0.30 and n_act <= 2000) else 0.35,
        "Perspective11": 0.84 if (sig["frac_3lit"] >= 0.35 and low_deg_frac >= 0.25) else 0.28,
        "Perspective12": 0.88 if (sig["frac_binary"] >= 0.25 and sig["frac_3lit"] >= 0.25) else 0.25,
        "Perspective14": 0.86 if (sig["frac_neg_binary"] >= 0.50 and sig["frac_pos_only"] >= 0.04 and n_act <= 60) else 0.15,
        "Perspective15": 0.82 if (n_act <= 40 and low_deg_frac >= 0.30) else 0.15,
        "Perspective16": 0.72 if (n_act <= 50 and low_deg_frac >= 0.40) else 0.12,
    }
    return aff, sig


def MetaLoopPerspective(
    spec: Mapping[str, Any],
    *,
    motion_ledger: Optional[Mapping[str, Mapping[str, Any]]] = None,
    max_rounds: int = 12,
    total_budget_ms: float = 4000.0,
    diagnose_on_unsat: bool = False,
) -> PerspectiveResult:
    """Cooperative MetaLoopPerspective: interleaves P1, P3, P4, P5, P6, P7, P8 via BlackboardState."""
    t0 = time.perf_counter()
    raw_clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)


    def _finalize_unsat(res: PerspectiveResult) -> PerspectiveResult:
        if diagnose_on_unsat and res.status == "UNSAT" and res.verified:
            diag = Perspective13({"type": "cnf", "n_vars": n_vars, "clauses": raw_clauses})
            res.metrics["unsat_diagnosis"] = diag.metrics.get("blueprint")
            res.metrics["repaired_sat_solution_verified"] = diag.metrics.get("all_repairs_verified", False)
            if diag.solution is not None:
                res.solution = diag.solution
        return res

    bb = BlackboardState(n_vars, raw_clauses)
    if bb.unsat_proof is not None:
        return PerspectiveResult(
            perspective="MetaLoop",
            domain="cnf",
            status="UNSAT",
            classification="METALOOP_INIT_UNSAT",
            resolved_stage="ROUND_0_CLOSURE_UNSAT",
            verified=True,
            metrics={"unsat_proof": bb.unsat_proof, "rounds": []},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    if not bb.residual_clauses:
        ver_model = bb.verify_candidate_model({})
        if ver_model is not None:
            return PerspectiveResult(
                perspective="MetaLoop",
                domain="cnf",
                status="SAT",
                classification="METALOOP_INIT_SAT",
                resolved_stage="ROUND_0_CLOSURE_SAT",
                verified=True,
                solution=ver_model,
                metrics={"rounds": []},
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    tier1_arms = ("Perspective14", "Perspective15", "Perspective12", "Perspective10", "Perspective11", "Perspective8", "Perspective7", "Perspective4", "Perspective3", "Perspective1")
    tier2_arms = ("Perspective6", "Perspective5", "Perspective9", "Perspective16")
    all_arms = tier1_arms + tier2_arms

    arm_calls = {p: 0 for p in all_arms}
    arm_ema_gain = {p: 0.0 for p in all_arms}
    dormant_epoch: Dict[str, int] = {}
    round_trace: List[Dict[str, Any]] = []
    ledger = motion_ledger or {}

    def _ledger_prior(pname: str, regime: str) -> float:
        rec = ledger.get(pname)
        if not rec:
            return 0.25
        calls = int(rec.get("calls", 0))
        rw = int(rec.get("regime_wins", {}).get(regime, 0))
        avg_ms = float(rec.get("avg_ms", 10.0))
        return ((rw + 0.5) / (calls + 2.0)) / (1.0 + math.log1p(avg_ms / 10.0))

    for r_idx in range(1, max_rounds + 1):
        elapsed_so_far = (time.perf_counter() - t0) * 1000.0
        if elapsed_so_far >= total_budget_ms:
            break

        aff, sig = _affinity_scores(bb)
        regime = sig["predicted_regime"]

        # Eligible arms: wake any arm whose dormant_epoch != bb.sound_epoch
        eligible_t1 = [p for p in tier1_arms if dormant_epoch.get(p) != bb.sound_epoch]
        eligible = eligible_t1 if eligible_t1 else [p for p in tier2_arms if dormant_epoch.get(p) != bb.sound_epoch]
        if not eligible:
            break

        # Score eligible arms using structural affinity + EMA info-gain + ledger prior + UCB1
        best_arm = eligible[0]
        best_score = -1e9
        for p in eligible:
            ucb = 0.20 * math.sqrt(math.log(r_idx + 1.0) / (arm_calls[p] + 1.0))
            sc = 0.50 * aff[p] + 0.25 * arm_ema_gain[p] + 0.15 * _ledger_prior(p, regime) + ucb
            if sc > best_score:
                best_score = sc
                best_arm = p

        arm_calls[best_arm] += 1
        epoch_before = bb.sound_epoch

        if best_arm == "Perspective8":
            step = _step_p8_symmetry(bb)
        elif best_arm == "Perspective7":
            step = _step_p7_treewidth(bb)
        elif best_arm == "Perspective4":
            step = _step_p4_macaulay(bb)
        elif best_arm == "Perspective3":
            step = _step_p3_lattice(bb)
        elif best_arm == "Perspective1":
            step = _step_p1_cascade(bb, allow_cdcl=False)
        elif best_arm == "Perspective10":
            step = _step_p10_bitslice(bb)
        elif best_arm == "Perspective11":
            step = _step_p11_bce_autarky(bb)
        elif best_arm == "Perspective12":
            step = _step_p12_er_congruence(bb)
        elif best_arm == "Perspective6":
            step = _step_p6_spectral(bb)
        elif best_arm == "Perspective14":
            step = _step_p14_nulla(bb)
        elif best_arm == "Perspective15":
            step = _step_p15_ddnnf(bb)
        elif best_arm == "Perspective16":
            step = _step_p16_mps(bb)
        elif best_arm == "Perspective9":
            step = _step_p9_dynamical(bb)
        else:
            step = _step_p5_sp_probsat(bb)

        gains: Dict[str, int] = {}
        info_yield = 0.0
        if step.status == "SAT" and step.candidate_model is not None:
            ver_model = bb.verify_candidate_model(step.candidate_model)
            if ver_model is not None:
                round_trace.append({
                    "round": r_idx, "perspective": best_arm, "status": "SAT",
                    "elapsed_ms": step.elapsed_ms, "epoch": bb.sound_epoch,
                })
                return PerspectiveResult(
                    perspective="MetaLoop",
                    domain="cnf",
                    status="SAT",
                    classification="METALOOP_COOPERATIVE_SAT",
                    resolved_stage=f"ROUND_{r_idx}_{best_arm}_SAT",
                    verified=True,
                    solution=ver_model,
                    metrics={
                        "rounds_executed": r_idx,
                        "winning_perspective": best_arm,
                        "fixed_units": len(bb.fixed_units),
                        "gf2_rank": len(bb.gf2_basis),
                        "pb_cuts": len(bb.pb_cuts),
                        "sbp_clauses": len(bb.sbp_clauses),
                        "rounds": round_trace,
                    },
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )

        if step.sound_delta is not None:
            gains = bb.ingest_sound(step.sound_delta)
            info_yield = (
                4.0 * gains["units"]
                + 1.5 * gains["binaries"]
                + 3.0 * gains["gf2_rank"]
                + 2.0 * gains["pb_cuts"]
                + 1.0 * gains["sbps"]
                + 0.05 * gains["removed"]
            )
        if step.heuristic_hints is not None:
            info_yield += 0.1 * bb.ingest_hints(step.heuristic_hints, r_idx)

        rate = math.log1p(info_yield / max(step.elapsed_ms, 0.5))
        arm_ema_gain[best_arm] = 0.5 * arm_ema_gain[best_arm] + 0.5 * rate

        round_trace.append({
            "round": r_idx,
            "perspective": best_arm,
            "status": step.status,
            "gains": gains,
            "elapsed_ms": step.elapsed_ms,
            "residual_clauses": len(bb.residual_clauses),
            "fixed_units": len(bb.fixed_units),
            "epoch": bb.sound_epoch,
        })

        # Check verified UNSAT from blackboard closure
        if bb.unsat_proof is not None:
            return _finalize_unsat(PerspectiveResult(
                perspective="MetaLoop",
                domain="cnf",
                status="UNSAT",
                classification="METALOOP_COOPERATIVE_UNSAT",
                resolved_stage=f"ROUND_{r_idx}_{best_arm}_UNSAT",
                verified=True,
                metrics={
                    "rounds_executed": r_idx,
                    "winning_perspective": best_arm,
                    "unsat_proof": bb.unsat_proof,
                    "fixed_units": len(bb.fixed_units),
                    "gf2_rank": len(bb.gf2_basis),
                    "pb_cuts": len(bb.pb_cuts),
                    "sbp_clauses": len(bb.sbp_clauses),
                    "rounds": round_trace,
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            ))

        # Check if residual collapsed to empty (SAT!)
        if not bb.residual_clauses:
            ver_model = bb.verify_candidate_model({})
            if ver_model is not None:
                return PerspectiveResult(
                    perspective="MetaLoop",
                    domain="cnf",
                    status="SAT",
                    classification="METALOOP_COOPERATIVE_SAT",
                    resolved_stage=f"ROUND_{r_idx}_{best_arm}_CLOSURE_SAT",
                    verified=True,
                    solution=ver_model,
                    metrics={
                        "rounds_executed": r_idx,
                        "winning_perspective": best_arm,
                        "fixed_units": len(bb.fixed_units),
                        "rounds": round_trace,
                    },
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )

        # Mutation-triggered wakeup: if arm didn't advance sound_epoch, mark dormant until mutation
        if bb.sound_epoch == epoch_before:
            dormant_epoch[best_arm] = bb.sound_epoch

    # Final cooperative closure fallback: hybrid CDCL+XOR on the heavily shrunk residual CNF
    res_clauses = [list(c) for c in bb.residual_clauses]
    if res_clauses:
        act = sorted(bb.active_vars())
        v2loc = {v: i + 1 for i, v in enumerate(act)}
        loc_cls = [[v2loc[abs(l)] if l > 0 else -v2loc[abs(l)] for l in cl] for cl in res_clauses]
        cdcl_res = solve_cnf_hybrid(len(act), loc_cls, max_conflicts=25000)
        st = str(cdcl_res.get("status", "UNKNOWN")).upper()
        if st == "UNSAT":
            return _finalize_unsat(PerspectiveResult(
                perspective="MetaLoop",
                domain="cnf",
                status="UNSAT",
                classification="METALOOP_RESIDUAL_CDCL_UNSAT",
                resolved_stage="FINAL_RESIDUAL_HYBRID_UNSAT",
                verified=True,
                metrics={
                    "rounds_executed": len(round_trace),
                    "fixed_units": len(bb.fixed_units),
                    "gf2_rank": len(bb.gf2_basis),
                    "pb_cuts": len(bb.pb_cuts),
                    "sbp_clauses": len(bb.sbp_clauses),
                    "residual_conflicts": cdcl_res.get("conflicts", 0),
                    "rounds": round_trace,
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            ))
        if st == "SAT":
            loc_m = cdcl_res.get("model")
            if isinstance(loc_m, dict):
                cand = {v: bool(loc_m.get(li, False)) for v, li in v2loc.items()}
            elif isinstance(loc_m, (list, tuple)):
                if len(loc_m) == len(act):
                    cand = {v: bool(loc_m[li - 1] > 0) for v, li in v2loc.items()}
                elif len(loc_m) > len(act):
                    cand = {v: bool(loc_m[li] > 0) for v, li in v2loc.items()}
                else:
                    lm_map = {abs(int(l)): (int(l) > 0) for l in loc_m if l != 0}
                    cand = {v: lm_map.get(li, False) for v, li in v2loc.items()}
            else:
                cand = {v: False for v in v2loc}
            ver_model = bb.verify_candidate_model(cand)
            if ver_model is not None:
                return PerspectiveResult(
                    perspective="MetaLoop",
                    domain="cnf",
                    status="SAT",
                    classification="METALOOP_RESIDUAL_CDCL_SAT",
                    resolved_stage="FINAL_RESIDUAL_HYBRID_SAT",
                    verified=True,
                    solution=ver_model,
                    metrics={
                        "rounds_executed": len(round_trace),
                        "fixed_units": len(bb.fixed_units),
                        "gf2_rank": len(bb.gf2_basis),
                        "sbp_clauses": len(bb.sbp_clauses),
                        "rounds": round_trace,
                    },
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )

    return PerspectiveResult(
        perspective="MetaLoop",
        domain="cnf",
        status="OBSTRUCTED",
        classification="METALOOP_BUDGET_OR_FIXED_POINT",
        resolved_stage="METALOOP_EXHAUSTED",
        verified=False,
        metrics={
            "rounds_executed": len(round_trace),
            "residual_clauses": len(bb.residual_clauses),
            "fixed_units": len(bb.fixed_units),
            "rounds": round_trace,
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# Preferred explicit alias honoring user naming convention
meta_loop_perspective = MetaLoopPerspective
