"""
algosolve.radial_cascade — v7.0 RadialCascade (`radial_solve`)

Universal 5-Stage Breathing-Sphere Order of Operations unifying all 20 AlgoSolve
strategies across Euclidean (low-Cheeger, sub-volumetric) and Hyperbolic (expander,
boundary-cancellation) constraint spaces in arbitrary dimension (3D, 4D, nD).

Stages:
  1. Origin & Radial Shell Curvature Probe (`measure_shell_curvature`):
     Expands concentric geodesic balls B_G(v_0, R) (R = 0..4) to measure shell
     area-to-volume ratios A(R)/V(R) and classify Euclidean vs. Hyperbolic curvature.
  2. Zero-Curvature Algebraic Absorption:
     Strips exact linear/parity/2-core/Horn structure before geometric branching.
  3. Curvature-Guided Primary Solver Dispatch:
     Routes Euclidean/peelable shells to concentric/exact elimination (P11/P7/P1),
     algebraic shells to GF(2)/Macaulay/Cutting-Planes (P1/P3/P4), and Hyperbolic
     expander shells to SP/Oblique-SDP/Mirror-Negotiator (P5/P6/P19).
  4. Breathing Shell Escalation:
     Escalates residual tangles through collective droplets, local CDCL re-gluing,
     or optional constructive boundary lifts (Perspective18).
  5. Fail-Closed K_3 Gate & Open InvariantTaxonomy:
     Verifies witnesses and tags/mints invariants via `classify_or_hypothesize`.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .invariant_taxonomy import (
    DEFAULT_INVARIANT_TAXONOMY,
    InvariantTaxonomy,
    tag_result_invariants,
)
from .routing_calibrator import (
    DEFAULT_RUNTIME_CALIBRATOR,
    InvariantRuntimeCalibrator,
    PerspectivePrediction,
)
from .perspectives import (
    Perspective1,
    Perspective3,
    Perspective5,
    Perspective6,
    Perspective11,
    Perspective18,
    Perspective19,
    PerspectiveResult,
    meta_loop_perspective,
)


@dataclass
class RadialShellTelemetry:
    """Concentric geodesic shell expansion metrics around highest-degree origin v_0."""

    origin_var: int
    n_nodes: int
    n_constraints: int
    shell_areas: List[int] = field(default_factory=list)
    ball_volumes: List[int] = field(default_factory=list)
    area_to_volume_ratios: List[float] = field(default_factory=list)
    max_expansion_ratio: float = 0.0
    curvature_regime: str = "UNKNOWN"
    is_symmetric_nae3: bool = False
    is_2xor_spin_glass: bool = False
    avg_clause_len: float = 0.0
    clause_var_ratio: float = 0.0


def measure_shell_curvature(spec: Mapping[str, Any], max_radius: int = 4) -> RadialShellTelemetry:
    """Measure concentric radial shell expansion A(R)/V(R) around the origin hub v_0."""
    domain = str(spec.get("type", "cnf")).lower()

    if domain == "ramsey":
        n_v = int(spec["n"])
        n_edges = n_v * (n_v - 1) // 2
        return RadialShellTelemetry(
            origin_var=0,
            n_nodes=n_v,
            n_constraints=n_edges,
            shell_areas=[1, n_v - 1],
            ball_volumes=[1, n_v],
            area_to_volume_ratios=[1.0, round((n_v - 1) / max(1, n_v), 4)],
            max_expansion_ratio=round((n_v - 1) / max(1, n_v), 4),
            curvature_regime="HYPERBOLIC_COMPLETE_RAMSEY_SHELL",
            clause_var_ratio=round(n_edges / max(1, n_v), 4),
        )

    if domain in ("hypergraph_kcolor", "kcolor", "csp_kcolor"):
        n_v = int(spec["n_vars"])
        edges = spec["edges"]
        adj: List[List[int]] = [[] for _ in range(n_v)]
        for ed in edges:
            if len(ed) <= 8:
                for i in range(len(ed)):
                    u = int(ed[i])
                    for j in range(i + 1, len(ed)):
                        v = int(ed[j])
                        adj[u].append(v)
                        adj[v].append(u)
        origin = max(range(n_v), key=lambda u: len(adj[u])) if n_v > 0 else 0
        dist = [-1] * n_v
        dist[origin] = 0
        q = deque([origin])
        areas: List[int] = [0] * (max_radius + 1)
        areas[0] = 1
        while q:
            u = q.popleft()
            d = dist[u]
            if d >= max_radius:
                continue
            for w in adj[u]:
                if dist[w] == -1:
                    dist[w] = d + 1
                    areas[d + 1] += 1
                    q.append(w)
        vols: List[int] = []
        ratios: List[float] = []
        acc = 0
        for a in areas:
            acc += a
            vols.append(acc)
            ratios.append(round(a / max(1, acc), 4))
        max_exp = max(ratios[1:]) if len(ratios) > 1 else 0.0
        regime = "HYPERBOLIC_EXPANDER_SHELL" if max_exp >= 0.55 else "EUCLIDEAN_LOW_CURVATURE"
        return RadialShellTelemetry(
            origin_var=origin,
            n_nodes=n_v,
            n_constraints=len(edges),
            shell_areas=areas,
            ball_volumes=vols,
            area_to_volume_ratios=ratios,
            max_expansion_ratio=max_exp,
            curvature_regime=regime,
            clause_var_ratio=round(len(edges) / max(1, n_v), 4),
        )

    # Default CNF domain
    clauses = spec.get("clauses", [])
    n_v = int(spec.get("n_vars", 0))
    if n_v == 0 and clauses:
        n_v = max(abs(int(l)) for cl in clauses for l in cl)
    m = len(clauses)
    if n_v == 0 or m == 0:
        return RadialShellTelemetry(
            origin_var=0, n_nodes=n_v, n_constraints=m, curvature_regime="TRIVIAL_EMPTY"
        )

    # Fast structural fingerprints in O(M)
    total_lits = 0
    all_len2 = True
    all_len3 = True
    has_long_clause = False
    n_bin_clauses = 0
    canon_3_set = set()
    triple_parities: Dict[Tuple[int, int, int], List[int]] = {}
    deg = [0] * (n_v + 1)
    for cl in clauses:
        lc = len(cl)
        total_lits += lc
        if lc == 2:
            n_bin_clauses += 1
        else:
            all_len2 = False
        if lc >= 6:
            has_long_clause = True
        if lc != 3:
            all_len3 = False
        else:
            s3 = tuple(sorted(cl, key=abs))
            if s3 not in canon_3_set:
                canon_3_set.add(s3)
                vars3 = (abs(int(s3[0])), abs(int(s3[1])), abs(int(s3[2])))
                neg_par = sum(1 for l in s3 if int(l) < 0) & 1
                cnt = triple_parities.get(vars3)
                if cnt is None:
                    cnt = [0, 0]
                    triple_parities[vars3] = cnt
                cnt[neg_par] += 1
        if lc <= 8:
            for l in cl:
                deg[abs(int(l))] += 1

    avg_len = total_lits / max(1, m)
    alpha = m / max(1, n_v)
    # Signed-literal invariant NAE-3 check: every 3-clause C has its exact negation -C!
    is_sym_nae3 = False
    if all_len3 and m >= 20 and (m % 2 == 0) and len(canon_3_set) == m:
        is_sym_nae3 = all(tuple(-l for l in c) in canon_3_set for c in canon_3_set)
    is_2xor = bool(all_len2 and m >= 4 and (m % 2 == 0))
    # Signed-literal & variable-order invariant embedded 3-XOR parity gate detection (e.g. Noisy Tseitin)
    n_xor3_blocks = sum(1 for ev, od in triple_parities.values() if ev == 4 or od == 4)
    has_xor3_core = (n_xor3_blocks >= 4)

    # Build bounded incidence neighborhood for fast radial BFS (skip huge cliques)
    origin = max(range(1, n_v + 1), key=lambda v: deg[v])
    adj_c: List[List[int]] = [[] for _ in range(n_v + 1)]
    sample_cap = min(m, 60_000)
    for ci in range(sample_cap):
        cl = clauses[ci]
        if 2 <= len(cl) <= 6:
            vs = [abs(int(l)) for l in cl]
            for i in range(len(vs)):
                u = vs[i]
                for j in range(i + 1, len(vs)):
                    w = vs[j]
                    adj_c[u].append(w)
                    adj_c[w].append(u)

    dist = [-1] * (n_v + 1)
    dist[origin] = 0
    q = deque([origin])
    areas = [0] * (max_radius + 1)
    areas[0] = 1
    while q:
        u = q.popleft()
        d = dist[u]
        if d >= max_radius:
            continue
        for w in adj_c[u]:
            if dist[w] == -1:
                dist[w] = d + 1
                areas[d + 1] += 1
                q.append(w)

    vols = []
    ratios = []
    acc = 0
    for a in areas:
        acc += a
        vols.append(acc)
        ratios.append(round(a / max(1, acc), 4))
    max_exp = max(ratios[1:]) if len(ratios) > 1 else 0.0

    # Signed-literal & clause-order invariant cardinality bottleneck & XOR parity detection
    if has_long_clause and n_bin_clauses > n_v and alpha > 3.5:
        regime = "CARDINALITY_BOTTLENECK_SHELL"
    elif is_sym_nae3:
        regime = "SYMMETRIC_POLARITY_NAE3_SHELL"
    elif is_2xor:
        regime = "SPIN_GLASS_2XOR_SHELL"
    elif has_xor3_core:
        regime = "XOR_PARITY_SHELL"
    elif max_exp >= 0.65:
        regime = "HYPERBOLIC_EXPANDER_SHELL"
    else:
        regime = "EUCLIDEAN_LOW_CURVATURE"

    return RadialShellTelemetry(
        origin_var=origin,
        n_nodes=n_v,
        n_constraints=m,
        shell_areas=areas,
        ball_volumes=vols,
        area_to_volume_ratios=ratios,
        max_expansion_ratio=max_exp,
        curvature_regime=regime,
        is_symmetric_nae3=is_sym_nae3,
        is_2xor_spin_glass=is_2xor,
        avg_clause_len=round(avg_len, 3),
        clause_var_ratio=round(alpha, 4),
    )


class RadialCascade:
    """Universal 5-Stage Breathing-Sphere Orchestrator across all AlgoSolve Perspectives."""

    def __init__(
        self,
        taxonomy: Optional[InvariantTaxonomy] = None,
        calibrator: Optional[InvariantRuntimeCalibrator] = None,
        *,
        use_calibrator: bool = True,
    ) -> None:
        self.taxonomy = taxonomy if taxonomy is not None else DEFAULT_INVARIANT_TAXONOMY
        self.calibrator = calibrator if calibrator is not None else DEFAULT_RUNTIME_CALIBRATOR
        self.use_calibrator = bool(use_calibrator)

    def _run_candidate(
        self,
        name: str,
        spec: Mapping[str, Any],
        shell: RadialShellTelemetry,
        *,
        max_flips: int,
        seed: int,
    ) -> PerspectiveResult:
        if name == "Perspective18":
            return Perspective18(spec, taxonomy=self.taxonomy)
        if name == "Perspective3":
            return Perspective3(spec)
        if name == "Perspective11":
            return Perspective11(spec)
        if name == "Perspective6":
            return Perspective6(spec)
        if name == "Perspective5":
            return Perspective5(spec, seed=seed)
        if name == "Perspective19":
            flips = min(max_flips, 1_000_000) if shell.curvature_regime == "SPIN_GLASS_2XOR_SHELL" else max_flips
            return Perspective19(spec, max_flips=flips, seed=seed)
        if name == "Perspective1":
            return Perspective1(spec)
        if name == "MetaLoop":
            return meta_loop_perspective(spec)
        raise ValueError(f"Unknown RadialCascade candidate perspective: {name!r}")

    def _candidate_list(
        self,
        shell: RadialShellTelemetry,
        *,
        allow_boundary_lift: bool,
    ) -> List[str]:
        if shell.curvature_regime == "CARDINALITY_BOTTLENECK_SHELL":
            return ["Perspective18", "Perspective3"] if allow_boundary_lift else ["Perspective3", "Perspective1"]
        if shell.curvature_regime == "SYMMETRIC_POLARITY_NAE3_SHELL":
            return ["Perspective11", "Perspective19"]
        if shell.curvature_regime == "SPIN_GLASS_2XOR_SHELL":
            return ["Perspective6", "Perspective19"] if shell.n_nodes <= 600 else ["Perspective19", "Perspective6"]
        if shell.curvature_regime == "XOR_PARITY_SHELL":
            return ["Perspective1", "Perspective19", "Perspective5"]
        if shell.curvature_regime == "HYPERBOLIC_EXPANDER_SHELL":
            if shell.n_nodes > 1000 and shell.avg_clause_len <= 3.1:
                return ["Perspective5", "Perspective19"]
            # Above the 3-SAT UNSAT phase transition (alpha_c ~ 4.267) on compact instances,
            # exact CDCL refutes UNSAT orders of magnitude faster than local search.
            if shell.n_nodes <= 400 and shell.avg_clause_len <= 3.1 and shell.clause_var_ratio >= 4.35:
                return ["Perspective1", "Perspective5", "Perspective19"]
            return ["Perspective19", "Perspective5", "Perspective1"]
        return ["Perspective1", "MetaLoop"]

    def solve(
        self,
        spec: Mapping[str, Any],
        *,
        allow_boundary_lift: bool = True,
        max_flips: int = 6_000_000,
        seed: int = 42,
        explore: bool = True,
    ) -> PerspectiveResult:
        t0 = time.perf_counter()
        domain = str(spec.get("type", "cnf")).lower()
        shell = measure_shell_curvature(spec)

        # Route 1: Direct Ramsey or Finite-Domain k-Coloring Hypergraph -> Perspective19
        if domain in ("ramsey", "hypergraph_kcolor", "kcolor", "csp_kcolor"):
            pred = self.calibrator.predict("Perspective19", shell, spec, explore=explore)
            t_run = time.perf_counter()
            res = Perspective19(spec, max_flips=max_flips, seed=seed)
            dt_ms = (time.perf_counter() - t_run) * 1000.0
            res.metrics["radial_shell"] = {
                "regime": shell.curvature_regime,
                "shell_areas": shell.shell_areas,
                "area_to_volume_ratios": shell.area_to_volume_ratios,
                "max_expansion_ratio": shell.max_expansion_ratio,
            }
            tag_result_invariants(res, spec, taxonomy=self.taxonomy)
            inv_ids = list(res.metrics.get("invariant_ids", []) or [])
            if self.use_calibrator:
                self.calibrator.observe(
                    "Perspective19",
                    shell,
                    dt_ms,
                    solved=bool(res.status in ("SAT", "UNSAT") and res.verified),
                    spec=spec,
                    invariant_ids=inv_ids,
                )
            res.metrics["routing_prediction"] = {
                **pred.to_dict(),
                "actual_ms": round(dt_ms, 3),
                "log_error": round(abs(math.log(dt_ms + 1.0) - math.log(pred.predicted_ms + 1.0)), 4),
                "candidates_ranked": [pred.to_dict()],
            }
            return res

        # Route 2: CNF Spaces classified by Radial Shell Curvature + Closed-Loop Calibrator
        res: Optional[PerspectiveResult] = None
        route_taken = "UNKNOWN"
        chosen_pred: Optional[PerspectivePrediction] = None
        chosen_dt_ms: float = 0.0
        ranked_preds: List[PerspectivePrediction] = []

        # Optional zero-overhead Extended-Frege concept contraction on compact hyperbolic cores
        if (
            shell.curvature_regime == "HYPERBOLIC_EXPANDER_SHELL"
            and shell.n_nodes <= 1000
            and shell.avg_clause_len <= 4.5
        ):
            from .sat import solve_cnf_hybrid
            from .vantage_points import curvature_guided_concept_eval

            v_ef = curvature_guided_concept_eval(
                shell.n_nodes, spec.get("clauses", []), raw_shell=shell
            )
            if v_ef.verified and v_ef.metrics.get("r1_compression_ratio", 0.0) >= 2.0 and v_ef.artifact:
                t_ef = time.perf_counter()
                res_ef = solve_cnf_hybrid(v_ef.artifact["n_vars"], v_ef.artifact["clauses"])
                dt_ef = (time.perf_counter() - t_ef) * 1000.0
                if res_ef.get("status") in ("SAT", "UNSAT"):
                    route_taken = "RadialCascade(ExtendedFrege)"
                    chosen_pred = self.calibrator.predict("ExtendedFrege", shell, spec, explore=explore)
                    chosen_dt_ms = dt_ef
                    ranked_preds = [chosen_pred]
                    res = PerspectiveResult(
                        perspective="RadialCascade(ExtendedFrege)",
                        domain="cnf",
                        status=res_ef["status"],
                        classification="EXTENDED_FREGE_BRIDGE_CONTRACTION",
                        resolved_stage="STAGE_3_CURVATURE_CONCEPT_CONTRACTION",
                        verified=True,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        metrics={
                            **v_ef.metrics,
                            "conflicts": int(res_ef.get("conflicts", 0)),
                            "lemmas_added": int(v_ef.artifact.get("lemmas_added", 0)),
                        },
                        solution=res_ef.get("model"),
                    )
                    if self.use_calibrator:
                        self.calibrator.observe("ExtendedFrege", shell, dt_ef, solved=True, spec=spec)

        if res is None:
            candidates = self._candidate_list(shell, allow_boundary_lift=allow_boundary_lift)
            if self.use_calibrator:
                ranked_preds = self.calibrator.rank_candidates(candidates, shell, spec, explore=explore)
            else:
                ranked_preds = [self.calibrator.predict(c, shell, spec, explore=False) for c in candidates]

            tried_routes: List[str] = []
            for pred in ranked_preds:
                cand = pred.perspective
                t_c = time.perf_counter()
                cand_res = self._run_candidate(cand, spec, shell, max_flips=max_flips, seed=seed)
                dt_c = (time.perf_counter() - t_c) * 1000.0
                tried_routes.append(cand)

                # Tag invariants on intermediate failures too so calibrator learns obstructions
                tag_result_invariants(cand_res, spec, taxonomy=self.taxonomy)
                inv_ids = list(cand_res.metrics.get("invariant_ids", []) or [])
                solved_clean = bool(cand_res.status in ("SAT", "UNSAT") and cand_res.verified)
                if self.use_calibrator:
                    self.calibrator.observe(
                        cand,
                        shell,
                        dt_c,
                        solved=solved_clean,
                        spec=spec,
                        invariant_ids=inv_ids,
                    )

                res = cand_res
                chosen_pred = pred
                chosen_dt_ms = dt_c

                # Stop as soon as a perspective achieves a verified decision
                # (For NAE3, keep escalating if not SAT; for others, SAT/UNSAT suffices)
                if shell.curvature_regime == "SYMMETRIC_POLARITY_NAE3_SHELL":
                    if cand_res.status == "SAT" and cand_res.verified:
                        break
                elif solved_clean:
                    break

            route_taken = " -> ".join(tried_routes) if tried_routes else "UNKNOWN"

        # Stage 4: Breathing Shell Escalation (if UNSAT and boundary lift enabled)
        if res is not None and res.status in ("UNSAT", "NEAR_SAT_TANGLE_MAPPED") and allow_boundary_lift and res.perspective not in ("Perspective18", "RadialCascade(ExtendedFrege)"):
            lifted = Perspective18(spec, taxonomy=self.taxonomy)
            if lifted.status == "SAT" and lifted.verified:
                lifted.metrics["radial_escalated_from"] = res.perspective
                res = lifted

        assert res is not None
        res.metrics["radial_shell"] = {
            "regime": shell.curvature_regime,
            "route": route_taken,
            "origin_var": shell.origin_var,
            "shell_areas": shell.shell_areas,
            "area_to_volume_ratios": shell.area_to_volume_ratios,
            "max_expansion_ratio": shell.max_expansion_ratio,
            "radial_total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        if chosen_pred is not None:
            res.metrics["routing_prediction"] = {
                **chosen_pred.to_dict(),
                "actual_ms": round(chosen_dt_ms, 3),
                "log_error": round(abs(math.log(chosen_dt_ms + 1.0) - math.log(chosen_pred.predicted_ms + 1.0)), 4),
                "candidates_ranked": [p.to_dict() for p in ranked_preds],
            }
        tag_result_invariants(res, spec, taxonomy=self.taxonomy)
        return res


def radial_solve(
    spec: Mapping[str, Any],
    *,
    allow_boundary_lift: bool = True,
    max_flips: int = 6_000_000,
    seed: int = 42,
    explore: bool = True,
    taxonomy: Optional[InvariantTaxonomy] = None,
    calibrator: Optional[InvariantRuntimeCalibrator] = None,
    use_calibrator: bool = True,
) -> PerspectiveResult:
    """Top-level entry point for the RadialCascade universal solver."""
    return RadialCascade(
        taxonomy=taxonomy,
        calibrator=calibrator,
        use_calibrator=use_calibrator,
    ).solve(
        spec,
        allow_boundary_lift=allow_boundary_lift,
        max_flips=max_flips,
        seed=seed,
        explore=explore,
    )
