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
    deg = [0] * (n_v + 1)
    for cl in clauses:
        lc = len(cl)
        total_lits += lc
        if lc == 2:
            n_bin_clauses += 1
        else:
            all_len2 = False
        if lc >= 10:
            has_long_clause = True
        if lc != 3:
            all_len3 = False
        else:
            s3 = tuple(sorted(cl, key=abs))
            canon_3_set.add(s3)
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

    # Signed-literal & clause-order invariant cardinality bottleneck detection
    if has_long_clause and n_bin_clauses > n_v and alpha > 5.0:
        regime = "CARDINALITY_BOTTLENECK_SHELL"
    elif is_sym_nae3:
        regime = "SYMMETRIC_POLARITY_NAE3_SHELL"
    elif is_2xor:
        regime = "SPIN_GLASS_2XOR_SHELL"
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

    def __init__(self, taxonomy: Optional[InvariantTaxonomy] = None) -> None:
        self.taxonomy = taxonomy if taxonomy is not None else DEFAULT_INVARIANT_TAXONOMY

    def solve(
        self,
        spec: Mapping[str, Any],
        *,
        allow_boundary_lift: bool = True,
        max_flips: int = 6_000_000,
        seed: int = 42,
    ) -> PerspectiveResult:
        t0 = time.perf_counter()
        domain = str(spec.get("type", "cnf")).lower()
        shell = measure_shell_curvature(spec)

        # Route 1: Direct Ramsey or Finite-Domain k-Coloring Hypergraph -> Perspective19
        if domain in ("ramsey", "hypergraph_kcolor", "kcolor", "csp_kcolor"):
            res = Perspective19(spec, max_flips=max_flips, seed=seed)
            res.metrics["radial_shell"] = {
                "regime": shell.curvature_regime,
                "shell_areas": shell.shell_areas,
                "area_to_volume_ratios": shell.area_to_volume_ratios,
                "max_expansion_ratio": shell.max_expansion_ratio,
            }
            tag_result_invariants(res, spec, taxonomy=self.taxonomy)
            return res

        # Route 2: CNF Spaces classified by Radial Shell Curvature
        res: Optional[PerspectiveResult] = None
        route_taken = "UNKNOWN"

        if shell.curvature_regime == "CARDINALITY_BOTTLENECK_SHELL":
            route_taken = "Perspective18(CardinalityLift)" if allow_boundary_lift else "Perspective3(CuttingPlanes)"
            res = (
                Perspective18(spec, taxonomy=self.taxonomy)
                if allow_boundary_lift
                else Perspective3(spec)
            )
        elif shell.curvature_regime == "SYMMETRIC_POLARITY_NAE3_SHELL":
            route_taken = "Perspective11(NAE3_2CorePeel)"
            res = Perspective11(spec)
            if res.status != "SAT":
                route_taken += " -> Perspective19(MirrorNegotiator)"
                res = Perspective19(spec, max_flips=max_flips, seed=seed)
        elif shell.curvature_regime == "SPIN_GLASS_2XOR_SHELL":
            if shell.n_nodes <= 600:
                route_taken = "Perspective6(ObliqueSDP)"
                res = Perspective6(spec)
            else:
                route_taken = "Perspective19(CollectiveDropletMirror)"
                res = Perspective19(spec, max_flips=min(max_flips, 1_000_000), seed=seed)
        elif shell.curvature_regime == "HYPERBOLIC_EXPANDER_SHELL":
            if shell.n_nodes > 1000 and shell.avg_clause_len <= 3.1:
                route_taken = "Perspective5(C11_SP+OpenMP_ProbSAT)"
                res = Perspective5(spec, seed=seed)
            else:
                if shell.n_nodes <= 1000 and shell.avg_clause_len <= 4.5:
                    from .sat import solve_cnf_hybrid
                    from .vantage_points import curvature_guided_concept_eval

                    v_ef = curvature_guided_concept_eval(shell.n_nodes, spec.get("clauses", []))
                    if v_ef.verified and v_ef.metrics.get("r1_compression_ratio", 0.0) >= 2.0 and v_ef.artifact:
                        res_ef = solve_cnf_hybrid(v_ef.artifact["n_vars"], v_ef.artifact["clauses"])
                        if res_ef.get("status") in ("SAT", "UNSAT"):
                            route_taken = "RadialCascade(ExtendedFrege)"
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
                if res is None:
                    route_taken = "Perspective19(MirrorNegotiator)"
                    res = Perspective19(spec, max_flips=max_flips, seed=seed)
        else:
            # Euclidean / Low-Curvature or small algebraic spaces -> exact zero-curvature cascade first
            route_taken = "Perspective1(ExactAlgebra) -> MetaLoop"
            res = Perspective1(spec)
            if res.status not in ("SAT", "UNSAT"):
                res = meta_loop_perspective(spec)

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
        tag_result_invariants(res, spec, taxonomy=self.taxonomy)
        return res


def radial_solve(
    spec: Mapping[str, Any],
    *,
    allow_boundary_lift: bool = True,
    max_flips: int = 6_000_000,
    seed: int = 42,
    taxonomy: Optional[InvariantTaxonomy] = None,
) -> PerspectiveResult:
    """Top-level entry point for the v7.0 RadialCascade universal solver."""
    return RadialCascade(taxonomy=taxonomy).solve(
        spec,
        allow_boundary_lift=allow_boundary_lift,
        max_flips=max_flips,
        seed=seed,
    )
