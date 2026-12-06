"""
algosolve.analyze — Self-Steering Algebraic & Dynamical Diagnostic Router.

Inspects an unknown problem (CNF, GF(2) cubic, Clifford+T circuit, F_2 nonlinear
dynamical system, or continuous-time polynomial ODE / control system), probes its
exact structural invariants (radical, semantic XOR rank, matroid width, Koopman
closure, Darboux factors) in milliseconds, and routes automatically to the sharpest
complexity-negating engine or emits an exact obstruction diagnosis.
"""
from __future__ import annotations

import time
from fractions import Fraction
from typing import Any, Mapping, Sequence

from .circuit import compile_moving_frame, compress_circuit_adjoint, eval_circuit_amplitude
from .cubic import (
    CubicPoly,
    cubic_exponential_sum,
    extract_cubic_radical,
    find_hypergraph_independent_basis,
    find_isotropic_subspace,
)
from .koopman import build_koopman_closure, distill_koopman_invariants
from .rational_koopman import (
    discover_darboux_integrals,
    distill_multi_ode_control,
    distill_ode_invariants,
)
from .hankel import refine_hankel_exact
from .sat import extract_semantic_xors, solve_cnf_hybrid


def analyze_cnf(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    max_conflicts: int = 500_000,
) -> dict[str, Any]:
    """Probe semantic XOR structure, route to GF(2) certification or hybrid CDCL, and classify regime."""
    t0 = time.perf_counter()
    xors, units = extract_semantic_xors(n_vars, clauses)
    res = solve_cnf_hybrid(n_vars, clauses, max_conflicts=max_conflicts)
    if res.get("method") == "GF2_SEMANTIC_CERTIFIED":
        regime = "GF2_LINEAR_COLLAPSE"
    elif len(xors) > 0:
        regime = "HYBRID_GF2_CDCL"
    else:
        regime = "PURE_CDCL_NO_XOR_OBSTRUCTION"
    return {
        "domain": "cnf",
        "regime": regime,
        "xors_found": len(xors),
        "units_found": len(units),
        "result": res,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def analyze_cubic(
    poly: CubicPoly,
    pack_seconds: float = 1.5,
    eval_codim_cap: int = 20,
) -> dict[str, Any]:
    """Probe cubic radical & hypergraph isotropy, route to optimal subspace packer, and evaluate if tractable."""
    t0 = time.perf_counter()
    n = poly.n
    rad = extract_cubic_radical(poly)
    d_rad = len(rad)
    greedy = find_hypergraph_independent_basis(poly)
    d_greedy = len(greedy)

    best_basis = rad if d_rad >= d_greedy else greedy
    if d_rad >= n // 2:
        regime = "RADICAL_COLLAPSE"
    elif d_greedy > n // 2:
        regime = "SUPER_HALF_ISOTROPY"
    else:
        # Attempt exact RREF packing above greedy
        target = min(n - 1, max(d_rad, d_greedy) + 2)
        if target > len(best_basis):
            iso = find_isotropic_subspace(poly, target_dim=target, max_seconds=pack_seconds)
            if iso["found"]:
                best_basis = iso["basis"]
        regime = "SUPER_HALF_ISOTROPY" if len(best_basis) > n // 2 else "CRITICAL_ISOTROPY_WALL"

    h = len(best_basis)
    codim = n - h
    out: dict[str, Any] = {
        "domain": "cubic",
        "regime": regime,
        "n": n,
        "radical_dim": d_rad,
        "greedy_dim": d_greedy,
        "selected_isotropic_dim": h,
        "codim": codim,
        "compression_factor": 1 << h,
    }
    if codim <= eval_codim_cap:
        ev = cubic_exponential_sum(poly, isotropic_basis=best_basis)
        out["exact_sum"] = ev["exact_sum"]
        out["eval_ms"] = ev["elapsed_ms"]
    else:
        out["exact_sum"] = None
        out["note"] = f"codim={codim} exceeds eval_codim_cap={eval_codim_cap}"
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return out


def analyze_circuit(
    gates: Sequence[tuple[Any, ...]],
    n_qubits: int | None = None,
    target_y: int = 0,
    max_width: int = 24,
) -> dict[str, Any]:
    """Probe moving-frame width, auto-compress via adjoint Koopman if eligible, and evaluate amplitude."""
    t0 = time.perf_counter()
    mf = compile_moving_frame(gates)
    if n_qubits is None:
        max_q = 0
        for g in gates:
            for arg in g[1:]:
                if isinstance(arg, int) and arg > max_q:
                    max_q = arg
        n_qubits = max_q + 1

    active_gates = list(gates)
    comp = None
    if mf["fused_t"] == 0:
        regime = "CLIFFORD_TRIVIAL"
    elif mf["opt_width"] > 0 and n_qubits <= 10:
        comp = compress_circuit_adjoint(gates, n_qubits=n_qubits, max_paulis=4, max_depth=8)
        if comp["compressed"]:
            active_gates = comp["compressed_gates"]
            regime = "ADJOINT_COMPRESSED"
        else:
            regime = "MATROID_WIDTH_BOUND"
    else:
        regime = "MATROID_WIDTH_BOUND"

    ev = eval_circuit_amplitude(active_gates, target_y=target_y, max_width=max_width)
    return {
        "domain": "circuit",
        "regime": regime,
        "n_qubits": n_qubits,
        "before_opt_width": mf["opt_width"],
        "before_fused_t": mf["fused_t"],
        "after_opt_width": ev["opt_width"],
        "after_fused_t": ev["fused_t"],
        "adjoint_prefix_len": len(comp["clifford_prefix"]) if comp and comp["compressed"] else 0,
        "status": ev["status"],
        "probability": ev["probability"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def analyze_f2_dynamics(
    n_vars: int,
    actions: Mapping[str, Sequence[Sequence[int]]],
    observables: Mapping[str, Sequence[int]] | None = None,
    max_degree: int = 2,
    auto_escalate_d3: bool = True,
) -> dict[str, Any]:
    """Probe F_2 nonlinear dynamics via backward invariant distillation (D=2, auto-escalating to D=3
    on small n when D=2 collapses) and optional forward Koopman closure."""
    t0 = time.perf_counter()
    dist = distill_koopman_invariants(n_vars, actions, max_degree=max_degree)
    used_deg = max_degree
    if auto_escalate_d3 and max_degree == 2 and dist.distilled_dim <= 1 and n_vars <= 12:
        dist3 = distill_koopman_invariants(n_vars, actions, max_degree=3)
        if dist3.distilled_dim > dist.distilled_dim:
            dist = dist3
            used_deg = 3

    km_info = None
    if observables:
        km = build_koopman_closure(n_vars, actions, observables, max_dim=128)
        km_info = {
            "status": km.status,
            "dim": km.dim,
            "total_basis_terms": km.total_basis_terms,
            "elapsed_ms": round(km.elapsed_ms, 2),
            "recommended_navigator": "navigate_adjoint" if km.dim <= 64 else "python_bfs",
        }

    if len(dist.conservation_laws) > 0:
        regime = "CONSERVATION_LAW_FOUND"
    elif dist.distilled_dim > 1 or (km_info and km_info["status"] == "exact"):
        regime = "EXACT_KOOPMAN_QUOTIENT"
    else:
        regime = "NONLINEAR_MIXING_WALL"

    return {
        "domain": "f2_dynamics",
        "regime": regime,
        "n_vars": n_vars,
        "distill_degree": used_deg,
        "distilled_dim": dist.distilled_dim,
        "conservation_laws_count": len(dist.conservation_laws),
        "forward_closure": km_info,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def analyze_ode(
    n_vars: int,
    vector_fields: Sequence[dict[tuple[int, ...], Fraction]] | Mapping[str, Sequence[dict[tuple[int, ...], Fraction]]],
    max_degree: int = 2,
) -> dict[str, Any]:
    """Probe single-field or multi-field polynomial ODE over exact Q for polynomial first integrals,
    Darboux transcendental integrals, bilinear controllable subspaces, or Carleman non-closure."""
    t0 = time.perf_counter()
    if isinstance(vector_fields, Mapping):
        res = distill_multi_ode_control(n_vars, vector_fields, max_degree=max_degree)
        if len(res.shared_invariants) > 0:
            regime = "REACHABILITY_OBSTRUCTION"
        elif res.distilled_dim > 1:
            regime = "BILINEAR_CONTROLLABLE_SUBSPACE"
        else:
            regime = "CARLEMAN_NONCLOSURE_WALL"
        return {
            "domain": "ode_control",
            "regime": regime,
            "n_vars": n_vars,
            "fields": list(res.field_names),
            "distilled_dim": res.distilled_dim,
            "shared_invariants_count": len(res.shared_invariants),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    dr = discover_darboux_integrals(n_vars, vector_fields, max_poly_degree=max_degree)
    if len(dr.transcendental_integrals) > 0:
        regime = "DARBOUX_TRANSCENDENTAL_INTEGRABLE"
    elif len(dr.polynomial_integrals) > 0:
        regime = "POLYNOMIAL_INTEGRABLE"
    else:
        ode_res = distill_ode_invariants(n_vars, vector_fields, max_degree=max_degree)
        regime = "CARLEMAN_EIGENSPACE" if ode_res.distilled_dim > 1 else "CARLEMAN_NONCLOSURE_WALL"
    return {
        "domain": "ode",
        "regime": regime,
        "n_vars": n_vars,
        "polynomial_integrals_count": len(dr.polynomial_integrals),
        "darboux_factors_count": len(dr.darboux_factors),
        "transcendental_integrals_count": len(dr.transcendental_integrals),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }




def analyze_hankel(
    states: Sequence[Any],
    actions: Sequence[Any],
    transitions: Mapping[tuple[Any, Any], Any],
    outputs: Mapping[Any, Any],
    initial_state: Any,
    max_refinements: int = 128,
) -> dict[str, Any]:
    """Certify exact-Q minimal Hankel WFA dimension and classify compression regime."""
    wfa = refine_hankel_exact(
        states, actions, transitions,
        {k: Fraction(v) for k, v in outputs.items()},
        initial_state=initial_state,
        max_refinements=max_refinements,
    )
    n_st = len(states)
    if not wfa.certified:
        regime = "UNVERIFIED_BUDGET_CAP"
    elif wfa.dimension < n_st:
        regime = "HANKEL_QUOTIENT_COLLAPSE"
    else:
        regime = "FULL_RANK_AUTOMATON"
    return {
        "domain": "hankel",
        "regime": regime,
        "states": n_st,
        "minimal_hankel_dim": wfa.dimension,
        "compression_ratio": round(n_st / max(1, wfa.dimension), 3),
        "refinements_used": wfa.refinements_used,
        "crt_primes_used": wfa.crt_primes_used,
        "certified": wfa.certified,
        "elapsed_ms": wfa.elapsed_ms,
    }


def analyze_problem(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Unified JSON-spec diagnostic entry point for `algosolve analyze`."""
    kind = str(spec["type"]).lower()
    if kind == "cnf":
        return analyze_cnf(int(spec["n_vars"]), spec["clauses"])
    if kind == "cubic":
        p = CubicPoly(n=int(spec["n"]), const=int(spec.get("const", 0)), linear=int(spec.get("linear", 0)))
        for i, j in spec.get("quad", []):
            p.add_quad(i, j)
        for i, j, k in spec.get("cubic", []):
            p.add_cubic(i, j, k)
        return analyze_cubic(p)
    if kind == "circuit":
        return analyze_circuit([tuple(g) for g in spec["gates"]], n_qubits=spec.get("n_qubits"))
    if kind == "f2_dynamics":
        return analyze_f2_dynamics(
            int(spec["n_vars"]), spec["actions"], spec.get("observables"),
            max_degree=int(spec.get("degree", 2)),
        )
    if kind == "ode":
        def parse_vf(vf_raw: Sequence[Mapping[str, Any]]) -> list[dict[tuple[int, ...], Fraction]]:
            return [{tuple(int(e) for e in k.split(",")): Fraction(v) for k, v in poly.items()} for poly in vf_raw]
        if "vector_fields" in spec:
            vfs = {name: parse_vf(v) for name, v in spec["vector_fields"].items()}
            return analyze_ode(int(spec["n_vars"]), vfs, max_degree=int(spec.get("degree", 2)))
        return analyze_ode(int(spec["n_vars"]), parse_vf(spec["vector_field"]), max_degree=int(spec.get("degree", 2)))
    if kind == "hankel":
        trans = {(t[0], t[1]): t[2] for t in spec["transitions"]}
        return analyze_hankel(spec["states"], spec["actions"], trans, spec["outputs"], spec["initial_state"])
    raise ValueError(f"Unsupported problem type: {kind}")
