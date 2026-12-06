#!/usr/bin/env python3
"""AlgoSolve CLI — Standalone General-Purpose Algebraic Compute Utility."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from algosolve import (
    __version__,
    CubicPoly,
    cubic_exponential_sum,
    eval_circuit_amplitude,
    find_isotropic_subspace,
    parse_dimacs,
    solve_cnf,
    solve_cnf_hybrid,
)


def cmd_sat(args: argparse.Namespace) -> None:
    n_vars, clauses = parse_dimacs(Path(args.cnf))
    res = solve_cnf_hybrid(n_vars, clauses, max_conflicts=args.max_conflicts) if args.hybrid else solve_cnf(n_vars, clauses, max_conflicts=args.max_conflicts)
    print(json.dumps(res, indent=2))


def cmd_cubic(args: argparse.Namespace) -> None:
    data = json.loads(Path(args.json_file).read_text())
    p = CubicPoly(n=data["n"], const=data.get("const", 0), linear=data.get("linear", 0))
    for i, j in data.get("quad", []):
        p.add_quad(i, j)
    for i, j, k in data.get("cubic", []):
        p.add_cubic(i, j, k)
    if args.isotropic_only:
        res = find_isotropic_subspace(p, args.target_dim, max_seconds=args.timeout)
    else:
        res = cubic_exponential_sum(p, pack_seconds=args.timeout)
    print(json.dumps(res, indent=2))


def cmd_circuit(args: argparse.Namespace) -> None:
    data = json.loads(Path(args.json_file).read_text())
    gates = [tuple(g) for g in data["gates"]]
    res = eval_circuit_amplitude(gates, target_y=args.target_y, max_width=args.max_width)
    res["amplitude"] = [res["amplitude"].real, res["amplitude"].imag]
    print(json.dumps(res, indent=2))


def cmd_selftest(_args: argparse.Namespace) -> None:
    # 1. SAT/UNSAT self-test
    php_cls = [[i * 5 + j + 1 for j in range(5)] for i in range(6)]
    for j in range(5):
        for i1 in range(6):
            for i2 in range(i1 + 1, 6):
                php_cls.append([-(i1 * 5 + j + 1), -(i2 * 5 + j + 1)])
    r_sat = solve_cnf(30, php_cls)
    assert r_sat["status"] == "UNSAT"

    # 2. Cubic exponential sum self-test vs brute force (n=14)
    rng = random.Random(42)
    p = CubicPoly(n=14, const=1, linear=rng.randint(0, (1 << 14) - 1))
    for i in range(14):
        for j in range(i + 1, 14):
            if rng.getrandbits(1): p.add_quad(i, j)
            for k in range(j + 1, 14):
                if rng.getrandbits(1): p.add_cubic(i, j, k)
    r_cub = cubic_exponential_sum(p)
    ref = sum(-1 if p.eval_point(x) else 1 for x in range(1 << 14))
    assert r_cub["exact_sum"] == ref

    # 3. Clifford+T amplitude self-test (n=32, T=70 all-to-all)
    crng = random.Random(9000 + 3200 + 71)
    gs = [("H", q) for q in range(32)]
    tp = 0
    for lay in range(14):
        for _ in range(16):
            a, b = crng.sample(range(32), 2)
            gs.append(("CNOT" if crng.getrandbits(1) else "CZ", a, b))
        for _ in range(5):
            if tp < 70:
                gs.append(("T" if tp % 2 == 0 else "Tdg", (lay * 7 + tp * 3) % 32))
                tp += 1
        for q in range(0, 32, 4):
            gs.append(("H", (q + lay) % 32))
    r_cir = eval_circuit_amplitude(gs, target_y=0, max_width=24)
    assert r_cir["status"] == "EXACT" and r_cir["probability"] > 0.0

    print(json.dumps({
        "selftest": "PASS",
        "sat_php65": {"status": r_sat["status"], "ms": r_sat["elapsed_ms"]},
        "cubic_14q": {"exact_sum": r_cub["exact_sum"], "h": r_cub["isotropic_dim"], "ms": r_cub["elapsed_ms"]},
        "circuit_32q_T70": {"prob": r_cir["probability"], "peak_w": r_cir["peak_width"], "ms": r_cir["elapsed_ms"]},
    }, indent=2))




def cmd_koopman(args) -> None:
    """Run JSON-specified F_2 Koopman closure, optional O(log T) prediction, or navigation."""
    import json
    from algosolve.koopman import build_koopman_closure
    spec = json.loads(Path(args.spec).read_text())
    km = build_koopman_closure(
        int(spec["n_vars"]), spec["actions"], spec["observables"],
        max_dim=args.max_dim,
    )
    out = {
        "status": km.status, "dim": km.dim,
        "total_basis_terms": km.total_basis_terms, "elapsed_ms": round(km.elapsed_ms, 3),
    }
    if args.predict_steps is not None and "state_mask" in spec:
        out["prediction"] = list(km.predict_pow(int(spec["state_mask"]), int(args.predict_steps)))
    if "target_obs" in spec and "state_mask" in spec:
        nav = km.navigate_adjoint(int(spec["state_mask"]), spec["target_obs"], max_depth=args.max_depth) if args.adjoint else km.navigate(int(spec["state_mask"]), spec["target_obs"], max_depth=args.max_depth)
        out["navigation"] = {"found": nav.found, "status": nav.status, "actions": list(nav.actions), "visited": nav.visited_states, "elapsed_ms": round(nav.elapsed_ms, 3)}
    print(json.dumps(out, indent=2))


def cmd_distill(args) -> None:
    """Distill maximal degree-<=D F_2 Koopman-invariant subspace & conservation laws from JSON spec."""
    import json
    from algosolve.koopman import distill_koopman_invariants
    spec = json.loads(Path(args.spec).read_text())
    res = distill_koopman_invariants(int(spec["n_vars"]), spec["actions"], max_degree=args.degree)
    out = {
        "initial_monomials": res.initial_monomials,
        "iterations": res.iterations,
        "distilled_dim": res.distilled_dim,
        "conservation_laws": [list(law) for law in res.conservation_laws],
        "elapsed_ms": round(res.elapsed_ms, 3),
    }
    print(json.dumps(out, indent=2))


def cmd_ode(args) -> None:
    """Distill exact rational first integrals and Carleman-Koopman generator for a polynomial ODE JSON spec."""
    import json
    from fractions import Fraction
    from algosolve.rational_koopman import distill_ode_invariants
    spec = json.loads(Path(args.spec).read_text())
    vf = [{tuple(int(e) for e in k.split(",")): Fraction(v) for k, v in poly.items()} for poly in spec["vector_field"]]
    res = distill_ode_invariants(int(spec["n_vars"]), vf, max_degree=args.degree)
    out = {
        "initial_monomials": res.initial_monomials,
        "iterations": res.iterations,
        "distilled_dim": res.distilled_dim,
        "first_integrals": [{",".join(map(str, m)): str(c) for m, c in inv.items()} for inv in res.first_integrals],
        "elapsed_ms": round(res.elapsed_ms, 3),
    }
    print(json.dumps(out, indent=2))




def cmd_analyze(args) -> None:
    """Auto-diagnose and route any JSON problem spec (cnf, cubic, circuit, f2_dynamics, ode)."""
    import json
    from algosolve.analyze import analyze_problem
    spec = json.loads(Path(args.spec).read_text())
    print(json.dumps(analyze_problem(spec), indent=2))




def _json_safe(obj):
    from dataclasses import is_dataclass, asdict
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    return str(obj)


def cmd_hypervisor(args) -> None:
    import json as _json
    from algosolve.perspectives import PerspectiveHypervisor, meta_loop_perspective
    from algosolve.sat import parse_dimacs

    hv = PerspectiveHypervisor()
    if args.use_pretrained:
        hv.load_pretrained_ledger()
    if args.ledger and Path(args.ledger).exists():
        hv.load_motion_ledger(args.ledger)

    if args.list:
        print(_json.dumps({
            "registered_perspectives": list(hv.list_perspectives()),
            "motion_ledger": hv.get_motion_ledger(),
        }, indent=2))
        return

    if not args.spec:
        raise SystemExit("Error: provide a JSON spec or .cnf file path (or use --list).")

    spec_path = Path(args.spec)
    if args.dimacs or spec_path.suffix.lower() == ".cnf":
        n_vars, clauses = parse_dimacs(spec_path.read_text())
        spec = {"type": "cnf", "n_vars": n_vars, "clauses": clauses}
    else:
        spec = _json.loads(spec_path.read_text())

    if args.boundary_lift:
        from algosolve.perspectives import solve_unsat_via_boundary_lift
        res = solve_unsat_via_boundary_lift(spec)
        out = {
            'mode': 'solve_unsat_via_boundary_lift',
            'perspective': res.perspective,
            'status': res.status,
            'classification': res.classification,
            'resolved_stage': res.resolved_stage,
            'verified': res.verified,
            'metrics': res.metrics,
            'elapsed_ms': res.elapsed_ms,
        }
    elif args.diagnose_unsat:
        from algosolve.perspectives import diagnose_unsat_and_synthesize_solutions
        res = diagnose_unsat_and_synthesize_solutions(spec)
        out = {
            'mode': 'diagnose_unsat_and_synthesize_solutions',
            'perspective': res.perspective,
            'status': res.status,
            'classification': res.classification,
            'verified': res.verified,
            'metrics': res.metrics,
            'elapsed_ms': res.elapsed_ms,
        }
    elif getattr(args, "radial", False):
        from algosolve.radial_cascade import radial_solve
        res = radial_solve(spec, allow_boundary_lift=not getattr(args, "no_boundary_lift", False))
        out = {
            "mode": "radial_cascade",
            "perspective": res.perspective,
            "classification": res.classification,
            "status": res.status,
            "resolved_stage": res.resolved_stage,
            "verified": res.verified,
            "metrics": res.metrics,
            "elapsed_ms": res.elapsed_ms,
        }
    elif args.meta_loop:
        res = meta_loop_perspective(spec, motion_ledger=hv.get_motion_ledger())
        out = {
            "mode": "meta_loop_perspective",
            "perspective": res.perspective,
            "classification": res.classification,
            "status": res.status,
            "resolved_stage": res.resolved_stage,
            "verified": res.verified,
            "metrics": res.metrics,
            "elapsed_ms": res.elapsed_ms,
        }
    elif args.portfolio:
        pm = hv.run_portfolio_motion(spec)
        out = {
            "mode": "portfolio_motion",
            "domain": pm.domain,
            "regime": pm.regime,
            "execution_order": pm.execution_order,
            "winning_perspective": pm.winning_perspective,
            "status": pm.status,
            "classification": pm.classification,
            "verified": pm.verified,
            "attempts": pm.attempts,
            "elapsed_ms": pm.elapsed_ms,
        }
    else:
        dec = hv.escalate_on_difficulty(spec, force_perspective=args.perspective)
        out = {
            "mode": "escalate_on_difficulty",
            "domain": dec.domain,
            "difficulty_detected": dec.difficulty_detected,
            "difficulty_reason": dec.difficulty_reason,
            "selected_perspective": dec.selected_perspective,
            "classification": dec.classification,
            "status": dec.result.status,
            "resolved_stage": dec.result.resolved_stage,
            "verified": dec.result.verified,
            "metrics": dec.result.metrics,
            "elapsed_ms": dec.elapsed_ms,
        }

    if args.ledger:
        hv.save_motion_ledger(args.ledger)
        out["ledger_saved"] = args.ledger

    print(_json.dumps(out, indent=2, default=_json_safe))


def main() -> None:
    parser = argparse.ArgumentParser(prog="algosolve", description="AlgoSolve: Algebraic Hybrid Compute Utility")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sat = sub.add_parser("sat", help="Solve a DIMACS CNF file via C11 2-watched-literal CDCL")
    p_sat.add_argument("cnf", help="Path to .cnf file")
    p_sat.add_argument("--max-conflicts", type=int, default=500_000)
    p_sat.add_argument("--hybrid", action="store_true", help="Enable semantic XOR + GF(2) pre-pass")
    p_sat.set_defaults(func=cmd_sat)

    p_cub = sub.add_parser("cubic", help="Evaluate exact GF(2) cubic exponential sum or find isotropic subspace")
    p_cub.add_argument("json_file", help="Path to cubic polynomial JSON {n, const, linear, quad, cubic}")
    p_cub.add_argument("--isotropic-only", action="store_true")
    p_cub.add_argument("--target-dim", type=int, default=8)
    p_cub.add_argument("--timeout", type=float, default=5.0)
    p_cub.set_defaults(func=cmd_cubic)

    p_cir = sub.add_parser("circuit", help="Compute exact Clifford+T target amplitude via moving-frame matroid compression")
    p_cir.add_argument("json_file", help="Path to circuit JSON {gates: [['H',0], ['CNOT',0,1], ['T',1], ...]}")
    p_cir.add_argument("--target-y", type=int, default=0)
    p_cir.add_argument("--max-width", type=int, default=25)
    p_cir.set_defaults(func=cmd_circuit)

    p_st = sub.add_parser("selftest", help="Run built-in verification across SAT, Cubic, and Circuit engines")
    p_st.set_defaults(func=cmd_selftest)

    p_k = sub.add_parser("koopman", help="Exact F_2 Koopman closure, O(log T) prediction & navigation")
    p_k.add_argument("spec", help="Path to JSON system specification")
    p_k.add_argument("--max-dim", type=int, default=256)
    p_k.add_argument("--predict-steps", type=int, default=None)
    p_k.add_argument("--max-depth", type=int, default=32)
    p_k.add_argument("--adjoint", action="store_true")
    p_k.set_defaults(func=cmd_koopman)

    p_d = sub.add_parser("distill", help="Backward fixed-point F_2 Koopman invariant & conservation law distillation")
    p_d.add_argument("spec", help="Path to JSON system specification")
    p_d.add_argument("--degree", type=int, default=2)
    p_d.set_defaults(func=cmd_distill)

    p_o = sub.add_parser("ode", help="Exact Q continuous-time Lie-derivative ODE invariant distillation")
    p_o.add_argument("spec", help="Path to JSON ODE specification")
    p_o.add_argument("--degree", type=int, default=2)
    p_o.set_defaults(func=cmd_ode)

    p_an = sub.add_parser("analyze", help="Self-steering diagnostic router for any JSON problem spec")
    p_an.add_argument("spec", help="Path to JSON spec with type in {cnf, cubic, circuit, f2_dynamics, ode}")
    p_an.set_defaults(func=cmd_analyze)


    p_hv = sub.add_parser("hypervisor", help="20-Strategy Hypervisor (Perspective1–Perspective19 + MetaLoop) & RadialCascade")
    p_hv.add_argument("spec", nargs="?", default=None, help="Path to JSON problem spec or DIMACS .cnf file")
    p_hv.add_argument("--dimacs", action="store_true", help="Parse input file as DIMACS CNF")
    p_hv.add_argument("--list", action="store_true", help="List all registered Perspectives and exit")
    p_hv.add_argument("--perspective", default=None, help="Explicitly force a registered Perspective (e.g. Perspective1..Perspective19, MetaLoop)")
    p_hv.add_argument("--portfolio", action="store_true", help="Run ranked portfolio motion across Perspectives with MetaLoop fallback")
    p_hv.add_argument("--radial", action="store_true", help="Run RadialCascade universal breathing-sphere solver")
    p_hv.add_argument("--no-boundary-lift", action="store_true", help="Disable Perspective18 boundary lift inside --radial")
    p_hv.add_argument("--meta-loop", action="store_true", help="Run cooperative interleaved meta_loop_perspective")
    p_hv.add_argument("--diagnose-unsat", action="store_true", help="Diagnose why an instance is UNSAT in native terms & synthesize verified SAT repairs (Perspective13)")
    p_hv.add_argument("--boundary-lift", action="store_true", help="Lift an UNSAT boundary into the minimum-dimension SAT space and solve (Perspective18)")
    p_hv.add_argument("--ledger", default=None, help="Path to persistent JSON motion ledger (load before, save after)")
    p_hv.add_argument("--use-pretrained", action="store_true", help="Preload bundled tournament-trained motion ledger priors")
    p_hv.set_defaults(func=cmd_hypervisor)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
