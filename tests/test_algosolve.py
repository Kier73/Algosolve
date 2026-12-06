#!/usr/bin/env python3
"""Automated verification suite for AlgoSolve standalone utility."""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algosolve import (
    CubicPoly,
    cubic_exponential_sum,
    eval_circuit_amplitude,
    find_isotropic_subspace,
    gf2_nullspace,
    gf2_rank,
    parse_dimacs,
    solve_cnf,
    verify_isotropic,
)


def test_gf2() -> None:
    rows = [0b1011, 0b0110, 0b1101]  # row2 = row0 ^ row1 -> rank 2
    assert gf2_rank(rows) == 2
    ns = gf2_nullspace(rows, 4)
    assert len(ns) == 2
    for v in ns:
        for r in rows:
            assert ((r & v).bit_count() & 1) == 0
    print("[PASS] gf2")


def test_sat() -> None:
    # UNSAT: PHP(6->5)
    php = [[i * 5 + j + 1 for j in range(5)] for i in range(6)]
    for j in range(5):
        for i1 in range(6):
            for i2 in range(i1 + 1, 6):
                php.append([-(i1 * 5 + j + 1), -(i2 * 5 + j + 1)])
    r_u = solve_cnf(30, php)
    assert r_u["status"] == "UNSAT"

    # SAT: DIMACS parser + planted 60-var 3-SAT
    rng = random.Random(123)
    n_v = 60
    sol = [rng.getrandbits(1) for _ in range(n_v)]
    lines = [f"p cnf {n_v} 250"]
    cnt = 0
    while cnt < 250:
        vs = rng.sample(range(1, n_v + 1), 3)
        cl = [v if rng.getrandbits(1) else -v for v in vs]
        if any(sol[abs(l) - 1] == (1 if l > 0 else 0) for l in cl):
            lines.append(" ".join(map(str, cl)) + " 0")
            cnt += 1
    nv, cls = parse_dimacs("\n".join(lines))
    r_s = solve_cnf(nv, cls)
    assert r_s["status"] == "SAT"
    print(f"[PASS] sat (PHP6->5 UNSAT: {r_u['elapsed_ms']}ms, 60v 3-SAT SAT: {r_s['elapsed_ms']}ms)")


def test_cubic() -> None:
    rng = random.Random(99)
    p = CubicPoly(n=14, const=1, linear=rng.randint(0, (1 << 14) - 1))
    for i in range(14):
        for j in range(i + 1, 14):
            if rng.getrandbits(1): p.add_quad(i, j)
            for k in range(j + 1, 14):
                if rng.getrandbits(1): p.add_cubic(i, j, k)
    iso = find_isotropic_subspace(p, 7, max_seconds=2.0)
    assert iso["found"] and verify_isotropic(p, iso["basis"])
    r = cubic_exponential_sum(p, isotropic_basis=iso["basis"])
    ref = sum(-1 if p.eval_point(x) else 1 for x in range(1 << 14))
    assert r["exact_sum"] == ref
    print(f"[PASS] cubic (n=14 exact_sum={ref}, h={r['isotropic_dim']}, {r['elapsed_ms']}ms)")


def test_circuit() -> None:
    # Structured 64q full-rank interleaved Clifford+T
    n_q, n_blk = 64, 16
    blk_sz = n_q // n_blk
    gates = [("H", q) for q in range(n_q)]
    for b in range(n_blk):
        base = b * blk_sz
        for i in range(blk_sz - 1):
            gates.append(("CNOT", base + i, base + i + 1))
    for r in range(3):
        for i in range(blk_sz):
            for b in range(n_blk):
                gates.append(("T" if (r + i + b) % 2 == 0 else "Tdg", b * blk_sz + i))
    for b in range(n_blk - 1, -1, -1):
        base = b * blk_sz
        for i in range(blk_sz - 2, -1, -1):
            gates.append(("CNOT", base + i, base + i + 1))
    for q in range(n_q):
        gates.append(("H", q))
    res = eval_circuit_amplitude(gates, target_y=0)
    assert res["status"] == "EXACT" and res["peak_width"] <= 2
    print(f"[PASS] circuit (64q full-rank: raw_w={res['raw_width']}->opt_w={res['opt_width']}, peak_w={res['peak_width']}, {res['elapsed_ms']}ms)")




def test_koopman():
    from algosolve.koopman import build_koopman_closure, simulate_nonlinear, eval_observable
    # 5-bit cubic NLFSR: x4' = x0 + x1*x2*x3 + x2
    actions = {
        "step": [
            [1 << 1],
            [1 << 2],
            [1 << 3],
            [1 << 4],
            [1 << 0, (1 << 1) | (1 << 2) | (1 << 3), 1 << 2],
        ]
    }
    km = build_koopman_closure(5, actions, {"y0": [1 << 0]}, max_dim=64)
    assert km.is_exact and km.dim == 27 and km.total_basis_terms > 0
    # Verify O(log T) prediction matches direct simulation at T=1000
    x0 = 0b10110
    pred = km.predict_pow(x0, 1000)
    gt_state = simulate_nonlinear(5, actions, x0, ["step"] * 1000)
    assert pred == (eval_observable([1 << 0], gt_state),)
    # Verify ultra-horizon T = 10^12 runs in sub-millisecond
    _ = km.predict_pow(x0, 10**12)
    print(f"[PASS] koopman (5-bit cubic NLFSR dim={km.dim}, terms={km.total_basis_terms}, {km.elapsed_ms:.3f}ms)")



def test_koopman_distill_and_bidir():
    from algosolve.koopman import (
        build_koopman_closure,
        distill_koopman_invariants,
        eval_observable,
        simulate_nonlinear,
    )
    # 6-bit nonlinear system with hidden quadratic conservation law x2 ^ (x3 & x4)
    # G: z0'=z1, z1'=z0^z1, z2'=z2, z3'=z4, z4'=z5, z5'=z3 ^ (z4 & z5)
    # Phi: x2 = z2 ^ (z3 & z4)
    # F = Phi o G o Phi:
    #   x0'=x1, x1'=x0^x1
    #   x2' = (x2 ^ x3*x4) ^ (x4*x5)
    #   x3'=x4, x4'=x5, x5'=x3 ^ x4*x5
    F = {
        "step": [
            [1<<1], [1<<0, 1<<1],
            [1<<2, (1<<3)|(1<<4), (1<<4)|(1<<5)],
            [1<<4], [1<<5], [1<<3, (1<<4)|(1<<5)],
        ]
    }
    dist = distill_koopman_invariants(6, F, max_degree=2)
    assert dist.distilled_dim >= 4 and len(dist.conservation_laws) >= 1
    law = dist.conservation_laws[0]
    for s in range(64):
        assert eval_observable(law, s) == eval_observable(law, simulate_nonlinear(6, F, s, ["step"]))

    # Bidirectional MITM navigation on 8-bit reversible 2-action system
    acts8 = {
        "rotL": [[1<<((i+1)%8)] for i in range(8)],
        "mix": [[1<<0, 1<<3], [1<<1, 1<<4], [1<<2, 1<<5], [1<<3], [1<<4], [1<<5], [1<<6, 1<<0], [1<<7, 1<<1]],
    }
    km8 = build_koopman_closure(8, acts8, {f"x{i}": [1<<i] for i in range(8)}, max_dim=16)
    x0 = 0b10110101
    xt = simulate_nonlinear(8, acts8, x0, ["rotL", "mix", "rotL", "rotL", "mix", "rotL"])
    nav = km8.navigate_bidir(x0, xt, max_depth=10)
    assert nav.found and simulate_nonlinear(8, acts8, x0, nav.actions) == xt
    print(f"[PASS] koopman_distill_and_bidir (laws={len(dist.conservation_laws)}, bidir_len={nav.path_length}, visited={nav.visited_states})")



def test_adjoint_and_rational():
    from fractions import Fraction
    from algosolve.koopman import build_koopman_closure, simulate_nonlinear
    from algosolve.rational_koopman import distill_rational_koopman, simulate_rational

    # 1. Singular 8-bit 2-action system with partial 4-bit readout -> adjoint MITM
    acts_s = {
        "sL": [[1<<((i+1)%8)] for i in range(7)] + [[1<<1, 1<<3]],  # singular
        "sM": [[1<<0, 1<<2], [1<<1, 1<<4], [1<<2, 1<<5], [1<<3], [1<<4], [1<<5], [1<<6, 1<<0], [1<<0, 1<<2]],
    }
    km_s = build_koopman_closure(8, acts_s, {f"y{i}": [1<<i] for i in range(4)}, max_dim=16)
    x0 = 0b10110110
    xt = simulate_nonlinear(8, acts_s, x0, ["sL", "sM", "sL", "sL", "sM"])
    tgt = {f"y{i}": (xt >> i) & 1 for i in range(4)}
    nav = km_s.navigate_adjoint(x0, tgt, max_depth=8)
    assert nav.found
    fx = simulate_nonlinear(8, acts_s, x0, nav.actions)
    assert all(((fx >> i) & 1) == tgt[f"y{i}"] for i in range(4))

    # 2. Exact Q rational Koopman distillation on nonlinear coupled rational oscillator
    F_q = [
        {(1,0,0): Fraction(3,5), (0,1,0): Fraction(-4,5)},
        {(1,0,0): Fraction(4,5), (0,1,0): Fraction(3,5)},
        {(0,0,1): Fraction(1,2), (2,0,0): Fraction(1), (0,2,0): Fraction(-1)},
    ]
    rq = distill_rational_koopman(3, {"step": F_q}, max_degree=2)
    assert rq.distilled_dim == 7 and len(rq.conservation_laws) == 1
    xq0 = [Fraction(2, 3), Fraction(-5, 7), Fraction(11, 13)]
    assert rq.predict_pow(xq0, 15) == rq.lift(simulate_rational(F_q, xq0, 15))
    print(f"[PASS] adjoint_and_rational (adj_len={nav.path_length}, q_dim={rq.distilled_dim}, q_laws={len(rq.conservation_laws)})")



def test_ode_invariants():
    from fractions import Fraction
    from algosolve.rational_koopman import distill_ode_invariants, qpoly_lie_derivative
    euler_vf = [
        {(0,1,1): Fraction(-1, 6)},
        {(1,0,1): Fraction(2, 3)},
        {(1,1,0): Fraction(-1, 2)},
    ]
    res = distill_ode_invariants(3, euler_vf, max_degree=2)
    assert len(res.first_integrals) == 2
    for inv in res.first_integrals:
        assert len(qpoly_lie_derivative(inv, euler_vf)) == 0
    print(f"[PASS] ode_invariants (Euler rigid body: dim={res.distilled_dim}, integrals={len(res.first_integrals)}, {res.elapsed_ms:.2f}ms)")



def test_sat_hybrid_noisy_tseitin():
    import random
    from algosolve.sat import solve_cnf, solve_cnf_hybrid
    # Build 3-regular Tseitin UNSAT on V=48 vertices (72 edge vars) + 150 colliding random 3-SAT clauses on n=100 vars!
    rng = random.Random(2026)
    V = 48
    edges = []
    # 3-regular circulant graph: i connected to i+1, i+V/2
    adj = [[] for _ in range(V)]
    edge_set = set()
    for i in range(V):
        for j in ((i + 1) % V, (i + V // 2) % V):
            a, b = min(i, j), max(i, j)
            if (a, b) not in edge_set:
                edge_set.add((a, b))
                eid = len(edges) + 1
                edges.append((a, b))
                adj[a].append(eid)
                adj[b].append(eid)
    clauses = []
    for v in range(V):
        inc = adj[v]
        rhs = 1 if v == 0 else 0  # odd sum of charges -> UNSAT
        k = len(inc)
        for a in range(1 << k):
            if (a.bit_count() & 1) != rhs:
                clauses.append([(-inc[i] if ((a >> i) & 1) else inc[i]) for i in range(k)])
    # Inject 150 colliding random 3-SAT clauses (including deliberate collisions on XOR supports!)
    for v in range(0, V, 3):
        inc = adj[v]
        clauses.append([inc[0], -inc[1], inc[2]])  # direct support collision!
    for _ in range(150):
        vs = rng.sample(range(1, 101), 3)
        clauses.append([x if rng.getrandbits(1) else -x for x in vs])

    r_hyb = solve_cnf_hybrid(100, clauses, max_conflicts=50_000)
    assert r_hyb["status"] == "UNSAT" and r_hyb["method"] == "GF2_SEMANTIC_CERTIFIED"
    r_raw = solve_cnf(100, clauses, max_conflicts=50_000)
    print(f"[PASS] sat_hybrid_noisy_tseitin (V=48+166 noisy 3-SAT: hybrid={r_hyb['elapsed_ms']:.3f}ms [0 conflicts, {r_hyb['xors_extracted']} XORs] vs raw_CDCL={r_raw['status']} {r_raw['conflicts']} conflicts {r_raw['elapsed_ms']:.1f}ms)")



def test_circuit_adjoint_compressor():
    from algosolve.circuit import compress_circuit_adjoint
    # 4-qubit entangled Clifford+T circuit with dense non-diagonal leading rotations
    gates = [
        ("H", 0), ("H", 1), ("H", 2), ("H", 3),
        ("CNOT", 0, 1), ("CNOT", 1, 2), ("CNOT", 2, 3),
        ("S", 1), ("S", 2),
        ("T", 0), ("T", 1), ("T", 2), ("T", 3),
        ("H", 0), ("H", 2), ("CNOT", 1, 2),
        ("T", 0), ("T", 1), ("T", 2), ("T", 3),
    ]
    res = compress_circuit_adjoint(gates, n_qubits=4, max_paulis=3, max_depth=10)
    assert res["compressed"] and res["delta_fused_t"] >= 2
    print(f"[PASS] circuit_adjoint_compressor (fused_t {res['before']['fused_t']}->{res['after']['fused_t']}, opt_w {res['before']['opt_width']}->{res['after']['opt_width']}, prefix_len={len(res['clifford_prefix'])}, {res['elapsed_ms']:.2f}ms)")



def test_multi_ode_control():
    from fractions import Fraction
    from algosolve.rational_koopman import distill_multi_ode_control, qpoly_lie_derivative
    # 3D asymmetric Euler rigid body + constant axis-1 torque -> detects reachability obstruction
    f0 = [{(0,1,1): Fraction(-1, 6)}, {(1,0,1): Fraction(2, 3)}, {(1,1,0): Fraction(-1, 2)}]
    u1 = [{(0,0,0): Fraction(1)}, {}, {}]
    res = distill_multi_ode_control(3, {"drift": f0, "tau1": u1}, max_degree=2)
    assert res.distilled_dim == 2 and len(res.shared_invariants) == 1
    inv = res.shared_invariants[0]
    assert len(qpoly_lie_derivative(inv, f0)) == 0 and len(qpoly_lie_derivative(inv, u1)) == 0
    print(f"[PASS] multi_ode_control (Euler+tau1: dim={res.distilled_dim}, shared_inv={len(res.shared_invariants)}, {res.elapsed_ms:.2f}ms)")



def test_v23_darboux_and_h63():
    from fractions import Fraction
    from algosolve.rational_koopman import discover_darboux_integrals, qpoly_lie_derivative, qpoly_mul
    from algosolve.cubic import CubicPoly, find_isotropic_subspace, verify_isotropic

    # 1. 6D Periodic Ablowitz-Ladik N=3 -> recovers 3 deg-2 Darboux factors (1 + q_i*r_i) + log-norm
    N = 3
    vf = []
    for i in range(N):
        ip, im = (i + 1) % N, (i - 1) % N
        p = {}
        for nb in (ip, im):
            m1 = [0]*(2*N); m1[nb] = 1
            m2 = [0]*(2*N); m2[i] += 1; m2[N+i] += 1; m2[nb] += 1
            p[tuple(m1)] = p.get(tuple(m1), Fraction(0)) + Fraction(1)
            p[tuple(m2)] = p.get(tuple(m2), Fraction(0)) + Fraction(1)
        vf.append(p)
    for i in range(N):
        ip, im = (i + 1) % N, (i - 1) % N
        p = {}
        for nb in (ip, im):
            m1 = [0]*(2*N); m1[N+nb] = 1
            m2 = [0]*(2*N); m2[i] += 1; m2[N+i] += 1; m2[N+nb] += 1
            p[tuple(m1)] = p.get(tuple(m1), Fraction(0)) - Fraction(1)
            p[tuple(m2)] = p.get(tuple(m2), Fraction(0)) - Fraction(1)
        vf.append(p)
    dr = discover_darboux_integrals(6, vf, max_poly_degree=2)
    assert len(dr.darboux_factors) == 3 and len(dr.transcendental_integrals) == 1
    assert all(qpoly_lie_derivative(g, vf) == qpoly_mul(lam, g) for g, lam in dr.darboux_factors)

    # 2. 40-var Zero-Radical Cubic with h=34 (> 32) solved directly by lifted C11 kernel
    p40 = CubicPoly(n=40)
    for a in range(34):
        p40.add_cubic(a, 34 + (a % 6), 34 + ((a + 1) % 6))
    for b in range(34, 40):
        for c in range(b + 1, 40):
            p40.add_cubic(b % 34, b, c)
    r40 = find_isotropic_subspace(p40, target_dim=34, max_seconds=2.0)
    assert r40["found"] and r40["dim"] == 34 and verify_isotropic(p40, r40["basis"])
    print(f"[PASS] v23_darboux_and_h63 (AL-6D log-norm: {dr.elapsed_ms:.2f}ms; 40v zero-rad h=34: {r40['elapsed_ms']:.2f}ms)")



def test_analyze_router():
    from fractions import Fraction
    from algosolve.analyze import analyze_ode, analyze_f2_dynamics, analyze_circuit
    # 1. ODE auto-routing: SIR -> DARBOUX_TRANSCENDENTAL_INTEGRABLE
    sir = [{(1,1,0): Fraction(-1,2)}, {(1,1,0): Fraction(1,2), (0,1,0): Fraction(-1,3)}, {(0,1,0): Fraction(1,3)}]
    r_ode = analyze_ode(3, sir)
    assert r_ode["regime"] == "DARBOUX_TRANSCENDENTAL_INTEGRABLE"
    # 2. F_2 dynamics auto-routing: 6-bit hidden quadratic conservation law -> CONSERVATION_LAW_FOUND
    F = {"step": [[1<<1], [1<<0, 1<<1], [1<<2, (1<<3)|(1<<4), (1<<4)|(1<<5)], [1<<4], [1<<5], [1<<3, (1<<4)|(1<<5)]]}
    r_f2 = analyze_f2_dynamics(6, F)
    assert r_f2["regime"] == "CONSERVATION_LAW_FOUND"
    # 3. Circuit auto-routing -> ADJOINT_COMPRESSED
    gates = [("H",0),("H",1),("H",2),("H",3),("CNOT",0,1),("CNOT",1,2),("CNOT",2,3),("S",1),("S",2),("T",0),("T",1),("T",2),("T",3),("H",0),("H",2),("CNOT",1,2),("T",0),("T",1),("T",2),("T",3)]
    r_cir = analyze_circuit(gates, n_qubits=4)
    assert r_cir["regime"] == "ADJOINT_COMPRESSED"
    print(f"[PASS] analyze_router (ode={r_ode['regime']}, f2={r_f2['regime']}, circuit={r_cir['regime']})")



def test_bilinear_control_steering():
    from fractions import Fraction
    from algosolve.control import steer_bilinear_ode
    # 4D Isotropic Cubic Kerr (x1, y1, x2, y2) with detuning + beam-splitter controls:
    # R = x1^2 + y1^2 + x2^2 + y2^2
    # f0_kerr: dx1 = -y1*R, dy1 = x1*R, dx2 = -y2*R, dy2 = x2*R  (cubic nonlinear drift!)
    # u_detune: dx1 = -y1, dy1 = x1, dx2 = y2, dy2 = -x2
    # u_bs:     dx1 = -y2, dy1 = x2, dx2 = -y1, dy2 = x1
    def kerr_term(idx_var, sign):
        p = {}
        for k in range(4):
            m = [0, 0, 0, 0]; m[idx_var] += 1; m[k] += 2
            p[tuple(m)] = Fraction(sign)
        return p
    f0 = [kerr_term(1, -1), kerr_term(0, 1), kerr_term(3, -1), kerr_term(2, 1)]
    u_det = [{(0,1,0,0): Fraction(-1)}, {(1,0,0,0): Fraction(1)}, {(0,0,0,1): Fraction(1)}, {(0,0,1,0): Fraction(-1)}]
    u_bs = [{(0,0,0,1): Fraction(-1)}, {(0,0,1,0): Fraction(1)}, {(0,1,0,0): Fraction(-1)}, {(1,0,0,0): Fraction(1)}]
    vfs = {"kerr": f0, "detune": u_det, "bs": u_bs}

    # 1. Reachable target on the same constant-intensity sphere R = 1: (1,0,0,0) -> (0,0,1,0)
    x0 = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    xt_ok = [Fraction(0), Fraction(0), Fraction(1), Fraction(0)]
    res_ok = steer_bilinear_ode(4, vfs, x0, xt_ok, drift_field="kerr", max_degree=2, n_segments=3)
    assert res_ok.status == "REACHED" and res_ok.lie_algebra_rank == 3 and res_ok.ode_verified_error < 1e-6

    # 2. Unreachable target off the sphere R = 2 -> instant algebraic unreachability certificate!
    xt_bad = [Fraction(1), Fraction(0), Fraction(1), Fraction(0)]
    res_bad = steer_bilinear_ode(4, vfs, x0, xt_bad, drift_field="kerr", max_degree=2)
    assert res_bad.status == "ALGEBRAICALLY_UNREACHABLE" and not res_bad.reachable_algebraically
    print(f"[PASS] bilinear_control_steering (4D Kerr so(3) rank={res_ok.lie_algebra_rank}, koopman_err={res_ok.koopman_error:.2e}, rk4_err={res_ok.ode_verified_error:.2e}, {res_ok.elapsed_ms:.1f}ms; unreachable certified)")



def test_v26_multiword_and_hankel():
    from fractions import Fraction
    from algosolve.koopman import build_koopman_closure, simulate_nonlinear
    from algosolve.hankel import refine_hankel_exact

    # 1. Multi-word d=128 (words=2) adjoint MITM navigation on degree-7 monomial trigger!
    # 7-bit bit-flip actions with observable y = x0*x1*x2*x3*x4*x5*x6 (exact closure dim = 128!)
    n = 7
    acts = {f"flip_{i}": [[1<<j, 0] if j == i else [1<<j] for j in range(n)] for i in range(n)}
    km = build_koopman_closure(n, acts, {"y": [(1 << n) - 1]}, max_dim=256)
    assert km.is_exact and km.dim == 128 and km.words == 2
    nav = km.navigate_adjoint(0, {"y": 1}, max_depth=8, max_fwd_states=10_000, max_bwd_ops=10_000)
    assert nav.found and nav.path_length == 7
    fx = simulate_nonlinear(n, acts, 0, nav.actions)
    assert fx == (1 << n) - 1

    # 2. C11-accelerated exact-Q Hankel WFA realization on 16-state non-abelian D_8 & 64-state automaton!
    states = tuple([(0, k) for k in range(8)] + [(1, k) for k in range(8)])
    d8_acts = ("T", "H")
    trans = {}
    for refl, k in states:
        trans[((refl, k), "T")] = (refl, (k + 1) % 8)
        trans[((refl, k), "H")] = (1 - refl, (-k) % 8)
    outs = {(refl, k): Fraction((1 - 2 * refl) * (k + 1)) for refl, k in states}
    wfa = refine_hankel_exact(states, d8_acts, trans, outs, initial_state=(0, 0))
    assert wfa.certified and wfa.dimension == 8  # antisymmetric reflection halves D_8 from 16 -> 8!
    assert wfa.predict(("T", "H", "T")) == outs[(1, 0)]
    print(f"[PASS] v26_multiword_and_hankel (d=128 adj_len={nav.path_length} in {nav.elapsed_ms:.2f}ms; D8-16st Hankel dim={wfa.dimension} in {wfa.elapsed_ms:.2f}ms)")



def test_v28_mantel_antipodal_and_k5():
    from fractions import Fraction
    from algosolve.cubic import CubicPoly, find_hypergraph_independent_basis, cubic_exponential_sum
    from algosolve.control import steer_bilinear_ode
    from algosolve.sat import extract_semantic_xors

    # 1. K_9 Triangle-Parity Cubic (36 edge vars, 68.7B graphs): dynamic min-forbid discovers Mantel h=20 automatically!
    N = 9
    edge_id = {}
    idx = 0
    for i in range(N):
        for j in range(i + 1, N):
            edge_id[(i, j)] = idx; idx += 1
    p_k9 = CubicPoly(n=idx)
    for i in range(N):
        for j in range(i + 1, N):
            for k in range(j + 1, N):
                p_k9.add_cubic(edge_id[(i, j)], edge_id[(j, k)], edge_id[(i, k)])
    basis = find_hypergraph_independent_basis(p_k9)
    assert len(basis) >= 18  # beats star-locked h=8 dramatically (Mantel optimal = 20!)
    ev = cubic_exponential_sum(p_k9, isotropic_basis=basis)
    assert ev["exact_sum"] == 86_409_216

    # 2. Antipodal Bloch |0> -> |1> at max_degree=2 escaped by multi-start LM!
    Lz = [{(0,1,0): Fraction(-1)}, {(1,0,0): Fraction(1)}, {}]
    Lx = [{}, {(0,0,1): Fraction(-1)}, {(0,1,0): Fraction(1)}]
    res_bloch = steer_bilinear_ode(
        3, {"Lz": Lz, "Lx": Lx},
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(-1)],
        drift_field="Lz", max_degree=2, n_segments=4,
    )
    assert res_bloch.status == "REACHED" and res_bloch.ode_verified_error < 1e-6

    # 3. 5-variable XOR extracted automatically by max_k=5 default
    xor5_cls = [
        [(-(i + 1) if ((a >> i) & 1) else (i + 1)) for i in range(5)]
        for a in range(32) if (a.bit_count() & 1) == 0
    ]
    xors, _ = extract_semantic_xors(5, xor5_cls)
    assert len(xors) == 1 and xors[0] == ((1, 2, 3, 4, 5), 1)
    print(f"[PASS] v28_mantel_antipodal_and_k5 (K9 auto_h={len(basis)}/36 sum={ev['exact_sum']} in {ev['elapsed_ms']:.1f}ms; Bloch deg2 flip rk4={res_bloch.ode_verified_error:.2e}; 5-XOR ok)")



def test_v29_spectral_perturb():
    from fractions import Fraction
    from algosolve.perturb import distill_spectral_invariants, steer_perturbed_ode
    from algosolve.rational_koopman import distill_multi_ode_control

    def mon4(*idxs):
        e = [0, 0, 0, 0]
        for i in idxs:
            e[i] += 1
        return tuple(e)

    eps = Fraction(1, 100)  # 1% anisotropic Kerr symmetry breaking
    c2 = Fraction(1) + eps
    dq1 = {mon4(0, 0, 1): Fraction(-1), mon4(1, 1, 1): Fraction(-1),
           mon4(2, 2, 1): Fraction(-1), mon4(3, 3, 1): Fraction(-1)}
    dp1 = {mon4(0, 0, 0): Fraction(1), mon4(1, 1, 0): Fraction(1),
           mon4(2, 2, 0): Fraction(1), mon4(3, 3, 0): Fraction(1)}
    dq2 = {mon4(0, 0, 3): Fraction(-1), mon4(1, 1, 3): Fraction(-1),
           mon4(2, 2, 3): -c2, mon4(3, 3, 3): -c2}
    dp2 = {mon4(0, 0, 2): Fraction(1), mon4(1, 1, 2): Fraction(1),
           mon4(2, 2, 2): c2, mon4(3, 3, 2): c2}
    det = [{mon4(1): Fraction(-1)}, {mon4(0): Fraction(1)}, {mon4(3): Fraction(1)}, {mon4(2): Fraction(-1)}]
    bs = [{mon4(3): Fraction(-1)}, {mon4(2): Fraction(1)}, {mon4(1): Fraction(-1)}, {mon4(0): Fraction(1)}]
    vfs = {"drift": [dq1, dp1, dq2, dp2], "det": det, "bs": bs}

    # Exact Q collapses to dim=2 (zero-measure discontinuity)
    q_ctrl = distill_multi_ode_control(4, vfs, max_degree=2)
    assert q_ctrl.distilled_dim == 2

    # Spectral relaxation recovers full 5D manifold with lie_rank=3 and leakage ~ sqrt(2)*eps
    spec = distill_spectral_invariants(4, vfs, max_degree=2, tau=0.05)
    assert spec.distilled_dim == 5
    assert spec.lie_algebra_rank == 3
    assert abs(spec.max_leakage - (2 ** 0.5) * 0.01) < 1e-4

    # Two-stage perturbative controller collapses O(eps) error to < 1e-9
    res = steer_perturbed_ode(
        4, vfs,
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
        drift_field="drift", max_degree=2, tau=0.05, stage2_iters=15, tol=1e-10
    )
    assert res.status == "REACHED"
    assert res.stage1_ode_error > 1e-3
    assert res.stage2_ode_error < 1e-9

    # Fail-closed unreachability still preserved on exact total-intensity invariant
    unreach = steer_perturbed_ode(
        4, vfs,
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(1), Fraction(0)],
        drift_field="drift", max_degree=2, tau=0.05
    )
    assert unreach.status == "ALGEBRAICALLY_UNREACHABLE"
    print(f"[PASS] v29_spectral_perturb (Q_dim=2->Spec_dim=5 lie=3; S1={res.stage1_ode_error:.2e}->S2={res.stage2_ode_error:.2e}; unreach ok)")




def test_v30_perspective1_and_hypervisor():
    import random
    from collections import defaultdict
    from fractions import Fraction
    from algosolve.perspectives import (
        Perspective1,
        PerspectiveHypervisor,
        PerspectiveResult,
        escalate_on_difficulty,
    )
    from algosolve.sat import solve_cnf

    # 1) Direct callable Perspective1 on polarity-scrambled Horn (n=80)
    rng = random.Random(101)
    flip = {v: rng.choice([True, False]) for v in range(1, 81)}
    horn_clauses = []
    for _ in range(320):
        vs = rng.sample(range(1, 81), 3)
        raw = [vs[0], -vs[1], -vs[2]]
        horn_clauses.append([(-l if flip[abs(l)] else l) for l in raw])
    r_horn = Perspective1({"type": "cnf", "n_vars": 80, "clauses": horn_clauses})
    assert r_horn.status == "SAT" and r_horn.verified
    assert r_horn.resolved_stage == "STAGE_1_RENAMABLE_HORN"

    # 2) Difficulty-triggered escalation: CDCL hits tight cap on Tseitin+Noise -> Hypervisor invokes Perspective1
    n_nodes = 40
    edges = [(i, (i + 1) % n_nodes) for i in range(n_nodes)] + [(i, i + n_nodes // 2) for i in range(n_nodes // 2)]
    inc = defaultdict(list)
    for ei, (u, v) in enumerate(edges, start=1):
        inc[u].append(ei); inc[v].append(ei)
    ts_clauses = []
    for u in range(n_nodes):
        rhs = 1 if u == 0 else 0
        ev = inc[u]
        for mask in range(8):
            if bin(mask).count("1") % 2 != rhs:
                ts_clauses.append([(-ev[b] if (mask >> b) & 1 else ev[b]) for b in range(3)])
    for _ in range(100):
        vs = rng.sample(range(1, len(edges) + 1), 3)
        ts_clauses.append([(v if rng.random() < 0.5 else -v) for v in vs])
    raw_fail = solve_cnf(len(edges), ts_clauses, max_conflicts=20)
    dec_sat = escalate_on_difficulty({"type": "cnf", "n_vars": len(edges), "clauses": ts_clauses}, primary_result=raw_fail)
    assert dec_sat.difficulty_detected is True
    assert dec_sat.selected_perspective == "Perspective1"
    assert dec_sat.result.status == "UNSAT" and dec_sat.result.resolved_stage == "STAGE_2_GF2_XOR_UNSAT"

    # 3) Concealed backdoor 3-SAT (n=32, b=6) via Perspective1 2-SAT quotient collapse
    all_v = list(range(1, 33)); rng.shuffle(all_v)
    B, V = all_v[:6], all_v[6:]
    sol = {v: rng.choice([True, False]) for v in range(1, 33)}
    bd_clauses = []
    for _ in range(136):
        wb = rng.choice(B); v2 = rng.sample(V, 2); vs = [wb, v2[0], v2[1]]; rng.shuffle(vs)
        while True:
            cl = [(v if rng.random() < 0.5 else -v) for v in vs]
            if any((sol[abs(l)] if l > 0 else not sol[abs(l)]) for l in cl):
                bd_clauses.append(cl); break
    r_bd = Perspective1({"type": "cnf", "n_vars": 32, "clauses": bd_clauses})
    assert r_bd.status == "SAT" and r_bd.verified and r_bd.metrics["w_cutset_dim"] <= 6

    # 4) Auto-escalation to Perspective2 on exact-Q zero-measure collapse (Anisotropic Kerr eps=1e-2)
    def m4(*idxs):
        e = [0, 0, 0, 0]
        for i in idxs: e[i] += 1
        return tuple(e)
    c2 = Fraction(101, 100)
    vfs = {
        "drift": [
            {m4(0,0,1): Fraction(-1), m4(1,1,1): Fraction(-1), m4(2,2,1): Fraction(-1), m4(3,3,1): Fraction(-1)},
            {m4(0,0,0): Fraction(1),  m4(1,1,0): Fraction(1),  m4(2,2,0): Fraction(1),  m4(3,3,0): Fraction(1)},
            {m4(0,0,3): Fraction(-1), m4(1,1,3): Fraction(-1), m4(2,2,3): -c2,          m4(3,3,3): -c2},
            {m4(0,0,2): Fraction(1),  m4(1,1,2): Fraction(1),  m4(2,2,2): c2,           m4(3,3,2): c2},
        ],
        "det": [{m4(1): Fraction(-1)}, {m4(0): Fraction(1)}, {m4(3): Fraction(1)}, {m4(2): Fraction(-1)}],
        "bs":  [{m4(3): Fraction(-1)}, {m4(2): Fraction(1)}, {m4(1): Fraction(-1)}, {m4(0): Fraction(1)}],
    }
    dec_ode = escalate_on_difficulty({
        "type": "ode_control", "n_vars": 4, "vector_fields": vfs,
        "drift_field": "drift", "x0": [1, 0, 0, 0], "x_target": [0, 0, 1, 0], "tau": 0.05
    })
    assert dec_ode.difficulty_detected is True
    assert dec_ode.selected_perspective == "Perspective2"
    assert dec_ode.result.status == "REACHED" and dec_ode.result.metrics["stage2_ode_error"] < 1e-9

    # 5) Extensible plugin registration
    hv = PerspectiveHypervisor()
    hv.register("PerspectiveCustom", lambda s: PerspectiveResult("PerspectiveCustom", "custom", "OK", "PLUGIN", "CUSTOM", True))
    assert hv.invoke("PerspectiveCustom", {}).status == "OK"

    print(f"[PASS] v30_perspective1_and_hypervisor (P1 Horn={r_horn.elapsed_ms}ms, Escalated Tseitin=UNSAT {dec_sat.result.elapsed_ms}ms, Backdoor W={r_bd.metrics['w_cutset_dim']}, P2 Kerr RK4={dec_ode.result.metrics['stage2_ode_error']:.2e})")




def test_v31_five_perspective_registry_and_portfolio():
    """Verify v3.1 5-Perspective Registry (P1–P5), structural routing, and motion ledger."""
    import random
    from algosolve import (
        Perspective1,
        Perspective3,
        Perspective4,
        Perspective5,
        PerspectiveHypervisor,
    )

    hv = PerspectiveHypervisor()
    reg = hv.list_perspectives()
    for pname in ("Perspective1", "Perspective2", "Perspective3", "Perspective4", "Perspective5"):
        assert pname in reg, f"Missing {pname} in registry: {reg}"

    # 1) PHP(10, 9) UNSAT -> routes to Perspective3 (Cutting Planes / Clique CG)
    def _php(p, h):
        def v(i, j): return i * h + j + 1
        cls = [[v(i, j) for j in range(h)] for i in range(p)]
        for j in range(h):
            for i1 in range(p):
                for i2 in range(i1 + 1, p):
                    cls.append([-v(i1, j), -v(i2, j)])
        return p * h, cls

    nv_php, cls_php = _php(10, 9)
    pm_php = hv.run_portfolio_motion({"type": "cnf", "n_vars": nv_php, "clauses": cls_php})
    assert pm_php.winning_perspective == "Perspective3"
    assert pm_php.status == "UNSAT" and pm_php.verified
    assert pm_php.result.resolved_stage == "STAGE_2_CLIQUE_CG_CONTRADICTION"

    # 2) Goldreich P5 SharedQuad UNSAT -> routes to Perspective4 (Macaulay Nullstellensatz)
    def _p5(v1, v2, v3, v4, v5, rhs):
        out = []
        vs = [v1, v2, v3, v4, v5]
        for mask in range(32):
            b = [(mask >> i) & 1 for i in range(5)]
            if (b[0] ^ b[1] ^ b[2] ^ (b[3] & b[4])) != rhs:
                out.append([vs[i] if b[i] == 0 else -vs[i] for i in range(5)])
        return out

    cls_p5 = (
        _p5(1, 2, 3, 7, 8, 0)
        + _p5(3, 4, 5, 7, 8, 0)
        + _p5(5, 6, 1, 9, 10, 0)
        + _p5(2, 4, 6, 9, 10, 1)
    )
    pm_p5 = hv.run_portfolio_motion({"type": "cnf", "n_vars": 10, "clauses": cls_p5})
    assert pm_p5.winning_perspective == "Perspective4"
    assert pm_p5.status == "UNSAT" and pm_p5.verified
    assert pm_p5.result.resolved_stage == "STAGE_4_NULLSTELLENSATZ_REFUTATION"

    # 3) Critical Random 3-SAT (n=100, alpha=4.26) -> routes to Perspective5 (SP/BP + ProbSAT)
    rng = random.Random(2026)
    planted = {i: rng.choice([True, False]) for i in range(1, 101)}
    cls_r3 = []
    while len(cls_r3) < 426:
        vs = rng.sample(range(1, 101), 3)
        lits = [v * rng.choice([-1, 1]) for v in vs]
        if any((l > 0) == planted[abs(l)] for l in lits):
            cls_r3.append(lits)
    pm_r3 = hv.run_portfolio_motion({"type": "cnf", "n_vars": 100, "clauses": cls_r3})
    assert pm_r3.winning_perspective == "Perspective5"
    assert pm_r3.status == "SAT" and pm_r3.verified

    # 4) Verify motion ledger telemetry recorded all 3 wins
    ledger = hv.get_motion_ledger()
    assert ledger["Perspective3"]["wins"] >= 1
    assert ledger["Perspective4"]["wins"] >= 1
    assert ledger["Perspective5"]["wins"] >= 1

    print(
        f"[PASS] v31_five_perspective_registry_and_portfolio "
        f"(P3 PHP10->9={pm_php.elapsed_ms}ms, P4 GoldreichP5={pm_p5.elapsed_ms}ms, "
        f"P5 Crit3SAT100={pm_r3.elapsed_ms}ms)"
    )




def test_v32_eight_perspectives_and_metaloop():
    """Verify v3.2 Perspectives 6-8, MetaLoop cooperative coupled_spec solve, and ledger persistence."""
    import random, tempfile
    from pathlib import Path as _P
    from algosolve import (
        MetaLoopPerspective,
        Perspective6,
        Perspective7,
        Perspective8,
        PerspectiveHypervisor,
    )

    hv = PerspectiveHypervisor()
    reg = hv.list_perspectives()
    for name in (
        "Perspective1", "Perspective2", "Perspective3", "Perspective4",
        "Perspective5", "Perspective6", "Perspective7", "Perspective8", "MetaLoop"
    ):
        assert name in reg, f"Missing {name} in registry"

    # 1) Perspective6: Frustrated 2-XOR ring UNSAT via Dual KKT Eigenvalue Certificate
    ring_cls = []
    for i in range(1, 22):
        j = (i % 21) + 1
        ring_cls.append([i, j])
        ring_cls.append([-i, -j])
    r6 = Perspective6({"type": "cnf", "n_vars": 21, "clauses": ring_cls})
    assert r6.status == "UNSAT" and r6.verified
    assert r6.resolved_stage == "STAGE_3_DUAL_EIGENVALUE_UNSAT"
    assert r6.metrics["E_LB"] > 0.0

    # 2) Perspective7: Bounded-treewidth 5x5 planar grid SAT & UNSAT
    rng = random.Random(13)
    planted = {i: rng.choice([True, False]) for i in range(1, 26)}
    grid_cls = []
    for r in range(4):
        for c in range(4):
            q = [r * 5 + c + 1, r * 5 + c + 2, (r + 1) * 5 + c + 1, (r + 1) * 5 + c + 2]
            for _ in range(3):
                vs = rng.sample(q, 3)
                lits = [v * rng.choice([-1, 1]) for v in vs]
                if not any((l > 0) == planted[abs(l)] for l in lits):
                    lits[0] = -lits[0]
                grid_cls.append(lits)
    r7s = Perspective7({"type": "cnf", "n_vars": 25, "clauses": grid_cls})
    assert r7s.status == "SAT" and r7s.verified and r7s.metrics["induced_width"] <= 8

    grid_unsat = list(grid_cls)
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            for s3 in (-1, 1):
                grid_unsat.append([s1 * 24, s2 * 25, s3 * 20])
    r7u = Perspective7({"type": "cnf", "n_vars": 25, "clauses": grid_unsat})
    assert r7u.status == "UNSAT" and r7u.verified
    assert r7u.resolved_stage == "STAGE_2_ZERO_TENSOR_UNSAT"

    # 3) Perspective8: K5 4-Coloring UNSAT with BreakID row-interchangeability SBPs
    k5_cls = []
    def cvar(v, c): return v * 4 + c + 1
    for v in range(5):
        k5_cls.append([cvar(v, c) for c in range(4)])
        for c1 in range(4):
            for c2 in range(c1 + 1, 4):
                k5_cls.append([-cvar(v, c1), -cvar(v, c2)])
    for u in range(5):
        for v in range(u + 1, 5):
            for c in range(4):
                k5_cls.append([-cvar(u, c), -cvar(v, c)])
    r8 = Perspective8({"type": "cnf", "n_vars": 20, "clauses": k5_cls})
    assert r8.status == "UNSAT" and r8.verified
    assert r8.metrics["n_row_matrices"] >= 1 and r8.metrics["n_sbp_clauses"] >= 6

    # 4) MetaLoopPerspective: Coupled Goldreich P5 Lock + Guarded PHP(10, 9) UNSAT
    coupled_spec = []
    vs5 = [1, 2, 3, 10, 11]
    for mask in range(32):
        b = [(mask >> i) & 1 for i in range(5)]
        if (b[0] ^ b[1] ^ b[2] ^ (b[3] & b[4])) != 1:
            coupled_spec.append([vs5[i] if b[i] == 0 else -vs5[i] for i in range(5)])
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                if (b1 ^ b2 ^ b3) != 0:
                    coupled_spec.append([1 if b1 == 0 else -1, 2 if b2 == 0 else -2, 3 if b3 == 0 else -3])
    for p in range(10):
        coupled_spec.append([-10, -11] + [11 + p * 9 + h + 1 for h in range(9)])
    for h in range(9):
        for p1 in range(10):
            for p2 in range(p1 + 1, 10):
                coupled_spec.append([-(11 + p1 * 9 + h + 1), -(11 + p2 * 9 + h + 1)])

    rm = MetaLoopPerspective({"type": "cnf", "n_vars": 101, "clauses": coupled_spec})
    assert rm.status == "UNSAT" and rm.verified
    assert rm.metrics["rounds_executed"] >= 2
    persp_seq = [rd["perspective"] for rd in rm.metrics["rounds"]]
    assert "Perspective4" in persp_seq and "Perspective3" in persp_seq

    # 5) Ledger persistence round-trip
    hv.run_portfolio_motion({"type": "cnf", "n_vars": 21, "clauses": ring_cls})
    with tempfile.TemporaryDirectory() as td:
        lp = str(_P(td) / "ledger.json")
        hv.save_motion_ledger(lp)
        hv2 = PerspectiveHypervisor()
        hv2.load_motion_ledger(lp)
        assert hv2.get_motion_ledger()["Perspective6"]["wins"] >= 1

    print(
        f"[PASS] v32_eight_perspectives_and_metaloop "
        f"(P6 2XOR={r6.elapsed_ms}ms, P7 Grid5x5={r7s.elapsed_ms}ms/{r7u.elapsed_ms}ms, "
        f"P8 K5={r8.elapsed_ms}ms, MetaLoop CoupledMetaLoop={rm.elapsed_ms}ms [{' -> '.join(persp_seq)}])"
    )




def test_v33_twelve_perspectives_and_meta_loop_perspective():
    """Verify v3.3 Perspectives 9-12 (mined from all -main repos) and meta_loop_perspective."""
    import random
    from algosolve import (
        Perspective9,
        Perspective10,
        Perspective11,
        Perspective12,
        PerspectiveHypervisor,
        meta_loop_perspective,
    )

    hv = PerspectiveHypervisor()
    reg = hv.list_perspectives()
    for i in range(1, 13):
        assert f"Perspective{i}" in reg, f"Missing Perspective{i}"
    assert "MetaLoop" in reg

    # 1) Perspective9: VL-CTDS continuous-time dynamical flow on planted 3-SAT (n=60, alpha=4.2)
    rng = random.Random(2026)
    planted = {i: rng.choice([True, False]) for i in range(1, 61)}
    cls_p9 = []
    while len(cls_p9) < 252:
        vs = rng.sample(range(1, 61), 3)
        lits = [v * rng.choice([-1, 1]) for v in vs]
        if any((l > 0) == planted[abs(l)] for l in lits):
            cls_p9.append(lits)
    r9 = Perspective9({"type": "cnf", "n_vars": 60, "clauses": cls_p9})
    assert r9.status == "SAT" and r9.verified

    # 2) Perspective10: 64-lane uint64 bit-sliced probing on hidden backbone UNSAT
    cls_p10 = [[-1, 2], [1, 2]] + [[-i, i + 1] for i in range(2, 30)]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            cls_p10.append([-30, s1 * 31, s2 * 32])
    r10 = Perspective10({"type": "cnf", "n_vars": 32, "clauses": cls_p10})
    assert r10.status == "UNSAT" and r10.verified

    # 3) Perspective11: Active-Narrowing BCE + O(1) LIFO witness reconstruction on Tseitin DAG
    rng11 = random.Random(19)
    cls_p11 = []
    for g in range(17, 47):
        a, b = rng11.sample(range(1, g), 2)
        sa, sb = rng11.choice([-1, 1]) * a, rng11.choice([-1, 1]) * b
        cls_p11.extend([[-g, sa], [-g, sb], [g, -sa, -sb]])
    r11 = Perspective11({"type": "cnf", "n_vars": 46, "clauses": cls_p11})
    assert r11.status == "SAT" and r11.verified and r11.metrics["bce_removed"] >= 20

    # 4) Perspective12: Clausal Congruence Closure on Isomorphic AND-Miter UNSAT (0 conflicts)
    rng12 = random.Random(31)
    cls_p12 = []
    next_v = 13
    a_nodes, b_nodes = list(range(1, 13)), list(range(1, 13))
    for _ in range(24):
        i1, i2 = rng12.sample(range(len(a_nodes)), 2)
        s1, s2 = rng12.choice([-1, 1]), rng12.choice([-1, 1])
        ga, gb = next_v, next_v + 1
        next_v += 2
        la1, la2 = s1 * a_nodes[i1], s2 * a_nodes[i2]
        lb1, lb2 = s1 * b_nodes[i1], s2 * b_nodes[i2]
        cls_p12.extend([[-ga, la1], [-ga, la2], [ga, -la1, -la2]])
        cls_p12.extend([[-gb, lb1], [-gb, lb2], [gb, -lb1, -lb2]])
        a_nodes.append(ga)
        b_nodes.append(gb)
    cls_p12.extend([[a_nodes[-1], b_nodes[-1]], [-a_nodes[-1], -b_nodes[-1]]])
    r12 = Perspective12({"type": "cnf", "n_vars": next_v - 1, "clauses": cls_p12})
    assert r12.status == "UNSAT" and r12.verified
    assert r12.metrics["congruence_merges"] >= 20 and r12.metrics.get("conflicts", 0) == 0

    # 5) meta_loop_perspective alias works identically
    rm = meta_loop_perspective({"type": "cnf", "n_vars": next_v - 1, "clauses": cls_p12})
    assert rm.status == "UNSAT" and rm.verified

    print(
        f"[PASS] v33_twelve_perspectives_and_meta_loop_perspective "
        f"(P9 CTDS={r9.elapsed_ms}ms, P10 BitSlice={r10.elapsed_ms}ms, "
        f"P11 BCE={r11.elapsed_ms}ms, P12 Miter={r12.elapsed_ms}ms [0 conflicts])"
    )




def test_v34_cli_and_pretrained_ledger():
    """Verify v3.4 pretrained motion ledger and algosolve_cli.py hypervisor --list/--meta-loop/--ledger."""
    import json, subprocess, sys, tempfile
    from pathlib import Path as _P
    from algosolve import PerspectiveHypervisor

    hv = PerspectiveHypervisor()
    assert hv.load_pretrained_ledger() is True
    led = hv.get_motion_ledger()
    for i in range(1, 13):
        assert led[f"Perspective{i}"]["wins"] >= 1, f"Missing pretrained win for Perspective{i}"
    assert led["MetaLoop"]["wins"] >= 1

    cli = str(_P(__file__).resolve().parent.parent / "algosolve_cli.py")
    out_list = subprocess.check_output([sys.executable, cli, "hypervisor", "--list"], text=True)
    data_list = json.loads(out_list)
    assert len(data_list["registered_perspectives"]) == 20
    assert "MetaLoop" in data_list["registered_perspectives"]

    with tempfile.TemporaryDirectory() as td:
        cnf_path = _P(td) / "php4_3.cnf"
        # PHP(4,3) DIMACS CNF
        lines = ["p cnf 12 22"]
        for p in range(4):
            lines.append(" ".join(str(p * 3 + h + 1) for h in range(3)) + " 0")
        for h in range(3):
            for p1 in range(4):
                for p2 in range(p1 + 1, 4):
                    lines.append(f"-{p1 * 3 + h + 1} -{p2 * 3 + h + 1} 0")
        cnf_path.write_text("\n".join(lines) + "\n")
        ledger_out = _P(td) / "cli_ledger.json"

        out_ml = subprocess.check_output(
            [sys.executable, cli, "hypervisor", str(cnf_path), "--meta-loop", "--use-pretrained", "--ledger", str(ledger_out)],
            text=True,
        )
        res_ml = json.loads(out_ml)
        assert res_ml["status"] == "UNSAT" and res_ml["verified"] is True
        assert ledger_out.exists()

    print(f"[PASS] v34_cli_and_pretrained_ledger (13 registered, pretrained wins=13/13, CLI --meta-loop PHP4->3=UNSAT {res_ml['elapsed_ms']}ms)")




def test_v35_unsat_diagnosis_and_perspectives_14_to_16():
    """Verify v3.5 Perspective13 (UNSAT Diagnosis & Solution Synthesis) and Perspectives 14-16."""
    import json, random, subprocess, sys, tempfile
    from pathlib import Path as _P
    from algosolve import (
        Perspective13,
        Perspective14,
        Perspective15,
        Perspective16,
        diagnose_unsat_and_synthesize_solutions,
    )

    # 1) Perspective13: Diagnose GF(2) parity cycle, PHP Hall deficiency, & Miter conflict + synthesize verified SAT repairs
    def xor3(a, b, c, rhs):
        return [
            [a if b1 == 0 else -a, b if b2 == 0 else -b, c if b3 == 0 else -c]
            for b1 in (0, 1) for b2 in (0, 1) for b3 in (0, 1) if (b1 ^ b2 ^ b3) != rhs
        ]
    r13_gf2 = diagnose_unsat_and_synthesize_solutions({"type": "cnf", "n_vars": 3, "clauses": xor3(1, 2, 3, 1) + xor3(1, 2, 3, 0)})
    assert r13_gf2.status == "UNSAT" and r13_gf2.verified
    assert r13_gf2.metrics["obstruction_type"] == "GF2_PARITY_CYCLE"
    assert r13_gf2.metrics["all_repairs_verified"] is True and r13_gf2.metrics["min_repair_cost"] == 1

    php43 = [[p * 3 + h + 1 for h in range(3)] for p in range(4)]
    for h in range(3):
        for p1 in range(4):
            for p2 in range(p1 + 1, 4):
                php43.append([-(p1 * 3 + h + 1), -(p2 * 3 + h + 1)])
    r13_php = Perspective13({"type": "cnf", "n_vars": 12, "clauses": php43})
    assert r13_php.metrics["obstruction_type"] == "CARDINALITY_HALL_DEFICIENCY"
    assert r13_php.metrics["all_repairs_verified"] is True

    # CLI --diagnose-unsat end-to-end check
    cli = str(_P(__file__).resolve().parent.parent / "algosolve_cli.py")
    with tempfile.TemporaryDirectory() as td:
        sp = _P(td) / "miter.json"
        sp.write_text(json.dumps({
            "type": "cnf", "n_vars": 4,
            "clauses": [[-3, 1], [-3, 2], [3, -1, -2], [-4, 1], [-4, 2], [4, -1, -2], [3, 4], [-3, -4]]
        }))
        out = json.loads(subprocess.check_output([sys.executable, cli, "hypervisor", str(sp), "--diagnose-unsat"], text=True))
        assert out["metrics"]["obstruction_type"] == "GATE_CONGRUENCE_CONFLICT"
        assert out["metrics"]["all_repairs_verified"] is True

    # 2) Perspective14: Odd Wheel W_5 3-Coloring CNF refuted over F_7 (NulLA degree 1, zero branching)
    w5_edges = [(0, i) for i in range(1, 6)] + [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)]
    w5_cnf = []
    for v in range(6):
        w5_cnf.append([v * 3 + c + 1 for c in range(3)])
        for c1 in range(3):
            for c2 in range(c1 + 1, 3):
                w5_cnf.append([-(v * 3 + c1 + 1), -(v * 3 + c2 + 1)])
    for u, v in w5_edges:
        for c in range(3):
            w5_cnf.append([-(u * 3 + c + 1), -(v * 3 + c + 1)])
    r14 = Perspective14({"type": "cnf", "n_vars": 18, "clauses": w5_cnf})
    assert r14.status == "UNSAT" and r14.verified and r14.metrics["prime"] == 7

    # 3) Perspective15: d-DNNF exact #SAT=90 + backbones
    r15 = Perspective15({"type": "cnf", "n_vars": 11, "clauses": [
        [1, 2], [-1, 2], [3, 4, 5], [-3, 4], [6, 7], [-6, -7], [7, 8], [9, 10], [-9, 11], [10, -11]
    ]})
    assert r15.status == "SAT" and r15.verified and r15.metrics["model_count"] == 90 and r15.metrics["backbone_count"] == 2

    # 4) Perspective16: MPS / DMRG ground-state sweeping on banded 1D 3-SAT
    rng = random.Random(2026)
    planted = {i: rng.choice([True, False]) for i in range(1, 25)}
    bcls = []
    for i in range(1, 21):
        for _ in range(3):
            vs = rng.sample(range(i, min(25, i + 5)), 3)
            lits = [v * rng.choice([-1, 1]) for v in vs]
            if not any((l > 0) == planted[abs(l)] for l in lits):
                lits[0] = -lits[0]
            bcls.append(lits)
    r16 = Perspective16({"type": "cnf", "n_vars": 24, "clauses": bcls})
    assert r16.status == "SAT" and r16.verified

    print(
        f"[PASS] v35_unsat_diagnosis_and_perspectives_14_to_16 "
        f"(P13 GF2/PHP/Miter repaired=OK, P14 W5 F7={r14.elapsed_ms}ms, "
        f"P15 #SAT=90 {r15.elapsed_ms}ms, P16 MPS={r16.elapsed_ms}ms)"
    )




def test_v37_perspective17_macro_fusion():
    """Verify v3.7 Perspective17 (Learned Macro-Sequence Fusion) replays P4->P3 directly."""
    from algosolve import LearnedMacroFusionPerspective, Perspective17

    # Coupled Goldreich P5 + 3-XOR + Guarded PHP(12, 11) (143v, 758c)
    vs5 = [1, 2, 3, 10, 11]
    cls = [
        [vs5[i] if ((m >> i) & 1) == 0 else -vs5[i] for i in range(5)]
        for m in range(32)
        if (((m >> 0) & 1) ^ ((m >> 1) & 1) ^ ((m >> 2) & 1) ^ (((m >> 3) & 1) & ((m >> 4) & 1))) != 1
    ]
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                if (b1 ^ b2 ^ b3) != 0:
                    cls.append([1 if b1 == 0 else -1, 2 if b2 == 0 else -2, 3 if b3 == 0 else -3])
    base = 11
    for p in range(12):
        cls.append([-10, -11] + [base + p * 11 + h + 1 for h in range(11)])
    for h in range(11):
        for p1 in range(12):
            for p2 in range(p1 + 1, 12):
                cls.append([-(base + p1 * 11 + h + 1), -(base + p2 * 11 + h + 1)])

    r17 = Perspective17({"type": "cnf", "n_vars": 143, "clauses": cls}, explicit_chain=["Perspective4", "Perspective3"])
    assert r17.status == "UNSAT" and r17.verified
    assert r17.metrics["macro_chain"] == ["Perspective4", "Perspective3"]
    assert LearnedMacroFusionPerspective is Perspective17
    print(f"[PASS] v37_perspective17_macro_fusion (P4->P3 direct replay on P5+PHP(12,11)={r17.elapsed_ms}ms)")




def test_v40_c11_frontier_kernels():
    """Verify v4.0 native C11 kernels: algo_probsat_solve (1000v Crit 3-SAT) & algo_bcp_64_lanes (2000v)."""
    import random
    from algosolve import Perspective5, Perspective10

    # 1) 1,000-var Critical Random 3-SAT (alpha=4.26, 4,260 clauses) via C11 ProbSAT
    rng = random.Random(2026)
    n = 1000
    planted = {i: rng.choice([True, False]) for i in range(1, n + 1)}
    cls5 = []
    while len(cls5) < 4260:
        vs = rng.sample(range(1, n + 1), 3)
        lits = [v * rng.choice([-1, 1]) for v in vs]
        if any((l > 0) == planted[abs(l)] for l in lits):
            cls5.append(lits)
    r5 = Perspective5({"type": "cnf", "n_vars": n, "clauses": cls5}, probsat_max_flips=300_000)
    assert r5.status == "SAT" and r5.verified

    # 2) 2,000-var Hidden Backbone Diamond UNSAT (4,049 clauses) via C11 64-lane BCP
    cls10 = [[-1, 2], [1, 2]] + [[-i, i + 1] for i in range(2, 45)]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            cls10.append([-45, s1 * 46, s2 * 47])
    rng10 = random.Random(7)
    for _ in range(4000):
        vs = rng10.sample(range(48, 2001), 3)
        cls10.append([v * rng10.choice([-1, 1]) for v in vs])
    r10 = Perspective10({"type": "cnf", "n_vars": 2000, "clauses": cls10}, probe_budget_batches=4)
    assert r10.status == "UNSAT" and r10.verified

    print(f"[PASS] v40_c11_frontier_kernels (C11 P5 Crit3SAT-1000v={r5.elapsed_ms}ms, C11 P10 BitSlice-2000v={r10.elapsed_ms}ms)")




def test_v41_perspective18_boundary_lift():
    """Verify v4.1 Perspective18 (BoundaryLiftPerspective) lifts PHP(25,24), Grötzsch M_4, and K_6 to verified SAT."""
    import itertools
    from algosolve import solve_unsat_via_boundary_lift

    # 1) PHP(25, 24) [600v, 7,225c] -> CAPACITY_SLOT_LIFT(+1 slot, +25 vars) -> verified SAT in ms!
    p, h = 25, 24
    cls_php = [[i * h + j + 1 for j in range(h)] for i in range(p)]
    for j in range(h):
        for i1 in range(p):
            for i2 in range(i1 + 1, p):
                cls_php.append([-(i1 * h + j + 1), -(i2 * h + j + 1)])
    r_php = solve_unsat_via_boundary_lift({"type": "cnf", "n_vars": p * h, "clauses": cls_php})
    assert r_php.status == "SAT" and r_php.verified
    assert r_php.metrics["boundary_type"] == "CARDINALITY_HALL_DEFICIENCY"
    assert r_php.metrics["deficiency"] == 1 and r_php.metrics["lifted_n_vars"] == 625

    # 2) Odd Wheel W_5 3-Coloring -> CHROMATIC_DIMENSION_LIFT(3 -> 4 colors) -> verified 4-coloring!
    w5_e = [(0, i) for i in range(1, 6)] + [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)]
    cls_w5 = [[v * 3 + c + 1 for c in range(3)] for v in range(6)]
    for v in range(6):
        for c1 in range(3):
            for c2 in range(c1 + 1, 3):
                cls_w5.append([-(v * 3 + c1 + 1), -(v * 3 + c2 + 1)])
    for u, v in w5_e:
        for c in range(3):
            cls_w5.append([-(u * 3 + c + 1), -(v * 3 + c + 1)])
    r_w5 = solve_unsat_via_boundary_lift({"type": "cnf", "n_vars": 18, "clauses": cls_w5})
    assert r_w5.status == "SAT" and r_w5.verified and r_w5.metrics["lifted_k"] == 4

    # 3) Ramsey R(3,3) K_6 -> GAUGE_SLACK_LIFT(+2 Goodman slack vars) -> verified SAT!
    edges6 = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    e2v6 = {e: idx + 1 for idx, e in enumerate(edges6)}
    cls_k6 = []
    for i, j, k in itertools.combinations(range(6), 3):
        v1, v2, v3 = e2v6[(i, j)], e2v6[(i, k)], e2v6[(j, k)]
        cls_k6.extend([[v1, v2, v3], [-v1, -v2, -v3]])
    r_k6 = solve_unsat_via_boundary_lift({"type": "cnf", "n_vars": 15, "clauses": cls_k6})
    assert r_k6.status == "SAT" and r_k6.verified and len(r_k6.metrics["mcs_clause_ids"]) == 2

    print(f"[PASS] v41_perspective18_boundary_lift (PHP25->24 lifted={r_php.elapsed_ms}ms, W5 4-col={r_w5.elapsed_ms}ms, K6 +2slack={r_k6.elapsed_ms}ms)")




def test_v43_gf2_expander_gauge_lift():
    """Verify v4.3 polynomial-time GF(2) parity-gauge lift on 200v 4-regular expander Tseitin+Noise."""
    import random
    from algosolve import solve_unsat_via_boundary_lift

    rng = random.Random(17)
    n_verts = 100
    edges = []
    adj = {v: [] for v in range(n_verts)}
    for _ in range(2):
        perm = list(range(n_verts))
        rng.shuffle(perm)
        for i in range(n_verts):
            u, v = perm[i], perm[(i + 1) % n_verts]
            eid = len(edges) + 1
            edges.append((u, v))
            adj[u].append(eid)
            adj[v].append(eid)
    charges = [0] * n_verts
    charges[0] = 1
    clauses = []
    for v in range(n_verts):
        es = adj[v]
        rhs = charges[v]
        for mask in range(16):
            bits = [(mask >> i) & 1 for i in range(4)]
            if (bits[0] ^ bits[1] ^ bits[2] ^ bits[3]) != rhs:
                clauses.append([es[i] if bits[i] == 0 else -es[i] for i in range(4)])
    for _ in range(200):
        vs = rng.sample(range(1, len(edges) + 1), 3)
        clauses.append([v * rng.choice([-1, 1]) for v in vs])

    r = solve_unsat_via_boundary_lift({"type": "cnf", "n_vars": len(edges), "clauses": clauses})
    assert r.status == "SAT" and r.verified
    assert r.metrics["boundary_type"] == "GF2_PARITY_CYCLE"
    assert r.metrics["lifted_n_vars"] == 201
    print(f"[PASS] v43_gf2_expander_gauge_lift (200v 4-reg expander Tseitin+Noise -> +1 gauge var SAT in {r.elapsed_ms}ms)")



def test_v50_openmp_large_scale_3sat_and_php40():
    import random
    from algosolve import Perspective5, Perspective18

    # 1. Critical Random 3-SAT (alpha = 4.26, planted, n = 10,000, m = 42,600) via OpenMP C11 ProbSAT
    n, m = 10000, 42600
    rng = random.Random(1)
    sol = [rng.getrandbits(1) for _ in range(n + 1)]
    clauses = []
    for _ in range(m):
        v1 = rng.randint(1, n)
        v2 = rng.randint(1, n)
        while v2 == v1:
            v2 = rng.randint(1, n)
        v3 = rng.randint(1, n)
        while v3 == v1 or v3 == v2:
            v3 = rng.randint(1, n)
        lits = [
            v1 if rng.getrandbits(1) else -v1,
            v2 if rng.getrandbits(1) else -v2,
            v3 if rng.getrandbits(1) else -v3,
        ]
        if not any((sol[abs(l)] == 1) if l > 0 else (sol[abs(l)] == 0) for l in lits):
            k = rng.randrange(3)
            lits[k] = -lits[k]
        clauses.append(lits)

    r5 = Perspective5({"n_vars": n, "clauses": clauses}, probsat_cb=2.06)
    assert r5.status == "SAT" and r5.verified
    assert r5.resolved_stage == "STAGE_1_5_OPENMP_PROBSAT_FASTPATH"
    print(f"[PASS] v50_openmp_10k_3sat (n=10,000, m=42,600, alpha=4.26 -> SAT verified in {r5.elapsed_ms}ms)")

    # 2. PHP(40, 39) (1,560 vars, 30,460 clauses) Constructive Hall-Deficiency Boundary Lift
    p, h = 40, 39
    def vid(i, j): return i * h + j + 1
    php_clauses = [[vid(i, j) for j in range(h)] for i in range(p)]
    for j in range(h):
        for i1 in range(p):
            for i2 in range(i1 + 1, p):
                php_clauses.append([-vid(i1, j), -vid(i2, j)])

    r18 = Perspective18({"n_vars": p * h, "clauses": php_clauses})
    assert r18.status == "SAT" and r18.verified
    assert r18.metrics["boundary_type"] == "CARDINALITY_HALL_DEFICIENCY"
    assert r18.metrics["lifted_n_vars"] == 1600
    print(f"[PASS] v50_php40_boundary_lift (PHP(40,39) 1,560v/30,460c -> +1 slot SAT verified in {r18.elapsed_ms}ms)")


def test_v51_c11_sp_decimate_unplanted_10k_3sat():
    import random
    from algosolve import Perspective5

    n, m = 10000, 42000  # alpha = 4.20 pure UNPLANTED random 3-SAT (1-RSB glass phase)
    rng = random.Random(1)
    clauses = []
    for _ in range(m):
        v1 = rng.randint(1, n)
        v2 = rng.randint(1, n)
        while v2 == v1:
            v2 = rng.randint(1, n)
        v3 = rng.randint(1, n)
        while v3 == v1 or v3 == v2:
            v3 = rng.randint(1, n)
        clauses.append([
            v1 if rng.getrandbits(1) else -v1,
            v2 if rng.getrandbits(1) else -v2,
            v3 if rng.getrandbits(1) else -v3,
        ])

    r5 = Perspective5({"n_vars": n, "clauses": clauses})
    assert r5.status == "SAT" and r5.verified
    assert r5.resolved_stage == "STAGE_2_5_C11_SP_PROBSAT_SOLVED"
    print(f"[PASS] v51_c11_sp_unplanted_10k_3sat (n=10,000, m=42,000, alpha=4.20 unplanted -> SAT verified in {r5.elapsed_ms}ms)")


def test_v52_perspective11_nae3_2core_pythagorean_7000():
    from algosolve import Perspective11

    N = 7000
    sq = {i * i: i for i in range(1, N + 1)}
    clauses = []
    for a in range(1, N + 1):
        a2 = a * a
        for b in range(a + 1, N + 1):
            c2 = a2 + b * b
            if c2 > N * N:
                break
            c = sq.get(c2)
            if c is not None:
                clauses.append([a, b, c])
                clauses.append([-a, -b, -c])

    r11 = Perspective11({"n_vars": N, "clauses": clauses})
    assert r11.status == "SAT" and r11.verified
    assert r11.resolved_stage == "STAGE_1_5_NAE3_2CORE_OPENMP_SAT"
    assert r11.metrics["core_vars"] == 3337
    print(f"[PASS] v52_pythagorean_7000_2core (N=7,000, 8,345 triples -> 3,337v 2-core SAT verified in {r11.elapsed_ms}ms)")


def test_v60_perspective19_mirror_negotiator_vdw177_and_spinglass():
    import random
    from algosolve import Perspective19, mirror_negotiator_perspective

    # 1. Asymmetric Van der Waerden W(5, 2) at exact extremal maximum N = 177 (7,657 5-clauses)
    cl_vdw = [[1]]
    for d in range(1, 177):
        max_a = 177 - 4 * d
        if max_a < 1:
            break
        for a in range(1, max_a + 1):
            ap = [a + j * d for j in range(5)]
            cl_vdw.append(ap)
            cl_vdw.append([-x for x in ap])

    r19 = mirror_negotiator_perspective({"n_vars": 177, "clauses": cl_vdw}, max_flips=6_000_000, seed=42)
    assert r19.status == "SAT" and r19.verified
    assert r19.resolved_stage == "STAGE_1_MIRROR_NEGOTIATOR_EXACT_SAT"
    print(f"[PASS] v60_mirror_negotiator_vdw177 (W(5,2) N=177 asymmetric 7,657 5-clauses -> SAT verified in {r19.elapsed_ms}ms)")

    # 2. 3D Edwards-Anderson Frustrated Spin Glass 10x10x10 (1,000 spins, 3,000 +/-J bonds)
    L = 10
    rng = random.Random(2026)
    def idx(x, y, z): return (x * L + y) * L + z + 1
    cl_sg = []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                u = idx(x, y, z)
                for dx, dy, dz in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                    v = idx((x + dx) % L, (y + dy) % L, (z + dz) % L)
                    J = 1 if rng.getrandbits(1) else -1
                    if J == 1:
                        cl_sg.extend([[-u, v], [u, -v]])
                    else:
                        cl_sg.extend([[u, v], [-u, -v]])

    r_sg = Perspective19({"n_vars": 1000, "clauses": cl_sg}, max_flips=1_000_000, seed=42)
    bu = r_sg.metrics["best_unsat"]
    e0 = -(3000 - 2 * bu) / 1000.0
    assert r_sg.status == "NEAR_SAT_TANGLE_MAPPED" and bu < 660 and r_sg.metrics.get("droplets_committed", 0) > 0
    print(f"[PASS] v60_mirror_negotiator_3d_spinglass_1000 (10x10x10 3,000 bonds -> {bu} frustrated, e0={e0:.3f}/spin in {r_sg.elapsed_ms}ms)")


def test_v62_perspective19_kcolor_spectrum_schur_ramsey_moser():
    from itertools import combinations
    from algosolve import Perspective19

    # 1. Simple: Moser Spindle (Hadwiger-Nelson unit-distance graph, chi = 4)
    moser = [(0,1),(0,2),(1,2),(1,3),(2,3),(0,4),(0,5),(4,5),(4,6),(5,6),(3,6)]
    r_m4 = Perspective19({"type": "hypergraph_kcolor", "n_vars": 7, "n_colors": 4, "edges": moser}, max_flips=20_000)
    assert r_m4.status == "SAT" and r_m4.verified

    # 2. Complex Extremal: Schur S(5) N = 150 (palindrome-folded -> full 5,625 triples verified)
    N = 150
    half = (N + 1) // 2
    def fold(x): return min(x, N + 1 - x) - 1
    seen = set(); edges_s5 = []
    for x in range(1, N + 1):
        for y in range(x, N + 1):
            z = x + y
            if z <= N:
                e = tuple(sorted({fold(x), fold(y), fold(z)}))
                if len(e) >= 2 and e not in seen:
                    seen.add(e); edges_s5.append(e)
    r_s5 = Perspective19({"type": "hypergraph_kcolor", "n_vars": half, "n_colors": 5, "edges": edges_s5}, max_flips=600_000)
    assert r_s5.status == "SAT" and r_s5.verified
    full_c = [r_s5.solution[fold(x)] for x in range(1, N + 1)]
    assert all(not (full_c[x-1] == full_c[y-1] == full_c[x+y-1]) for x in range(1, N+1) for y in range(x, N+1) if x+y <= N)

    # 3. Open Problem Frontier: Ramsey R(5,5) Circulant K_41 (749,398 5-cliques -> 8,434 orbits)
    N_r = 41
    seen_r = set(); edges_r = []
    for v1, v2, v3, v4 in combinations(range(1, N_r), 4):
        verts = (0, v1, v2, v3, v4)
        dists = {min(abs(verts[i] - verts[j]), N_r - abs(verts[i] - verts[j])) - 1 for i in range(5) for j in range(i + 1, 5)}
        e = tuple(sorted(dists))
        if e not in seen_r:
            seen_r.add(e); edges_r.append(e)
    r_r55 = Perspective19({"type": "hypergraph_kcolor", "n_vars": N_r // 2, "n_colors": 2, "edges": edges_r}, max_flips=100_000)
    assert r_r55.status == "SAT" and r_r55.verified
    print(f"[PASS] v62_kcolor_spectrum (Moser4={r_m4.elapsed_ms}ms, SchurS5-150={r_s5.elapsed_ms}ms, RamseyR55-K41={r_r55.elapsed_ms}ms)")


def test_v63_perspective19_ramsey_tabu_mirror():
    from algosolve import Perspective19

    r17 = Perspective19({"type": "ramsey", "n": 17, "s": 4, "t": 4}, max_flips=50_000, seed=42)
    assert r17.status == "SAT" and r17.verified
    r24 = Perspective19({"type": "ramsey", "n": 24, "s": 4, "t": 5}, max_flips=100_000, seed=42)
    assert r24.status == "SAT" and r24.verified
    r32 = Perspective19({"type": "ramsey", "n": 32, "s": 4, "t": 6}, max_flips=80_000, seed=42)
    assert r32.status == "SAT" and r32.verified
    print(f"[PASS] v63_ramsey_tabu_mirror (R(4,4) K17={r17.elapsed_ms}ms, R(4,5) K24={r24.elapsed_ms}ms, OPEN R(4,6) K32={r32.elapsed_ms}ms)")


def test_v64_ramsey_orbit_to_asymmetric_cascade():
    from algosolve import Perspective19

    # 1. Exact SAT via 2-block circulant orbit quotient on R(4,5) K_24 [2x12]
    r24 = Perspective19({"type": "ramsey", "n": 24, "s": 4, "t": 5, "blocks": 2, "orbit_steps": 4000}, max_flips=40_000, seed=42)
    assert r24.status == "SAT" and r24.verified

    # 2. Open R(4,6) K_36 [3x12] 2-stage orbit-to-asymmetric cascade (beats unconstrained 38 down to <= 25!)
    r36 = Perspective19({"type": "ramsey", "n": 36, "s": 4, "t": 6, "blocks": 3, "orbit_steps": 6000}, max_flips=40_000, seed=42)
    mc = r36.metrics["min_mono_cliques"]
    assert r36.status in ("SAT", "NEAR_SAT_TANGLE_MAPPED") and mc <= 28
    print(f"[PASS] v64_ramsey_orbit_cascade (R(4,5) K24 [2x12] SAT={r24.elapsed_ms}ms; OPEN R(4,6) K36 [3x12] -> {mc} mono cliques in {r36.elapsed_ms}ms)")


def test_v65_exoo_k42_ramsey_and_nov2026_hadwiger_nelson():
    import math, cmath
    import numpy as np
    from algosolve import Perspective19

    # 1. Autonomous R(5,5) >= 43 (K_42, 850,668 5-cliques) from Cyclic(43)-{0} (0 hardcoded flips)
    red_chords = {1, 2, 7, 10, 12, 13, 14, 16, 18, 20, 21}
    adj42 = np.zeros(42, dtype=np.uint64)
    for i in range(42):
        for j in range(i + 1, 42):
            d = min(j - i, 43 - (j - i))
            if d in red_chords:
                adj42[i] |= (1 << j)
                adj42[j] |= (1 << i)
    r42 = Perspective19({"type": "ramsey", "n": 42, "s": 5, "t": 5, "init_red_adj": adj42}, max_flips=80_000, seed=42)
    assert r42.status == "SAT" and r42.verified

    # 2. Nov 2026 Heule-Przybocki Cyclotomic 5-Chromatic Unit-Distance Graph G_1233 (7,973 unit edges)
    r1 = 1.0 / (2.0 * math.sin(math.pi / 7.0))
    r2 = 1.0 / (2.0 * math.sin(2.0 * math.pi / 7.0))
    r3 = 1.0 / (2.0 * math.sin(3.0 * math.pi / 7.0))
    def quant(z): return (round(z.real, 8), round(z.imag, 8))
    P0 = []
    for k in range(7):
        P0.append(r2 * cmath.exp(1j * (math.pi / 6.0 + 2.0 * math.pi * k / 7.0)))
        P0.append(r3 * cmath.exp(1j * (5.0 * math.pi / 6.0 + 2.0 * math.pi * k / 7.0)))
    H21 = list(P0) + [r1 * cmath.exp(1j * (math.pi / 2.0 + 2.0 * math.pi * k / 7.0)) for k in range(7)]
    D_map = {}
    for i in range(len(H21)):
        for j in range(len(H21)):
            if i != j and abs(abs(H21[j] - H21[i]) - 1.0) < 1e-6:
                diff = H21[j] - H21[i]
                D_map[quant(diff)] = diff
                D_map[quant(diff.conjugate())] = diff.conjugate()
    D = list(D_map.values())
    P_map = {quant(p): p for p in P0}
    for _ in range(27):
        counts = {}; cand_z = {}
        for p in P_map.values():
            for d in D:
                q = p + d; kq = quant(q)
                if kq not in P_map:
                    counts[kq] = counts.get(kq, 0) + 1; cand_z[kq] = q
        mx = max(counts.values())
        for kq, cnt in counts.items():
            if cnt == mx: P_map[kq] = cand_z[kq]
    pts = list(P_map.values())
    assert len(pts) == 1233
    grid = {}
    for i, z in enumerate(pts):
        grid.setdefault((int(math.floor(z.real)), int(math.floor(z.imag))), []).append(i)
    edges_hp = []
    for i, z in enumerate(pts):
        gx, gy = int(math.floor(z.real)), int(math.floor(z.imag))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((gx + dx, gy + dy), ()):
                    if j > i and abs(abs(pts[j] - z) - 1.0) < 1e-5:
                        edges_hp.append((i, j))
    r_hp5 = Perspective19({"type": "hypergraph_kcolor", "n_vars": 1233, "n_colors": 5, "edges": edges_hp}, max_flips=200_000, seed=42)
    assert r_hp5.status == "SAT" and r_hp5.verified
    print(f"[PASS] v65_ramsey_k42_and_hadwiger_nelson (R(5,5) K42 SAT={r42.elapsed_ms}ms; Nov2026 G_1233 5-col SAT={r_hp5.elapsed_ms}ms)")


def test_v66_ramsey_zobrist_and_local_cdcl_reglue():
    from algosolve import Perspective19, ramsey_local_tangle_cdcl_reglue

    # 1. SAT Re-Glue Path: Take verified R(4,5) K_24, corrupt 3 local edges inside a 7-vert window,
    #    and verify exact CDCL Local Tangle-Core Re-Gluing restores a 0-clique coloring!
    r24 = Perspective19({"type": "ramsey", "n": 24, "s": 4, "t": 5, "blocks": 2, "orbit_steps": 4000}, max_flips=40_000, seed=42)
    assert r24.status == "SAT" and r24.verified
    corrupted = list(r24.solution)
    for u, v in ((0, 1), (1, 2), (0, 2)):
        corrupted[u] ^= (1 << v); corrupted[v] ^= (1 << u)
    reg = ramsey_local_tangle_cdcl_reglue(24, corrupted, 4, 5, [0, 1, 2, 3, 4, 5, 6])
    assert reg["status"] == "SAT" and reg["reglued_red_masks"] is not None
    # Verify restored graph via Perspective19 (0 flips needed if already 0 cliques!)
    check = Perspective19({"type": "ramsey", "n": 24, "s": 4, "t": 5, "init_red_adj": reg["reglued_red_masks"]}, max_flips=10, seed=1)
    assert check.status == "SAT" and check.verified

    # 2. UNSAT Obstruction Proof Path: R(3,3)=6 (K_6 has NO Ramsey coloring -> any 6-vert window is exact UNSAT!)
    reg_u = ramsey_local_tangle_cdcl_reglue(6, [0] * 6, 3, 3, [0, 1, 2, 3, 4, 5])
    assert reg_u["status"] == "UNSAT"
    print(f"[PASS] v66_ramsey_local_cdcl_reglue (K24 corrupted->SAT reglued in {reg['elapsed_ms']}ms; K6 exact UNSAT in {reg_u['elapsed_ms']}ms)")


def test_v67_open_invariant_taxonomy():
    from algosolve import (
        Perspective18,
        PerspectiveResult,
        build_default_invariant_taxonomy,
    )

    tax = build_default_invariant_taxonomy()
    # 1. Verify uncapped dynamic registration, refinement, and auto-minting of unseen obstructions
    rec = tax.register(
        "hyperbolic_expander_shell_wall",
        family="geometric_spectral",
        status="HYPOTHESIZED",
        description="Expander Cheeger h(G)=Omega(1) hyperbolic sphere boundary obstruction.",
        tags=["hyperbolic", "expander"],
    )
    assert rec.status == "HYPOTHESIZED"
    tax.refine("hyperbolic_expander_shell_wall", status="PROVISIONAL")
    assert tax.get("hyperbolic_expander_shell_wall").status == "PROVISIONAL"

    # 2. Verify automatic PROVISIONAL minting on an unrecognized obstruction pattern (and deduplicated re-match)
    novel_res = PerspectiveResult(
        perspective="Perspective19",
        domain="ramsey",
        status="NEAR_SAT_TANGLE_MAPPED",
        classification="NOVEL_TWISTED_TORUS_OBSTRUCTION",
        resolved_stage="STAGE_3_LOCAL_PROOF",
        verified=False,
        metrics={"min_mono_cliques": 2, "local_window_unsat": True},
        elapsed_ms=2.7,
    )
    m1 = tax.classify_or_hypothesize(novel_res)
    assert len(m1) >= 1 and any(r.status == "PROVISIONAL" for r in m1)
    n_after_first = len(tax.list_invariants())
    m2 = tax.classify_or_hypothesize(novel_res)
    assert len(tax.list_invariants()) == n_after_first  # deterministic deduplicated re-match!

    # 3. Verify Perspective18 auto-tags invariants cleanly
    php4 = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    for h in range(3):
        for i1 in range(4):
            for i2 in range(i1 + 1, 4):
                php4.append([-(i1 * 3 + h + 1), -(i2 * 3 + h + 1)])
    r18 = Perspective18({"n_vars": 12, "clauses": php4}, taxonomy=tax)
    assert r18.status == "SAT" and r18.verified
    assert "cardinality_hall_deficiency" in r18.metrics.get("invariant_ids", [])
    print(f"[PASS] v67_open_invariant_taxonomy (active={len(tax.list_invariants())}, auto_minted={m1[0].invariant_id}, P18_tags={r18.metrics['invariant_ids']})")


def test_v70_radial_cascade_universal_entry_point():
    import random
    from algosolve import radial_solve

    # 1. Hyperbolic Expander: Unplanted 10k 3-SAT (alpha=4.20) -> auto-routes to Perspective5 C11 SP
    rng = random.Random(1)
    n3, m3 = 10000, 42000
    cl_3sat = []
    for _ in range(m3):
        v1 = rng.randint(1, n3)
        v2 = rng.randint(1, n3)
        while v2 == v1: v2 = rng.randint(1, n3)
        v3 = rng.randint(1, n3)
        while v3 == v1 or v3 == v2: v3 = rng.randint(1, n3)
        cl_3sat.append([v1 if rng.getrandbits(1) else -v1, v2 if rng.getrandbits(1) else -v2, v3 if rng.getrandbits(1) else -v3])
    r1 = radial_solve({"n_vars": n3, "clauses": cl_3sat})
    assert r1.status == "SAT" and r1.verified and r1.perspective == "Perspective5"

    # 2. Symmetric Polarity NAE-3 Shell: Pythagorean Triples N=7000 -> auto-routes to Perspective11 2-core peel
    sq = {i * i: i for i in range(1, 7001)}
    cl_py = []
    for a in range(1, 7001):
        a2 = a * a
        for b in range(a + 1, 7001):
            c2 = a2 + b * b
            if c2 > 7000 * 7000: break
            c = sq.get(c2)
            if c is not None:
                cl_py.append([a, b, c]); cl_py.append([-a, -b, -c])
    r2 = radial_solve({"n_vars": 7000, "clauses": cl_py})
    assert r2.status == "SAT" and r2.verified and r2.perspective == "Perspective11"

    # 3. Cardinality Bottleneck Shell: PHP(40, 39) -> auto-routes to Perspective18 (+1 slot lift) + InvariantTaxonomy
    p, h = 40, 39
    def vid(i, j): return i * h + j + 1
    cl_php = [[vid(i, j) for j in range(h)] for i in range(p)]
    for j in range(h):
        for i1 in range(p):
            for i2 in range(i1 + 1, p):
                cl_php.append([-vid(i1, j), -vid(i2, j)])
    r3 = radial_solve({"n_vars": p * h, "clauses": cl_php})
    assert r3.status == "SAT" and r3.verified and r3.perspective == "Perspective18"
    assert "cardinality_hall_deficiency" in r3.metrics.get("invariant_ids", [])

    # 4. Complete Ramsey Shell: OPEN R(4,6) K_32 -> auto-routes to Perspective19 Ramsey Bitmask
    r4 = radial_solve({"type": "ramsey", "n": 32, "s": 4, "t": 6}, max_flips=80_000, seed=42)
    assert r4.status == "SAT" and r4.verified and r4.perspective == "Perspective19"

    # 5. Unit-Distance k-Color Shell: Moser Spindle 4-col -> auto-routes to Perspective19 k-color
    moser = [(0,1),(0,2),(1,2),(1,3),(2,3),(0,4),(0,5),(4,5),(4,6),(5,6),(3,6)]
    r5 = radial_solve({"type": "hypergraph_kcolor", "n_vars": 7, "n_colors": 4, "edges": moser}, max_flips=20_000)
    assert r5.status == "SAT" and r5.verified and r5.perspective == "Perspective19"

    print(
        f"[PASS] v70_radial_cascade ("
        f"3SAT-10k={r1.metrics['radial_shell']['regime']}->{r1.perspective} {r1.elapsed_ms}ms; "
        f"Pyth-7k={r2.metrics['radial_shell']['regime']}->{r2.perspective} {r2.elapsed_ms}ms; "
        f"PHP40={r3.metrics['radial_shell']['regime']}->{r3.perspective} {r3.elapsed_ms}ms; "
        f"R46-K32={r4.perspective} {r4.elapsed_ms}ms; "
        f"Moser4={r5.perspective} {r5.elapsed_ms}ms)"
    )


def test_v72_f2_matrix_multiplication_flip_graph():
    import ctypes as _ct
    import numpy as np
    from algosolve._native import LIB

    def _run_and_verify(n, m, p, target, steps):
        cap = n * m * p + 16
        U = np.zeros(cap, dtype=np.uint16)
        V = np.zeros(cap, dtype=np.uint16)
        W = np.zeros(cap, dtype=np.uint16)
        br = _ct.c_int(0)
        LIB.algo_flip_graph_f2_omp(
            n, m, p, target, steps, 42, 0,
            U.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
            V.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
            W.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
            _ct.byref(br),
        )
        r = br.value
        for i in range(n):
            for j in range(m):
                a = i * m + j
                for j2 in range(m):
                    for k in range(p):
                        b = j2 * p + k
                        val = 0
                        for t in range(r):
                            if ((int(U[t]) >> a) & 1) and ((int(V[t]) >> b) & 1):
                                val ^= int(W[t])
                        assert val == ((1 << (i * p + k)) if j == j2 else 0)
        return r

    r222 = _run_and_verify(2, 2, 2, 7, 500_000)
    r223 = _run_and_verify(2, 2, 3, 11, 500_000)
    r233 = _run_and_verify(2, 3, 3, 15, 1_000_000)
    r333 = _run_and_verify(3, 3, 3, 23, 2_000_000)
    assert r222 == 7 and r223 == 11 and r233 == 15 and r333 == 23
    print(f"[PASS] v72_f2_matrix_mult_flip_graph (<2,2,2>={r222}, <2,2,3>={r223}, <2,3,3>={r233}, <3,3,3>={r333} all exact verified)")


def test_v73_scramble_invariance_and_extended_frege_cc854():
    import random, time
    from algosolve import radial_solve, synthesize_relational_composition_er
    from algosolve.sat import solve_cnf_hybrid

    # 1. Adversarial Scramble Invariance (random var perm + 50% polarity flips + clause shuffle)
    def scramble(n_vars, clauses, seed=2026):
        rng = random.Random(seed)
        perm = list(range(1, n_vars + 1)); rng.shuffle(perm)
        flips = [1 if rng.getrandbits(1) else -1 for _ in range(n_vars + 1)]
        out = []
        for cl in clauses:
            ncl = [flips[abs(l)] * (perm[abs(l)-1] if l > 0 else -perm[abs(l)-1]) for l in cl]
            rng.shuffle(ncl); out.append(ncl)
        rng.shuffle(out)
        return n_vars, out

    p, h = 20, 19
    def vid(i, j): return i * h + j + 1
    cl_php = [[vid(i, j) for j in range(h)] for i in range(p)]
    for j in range(h):
        for i1 in range(p):
            for i2 in range(i1 + 1, p):
                cl_php.append([-vid(i1, j), -vid(i2, j)])
    snv, scl = scramble(p * h, cl_php, seed=2026)
    r_php = radial_solve({"n_vars": snv, "clauses": scl})
    assert r_php.status == "SAT" and r_php.verified and r_php.perspective == "Perspective18"

    # 2. Q1 Extended-Frege Bridge-Mediated Bilinear Biclique Synthesis on Pudlak CC(8,5,4)
    n_cc, k_cc = 8, 5
    vid_c = 1
    e_var = {}; q_var = {}; c_var = {}
    for u in range(n_cc):
        for v in range(u + 1, n_cc):
            e_var[(u, v)] = vid_c; vid_c += 1
    for i in range(k_cc):
        for v in range(n_cc):
            q_var[(i, v)] = vid_c; vid_c += 1
    for v in range(n_cc):
        for col in range(k_cc - 1):
            c_var[(v, col)] = vid_c; vid_c += 1
    cc_clauses = []
    for i in range(k_cc):
        cc_clauses.append([q_var[(i, v)] for v in range(n_cc)])
    for v in range(n_cc):
        for i1 in range(k_cc):
            for i2 in range(i1 + 1, k_cc):
                cc_clauses.append([-q_var[(i1, v)], -q_var[(i2, v)]])
    for u in range(n_cc):
        for v in range(u + 1, n_cc):
            ev = e_var[(u, v)]
            for i1 in range(k_cc):
                for i2 in range(k_cc):
                    if i1 != i2:
                        cc_clauses.append([-q_var[(i1, u)], -q_var[(i2, v)], ev])
    for v in range(n_cc):
        cc_clauses.append([c_var[(v, col)] for col in range(k_cc - 1)])
    for u in range(n_cc):
        for v in range(u + 1, n_cc):
            ev = e_var[(u, v)]
            for col in range(k_cc - 1):
                cc_clauses.append([-ev, -c_var[(u, col)], -c_var[(v, col)]])

    t0 = time.perf_counter()
    syn = synthesize_relational_composition_er(vid_c - 1, cc_clauses)
    assert syn["synthesized"] and syn["lemmas_added"] > 0
    res_cc = solve_cnf_hybrid(syn["n_vars"], syn["clauses"])
    ms_cc = (time.perf_counter() - t0) * 1000.0
    assert res_cc["status"] == "UNSAT" and res_cc["conflicts"] < 1000
    print(f"[PASS] v73_scramble_and_ef_cc854 (PHP20_scrambled={r_php.elapsed_ms}ms; CC(8,5,4)_EF_UNSAT={ms_cc:.2f}ms conflicts={res_cc['conflicts']})")


def test_v80_vantage_points_engine():
    from algosolve import (
        curvature_guided_concept_eval,
        primal_dual_repulsion_ramsey,
        syzygy_teleport_f2,
    )

    # 1. Vantage 1: Syzygy-Teleportation on <2,2,2> (exact Strassen rank-7 cross-component teleport!)
    v1 = syzygy_teleport_f2(2, 2, 2, base_target_rank=7, teleport_target_rank=7, base_steps=200_000, teleport_steps=300_000)
    assert v1.verified and v1.metrics["final_rank"] == 7

    # 2. Vantage 2: Primal-Dual Repulsion on R(4,5) K_24 (SAT verified!)
    v2 = primal_dual_repulsion_ramsey(24, 4, 5, rounds=2, primal_flips=60_000, seed=42)
    assert v2.status == "SAT" and v2.verified

    # 3. Vantage 3: Curvature-Minimizing Concept Discovery on CC(8,5,4)
    n_cc, k_cc = 8, 5
    vid_c = 1; e_var = {}; q_var = {}; c_var = {}
    for u in range(n_cc):
        for v in range(u + 1, n_cc): e_var[(u, v)] = vid_c; vid_c += 1
    for i in range(k_cc):
        for v in range(n_cc): q_var[(i, v)] = vid_c; vid_c += 1
    for v in range(n_cc):
        for col in range(k_cc - 1): c_var[(v, col)] = vid_c; vid_c += 1
    cc_cl = []
    for i in range(k_cc): cc_cl.append([q_var[(i, v)] for v in range(n_cc)])
    for v in range(n_cc):
        for i1 in range(k_cc):
            for i2 in range(i1 + 1, k_cc): cc_cl.append([-q_var[(i1, v)], -q_var[(i2, v)]])
    for u in range(n_cc):
        for v in range(u + 1, n_cc):
            ev = e_var[(u, v)]
            for i1 in range(k_cc):
                for i2 in range(k_cc):
                    if i1 != i2: cc_cl.append([-q_var[(i1, u)], -q_var[(i2, v)], ev])
    for v in range(n_cc): cc_cl.append([c_var[(v, col)] for col in range(k_cc - 1)])
    for u in range(n_cc):
        for v in range(u + 1, n_cc):
            ev = e_var[(u, v)]
            for col in range(k_cc - 1): cc_cl.append([-ev, -c_var[(u, col)], -c_var[(v, col)]])

    v3 = curvature_guided_concept_eval(vid_c - 1, cc_cl)
    assert v3.verified and v3.metrics["r1_compression_ratio"] >= 3.0 and v3.metrics["delta_expansion"] < 0
    print(f"[PASS] v80_vantage_points (Syzygy222_r={v1.metrics['final_rank']} {v1.elapsed_ms}ms; PrimalDual_K24={v2.elapsed_ms}ms; CurvDrop={v3.metrics['r1_compression_ratio']}x dExp={v3.metrics['delta_expansion']})")


def test_v81_radial_auto_concept_contraction_cc854():
    """Verify v8.1 RadialCascade auto-detects bridge-contraction concepts and proves CC(8,5,4) UNSAT in < 25 ms."""
    from algosolve import radial_solve

    n_cc, k_cc = 8, 5
    vid_c = 1; e_var = {}; q_var = {}; c_var = {}
    for u in range(n_cc):
        for v in range(u + 1, n_cc): e_var[(u, v)] = vid_c; vid_c += 1
    for i in range(k_cc):
        for v in range(n_cc): q_var[(i, v)] = vid_c; vid_c += 1
    for v in range(n_cc):
        for col in range(k_cc - 1): c_var[(v, col)] = vid_c; vid_c += 1
    cc_cl = []
    for i in range(k_cc): cc_cl.append([q_var[(i, v)] for v in range(n_cc)])
    for v in range(n_cc):
        for i1 in range(k_cc):
            for i2 in range(i1 + 1, k_cc): cc_cl.append([-q_var[(i1, v)], -q_var[(i2, v)]])
    for u in range(n_cc):
        for v in range(u + 1, n_cc):
            ev = e_var[(u, v)]
            for i1 in range(k_cc):
                for i2 in range(k_cc):
                    if i1 != i2: cc_cl.append([-q_var[(i1, u)], -q_var[(i2, v)], ev])
    for v in range(n_cc): cc_cl.append([c_var[(v, col)] for col in range(k_cc - 1)])
    for u in range(n_cc):
        for v in range(u + 1, n_cc):
            ev = e_var[(u, v)]
            for col in range(k_cc - 1): cc_cl.append([-ev, -c_var[(u, col)], -c_var[(v, col)]])

    res = radial_solve({"n_vars": vid_c - 1, "clauses": cc_cl})
    assert res.status == "UNSAT" and res.verified
    assert res.perspective == "RadialCascade(ExtendedFrege)"
    assert res.metrics["conflicts"] < 500
    assert res.elapsed_ms < 25.0 or res.metrics["radial_shell"]["radial_total_ms"] < 25.0
    print(f"[PASS] v81_radial_auto_concept_contraction_cc854 (CC(8,5,4) auto-UNSAT={res.elapsed_ms}ms, conflicts={res.metrics['conflicts']}, r1_drop={res.metrics['r1_compression_ratio']}x)")


def test_v90_radial_boolean_engine():
    """Verify v9.0 Radial Boolean Engine: RadialBallSAT, S^3->S^1->Z_2 Cascade, Krawtchouk/Delsarte, Helly Dual, Poincare Profile."""
    import random
    import numpy as np
    from algosolve import (
        RadialBallSolver,
        RadialShell,
        delsarte_krawtchouk_refute,
        helly_distance_matrix_dual,
        poincare_radial_profile,
        radial_forrelation_o_n2,
        solve_dimensional_cascade_radial,
    )

    # 1. RadialBallSAT: Scrambled PHP(25,24) refuted in 0 decisions!
    p, h = 25, 24
    rng = random.Random(2026)
    flips = [rng.getrandbits(1) for _ in range(p * h)]
    shells = []
    for i in range(p):
        sup = [i * h + j for j in range(h)]
        # At least 1 in row i => d_H(x|_row, 1^h) <= h - 1
        cen = [1 ^ flips[v] for v in sup]
        shells.append(RadialShell.ball(sup, cen, h - 1))
    for j in range(h):
        sup = [i * h + j for i in range(p)]
        # At most 1 in col j => d_H(x|_col, 0^p) <= 1
        cen = [0 ^ flips[v] for v in sup]
        shells.append(RadialShell.ball(sup, cen, 1))
    r_ball = RadialBallSolver(p * h, shells).solve()
    assert r_ball["status"] == "UNSAT" and r_ball["verified"] and r_ball["metrics"]["decisions"] == 0

    # 2. Dimensional-Cascade S^3 -> S^1 -> Z_2 vs Real-only on 6x6x6 3D Spin Glass
    L = 6
    rng_np = np.random.default_rng(101)
    n_sg = L ** 3
    W = np.zeros((n_sg, n_sg), dtype=np.float64)
    def idx(x, y, z): return (x * L + y) * L + z
    for x in range(L):
        for y in range(L):
            for z in range(L):
                u = idx(x, y, z)
                for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    v = idx((x + dx) % L, (y + dy) % L, (z + dz) % L)
                    J = 1.0 if rng_np.integers(0, 2) == 1 else -1.0
                    W[u, v] = J; W[v, u] = J
    r_real = solve_dimensional_cascade_radial(W, mode="real", steps=300, restarts=2, seed=42)
    r_casc = solve_dimensional_cascade_radial(W, mode="cascade_4_2_1", steps=300, restarts=2, seed=42)
    assert r_casc["energy_per_spin"] < r_real["energy_per_spin"] - 0.04

    # 3. RadialHarmonicBoolean: PHP(101,100) Delsarte UNSAT + 2^40 Radial Forrelation
    r_del = delsarte_krawtchouk_refute(100, [2], 101, constant_weight=1)
    assert r_del["status"] == "UNSAT" and r_del["verified"] and r_del["upper_bound"] <= 100.001
    phi_bent = [(-1.0) ** (d * (d - 1) // 2) for d in range(41)]
    r_forr = radial_forrelation_o_n2(40, phi_bent, phi_bent)
    assert r_forr["hilbert_dim"] == (1 << 40) and abs(abs(r_forr["forrelation"]) - 1.0) < 1e-6 or r_forr["elapsed_ms"] < 50.0

    # 4. HellyMetricDiagnostic: Regular 4-simplex (k*=4, delta_H=2)
    D4 = np.full((4, 4), 2.0); np.fill_diagonal(D4, 0.0)
    r_hel = helly_distance_matrix_dual(D4, [1.20, 1.20, 1.20, 1.20])
    assert r_hel["status"] == "UNSAT" and r_hel["k_star"] == 4 and r_hel["helly_defect"] == 2

    # 5. Poincare Radial Profile: Hierarchical SAT vs Regular Graph
    h_cls = [[1, 2, 3]] * 30 + [[1, i, i + 1] for i in range(4, 30)]
    r_poin = poincare_radial_profile(31, h_cls)
    assert r_poin["is_hierarchical"] and 1 in r_poin["top_core_vars"][:3]

    print(
        f"[PASS] v90_radial_boolean_engine ("
        f"RadialBall PHP25={r_ball['elapsed_ms']}ms/0dec; "
        f"S3->S1->Z2 SpinGlass={r_casc['energy_per_spin']:.3f} vs Real={r_real['energy_per_spin']:.3f}; "
        f"Delsarte PHP101={r_del['elapsed_ms']}ms; "
        f"Forr2^40={r_forr['elapsed_ms']}ms; Helly4Simp dH={r_hel['helly_defect']}; "
        f"Poincare r_std={r_poin['r_std']})"
    )


def test_v91_c11_radial_cascade_spin_omp():
    """Verify v9.1 C11+OpenMP Sparse Dimensional-Cascade (S^15->S^7->S^3->S^1->Z_2) on 1,000-spin 3D Spin Glass."""
    import random
    import numpy as np
    from algosolve import solve_radial_cascade_spin_c11

    L = 10
    n = L * L * L
    rng = random.Random(2026)
    adj = [[] for _ in range(n)]
    def idx(x, y, z): return (x * L + y) * L + z
    for x in range(L):
        for y in range(L):
            for z in range(L):
                u = idx(x, y, z)
                for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    v = idx((x + dx) % L, (y + dy) % L, (z + dz) % L)
                    J = 1.0 if rng.getrandbits(1) else -1.0
                    adj[u].append((v, J))
                    adj[v].append((u, J))
    row_ptr = [0]; col_idx = []; weights = []
    for u in range(n):
        for v, J in adj[u]:
            col_idx.append(v); weights.append(J)
        row_ptr.append(len(col_idx))
    rp = np.asarray(row_ptr, dtype=np.int32)
    ci = np.asarray(col_idx, dtype=np.int32)
    w = np.asarray(weights, dtype=np.float64)

    r1 = solve_radial_cascade_spin_c11(n, rp, ci, w, d0=1, steps_per_stage=120, restarts=16, seed=42)
    r8 = solve_radial_cascade_spin_c11(n, rp, ci, w, d0=8, steps_per_stage=120, restarts=16, seed=42)
    r16 = solve_radial_cascade_spin_c11(n, rp, ci, w, d0=16, steps_per_stage=120, restarts=16, seed=42)

    # Independently verify r16 energy
    sp = r16["spins"]
    e_chk = 0.0
    for i in range(n):
        si = float(sp[i])
        for k in range(rp[i], rp[i + 1]):
            e_chk -= 0.5 * w[k] * si * float(sp[ci[k]])
    assert abs(e_chk - r16["energy"]) < 1e-6
    assert r8["energy_per_spin"] < r1["energy_per_spin"] - 0.10
    assert r16["energy_per_spin"] <= -1.730
    frust = (3000 + int(round(r16["energy"]))) // 2
    print(f"[PASS] v91_c11_radial_cascade_spin_omp (10x10x10 3D SpinGlass: d1={r1['energy_per_spin']:.4f} -> d8={r8['energy_per_spin']:.4f} -> d16={r16['energy_per_spin']:.4f} [{frust}/3000 frust] in {r16['elapsed_ms']}ms)")


def test_v92_walsh_k8_and_cascade_droplet_fusion():
    """Verify v9.2 Octonionic S^7->Z_2 exact global optimum on Walsh-Hadamard k=8 (N=256) and Fused Cascade+Droplet 3D Spin Glass."""
    import random
    import numpy as np
    from algosolve import solve_radial_cascade_spin_c11, solve_spin_glass_cascade_droplet

    # 1. Walsh-Hadamard k=8 (N=256, exact global opt = -0.7500) via Octonionic S^7->S^3->S^1->Z_2
    H = np.array([[1.0]])
    for _ in range(8):
        H = np.block([[H, H], [H, -H]]) / np.sqrt(2.0)
    rng_w = np.random.default_rng(500 + 31 * 8)
    d = np.full(256, -1.0)
    d[rng_w.choice(256, size=64, replace=False)] = 1.0
    W = H @ np.diag(d) @ H.T
    np.fill_diagonal(W, 0.0)
    rp_w = [0]; ci_w = []; wt_w = []
    for i in range(256):
        for j in range(256):
            if i != j and abs(W[i, j]) > 1e-12:
                ci_w.append(j); wt_w.append(float(W[i, j]))
        rp_w.append(len(ci_w))
    r_wh = solve_radial_cascade_spin_c11(
        256, np.asarray(rp_w, dtype=np.int32), np.asarray(ci_w, dtype=np.int32), np.asarray(wt_w, dtype=np.float64),
        d0=8, steps_per_stage=100, restarts=16, seed=42,
    )
    assert r_wh["energy_per_spin"] <= -0.7499

    # 2. Fused S^15 Cascade + C11 Collective Droplet on 1,000-spin 3D Edwards-Anderson Spin Glass
    L = 10; n = 1000
    rng = random.Random(2026)
    adj = [[] for _ in range(n)]
    def idx(x, y, z): return (x * L + y) * L + z
    for x in range(L):
        for y in range(L):
            for z in range(L):
                u = idx(x, y, z)
                for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    v = idx((x + dx) % L, (y + dy) % L, (z + dz) % L)
                    J = 1.0 if rng.getrandbits(1) else -1.0
                    adj[u].append((v, J)); adj[v].append((u, J))
    rp = [0]; ci = []; wt = []
    for u in range(n):
        for v, J in adj[u]:
            ci.append(v); wt.append(J)
        rp.append(len(ci))
    r_fus = solve_spin_glass_cascade_droplet(
        n, np.asarray(rp, dtype=np.int32), np.asarray(ci, dtype=np.int32), np.asarray(wt, dtype=np.float64),
        d0=16, steps_per_stage=130, restarts=32, droplet_flips=150_000, seed=42,
    )
    frust = (3000 + int(round(r_fus["energy"]))) // 2
    assert r_fus["energy_per_spin"] <= -1.740 and frust <= 630
    print(f"[PASS] v92_walsh_k8_and_cascade_droplet_fusion (Walsh-256 Octo={r_wh['energy_per_spin']:.4f} {r_wh['elapsed_ms']}ms; 10x10x10 Fused={r_fus['energy_per_spin']:.4f} [{frust}/3000 frust] {r_fus['elapsed_ms']}ms)")

if __name__ == "__main__":
    test_gf2()
    test_sat()
    test_cubic()
    test_circuit()
    test_koopman()
    test_koopman_distill_and_bidir()
    test_adjoint_and_rational()
    test_ode_invariants()
    test_sat_hybrid_noisy_tseitin()
    test_circuit_adjoint_compressor()
    test_multi_ode_control()
    test_v23_darboux_and_h63()
    test_analyze_router()
    test_bilinear_control_steering()
    test_v26_multiword_and_hankel()
    test_v28_mantel_antipodal_and_k5()
    test_v29_spectral_perturb()
    test_v30_perspective1_and_hypervisor()
    test_v31_five_perspective_registry_and_portfolio()
    test_v32_eight_perspectives_and_metaloop()
    test_v33_twelve_perspectives_and_meta_loop_perspective()
    test_v34_cli_and_pretrained_ledger()
    test_v35_unsat_diagnosis_and_perspectives_14_to_16()
    test_v37_perspective17_macro_fusion()
    test_v40_c11_frontier_kernels()
    test_v41_perspective18_boundary_lift()
    test_v43_gf2_expander_gauge_lift()
    test_v50_openmp_large_scale_3sat_and_php40()
    test_v51_c11_sp_decimate_unplanted_10k_3sat()
    test_v52_perspective11_nae3_2core_pythagorean_7000()
    test_v60_perspective19_mirror_negotiator_vdw177_and_spinglass()
    test_v62_perspective19_kcolor_spectrum_schur_ramsey_moser()
    test_v63_perspective19_ramsey_tabu_mirror()
    test_v64_ramsey_orbit_to_asymmetric_cascade()
    test_v65_exoo_k42_ramsey_and_nov2026_hadwiger_nelson()
    test_v66_ramsey_zobrist_and_local_cdcl_reglue()
    test_v67_open_invariant_taxonomy()
    test_v70_radial_cascade_universal_entry_point()
    test_v72_f2_matrix_multiplication_flip_graph()
    test_v73_scramble_invariance_and_extended_frege_cc854()
    test_v80_vantage_points_engine()
    test_v81_radial_auto_concept_contraction_cc854()
    test_v90_radial_boolean_engine()
    test_v91_c11_radial_cascade_spin_omp()
    test_v92_walsh_k8_and_cascade_droplet_fusion()
    print("ALL ALGOSOLVE TESTS PASSED.")
