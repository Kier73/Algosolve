"""Tests for v9.3 Closed-Loop Invariant Routing (InvariantRuntimeCalibrator + RadialCascade)."""
from __future__ import annotations

import math
import random
import tempfile
from pathlib import Path

import numpy as np

from algosolve import (
    InvariantRuntimeCalibrator,
    RadialCascade,
    RadialShellTelemetry,
    ROUTING_FEATURE_DIM,
    extract_routing_features,
    measure_shell_curvature,
)


def _make_random_3sat(n: int, alpha: float, seed: int) -> dict:
    rng = random.Random(seed)
    m = int(round(n * alpha))
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(1, n + 1), 3)
        clauses.append([v if rng.random() < 0.5 else -v for v in vs])
    return {"n_vars": n, "clauses": clauses}


def test_feature_extraction_shapes_and_edge_cases():
    # Empty CNF edge case
    sh_empty = measure_shell_curvature({"n_vars": 0, "clauses": []})
    phi_empty = extract_routing_features(sh_empty, {"n_vars": 0, "clauses": []})
    assert phi_empty.shape == (ROUTING_FEATURE_DIM,)
    assert np.all(np.isfinite(phi_empty))
    assert phi_empty[0] == 1.0  # bias term

    # Ramsey domain
    sh_ram = measure_shell_curvature({"type": "ramsey", "n": 17, "s": 4, "t": 4})
    phi_ram = extract_routing_features(sh_ram, {"type": "ramsey", "n": 17, "s": 4, "t": 4})
    assert phi_ram.shape == (ROUTING_FEATURE_DIM,)
    assert phi_ram[-1] == 1.0  # is_non_cnf
    assert phi_ram[-2] == 1.0  # is_hyperbolic

    # 3-SAT domain
    spec = _make_random_3sat(120, 4.1, seed=7)
    sh = measure_shell_curvature(spec)
    phi = extract_routing_features(sh, spec)
    assert phi.shape == (ROUTING_FEATURE_DIM,)
    assert phi[-1] == 0.0  # CNF
    assert phi[1] > 4.0    # log1p(120)


def test_cold_start_preserves_geometric_prior_order():
    cal = InvariantRuntimeCalibrator(min_obs_for_calibration=2)
    spec = _make_random_3sat(150, 4.2, seed=11)
    sh = measure_shell_curvature(spec)

    # With 0 observations, prior order must be preserved verbatim
    ranked = cal.rank_candidates(["Perspective19", "Perspective5", "Perspective1"], sh, spec)
    assert [p.perspective for p in ranked] == ["Perspective19", "Perspective5", "Perspective1"]
    assert all(not p.calibrated for p in ranked)

    # With only 1 calibrated perspective, still preserves prior order
    cal.observe("Perspective5", sh, 2.0, solved=True, spec=spec)
    cal.observe("Perspective5", sh, 2.5, solved=True, spec=spec)
    ranked1 = cal.rank_candidates(["Perspective19", "Perspective5"], sh, spec)
    assert [p.perspective for p in ranked1] == ["Perspective19", "Perspective5"]


def test_bayesian_ridge_learns_faster_and_more_reliable_perspective():
    cal = InvariantRuntimeCalibrator(min_obs_for_calibration=2, beta_explore=0.0)
    specs = [_make_random_3sat(100 + 20 * i, 4.1, seed=100 + i) for i in range(6)]
    shells = [measure_shell_curvature(s) for s in specs]

    # Uncertainty must decrease monotonically as we add observations
    sigmas = []
    for sh, sp in zip(shells[:5], specs[:5]):
        pred_before = cal.predict("Perspective5", sh, sp, explore=False)
        sigmas.append(pred_before.log_std)
        # Perspective5 is fast (5 ms) and reliable; Perspective19 is slow (400 ms) and fails half the time
        cal.observe("Perspective5", sh, 5.0, solved=True, spec=sp)
        cal.observe("Perspective19", sh, 400.0, solved=(len(sigmas) % 2 == 0), spec=sp, invariant_ids=["tangle_stall"])

    pred_after = cal.predict("Perspective5", shells[0], specs[0], explore=False)
    assert pred_after.log_std < sigmas[0]

    # On held-out 6th instance, calibrated ranking must pick Perspective5 over Perspective19
    ranked = cal.rank_candidates(["Perspective19", "Perspective5"], shells[5], specs[5], explore=False)
    assert ranked[0].perspective == "Perspective5"
    assert ranked[0].calibrated and ranked[1].calibrated
    assert ranked[0].predicted_ms < ranked[1].predicted_ms
    assert ranked[0].success_prob > ranked[1].success_prob
    assert ranked[0].score < ranked[1].score


def test_calibrator_json_persistence_roundtrip():
    cal = InvariantRuntimeCalibrator(min_obs_for_calibration=2)
    spec = _make_random_3sat(80, 4.0, seed=99)
    sh = measure_shell_curvature(spec)
    for dt in (3.2, 4.1, 3.8):
        cal.observe("Perspective5", sh, dt, solved=True, spec=spec)
    cal.observe("Perspective19", sh, 85.0, solved=False, spec=spec, invariant_ids=["test_obs"])

    pred_orig = cal.predict("Perspective5", sh, spec, explore=False)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "calibrator.json"
        cal.save_json(p)
        cal2 = InvariantRuntimeCalibrator.load_json(p)

    pred_loaded = cal2.predict("Perspective5", sh, spec, explore=False)
    assert math.isclose(pred_orig.predicted_ms, pred_loaded.predicted_ms, rel_tol=1e-9)
    assert math.isclose(pred_orig.log_std, pred_loaded.log_std, rel_tol=1e-9)
    assert math.isclose(pred_orig.success_prob, pred_loaded.success_prob, rel_tol=1e-9)
    assert cal2.summary()["total_updates"] == 4


def test_radial_cascade_closed_loop_end_to_end():
    cal = InvariantRuntimeCalibrator(min_obs_for_calibration=2, beta_explore=0.1)
    rc = RadialCascade(calibrator=cal, use_calibrator=True)

    # Run a sequence of small unplanted 3-SAT instances + a Ramsey instance
    for seed in (1, 2, 3, 4):
        spec = _make_random_3sat(120, 3.8, seed=seed)
        res = rc.solve(spec, allow_boundary_lift=False, seed=seed)
        assert res.status == "SAT" and res.verified
        assert "routing_prediction" in res.metrics
        rp = res.metrics["routing_prediction"]
        assert rp["actual_ms"] >= 0.0
        assert rp["predicted_ms"] > 0.0
        assert len(rp["candidates_ranked"]) >= 1

    ram = rc.solve({"type": "ramsey", "n": 17, "s": 4, "t": 4}, seed=42)
    assert ram.status == "SAT" and ram.verified
    assert "routing_prediction" in ram.metrics

    summ = cal.summary()
    assert summ["total_updates"] >= 5
    assert "Perspective19" in summ["perspectives"]


def test_edge_case_zero_elapsed_and_repeated_identical_features():
    # Ensure repeated identical feature vectors never cause LinAlgError
    cal = InvariantRuntimeCalibrator(ridge_lambda=1e-3, min_obs_for_calibration=2)
    sh = RadialShellTelemetry(origin_var=1, n_nodes=10, n_constraints=20, curvature_regime="EUCLIDEAN_LOW_CURVATURE")
    for _ in range(25):
        cal.observe("Perspective1", sh, 0.0, solved=True)
    pred = cal.predict("Perspective1", sh, explore=False)
    assert math.isfinite(pred.predicted_ms) and pred.predicted_ms >= 0.1
    assert math.isfinite(pred.log_std) and pred.log_std > 0.0


def test_php10_cardinality_and_overconstrained_unsat_3sat_fast_routing():
    # Regression test: PHP(10,9) must hit CARDINALITY_BOTTLENECK_SHELL (not local search)
    p, h = 10, 9
    def vid(i, j): return i * h + j + 1
    clauses = [[vid(i, j) for j in range(h)] for i in range(p)]
    for j in range(h):
        for i1 in range(p):
            for i2 in range(i1 + 1, p):
                clauses.append([-vid(i1, j), -vid(i2, j)])
    sh_php = measure_shell_curvature({"n_vars": p * h, "clauses": clauses})
    assert sh_php.curvature_regime == "CARDINALITY_BOTTLENECK_SHELL"
    r_php = RadialCascade(use_calibrator=False).solve({"n_vars": p * h, "clauses": clauses}, allow_boundary_lift=False)
    assert r_php.status == "UNSAT" and r_php.verified and r_php.elapsed_ms < 500.0

    # Regression test: Over-constrained UNSAT 3-SAT (alpha=4.50) must route to exact CDCL first
    spec_unsat = _make_random_3sat(100, 4.50, seed=40001)
    r_unsat = RadialCascade(use_calibrator=False).solve(spec_unsat, allow_boundary_lift=False, seed=40001)
    assert r_unsat.status == "UNSAT" and r_unsat.verified
    assert r_unsat.perspective == "Perspective1"
    assert r_unsat.elapsed_ms < 500.0


def test_use_calibrator_false_is_side_effect_free_and_radial_solve_explore():
    from algosolve import DEFAULT_RUNTIME_CALIBRATOR, radial_solve

    before = DEFAULT_RUNTIME_CALIBRATOR.summary()["total_updates"]
    spec = _make_random_3sat(40, 3.2, seed=77)
    res = radial_solve(spec, allow_boundary_lift=False, use_calibrator=False, explore=False, seed=77)
    assert res.status == "SAT" and res.verified
    after = DEFAULT_RUNTIME_CALIBRATOR.summary()["total_updates"]
    assert after == before


def test_non_finite_inputs_cannot_poison_calibrator():
    cal = InvariantRuntimeCalibrator(min_obs_for_calibration=2)
    bad_shell = RadialShellTelemetry(
        origin_var=1,
        n_nodes=50,
        n_constraints=200,
        area_to_volume_ratios=[1.0, float("nan"), float("inf"), 0.5],
        max_expansion_ratio=float("inf"),
        curvature_regime="HYPERBOLIC_EXPANDER_SHELL",
        avg_clause_len=float("nan"),
        clause_var_ratio=float("inf"),
    )
    phi = extract_routing_features(bad_shell)
    assert np.all(np.isfinite(phi))

    # Inf and NaN elapsed_ms must be safely ignored without poisoning A/b
    cal.observe("Perspective1", bad_shell, float("inf"), solved=True)
    cal.observe("Perspective1", bad_shell, float("nan"), solved=False, invariant_ids=["bad"])
    assert cal.summary()["total_updates"] == 0

    cal.observe("Perspective1", bad_shell, 5.0, solved=True)
    cal.observe("Perspective1", bad_shell, 6.0, solved=True)
    pred = cal.predict("Perspective1", bad_shell, explore=False)
    assert math.isfinite(pred.predicted_ms) and math.isfinite(pred.score) and pred.calibrated


def test_obstruction_penalty_and_demotion_of_failing_calibrated_candidate():
    sh = RadialShellTelemetry(origin_var=1, n_nodes=120, n_constraints=500, curvature_regime="HYPERBOLIC_EXPANDER_SHELL")

    # Obstruction-tagged failures must increase score strictly compared to untagged failures
    cal_plain = InvariantRuntimeCalibrator(min_obs_for_calibration=2, beta_explore=0.0, obstruction_gamma=0.5)
    cal_obs = InvariantRuntimeCalibrator(min_obs_for_calibration=2, beta_explore=0.0, obstruction_gamma=0.5)
    for _ in range(4):
        cal_plain.observe("Perspective19", sh, 200.0, solved=False)
        cal_obs.observe("Perspective19", sh, 200.0, solved=False, invariant_ids=["OBST_TANGLE_STALL"])
    p_plain = cal_plain.predict("Perspective19", sh, explore=False)
    p_obs = cal_obs.predict("Perspective19", sh, explore=False)
    assert p_obs.score > p_plain.score

    # A single empirically failing calibrated perspective (p_succ < 0.5) must be demoted below uncalibrated candidates
    ranked = cal_obs.rank_candidates(["Perspective19", "Perspective5"], sh, explore=False)
    assert ranked[0].perspective == "Perspective5"
    assert ranked[1].perspective == "Perspective19"


def test_noisy_tseitin_routes_directly_to_xor_parity_shell():
    # 3-regular ring + chords on 20 vertices with odd parity charge + 40 random 3-SAT noise clauses
    n_verts = 20
    edges = []
    for u in range(n_verts):
        e1 = (u, (u + 1) % n_verts)
        edges.append((min(e1), max(e1)))
    for u in range(n_verts // 2):
        edges.append((u, u + n_verts // 2))
    edges = sorted(set(edges))
    adj = [[] for _ in range(n_verts)]
    for ei, (u, v) in enumerate(edges, start=1):
        adj[u].append(ei)
        adj[v].append(ei)
    clauses = []
    for v in range(n_verts):
        parity = 1 if v == 0 else 0
        inc = adj[v]
        for mask in range(1 << len(inc)):
            if bin(mask).count("1") % 2 != parity:
                clauses.append([-inc[b] if ((mask >> b) & 1) else inc[b] for b in range(len(inc))])
    rng = random.Random(50099)
    n_tot = len(edges) + 30
    for _ in range(40):
        vs = rng.sample(range(len(edges) + 1, n_tot + 1), 3)
        clauses.append([v if rng.random() < 0.5 else -v for v in vs])

    spec = {"n_vars": n_tot, "clauses": clauses}
    sh = measure_shell_curvature(spec)
    assert sh.curvature_regime == "XOR_PARITY_SHELL"
    res = RadialCascade(use_calibrator=False).solve(spec, allow_boundary_lift=False)
    assert res.status == "UNSAT" and res.verified
    assert res.metrics["radial_shell"]["route"] == "Perspective1"
    assert res.elapsed_ms < 200.0


