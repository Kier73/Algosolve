"""Tests for provably sound Ramsey and Schur orbit-stabilizer symmetry breaking."""
from __future__ import annotations

import pytest

from algosolve.combinatorial_symbreak import (
    encode_ramsey_cnf,
    encode_schur_cnf,
    encode_vdw_cnf,
    solve_ramsey,
    solve_schur,
    solve_vdw,
)
from algosolve.sat import solve_cnf


def test_ramsey_sbp_equisatisfiable_small_exhaustive_check():
    for n, s, t, expected in [
        (5, 3, 3, "SAT"),
        (6, 3, 3, "UNSAT"),
        (8, 3, 4, "SAT"),
        (9, 3, 4, "UNSAT"),
    ]:
        nv_raw, cl_raw, _ = encode_ramsey_cnf(n, s, t, stab_levels=0, color_swap=False)
        raw_res = solve_cnf(nv_raw, cl_raw, max_conflicts=100_000)
        sb_res = solve_ramsey(n, s, t, stab_levels=3, color_swap=True, max_conflicts=100_000)
        assert raw_res["status"] == expected
        assert sb_res["status"] == expected
        if expected == "SAT":
            assert sb_res["raw_verified"] is True


def test_ramsey_r35_14_and_r44_18_exact_both_sides():
    r35_13 = solve_ramsey(13, 3, 5, stab_levels=3)
    assert r35_13["status"] == "SAT" and r35_13["raw_verified"] is True

    r35_14 = solve_ramsey(14, 3, 5, stab_levels=3)
    assert r35_14["status"] == "UNSAT"

    r44_17 = solve_ramsey(17, 4, 4, stab_levels=3, color_swap=False)
    assert r44_17["status"] == "SAT" and r44_17["raw_verified"] is True

    r44_18 = solve_ramsey(18, 4, 4, stab_levels=3, color_swap=True)
    assert r44_18["status"] == "UNSAT"
    assert r44_18["color_swap_applied"] is True


def test_schur_s3_13_and_s4_44_exact_both_sides():
    assert solve_schur(13, 3)["status"] == "SAT"
    assert solve_schur(14, 3)["status"] == "UNSAT"

    s4_44 = solve_schur(44, 4, sym_break=True)
    assert s4_44["status"] == "SAT" and s4_44["raw_verified"] is True

    s4_45 = solve_schur(45, 4, sym_break=True, max_conflicts=300_000)
    assert s4_45["status"] == "UNSAT"


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        encode_ramsey_cnf(1, 3, 3)
    with pytest.raises(ValueError):
        encode_ramsey_cnf(6, 3, 3, stab_levels=13)
    with pytest.raises(ValueError):
        encode_ramsey_cnf(True, 3, 3)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        encode_schur_cnf(0, 3)
    with pytest.raises(ValueError):
        encode_schur_cnf(4, True)  # type: ignore[arg-type]


def test_odd_vertex_color_swap_symmetry_breaking_is_sound():
    # For odd n = 2m + 1, deg_R(0) + deg_B(0) = 2m => max >= m = n // 2
    r33_5 = solve_ramsey(5, 3, 3, stab_levels=2, color_swap=True)
    assert r33_5["status"] == "SAT" and r33_5["raw_verified"] is True
    assert r33_5["color_swap_applied"] is True

    r44_17 = solve_ramsey(17, 4, 4, stab_levels=3, color_swap=True)
    assert r44_17["status"] == "SAT" and r44_17["raw_verified"] is True
    assert r44_17["color_swap_applied"] is True


def test_vdw_sbp_exact_both_sides_and_validation():
    for n_sat, n_unsat, k1, k2 in [(8, 9, 3, 3), (21, 22, 3, 5), (34, 35, 4, 4), (31, 32, 3, 6)]:
        sat_r = solve_vdw(n_sat, k1, k2, sym_break=True)
        assert sat_r["status"] == "SAT" and sat_r["raw_verified"] is True
        unsat_r = solve_vdw(n_unsat, k1, k2, sym_break=True)
        assert unsat_r["status"] == "UNSAT"

    with pytest.raises(ValueError):
        encode_vdw_cnf(0, 3, 3)
    with pytest.raises(ValueError):
        encode_vdw_cnf(10, 1, 3)
    with pytest.raises(ValueError):
        encode_vdw_cnf(True, 3, 3)  # type: ignore[arg-type]
