"""Comprehensive tests for algosolve Combinatorial LRAT Proof Factory + VL-64 Dual Verification."""
from __future__ import annotations

import pytest

from algosolve.lrat_proof_factory import (
    build_balanced_cubes,
    certify_php_lrat,
    certify_ramsey_lrat,
    certify_schur_lrat,
    certify_vdw_lrat,
    cube_and_conquer_certify_lrat,
    run_capability_proof_factory,
    verify_with_vl64_micro_proof,
)


def test_php_lrat_and_vl64_dual_verified() -> None:
    r43 = certify_php_lrat(4, 3, emit_deletions=True, verify_vl64=True)
    assert r43["status"] == "UNSAT"
    assert r43["certified"] is True
    assert r43["vl64_verified"] is True
    assert r43["lrat_steps"] >= 1
    assert r43["deletions"] >= 1

    r54 = certify_php_lrat(5, 4, emit_deletions=True, verify_vl64=True)
    assert r54["status"] == "UNSAT"
    assert r54["certified"] is True
    assert r54["vl64_verified"] is True


def test_ramsey_r33_r34_r35_r44_lrat_and_sat_sides() -> None:
    # Both SAT (witness) and UNSAT (LRAT + VL-64) sides for R(3,3)=6, R(3,4)=9, R(3,5)=14, R(4,4)=18
    assert certify_ramsey_lrat(5, 3, 3)["status"] == "SAT"
    r33 = certify_ramsey_lrat(6, 3, 3)
    assert r33["status"] == "UNSAT" and r33["vl64_verified"] is True

    r34 = certify_ramsey_lrat(9, 3, 4)
    assert r34["status"] == "UNSAT" and r34["vl64_verified"] is True

    r35_sat = certify_ramsey_lrat(13, 3, 5)
    assert r35_sat["status"] == "SAT" and r35_sat["raw_verified"] is True

    r35 = certify_ramsey_lrat(14, 3, 5, stab_levels=3)
    assert r35["status"] == "UNSAT" and r35["certified"] is True and r35["vl64_verified"] is True
    assert r35["lrat_steps"] > 0 and r35["deletions"] > 0

    r44 = certify_ramsey_lrat(18, 4, 4, stab_levels=3)
    assert r44["status"] == "UNSAT" and r44["certified"] is True and r44["vl64_verified"] is True


def test_schur_s3_and_vdw_lrat_dual_verified() -> None:
    s3_sat = certify_schur_lrat(13, 3)
    assert s3_sat["status"] == "SAT" and s3_sat["raw_verified"] is True
    s3_unsat = certify_schur_lrat(14, 3)
    assert s3_unsat["status"] == "UNSAT" and s3_unsat["vl64_verified"] is True

    for n_unsat, k1, k2 in [(9, 3, 3), (22, 3, 5), (35, 4, 4), (32, 3, 6)]:
        r = certify_vdw_lrat(n_unsat, k1, k2, sym_break=True)
        assert r["status"] == "UNSAT"
        assert r["certified"] is True
        assert r["vl64_verified"] is True
        assert r["deletions"] > 0


def test_cube_and_conquer_ramsey_r35_and_vdw_w236_unified_lrat() -> None:
    r35_cc = certify_ramsey_lrat(14, 3, 5, stab_levels=3, cube_vars=[2, 15], max_workers=4)
    assert r35_cc["status"] == "UNSAT"
    assert r35_cc["tautological_partition_certified"] is True
    assert r35_cc["cubes_total"] == 4 and r35_cc["cubes_refuted"] == 4
    assert r35_cc["vl64_verified"] is True

    w36_cc = certify_vdw_lrat(32, 3, 6, sym_break=True, cube_vars=[16, 17], max_workers=4)
    assert w36_cc["status"] == "UNSAT"
    assert w36_cc["cubes_refuted"] == 4
    assert w36_cc["vl64_verified"] is True


def test_cube_and_conquer_rejects_non_tautological_partition_and_reports_partial() -> None:
    # Non-tautological partition (omits [-1]) MUST raise ValueError fail-closed
    with pytest.raises(ValueError, match="NOT tautological"):
        cube_and_conquer_certify_lrat(2, [[1, 2], [-1], [-2]], [[1]])

    # Tight conflict budget on R(3,5)=14 returns honest PARTIAL_FRONTIER
    r_part = certify_ramsey_lrat(14, 3, 5, stab_levels=3, cube_vars=[2, 15], max_conflicts=5)
    assert r_part["status"] == "PARTIAL_FRONTIER"
    assert r_part["certified"] is False
    assert r_part["tautological_partition_certified"] is True
    assert r_part["cubes_open"] >= 1


def test_vl64_fail_closed_tamper_rejection() -> None:
    r = certify_schur_lrat(14, 3)
    dimacs = r["dimacs_cnf"]
    lrat = r["lrat_proof"]
    assert verify_with_vl64_micro_proof(dimacs, lrat)["verified"] is True

    lines = [ln for ln in lrat.splitlines() if ln.strip()]
    # 1. Drop empty clause line
    no_empty = "\n".join(lines[:-1]) + "\n"
    assert verify_with_vl64_micro_proof(dimacs, no_empty)["verified"] is False

    # 2. Corrupt a hint ID in the final empty-clause step
    last_toks = lines[-1].split()
    last_toks[-2] = "999999"
    bad_hint = "\n".join(lines[:-1] + [" ".join(last_toks)]) + "\n"
    assert verify_with_vl64_micro_proof(dimacs, bad_hint)["verified"] is False

    # 3. Flip a clause literal in an intermediate derived step
    corrupted = list(lines)
    for i, ln in enumerate(corrupted):
        toks = ln.split()
        if len(toks) >= 5 and toks[1] != "d" and toks[1] != "0":
            toks[1] = str(-int(toks[1]))
            corrupted[i] = " ".join(toks)
            break
    assert verify_with_vl64_micro_proof(dimacs, "\n".join(corrupted) + "\n")["verified"] is False


def test_capability_entrypoint_roundtrip() -> None:
    assert len(build_balanced_cubes([1, 2])) == 4
    out = run_capability_proof_factory({"family": "vdw", "n": 22, "k1": 3, "k2": 5})
    assert out["status"] == "UNSAT"
    assert out["certified"] is True
    assert out["vl64_verified"] is True
    assert out["lrat_steps"] > 0
    assert len(out["lrat_sha256"]) == 64
