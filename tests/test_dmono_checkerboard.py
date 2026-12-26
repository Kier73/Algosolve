"""Unit and adversarial tests for `algosolve.dmono_checkerboard` (`D_mono(n)` exact certifier)."""

from __future__ import annotations

import pytest

from algosolve.dmono_checkerboard import (
    DMonoLowerCertificate,
    DMonoUpperCertificate,
    DualLineWeight,
    certify_dmono_instance,
    collinear_int,
    extract_exact_dual_upper_certificate,
    get_certified_lower_certificate,
    run_dmono_frontier_suite,
    search_c2_valid_dmono_lower_certificate,
    verify_dmono_lower_certificate,
    verify_dmono_upper_certificate,
)


def test_collinear_int_exact_axes_diagonals_and_skew() -> None:
    assert collinear_int((0, 0), (2, 4), (5, 10))
    assert collinear_int((3, 1), (3, 7), (3, 19))
    assert collinear_int((1, 5), (9, 5), (17, 5))
    assert not collinear_int((0, 0), (2, 4), (5, 11))
    assert not collinear_int((0, 0), (10**9, 10**9 + 1), (2 * 10**9, 2 * 10**9 + 1))


def test_pure_python_c2_search_produces_valid_lower_certificates() -> None:
    for n, parity in ((8, 0), (9, 0), (9, 1), (10, 0)):
        cert = search_c2_valid_dmono_lower_certificate(n, parity, iterations=40, seed=7)
        assert verify_dmono_lower_certificate(cert)
        assert len(cert.points) >= n


def test_adversarial_lower_certificate_tampering_rejected() -> None:
    base = get_certified_lower_certificate(32, 0)
    assert verify_dmono_lower_certificate(base)

    # 1. Inject a collinear triple (0,0), (2,2), (4,4)
    collinear_bad = DMonoLowerCertificate(
        n=32, parity=0, points=((0, 0), (2, 2), (4, 4))
    )
    assert not verify_dmono_lower_certificate(collinear_bad)

    # 2. Wrong checkerboard parity (0, 1) on even board
    wrong_parity = DMonoLowerCertificate(n=32, parity=0, points=base.points[:-1] + ((0, 1),))
    assert not verify_dmono_lower_certificate(wrong_parity)

    # 3. Duplicate point
    dup_pt = DMonoLowerCertificate(n=32, parity=0, points=base.points + (base.points[0],))
    assert not verify_dmono_lower_certificate(dup_pt)

    # 4. Out-of-bounds coordinate
    oob = DMonoLowerCertificate(n=32, parity=0, points=((32, 0),))
    assert not verify_dmono_lower_certificate(oob)

    # 5. Boolean coordinates / parameters MUST be rejected (bool is a subclass of int in Python!)
    bool_pts = DMonoLowerCertificate(n=4, parity=0, points=((False, False), (True, True)))  # type: ignore[arg-type]
    assert not verify_dmono_lower_certificate(bool_pts)
    bool_n = DMonoLowerCertificate(n=True, parity=0, points=())  # type: ignore[arg-type]
    assert not verify_dmono_lower_certificate(bool_n)
    with pytest.raises(ValueError):
        search_c2_valid_dmono_lower_certificate(0, 0)
    with pytest.raises(ValueError):
        search_c2_valid_dmono_lower_certificate(8, 2)


def test_adversarial_upper_certificate_tampering_rejected() -> None:
    uc = extract_exact_dual_upper_certificate(32, 0, max_slope=1)
    assert verify_dmono_upper_certificate(uc)
    assert uc.certified_upper_bound == 50

    # 1. Inflating scale by +1 breaks tight dual cover constraint
    bad_scale = DMonoUpperCertificate(n=uc.n, parity=uc.parity, scale=uc.scale + 1, lines=uc.lines)
    assert not verify_dmono_upper_certificate(bad_scale)

    # 2. Zero or negative scale rejected
    zero_scale = DMonoUpperCertificate(n=uc.n, parity=uc.parity, scale=0, lines=uc.lines)
    assert not verify_dmono_upper_certificate(zero_scale)

    # 3. Degenerate line (a=0, b=0) rejected
    degen_line = DMonoUpperCertificate(
        n=uc.n,
        parity=uc.parity,
        scale=uc.scale,
        lines=uc.lines + (DualLineWeight(a=0, b=0, c=0, weight=100),),
    )
    assert not verify_dmono_upper_certificate(degen_line)

    # 4. Negative dual weight rejected
    neg_weight = DMonoUpperCertificate(
        n=uc.n,
        parity=uc.parity,
        scale=uc.scale,
        lines=uc.lines + (DualLineWeight(a=1, b=0, c=0, weight=-1),),
    )
    assert not verify_dmono_upper_certificate(neg_weight)

    # 5. Dropping a binding dual line breaks cover at some grid point
    dropped = DMonoUpperCertificate(n=uc.n, parity=uc.parity, scale=uc.scale, lines=uc.lines[1:])
    assert not verify_dmono_upper_certificate(dropped)

    # 6. Boolean scale / weight / invalid board dimensions fail closed
    bool_upper = DMonoUpperCertificate(
        n=2,
        parity=0,
        scale=True,  # type: ignore[arg-type]
        lines=(DualLineWeight(a=1, b=0, c=0, weight=1), DualLineWeight(a=1, b=0, c=1, weight=1)),
    )
    assert not verify_dmono_upper_certificate(bool_upper)
    with pytest.raises(ValueError):
        extract_exact_dual_upper_certificate(0, 0)
    with pytest.raises(ValueError):
        extract_exact_dual_upper_certificate(8, 2)


def test_dmono_stage0_calibration_and_open_frontier_brackets() -> None:
    suite = run_dmono_frontier_suite()
    assert suite["zero_float_verified"] is True
    assert suite["all_certificates_verified"] is True

    # Stage-0 calibration strictly tagged and matches exact literature upper bounds
    cal26 = suite["calibration_stage0"]["D_mono(26)"]
    assert cal26["classification"] == "STAGE0_CALIBRATION_NOT_DISCOVERY"
    assert cal26["certified_upper_bound"] == 40
    assert cal26["upper_bound_matches_known_exact"] is True

    cal31 = suite["calibration_stage0"]["D_mono(31)"]
    assert cal31["classification"] == "STAGE0_CALIBRATION_NOT_DISCOVERY"
    assert cal31["certified_upper_bound"] == 48
    assert cal31["upper_bound_matches_known_exact"] is True
    assert len(cal31["parities"]) == 2

    # Open frontier brackets n = 32..36 (both parities verified for odd n)
    expected = {
        "D_mono(32)": (46, 50, 1),
        "D_mono(33)": (48, 52, 2),
        "D_mono(34)": (48, 53, 1),
        "D_mono(35)": (50, 55, 2),
        "D_mono(36)": (52, 56, 1),
    }
    for key, (exp_lb, exp_ub, exp_parities) in expected.items():
        rec = suite["open_frontier_n32_to_n36"][key]
        assert rec["classification"] == "OPEN_FRONTIER_CERTIFIED_BRACKET"
        assert rec["all_verified"] is True
        assert rec["certified_lower_bound"] == exp_lb
        assert rec["certified_upper_bound"] == exp_ub
        assert len(rec["parities"]) == exp_parities
        # Compact dual scales prevent unary Peano Nat blowup in external Lean 4 kernels
        for prec in rec["parities"]:
            assert prec["dual_scale"] <= 150

    # Also verify direct single-instance helper
    inst32 = certify_dmono_instance(32, 0)
    assert inst32["lower_bound"] == 46
    assert inst32["upper_bound"] == 50
    assert inst32["dual_scale"] <= 50
    assert inst32["lower_verified"] and inst32["upper_verified"]
