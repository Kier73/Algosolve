"""Tests for algosolve.vl_bridge (Virtual Layer VLRouter/Capsule & VL-Math certificate bridge)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

from algosolve import (
    BINARY_AFFINE_CERT_SCHEMA,
    CAPSULE_SCHEMA,
    OBSTRUCTION_RECORD_SCHEMA,
    ROUTE_RECEIPT_SCHEMA,
    AlgoSolveVLAdapter,
    KoopmanModel,
    VLBridgeError,
    build_koopman_closure,
    emit_binary_affine_certificate,
    koopman_to_binary_affine_certificate,
    koopman_to_key_state_capsule,
    route_vl_task,
    verify_binary_affine_certificate,
    verify_key_state_capsule_dict,
)
from algosolve.vl_bridge import contains_float, domain_digest


def _build_sample_koopman_model() -> KoopmanModel:
    """Small exact 4-bit nonlinear F_2 system whose Koopman closure is exact."""
    # x0' = x0 ^ x1 ^ (x2 & x3), x1' = x0, x2' = x2 ^ 1, x3' = x3
    # Polynomial representation: list of monomial bitmasks (0 = constant 1).
    actions = {
        "step": [
            [1 << 0, 1 << 1, (1 << 2) | (1 << 3)],
            [1 << 0],
            [1 << 2, 0],
            [1 << 3],
        ]
    }
    observables = {
        "y0": [1 << 0],
        "y1": [1 << 1],
    }
    model = build_koopman_closure(n_vars=4, actions=actions, observables=observables, max_dim=64)
    assert model.is_exact
    return model


def test_canonical_zero_float_and_domain_digest() -> None:
    payload = {"b": 2, "a": [1, True, None, "ok"]}
    dg1 = domain_digest("vl.test.v1", payload)
    dg2 = domain_digest("vl.test.v1", {"a": [1, True, None, "ok"], "b": 2})
    assert dg1 == dg2
    assert len(dg1) == 64
    assert not contains_float(payload)
    assert contains_float({"nested": [1, 2.5]})
    with pytest.raises(VLBridgeError):
        domain_digest("vl.test.v1", {"bad": 1.25}, allow_float=False)


def test_koopman_to_key_state_capsule_and_live_vl_parity() -> None:
    model = _build_sample_koopman_model()
    state_mask = 0b1101  # x0=1, x1=0, x2=1, x3=1
    cap = koopman_to_key_state_capsule(model, state_mask, action="step")

    assert cap["schema"] == CAPSULE_SCHEMA
    assert cap["substrate"] == "gf2_affine"
    assert cap["epistemic_status"] == "certified_ground"
    assert not contains_float(cap)
    ok, errs = verify_key_state_capsule_dict(cap)
    assert ok, errs

    # Tamper detection
    bad = copy.deepcopy(cap)
    bad["state"]["words_dec"][0] = "999999"
    ok_bad, _ = verify_key_state_capsule_dict(bad)
    assert not ok_bad

    # Optional live parity test against sibling `The Virtual Layer` if present in workspace
    vl_python = Path(__file__).resolve().parents[2] / "The Virtual Layer" / "python"
    if vl_python.is_dir():
        if str(vl_python) not in sys.path:
            sys.path.insert(0, str(vl_python))
        from vl.capsule import KeyStateCapsule  # type: ignore[import-not-found]

        live_cap = KeyStateCapsule.from_dict(cap)
        assert live_cap.capsule_digest == cap["capsule_digest"]
        for steps in (1, 5, 17, 100):
            nxt, _report = live_cap.navigate(steps, interpreter="python")
            v_after = np.array([int(w) for w in nxt.state["words_dec"]], dtype=np.uint64)
            assert model.readout(v_after) == model.predict_pow(state_mask, steps, action="step")


def test_koopman_capsule_refuses_truncated_model() -> None:
    model = _build_sample_koopman_model()
    truncated = copy.copy(model)
    truncated.status = "truncated_dim"
    with pytest.raises(VLBridgeError, match="Fitted != Certified"):
        koopman_to_key_state_capsule(truncated, 0)
    with pytest.raises(VLBridgeError, match="Fitted != Certified"):
        koopman_to_binary_affine_certificate(truncated)


def test_binary_affine_certificate_two_bit_hidden_shear() -> None:
    """Two-bit hidden-coordinate shear from VL-Math AFFINE_COORDINATE_COMPILER.md."""
    # x0' = x0 ^ x1, x1' = x1 ^ 1; observer sees only x0.
    # After 1 step, x0' depends on x1, so W^+ = span{e0, e1} (rank 2).
    cert = emit_binary_affine_certificate(
        n_bits=2,
        transitions={"shear": [[1, 1], [0, 1]]},
        biases={"shear": [0, 1]},
        observer_rows={"obs0": [1, 0]},
        source_id="vl-math.two-bit-shear",
    )
    assert cert["schema"] == BINARY_AFFINE_CERT_SCHEMA
    assert cert["rank"] == 2
    assert not contains_float(cert)
    ok, errs = verify_binary_affine_certificate(cert)
    assert ok, errs


def test_binary_affine_certificate_quotient_compression_and_tamper_rejection() -> None:
    """16-bit source with exact 3-bit future-observable quotient (13 hidden bits eliminated)."""
    n = 16
    # Bits 0, 1, 2 form a closed 3-bit shift/XOR subsystem; bits 3..15 never influence 0..2.
    t_a = [[0] * n for _ in range(n)]
    t_a[0][1] = 1
    t_a[1][2] = 1
    t_a[2][0] = 1
    t_a[2][1] = 1
    # Arbitrary hidden dynamics on bits 3..15
    for i in range(3, n):
        t_a[i][i] = 1
        t_a[i][(i + 1) % n] = 1 if (i + 1) >= 3 else 0

    cert = emit_binary_affine_certificate(
        n_bits=n,
        transitions={"step": t_a},
        biases={"step": [1] + [0] * (n - 1)},
        observer_rows={"y": [1, 0, 0] + [0] * (n - 3)},
        source_id="algosolve.16bit-3d-quotient",
    )
    assert cert["rank"] == 3
    ok, errs = verify_binary_affine_certificate(cert)
    assert ok, errs

    # Tamper with quotient matrix -> must fail algebraic check even if digest were recomputed
    bad_mat = copy.deepcopy(cert)
    bad_mat["quotient_matrices"]["step"][0][0] ^= 1
    ok_m, errs_m = verify_binary_affine_certificate(bad_mat)
    assert not ok_m
    assert any("Pullback commutativity" in e for e in errs_m)

    # Tamper with observer decoder -> must fail
    bad_dec = copy.deepcopy(cert)
    bad_dec["observer_decoder"]["y"][0] ^= 1
    ok_d, errs_d = verify_binary_affine_certificate(bad_dec)
    assert not ok_d
    assert any("Observer decoder" in e for e in errs_d)

    # Tamper with future witness -> must fail
    bad_wit = copy.deepcopy(cert)
    bad_wit["future_witnesses"][0] = []
    ok_w, errs_w = verify_binary_affine_certificate(bad_wit)
    assert not ok_w
    assert any("Future-observer witness" in e for e in errs_w)


def test_koopman_to_binary_affine_certificate() -> None:
    model = _build_sample_koopman_model()
    cert = koopman_to_binary_affine_certificate(model, source_id="algosolve.koopman-test")
    assert cert["schema"] == BINARY_AFFINE_CERT_SCHEMA
    assert cert["rank"] <= model.dim
    ok, errs = verify_binary_affine_certificate(cert)
    assert ok, errs


def test_vl_router_adapter_sat_unsat_and_certificates() -> None:
    adapter = AlgoSolveVLAdapter()

    # 1. SAT via DIMACS
    dimacs_sat = "p cnf 3 3\n1 2 0\n-1 3 0\n-2 -3 0\n"
    rec_sat = adapter.route({"kind": "sat_solve", "payload": {"dimacs": dimacs_sat}})
    assert rec_sat["schema"] == ROUTE_RECEIPT_SCHEMA
    assert rec_sat["epistemic_status"] == "certified_ground"
    assert rec_sat["hypervisor_decision"] == "ALLOW"
    assert rec_sat["result"]["status"] == "SAT"
    assert rec_sat["result"]["verified"] is True
    assert rec_sat["result"]["obstruction_record"]["schema"] == OBSTRUCTION_RECORD_SCHEMA
    assert not contains_float(rec_sat["result"])

    # 2. UNSAT via CNF clauses (contradiction)
    rec_unsat = route_vl_task(
        {
            "kind": "sat_solve",
            "payload": {"n_vars": 2, "clauses": [[1], [-1, 2], [-2]]},
        }
    )
    assert rec_unsat["epistemic_status"] == "certified_ground"
    assert rec_unsat["result"]["status"] == "UNSAT"
    assert rec_unsat["result"]["verified"] is True

    # 3. Binary affine certificate via VLTask
    rec_cert = adapter.route(
        {
            "kind": "algosolve_affine_cert",
            "payload": {
                "n_bits": 2,
                "transitions": {"a": [[1, 1], [0, 1]]},
                "biases": {"a": [0, 1]},
                "observer_rows": {"o": [1, 0]},
            },
        }
    )
    assert rec_cert["epistemic_status"] == "certified_ground"
    assert rec_cert["result"]["schema"] == BINARY_AFFINE_CERT_SCHEMA
    assert rec_cert["ground_fingerprint"] == rec_cert["result"]["certificate_digest"]

    # 4. Koopman capsule via VLTask
    model = _build_sample_koopman_model()
    rec_cap = adapter.route(
        {
            "kind": "algosolve_koopman_capsule",
            "payload": {"koopman_model": model, "state_mask": 0b1010, "action": "step"},
        }
    )
    assert rec_cap["epistemic_status"] == "certified_ground"
    assert rec_cap["result"]["schema"] == CAPSULE_SCHEMA
    assert rec_cap["ground_fingerprint"] == rec_cap["result"]["capsule_digest"]
