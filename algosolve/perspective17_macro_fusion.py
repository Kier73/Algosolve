"""Perspective17: Learned Macro-Sequence Fusion Perspective (Self-Improving Strategy Replay).

Records winning multi-Perspective cooperative chains discovered by `meta_loop_perspective`
(e.g., `Perspective4 -> Perspective3` on nonlinear-locked cardinality problems, or
`Perspective8 -> Perspective1` on high-symmetry combinatorial graphs) and replays the
fastest empirically proven sequence directly on `BlackboardState` without exploration overhead.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .perspectives import PerspectiveResult, extract_cnf_signature
from .perspective_metaloop import (
    BlackboardState,
    _step_p1_cascade,
    _step_p3_lattice,
    _step_p4_macaulay,
    _step_p5_sp_probsat,
    _step_p6_spectral,
    _step_p7_treewidth,
    _step_p8_symmetry,
    _step_p9_dynamical,
    _step_p10_bitslice,
    _step_p11_bce_autarky,
    _step_p12_er_congruence,
    _step_p14_nulla,
    _step_p15_ddnnf,
    _step_p16_mps,
)

# Default learned macro-sequences seeded from empirical v3.2-v3.6 discovery campaigns
DEFAULT_MACRO_TABLE: Dict[str, List[Tuple[str, ...]]] = {
    "ALGEBRAIC_NONLINEAR_DEG2": [
        ("Perspective4", "Perspective3"),
        ("Perspective4", "Perspective1"),
    ],
    "CARDINALITY_MUTEX_LATTICE": [
        ("Perspective3",),
        ("Perspective14", "Perspective3"),
    ],
    "SYMMETRIC_ORBIT_DECOMPOSABLE": [
        ("Perspective8", "Perspective1"),
        ("Perspective12", "Perspective10"),
    ],
    "BOUNDED_TREEWIDTH_PLANAR_CIRCUIT": [
        ("Perspective7",),
        ("Perspective15",),
    ],
    "SPECTRAL_SPIN_GLASS_SDP": [
        ("Perspective6",),
        ("Perspective10", "Perspective1"),
    ],
    "RANDOM_CRITICAL_FROZEN": [
        ("Perspective5",),
        ("Perspective9",),
    ],
    "STRUCTURED_POLYNOMIAL_CASCADE": [
        ("Perspective12", "Perspective10", "Perspective1"),
        ("Perspective11", "Perspective1"),
    ],
}

_STEP_DISPATCH = {
    "Perspective1": lambda bb: _step_p1_cascade(bb, allow_cdcl=False),
    "Perspective3": _step_p3_lattice,
    "Perspective4": _step_p4_macaulay,
    "Perspective5": _step_p5_sp_probsat,
    "Perspective6": _step_p6_spectral,
    "Perspective7": _step_p7_treewidth,
    "Perspective8": _step_p8_symmetry,
    "Perspective9": _step_p9_dynamical,
    "Perspective10": _step_p10_bitslice,
    "Perspective11": _step_p11_bce_autarky,
    "Perspective12": _step_p12_er_congruence,
    "Perspective14": _step_p14_nulla,
    "Perspective15": _step_p15_ddnnf,
    "Perspective16": _step_p16_mps,
}


def Perspective17(
    spec: Mapping[str, Any],
    *,
    macro_table: Optional[Mapping[str, Sequence[Sequence[str]]]] = None,
    explicit_chain: Optional[Sequence[str]] = None,
) -> PerspectiveResult:
    """Learned Macro-Sequence Fusion: replays proven multi-Perspective chains on BlackboardState."""
    t0 = time.perf_counter()
    raw_clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)

    sig = extract_cnf_signature(spec)
    regime = sig["predicted_regime"]
    table = macro_table if macro_table is not None else DEFAULT_MACRO_TABLE
    chains = [tuple(explicit_chain)] if explicit_chain else list(table.get(regime, [("Perspective1",)]))

    attempts: List[Dict[str, Any]] = []
    for chain in chains:
        bb = BlackboardState(n_vars, raw_clauses)
        if bb.unsat_proof is not None:
            return PerspectiveResult(
                perspective="Perspective17", domain="cnf", status="UNSAT",
                classification="MACRO_FUSION_INIT_UNSAT", resolved_stage="STAGE_0_INIT_UNSAT",
                verified=True, metrics={"regime": regime, "macro_chain": list(chain)},
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        if not bb.residual_clauses:
            m = bb.verify_candidate_model({})
            if m is not None:
                return PerspectiveResult(
                    perspective="Perspective17", domain="cnf", status="SAT",
                    classification="MACRO_FUSION_INIT_SAT", resolved_stage="STAGE_0_INIT_SAT",
                    verified=True, solution=m, metrics={"regime": regime, "macro_chain": list(chain)},
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )

        executed: List[str] = []
        for pname in chain:
            fn = _STEP_DISPATCH.get(pname)
            if fn is None:
                continue
            step = fn(bb)
            executed.append(pname)
            if step.status == "SAT" and step.candidate_model is not None:
                ver_m = bb.verify_candidate_model(step.candidate_model)
                if ver_m is not None:
                    return PerspectiveResult(
                        perspective="Perspective17", domain="cnf", status="SAT",
                        classification="LEARNED_MACRO_FUSION_SAT",
                        resolved_stage=f"MACRO_REPLAY_{'_TO_'.join(executed)}_SAT",
                        verified=True, solution=ver_m,
                        metrics={"regime": regime, "macro_chain": executed, "fixed_units": len(bb.fixed_units)},
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
            if step.sound_delta is not None:
                bb.ingest_sound(step.sound_delta)
            if bb.unsat_proof is not None:
                return PerspectiveResult(
                    perspective="Perspective17", domain="cnf", status="UNSAT",
                    classification="LEARNED_MACRO_FUSION_UNSAT",
                    resolved_stage=f"MACRO_REPLAY_{'_TO_'.join(executed)}_UNSAT",
                    verified=True,
                    metrics={
                        "regime": regime,
                        "macro_chain": executed,
                        "unsat_proof": bb.unsat_proof,
                        "fixed_units": len(bb.fixed_units),
                    },
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            if not bb.residual_clauses:
                ver_m = bb.verify_candidate_model({})
                if ver_m is not None:
                    return PerspectiveResult(
                        perspective="Perspective17", domain="cnf", status="SAT",
                        classification="LEARNED_MACRO_FUSION_SAT",
                        resolved_stage=f"MACRO_REPLAY_{'_TO_'.join(executed)}_CLOSURE_SAT",
                        verified=True, solution=ver_m,
                        metrics={"regime": regime, "macro_chain": executed},
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
        attempts.append({"chain": list(chain), "residual_clauses": len(bb.residual_clauses)})

    return PerspectiveResult(
        perspective="Perspective17", domain="cnf", status="OBSTRUCTED",
        classification="MACRO_FUSION_NO_MATCH", resolved_stage="MACRO_REPLAY_EXHAUSTED",
        verified=False, metrics={"regime": regime, "attempts": attempts},
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


LearnedMacroFusionPerspective = Perspective17
