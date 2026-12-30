"""AlgoSolve: Standalone Algebraic Hybrid Compute Engine (C11+OpenMP & Python)."""
__version__ = "9.3.0"

from .gf2 import gf2_complete_basis, gf2_nullspace, gf2_rank
from .sat import extract_semantic_xors, parse_dimacs, solve_cnf, solve_cnf_hybrid
from .cubic import CubicPoly, cubic_exponential_sum, find_isotropic_subspace, verify_isotropic
from .circuit import compile_moving_frame, compress_circuit_adjoint, eval_circuit_amplitude
from .koopman import (
    DistilledInvariants,
    KoopmanModel,
    NavigationResult,
    build_koopman_closure,
    discover_predictable_observables,
    distill_koopman_invariants,
    eval_observable,
    simulate_nonlinear,
)
from .rational_koopman import (
    DarbouxIntegralResult,
    MultiODEControlResult,
    ODEInvariantResult,
    RationalKoopmanResult,
    distill_multi_ode_control,
    discover_darboux_integrals,
    distill_ode_invariants,
    distill_rational_koopman,
    qpoly_eval,
    simulate_rational,
)

from .analyze import (
    analyze_circuit,
    analyze_cnf,
    analyze_cubic,
    analyze_f2_dynamics,
    analyze_hankel,
    analyze_ode,
    analyze_problem,
)

from .control import (
    BilinearSteeringResult,
    check_algebraic_reachability,
    compute_lie_algebra_rank,
    steer_bilinear_ode,
)

from .hankel import HankelWFAModel, refine_hankel_exact

__all__ = [
    "gf2_rank", "gf2_nullspace", "gf2_complete_basis",
    "parse_dimacs", "solve_cnf", "solve_cnf_hybrid", "extract_semantic_xors",
    "CubicPoly", "verify_isotropic", "find_isotropic_subspace", "cubic_exponential_sum",
    "compile_moving_frame", "compress_circuit_adjoint", "eval_circuit_amplitude",
    "KoopmanModel", "NavigationResult", "DistilledInvariants",
    "build_koopman_closure", "discover_predictable_observables",
    "distill_koopman_invariants", "eval_observable", "simulate_nonlinear",
    "DarbouxIntegralResult", "MultiODEControlResult", "ODEInvariantResult", "RationalKoopmanResult", "distill_multi_ode_control", "distill_ode_invariants", "distill_rational_koopman", "qpoly_eval", "simulate_rational",
    "analyze_cnf", "analyze_cubic", "analyze_circuit",
    "analyze_f2_dynamics", "analyze_hankel", "analyze_ode", "analyze_problem",
    "BilinearSteeringResult", "check_algebraic_reachability",
    "compute_lie_algebra_rank", "steer_bilinear_ode",
    "HankelWFAModel", "refine_hankel_exact",
]

from .perturb import (
    PerturbedSteeringResult,
    SpectralInvariantResult,
    compute_numerical_lie_rank,
    distill_spectral_invariants,
    steer_perturbed_ode,
)

from .perspectives import (
    DEFAULT_HYPERVISOR,
    HypervisorDecision,
    MetaLoopPerspective,
    Perspective1,
    Perspective2,
    Perspective3,
    Perspective4,
    Perspective5,
    Perspective6,
    Perspective7,
    Perspective8,
    Perspective9,
    Perspective10,
    Perspective11,
    Perspective12,
    Perspective13,
    Perspective14,
    Perspective15,
    Perspective16,
    Perspective17,
    LearnedMacroFusionPerspective,
    Perspective18,
    BoundaryLiftPerspective,
    solve_unsat_via_boundary_lift,
    Perspective19,
    MirrorNegotiatorPerspective,
    mirror_negotiator_perspective,
    ramsey_local_tangle_cdcl_reglue,
    UnsatDiagnosticPerspective,
    diagnose_unsat_and_synthesize_solutions,
    meta_loop_perspective,
    PerspectiveHypervisor,
    PerspectiveResult,
    PortfolioMotionResult,
    escalate_on_difficulty,
    extract_cnf_signature,
    run_perspective,
    run_portfolio_motion,
)

from .perspective12_er_congruence import synthesize_relational_composition_er
from .vantage_points import (
    VantagePointResult,
    curvature_guided_concept_eval,
    primal_dual_repulsion_ramsey,
    syzygy_teleport_f2,
)
from .radial_cascade import (
    RadialCascade,
    RadialShellTelemetry,
    measure_shell_curvature,
    radial_solve,
)
from .routing_calibrator import (
    DEFAULT_RUNTIME_CALIBRATOR,
    FEATURE_DIM as ROUTING_FEATURE_DIM,
    FEATURE_NAMES as ROUTING_FEATURE_NAMES,
    InvariantRuntimeCalibrator,
    PerspectivePrediction,
    extract_routing_features,
)
from .invariant_taxonomy import (
    DEFAULT_INVARIANT_TAXONOMY,
    InvariantRecord,
    InvariantTaxonomy,
    VALID_INVARIANT_STATUSES,
    build_default_invariant_taxonomy,
    classify_or_hypothesize,
    tag_result_invariants,
)

from .radial_boolean import (
    RadialBallSolver,
    RadialShell,
    delsarte_krawtchouk_refute,
    helly_distance_matrix_dual,
    krawtchouk_hadamard_unitary,
    krawtchouk_normalized_matrix,
    poincare_radial_profile,
    radial_forrelation_o_n2,
    solve_dimensional_cascade_radial,
    solve_radial_cascade_spin_c11,
    solve_spin_glass_cascade_droplet,
)
from .vl_bridge import (
    BINARY_AFFINE_CERT_SCHEMA,
    CAPSULE_SCHEMA,
    OBSTRUCTION_RECORD_SCHEMA,
    ROUTE_RECEIPT_SCHEMA,
    AlgoSolveVLAdapter,
    VLBridgeError,
    emit_binary_affine_certificate,
    export_obstruction_record,
    koopman_to_binary_affine_certificate,
    koopman_to_key_state_capsule,
    route_vl_task,
    to_vl_key_state_capsule,
    verify_binary_affine_certificate,
    verify_key_state_capsule_dict,
)

__all__.extend([
    "VALID_INVARIANT_STATUSES",
    "InvariantRecord",
    "InvariantTaxonomy",
    "DEFAULT_INVARIANT_TAXONOMY",
    "build_default_invariant_taxonomy",
    "classify_or_hypothesize",
    "tag_result_invariants",
    "RadialCascade",
    "RadialShellTelemetry",
    "measure_shell_curvature",
    "radial_solve",
    "InvariantRuntimeCalibrator",
    "DEFAULT_RUNTIME_CALIBRATOR",
    "PerspectivePrediction",
    "extract_routing_features",
    "ROUTING_FEATURE_DIM",
    "ROUTING_FEATURE_NAMES",
    "synthesize_relational_composition_er",
    "VantagePointResult",
    "syzygy_teleport_f2",
    "primal_dual_repulsion_ramsey",
    "curvature_guided_concept_eval",
    "RadialShell",
    "RadialBallSolver",
    "solve_dimensional_cascade_radial",
    "solve_radial_cascade_spin_c11",
    "solve_spin_glass_cascade_droplet",
    "krawtchouk_normalized_matrix",
    "krawtchouk_hadamard_unitary",
    "radial_forrelation_o_n2",
    "delsarte_krawtchouk_refute",
    "helly_distance_matrix_dual",
    "poincare_radial_profile",
    "CAPSULE_SCHEMA",
    "ROUTE_RECEIPT_SCHEMA",
    "BINARY_AFFINE_CERT_SCHEMA",
    "OBSTRUCTION_RECORD_SCHEMA",
    "VLBridgeError",
    "AlgoSolveVLAdapter",
    "koopman_to_key_state_capsule",
    "verify_key_state_capsule_dict",
    "to_vl_key_state_capsule",
    "emit_binary_affine_certificate",
    "verify_binary_affine_certificate",
    "koopman_to_binary_affine_certificate",
    "export_obstruction_record",
    "route_vl_task",
])

from .lrat_proof_factory import (
    build_balanced_cubes,
    certify_php_lrat,
    certify_ramsey_lrat,
    certify_schur_lrat,
    certify_vdw_lrat,
    cube_and_conquer_certify_lrat,
    encode_php_cnf,
    run_capability_proof_factory,
    solve_and_certify_lrat,
    verify_with_vl64_micro_proof,
)

__all__.extend([
    "build_balanced_cubes",
    "certify_php_lrat",
    "certify_ramsey_lrat",
    "certify_schur_lrat",
    "certify_vdw_lrat",
    "cube_and_conquer_certify_lrat",
    "encode_php_cnf",
    "run_capability_proof_factory",
    "solve_and_certify_lrat",
    "verify_with_vl64_micro_proof",
])
