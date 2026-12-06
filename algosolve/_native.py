"""ctypes bindings for libalgosolve (C11+OpenMP native kernels)."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


def _resolve_lib_path() -> Path:
    env_override = os.environ.get("ALGOSOLVE_LIB")
    if env_override:
        p = Path(env_override)
        if p.exists():
            return p
        raise RuntimeError(f"ALGOSOLVE_LIB points to missing file: {p}")

    pkg_dir = Path(__file__).resolve().parent
    if sys.platform == "darwin":
        candidates = ("libalgosolve.dylib", "libalgosolve.so")
    elif sys.platform == "win32":
        candidates = ("libalgosolve.dll", "algosolve.dll", "libalgosolve.so")
    else:
        candidates = ("libalgosolve.so", "libalgosolve.dylib")

    for name in candidates:
        cand = pkg_dir / name
        if cand.exists():
            return cand

    raise RuntimeError(
        f"Native library not found in {pkg_dir} (tried {', '.join(candidates)}). "
        "Run `make` in the algosolve root directory first, or set ALGOSOLVE_LIB."
    )


_LIB_PATH = _resolve_lib_path()
LIB = ctypes.CDLL(str(_LIB_PATH))

LIB.algo_cdcl_solve.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
]
LIB.algo_cdcl_solve.restype = ctypes.c_int

LIB.algo_find_isotropic_rref.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_double, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
]
LIB.algo_find_isotropic_rref.restype = ctypes.c_int

LIB.algo_cubic_gauss_sum.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_cubic_gauss_sum.restype = ctypes.c_int64

LIB.algo_eval_mf_amplitude.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_eval_mf_amplitude.restype = ctypes.c_int

LIB.algo_bf16_matvec.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
]
LIB.algo_bf16_matvec.restype = None

LIB.algo_rmsnorm_gemma.argtypes = [
    ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint16),
    ctypes.c_float, ctypes.POINTER(ctypes.c_float),
]
LIB.algo_rmsnorm_gemma.restype = None

LIB.algo_geglu_tanh.argtypes = [
    ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
]
LIB.algo_geglu_tanh.restype = None

LIB.algo_bf16_linear_rne.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
]
LIB.algo_bf16_linear_rne.restype = None

LIB.algo_koopman_closure.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int,
]
LIB.algo_koopman_closure.restype = ctypes.c_int

LIB.algo_koopman_predict_pow.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
]
LIB.algo_koopman_predict_pow.restype = None

LIB.algo_koopman_navigate_u64.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_koopman_navigate_u64.restype = ctypes.c_int

LIB.algo_koopman_pullback_batch.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int,
]
LIB.algo_koopman_pullback_batch.restype = ctypes.c_int

LIB.algo_koopman_navigate_bidir_u64.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_koopman_navigate_bidir_u64.restype = ctypes.c_int

LIB.algo_koopman_navigate_adjoint_u64.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_koopman_navigate_adjoint_u64.restype = ctypes.c_int

LIB.algo_modp_nullspace.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
]
LIB.algo_modp_nullspace.restype = ctypes.c_int

LIB.algo_koopman_navigate_uni_mw.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_koopman_navigate_uni_mw.restype = ctypes.c_int

LIB.algo_koopman_navigate_adjoint_mw.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_koopman_navigate_adjoint_mw.restype = ctypes.c_int

LIB.algo_modp_bfs_equiv.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint32, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
]
LIB.algo_modp_bfs_equiv.restype = ctypes.c_int


LIB.algo_bcp_64_lanes.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
]
LIB.algo_bcp_64_lanes.restype = ctypes.c_int

LIB.algo_probsat_solve.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_double, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8),
]
LIB.algo_probsat_solve.restype = ctypes.c_int

LIB.algo_probsat_omp.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_double, ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8),
]
LIB.algo_probsat_omp.restype = ctypes.c_int

LIB.algo_sp_damped_c11.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int8),
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
]
LIB.algo_sp_damped_c11.restype = ctypes.c_int

LIB.algo_sp_decimate_c11.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_sp_decimate_c11.restype = ctypes.c_int

LIB.algo_mirror_negotiator_omp.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_mirror_negotiator_omp.restype = ctypes.c_int

LIB.algo_droplet_negotiator_c11.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_droplet_negotiator_c11.restype = ctypes.c_int

LIB.algo_csp_kempe_negotiator_omp.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_csp_kempe_negotiator_omp.restype = ctypes.c_int

LIB.algo_ramsey_mirror_omp.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_ramsey_mirror_omp.restype = ctypes.c_int

LIB.algo_ramsey_orbit_mirror_omp.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
]
LIB.algo_ramsey_orbit_mirror_omp.restype = ctypes.c_int

LIB.algo_brent_f2_mirror_omp.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
LIB.algo_brent_f2_mirror_omp.restype = ctypes.c_int

LIB.algo_flip_graph_f2_omp.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_int),
]
LIB.algo_flip_graph_f2_omp.restype = ctypes.c_int

LIB.algo_flip_graph_f2_from_init_omp.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_int),
]
LIB.algo_flip_graph_f2_from_init_omp.restype = ctypes.c_int

LIB.algo_radial_cascade_spin_omp.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double),
]
LIB.algo_radial_cascade_spin_omp.restype = ctypes.c_int
