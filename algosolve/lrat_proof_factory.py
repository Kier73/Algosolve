r"""Combinatorial Proof Factory: Native C11 LRAT/RUP Emitter, Cube-and-Conquer Composer,
and VL-64 Dual-Verified Symmetry-Breaking Theorem Certifier (`algosolve.lrat_proof_factory`).

Governing Equations:
1. **Linear-Time LRAT Soundness:**
   $$\mathrm{UP}_{\text{hints}}\bigl(D_{t-1} \cup \{\neg\ell : \ell \in C_t\}\bigr) \vdash \bot
     \;\Longrightarrow\; D_0 \models C_t, \qquad C_T = \emptyset \;\Longrightarrow\; \neg\mathrm{SAT}(D_0).$$
2. **Cube-and-Conquer Partition Weakening:**
   For any tautological cube partition $\mathcal{C} = \{K_1, \dots, K_q\}$ certified by
   $\Pi_{\text{top}} : \{\neg K_i\}_{i=1}^q \vdash_{\text{RUP}} \emptyset$, weakening each
   trimmed leaf refutation $P_i : F \cup K_i \vdash_{\text{RUP}} \emptyset$ to
   $P_i^{\lor \neg K_i} : F \vdash_{\text{RUP}} \neg K_i$ yields one unified global proof:
   $$\Pi_{\text{global}} = P_1^{\lor \neg K_1} \;\Vert\; \dots \;\Vert\; P_q^{\lor \neg K_q} \;\Vert\; \Pi_{\text{top}}
     \;\xrightarrow{\;\text{trim+liveness}\;}\; \Pi_{\text{LRAT}}.$$
3. **Dual Independent Verification:**
   Every emitted LRAT proof is cross-checked fail-closed against `VL-64-main/src/vld64/micro_proof.py`
   (3,995 B zero-dep verifier) AND tested against adversarial tampering (missing empty clause,
   corrupted hint ID, deleted clause reuse).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
import time
from array import array
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PINNED_VL64_REVISION = "083fb608452c828aad0467874ec26c8413f02806"
PINNED_VL64_MICRO_PROOF_SHA256 = "c5c942802c9c196f00ce13e2d94806ae1802e011fc34ef2d3390510a74d3317a"

from .combinatorial_symbreak import (
    encode_ramsey_cnf,
    encode_schur_cnf,
    encode_vdw_cnf,
    verify_cnf_model,
)

# =============================================================================
# 1. Native C11 `libalgosolve_lrat` Loader
# =============================================================================


def _load_lrat_lib() -> ctypes.CDLL:
    env_override = os.environ.get("ALGOSOLVE_LRAT_LIB")
    if env_override:
        p = Path(env_override)
        if not p.is_file():
            raise RuntimeError(f"ALGOSOLVE_LRAT_LIB not found: {p}")
        lib_path = p
    else:
        pkg_dir = Path(__file__).resolve().parent
        if sys.platform == "win32":
            cands = ("libalgosolve_lrat.dll", "algosolve_lrat.dll")
        elif sys.platform == "darwin":
            cands = ("libalgosolve_lrat.dylib", "libalgosolve_lrat.so")
        else:
            cands = ("libalgosolve_lrat.so", "libalgosolve_lrat.dylib")
        found = next((pkg_dir / name for name in cands if (pkg_dir / name).is_file()), None)
        if found is None:
            raise RuntimeError(
                f"Native LRAT library not found in {pkg_dir} (tried {', '.join(cands)})."
            )
        lib_path = found

    lib = ctypes.CDLL(str(lib_path))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.algo_lrat_cdcl_solve.argtypes = [
        ctypes.c_uint32,
        c_i32_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
        c_i8_p,
        c_i32_p,
        ctypes.c_size_t,
        c_sz_p,
        c_u64_p,
        c_u64_p,
    ]
    lib.algo_lrat_cdcl_solve.restype = ctypes.c_int32

    lib.algo_lrat_rup_trim_and_emit.argtypes = [
        ctypes.c_uint32,
        c_i32_p,
        ctypes.c_size_t,
        c_i32_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_size_t,
        c_sz_p,
        c_u64_p,
        c_u64_p,
        c_u64_p,
        c_u64_p,
    ]
    lib.algo_lrat_rup_trim_and_emit.restype = ctypes.c_int32
    return lib


_LRAT_LIB: ctypes.CDLL | None = None


def get_lrat_lib() -> ctypes.CDLL:
    global _LRAT_LIB
    if _LRAT_LIB is None:
        _LRAT_LIB = _load_lrat_lib()
    return _LRAT_LIB


# =============================================================================
# 2. Stream Encoding, DIMACS/LRAT Formatting, and VL-64 Micro-Proof Bridge
# =============================================================================


def encode_cnf_stream(n_vars: int, clauses: Sequence[Sequence[int]]) -> array:
    """Encode DIMACS clauses into flat 0-terminated int32 stream."""
    if type(n_vars) is not int or n_vars < 0:
        raise ValueError(f"n_vars must be non-negative int, got {n_vars!r}")
    out = array("i")
    for cl in clauses:
        for lit in cl:
            if type(lit) is not int or lit == 0 or abs(lit) > n_vars:
                raise ValueError(f"Invalid literal {lit!r} for n_vars={n_vars}")
            out.append(lit)
        out.append(0)
    return out


def decode_rup_stream(stream: Sequence[int]) -> list[list[int]]:
    clauses: list[list[int]] = []
    cur: list[int] = []
    for tok in stream:
        t = int(tok)
        if t == 0:
            clauses.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        raise ValueError("Unterminated RUP stream")
    return clauses


def format_dimacs_cnf(n_vars: int, clauses: Sequence[Sequence[int]]) -> str:
    lines = [f"p cnf {n_vars} {len(clauses)}"]
    for cl in clauses:
        lines.append((" ".join(str(int(x)) for x in cl) + " 0") if cl else "0")
    return "\n".join(lines) + "\n"


def format_lrat_stream_to_text(lrat_stream: Sequence[int]) -> str:
    """Decode C11 flat LRAT stream (positive sid=add, negative -ref_sid=delete) to standard LRAT text."""
    lines: list[str] = []
    pos = 0
    n = len(lrat_stream)
    while pos < n:
        hdr = int(lrat_stream[pos])
        pos += 1
        if hdr < 0:
            ref_id = -hdr
            dids: list[str] = []
            while pos < n and int(lrat_stream[pos]) != 0:
                dids.append(str(int(lrat_stream[pos])))
                pos += 1
            if pos >= n:
                raise ValueError("Unterminated LRAT delete record")
            pos += 1  # consume 0
            if dids:
                lines.append(f"{ref_id} d {' '.join(dids)} 0")
        else:
            sid = hdr
            lits: list[str] = []
            while pos < n and int(lrat_stream[pos]) != 0:
                lits.append(str(int(lrat_stream[pos])))
                pos += 1
            if pos >= n:
                raise ValueError("Unterminated LRAT clause")
            pos += 1  # consume clause 0
            hints: list[str] = []
            while pos < n and int(lrat_stream[pos]) != 0:
                hints.append(str(int(lrat_stream[pos])))
                pos += 1
            if pos >= n:
                raise ValueError("Unterminated LRAT hints")
            pos += 1  # consume hints 0
            lp = (" " + " ".join(lits)) if lits else ""
            hp = (" " + " ".join(hints)) if hints else ""
            lines.append(f"{sid}{lp} 0{hp} 0")
    return "\n".join(lines) + ("\n" if lines else "")


def verify_with_vl64_micro_proof(
    dimacs_cnf: str,
    lrat_text: str,
    *,
    vl64_src: Path | None = None,
) -> dict[str, Any]:
    """Cross-check an LRAT proof independently using VL-64-main's 3,995 B `micro_proof.py`."""
    t0 = time.perf_counter()
    if vl64_src is None:
        configured_src = os.environ.get("VL64_SRC")
        if configured_src:
            vl64_src = Path(configured_src)
        else:
            candidates = (
                Path(__file__).resolve().parents[2] / "VL-64-main" / "src",
                Path(__file__).resolve().parents[1] / ".deps" / "VL-64-main" / "src",
                Path(__file__).resolve().parents[1] / "VL-64-main" / "src",
            )
            vl64_src = next(
                (candidate for candidate in candidates if (candidate / "vld64" / "micro_proof.py").is_file()),
                candidates[0],
            )
    micro_proof_path = vl64_src / "vld64" / "micro_proof.py"
    if not micro_proof_path.is_file():
        raise RuntimeError(
            "VL-64 independent verifier source is unavailable; set VL64_SRC to the "
            "VL-64 repository's src directory or check out Kier73/VL-64."
        )
    actual_micro_proof_sha256 = hashlib.sha256(micro_proof_path.read_bytes()).hexdigest()
    if actual_micro_proof_sha256 != PINNED_VL64_MICRO_PROOF_SHA256:
        raise RuntimeError(
            "VL-64 micro_proof.py digest mismatch: expected "
            f"{PINNED_VL64_MICRO_PROOF_SHA256}, got {actual_micro_proof_sha256}; "
            f"expected source revision {PINNED_VL64_REVISION}."
        )
    if str(vl64_src) not in sys.path:
        sys.path.insert(0, str(vl64_src))
    from vld64.micro_proof import verify_lrat as vl64_verify_lrat  # type: ignore[import-not-found]

    receipt = vl64_verify_lrat(dimacs_cnf, lrat_text)
    receipt["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return receipt


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# =============================================================================
# 3. Native C11 CDCL+RUP Solver and Independent Backward Trimmer -> LRAT
# =============================================================================


def solve_cnf_rup_c11(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    *,
    max_conflicts: int = 500_000,
    initial_proof_cap: int = 2_000_000,
) -> dict[str, Any]:
    """Solve CNF using native C11 2-watched-literal CDCL with live RUP proof logging."""
    lib = get_lrat_lib()
    t0 = time.perf_counter()
    fstream = encode_cnf_stream(n_vars, clauses)
    f_buf = fstream if len(fstream) > 0 else array("i", [0])
    f_c = (ctypes.c_int32 * len(f_buf)).from_buffer(f_buf)
    model_buf = (ctypes.c_int8 * max(1, n_vars))()

    cap = max(1024, initial_proof_cap)
    p_arr = array("i", [0]) * cap
    p_len = ctypes.c_size_t(0)
    confl = ctypes.c_uint64(0)
    props = ctypes.c_uint64(0)

    while True:
        p_c = (ctypes.c_int32 * len(p_arr)).from_buffer(p_arr)
        rc = lib.algo_lrat_cdcl_solve(
            n_vars,
            f_c,
            len(fstream),
            max_conflicts,
            model_buf,
            p_c,
            len(p_arr),
            ctypes.byref(p_len),
            ctypes.byref(confl),
            ctypes.byref(props),
        )
        if rc == -3 and p_len.value > len(p_arr):
            p_arr = array("i", [0]) * (p_len.value + 1024)
            continue
        break

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if rc < 0:
        raise RuntimeError(f"algo_lrat_cdcl_solve failed with rc={rc}")
    status = "SAT" if rc == 1 else ("UNSAT" if rc == 0 else "UNKNOWN")
    model = [int(model_buf[i]) for i in range(n_vars)] if rc == 1 else None
    rup_stream = p_arr[: p_len.value] if rc == 0 else None
    if rc == 1 and model is not None and not verify_cnf_model(clauses, model):
        raise RuntimeError("C11 CDCL SAT model failed independent verification")

    return {
        "status": status,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "model": model,
        "rup_stream": rup_stream,
        "raw_rup_steps": rup_stream.count(0) if rup_stream is not None else 0,
        "conflicts": int(confl.value),
        "propagations": int(props.value),
        "solve_ms": dt_ms,
    }


def trim_and_emit_lrat_c11(
    n_vars: int,
    formula_stream: array,
    rup_stream: array,
    *,
    emit_deletions: bool = True,
) -> dict[str, Any]:
    """Independently verify RUP, backward-trim to minimal UNSAT core, and emit LRAT stream."""
    lib = get_lrat_lib()
    t0 = time.perf_counter()
    f_buf = formula_stream if len(formula_stream) > 0 else array("i", [0])
    p_buf = rup_stream if len(rup_stream) > 0 else array("i", [0])
    f_c = (ctypes.c_int32 * len(f_buf)).from_buffer(f_buf)
    p_c = (ctypes.c_int32 * len(p_buf)).from_buffer(p_buf)

    l_arr = array("i", [0]) * max(256, len(rup_stream) * 4 + 256)
    l_len = ctypes.c_size_t(0)
    core_out = ctypes.c_uint64(0)
    steps_out = ctypes.c_uint64(0)
    hints_out = ctypes.c_uint64(0)
    dels_out = ctypes.c_uint64(0)

    while True:
        l_c = (ctypes.c_int32 * len(l_arr)).from_buffer(l_arr)
        rc = lib.algo_lrat_rup_trim_and_emit(
            n_vars,
            f_c,
            len(formula_stream),
            p_c,
            len(rup_stream),
            1 if emit_deletions else 0,
            l_c,
            len(l_arr),
            ctypes.byref(l_len),
            ctypes.byref(core_out),
            ctypes.byref(steps_out),
            ctypes.byref(hints_out),
            ctypes.byref(dels_out),
        )
        if rc == -8 and l_len.value > len(l_arr):
            l_arr = array("i", [0]) * (l_len.value + 1024)
            continue
        break

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if rc != 1:
        return {"valid": False, "error_code": int(rc), "trim_emit_ms": dt_ms}
    lstream = l_arr[: l_len.value]
    return {
        "valid": True,
        "core_formula_clauses": int(core_out.value),
        "lrat_steps": int(steps_out.value),
        "total_hints": int(hints_out.value),
        "deletions": int(dels_out.value),
        "lrat_stream": lstream,
        "trim_emit_ms": dt_ms,
    }


def solve_and_certify_lrat(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    *,
    raw_clause_count: int | None = None,
    max_conflicts: int = 500_000,
    emit_deletions: bool = True,
    verify_vl64: bool = True,
) -> dict[str, Any]:
    """Solve CNF in C11 CDCL, trim + emit linear-time LRAT, and cross-check with VL-64."""
    dimacs = format_dimacs_cnf(n_vars, clauses)
    fstream = encode_cnf_stream(n_vars, clauses)
    solved = solve_cnf_rup_c11(n_vars, clauses, max_conflicts=max_conflicts)

    out: dict[str, Any] = {
        "status": solved["status"],
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "conflicts": solved["conflicts"],
        "propagations": solved["propagations"],
        "solve_ms": solved["solve_ms"],
        "cnf_sha256": _sha256_text(dimacs),
        "dimacs_cnf": dimacs,
    }

    if solved["status"] == "SAT":
        model = solved["model"]
        assert model is not None
        raw_slice = clauses[:raw_clause_count] if raw_clause_count is not None else clauses
        raw_ok = verify_cnf_model(raw_slice, model)
        full_ok = verify_cnf_model(clauses, model)
        if not (raw_ok and full_ok):
            raise RuntimeError("SAT model failed raw/full verification")
        out.update({"certified": True, "raw_verified": raw_ok, "model": model, "lrat_proof": None})
        return out

    if solved["status"] == "UNSAT":
        rup_stream = solved["rup_stream"]
        assert rup_stream is not None
        em = trim_and_emit_lrat_c11(n_vars, fstream, rup_stream, emit_deletions=emit_deletions)
        if not em["valid"]:
            raise RuntimeError(f"C11 LRAT trimmer rejected solver proof: {em}")
        lrat_text = format_lrat_stream_to_text(em["lrat_stream"])

        vl64_res: dict[str, Any] | None = None
        if verify_vl64:
            vl64_res = verify_with_vl64_micro_proof(dimacs, lrat_text)
            if not vl64_res["verified"]:
                raise RuntimeError(f"VL-64 micro_proof.py rejected C11 LRAT proof: {vl64_res}")

        out.update(
            {
                "certified": True,
                "raw_rup_steps": solved["raw_rup_steps"],
                "lrat_steps": em["lrat_steps"],
                "core_formula_clauses": em["core_formula_clauses"],
                "total_hints": em["total_hints"],
                "deletions": em["deletions"],
                "trim_ratio": round(solved["raw_rup_steps"] / max(1, em["lrat_steps"]), 3),
                "trim_emit_ms": em["trim_emit_ms"],
                "lrat_sha256": _sha256_text(lrat_text),
                "lrat_bytes": len(lrat_text.encode("utf-8")),
                "lrat_proof": lrat_text,
                "vl64_verified": bool(vl64_res["verified"]) if vl64_res else None,
                "vl64_verify_ms": vl64_res["elapsed_ms"] if vl64_res else None,
                "vl64_receipt_digest": vl64_res["receipt_digest"] if vl64_res else None,
            }
        )
        return out

    out.update({"certified": False, "lrat_proof": None})
    return out


# =============================================================================
# 4. Sound Parallel Cube-and-Conquer + Unified Global LRAT Composition
# =============================================================================


def build_balanced_cubes(branch_vars: Sequence[int]) -> list[list[int]]:
    """Construct complete 2^k tautological cube partition over `branch_vars`."""
    cubes: list[list[int]] = [[]]
    for v in branch_vars:
        if type(v) is not int or v <= 0:
            raise ValueError(f"branch_vars must contain positive ints, got {v!r}")
        cubes = [c + [v] for c in cubes] + [c + [-v] for c in cubes]
    return cubes


def _weaken_rup_by_cube(leaf_rup: Sequence[Sequence[int]], cube: Sequence[int]) -> list[list[int]]:
    neg_cube = [-int(x) for x in cube]
    neg_set = set(neg_cube)
    pos_set = {int(x) for x in cube}
    weakened: list[list[int]] = []
    for cl in leaf_rup:
        if any(lit in pos_set for lit in cl):
            continue
        merged = list(cl)
        for nl in neg_cube:
            if nl not in merged:
                merged.append(nl)
        weakened.append(merged)
    if not weakened or set(weakened[-1]) != neg_set:
        weakened.append(list(neg_cube))
    return weakened


def _extract_lrat_clauses(lrat_stream: Sequence[int]) -> list[list[int]]:
    """Extract only the added clauses (in order) from a trimmed C11 LRAT stream."""
    clauses: list[list[int]] = []
    pos = 0
    n = len(lrat_stream)
    while pos < n:
        hdr = int(lrat_stream[pos])
        pos += 1
        if hdr < 0:
            while pos < n and int(lrat_stream[pos]) != 0:
                pos += 1
            pos += 1
        else:
            cl: list[int] = []
            while pos < n and int(lrat_stream[pos]) != 0:
                cl.append(int(lrat_stream[pos]))
                pos += 1
            pos += 1
            while pos < n and int(lrat_stream[pos]) != 0:
                pos += 1
            pos += 1
            clauses.append(cl)
    return clauses


def cube_and_conquer_certify_lrat(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    cubes: Sequence[Sequence[int]],
    *,
    raw_clause_count: int | None = None,
    max_conflicts_per_cube: int = 500_000,
    max_workers: int = 4,
    emit_deletions: bool = True,
    verify_vl64: bool = True,
) -> dict[str, Any]:
    """Parallel Cube-and-Conquer with unified global LRAT composition & VL-64 cross-check."""
    if not cubes:
        raise ValueError("Cube-and-Conquer requires at least one cube")
    t0 = time.perf_counter()
    clean_cubes = [[int(l) for l in cube] for cube in cubes]
    dimacs = format_dimacs_cnf(n_vars, clauses)

    # Step 1: Certify tautological partition (`negated_cubes` MUST be UNSAT!)
    negated_cubes = [[-l for l in cube] for cube in clean_cubes]
    top_res = solve_cnf_rup_c11(n_vars, negated_cubes, max_conflicts=50_000)
    if top_res["status"] != "UNSAT" or top_res["rup_stream"] is None:
        raise ValueError(f"Cube partition is NOT tautological (status={top_res['status']})")
    top_rup = decode_rup_stream(top_res["rup_stream"])

    # Step 2: Solve all leaves in parallel (C11 ctypes releases GIL!)
    base_clauses = [list(cl) for cl in clauses]

    def _run_leaf(idx: int) -> tuple[int, list[int], dict[str, Any]]:
        cube = clean_cubes[idx]
        res = solve_cnf_rup_c11(
            n_vars,
            base_clauses + [[l] for l in cube],
            max_conflicts=max_conflicts_per_cube,
        )
        return idx, cube, res

    workers = max(1, min(int(max_workers), len(clean_cubes)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        leaf_results = list(ex.map(_run_leaf, range(len(clean_cubes))))

    total_conflicts = sum(r["conflicts"] for _, _, r in leaf_results)
    total_props = sum(r["propagations"] for _, _, r in leaf_results)
    raw_leaf_steps = sum(r["raw_rup_steps"] for _, _, r in leaf_results)

    for idx, cube, res in leaf_results:
        if res["status"] == "SAT":
            model = res["model"]
            assert model is not None
            raw_slice = clauses[:raw_clause_count] if raw_clause_count is not None else clauses
            if not (verify_cnf_model(raw_slice, model) and verify_cnf_model(clauses, model)):
                raise RuntimeError(f"Cube {idx} SAT model failed independent verification")
            return {
                "status": "SAT",
                "certified": True,
                "winning_cube_index": idx,
                "winning_cube": cube,
                "cubes_total": len(clean_cubes),
                "total_conflicts": total_conflicts,
                "total_propagations": total_props,
                "model": model,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    refuted: list[int] = []
    open_cubes: list[int] = []
    unified_rup: list[list[int]] = []
    direct_empty: list[list[int]] | None = None

    for idx, cube, res in leaf_results:
        if res["status"] == "UNSAT" and res["rup_stream"] is not None:
            refuted.append(idx)
            lf_stream = encode_cnf_stream(n_vars, base_clauses + [[l] for l in cube])
            ltrim = trim_and_emit_lrat_c11(n_vars, lf_stream, res["rup_stream"], emit_deletions=False)
            if not ltrim["valid"]:
                raise RuntimeError(f"Leaf cube {idx} RUP verification failed: {ltrim}")
            leaf_cls = _extract_lrat_clauses(ltrim["lrat_stream"])
            if not cube:
                if direct_empty is None:
                    direct_empty = leaf_cls
            elif direct_empty is None:
                unified_rup.extend(_weaken_rup_by_cube(leaf_cls, cube))
        else:
            open_cubes.append(idx)

    if open_cubes:
        return {
            "status": "PARTIAL_FRONTIER",
            "certified": False,
            "tautological_partition_certified": True,
            "cubes_total": len(clean_cubes),
            "cubes_refuted": len(refuted),
            "cubes_open": len(open_cubes),
            "refuted_cube_indices": refuted,
            "open_cube_indices": open_cubes,
            "total_conflicts": total_conflicts,
            "total_propagations": total_props,
            "raw_leaf_rup_steps": raw_leaf_steps,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    final_rup = direct_empty if direct_empty is not None else (unified_rup + top_rup)
    fstream = encode_cnf_stream(n_vars, clauses)
    ustream = encode_cnf_stream(n_vars, final_rup)
    em = trim_and_emit_lrat_c11(n_vars, fstream, ustream, emit_deletions=emit_deletions)
    if not em["valid"]:
        raise RuntimeError(f"Global unified Cube-and-Conquer LRAT verification failed: {em}")
    lrat_text = format_lrat_stream_to_text(em["lrat_stream"])

    vl64_res: dict[str, Any] | None = None
    if verify_vl64:
        vl64_res = verify_with_vl64_micro_proof(dimacs, lrat_text)
        if not vl64_res["verified"]:
            raise RuntimeError(f"VL-64 micro_proof.py rejected unified C&C LRAT proof: {vl64_res}")

    return {
        "status": "UNSAT",
        "certified": True,
        "tautological_partition_certified": True,
        "cubes_total": len(clean_cubes),
        "cubes_refuted": len(refuted),
        "cubes_open": 0,
        "total_conflicts": total_conflicts,
        "total_propagations": total_props,
        "raw_rup_steps": raw_leaf_steps,
        "lrat_steps": em["lrat_steps"],
        "core_formula_clauses": em["core_formula_clauses"],
        "total_hints": em["total_hints"],
        "deletions": em["deletions"],
        "trim_emit_ms": em["trim_emit_ms"],
        "cnf_sha256": _sha256_text(dimacs),
        "lrat_sha256": _sha256_text(lrat_text),
        "lrat_bytes": len(lrat_text.encode("utf-8")),
        "dimacs_cnf": dimacs,
        "lrat_proof": lrat_text,
        "vl64_verified": bool(vl64_res["verified"]) if vl64_res else None,
        "vl64_verify_ms": vl64_res["elapsed_ms"] if vl64_res else None,
        "vl64_receipt_digest": vl64_res["receipt_digest"] if vl64_res else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# =============================================================================
# 5. Combinatorial Theorem Certifiers (PHP, Ramsey, Schur, Van der Waerden)
# =============================================================================


def encode_php_cnf(pigeons: int, holes: int) -> tuple[int, list[list[int]], dict[str, Any]]:
    """Encode Pigeonhole Principle PHP(pigeons, holes) into exact DIMACS CNF."""
    if type(pigeons) is not int or type(holes) is not int or pigeons < 1 or holes < 1:
        raise ValueError("pigeons and holes must be positive integers")

    def v(p: int, h: int) -> int:
        return p * holes + h + 1

    clauses: list[list[int]] = []
    for p in range(pigeons):
        clauses.append([v(p, h) for h in range(holes)])
    for h in range(holes):
        for p1 in range(pigeons):
            for p2 in range(p1 + 1, pigeons):
                clauses.append([-v(p1, h), -v(p2, h)])
    return pigeons * holes, clauses, {"problem": "php", "pigeons": pigeons, "holes": holes}


def certify_php_lrat(
    pigeons: int,
    holes: int,
    *,
    max_conflicts: int = 500_000,
    emit_deletions: bool = True,
    verify_vl64: bool = True,
) -> dict[str, Any]:
    nv, cls, meta = encode_php_cnf(pigeons, holes)
    res = solve_and_certify_lrat(
        nv, cls, max_conflicts=max_conflicts, emit_deletions=emit_deletions, verify_vl64=verify_vl64
    )
    return {**meta, **res}


def certify_ramsey_lrat(
    n_verts: int,
    s_red: int,
    t_blue: int,
    *,
    stab_levels: int = 3,
    color_swap: bool = True,
    max_conflicts: int = 1_000_000,
    cube_vars: Sequence[int] | None = None,
    max_workers: int = 4,
    emit_deletions: bool = True,
    verify_vl64: bool = True,
) -> dict[str, Any]:
    nv, cls, meta = encode_ramsey_cnf(
        n_verts, s_red, t_blue, stab_levels=stab_levels, color_swap=color_swap
    )
    if cube_vars:
        cubes = build_balanced_cubes(cube_vars)
        res = cube_and_conquer_certify_lrat(
            nv,
            cls,
            cubes,
            raw_clause_count=meta["raw_clause_count"],
            max_conflicts_per_cube=max_conflicts,
            max_workers=max_workers,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    else:
        res = solve_and_certify_lrat(
            nv,
            cls,
            raw_clause_count=meta["raw_clause_count"],
            max_conflicts=max_conflicts,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    return {**meta, **res}


def certify_schur_lrat(
    n: int,
    k_colors: int,
    *,
    sym_break: bool = True,
    max_conflicts: int = 1_000_000,
    cube_vars: Sequence[int] | None = None,
    max_workers: int = 4,
    emit_deletions: bool = True,
    verify_vl64: bool = True,
) -> dict[str, Any]:
    nv, cls, meta = encode_schur_cnf(n, k_colors, sym_break=sym_break)
    if cube_vars:
        cubes = build_balanced_cubes(cube_vars)
        res = cube_and_conquer_certify_lrat(
            nv,
            cls,
            cubes,
            raw_clause_count=meta["raw_clause_count"],
            max_conflicts_per_cube=max_conflicts,
            max_workers=max_workers,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    else:
        res = solve_and_certify_lrat(
            nv,
            cls,
            raw_clause_count=meta["raw_clause_count"],
            max_conflicts=max_conflicts,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    return {**meta, **res}


def certify_vdw_lrat(
    n: int,
    k1: int,
    k2: int,
    *,
    sym_break: bool = True,
    max_conflicts: int = 1_000_000,
    cube_vars: Sequence[int] | None = None,
    max_workers: int = 4,
    emit_deletions: bool = True,
    verify_vl64: bool = True,
) -> dict[str, Any]:
    nv, cls, meta = encode_vdw_cnf(n, k1, k2, sym_break=sym_break)
    if cube_vars:
        cubes = build_balanced_cubes(cube_vars)
        res = cube_and_conquer_certify_lrat(
            nv,
            cls,
            cubes,
            raw_clause_count=meta["raw_clause_count"],
            max_conflicts_per_cube=max_conflicts,
            max_workers=max_workers,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    else:
        res = solve_and_certify_lrat(
            nv,
            cls,
            raw_clause_count=meta["raw_clause_count"],
            max_conflicts=max_conflicts,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    return {**meta, **res}


# =============================================================================
# 6. Capability Envelope Entrypoint (`vl.capability-envelope.v1`)
# =============================================================================


def run_capability_proof_factory(payload: dict[str, Any]) -> dict[str, Any]:
    """Capability-envelope callable matching `algosolve.lrat-symbreak-proof-factory`."""
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dict")
    family = str(payload.get("family", "cnf")).lower()
    verify_vl64 = bool(payload.get("verify_vl64", True))
    emit_deletions = bool(payload.get("emit_deletions", True))
    max_conflicts = int(payload.get("max_conflicts", 500_000))

    if family == "ramsey":
        res = certify_ramsey_lrat(
            int(payload["n_verts"]),
            int(payload["s_red"]),
            int(payload["t_blue"]),
            stab_levels=int(payload.get("stab_levels", 3)),
            max_conflicts=max_conflicts,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    elif family == "schur":
        res = certify_schur_lrat(
            int(payload["n"]),
            int(payload["k_colors"]),
            sym_break=bool(payload.get("sym_break", True)),
            max_conflicts=max_conflicts,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    elif family == "vdw":
        res = certify_vdw_lrat(
            int(payload["n"]),
            int(payload["k1"]),
            int(payload["k2"]),
            sym_break=bool(payload.get("sym_break", True)),
            max_conflicts=max_conflicts,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    elif family == "php":
        res = certify_php_lrat(
            int(payload["pigeons"]),
            int(payload["holes"]),
            max_conflicts=max_conflicts,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    elif family == "cnf":
        res = solve_and_certify_lrat(
            int(payload["n_vars"]),
            payload["clauses"],
            max_conflicts=max_conflicts,
            emit_deletions=emit_deletions,
            verify_vl64=verify_vl64,
        )
    else:
        raise ValueError(f"Unsupported combinatorial family: {family!r}")

    return {
        "family": family,
        "status": str(res["status"]),
        "certified": bool(res.get("certified", False)),
        "n_vars": int(res["n_vars"]),
        "n_clauses": int(res["n_clauses"]),
        "conflicts": int(res.get("conflicts", res.get("total_conflicts", 0))),
        "lrat_steps": int(res.get("lrat_steps", 0)),
        "core_formula_clauses": int(res.get("core_formula_clauses", 0)),
        "deletions": int(res.get("deletions", 0)),
        "cnf_sha256": str(res.get("cnf_sha256", "0" * 64)),
        "lrat_sha256": str(res.get("lrat_sha256") or ("0" * 64)),
        "vl64_verified": bool(res.get("vl64_verified", False)),
        "lrat_proof": str(res.get("lrat_proof") or ""),
        "dimacs_cnf": str(res.get("dimacs_cnf") or ""),
    }


def _cli_main() -> int:
    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {"family": "ramsey", "n_verts": 6, "s_red": 3, "t_blue": 3}
    out = run_capability_proof_factory(payload)
    sys.stdout.write(json.dumps(out, sort_keys=True, separators=(",", ":")))
    return 0


__all__ = [
    "build_balanced_cubes",
    "certify_php_lrat",
    "certify_ramsey_lrat",
    "certify_schur_lrat",
    "certify_vdw_lrat",
    "cube_and_conquer_certify_lrat",
    "encode_cnf_stream",
    "encode_php_cnf",
    "format_dimacs_cnf",
    "format_lrat_stream_to_text",
    "run_capability_proof_factory",
    "solve_and_certify_lrat",
    "solve_cnf_rup_c11",
    "trim_and_emit_lrat_c11",
    "verify_with_vl64_micro_proof",
]

if __name__ == "__main__":
    raise SystemExit(_cli_main())
