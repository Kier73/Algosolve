"""
algosolve.vl_bridge — Virtual Layer (`VLRouter` / `vl.key-state-capsule.v1`) &
`VL-Math` (`vl-math.binary-affine-certificate.v0.1`) Contract Bridge.

Zero mandatory external dependencies: produces bit-identical canonical JSON and
domain-separated SHA-256 digests (`SHA256(domain || 0x00 || canon(body))`)
compatible with:
  1. `The Virtual Layer` (`vl.canonical`, `vl.capsule.KeyStateCapsule`,
     `vl.ir.VLTask` / `VLRouteReceipt`, `verifiers/audit.py`).
  2. `VL-Math` (`VLMath.Core.BinaryAffineCertificate.IsValid`,
     schema `vl-math.binary-affine-certificate.v0.1`).
  3. `P-NP` Complexity Obstruction Atlas (`InvariantTaxonomy` uniform-cost records).

Governing Equations:
  - Koopman -> KeyStateCapsule (`gf2_affine`):
        v_{t+1} = K_a v_t  <=>  x_{t+1} = A x_t XOR b  (A_{i,j} = (K_a)_{i,j}, b = 0)
        Navigate_host(K, Delta_tau) = (tau + Delta_tau * s, A^{Delta_tau} v_0, nu_{K'})
  - Binary Affine Future-Observer Quotient (`VL-Math` `IsValid`):
        W^+ = span{ h_o T_w | w in A^*, o in O }
        B R = I_r,   B T_a = M_a B,   c_a = B b_a,   D_o B = h_o,
        b_i = XOR_{(w, o) in witness_i} (h_o T_w).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .koopman import KoopmanModel
from .radial_cascade import radial_solve
from .sat import parse_dimacs

CAPSULE_SCHEMA: str = "vl.key-state-capsule.v1"
ROUTE_TASK_SCHEMA: str = "vl.ir-task.v1"
ROUTE_RECEIPT_SCHEMA: str = "vl.route-receipt.v1"
BINARY_AFFINE_CERT_SCHEMA: str = "vl-math.binary-affine-certificate.v0.1"
OBSTRUCTION_RECORD_SCHEMA: str = "algosolve.obstruction-atlas-record.v1"

MAX_SAFE_INTEGER: int = (1 << 53) - 1
_U64_MAX: int = (1 << 64) - 1
Q16_SHIFT: int = 16
Q16_SCALE: int = 1 << Q16_SHIFT
_Q16_MIN: int = -(1 << 31)
_Q16_MAX: int = (1 << 31) - 1


class VLBridgeError(ValueError):
    """Raised when a model, task, or certificate violates Virtual Layer / VL-Math contracts."""


# ============================================================================
# 1. Canonical Zero-Float Serialization & Domain-Separated SHA-256
#    (Bit-identical to `The Virtual Layer/python/vl/canonical.py`)
# ============================================================================

def quantize_q16_tie_even(value: Union[int, float, np.floating, np.integer, Any]) -> int:
    """Quantize a finite scalar to signed int32 Q16.16 using exact round-half-to-even."""
    from fractions import Fraction

    if isinstance(value, (bool, np.bool_)):
        raise VLBridgeError("Boolean cannot be quantized to Q16.16.")
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise VLBridgeError(f"Non-finite float rejected at Q16.16 boundary: {value!r}")
        frac = Fraction(fv)
    elif isinstance(value, Fraction):
        frac = value
    elif isinstance(value, (int, np.integer)):
        frac = Fraction(int(value))
    else:
        raise VLBridgeError(f"Unsupported Q16.16 boundary type: {type(value).__name__}")
    scaled = frac * Q16_SCALE
    num, den = scaled.numerator, scaled.denominator
    neg = num < 0
    anum = -num if neg else num
    q, rem = divmod(anum, den)
    twice_rem = rem * 2
    if twice_rem > den or (twice_rem == den and (q & 1) == 1):
        q += 1
    out = -q if neg else q
    if out < _Q16_MIN or out > _Q16_MAX:
        raise VLBridgeError(f"Q16.16 value {out} overflows int32 range.")
    return out


def quantize_boundary_q16(value: Any, *, depth: int = 0) -> Any:
    """Recursively quantize all Python/NumPy floats in a payload to Q16.16 ints."""
    if depth > 32:
        raise VLBridgeError("JSON nesting depth exceeds limit (32).")
    if value is None or type(value) is bool or type(value) is int or type(value) is str:
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    from fractions import Fraction
    if isinstance(value, (float, np.floating, Fraction)):
        return quantize_q16_tie_even(value)
    if isinstance(value, (list, tuple)):
        return [quantize_boundary_q16(item, depth=depth + 1) for item in value]
    if isinstance(value, Mapping):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            if type(k) is not str or not k:
                raise VLBridgeError(f"Boundary mapping keys must be non-empty strings, got {type(k).__name__}")
            out[k] = quantize_boundary_q16(v, depth=depth + 1)
        return out
    raise VLBridgeError(f"Unsupported boundary payload type: {type(value).__name__}")


def contains_float(value: Any) -> bool:
    """Return True iff `value` recursively contains any Python/NumPy floating-point value."""
    if isinstance(value, (float, np.floating)):
        return True
    if isinstance(value, Mapping):
        return any(contains_float(k) or contains_float(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(contains_float(item) for item in value)
    return False


def _clean_canonical_value(val: Any, *, allow_float: bool = False, depth: int = 0) -> Any:
    if depth > 32:
        raise VLBridgeError("JSON nesting depth exceeds limit (32).")
    if val is None or type(val) is bool or type(val) is int:
        return val
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, (float, np.floating)):
        if not allow_float:
            raise VLBridgeError("Floating-point values are forbidden on zero-float canonical boundaries.")
        fv = float(val)
        if not math.isfinite(fv):
            raise VLBridgeError("Non-finite float (NaN/Inf) rejected.")
        return 0.0 if fv == 0.0 else fv
    if type(val) is str:
        try:
            val.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise VLBridgeError("Lone UTF-16 surrogate rejected in string.") from exc
        return val
    if isinstance(val, (list, tuple)):
        return [_clean_canonical_value(item, allow_float=allow_float, depth=depth + 1) for item in val]
    if isinstance(val, Mapping):
        out: Dict[str, Any] = {}
        for k, v in val.items():
            if type(k) is not str:
                raise VLBridgeError("JSON object keys must be exact strings.")
            try:
                k.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise VLBridgeError("Lone UTF-16 surrogate rejected in object key.") from exc
            out[k] = _clean_canonical_value(v, allow_float=allow_float, depth=depth + 1)
        return out
    raise VLBridgeError(f"Unsupported canonical type: {type(val).__name__}")


def canonical_bytes(value: Any, *, allow_float: bool = False) -> bytes:
    """Serialize `value` into deterministic compact sorted UTF-8 JSON bytes."""
    cleaned = _clean_canonical_value(value, allow_float=allow_float, depth=0)
    return json.dumps(
        cleaned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8", errors="strict")


def domain_digest(domain: str, payload: Any, *, allow_float: bool = False) -> str:
    """Compute SHA256(domain || 0x00 || canonical_bytes(payload)) bit-identical to `vl.canonical`."""
    if type(domain) is not str or not domain or "\x00" in domain:
        raise VLBridgeError("Invalid domain tag.")
    h = hashlib.sha256()
    h.update(domain.encode("utf-8", errors="strict"))
    h.update(b"\x00")
    h.update(canonical_bytes(payload, allow_float=allow_float))
    return h.hexdigest()


# ============================================================================
# 2. Exact F_2 Koopman -> `vl.key-state-capsule.v1` (`gf2_affine`)
# ============================================================================

def _koopman_matrix_to_a_cols(Ka: np.ndarray, dim: int, n_words: int) -> List[int]:
    """Convert row-major Koopman matrix `Ka` (shape dim x words, uint64) into
    column-major `a_cols` (length 64 * n_words * n_words, uint64) for `vl.capsule` `gf2_affine`.

    In `vl.capsule`: bit `i` of column `j` is `(a_cols[j * n_words + (i >> 6)] >> (i & 63)) & 1`,
    representing entry A_{i,j} in x_{t+1} = A x_t XOR b.
    """
    w = 64 * n_words
    a_cols = [0] * (w * n_words)
    for i in range(dim):
        iw = i >> 6
        ib = 1 << (i & 63)
        for j in range(dim):
            if (int(Ka[i, j >> 6]) >> (j & 63)) & 1:
                a_cols[j * n_words + iw] |= ib
    return a_cols


def koopman_to_key_state_capsule(
    model: KoopmanModel,
    state_mask: int,
    *,
    action: Union[int, str] = 0,
    capsule_id: Optional[str] = None,
    clock_id: str = "obs.algosolve.koopman",
    origin: int = 0,
    stride: int = 1,
    tick: int = 0,
    intention_scope: str = "field:f2",
    max_local_bytes: int = 65536,
) -> Dict[str, Any]:
    """Lift an exact `KoopmanModel` action into a certified `vl.key-state-capsule.v1` (`gf2_affine`).

    Fail-closed: refuses truncated/approximate models (Fitted != Certified) and dimensions > 512.
    """
    if not isinstance(model, KoopmanModel):
        raise VLBridgeError("model must be an algosolve.KoopmanModel.")
    if not model.is_exact:
        raise VLBridgeError(
            f"Refusing non-exact KoopmanModel (status={model.status!r}): Fitted != Certified."
        )
    if model.dim <= 0 or model.dim > 512:
        raise VLBridgeError(
            f"vl.key-state-capsule.v1 gf2_affine requires 1 <= dim <= 512 (got {model.dim})."
        )
    a_idx = model.action_names.index(action) if isinstance(action, str) else int(action)
    if not (0 <= a_idx < len(model.K)):
        raise VLBridgeError(f"Action index {a_idx} out of range (0..{len(model.K) - 1}).")
    if isinstance(origin, bool) or isinstance(stride, bool) or isinstance(tick, bool):
        raise VLBridgeError("Observable time coordinates must be integers (not bool).")
    if stride <= 0 or (tick - origin) % stride != 0:
        raise VLBridgeError("Observable time tick must align with (tick - origin) % stride == 0.")

    n_words = int(model.words)
    if not (1 <= n_words <= 8):
        raise VLBridgeError(f"gf2_affine requires 1 <= n_words <= 8 (got {n_words}).")

    v0 = model.lift(int(state_mask))
    x_words = [int(v0[u]) & _U64_MAX for u in range(n_words)]
    b_words = [0] * n_words
    a_cols = _koopman_matrix_to_a_cols(model.K[a_idx], model.dim, n_words)
    a_raw = b"".join(struct.pack("<Q", w & _U64_MAX) for w in a_cols)
    wire_len = 68 + 16 * n_words + len(a_raw)

    act_name = model.action_names[a_idx] if a_idx < len(model.action_names) else f"a{a_idx}"
    cid = capsule_id or f"algosolve.koopman.{act_name}.d{model.dim}"

    body: Dict[str, Any] = {
        "capsule_id": cid,
        "epistemic_status": "certified_ground",
        "external_anchors": [],
        "intention_scope": intention_scope,
        "law": {
            "a_cols_hex": a_raw.hex(),
            "b_words_dec": [str(w) for w in b_words],
            "n_words": n_words,
        },
        "local_memory_budget": {
            "max_local_bytes": max(int(max_local_bytes), wire_len),
            "resident_bytes": wire_len,
        },
        "observable_time": {
            "clock_id": clock_id,
            "origin": int(origin),
            "stride": int(stride),
            "tick": int(tick),
        },
        "parent_capsule_digest": None,
        "schema": CAPSULE_SCHEMA,
        "state": {
            "words_dec": [str(w) for w in x_words],
        },
        "substrate": "gf2_affine",
    }
    digest = domain_digest(CAPSULE_SCHEMA, body, allow_float=False)
    capsule = dict(body)
    capsule["capsule_digest"] = digest
    return capsule


def verify_key_state_capsule_dict(capsule: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Independently verify a `vl.key-state-capsule.v1` dict (zero-float, schema, digest)."""
    errors: List[str] = []
    if not isinstance(capsule, Mapping):
        return False, ["Capsule must be a mapping."]
    if contains_float(capsule):
        errors.append("Capsule violates zero-float canonical boundary.")
    if capsule.get("schema") != CAPSULE_SCHEMA:
        errors.append(f"Unexpected schema {capsule.get('schema')!r}.")
    if "capsule_digest" not in capsule:
        errors.append("Missing capsule_digest.")
        return False, errors

    body = {k: v for k, v in capsule.items() if k != "capsule_digest"}
    try:
        expected = domain_digest(CAPSULE_SCHEMA, body, allow_float=False)
    except VLBridgeError as exc:
        return False, [f"Canonical digest error: {exc}"]
    if capsule["capsule_digest"] != expected:
        errors.append("capsule_digest mismatch.")
    return (len(errors) == 0), errors


def to_vl_key_state_capsule(capsule: Mapping[str, Any]) -> Any:
    """Convert a verified capsule dict into a live `vl.capsule.KeyStateCapsule` (requires `vl`)."""
    ok, errs = verify_key_state_capsule_dict(capsule)
    if not ok:
        raise VLBridgeError(f"Invalid capsule: {errs}")
    from vl.capsule import KeyStateCapsule  # type: ignore[import-not-found]

    return KeyStateCapsule.from_dict(capsule)


# ============================================================================
# 3. `VL-Math` Proof-Carrying Binary Affine Certificate
#    (`vl-math.binary-affine-certificate.v0.1`, matching `BinaryAffineCertificate.lean`)
# ============================================================================

def _vec_to_bits(vec: Sequence[int], n: int) -> List[int]:
    if len(vec) != n:
        raise VLBridgeError(f"Expected vector of length {n}, got {len(vec)}.")
    out: List[int] = []
    for x in vec:
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
            raise VLBridgeError("Binary affine entries must be integers in {0, 1}.")
        out.append(int(x) & 1)
    return out


def _mat_to_bits(mat: Sequence[Sequence[int]], rows: int, cols: int) -> List[List[int]]:
    if len(mat) != rows:
        raise VLBridgeError(f"Expected matrix with {rows} rows, got {len(mat)}.")
    return [_vec_to_bits(r, cols) for r in mat]


def _row_to_mask(bits: Sequence[int]) -> int:
    m = 0
    for j, b in enumerate(bits):
        if int(b) & 1:
            m |= 1 << j
    return m


def _mask_to_row(mask: int, n: int) -> List[int]:
    return [(mask >> j) & 1 for j in range(n)]


def _pullback_mask(row_mask: int, trans_row_masks: Sequence[int], n: int) -> int:
    """Compute row * T over F_2: j-th bit is XOR_{i: row[i]=1} T[i, j]."""
    res = 0
    m = row_mask
    while m:
        lsb = m & -m
        i = lsb.bit_length() - 1
        res ^= trans_row_masks[i]
        m ^= lsb
    return res


def _dot_mask(a: int, b: int) -> int:
    return (a & b).bit_count() & 1


def _xor_witnesses(
    w1: Sequence[Tuple[Tuple[int, ...], int]],
    w2: Sequence[Tuple[Tuple[int, ...], int]],
) -> Tuple[Tuple[Tuple[int, ...], int], ...]:
    """Symmetric difference (XOR over F_2) of two finite-future witness lists."""
    counts: Dict[Tuple[Tuple[int, ...], int], int] = {}
    for item in w1:
        counts[item] = counts.get(item, 0) ^ 1
    for item in w2:
        counts[item] = counts.get(item, 0) ^ 1
    return tuple(sorted(k for k, v in counts.items() if v == 1))


def emit_binary_affine_certificate(
    n_bits: int,
    transitions: Mapping[str, Sequence[Sequence[int]]],
    biases: Mapping[str, Sequence[int]],
    observer_rows: Mapping[str, Sequence[int]],
    *,
    source_id: str = "algosolve.f2-source",
) -> Dict[str, Any]:
    """Construct a proof-carrying `vl-math.binary-affine-certificate.v0.1` packet.

    Computes the exact minimal future-observable row space W^+ = span{ h_o T_w }
    in canonical RREF (high-to-low or low-to-high pivot columns), derives the
    pivot right-inverse R (B R = I_r), exact quotient matrices M_a (B T_a = M_a B),
    quotient biases c_a = B b_a, observer decoders D_o (D_o B = h_o), and exact
    finite action-word/observer XOR provenance witnesses for every basis row.
    """
    if isinstance(n_bits, bool) or not isinstance(n_bits, int) or n_bits <= 0:
        raise VLBridgeError("n_bits must be a positive integer.")
    if not transitions or not observer_rows:
        raise VLBridgeError("transitions and observer_rows must be non-empty.")

    action_names = sorted(str(a) for a in transitions.keys())
    if sorted(str(a) for a in biases.keys()) != action_names:
        raise VLBridgeError("biases keys must match transitions keys exactly.")
    obs_names = sorted(str(o) for o in observer_rows.keys())

    trans_bits: Dict[str, List[List[int]]] = {}
    trans_row_masks: List[List[int]] = []
    bias_bits: Dict[str, List[int]] = {}
    bias_masks: List[int] = []
    for a in action_names:
        mat = _mat_to_bits(transitions[a], n_bits, n_bits)
        trans_bits[a] = mat
        trans_row_masks.append([_row_to_mask(r) for r in mat])
        bvec = _vec_to_bits(biases[a], n_bits)
        bias_bits[a] = bvec
        bias_masks.append(_row_to_mask(bvec))

    obs_bits: Dict[str, List[int]] = {}
    obs_masks: List[int] = []
    for o in obs_names:
        ovec = _vec_to_bits(observer_rows[o], n_bits)
        obs_bits[o] = ovec
        obs_masks.append(_row_to_mask(ovec))

    # Incremental Gaussian elimination with full provenance tracking:
    # pivot_col -> (row_mask, witness_tuple)
    echelon: Dict[int, Tuple[int, Tuple[Tuple[Tuple[int, ...], int], ...]]] = {}
    queue: deque[Tuple[int, Tuple[int, ...], int]] = deque()

    def _try_insert(
        raw_mask: int,
        word: Tuple[int, ...],
        obs_idx: int,
    ) -> bool:
        m = raw_mask
        wit: Tuple[Tuple[Tuple[int, ...], int], ...] = ((word, obs_idx),)
        while m:
            p = m.bit_length() - 1  # highest set bit as pivot column
            if p in echelon:
                pm, pw = echelon[p]
                m ^= pm
                wit = _xor_witnesses(wit, pw)
            else:
                echelon[p] = (m, wit)
                return True
        return False

    for o_idx, om in enumerate(obs_masks):
        if _try_insert(om, (), o_idx):
            queue.append((om, (), o_idx))

    while queue:
        cur_mask, cur_word, cur_obs = queue.popleft()
        for a_idx in range(len(action_names)):
            pb = _pullback_mask(cur_mask, trans_row_masks[a_idx], n_bits)
            # In Lean wordPullback (a :: rest) row = pullback T_a (wordPullback rest row)
            # so prepending a_idx applies T_a on the outside!
            new_word = (a_idx,) + cur_word
            if _try_insert(pb, new_word, cur_obs):
                queue.append((pb, new_word, cur_obs))

    # Back-substitute to full RREF (each pivot column has a 1 ONLY in its own basis row)
    # so the pivot right-inverse R has a single 1 per column at row = pivot_col!
    pivots_desc = sorted(echelon.keys(), reverse=True)
    rref_masks: Dict[int, int] = {p: echelon[p][0] for p in pivots_desc}
    rref_wits: Dict[int, Tuple[Tuple[Tuple[int, ...], int], ...]] = {
        p: echelon[p][1] for p in pivots_desc
    }
    for p_hi in pivots_desc:
        for p_lo in pivots_desc:
            if p_lo < p_hi and ((rref_masks[p_hi] >> p_lo) & 1):
                rref_masks[p_hi] ^= rref_masks[p_lo]
                rref_wits[p_hi] = _xor_witnesses(rref_wits[p_hi], rref_wits[p_lo])

    # Canonical basis order: ascending pivot column
    pivots = sorted(pivots_desc)
    rank = len(pivots)
    basis_masks = [rref_masks[p] for p in pivots]
    basis_rows = [_mask_to_row(m, n_bits) for m in basis_masks]

    # Right inverse R in F_2^{n x rank}: R[pivots[j], j] = 1, else 0.
    # Because basis_rows is in RREF on `pivots`, sum_k B[i, k] R[k, j] = B[i, pivots[j]] = delta_{i,j}.
    right_inverse = [[0] * rank for _ in range(n_bits)]
    for j, p in enumerate(pivots):
        right_inverse[p][j] = 1

    def _decompose_in_basis(row_mask: int) -> List[int]:
        # In RREF, coefficient on basis_i is simply bit `pivots[i]` of row_mask!
        coeffs = [(row_mask >> p) & 1 for p in pivots]
        recon = 0
        for c, bm in zip(coeffs, basis_masks):
            if c:
                recon ^= bm
        if recon != row_mask:
            raise VLBridgeError("Internal closure error: row not in span(W^+).")
        return coeffs

    quotient_matrices: Dict[str, List[List[int]]] = {}
    quotient_bias: Dict[str, List[int]] = {}
    for a_idx, a in enumerate(action_names):
        m_a: List[List[int]] = []
        for bm in basis_masks:
            pb = _pullback_mask(bm, trans_row_masks[a_idx], n_bits)
            m_a.append(_decompose_in_basis(pb))
        quotient_matrices[a] = m_a
        quotient_bias[a] = [_dot_mask(bm, bias_masks[a_idx]) for bm in basis_masks]

    observer_decoder: Dict[str, List[int]] = {
        o: _decompose_in_basis(obs_masks[o_idx]) for o_idx, o in enumerate(obs_names)
    }

    future_witnesses: List[List[Dict[str, Any]]] = []
    for p in pivots:
        wlist = []
        for word_indices, obs_idx in rref_wits[p]:
            wlist.append(
                {
                    "coeff": 1,
                    "observer": obs_names[obs_idx],
                    "word": [action_names[ai] for ai in word_indices],
                }
            )
        future_witnesses.append(wlist)

    body: Dict[str, Any] = {
        "action_names": action_names,
        "basis_rows": basis_rows,
        "future_witnesses": future_witnesses,
        "n_bits": n_bits,
        "observer_decoder": observer_decoder,
        "observer_names": obs_names,
        "pivot_columns": pivots,
        "quotient_bias": quotient_bias,
        "quotient_matrices": quotient_matrices,
        "rank": rank,
        "right_inverse": right_inverse,
        "schema": BINARY_AFFINE_CERT_SCHEMA,
        "source": {
            "biases": bias_bits,
            "observer_rows": obs_bits,
            "source_id": str(source_id),
            "transitions": trans_bits,
        },
    }
    cert_digest = domain_digest(BINARY_AFFINE_CERT_SCHEMA, body, allow_float=False)
    cert = dict(body)
    cert["certificate_digest"] = cert_digest

    # Fail-closed producer-side independent audit before returning
    ok, errs = verify_binary_affine_certificate(cert)
    if not ok:
        raise VLBridgeError(f"Producer-side BinaryAffineCertificate audit failed: {errs}")
    return cert


def verify_binary_affine_certificate(cert: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Independently replay all 5 `VLMath.BinaryAffineCertificate.IsValid` obligations.

    Does NOT accept hashes as a substitute for the algebraic equations.
    """
    errors: List[str] = []
    if not isinstance(cert, Mapping):
        return False, ["Certificate must be a mapping."]
    if contains_float(cert):
        errors.append("Certificate contains floating-point values.")
    if cert.get("schema") != BINARY_AFFINE_CERT_SCHEMA:
        errors.append(f"Unexpected schema {cert.get('schema')!r}.")

    # 1. Digest check
    if "certificate_digest" not in cert:
        errors.append("Missing certificate_digest.")
    else:
        body = {k: v for k, v in cert.items() if k != "certificate_digest"}
        try:
            exp_dg = domain_digest(BINARY_AFFINE_CERT_SCHEMA, body, allow_float=False)
            if cert["certificate_digest"] != exp_dg:
                errors.append("certificate_digest mismatch.")
        except VLBridgeError as exc:
            errors.append(f"Canonical digest failed: {exc}")

    try:
        n = int(cert["n_bits"])
        rank = int(cert["rank"])
        action_names = list(cert["action_names"])
        obs_names = list(cert["observer_names"])
        basis_rows = cert["basis_rows"]
        right_inv = cert["right_inverse"]
        q_mats = cert["quotient_matrices"]
        q_bias = cert["quotient_bias"]
        obs_dec = cert["observer_decoder"]
        witnesses = cert["future_witnesses"]
        src = cert["source"]
        src_trans = src["transitions"]
        src_biases = src["biases"]
        src_obs = src["observer_rows"]
    except (KeyError, TypeError, ValueError) as exc:
        return False, errors + [f"Malformed certificate structure: {exc}"]

    # Obligation 0: rank <= n
    if not (0 <= rank <= n) or len(basis_rows) != rank:
        errors.append(f"Invalid rank {rank} for n_bits={n}.")
        return False, errors

    basis_masks = [_row_to_mask(r) for r in basis_rows]

    # Obligation 1: B * R == I_r (proves basis rows are linearly independent)
    if len(right_inv) != n or any(len(row) != rank for row in right_inv):
        errors.append("right_inverse shape mismatch.")
    else:
        for i in range(rank):
            for j in range(rank):
                s = 0
                for k in range(n):
                    s ^= (int(basis_rows[i][k]) & int(right_inv[k][j])) & 1
                expected_ij = 1 if i == j else 0
                if s != expected_ij:
                    errors.append(f"Right-inverse failed at ({i}, {j}): got {s}, expected {expected_ij}.")
                    break

    # Obligation 2 & 3: B * T_a == M_a * B and c_a == B * b_a
    trans_row_masks: Dict[str, List[int]] = {}
    for a in action_names:
        t_rows = [_row_to_mask(r) for r in src_trans[a]]
        trans_row_masks[a] = t_rows
        b_mask = _row_to_mask(src_biases[a])
        m_a = q_mats[a]
        c_a = q_bias[a]
        if len(m_a) != rank or len(c_a) != rank:
            errors.append(f"Quotient dimensions mismatch for action {a!r}.")
            continue
        for i in range(rank):
            lhs = _pullback_mask(basis_masks[i], t_rows, n)
            rhs = 0
            for j in range(rank):
                if int(m_a[i][j]) & 1:
                    rhs ^= basis_masks[j]
            if lhs != rhs:
                errors.append(f"Pullback commutativity B*T_a == M_a*B failed for action {a!r}, row {i}.")
            exp_bi = _dot_mask(basis_masks[i], b_mask)
            if (int(c_a[i]) & 1) != exp_bi:
                errors.append(f"Quotient bias c_a == B*b_a failed for action {a!r}, row {i}.")

    # Obligation 4: D_o * B == h_o
    obs_masks: Dict[str, int] = {o: _row_to_mask(src_obs[o]) for o in obs_names}
    for o in obs_names:
        dec = obs_dec[o]
        recon = 0
        for j in range(rank):
            if int(dec[j]) & 1:
                recon ^= basis_masks[j]
        if recon != obs_masks[o]:
            errors.append(f"Observer decoder D_o * B == h_o failed for observer {o!r}.")

    # Obligation 5: witnessRow(source, future_witnesses[i]) == basis_rows[i]
    if len(witnesses) != rank:
        errors.append("future_witnesses length mismatch.")
    else:
        for i in range(rank):
            acc = 0
            for term in witnesses[i]:
                coeff = int(term["coeff"]) & 1
                if coeff == 0:
                    continue
                row_m = obs_masks[term["observer"]]
                # wordPullback (a :: rest) row = pullback T_a (wordPullback rest row)
                for act in reversed(term["word"]):
                    row_m = _pullback_mask(row_m, trans_row_masks[act], n)
                acc ^= row_m
            if acc != basis_masks[i]:
                errors.append(f"Future-observer witness failed for basis row {i}.")

    return (len(errors) == 0), errors


def koopman_to_binary_affine_certificate(
    model: KoopmanModel,
    *,
    source_id: str = "algosolve.koopman",
) -> Dict[str, Any]:
    """Export an exact `KoopmanModel` as a `VL-Math` `vl-math.binary-affine-certificate.v0.1`."""
    if not isinstance(model, KoopmanModel):
        raise VLBridgeError("model must be an algosolve.KoopmanModel.")
    if not model.is_exact:
        raise VLBridgeError(
            f"Refusing non-exact KoopmanModel (status={model.status!r}): Fitted != Certified."
        )
    d = int(model.dim)
    transitions: Dict[str, List[List[int]]] = {}
    biases: Dict[str, List[int]] = {}
    for a_idx, a_name in enumerate(model.action_names):
        Ka = model.K[a_idx]
        mat = [
            [(int(Ka[i, j >> 6]) >> (j & 63)) & 1 for j in range(d)]
            for i in range(d)
        ]
        transitions[a_name] = mat
        biases[a_name] = [0] * d

    observer_rows: Dict[str, List[int]] = {}
    for o_idx, o_name in enumerate(model.obs_names):
        observer_rows[o_name] = [
            (int(model.C[o_idx, j >> 6]) >> (j & 63)) & 1 for j in range(d)
        ]

    return emit_binary_affine_certificate(
        n_bits=d,
        transitions=transitions,
        biases=biases,
        observer_rows=observer_rows,
        source_id=source_id,
    )


# ============================================================================
# 4. `VLRouter` Contract Adapter & `P-NP` Obstruction Atlas Export
# ============================================================================

def export_obstruction_record(
    perspective_result: Any,
    *,
    uniform_wall_us: int,
    problem_id: str = "algosolve.instance",
) -> Dict[str, Any]:
    """Export a zero-float `InvariantTaxonomy` obstruction record for `P-NP`'s atlas."""
    metrics = getattr(perspective_result, "metrics", None) or {}
    radial_shell = metrics.get("radial_shell", {}) if isinstance(metrics, Mapping) else {}
    invariants = metrics.get("invariants", []) if isinstance(metrics, Mapping) else []

    body: Dict[str, Any] = {
        "curvature_regime": str(
            radial_shell.get("regime", radial_shell.get("curvature_regime", "UNKNOWN"))
        ),
        "invariants": [
            {
                "id": str(inv.get("invariant_id", inv.get("id", "UNKNOWN"))),
                "status": str(inv.get("status", "HYPOTHESIZED")),
            }
            for inv in invariants
            if isinstance(inv, Mapping)
        ],
        "n_constraints": int(radial_shell.get("n_constraints", 0)),
        "n_nodes": int(radial_shell.get("n_nodes", 0)),
        "perspective": str(getattr(perspective_result, "perspective", "UNKNOWN")),
        "problem_id": str(problem_id),
        "schema": OBSTRUCTION_RECORD_SCHEMA,
        "status": str(getattr(perspective_result, "status", "UNKNOWN")),
        "uniform_cost": {
            "wall_us": max(0, int(uniform_wall_us)),
            "work_units": max(1, int(metrics.get("work_units", metrics.get("conflicts", 1)))),
        },
        "verified": bool(getattr(perspective_result, "verified", False)),
    }
    rec = dict(body)
    rec["record_digest"] = domain_digest(OBSTRUCTION_RECORD_SCHEMA, body, allow_float=False)
    return rec


@dataclass
class AlgoSolveVLAdapter:
    """Receiver-governed `VLRouter`-compatible facade over AlgoSolve's C11+OpenMP engines.

    Accepts `VLTask`-shaped mappings (or live `vl.ir.VLTask` instances) and emits
    canonical `vl.route-receipt.v1` receipts with strict `CERTIFIED_GROUND` vs
    `HYPOTHESIS`/`REFUSED` epistemic separation.
    """

    max_local_bytes: int = 65536

    def route(self, request: Any) -> Dict[str, Any]:
        """Execute a VL-IR task via AlgoSolve and return a canonical `vl.route-receipt.v1` dict."""
        if isinstance(request, Mapping):
            kind = str(request.get("kind", "auto"))
            payload = request.get("payload")
            if payload is None:
                payload = {k: v for k, v in request.items() if k not in ("kind", "task_id", "cost_ceiling")}
            task_id = str(request.get("task_id", ""))
        elif hasattr(request, "kind") and hasattr(request, "payload"):
            kind = str(request.kind)
            payload = dict(request.payload)
            task_id = str(getattr(request, "task_id", ""))
        else:
            raise VLBridgeError("request must be a mapping or VLTask-like object.")

        if not isinstance(payload, Mapping):
            raise VLBridgeError("Task payload must be a mapping.")
        norm_payload = dict(payload)

        # Canonical digest view (handles in-memory KoopmanModel objects without losing determinism)
        digest_payload: Dict[str, Any] = {}
        for k, v in norm_payload.items():
            if isinstance(v, KoopmanModel):
                digest_payload[str(k)] = {
                    "action_names": list(v.action_names),
                    "dim": int(v.dim),
                    "n_vars": int(v.n_vars),
                    "obs_names": list(v.obs_names),
                    "status": str(v.status),
                    "words": int(v.words),
                }
            else:
                digest_payload[str(k)] = v

        if not task_id:
            task_id = "vl-" + domain_digest(
                ROUTE_TASK_SCHEMA, {"kind": kind, "payload": digest_payload}, allow_float=True
            )[:16]
        task_digest = domain_digest(
            ROUTE_TASK_SCHEMA,
            {"kind": kind, "payload": digest_payload, "task_id": task_id},
            allow_float=True,
        )

        resolved = self._resolve_kind(kind, norm_payload)
        t0 = time.perf_counter()

        if resolved == "algosolve_affine_cert":
            cert = emit_binary_affine_certificate(
                n_bits=int(norm_payload["n_bits"]),
                transitions=norm_payload["transitions"],
                biases=norm_payload["biases"],
                observer_rows=norm_payload["observer_rows"],
                source_id=str(norm_payload.get("source_id", task_id)),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            return self._build_receipt(
                task_id=task_id,
                task_digest=task_digest,
                requested_kind=kind,
                resolved_kind=resolved,
                route_chosen="algosolve.vl_bridge.binary_affine_cert",
                backend_used="algosolve-f2-rref",
                lift_applied=True,
                epistemic_status="certified_ground",
                hypervisor_decision="ALLOW",
                ground_fingerprint=cert["certificate_digest"],
                elapsed_ms=elapsed_ms,
                work_ops=max(1, int(cert["rank"]) * int(cert["n_bits"])),
                result=cert,
            )

        if resolved == "algosolve_koopman_capsule":
            model = norm_payload.get("koopman_model")
            if not isinstance(model, KoopmanModel):
                raise VLBridgeError("algosolve_koopman_capsule requires a KoopmanModel instance.")
            cap = koopman_to_key_state_capsule(
                model,
                int(norm_payload.get("state_mask", 0)),
                action=norm_payload.get("action", 0),
                capsule_id=norm_payload.get("capsule_id"),
                max_local_bytes=self.max_local_bytes,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            return self._build_receipt(
                task_id=task_id,
                task_digest=task_digest,
                requested_kind=kind,
                resolved_kind=resolved,
                route_chosen="algosolve.vl_bridge.koopman_capsule",
                backend_used="algosolve-c11-koopman",
                lift_applied=True,
                epistemic_status="certified_ground",
                hypervisor_decision="ALLOW",
                ground_fingerprint=cap["capsule_digest"],
                elapsed_ms=elapsed_ms,
                work_ops=max(1, int(model.dim) * int(model.dim)),
                result=cap,
            )

        # Default: SAT / CSP / Ramsey via RadialCascade (fail-closed: no silent boundary lift)
        spec = self._payload_to_radial_spec(norm_payload)
        allow_lift = bool(norm_payload.get("allow_boundary_lift", False))
        res = radial_solve(spec, allow_boundary_lift=allow_lift)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        elapsed_us = max(1, int(round(elapsed_ms * 1000.0)))

        obstruction = export_obstruction_record(
            res,
            uniform_wall_us=elapsed_us,
            problem_id=task_id,
        )
        verified = bool(res.verified)
        status = str(res.status)
        if verified and status in ("SAT", "UNSAT", "OPT", "EXACT"):
            epistemic = "certified_ground"
            hv_decision = "ALLOW"
        else:
            epistemic = "hypothesis"
            hv_decision = "REFUSE"

        model_map: Optional[Dict[str, bool]] = None
        if isinstance(res.solution, Mapping):
            model_map = {str(k): bool(v) for k, v in res.solution.items()}
        elif isinstance(res.solution, Sequence) and not isinstance(res.solution, (str, bytes)):
            model_map = {str(i + 1): bool(v) for i, v in enumerate(res.solution)}

        canon_result: Dict[str, Any] = {
            "elapsed_us": elapsed_us,
            "model": model_map,
            "obstruction_record": obstruction,
            "perspective": str(res.perspective),
            "status": status,
            "verified": verified,
        }
        return self._build_receipt(
            task_id=task_id,
            task_digest=task_digest,
            requested_kind=kind,
            resolved_kind=resolved,
            route_chosen=f"algosolve.radial_cascade.{res.perspective}",
            backend_used="algosolve-c11-openmp",
            lift_applied=(epistemic == "certified_ground"),
            epistemic_status=epistemic,
            hypervisor_decision=hv_decision,
            ground_fingerprint=obstruction["record_digest"] if verified else None,
            elapsed_ms=elapsed_ms,
            work_ops=int(obstruction["uniform_cost"]["work_units"]),
            result=canon_result,
        )

    @staticmethod
    def _resolve_kind(kind: str, payload: Mapping[str, Any]) -> str:
        k = kind.strip().lower()
        if k in ("sat_solve", "algosolve_radial", "algosolve_affine_cert", "algosolve_koopman_capsule"):
            return k
        if k == "auto":
            if "koopman_model" in payload:
                return "algosolve_koopman_capsule"
            if "transitions" in payload and "observer_rows" in payload:
                return "algosolve_affine_cert"
            if any(key in payload for key in ("dimacs", "clauses", "edges", "n_vars")):
                return "sat_solve"
        raise VLBridgeError(f"Unsupported VLTask kind {kind!r} for AlgoSolveVLAdapter.")

    @staticmethod
    def _payload_to_radial_spec(payload: Mapping[str, Any]) -> Dict[str, Any]:
        if "dimacs" in payload:
            n_vars, clauses = parse_dimacs(str(payload["dimacs"]))
            return {"type": "cnf", "n_vars": int(n_vars), "clauses": clauses}
        if "clauses" in payload:
            return {
                "type": "cnf",
                "n_vars": int(payload["n_vars"]),
                "clauses": [[int(lit) for lit in cl] for cl in payload["clauses"]],
            }
        return dict(payload)

    @staticmethod
    def _build_receipt(
        *,
        task_id: str,
        task_digest: str,
        requested_kind: str,
        resolved_kind: str,
        route_chosen: str,
        backend_used: str,
        lift_applied: bool,
        epistemic_status: str,
        hypervisor_decision: str,
        ground_fingerprint: Optional[str],
        elapsed_ms: float,
        work_ops: int,
        result: Any,
    ) -> Dict[str, Any]:
        cost_vector = {
            "bytes_moved": 0.0,
            "compute_ops": float(max(1, work_ops)),
            "fallback_risk": 0.0 if epistemic_status == "certified_ground" else 1.0,
            "latency_ms": round(float(elapsed_ms), 6),
            "probe_count": 1.0,
            "verification_ops": 1.0,
        }
        body: Dict[str, Any] = {
            "backend_used": backend_used,
            "cache_hit": False,
            "cost_vector": cost_vector,
            "epistemic_status": epistemic_status,
            "ground_fingerprint": ground_fingerprint,
            "hypervisor_decision": hypervisor_decision,
            "lift_applied": bool(lift_applied),
            "requested_kind": requested_kind,
            "resolved_kind": resolved_kind,
            "result": result,
            "route_chosen": route_chosen,
            "schema": ROUTE_RECEIPT_SCHEMA,
            "task_digest": task_digest,
            "task_id": task_id,
        }
        dg = domain_digest(ROUTE_RECEIPT_SCHEMA, body, allow_float=True)
        receipt = dict(body)
        receipt["receipt_digest"] = dg
        return receipt


def route_vl_task(request: Any) -> Dict[str, Any]:
    """Convenience entrypoint executing a `VLTask` dict through `AlgoSolveVLAdapter`."""
    return AlgoSolveVLAdapter().route(request)
